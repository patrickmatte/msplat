// ObjC++ implementation of the Swift-facing C++ API.
// This is the ONLY file that touches internal C++ types (Model, Camera, MTensor).

#include "msplat_api.hpp"
#include "msplat_c_api.h"

#include "model.hpp"
#include "input_data.hpp"
#include "msplat.hpp"
#include "ssim.hpp"
#include "loaders.hpp"
#include "pose_solver.hpp"

#include <dispatch/dispatch.h>
#include <cstring>

#include <chrono>
#include <future>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <random>

namespace msplat {

// ── Dataset::Impl ───────────────────────────────────────────────────────────

struct Dataset::Impl {
    InputData data;
    std::vector<Camera> trainCams;
    std::vector<Camera> testCams;
};

static MsplatLoadProgress g_loadProgress = nullptr;
static void* g_loadProgressUserData = nullptr;

Dataset::Dataset(const std::string& path, float downscaleFactor,
                 bool evalMode, int testEvery, int maxViews, bool streamImages, float exposureLift)
    : impl(std::make_unique<Impl>())
{
    impl->data = inputDataFromX(path);
    if (auto tone = exposureLiftTable(exposureLift))
        for (auto& cam : impl->data.cameras) cam.tone = tone;

    // Split first, while the cameras are still just poses: splitting copies the camera
    // vector, and doing that after the images were decoded held every image twice.
    if (evalMode) {
        auto split = impl->data.splitTrainTest(testEvery);
        impl->trainCams = std::get<0>(split);
        impl->testCams = std::get<1>(split);
    } else {
        auto t = impl->data.getCameras(false);
        impl->trainCams = std::get<0>(t);
    }

    // Keep an evenly spaced subset when there are more views than memory allows.
    if (maxViews > 0 && (int)impl->trainCams.size() > maxViews) {
        std::vector<Camera> kept;
        kept.reserve(maxViews);
        size_t total = impl->trainCams.size();
        for (int i = 0; i < maxViews; i++)
            kept.push_back(std::move(impl->trainCams[(size_t)i * total / (size_t)maxViews]));
        impl->trainCams = std::move(kept);
    }

    int total = (int)(impl->trainCams.size() + impl->testCams.size());
    int done = 0;
    auto load = [&](Camera& cam) {
        if (!(streamImages && cam.loadImageHeader(downscaleFactor))) cam.loadImage(downscaleFactor);
        done++;
        if (g_loadProgress && (done % 5 == 0 || done == total)) g_loadProgress(done, total, g_loadProgressUserData);
    };
    for (auto& cam : impl->trainCams) load(cam);
    for (auto& cam : impl->testCams) load(cam);
}

Dataset::~Dataset() = default;
Dataset::Dataset(Dataset&&) noexcept = default;
Dataset& Dataset::operator=(Dataset&&) noexcept = default;

int Dataset::numTrain() const { return (int)impl->trainCams.size(); }
int Dataset::numTest() const { return (int)impl->testCams.size(); }
void Dataset::cameraPose(int index, float camToWorld[16]) const {
    if (index >= 0 && index < (int)impl->trainCams.size())
        memcpy(camToWorld, impl->trainCams[index].camToWorld, 16 * sizeof(float));
}
std::string Dataset::trainImagePath(int index) const {
    return index >= 0 && index < (int)impl->trainCams.size() ? impl->trainCams[index].filePath : std::string();
}
void* Dataset::_handle() const { return impl.get(); }

// ── Trainer::Impl ───────────────────────────────────────────────────────────

struct Trainer::Impl {
    std::unique_ptr<Model> model;
    Config config;
    Dataset::Impl* ds = nullptr;
    int currentStep = 0;

    // Camera iteration
    std::vector<size_t> camIndices;
    size_t camIterPos = 0;
    std::mt19937 rng{42};

    void shuffleCameras() {
        std::shuffle(camIndices.begin(), camIndices.end(), rng);
        camIterPos = 0;
    }

    size_t nextCamera() {
        if (camIterPos >= camIndices.size()) shuffleCameras();
        return camIndices[camIterPos++];
    }

    // Streamed photos: the one for the next step is decoded on another thread while this step runs.
    struct Prefetch {
        size_t camera = 0;
        int level = 0;
        std::future<std::vector<uint8_t>> pixels;
    } prefetch;
    int stepsSinceSync = 0;

    // The photo of `camIdx` at `level`: held in memory, or decoded (taking the prefetched pixels if they are
    // the ones asked for).
    MTensor imageFor(size_t camIdx, int level) {
        Camera& cam = ds->trainCams[camIdx];
        if (!cam.streamed) return cam.getGPUImage(level);
        const int w = cam.width / level, h = cam.height / level;
        std::vector<uint8_t> rgb;
        if (prefetch.pixels.valid()) {
            auto ready = prefetch.pixels.get();
            if (prefetch.camera == camIdx && prefetch.level == level) rgb = std::move(ready);
        }
        if (rgb.empty() && !Camera::decodeStreamed(cam.filePath, w, h, rgb, cam.tone.get()))
            throw std::runtime_error("Failed to decode image: " + cam.filePath);
        return Camera::imageTensor(rgb, w, h);
    }

    void prefetchNext(int nextStep) {
        if (camIterPos >= camIndices.size()) shuffleCameras();   // what nextCamera() does first
        const size_t next = camIndices[camIterPos];
        Camera& cam = ds->trainCams[next];
        if (!cam.streamed) return;
        const int level = model->getDownscaleFactor(nextStep);
        prefetch.camera = next;
        prefetch.level = level;
        prefetch.pixels = std::async(std::launch::async, [path = cam.filePath, w = cam.width / level, h = cam.height / level, tone = cam.tone] {
            std::vector<uint8_t> rgb;
            if (!Camera::decodeStreamed(path, w, h, rgb, tone.get())) rgb.clear();
            return rgb;
        });
    }

    // Camera pose refinement: Adam on a 6-vector per training view, [shift xyz, rotation xyz], applied as a
    // move of the scene about the camera centre (so the camera moves the opposite way).
    struct PoseState { float m[6] = {0, 0, 0, 0, 0, 0}, v[6] = {0, 0, 0, 0, 0, 0}; int n = 0; };
    std::vector<PoseState> poses;

    void applyPoseGradient(size_t camIdx, const float g[6], Camera* camOverride = nullptr, PoseState* stOverride = nullptr, float lrOverride = -1.f) {
        PoseState& st = stOverride ? *stOverride : poses[camIdx];
        st.n++;
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-12f;
        const float progress = std::clamp((float)(currentStep - config.poseStartStep) /
                                          (float)std::max(1, config.iterations - config.poseStartStep), 0.f, 1.f);
        const float lr = lrOverride > 0 ? lrOverride : config.poseLearningRate * std::pow(0.1f, progress);
        float delta[6];
        for (int k = 0; k < 6; k++) {
            if (!std::isfinite(g[k])) return;
            st.m[k] = b1 * st.m[k] + (1 - b1) * g[k];
            st.v[k] = b2 * st.v[k] + (1 - b2) * g[k] * g[k];
            const float mh = st.m[k] / (1 - std::pow(b1, (float)st.n));
            const float vh = st.v[k] / (1 - std::pow(b2, (float)st.n));
            delta[k] = -lr * mh / (std::sqrt(vh) + eps);
        }
        // Rotation Rd^T from -omega (Rodrigues), then c' = c - Rd^T e and R' = Rd^T R.
        const float wx = -delta[3], wy = -delta[4], wz = -delta[5];
        const float a = std::sqrt(wx * wx + wy * wy + wz * wz);
        float Rt[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        if (a > 1e-12f) {
            const float s = std::sin(a) / a, c = (1 - std::cos(a)) / (a * a);
            const float K[3][3] = {{0, -wz, wy}, {wz, 0, -wx}, {-wy, wx, 0}};
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    float kk = 0;
                    for (int l = 0; l < 3; l++) kk += K[i][l] * K[l][j];
                    Rt[i][j] = (i == j ? 1.f : 0.f) + s * K[i][j] + c * kk;
                }
        }
        Camera& cam = camOverride ? *camOverride : ds->trainCams[camIdx];
        float* d = cam.camToWorld;
        float R[3][3], out[3][3];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R[i][j] = d[i * 4 + j];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                out[i][j] = 0;
                for (int l = 0; l < 3; l++) out[i][j] += Rt[i][l] * R[l][j];
            }
        float shift[3];
        for (int i = 0; i < 3; i++) shift[i] = Rt[i][0] * delta[0] + Rt[i][1] * delta[1] + Rt[i][2] * delta[2];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) d[i * 4 + j] = out[i][j];
            d[i * 4 + 3] -= shift[i];
        }
        cam.cachedViewMat = MTensor();
        cam.cachedProjViewMat = MTensor();
    }
};

Trainer::Trainer(Dataset& dataset, const Config& config)
    : impl(std::make_unique<Impl>())
{
    impl->config = config;
    impl->ds = static_cast<Dataset::Impl*>(dataset._handle());

    // Object mode: keep only a share of the starting points outside the subject sphere, so the splat
    // budget is not spent on the background from the start. Points are in the normalized frame.
    if (config.subjectRadius > 0 && config.subjectOutsideSeedKeep < 1.0f) {
        auto& data = impl->ds->data;
        const float s = data.scale;
        const float c[3] = {(config.subjectCenter[0] - data.translation[0]) * s,
                            (config.subjectCenter[1] - data.translation[1]) * s,
                            (config.subjectCenter[2] - data.translation[2]) * s};
        const float r2 = (config.subjectRadius * s) * (config.subjectRadius * s);
        const int stride = std::max(1, (int)std::round(1.0f / std::max(config.subjectOutsideSeedKeep, 1e-3f)));
        Points kept;
        int64_t outside = 0;
        for (int64_t i = 0; i < data.points.count; i++) {
            float dx = data.points.xyz[i*3] - c[0], dy = data.points.xyz[i*3+1] - c[1], dz = data.points.xyz[i*3+2] - c[2];
            bool inside = dx*dx + dy*dy + dz*dz <= r2;
            if (!inside && (outside++ % stride) != 0) continue;
            kept.xyz.insert(kept.xyz.end(), &data.points.xyz[i*3], &data.points.xyz[i*3] + 3);
            if (!data.points.rgb.empty()) kept.rgb.insert(kept.rgb.end(), &data.points.rgb[i*3], &data.points.rgb[i*3] + 3);
            kept.count++;
        }
        data.points = std::move(kept);
    }

    impl->model = std::make_unique<Model>(
        impl->ds->data,
        (int)impl->ds->trainCams.size(),
        config.numDownscales, config.resolutionSchedule,
        config.shDegree, config.shDegreeInterval,
        config.refineEvery, config.warmupLength, config.resetAlphaEvery,
        config.densifyGradThresh, config.densifySizeThresh,
        config.stopScreenSizeAt, config.splitScreenSize,
        config.iterations, config.keepCrs,
        config.bgColor
    );
    impl->model->maxGaussians = config.maxGaussians;
    memcpy(impl->model->subjectCenter, config.subjectCenter, sizeof(config.subjectCenter));
    impl->model->subjectRadius = config.subjectRadius;
    impl->model->subjectInsideScale = config.subjectInsideScale;
    impl->model->subjectOutsideScale = config.subjectOutsideScale;
    impl->model->opacityReg = config.opacityReg;
    impl->model->maxAnisotropy = config.maxAnisotropy;
    impl->model->maxSplatSize = config.maxSplatSize;
    if (config.stopSplitAt > 0) impl->model->stopSplitAt = config.stopSplitAt;
    impl->model->randomBackground = config.randomBackground;
    impl->model->calibWarp = config.calibWarp;
    impl->model->colourCorrection = config.colourCorrection;
    impl->model->cullAlpha = config.cullOpacity;
    // After the model set up its optimizer with the defaults; a resumed run gets its own back from the checkpoint.
    impl->model->setLearningRates(config.meansLearningRate, config.meansLearningRateFinal, config.quatsLearningRate,
                                  config.featuresDcLearningRate);
    impl->poses.assign(impl->ds->trainCams.size(), Impl::PoseState());

    impl->camIndices.resize(impl->ds->trainCams.size());
    std::iota(impl->camIndices.begin(), impl->camIndices.end(), 0);
    impl->shuffleCameras();
}

Trainer::~Trainer() = default;

Stats Trainer::step() {
    // Drain autoreleased Metal objects (command buffers, encoders, descriptors)
    // every step; callers on Swift concurrency threads have no outer pool.
    @autoreleasepool {
    impl->currentStep++;
    size_t camIdx = impl->nextCamera();
    Camera& cam = impl->ds->trainCams[camIdx];

    int ds = impl->model->getDownscaleFactor(impl->currentStep);
    MTensor gt = impl->imageFor(camIdx, ds);
    impl->prefetchNext(impl->currentStep + 1);

    auto t0 = std::chrono::high_resolution_clock::now();

    const bool refinePose = impl->config.refinePoses && impl->currentStep >= impl->config.poseStartStep
        && camIdx < impl->poses.size();
    impl->model->wantPoseGradient = refinePose;
    impl->model->warpCamera = (int)camIdx;
    impl->model->fullIteration(cam, impl->currentStep, gt, impl->config.ssimWeight);
    impl->model->warpCamera = -1;
    if (refinePose) {
        float g[6];
        if (msplat_read_pose_gradient(g)) impl->applyPoseGradient(camIdx, g);
    }
    impl->model->schedulersStep(impl->currentStep);
    impl->model->afterTrain(impl->currentStep);
    msplat_commit();
    // Each streamed photo is a fresh buffer that the queued GPU work keeps alive: do not let many pile up.
    if (cam.streamed && ++impl->stepsSinceSync >= 8) {
        msplat_gpu_sync();
        impl->stepsSinceSync = 0;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    float ms = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0f;

    Stats s;
    s.iteration = impl->currentStep;
    s.splatCount = (int)impl->model->means.size(0);
    s.msPerStep = ms;
    return s;
    }
}

void Trainer::train(int callbackEvery) {
    while (impl->currentStep < impl->config.iterations) {
        step();
        // Note: callbacks handled at the Swift level via polling iteration()
        // to keep the C++ API free of function pointer complexity
    }
}

// Held-out score after a few pose-only updates per held-out camera. Refining the training cameras moves the
// scene away from ARKit's frame a little, so a raw held-out pose no longer lines up with it. This leaves the
// splats alone but disturbs their Adam statistics: call it after the checkpoint is saved.
EvalMetrics Trainer::evaluateAligned(int steps, float lr) {
    auto& testCams = impl->ds->testCams;
    if (testCams.empty()) return {};
    const int evalStep = 1 << 28;
    const int dsf = impl->model->getDownscaleFactor(evalStep);
    float saved[6];
    for (int g = 0; g < 6; g++) saved[g] = impl->model->adam_lr[g];
    double sumPsnr = 0, sumSsim = 0, sumL1 = 0;
    for (auto& base : testCams) {
        Camera cam = base;
        Impl::PoseState st;
        MTensor gt = cam.fetchImage(dsf);
        for (int k = 0; k < steps; k++) {
            for (int g = 0; g < 6; g++) impl->model->adam_lr[g] = 0.f;     // splats stay as they are
            impl->model->wantPoseGradient = true;
            impl->model->fullIteration(cam, evalStep, gt, impl->config.ssimWeight);
            float grad[6];
            if (msplat_read_pose_gradient(grad)) impl->applyPoseGradient(0, grad, &cam, &st, lr);
        }
        impl->model->wantPoseGradient = false;
        MTensor rgb = impl->model->render(cam, evalStep);
        msplat_gpu_sync();
        MTensor rgbCpu = rgb.cpu();
        MTensor gtCpu = cam.getImageFloatCpu(dsf);
        sumPsnr += psnr(rgbCpu, gtCpu); sumSsim += ssim_eval(rgbCpu, gtCpu); sumL1 += l1_loss(rgbCpu, gtCpu);
    }
    for (int g = 0; g < 6; g++) impl->model->adam_lr[g] = saved[g];
    int n = (int)testCams.size();
    EvalMetrics m; m.psnr = (float)(sumPsnr / n); m.ssim = (float)(sumSsim / n); m.l1 = (float)(sumL1 / n); m.numTest = n;
    m.numGaussians = (int)impl->model->means.size(0);
    return m;
}

bool Trainer::savePoses(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const uint32_t n = (uint32_t)impl->ds->trainCams.size();
    f.write(reinterpret_cast<const char*>(&n), sizeof(n));
    for (const auto& cam : impl->ds->trainCams) f.write(reinterpret_cast<const char*>(cam.camToWorld), 16 * sizeof(float));
    return (bool)f;
}

namespace {
constexpr uint32_t kCalibWarpMagic = 0x5743534D;   // "MSCW"
constexpr uint32_t kColourCorrectionMagic = 0x4343534D;   // "MSCC"
}

bool Trainer::saveCalibWarp(const std::string& path) const {
    const MTensor& table = impl->model->calibTable;
    if (!table.defined()) return true;
    msplat_gpu_sync();
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const uint32_t header[4] = {kCalibWarpMagic, 1, (uint32_t)impl->ds->trainCams.size(), (uint32_t)Model::kCalibGrid};
    f.write(reinterpret_cast<const char*>(header), sizeof(header));
    f.write(reinterpret_cast<const char*>(table.data_ptr()), table.nbytes());
    return (bool)f;
}

bool Trainer::loadCalibWarp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t header[4] = {0, 0, 0, 0};
    f.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!f || header[0] != kCalibWarpMagic || header[1] != 1 || header[2] != impl->ds->trainCams.size()
        || header[3] != (uint32_t)Model::kCalibGrid) return false;
    MTensor table = gpu_zeros({(int64_t)header[2] * header[3] * header[3] * 2}, DType::Float32);
    f.read(reinterpret_cast<char*>(table.data_ptr()), table.nbytes());
    if (!f) return false;
    impl->model->calibTable = table;
    return true;
}

bool Trainer::saveColourCorrection(const std::string& path) const {
    const Model& m = *impl->model;
    if (!m.ppGrids.defined()) return true;
    msplat_gpu_sync();
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const uint32_t header[6] = {kColourCorrectionMagic, 1, (uint32_t)impl->ds->trainCams.size(), kPpGridW, kPpGridH, kPpGridD};
    f.write(reinterpret_cast<const char*>(header), sizeof(header));
    for (const MTensor* t : {&m.ppPhotos, &m.ppPhotoAcc, &m.ppGrids, &m.ppGridAcc})
        f.write(reinterpret_cast<const char*>(t->data_ptr()), t->nbytes());
    return (bool)f;
}

bool Trainer::loadColourCorrection(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t header[6] = {0, 0, 0, 0, 0, 0};
    f.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!f || header[0] != kColourCorrectionMagic || header[1] != 1 || header[2] != impl->ds->trainCams.size()
        || header[3] != kPpGridW || header[4] != kPpGridH || header[5] != kPpGridD) return false;
    const int64_t photos = header[2], nodes = (int64_t)kPpGridW * kPpGridH * kPpGridD;
    MTensor sets[4] = {gpu_zeros({photos * 9}, DType::Float32), gpu_zeros({photos * 9}, DType::Float32),
                       gpu_zeros({photos * nodes * 9}, DType::Float32), gpu_zeros({photos * nodes * 9}, DType::Float32)};
    for (MTensor& t : sets) f.read(reinterpret_cast<char*>(t.data_ptr()), t.nbytes());
    if (!f) return false;
    Model& m = *impl->model;
    m.ppPhotos = sets[0]; m.ppPhotoAcc = sets[1]; m.ppGrids = sets[2]; m.ppGridAcc = sets[3];
    return true;
}

bool Trainer::loadPoses(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0;
    f.read(reinterpret_cast<char*>(&n), sizeof(n));
    if (!f || n != impl->ds->trainCams.size()) return false;
    std::vector<float> all((size_t)n * 16);
    f.read(reinterpret_cast<char*>(all.data()), all.size() * sizeof(float));
    if (!f) return false;
    for (uint32_t i = 0; i < n; i++) {
        Camera& cam = impl->ds->trainCams[i];
        memcpy(cam.camToWorld, &all[(size_t)i * 16], 16 * sizeof(float));
        cam.cachedViewMat = MTensor();
        cam.cachedProjViewMat = MTensor();
    }
    return true;
}

EvalMetrics Trainer::evaluate() {
    auto& testCams = impl->ds->testCams;
    if (testCams.empty())
        return {};

    double sumPsnr = 0, sumSsim = 0, sumL1 = 0;
    int n = (int)testCams.size();

    for (int i = 0; i < n; i++) {
        Camera& cam = testCams[i];
        MTensor rgb = impl->model->render(cam, impl->config.iterations);
        msplat_gpu_sync();
        MTensor rgbCpu = rgb.cpu();
        int dsf = impl->model->getDownscaleFactor(impl->config.iterations);
        MTensor gtCpu = cam.getImageFloatCpu(dsf);

        sumPsnr += psnr(rgbCpu, gtCpu);
        sumSsim += ssim_eval(rgbCpu, gtCpu);
        sumL1 += l1_loss(rgbCpu, gtCpu);
    }

    EvalMetrics m;
    m.psnr = (float)(sumPsnr / n);
    m.ssim = (float)(sumSsim / n);
    m.l1 = (float)(sumL1 / n);
    m.numTest = n;
    m.numGaussians = (int)impl->model->means.size(0);
    return m;
}

PixelBuffer Trainer::render(int cameraIndex, bool useTest) {
    auto& cams = useTest ? impl->ds->testCams : impl->ds->trainCams;
    if (cameraIndex < 0 || cameraIndex >= (int)cams.size())
        return {};

    Camera& cam = cams[cameraIndex];
    MTensor rgb = impl->model->render(cam, impl->currentStep);
    msplat_gpu_sync();
    MTensor rgbCpu = rgb.cpu();

    int h = (int)rgbCpu.size(0);
    int w = (int)rgbCpu.size(1);
    // Use malloc so callers can free() — PixelBuffer destructor handles both
    float* buf = (float*)malloc(h * w * 3 * sizeof(float));
    memcpy(buf, rgbCpu.data_ptr(), h * w * 3 * sizeof(float));

    return PixelBuffer(buf, w, h);
}

PixelBuffer Trainer::renderFromPose(const float camToWorld[16], int refCameraIndex) {
    auto& cams = impl->ds->trainCams;
    if (refCameraIndex < 0 || refCameraIndex >= (int)cams.size())
        return {};

    Camera cam = cams[refCameraIndex];  // copy intrinsics
    memcpy(cam.camToWorld, camToWorld, 16 * sizeof(float));
    // Invalidate cached matrices so prepareCam recomputes from the new pose
    cam.cachedViewMat = MTensor();
    cam.cachedProjViewMat = MTensor();

    MTensor rgb = impl->model->render(cam, impl->currentStep);
    msplat_gpu_sync();
    MTensor rgbCpu = rgb.cpu();

    int h = (int)rgbCpu.size(0);
    int w = (int)rgbCpu.size(1);
    float* buf = (float*)malloc(h * w * 3 * sizeof(float));
    memcpy(buf, rgbCpu.data_ptr(), h * w * 3 * sizeof(float));
    return PixelBuffer(buf, w, h);
}

void Trainer::renderFromPoseToBuffer(const float camToWorld[16], int refCameraIndex,
                                  uint8_t* outRGBA, int* outWidth, int* outHeight) {
    auto& cams = impl->ds->trainCams;
    if (refCameraIndex < 0 || refCameraIndex >= (int)cams.size()) {
        *outWidth = 0; *outHeight = 0; return;
    }

    Camera cam = cams[refCameraIndex];
    memcpy(cam.camToWorld, camToWorld, 16 * sizeof(float));
    cam.cachedViewMat = MTensor();
    cam.cachedProjViewMat = MTensor();

    MTensor rgb = impl->model->render(cam, impl->currentStep);
    msplat_gpu_sync();

    int h = (int)rgb.size(0), w = (int)rgb.size(1);
    *outWidth = w;
    *outHeight = h;
    if (!outRGBA) return;

    // Read directly from GPU tensor (unified memory on Apple Silicon)
    const float* src = (const float*)rgb.data_ptr();
    int n = w * h;
    for (int i = 0; i < n; i++) {
        outRGBA[i * 4]     = (uint8_t)(fminf(fmaxf(src[i*3],   0.f), 1.f) * 255.f);
        outRGBA[i * 4 + 1] = (uint8_t)(fminf(fmaxf(src[i*3+1], 0.f), 1.f) * 255.f);
        outRGBA[i * 4 + 2] = (uint8_t)(fminf(fmaxf(src[i*3+2], 0.f), 1.f) * 255.f);
        outRGBA[i * 4 + 3] = 255;
    }
}

void Trainer::exportPly(const std::string& path) {
    impl->model->savePly(path, impl->currentStep);
}

int Trainer::exportPlyInsideMasks(const std::string& path, const std::string& maskFolder, float maxOutsideShare) {
    msplat_gpu_sync();
    Model& m = *impl->model;
    const int n = (int)m.means.size(0);
    const auto& cams = impl->ds->trainCams;

    // Subject masks at low resolution, grown a little so splats on the silhouette stay.
    struct View { const Camera* cam; int w, h; std::vector<uint8_t> inside; };
    std::vector<View> views;
    for (const auto& cam : cams) {
        if (cam.width <= 0 || cam.height <= 0) continue;
        std::string name = cam.filePath;
        size_t slash = name.find_last_of('/');
        if (slash != std::string::npos) name = name.substr(slash + 1);
        size_t dot = name.find_last_of('.');
        if (dot != std::string::npos) name = name.substr(0, dot);
        Image raw;
        try { raw = imreadRGB(maskFolder + "/" + name + ".png"); } catch (...) { continue; }
        if (raw.empty()) continue;
        const int w = 160, h = std::max(1, (int)std::lround(160.0 * raw.height / raw.width));
        Image small = resizeArea(raw, w, h);
        std::vector<uint8_t> a(w * h), b(w * h);
        for (int i = 0; i < w * h; i++) a[i] = small.data[i * 3] > 0.35f ? 1 : 0;
        const int r = 3;   // about 2% of the width
        for (int y = 0; y < h; y++)            // horizontal max
            for (int x = 0; x < w; x++) {
                uint8_t v = 0;
                for (int d = -r; d <= r && !v; d++) { int xx = x + d; if (xx >= 0 && xx < w) v = a[y * w + xx]; }
                b[y * w + x] = v;
            }
        for (int y = 0; y < h; y++)            // vertical max
            for (int x = 0; x < w; x++) {
                uint8_t v = 0;
                for (int d = -r; d <= r && !v; d++) { int yy = y + d; if (yy >= 0 && yy < h) v = b[yy * w + x]; }
                a[y * w + x] = v;
            }
        views.push_back({&cam, w, h, std::move(a)});
    }
    if (views.size() < 8) return -1;

    // Vote: in how many views does each centre land inside the frame, and how often outside the mask.
    const float* mp = m.means.data<float>();
    const float* sp = m.scales.data<float>();
    // A splat also counts as outside a view when the end of its footprint (1.5 sigma along its largest
    // axis) is: a wide splat of the table can have its centre hidden under the object.
    const float footprint = 1.5f;
    std::vector<uint8_t> keep(n, 1);
    uint8_t* keepFlags = keep.data();
    const int minVisible = std::max(3, (int)(0.2f * views.size()));
    dispatch_apply((size_t)((n + 4095) / 4096), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t chunk) {
        const int begin = (int)chunk * 4096, end = std::min(n, begin + 4096);
        for (int i = begin; i < end; i++) {
            const float px = mp[i * 3], py = mp[i * 3 + 1], pz = mp[i * 3 + 2];
            int seen = 0, outside = 0;
            for (const View& v : views) {
                const float* c = v.cam->camToWorld;      // row-major camera to world, OpenGL axes
                const float dx = px - c[3], dy = py - c[7], dz = pz - c[11];
                const float x = c[0] * dx + c[4] * dy + c[8] * dz;
                const float y = c[1] * dx + c[5] * dy + c[9] * dz;
                const float depth = -(c[2] * dx + c[6] * dy + c[10] * dz);
                if (depth < 0.02f) continue;
                const float u = (v.cam->fx * x / depth + v.cam->cx) / v.cam->width;
                const float t = (v.cam->cy - v.cam->fy * y / depth) / v.cam->height;
                if (u < 0 || u >= 1 || t < 0 || t >= 1) continue;
                seen++;
                bool out = !v.inside[(int)(t * v.h) * v.w + (int)(u * v.w)];
                if (!out && footprint > 0) {
                    // Also the ends of the splat's footprint (its largest axis, drawn as a circle).
                    const float radius = footprint * std::exp(std::max(sp[i * 3], std::max(sp[i * 3 + 1], sp[i * 3 + 2])));
                    const float du = v.cam->fx * radius / depth / v.cam->width, dt = v.cam->fy * radius / depth / v.cam->height;
                    const float offs[4][2] = {{du, 0}, {-du, 0}, {0, dt}, {0, -dt}};
                    for (const auto& o : offs) {
                        const float uu = u + o[0], tt = t + o[1];
                        if (uu < 0 || uu >= 1 || tt < 0 || tt >= 1) continue;
                        if (!v.inside[(int)(tt * v.h) * v.w + (int)(uu * v.w)]) { out = true; break; }
                    }
                }
                if (out) outside++;
            }
            if (seen < minVisible || outside > maxOutsideShare * seen) keepFlags[i] = 0;
        }
    });

    std::vector<int> rows;
    rows.reserve(n);
    for (int i = 0; i < n; i++) if (keep[i]) rows.push_back(i);
    const int kept = (int)rows.size();
    if (kept == 0) return -1;

    auto pick = [&](MTensor& src) {
        auto shape = src.shape();
        const int64_t stride = src.numel() / src.size(0);
        shape[0] = kept;
        MTensor out = gpu_empty(shape, DType::Float32);
        const float* s = src.data<float>();
        float* d = out.data<float>();
        for (int j = 0; j < kept; j++) memcpy(d + (int64_t)j * stride, s + (int64_t)rows[j] * stride, stride * sizeof(float));
        return out;
    };
    MTensor means = pick(m.means), scales = pick(m.scales), quats = pick(m.quats);
    MTensor dc = pick(m.featuresDc), rest = pick(m.featuresRest), opac = pick(m.opacities);
    GaussianParams p{means, scales, quats, dc, rest, opac, m.scale,
                     {m.translation[0], m.translation[1], m.translation[2]}, m.keepCrs};
    saveGaussianPly(path, p, impl->currentStep);
    return kept;
}

void Trainer::exportSplat(const std::string& path) {
    impl->model->saveSplat(path);
}

void Trainer::saveCheckpoint(const std::string& path) {
    impl->model->saveCheckpoint(path, impl->currentStep);
}

int Trainer::loadCheckpoint(const std::string& path) {
    impl->currentStep = impl->model->loadCheckpoint(path);
    // Re-shuffle cameras for resumed training
    impl->shuffleCameras();
    return impl->currentStep;
}

int Trainer::splatCount() const {
    return (int)impl->model->means.size(0);
}

int Trainer::iteration() const {
    return impl->currentStep;
}

// ── Lifecycle ───────────────────────────────────────────────────────────────

void sync() { msplat_gpu_sync(); }
void cleanup() { cleanup_msplat_metal(); }

} // namespace msplat

extern "C" bool msplat_solve_poses(const char* datasetDir, const char* outTransforms, const char* pointsOut,
                                   float scale, int keypoints, int neighbours, int iterations, int otherPasses,
                                   MsplatSolveProgress progress, void* userData,
                                   MsplatSolveResult* result, char* error, int errorCapacity) {
    posesolver::Options options;
    options.scale = scale;
    options.keypoints = keypoints;
    options.neighbours = neighbours;
    options.iterations = iterations;
    options.otherPasses = otherPasses;
    if (pointsOut) options.pointsOut = pointsOut;
    posesolver::Result r;
    std::string message;
    const bool ok = posesolver::solve(datasetDir, outTransforms, options,
        [&](const char* stage, float fraction) { return progress ? progress(stage, fraction, userData) : true; },
        r, message);
    if (result) {
        result->views = r.views; result->points = r.points; result->observations = r.observations;
        result->errorBefore = r.errorBefore; result->errorAfter = r.errorAfter;
        result->meanShiftCm = r.meanShiftCm; result->meanTurnDeg = r.meanTurnDeg;
        result->newPoints = r.newPoints;
    }
    if (error && errorCapacity > 0) snprintf(error, (size_t)errorCapacity, "%s", message.c_str());
    return ok;
}

extern "C" void msplat_set_load_progress(MsplatLoadProgress callback, void* userData) {
    msplat::g_loadProgress = callback;
    msplat::g_loadProgressUserData = userData;
}

// ── C API (for Swift interop) ───────────────────────────────────────────────

#include "msplat_c_api.h"

static msplat::Config configFromC(MsplatConfig c) {
    msplat::Config cfg;
    cfg.iterations = c.iterations;
    cfg.shDegree = c.shDegree;
    cfg.shDegreeInterval = c.shDegreeInterval;
    cfg.ssimWeight = c.ssimWeight;
    cfg.numDownscales = c.numDownscales;
    cfg.resolutionSchedule = c.resolutionSchedule;
    cfg.refineEvery = c.refineEvery;
    cfg.warmupLength = c.warmupLength;
    cfg.resetAlphaEvery = c.resetAlphaEvery;
    cfg.densifyGradThresh = c.densifyGradThresh;
    cfg.densifySizeThresh = c.densifySizeThresh;
    cfg.stopScreenSizeAt = c.stopScreenSizeAt;
    cfg.splitScreenSize = c.splitScreenSize;
    cfg.keepCrs = c.keepCrs;
    cfg.downscaleFactor = c.downscaleFactor;
    cfg.maxGaussians = c.maxGaussians;
    memcpy(cfg.subjectCenter, c.subjectCenter, sizeof(cfg.subjectCenter));
    cfg.subjectRadius = c.subjectRadius;
    cfg.subjectInsideScale = c.subjectInsideScale;
    cfg.subjectOutsideScale = c.subjectOutsideScale;
    cfg.subjectOutsideSeedKeep = c.subjectOutsideSeedKeep;
    cfg.opacityReg = c.opacityReg;
    cfg.maxAnisotropy = c.maxAnisotropy;
    cfg.maxSplatSize = c.maxSplatSize;
    cfg.stopSplitAt = c.stopSplitAt;
    cfg.randomBackground = c.randomBackground;
    cfg.refinePoses = c.refinePoses;
    cfg.poseLearningRate = c.poseLearningRate;
    cfg.poseStartStep = c.poseStartStep;
    cfg.calibWarp = c.calibWarp;
    cfg.colourCorrection = c.colourCorrection;
    cfg.cullOpacity = c.cullOpacity;
    cfg.meansLearningRate = c.meansLearningRate; cfg.meansLearningRateFinal = c.meansLearningRateFinal;
    cfg.quatsLearningRate = c.quatsLearningRate; cfg.featuresDcLearningRate = c.featuresDcLearningRate;
    memcpy(cfg.bgColor, c.bgColor, sizeof(cfg.bgColor));
    return cfg;
}

MsplatDataset msplat_dataset_create(const char* path, float downscaleFactor,
                                     bool evalMode, int testEvery, int maxViews, bool streamImages, float exposureLift) {
    auto* ds = new msplat::Dataset(std::string(path), downscaleFactor, evalMode, testEvery, maxViews, streamImages, exposureLift);
    return static_cast<MsplatDataset>(ds);
}

void msplat_dataset_destroy(MsplatDataset ds) {
    delete static_cast<msplat::Dataset*>(ds);
}

int msplat_dataset_num_train(MsplatDataset ds) {
    return static_cast<msplat::Dataset*>(ds)->numTrain();
}

int msplat_dataset_num_test(MsplatDataset ds) {
    return static_cast<msplat::Dataset*>(ds)->numTest();
}

void msplat_dataset_camera_pose(MsplatDataset ds, int cameraIndex, float camToWorld[16]) {
    static_cast<msplat::Dataset*>(ds)->cameraPose(cameraIndex, camToWorld);
}

void msplat_dataset_train_image_path(MsplatDataset ds, int cameraIndex, char* out, int capacity) {
    if (capacity <= 0) return;
    std::string path = static_cast<msplat::Dataset*>(ds)->trainImagePath(cameraIndex);
    snprintf(out, (size_t)capacity, "%s", path.c_str());
}

MsplatTrainer msplat_trainer_create(MsplatDataset ds, MsplatConfig config) {
    auto* dataset = static_cast<msplat::Dataset*>(ds);
    auto cfg = configFromC(config);
    auto* trainer = new msplat::Trainer(*dataset, cfg);
    return static_cast<MsplatTrainer>(trainer);
}

void msplat_trainer_destroy(MsplatTrainer t) {
    delete static_cast<msplat::Trainer*>(t);
}

MsplatStats msplat_trainer_step(MsplatTrainer t) {
    auto stats = static_cast<msplat::Trainer*>(t)->step();
    return MsplatStats{stats.iteration, stats.splatCount, stats.msPerStep};
}

void msplat_trainer_train(MsplatTrainer t) {
    static_cast<msplat::Trainer*>(t)->train(0);
}

MsplatEvalMetrics msplat_trainer_evaluate(MsplatTrainer t) {
    auto m = static_cast<msplat::Trainer*>(t)->evaluate();
    return MsplatEvalMetrics{m.psnr, m.ssim, m.l1, m.numTest, m.numGaussians};
}

MsplatEvalMetrics msplat_trainer_evaluate_aligned(MsplatTrainer t, int steps, float learningRate) {
    auto m = static_cast<msplat::Trainer*>(t)->evaluateAligned(steps, learningRate);
    return MsplatEvalMetrics{m.psnr, m.ssim, m.l1, m.numTest, m.numGaussians};
}

bool msplat_trainer_save_poses(MsplatTrainer t, const char* path) {
    return static_cast<msplat::Trainer*>(t)->savePoses(std::string(path));
}

bool msplat_trainer_save_calib_warp(MsplatTrainer t, const char* path) {
    return static_cast<msplat::Trainer*>(t)->saveCalibWarp(std::string(path));
}

bool msplat_trainer_load_calib_warp(MsplatTrainer t, const char* path) {
    return static_cast<msplat::Trainer*>(t)->loadCalibWarp(std::string(path));
}

bool msplat_trainer_save_colour_correction(MsplatTrainer t, const char* path) {
    return static_cast<msplat::Trainer*>(t)->saveColourCorrection(std::string(path));
}

bool msplat_trainer_load_colour_correction(MsplatTrainer t, const char* path) {
    return static_cast<msplat::Trainer*>(t)->loadColourCorrection(std::string(path));
}

bool msplat_trainer_load_poses(MsplatTrainer t, const char* path) {
    return static_cast<msplat::Trainer*>(t)->loadPoses(std::string(path));
}

MsplatPixelBuffer msplat_trainer_render(MsplatTrainer t, int cameraIndex, bool useTest) {
    auto buf = static_cast<msplat::Trainer*>(t)->render(cameraIndex, useTest);
    MsplatPixelBuffer result{buf.data, buf.width, buf.height};
    buf.data = nullptr; // Transfer ownership to caller
    return result;
}

MsplatPixelBuffer msplat_trainer_render_pose(MsplatTrainer t, const float camToWorld[16], int refCameraIndex) {
    auto buf = static_cast<msplat::Trainer*>(t)->renderFromPose(camToWorld, refCameraIndex);
    MsplatPixelBuffer result{buf.data, buf.width, buf.height};
    buf.data = nullptr;
    return result;
}

void msplat_trainer_render_pose_to_buffer(MsplatTrainer t, const float camToWorld[16],
                                      int refCameraIndex, uint8_t* outRGBA,
                                      int* outWidth, int* outHeight) {
    static_cast<msplat::Trainer*>(t)->renderFromPoseToBuffer(
        camToWorld, refCameraIndex, outRGBA, outWidth, outHeight);
}

void msplat_trainer_export_ply(MsplatTrainer t, const char* path) {
    static_cast<msplat::Trainer*>(t)->exportPly(std::string(path));
}

int msplat_trainer_export_ply_inside_masks(MsplatTrainer t, const char* path, const char* maskFolder, float maxOutsideShare) {
    return static_cast<msplat::Trainer*>(t)->exportPlyInsideMasks(std::string(path), std::string(maskFolder), maxOutsideShare);
}

void msplat_trainer_export_splat(MsplatTrainer t, const char* path) {
    static_cast<msplat::Trainer*>(t)->exportSplat(std::string(path));
}

bool msplat_trainer_save_checkpoint(MsplatTrainer t, const char* path) {
    try {
        static_cast<msplat::Trainer*>(t)->saveCheckpoint(std::string(path));
        return true;
    } catch (...) {
        return false;
    }
}

int msplat_trainer_load_checkpoint(MsplatTrainer t, const char* path) {
    try {
        return static_cast<msplat::Trainer*>(t)->loadCheckpoint(std::string(path));
    } catch (...) {
        return -1;
    }
}

int msplat_trainer_splat_count(MsplatTrainer t) {
    return static_cast<msplat::Trainer*>(t)->splatCount();
}

int msplat_trainer_iteration(MsplatTrainer t) {
    return static_cast<msplat::Trainer*>(t)->iteration();
}

void msplat_sync(void) { msplat::sync(); }
void msplat_cleanup(void) { msplat::cleanup(); }
