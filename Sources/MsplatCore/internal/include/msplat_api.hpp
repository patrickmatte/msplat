#pragma once

// Swift-compatible C++ API for msplat.
// Designed for Swift 5.9+ C++ interop — no std::tuple,
// no std::unordered_map, no templates in the public interface.
// Internal types hidden via PIMPL.

#include <cstdint>
#include <memory>
#include <string>

namespace msplat {

// ── Config ──────────────────────────────────────────────────────────────────

struct Config {
    int iterations = 30000;
    int shDegree = 3;
    int shDegreeInterval = 1000;
    float ssimWeight = 0.2f;
    int numDownscales = 2;
    int resolutionSchedule = 3000;
    int refineEvery = 100;
    int warmupLength = 500;
    int resetAlphaEvery = 30;
    float densifyGradThresh = 0.0002f;
    float densifySizeThresh = 0.01f;
    int stopScreenSizeAt = 4000;
    float splitScreenSize = 0.05f;
    bool keepCrs = false;
    float downscaleFactor = 1.0f;
    int maxGaussians = 0;  // 0 = no limit
    float subjectCenter[3] = {0, 0, 0};   // object mode sphere, dataset world frame
    float subjectRadius = 0;              // 0 = off
    float subjectInsideScale = 1;
    float subjectOutsideScale = 1;        // <= 0: no densification outside
    float subjectOutsideSeedKeep = 1;     // fraction of starting points kept outside
    bool refinePoses = false;             // adjust each training camera's pose while training
    float poseLearningRate = 0.0005f;     // radians / scene units per update (Adam)
    int poseStartStep = 500;              // pose updates begin once the splats are roughly in place
    bool calibWarp = false;               // warp each training photo through its own fitted 9x9 table of offsets
    bool colourCorrection = false;        // correct each training photo's render for its exposure and colour
    float cullOpacity = 0.1f;             // densification rounds delete splats fainter than this
    float meansLearningRate = 0.00016f, meansLearningRateFinal = 0.0000016f;   // exponential decay over the run
    float quatsLearningRate = 0.001f, featuresDcLearningRate = 0.0025f;
    bool randomBackground = false;        // train against a random background colour each step
    float opacityReg = 0;                 // total L1 pull on opacities; 0 = off (0.01-0.03 trims splats)
    float maxAnisotropy = 0;              // longest axis over the middle one a splat may have; 0 = no limit
    float maxSplatSize = 0;               // longest axis of a splat in the scene's own units (metres for a capture); 0 = no limit
    int stopSplitAt = 0;                  // splitting, cloning and pruning rounds end at this step; 0 = half the iterations
    float bgColor[3] = {0.6130f, 0.0101f, 0.3984f};  // magenta — high contrast for debugging
};

// ── Stats ───────────────────────────────────────────────────────────────────

struct Stats {
    int iteration = 0;
    int splatCount = 0;
    float msPerStep = 0.0f;
};

struct EvalMetrics {
    float psnr = 0.0f;
    float ssim = 0.0f;
    float l1 = 0.0f;
    int numTest = 0;
    int numGaussians = 0;
};

// ── PixelBuffer ─────────────────────────────────────────────────────────────

/// Rendered image data. Owns its pixel buffer.
struct PixelBuffer {
    float* data = nullptr;   // RGB float32, HWC layout
    int width = 0;
    int height = 0;

    PixelBuffer() = default;
    PixelBuffer(float* d, int w, int h) : data(d), width(w), height(h) {}
    PixelBuffer(const PixelBuffer&) = delete;
    PixelBuffer& operator=(const PixelBuffer&) = delete;
    PixelBuffer(PixelBuffer&& o) : data(o.data), width(o.width), height(o.height) {
        o.data = nullptr;
    }
    PixelBuffer& operator=(PixelBuffer&& o) {
        if (this != &o) {
            free(data);
            data = o.data; width = o.width; height = o.height;
            o.data = nullptr;
        }
        return *this;
    }
    ~PixelBuffer() { free(data); }
};

// ── Dataset ─────────────────────────────────────────────────────────────────

class Dataset {
public:
    /// `maxViews` > 0 keeps an evenly spaced subset of that many training views.
    /// `streamImages` keeps no pixels in memory: each step decodes its photo from disk at the training size (with
    /// the next one prepared on another thread). Loading is instant and memory no longer grows with the number
    /// of views, so large images train on a phone; it costs some CPU per step.
    /// `exposureLift` brightens every photo by that many stops as it is loaded (see `exposureLiftTable`): for a capture
    /// exposed under to keep its highlights.
    Dataset(const std::string& path, float downscaleFactor,
            bool evalMode, int testEvery, int maxViews = 0, bool streamImages = false, float exposureLift = 0);
    ~Dataset();

    Dataset(const Dataset&) = delete;
    Dataset& operator=(const Dataset&) = delete;
    Dataset(Dataset&&) noexcept;
    Dataset& operator=(Dataset&&) noexcept;

    int numTrain() const;
    int numTest() const;
    void cameraPose(int index, float camToWorld[16]) const;
    /// The image file of a training camera, to look up per-view data such as subject masks.
    std::string trainImagePath(int index) const;

    // Opaque handle for Trainer
    void* _handle() const;

    struct Impl;
private:
    std::unique_ptr<Impl> impl;
};

// ── Trainer ─────────────────────────────────────────────────────────────────

class Trainer {
public:
    Trainer(Dataset& dataset, const Config& config);
    ~Trainer();

    Trainer(const Trainer&) = delete;
    Trainer& operator=(const Trainer&) = delete;

    /// Run one training step. Returns stats.
    Stats step();

    /// Run N steps (from current iteration to config.iterations).
    /// Calls callback every callbackEvery steps with current Stats.
    /// Use callbackEvery=0 to disable callbacks.
    void train(int callbackEvery);

    /// Evaluate on held-out test cameras.
    EvalMetrics evaluate();
    /// Saves / restores the (refined) camera poses of the training views, next to a checkpoint: a resumed run
    /// must start from the poses the splats were fitted to. Load fails when the view count differs.
    bool savePoses(const std::string& path) const;
    bool loadPoses(const std::string& path);
    /// Saves / restores the training photos' calibration warp tables, next to a checkpoint. Saving before the warp
    /// has started writes nothing and succeeds; load fails when the view count or grid differs.
    bool saveCalibWarp(const std::string& path) const;
    bool loadCalibWarp(const std::string& path);
    /// Saves / restores the training photos' colour corrections (with their optimiser sums), next to a checkpoint.
    /// Saving before the first corrected step writes nothing and succeeds; load fails when the view count differs.
    bool saveColourCorrection(const std::string& path) const;
    bool loadColourCorrection(const std::string& path);
    /// Like `evaluate`, after `steps` pose-only updates of each held-out camera. Disturbs the optimiser state.
    EvalMetrics evaluateAligned(int steps, float learningRate);

    /// Render a camera view. Caller owns the returned PixelBuffer.
    PixelBuffer render(int cameraIndex, bool useTest);

    /// Render from an arbitrary camera-to-world pose (4x4 row-major, OpenGL convention).
    /// Uses intrinsics from the given reference camera.
    PixelBuffer renderFromPose(const float camToWorld[16], int refCameraIndex);

    /// Render from pose directly into a caller-provided RGBA uint8 buffer.
    /// outRGBA must hold width*height*4 bytes. Avoids intermediate float allocation.
    /// Call with outRGBA=nullptr to query dimensions only.
    void renderFromPoseToBuffer(const float camToWorld[16], int refCameraIndex,
                            uint8_t* outRGBA, int* outWidth, int* outHeight);

    /// Export scene to PLY format.
    void exportPly(const std::string& path);

    /// Export the scene to PLY without the splats whose centre falls outside the subject masks in too
    /// many views, so a scan of an object comes out without its surroundings. `maskFolder` holds
    /// `<image name>.png` per training view (255 = subject). Returns the number of splats written,
    /// or -1 when too few masks could be read.
    int exportPlyInsideMasks(const std::string& path, const std::string& maskFolder, float maxOutsideShare);

    /// Export scene to .splat format.
    void exportSplat(const std::string& path);

    /// Save full training state (params + optimizer) for resume.
    void saveCheckpoint(const std::string& path);

    /// Load checkpoint and resume training. Returns the saved iteration.
    int loadCheckpoint(const std::string& path);

    int splatCount() const;
    int iteration() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// ── Lifecycle ───────────────────────────────────────────────────────────────

void sync();
void cleanup();

} // namespace msplat
