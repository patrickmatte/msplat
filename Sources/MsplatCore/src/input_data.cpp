#include "input_data.hpp"
#include "loaders.hpp"
#include "msplat.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <random>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace fs = std::filesystem;
using json = nlohmann::json;

// ── Image loading ───────────────────────────────────────────────────────────

std::shared_ptr<const ToneTable> exposureLiftTable(float stops) {
    if (!(std::abs(stops) > 1e-3f)) return nullptr;
    const double g = std::exp2((double)stops);
    auto table = std::make_shared<ToneTable>();
    for (int i = 0; i < 256; i++) {
        const double v = i / 255.0;
        const double x = v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);   // sRGB to linear
        const double y = g * x / (1 + (g - 1) * x);
        const double e = y <= 0.0031308 ? 12.92 * y : 1.055 * std::pow(y, 1 / 2.4) - 0.055;
        (*table)[i] = (uint8_t)std::lround(std::clamp(e, 0.0, 1.0) * 255);
    }
    return table;
}

static void applyTone(uint8_t *samples, size_t count, const ToneTable *tone) {
    if (!tone) return;
    for (size_t i = 0; i < count; i++) samples[i] = (*tone)[samples[i]];
}

static MTensor quantizeToGPU(const Image &src) {
    MTensor out = gpu_empty({src.height, src.width, 3}, DType::UInt8);
    uint8_t *dst = out.data<uint8_t>();
    for (size_t i = 0; i < src.data.size(); i++) {
        float v = std::min(std::max(src.data[i], 0.0f), 1.0f);
        dst[i] = (uint8_t)(v * 255.0f + 0.5f);
    }
    return out;
}

static Image expandFromGPU(const MTensor &src) {
    Image out;
    out.height = (int)src.size(0);
    out.width = (int)src.size(1);
    const uint8_t *in = src.data<uint8_t>();
    out.data.resize((size_t)out.width * out.height * 3);
    for (size_t i = 0; i < out.data.size(); i++) out.data[i] = in[i] * (1.0f / 255.0f);
    return out;
}

void Camera::loadImage(float downscaleFactor) {
    Image raw = imreadRGB(filePath);
    if (raw.empty()) return;

    // If actual image dimensions differ from metadata, rescale intrinsics
    if (width > 0 && height > 0 && (raw.width != width || raw.height != height)) {
        float sx = (float)raw.width / (float)width;
        float sy = (float)raw.height / (float)height;
        fx *= sx; fy *= sy; cx *= sx; cy *= sy;
        width = raw.width; height = raw.height;
    } else if (width == 0 || height == 0) {
        width = raw.width; height = raw.height;
    }

    // Downscale
    if (downscaleFactor > 1.0f) {
        int newW = (int)(width / downscaleFactor);
        int newH = (int)(height / downscaleFactor);
        raw = resizeArea(raw, newW, newH);
        float s = 1.0f / downscaleFactor;
        fx *= s; fy *= s; cx *= s; cy *= s;
        width = newW; height = newH;
    }

    // Undistort if needed
    if (hasDistortion()) {
        auto result = undistortImage(raw, fx, fy, cx, cy, k1, k2, p1, p2, k3);
        raw = std::move(result.image);
        fx = result.fx; fy = result.fy;
        cx = result.cx; cy = result.cy;
        width = result.width; height = result.height;
        k1 = k2 = k3 = p1 = p2 = 0;
    }

    image1 = quantizeToGPU(raw);
    // The smaller levels are made from this one, so they carry the tone too.
    applyTone(image1.data<uint8_t>(), (size_t)image1.numel(), tone.get());
}

bool Camera::loadImageHeader(float downscaleFactor) {
    if (hasDistortion()) return false;
    int w = 0, h = 0;
    if (!imageFileSize(filePath, w, h)) return false;

    // Same bookkeeping as loadImage, without the pixels.
    if (width > 0 && height > 0 && (w != width || h != height)) {
        float sx = (float)w / (float)width;
        float sy = (float)h / (float)height;
        fx *= sx; fy *= sy; cx *= sx; cy *= sy;
    }
    width = w; height = h;
    if (downscaleFactor > 1.0f) {
        int newW = (int)(width / downscaleFactor);
        int newH = (int)(height / downscaleFactor);
        float s = 1.0f / downscaleFactor;
        fx *= s; fy *= s; cx *= s; cy *= s;
        width = newW; height = newH;
    }
    streamed = true;
    return true;
}

bool Camera::decodeStreamed(const std::string &path, int width, int height, std::vector<uint8_t> &out,
                            const ToneTable *tone) {
    if (!imreadRGB8(path, width, height, out)) return false;
    applyTone(out.data(), out.size(), tone);
    return true;
}

MTensor Camera::imageTensor(const std::vector<uint8_t> &rgb, int width, int height) {
    MTensor out = gpu_empty({height, width, 3}, DType::UInt8);
    memcpy(out.data<uint8_t>(), rgb.data(), (size_t)width * height * 3);
    return out;
}

MTensor Camera::fetchImage(int downscaleFactor) {
    if (!streamed) return getGPUImage(downscaleFactor);
    const int ds = std::max(downscaleFactor, 1);
    const int w = width / ds, h = height / ds;
    std::vector<uint8_t> rgb;
    if (!decodeStreamed(filePath, w, h, rgb, tone.get())) throw std::runtime_error("Failed to decode image: " + filePath);
    return imageTensor(rgb, w, h);
}

MTensor& Camera::getGPUImage(int downscaleFactor) {
    if (downscaleFactor <= 1) return image1;

    auto it = mtensorImageCache.find(downscaleFactor);
    if (it != mtensorImageCache.end()) return it->second;

    int newW = (int)image1.size(1) / downscaleFactor;
    int newH = (int)image1.size(0) / downscaleFactor;
    Image scaled = resizeArea(expandFromGPU(image1), newW, newH);
    return mtensorImageCache[downscaleFactor] = quantizeToGPU(scaled);
}

MTensor Camera::getImageFloatCpu(int downscaleFactor) {
    const MTensor img = fetchImage(downscaleFactor);
    MTensor out({img.size(0), img.size(1), 3}, DType::Float32);
    float *dst = out.data<float>();
    const uint8_t *src = img.data<uint8_t>();
    size_t n = (size_t)img.size(0) * img.size(1) * 3;
    for (size_t i = 0; i < n; i++) dst[i] = src[i] * (1.0f / 255.0f);
    return out;
}

// ── Scale & center ──────────────────────────────────────────────────────────

void autoScaleAndCenter(InputData &data) {
    if (data.cameras.empty()) return;

    // Compute mean camera position
    float mean[3] = {};
    for (auto &cam : data.cameras) {
        mean[0] += cam.camToWorld[3];   // column 3 of row 0
        mean[1] += cam.camToWorld[7];   // column 3 of row 1
        mean[2] += cam.camToWorld[11];  // column 3 of row 2
    }
    int n = (int)data.cameras.size();
    mean[0] /= n; mean[1] /= n; mean[2] /= n;

    data.translation[0] = mean[0];
    data.translation[1] = mean[1];
    data.translation[2] = mean[2];

    // Center camera poses
    for (auto &cam : data.cameras) {
        cam.camToWorld[3]  -= mean[0];
        cam.camToWorld[7]  -= mean[1];
        cam.camToWorld[11] -= mean[2];
    }

    // Compute scale from max absolute camera position
    float maxAbs = 0;
    for (auto &cam : data.cameras) {
        maxAbs = std::max(maxAbs, std::abs(cam.camToWorld[3]));
        maxAbs = std::max(maxAbs, std::abs(cam.camToWorld[7]));
        maxAbs = std::max(maxAbs, std::abs(cam.camToWorld[11]));
    }
    data.scale = (maxAbs > 0) ? (1.0f / maxAbs) : 1.0f;

    // Apply scale to camera positions
    for (auto &cam : data.cameras) {
        cam.camToWorld[3]  *= data.scale;
        cam.camToWorld[7]  *= data.scale;
        cam.camToWorld[11] *= data.scale;
    }

    // Apply to point cloud
    for (int64_t i = 0; i < data.points.count; i++) {
        data.points.xyz[i*3+0] = (data.points.xyz[i*3+0] - mean[0]) * data.scale;
        data.points.xyz[i*3+1] = (data.points.xyz[i*3+1] - mean[1]) * data.scale;
        data.points.xyz[i*3+2] = (data.points.xyz[i*3+2] - mean[2]) * data.scale;
    }
}

// ── Train/test split ────────────────────────────────────────────────────────

std::tuple<std::vector<Camera>, Camera*> InputData::getCameras(bool validate, const std::string &valImage) {
    if (!validate) return {cameras, nullptr};

    // Find validation camera
    int valIdx = -1;
    if (valImage == "random") {
        std::mt19937 rng(42);
        valIdx = rng() % cameras.size();
    } else {
        for (int i = 0; i < (int)cameras.size(); i++) {
            if (cameras[i].filePath.find(valImage) != std::string::npos) { valIdx = i; break; }
        }
    }
    if (valIdx < 0) valIdx = 0;

    Camera *valCam = &cameras[valIdx];
    std::vector<Camera> train;
    for (int i = 0; i < (int)cameras.size(); i++)
        if (i != valIdx) train.push_back(cameras[i]);

    return {train, valCam};
}

std::tuple<std::vector<Camera>, std::vector<Camera>> InputData::splitTrainTest(int testEvery) {
    std::vector<Camera> train, test;
    for (int i = 0; i < (int)cameras.size(); i++) {
        if (i % testEvery == 0)
            test.push_back(cameras[i]);
        else
            train.push_back(cameras[i]);
    }
    return {train, test};
}

// ── Save cameras ────────────────────────────────────────────────────────────

void InputData::saveCameras(const std::string &filename, bool keepCrs) const {
    json arr = json::array();
    for (auto &cam : cameras) {
        json c;
        c["file_path"] = fs::path(cam.filePath).filename().string();
        c["width"] = cam.width;
        c["height"] = cam.height;
        c["fx"] = cam.fx; c["fy"] = cam.fy;
        c["cx"] = cam.cx; c["cy"] = cam.cy;

        // Extract rotation and translation from camToWorld
        float R[9], T[3];
        // Undo OpenGL flip (negate columns 1,2 back to OpenCV convention)
        R[0] =  cam.camToWorld[0]; R[1] = -cam.camToWorld[1]; R[2] = -cam.camToWorld[2];
        R[3] =  cam.camToWorld[4]; R[4] = -cam.camToWorld[5]; R[5] = -cam.camToWorld[6];
        R[6] =  cam.camToWorld[8]; R[7] = -cam.camToWorld[9]; R[8] = -cam.camToWorld[10];
        T[0] =  cam.camToWorld[3]; T[1] =  cam.camToWorld[7]; T[2] =  cam.camToWorld[11];

        if (keepCrs) {
            T[0] = T[0] / scale + translation[0];
            T[1] = T[1] / scale + translation[1];
            T[2] = T[2] / scale + translation[2];
        }

        c["rotation"] = {{R[0],R[1],R[2]},{R[3],R[4],R[5]},{R[6],R[7],R[8]}};
        c["translation"] = {T[0], T[1], T[2]};
        arr.push_back(c);
    }

    std::ofstream f(filename);
    f << arr.dump(2);
}

// ── Format dispatcher ───────────────────────────────────────────────────────

InputData inputDataFromX(const std::string &path, const std::string &colmapImagePath) {
    fs::path root(path);

    // Nerfstudio: transforms.json
    if (fs::exists(root / "transforms.json"))
        return loaders::loadNerfstudio(path);

    // COLMAP: cameras.bin (direct or in sparse/0/)
    if (fs::exists(root / "cameras.bin") || fs::exists(root / "sparse" / "0" / "cameras.bin"))
        return loaders::loadColmap(path, colmapImagePath);

    // Polycam: keyframes/ directory or cameras.json
    if (fs::exists(root / "keyframes" / "corrected_cameras") || fs::exists(root / "cameras.json"))
        return loaders::loadPolycam(path);

    throw std::runtime_error("Unrecognized dataset format in: " + path +
        "\nSupported: COLMAP (cameras.bin), Nerfstudio (transforms.json), Polycam (keyframes/)");
}
