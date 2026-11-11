#ifndef INPUT_DATA_H
#define INPUT_DATA_H

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <tuple>
#include <unordered_map>
#include "metal_tensor.hpp"

// Simple float32 RGB image — replaces cv::Mat
struct Image {
    std::vector<float> data;  // width * height * 3 floats, RGB, [0,1]
    int width = 0, height = 0;

    bool empty() const { return data.empty(); }
    float* ptr() { return data.data(); }
    const float* ptr() const { return data.data(); }
};

// A table each 8-bit sample of a photo goes through as it is loaded.
using ToneTable = std::array<uint8_t, 256>;

// Brightens sRGB photos by `stops` with a roll-off at the top: in linear light y = g x / (1 + (g - 1) x), g = 2^stops,
// which has slope g in the shadows and keeps white at white, so highlights are compressed instead of clipped. For a
// capture exposed `stops` under. Null for 0.
std::shared_ptr<const ToneTable> exposureLiftTable(float stops);

struct Camera {
    int width = 0, height = 0;
    float fx = 0, fy = 0, cx = 0, cy = 0;
    float k1 = 0, k2 = 0, k3 = 0, p1 = 0, p2 = 0;
    float camToWorld[16] = {};  // 4x4 row-major, camera-to-world (OpenGL: Y-up, Z-back)
    std::string filePath;
    // Applied to the photo's samples when it is loaded or decoded; null: as stored.
    std::shared_ptr<const ToneTable> tone;

    // Training image as 8-bit RGB (H, W, 3) in shared GPU memory. This is the only full-size
    // copy: float32 would be 4x the memory, and a separate CPU copy would double it again.
    MTensor image1;
    std::unordered_map<int, MTensor> mtensorImageCache;  // downscaled levels, same format
    MTensor cachedViewMat, cachedProjViewMat;
    float cachedCamPos[3] = {};
    float cachedFovX = 0, cachedFovY = 0;

    // A streamed camera holds no pixels: width, height and the intrinsics are set at load time and the photo is
    // decoded from `filePath` at the size a step needs. That is what lets a few hundred photos train at 75% or
    // 100% of their size, which would not fit in memory (460 photos at 1920x1440 are 3.8 GB).
    bool streamed = false;

    void loadImage(float downscaleFactor);
    // Sizes and intrinsics only, no pixels. False when the photo needs undistortion (then use loadImage).
    bool loadImageHeader(float downscaleFactor);
    MTensor& getGPUImage(int downscaleFactor);   // UInt8 (H, W, 3); 1 = full size. Not for streamed cameras.
    // Same image, by value, and works for streamed cameras (decoding it now).
    MTensor fetchImage(int downscaleFactor);
    // Packed 8-bit RGB of the level `downscaleFactor` of a streamed camera, through `tone` if given; safe to call from
    // another thread.
    static bool decodeStreamed(const std::string &path, int width, int height, std::vector<uint8_t> &out,
                               const ToneTable *tone = nullptr);
    static MTensor imageTensor(const std::vector<uint8_t> &rgb, int width, int height);
    MTensor getImageFloatCpu(int downscaleFactor);  // float32 [0,1] (H, W, 3), for evaluation
    bool hasDistortion() const { return k1 != 0 || k2 != 0 || k3 != 0 || p1 != 0 || p2 != 0; }
};

struct Points {
    std::vector<float> xyz;     // N*3 flattened
    std::vector<uint8_t> rgb;   // N*3 flattened
    int64_t count = 0;
};

struct InputData {
    std::vector<Camera> cameras;
    float scale = 1.0f;
    float translation[3] = {};
    Points points;

    std::tuple<std::vector<Camera>, Camera*> getCameras(bool validate, const std::string &valImage = "random");
    std::tuple<std::vector<Camera>, std::vector<Camera>> splitTrainTest(int testEvery);
    void saveCameras(const std::string &filename, bool keepCrs) const;
};

// Auto-detect format and load dataset
InputData inputDataFromX(const std::string &path, const std::string &colmapImagePath = "");

#endif
