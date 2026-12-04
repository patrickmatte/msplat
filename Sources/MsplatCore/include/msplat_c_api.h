// C API for Swift interop. Thin wrapper around msplat C++ types.
// Opaque handles + free functions — works with any Swift version.

#ifndef MSPLAT_C_API_H
#define MSPLAT_C_API_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ── Config ──────────────────────────────────────────────────────────────────

typedef struct {
    int iterations;
    int shDegree;
    int shDegreeInterval;
    float ssimWeight;
    int numDownscales;
    int resolutionSchedule;
    int refineEvery;
    int warmupLength;
    int resetAlphaEvery;
    float densifyGradThresh;
    float densifySizeThresh;
    int stopScreenSizeAt;
    float splitScreenSize;
    bool keepCrs;
    float downscaleFactor;
    /// Stop adding Gaussians once the count reaches this. 0 = no limit.
    int maxGaussians;
    /// Object mode: sphere around the subject in the dataset's world frame (radius 0 = off).
    float subjectCenter[3];
    float subjectRadius;
    /// Gradient-threshold multipliers for splitting inside and outside the sphere (outside <= 0: never).
    float subjectInsideScale;
    float subjectOutsideScale;
    /// Fraction of the starting points kept outside the sphere (1 = all).
    float subjectOutsideSeedKeep;
    /// Total weight of an L1 pull on the opacities, spread over the splats (0 = off). It fades splats the
    /// photos hardly need until they are culled: 0.01 trims about a quarter of the splats, 0.03 about
    /// two thirds, at nearly the same held-out quality.
    float opacityReg;
    float maxAnisotropy;
    float maxSplatSize;
    /// Splitting, cloning and pruning rounds end at this step; 0 = half the iterations.
    int stopSplitAt;
    /// Train against a random colour behind the splats each step (about +0.3 dB on held-out photos).
    bool randomBackground;
    /// Adjust each training camera's pose while training (per-view Adam on a shift and a rotation).
    bool refinePoses;
    float poseLearningRate;
    int poseStartStep;
    /// Warp each training photo through its own fitted table, so its small calibration errors stop blurring the scene.
    bool calibWarp;
    /// Correct each training photo's render for its exposure and colour, fitted while training.
    bool colourCorrection;
    /// Densification rounds delete splats fainter than this.
    float cullOpacity;
    /// Learning rates of the positions (from, to at the last step: exponential decay), rotations and base colours.
    float meansLearningRate, meansLearningRateFinal, quatsLearningRate, featuresDcLearningRate;
    float bgColor[3];
} MsplatConfig;

static inline MsplatConfig msplat_default_config(void) {
    MsplatConfig c;
    c.iterations = 30000;
    c.shDegree = 3;
    c.shDegreeInterval = 1000;
    c.ssimWeight = 0.2f;
    c.numDownscales = 2;
    c.resolutionSchedule = 3000;
    c.refineEvery = 100;
    c.warmupLength = 500;
    c.resetAlphaEvery = 30;
    c.densifyGradThresh = 0.0002f;
    c.densifySizeThresh = 0.01f;
    c.stopScreenSizeAt = 4000;
    c.splitScreenSize = 0.05f;
    c.keepCrs = false;
    c.downscaleFactor = 1.0f;
    c.maxGaussians = 0;
    c.subjectCenter[0] = c.subjectCenter[1] = c.subjectCenter[2] = 0;
    c.subjectRadius = 0;
    c.subjectInsideScale = 1;
    c.subjectOutsideScale = 1;
    c.subjectOutsideSeedKeep = 1;
    c.opacityReg = 0;
    c.maxAnisotropy = 0;
    c.maxSplatSize = 0;
    c.stopSplitAt = 0;
    c.randomBackground = false;
    c.refinePoses = false;
    c.poseLearningRate = 0.0005f;
    c.poseStartStep = 500;
    c.calibWarp = false;
    c.colourCorrection = false;
    c.cullOpacity = 0.1f;
    c.meansLearningRate = 0.00016f; c.meansLearningRateFinal = 0.0000016f;
    c.quatsLearningRate = 0.001f; c.featuresDcLearningRate = 0.0025f;
    c.bgColor[0] = 0.6130f; c.bgColor[1] = 0.0101f; c.bgColor[2] = 0.3984f;
    return c;
}

// ── Stats ───────────────────────────────────────────────────────────────────

typedef struct {
    int iteration;
    int splatCount;
    float msPerStep;
} MsplatStats;

typedef struct {
    float psnr;
    float ssim;
    float l1;
    int numTest;
    int numGaussians;
} MsplatEvalMetrics;

// ── Pixel buffer ────────────────────────────────────────────────────────────

typedef struct {
    float* data;   // RGB float32, HWC layout. Caller must free() this.
    int width;
    int height;
} MsplatPixelBuffer;

// ── Dataset ─────────────────────────────────────────────────────────────────

typedef void* MsplatDataset;

/// Reports image loading while a dataset is created: `done` of `total` images decoded.
typedef void (*MsplatLoadProgress)(int done, int total, void* userData);
void msplat_set_load_progress(MsplatLoadProgress callback, void* userData);

/// `exposureLift`: brighten every photo by that many stops as it is loaded, highlights rolled off instead of clipped
/// (0: as stored).
MsplatDataset msplat_dataset_create(const char* path, float downscaleFactor,
                                     bool evalMode, int testEvery, int maxViews, bool streamImages, float exposureLift);
void msplat_dataset_destroy(MsplatDataset ds);
int msplat_dataset_num_train(MsplatDataset ds);
int msplat_dataset_num_test(MsplatDataset ds);

// ── Trainer ─────────────────────────────────────────────────────────────────

typedef void* MsplatTrainer;

MsplatTrainer msplat_trainer_create(MsplatDataset ds, MsplatConfig config);
void msplat_trainer_destroy(MsplatTrainer t);

MsplatStats msplat_trainer_step(MsplatTrainer t);
void msplat_trainer_train(MsplatTrainer t);
MsplatEvalMetrics msplat_trainer_evaluate(MsplatTrainer t);
MsplatEvalMetrics msplat_trainer_evaluate_aligned(MsplatTrainer t, int steps, float learningRate);
bool msplat_trainer_save_poses(MsplatTrainer t, const char* path);
bool msplat_trainer_load_poses(MsplatTrainer t, const char* path);
bool msplat_trainer_save_calib_warp(MsplatTrainer t, const char* path);
bool msplat_trainer_load_calib_warp(MsplatTrainer t, const char* path);
bool msplat_trainer_save_colour_correction(MsplatTrainer t, const char* path);
bool msplat_trainer_load_colour_correction(MsplatTrainer t, const char* path);
MsplatPixelBuffer msplat_trainer_render(MsplatTrainer t, int cameraIndex, bool useTest);
MsplatPixelBuffer msplat_trainer_render_pose(MsplatTrainer t, const float camToWorld[16], int refCameraIndex);

/// Render into a caller-provided RGBA uint8 buffer (no allocation, no float copy).
/// outRGBA must be at least width*height*4 bytes. Returns dimensions via outWidth/outHeight.
/// Call once with outRGBA=NULL to get dimensions, then allocate and call again.
void msplat_trainer_render_pose_to_buffer(MsplatTrainer t, const float camToWorld[16],
                                      int refCameraIndex, uint8_t* outRGBA,
                                      int* outWidth, int* outHeight);
void msplat_trainer_export_ply(MsplatTrainer t, const char* path);
void msplat_trainer_export_splat(MsplatTrainer t, const char* path);
/// Writes the PLY without splats outside the subject masks in `maskFolder`. Returns the splat count, or -1.
int msplat_trainer_export_ply_inside_masks(MsplatTrainer t, const char* path, const char* maskFolder, float maxOutsideShare);
bool msplat_trainer_save_checkpoint(MsplatTrainer t, const char* path);
int msplat_trainer_load_checkpoint(MsplatTrainer t, const char* path);
int msplat_trainer_splat_count(MsplatTrainer t);
int msplat_trainer_iteration(MsplatTrainer t);
void msplat_dataset_camera_pose(MsplatDataset ds, int cameraIndex, float camToWorld[16]);
/// Copies the image path of a training camera into `out` (NUL terminated, truncated to `capacity`).
void msplat_dataset_train_image_path(MsplatDataset ds, int cameraIndex, char* out, int capacity);

// ── Camera pose solving ─────────────────────────────────────────────────────

/// Reports the stage and 0...1 while poses are solved; return false to cancel.
typedef bool (*MsplatSolveProgress)(const char* stage, float fraction, void* userData);

typedef struct {
    int views;
    int points;
    int observations;
    float errorBefore;    // median reprojection error of the matches under the captured poses, photo pixels
    float errorAfter;
    float meanShiftCm;    // how far the solved cameras moved
    float meanTurnDeg;
    int newPoints;        // triangulated corners added to the seed cloud written to `pointsOut`
} MsplatSolveResult;

/// The most views msplat_solve_poses takes: as many as the app trains on.
#define MSPLAT_SOLVER_MAX_VIEWS 1500

/// Solves the camera poses of a dataset from its photos, starting from the captured (ARKit) poses: corner
/// matching between neighbouring views and a bundle adjustment. Writes `outTransforms`, the dataset's
/// transforms.json with the solved poses and absolute image paths. Returns false on failure or cancel and puts
/// the reason in `error`. If `pointsOut` is not empty, also writes a seed cloud there: the dataset's own points plus
/// the corners the solver triangulated where the dataset has none close by (the LiDAR sees a few metres of the room,
/// the photos see all of it, and thin far things like a faucet only start growing from a seed).
bool msplat_solve_poses(const char* datasetDir, const char* outTransforms, const char* pointsOut,
                        float scale, int keypoints, int neighbours, int iterations, int otherPasses,
                        MsplatSolveProgress progress, void* userData,
                        MsplatSolveResult* result, char* error, int errorCapacity);

// ── Lifecycle ───────────────────────────────────────────────────────────────

void msplat_set_metallib_path(const char* path);
void msplat_sync(void);
void msplat_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif // MSPLAT_C_API_H
