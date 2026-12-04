#ifndef MODEL_H
#define MODEL_H

#include "metal_tensor.hpp"
#include "ssim.hpp"
#include "input_data.hpp"

int numShBases(int degree);
float psnr(const MTensor& rendered, const MTensor& gt);
float l1_loss(const MTensor& rendered, const MTensor& gt);

struct Model{
  Model(const InputData &inputData, int numCameras,
        int numDownscales, int resolutionSchedule, int shDegree, int shDegreeInterval,
        int refineEvery, int warmupLength, int resetAlphaEvery, float densifyGradThresh, float densifySizeThresh, int stopScreenSizeAt, float splitScreenSize,
        int maxSteps, bool keepCrs,
        const float* bgColor = nullptr);

  ~Model(){ releaseOptimizers(); }

  void setupOptimizers();
  void releaseOptimizers();

  void schedulersStep(int step);
  int getDownscaleFactor(int step);
  void afterTrain(int step);
  void save(const std::string &filename, int step);
  void savePly(const std::string &filename, int step);
  void saveSplat(const std::string &filename);
  int loadPly(const std::string &filename);
  void saveCheckpoint(const std::string &filename, int step);
  int loadCheckpoint(const std::string &filename);
  struct CamSetup {
    float fx, fy, cx, cy;
    int height, width, degree, degreesToUse;
    std::tuple<int,int,int> tileBounds;
    float cam_pos[3];
  };
  CamSetup prepareCam(Camera& cam, int step);
  void fullIteration(Camera& cam, int step, MTensor &gt, float ssimWeight);
  MTensor render(Camera& cam, int step);

  MTensor means;
  MTensor scales;
  MTensor quats;
  MTensor featuresDc;
  MTensor featuresRest;
  MTensor opacities;

  static constexpr int N_ADAM_GROUPS = 6;
  MTensor adam_exp_avg[N_ADAM_GROUPS];
  MTensor adam_exp_avg_sq[N_ADAM_GROUPS];
  int adam_step_count = 0;
  float adam_lr[N_ADAM_GROUPS] = {};
  float adam_beta1 = 0.9f, adam_beta2 = 0.999f, adam_eps = 1e-8f;
  float means_lr_init = 0, means_lr_final = 0;

  MTensor means_buf, scales_buf, quats_buf, featuresDc_buf, featuresRest_buf, opacities_buf;
  MTensor adam_exp_avg_buf[N_ADAM_GROUPS], adam_exp_avg_sq_buf[N_ADAM_GROUPS];
  int num_active = 0, buf_capacity = 0;
  void refreshViews();
  void ensureCapacity(int needed);

  MTensor densify_split_flag, densify_dup_flag;
  MTensor densify_split_prefix, densify_dup_prefix;
  MTensor densify_keep_flag, densify_keep_prefix;
  MTensor densify_block_totals;
  MTensor densify_compact_scratch;
  MTensor densify_random_samples;

  MTensor radii;
  int lastHeight;
  int lastWidth;

  MTensor xysGradNorm;
  MTensor visCounts;
  MTensor max2DSize;

  MTensor backgroundColor;

  /// Trains against a random colour behind the splats instead of a fixed one. Every photo pixel is
  /// covered, so a splat that lets the background show through is penalised by a different amount each
  /// step: haze and floaters become expensive and surfaces turn opaque. About +0.3 dB on held-out photos.
  bool wantPoseGradient = false;   // set by the trainer for the next step
  /// Warp each training photo through its own table while training, from `calibWarpStart` (msplat_set_calib_warp).
  bool calibWarp = false;
  int calibWarpStart = 1000;
  /// Densification rounds delete splats fainter than this.
  float cullAlpha = 0.1f;
  /// The positions' rate (from, to at the last step), the rotations' and the base colours'.
  void setLearningRates(float means, float meansFinal, float quats, float featuresDc);
  int warpCamera = -1;   // the training camera of the next step, set by the trainer; -1 for none
  MTensor calibTable;    // training cameras x kCalibGrid x kCalibGrid x 2 offsets, in units of the focal length
  static constexpr int kCalibGrid = 9;
  /// Correct each training photo's render for its exposure and colour, whole-photo and locally, fitted while training
  /// (msplat_set_ppisp), so the phone's changing exposure, white balance and tone mapping stop leaving floaters.
  bool colourCorrection = false;
  /// Every training photo's whole-photo set (cameras x 9) and grid of sets (cameras x kPpGridD x kPpGridH x kPpGridW x 9),
  /// and their AdaGrad sums; made at the first corrected step.
  MTensor ppPhotos, ppPhotoAcc, ppGrids, ppGridAcc;
  /// What stepping up to a larger image costs per extra pixel (see kBytesPerExtraPixel), with the correction's images.
  int64_t bytesPerExtraPixel() const;
  bool randomBackground = false;
  MTensor backgroundRing;   // 256 colours; step n uses slot n % 256
  int backgroundSlot = 0;
  MTensor window2d;  // SSIM window (11,11) f32

  int numCameras;
  int numDownscales;
  int resolutionSchedule;
  int shDegree;
  int shDegreeInterval;
  int refineEvery;
  int warmupLength;
  int resetAlphaEvery;
  int stopSplitAt;
  float densifyGradThresh;
  float densifySizeThresh;
  int stopScreenSizeAt;
  float splitScreenSize;
  int maxSteps;
  bool keepCrs;

  /// Densification stops once this many Gaussians exist (0 = no limit). Bounds memory: each round
  /// reserves buffers for three times the current count.
  int maxGaussians = 0;

  /// Set once the device could not take the next growth of the splat buffers. Densification stays
  /// off after that, so training finishes with the splats it has instead of being killed.
  bool memoryStopped = false;

  /// Pixels of a full-size training view. The buffers behind rendering and the loss grow with the image size when
  /// training steps up a resolution stage (about 650 bytes per pixel: +1.3 GB from 960x720 to 1920x1440 on an
  /// iPhone, 3.36 GB in use against the 3.38 GB that killed an earlier run), so the governor keeps that much free.
  int64_t fullPixels = 0;

  /// Smallest divisor of the image size training may use. 1 until the device turns out not to have the memory for
  /// the next larger image (see afterTrain), after which the run finishes at the size it is at.
  int holdDownscale = 1;

  /// Object mode: a sphere (in the dataset's world frame) around the subject. Splats inside split at
  /// `subjectInsideScale` times the usual gradient threshold; outside, `subjectOutsideScale` times it,
  /// or not at all when that is <= 0. Radius 0 turns it off.
  float subjectCenter[3] = {0, 0, 0};
  float subjectRadius = 0;
  float subjectInsideScale = 1;
  float subjectOutsideScale = 1;

  /// Total weight of an L1 pull on every splat's opacity (spread over the splats, at least 50k of them). It only matters for
  /// splats the photos give almost no gradient, which it fades until they are culled. 0 = off.
  float opacityReg = 0;

  /// Splats longer than this many times their middle axis are shortened at every refine step. A needle along a
  /// thin ridge (the rim of a bowl) reaches past the real edge into the background, where nothing in the photos
  /// pulls it back; in a viewer it shows as hair. 0 = no limit.
  float maxAnisotropy = 0;
  int anisotropyReports = 0;
  void limitAnisotropy();

  /// No axis of a splat may exceed this many scene units (metres for a capture; 0 = no limit), checked at every refine
  /// step. A splat far from the cameras gets almost no gradient once densification has stopped, so it can keep
  /// growing: one run ended with splats of 2 to 5 m that show up when the camera pulls out of the scene.
  float maxSplatSize = 0;

  float scale;
  float translation[3] = {};
};

#endif
