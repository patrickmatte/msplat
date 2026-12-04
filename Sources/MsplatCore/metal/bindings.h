#ifndef MSPLAT_BINDINGS_H
#define MSPLAT_BINDINGS_H

#include <tuple>
#include "metal_tensor.hpp"

// Release all cached GPU tensors (call before exit to prevent GPU memory leak)
void cleanup_msplat_metal();

// Returns the Metal device used by the msplat context (void* in C++, id<MTLDevice> in ObjC++)
#ifdef __OBJC__
id<MTLDevice> msplat_device();
#else
void* msplat_device();
#endif

// GPU tensor allocation (callable from C++ — delegates to Metal device)
MTensor gpu_zeros(std::vector<int64_t> shape, DType dtype);
MTensor gpu_empty(std::vector<int64_t> shape, DType dtype);

// Commit current command buffer (non-blocking)
void msplat_commit();

// Synchronize (commit + wait for completion)
void msplat_gpu_sync();

// GPU timing — non-invasive, uses completion handlers on committed CBs
void msplat_enable_gpu_timing(bool enable);
// Drains accumulated GPU times (ms per CB) into the provided vector. Thread-safe.
void msplat_drain_gpu_times(std::vector<double>& out);
// Drains per-stage GPU times. stage_times must be an array of N_STAGES vectors.
void msplat_drain_stage_times(std::vector<double> stage_times[], int max_stages, int& n_stages,
                              const char** stage_names);

// Render-only forward pass (no loss computation)
// Returns: out_img (H, W, 3) as MTensor
MTensor msplat_render(
    int num_points, MTensor &means3d, MTensor &scales, float glob_scale,
    MTensor &quats, MTensor &viewmat, MTensor &projmat,
    float fx, float fy, float cx, float cy,
    unsigned img_height, unsigned img_width,
    const std::tuple<int, int, int> tile_bounds, float clip_thresh,
    unsigned degree, unsigned degrees_to_use, float cam_pos[3],
    MTensor &features_dc, MTensor &features_rest,
    MTensor &opacities, MTensor &background
);

// Fused forward + backward + Adam + grad_stats in one encoder
// Returns: (radii [N], loss_value float)
std::tuple<MTensor, float> msplat_train_step(
    int num_points, MTensor &means3d, MTensor &scales, float glob_scale,
    MTensor &quats, MTensor &viewmat, MTensor &projmat,
    float fx, float fy, float cx, float cy,
    unsigned img_height, unsigned img_width,
    const std::tuple<int, int, int> tile_bounds, float clip_thresh,
    unsigned degree, unsigned degrees_to_use, float cam_pos[3],
    MTensor &features_dc, MTensor &features_rest,
    MTensor &opacities, MTensor &background,
    MTensor &gt, MTensor &window2d, float ssim_weight,
    float loss_inv_n, int features_rest_bases,
    int num_adam_groups,
    MTensor adam_params[], MTensor adam_exp_avg[], MTensor adam_exp_avg_sq[],
    float adam_step_sizes[], float adam_bc2_sqrts[],
    float adam_beta1, float adam_beta2, float adam_eps,
    MTensor &vis_counts, MTensor &xys_grad_norm, MTensor &max_2d_size,
    float inv_max_dim
);

void msplat_set_opacity_reg(float perSplatWeight);
/// Asks the next train step to also compute the gradient of the loss with respect to the camera pose.
void msplat_request_pose_gradient(bool on, const float pivot[3]);
/// Waits for the GPU and returns [shift xyz, rotation xyz] of that gradient; false when none was computed.
bool msplat_read_pose_gradient(float out[6]);
void msplat_set_background_offset(size_t bytes);
// The next training step warps its photo through `table` (cameras x grid x grid x 2 floats, offsets in units of the
// focal length) at camera `camera`, and fits that camera's rows; off = no warp.
void msplat_set_calib_warp(bool on, MTensor* table, int camera, int grid);
// The colour correction (TrainingConfig.colourCorrection): each photo's bilateral grid of nine-number sets is
// kPpGridW x kPpGridH across the photo and kPpGridD brightness levels; AdaGrad rates for the grids and the whole-photo
// sets, the grids' smoothness weight, and the photo brightness over which the correction fades out (its highlights).
constexpr uint32_t kPpGridW = 16, kPpGridH = 16, kPpGridD = 8;
constexpr float kPpRateGrid = 0.04f, kPpRatePhoto = 0.1f, kPpSmoothness = 10.0f, kPpFadeFrom = 0.7f, kPpFadeTo = 0.9f;
// The next training step corrects its render by photo `camera`'s whole-photo set in `photos` (count x 9: exposure, then
// eight chromaticity latents) and then its grid in `grids` (count x kPpGridD x kPpGridH x kPpGridW x 9) before the loss,
// and fits them (AdaGrad sums in photo_acc and grid_acc); off = no correction.
void msplat_set_ppisp(bool on, MTensor* photos, MTensor* photo_acc, MTensor* grids, MTensor* grid_acc, int camera, int count);
void msplat_set_subject_region(const float centre[3], float radius, float insideScale, float outsideScale);

int msplat_densify(
    int N, int buf_capacity,
    float grad_thresh, float size_thresh, float screen_thresh, int check_screen,
    float cull_alpha_thresh, float cull_scale_thresh, float cull_screen_size, int check_huge,
    MTensor &xys_grad_norm, MTensor &vis_counts, MTensor &max_2d_size,
    float half_max_dim,
    MTensor &means_buf, MTensor &scales_buf, MTensor &quats_buf,
    MTensor &featuresDc_buf, MTensor &featuresRest_buf, MTensor &opacities_buf,
    int fr_stride,
    MTensor adam_exp_avg_buf[], MTensor adam_exp_avg_sq_buf[],
    MTensor &split_flag, MTensor &dup_flag,
    MTensor &split_prefix, MTensor &dup_prefix,
    MTensor &keep_flag, MTensor &keep_prefix,
    MTensor &block_totals, MTensor &compact_scratch,
    MTensor &random_samples,
    int pre_cull_count = 0
);

/// The population a densification would have before culling, N + 2 * splits + dups, and the number of splits.
int msplat_densify_count(
    int N,
    float grad_thresh, float size_thresh, float screen_thresh, int check_screen,
    MTensor &xys_grad_norm, MTensor &vis_counts, MTensor &max_2d_size,
    float half_max_dim,
    MTensor &means_buf, MTensor &scales_buf,
    MTensor &split_flag, MTensor &dup_flag,
    MTensor &split_prefix, MTensor &dup_prefix,
    MTensor &block_totals,
    int* out_splits
);

#endif
