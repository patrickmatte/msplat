#import "bindings.h"
#define BLOCK_X 16
#define BLOCK_Y 16

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <chrono>
#import <dlfcn.h>
#import <unordered_map>
#import <functional>
#import <array>
#import <mutex>
#import <mach/mach_time.h>

// GPU profiling infrastructure.
// PROFILE_GPU=1: per-CB total GPU time via completion handlers.
// PROFILE_STAGES=1: per-stage GPU time via Metal timestamp counters + separate encoders.
// Weight of the opacity L1 regulariser, per splat (set by the trainer each step).
// Where in the background buffer the colour for this step is (the trainer keeps a ring of them, so a step
// still waiting on the GPU keeps its own colour).
static size_t g_background_offset = 0;
// Camera pose gradient: when on, the train step also sums the splats' gradients into a per-threadgroup
// buffer (read back with msplat_read_pose_gradient).
static bool g_pose_gradient_on = false;
static float g_pose_pivot[4] = {0, 0, 0, 0};
static MTensor g_pose_partial;
static uint32_t g_pose_groups = 0;
static float g_opacity_reg = 0;

static bool g_gpu_timing_enabled = false;
static bool g_gpu_timing_checked = false;
static std::mutex g_gpu_timing_mutex;
static std::vector<double> g_gpu_times_ms;

// Per-stage profiling
static bool g_profile_stages = false;
static bool g_profile_stages_checked = false;

// Stage names for training pipeline
static const char* g_train_stage_names[] = {
    "blit_zero", "proj_sh_fwd", "prefix_sort_pack", "rast_fwd",
    "loss_fwd_bwd", "rast_bwd", "proj_sh_bwd_adam", "grad_stats"
};
static constexpr int N_TRAIN_STAGES = 8;

static std::mutex g_stage_timing_mutex;
// Per-stage accumulated times (ms), indexed by stage
static std::vector<double> g_stage_times[N_TRAIN_STAGES];
static int g_stage_report_count = 0;

struct MetalContext {
    id<MTLDevice>       device;
    id<MTLCommandQueue> queue;
    dispatch_queue_t d_queue;

    // Command buffer lifecycle using MPSCommandBuffer for commitAndContinue support.
    MPSCommandBuffer* _currentCB = nil;

    id<MTLCommandBuffer> getCommandBuffer() {
        if (!_currentCB) {
            _currentCB = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
            [_currentCB retain];
        }
        return _currentCB;
    }
    void commitCB() {
        if (_currentCB) {
            if (g_gpu_timing_enabled) {
                [_currentCB addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                    double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                    if (gpu_ms > 0) {
                        std::lock_guard<std::mutex> lock(g_gpu_timing_mutex);
                        g_gpu_times_ms.push_back(gpu_ms);
                    }
                }];
            }
            [_currentCB commitAndContinue];
        }
    }
    void syncCB() {
        if (_currentCB) {
            [_currentCB commit];
            [_currentCB waitUntilCompleted];
            [_currentCB release];
            _currentCB = nil;
        }
    }

    // Per-stage GPU timestamp profiling (Metal counter sample buffer)
    id<MTLCounterSampleBuffer> counterSampleBuffer;
    bool counterSamplingAvailable = false;
    double ticksToMs = 0.0;  // conversion factor from GPU ticks to milliseconds

    void initCounterSampling() {
        // Need 2 samples per stage (start + end)
        NSUInteger sampleCount = N_TRAIN_STAGES * 2;

        // Find timestamp counter set
        id<MTLCounterSet> timestampSet = nil;
        for (id<MTLCounterSet> cs in device.counterSets) {
            if ([[cs name] isEqualToString:MTLCommonCounterSetTimestamp]) {
                timestampSet = cs;
                break;
            }
        }
        if (!timestampSet) {
            fprintf(stderr, "PROFILE_STAGES: MTLCommonCounterSetTimestamp not available\n");
            return;
        }

        // Check if stage boundary sampling is supported (guaranteed on Apple Silicon)
        if (![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            fprintf(stderr, "PROFILE_STAGES: AtStageBoundary sampling not supported\n");
            return;
        }

        MTLCounterSampleBufferDescriptor *desc = [MTLCounterSampleBufferDescriptor new];
        desc.counterSet = timestampSet;
        desc.sampleCount = sampleCount;
        desc.storageMode = MTLStorageModeShared;
        desc.label = @"msplat stage profiling";

        NSError *error = nil;
        counterSampleBuffer = [device newCounterSampleBufferWithDescriptor:desc error:&error];
        if (!counterSampleBuffer) {
            fprintf(stderr, "PROFILE_STAGES: Failed to create counter sample buffer: %s\n",
                    error.localizedDescription.UTF8String);
            return;
        }

        // Compute ticks-to-ms conversion (Apple Silicon: mach_absolute_time units)
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        ticksToMs = (double)tb.numer / (double)tb.denom / 1e6;

        counterSamplingAvailable = true;
        fprintf(stderr, "PROFILE_STAGES: GPU timestamp profiling enabled (%lu sample slots)\n",
                (unsigned long)sampleCount);
    }

    // Forward pipeline kernels
    id<MTLComputePipelineState> project_and_sh_forward_kernel_cpso;
    id<MTLComputePipelineState> nd_rasterize_forward_kernel_cpso;
    // Tile-local sorting
    id<MTLComputePipelineState> scatter_to_prealloc_bins_kernel_cpso;
    id<MTLComputePipelineState> bitonic_sort_per_tile_kernel_cpso;
    // Prefix sum
    id<MTLComputePipelineState> prefix_sum_kernel_cpso;
    id<MTLComputePipelineState> block_reduce_kernel_cpso;
    id<MTLComputePipelineState> block_scan_propagate_kernel_cpso;
    // Depth-chunked rasterization
    id<MTLComputePipelineState> rasterize_forward_chunked_kernel_cpso;
    id<MTLComputePipelineState> rasterize_forward_merge_kernel_cpso;
    id<MTLComputePipelineState> compute_chunk_prefix_suffix_kernel_cpso;
    id<MTLComputePipelineState> rasterize_backward_chunked_kernel_cpso;
    id<MTLComputePipelineState> rasterize_backward_kernel_cpso;
    // Separable SSIM loss kernels
    id<MTLComputePipelineState> ssim_fwd_kernel_cpso;
    id<MTLComputePipelineState> ssim_bwd_kernel_cpso;
    id<MTLComputePipelineState> calib_warp_forward_kernel_cpso, calib_warp_accumulate_kernel_cpso, calib_warp_update_kernel_cpso;
    id<MTLComputePipelineState> ppisp_prepare_kernel_cpso, ppisp_forward_kernel_cpso, ppisp_backward_kernel_cpso,
        ppisp_grid_gradient_kernel_cpso, ppisp_grids_update_kernel_cpso, ppisp_photo_update_kernel_cpso;
    id<MTLComputePipelineState> pose_grad_reduce_kernel_cpso;
    // Backward pipeline kernels
    id<MTLComputePipelineState> project_and_sh_backward_kernel_cpso;
    id<MTLComputePipelineState> fused_adam_kernel_cpso;
    id<MTLComputePipelineState> accumulate_grad_stats_kernel_cpso;
    // GPU densification kernels
    id<MTLComputePipelineState> densify_classify_kernel_cpso;
    id<MTLComputePipelineState> densify_append_split_kernel_cpso;
    id<MTLComputePipelineState> densify_append_dup_kernel_cpso;
    id<MTLComputePipelineState> densify_cull_classify_kernel_cpso;
    id<MTLComputePipelineState> compact_scatter_kernel_cpso;
    id<MTLComputePipelineState> compact_copy_back_kernel_cpso;
};

// Explicit metallib path (set by Swift/Python wrappers before first use)
static char* g_metallib_path = NULL;

extern "C" void msplat_set_metallib_path(const char* path) {
    free(g_metallib_path);
    g_metallib_path = path ? strdup(path) : NULL;
}

MetalContext* init_msplat_metal_context() {
    MetalContext* ctx = (MetalContext*)malloc(sizeof(MetalContext));
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();

    ctx->device = device;
    ctx->queue  = [ctx->device newCommandQueue];
    ctx->d_queue = dispatch_queue_create("com.msplat.metal", DISPATCH_QUEUE_SERIAL);

    // Find precompiled metallib: explicit path (XCFramework/Python) or auto-discover
    NSError *error = nil;
    id<MTLLibrary> metal_library = nil;

    if (g_metallib_path) {
        // Explicit path (set by XCFramework / Swift wrapper)
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:g_metallib_path]];
        metal_library = [device newLibraryWithURL:url error:&error];
    } else {
        // Auto-discover default.metallib next to this library or the executable
        NSFileManager *fm = [NSFileManager defaultManager];

        // 1. Next to this shared library (Python .so / linked .a)
        Dl_info dl_info;
        if (dladdr((void*)init_msplat_metal_context, &dl_info) && dl_info.dli_fname) {
            NSString *dir = [[NSString stringWithUTF8String:dl_info.dli_fname] stringByDeletingLastPathComponent];
            NSString *path = [dir stringByAppendingPathComponent:@"default.metallib"];
            if ([fm fileExistsAtPath:path]) {
                metal_library = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
            }
        }
        // 2. Next to the main executable (CLI build)
        if (!metal_library) {
            NSString *dir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
            NSString *path = [dir stringByAppendingPathComponent:@"default.metallib"];
            if (dir && [fm fileExistsAtPath:path]) {
                metal_library = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
            }
        }
    }

    if (!metal_library) {
        fprintf(stderr, "msplat: failed to load metallib: %s\n",
                error ? [[error description] UTF8String] : "default.metallib not found");
        free(ctx);
        return NULL;
    }

    auto load = [&](NSString* name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [metal_library newFunctionWithName:name];
        if (!fn) {
            fprintf(stderr, "msplat: kernel not found: %s\n", [name UTF8String]);
            return nil;
        }
        id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithFunction:fn error:&error];
        [fn release];
        if (error) {
            fprintf(stderr, "msplat: failed to create pipeline for %s: %s\n",
                    [name UTF8String], [[error description] UTF8String]);
        }
        return pso;
    };

    // Forward pipeline
    ctx->project_and_sh_forward_kernel_cpso       = load(@"project_and_sh_forward_kernel");
    ctx->nd_rasterize_forward_kernel_cpso         = load(@"nd_rasterize_forward_kernel");
    // Tile-local sorting
    ctx->scatter_to_prealloc_bins_kernel_cpso      = load(@"scatter_to_prealloc_bins_kernel");
    ctx->bitonic_sort_per_tile_kernel_cpso        = load(@"bitonic_sort_per_tile_kernel");
    // Prefix sum
    ctx->prefix_sum_kernel_cpso                   = load(@"prefix_sum_kernel");
    ctx->block_reduce_kernel_cpso                 = load(@"block_reduce_kernel");
    ctx->block_scan_propagate_kernel_cpso         = load(@"block_scan_propagate_kernel");
    // Depth-chunked rasterization
    ctx->rasterize_forward_chunked_kernel_cpso    = load(@"rasterize_forward_chunked_kernel");
    ctx->rasterize_forward_merge_kernel_cpso      = load(@"rasterize_forward_merge_kernel");
    ctx->compute_chunk_prefix_suffix_kernel_cpso  = load(@"compute_chunk_prefix_suffix_kernel");
    ctx->rasterize_backward_chunked_kernel_cpso   = load(@"rasterize_backward_chunked_kernel");
    ctx->rasterize_backward_kernel_cpso           = load(@"rasterize_backward_kernel");
    // Separable SSIM loss
    ctx->ssim_fwd_kernel_cpso                     = load(@"ssim_fwd_kernel");
    ctx->ssim_bwd_kernel_cpso                     = load(@"ssim_bwd_kernel");
    ctx->calib_warp_forward_kernel_cpso           = load(@"calib_warp_forward_kernel");
    ctx->calib_warp_accumulate_kernel_cpso        = load(@"calib_warp_accumulate_kernel");
    ctx->calib_warp_update_kernel_cpso            = load(@"calib_warp_update_kernel");
    ctx->ppisp_prepare_kernel_cpso                = load(@"ppisp_prepare_kernel");
    ctx->ppisp_forward_kernel_cpso                = load(@"ppisp_forward_kernel");
    ctx->ppisp_backward_kernel_cpso               = load(@"ppisp_backward_kernel");
    ctx->ppisp_grid_gradient_kernel_cpso          = load(@"ppisp_grid_gradient_kernel");
    ctx->ppisp_grids_update_kernel_cpso           = load(@"ppisp_grids_update_kernel");
    ctx->ppisp_photo_update_kernel_cpso           = load(@"ppisp_photo_update_kernel");
    ctx->pose_grad_reduce_kernel_cpso             = load(@"pose_grad_reduce_kernel");
    // Backward pipeline
    ctx->project_and_sh_backward_kernel_cpso      = load(@"project_and_sh_backward_kernel");
    ctx->fused_adam_kernel_cpso                    = load(@"fused_adam_kernel");
    ctx->accumulate_grad_stats_kernel_cpso        = load(@"accumulate_grad_stats_kernel");
    // GPU densification
    ctx->densify_classify_kernel_cpso             = load(@"densify_classify_kernel");
    ctx->densify_append_split_kernel_cpso         = load(@"densify_append_split_kernel");
    ctx->densify_append_dup_kernel_cpso           = load(@"densify_append_dup_kernel");
    ctx->densify_cull_classify_kernel_cpso        = load(@"densify_cull_classify_kernel");
    ctx->compact_scatter_kernel_cpso              = load(@"compact_scatter_kernel");
    ctx->compact_copy_back_kernel_cpso            = load(@"compact_copy_back_kernel");

    [metal_library release];

    // Initialize counter sampling if PROFILE_STAGES is set
    ctx->counterSampleBuffer = nil;
    ctx->counterSamplingAvailable = false;
    ctx->ticksToMs = 0.0;
    if (std::getenv("PROFILE_STAGES")) {
        g_profile_stages = true;
        g_profile_stages_checked = true;
        ctx->initCounterSampling();
    }

    return ctx;
}

MetalContext* get_global_context() {
    static MetalContext* ctx = NULL;
    if (ctx == NULL) {
        ctx = init_msplat_metal_context();
    }
    return ctx;
}



#define ENC_SCALAR(encoder, x, i) [encoder setBytes:&x length:sizeof(x) atIndex:i]
#define ENC_ARRAY(encoder, x, i) [encoder setBytes:x length:sizeof(x) atIndex:i]
#define ENC_BUF(encoder, x, i) [encoder setBuffer:x.buffer() offset:0 atIndex:i]

id<MTLDevice> msplat_device() {
    return get_global_context()->device;
}

MTensor gpu_zeros(std::vector<int64_t> shape, DType dtype) {
    return mtensor_zeros(get_global_context()->device, std::move(shape), dtype);
}

MTensor gpu_empty(std::vector<int64_t> shape, DType dtype) {
    return mtensor_empty(get_global_context()->device, std::move(shape), dtype);
}

void msplat_commit() {
    if (!g_gpu_timing_checked) {
        g_gpu_timing_enabled = std::getenv("PROFILE_GPU") != nullptr;
        g_gpu_timing_checked = true;
    }
    get_global_context()->commitCB();
}

void msplat_gpu_sync() {
    get_global_context()->syncCB();
}

void msplat_enable_gpu_timing(bool enable) {
    g_gpu_timing_enabled = enable;
    g_gpu_timing_checked = true;
}

void msplat_drain_gpu_times(std::vector<double>& out) {
    std::lock_guard<std::mutex> lock(g_gpu_timing_mutex);
    out = std::move(g_gpu_times_ms);
    g_gpu_times_ms.clear();
}

void msplat_drain_stage_times(std::vector<double> stage_times[], int max_stages, int& n_stages,
                              const char** stage_names) {
    std::lock_guard<std::mutex> lock(g_stage_timing_mutex);
    n_stages = std::min(max_stages, N_TRAIN_STAGES);
    for (int i = 0; i < n_stages; i++) {
        stage_times[i] = std::move(g_stage_times[i]);
        g_stage_times[i].clear();
        stage_names[i] = g_train_stage_names[i];
    }
}

#define RAST_BLOCK_X 8
#define RAST_BLOCK_Y 8

// Cached buffer pool — all intermediate GPU buffers are reused across iterations.
// Sizes only change at densification (every 100 steps); between densifications
// this eliminates all per-iteration GPU allocations.
// The calibration warp of the next training step (msplat_set_calib_warp).
static bool g_cw_on = false;
static MTensor* g_cw_table = nullptr;
static int g_cw_camera = 0, g_cw_grid = 9;
static MTensor* g_loss_gt = nullptr;   // the photo the loss of the step being encoded reads
struct CalibWarpParams { uint32_t width, height, grid; float fx, fy, inv_n_scale; };
// The colour correction of the next training step (msplat_set_ppisp): every photo's whole-photo set and grid of sets
// with their AdaGrad sums, this step's photo and the number of photos. The grid size, rates and fade are the method's.
static bool g_pp_on = false;
static MTensor *g_pp_photos = nullptr, *g_pp_photo_acc = nullptr, *g_pp_grids = nullptr, *g_pp_grid_acc = nullptr;
static int g_pp_camera = 0, g_pp_count = 0;
struct PpispParams { uint32_t width, height, gw, gh, gd, photos, camera; float lr_grid, lr_photo, tv, fade_lo, fade_hi; };

struct FusedTensorCache {
    int fwd_num_points = 0, img_height = 0, img_width = 0, num_tiles = 0;
    int64_t capacity = 0;
    int bwd_num_points = 0, features_rest_bases = 0;
    // The per-splat buffers are made 12% larger than the count needs and kept while the count changes within that room.
    // Reallocating all of them at every densification round (100 steps) made the phone's footprint creep up by about
    // 28 MB a round (350 MB over a 7K run) even though the old buffers were released; the kernels take the count as an
    // argument, so a larger buffer does no harm.
    int fwd_allocated = 0, bwd_allocated = 0;

    // Forward intermediates
    MTensor xys, depths, radii_out, conics, num_tiles_hit, colors, aabb;
    MTensor gaussian_ids;
    MTensor packed_xy_opac, packed_conic, packed_rgb;
    MTensor out_img, final_Ts, final_idx;
    MTensor ssim_deriv;   // the SSIM loss's derivative fields, 9 floats a pixel (ssim_fwd_kernel)
    MTensor tile_bins, loss_sum;
    // Calibration warp: the warped photo, and the Gauss-Newton sums of the table points.
    MTensor cw_warped, cw_acc;
    // Colour correction: the render after the whole-photo set and after the grid, every node's homography and its
    // derivatives (the whole photo's last), and this step's gradient sums.
    MTensor pp_c1, pp_c2, pp_node_H, pp_node_dH, pp_node_grad, pp_photo_grad, pp_grid_grad;
    int cw_height = 0, cw_width = 0, cw_grid = 0;

    // Tile-local sorting buffers
    MTensor tile_offsets, tile_scatter_counters;
    MTensor prealloc_bins;  // [num_tiles × MAX_TILE_ELEMS] uint64 — pre-allocated per-tile bins

    // Multi-threadgroup prefix sum temp buffer
    MTensor block_totals;

    // Intersection overflow detection
    MTensor overflow_flag;
    int64_t capacity_multiplier = 64;

    // Depth-chunked rasterization buffers
    uint32_t current_K_max = 1;
    int chunk_K_max = 0;
    int chunk_img_height = 0, chunk_img_width = 0;
    MTensor chunk_T, chunk_C, chunk_final_idx;
    MTensor prefix_T, after_C;

    // Backward gradient accumulators
    MTensor v_rendered;
    MTensor v_xy, v_conic, v_colors_rast, v_opacity, v_depth;
    MTensor v_mean3d, v_scale, v_quat, v_features_dc, v_features_rest;

    void ensure_forward(int np, int64_t cap, int ih, int iw, int nt,
                        id<MTLDevice> dev) {
        if (np != fwd_num_points) {
            fwd_num_points = np;
            if (np > fwd_allocated) {
                const int64_t n = np + np / 8;
                fwd_allocated = (int)n;
                xys = mtensor_empty(dev, {n, 2}, DType::Float32);
                depths = mtensor_empty(dev, {n}, DType::Float32);
                radii_out = mtensor_empty(dev, {n}, DType::Int32);
                conics = mtensor_empty(dev, {n, 3}, DType::Float32);
                num_tiles_hit = mtensor_empty(dev, {n}, DType::Int32);
                colors = mtensor_empty(dev, {n, 3}, DType::Float32);
                aabb = mtensor_empty(dev, {n, 2}, DType::Float32);
                block_totals = mtensor_empty(dev, {(n + 1023) / 1024}, DType::Int32);
            }
        }
        if (cap != capacity) {
            capacity = cap;
            gaussian_ids = mtensor_empty(dev, {cap}, DType::Int32);
            packed_xy_opac = mtensor_empty(dev, {cap, 3}, DType::Float32);
            packed_conic = mtensor_empty(dev, {cap, 3}, DType::Float32);
            packed_rgb = mtensor_empty(dev, {cap, 3}, DType::Float32);
        }
        if (ih != img_height || iw != img_width) {
            img_height = ih; img_width = iw;
            out_img = mtensor_empty(dev, {ih, iw, 3}, DType::Float32);
            final_Ts = mtensor_empty(dev, {ih, iw}, DType::Float32);
            final_idx = mtensor_empty(dev, {ih, iw}, DType::Int32);
            ssim_deriv = mtensor_empty(dev, {(int64_t)ih, (int64_t)iw, 9}, DType::Float32);
            v_rendered = mtensor_empty(dev, {ih, iw, 3}, DType::Float32);
        }
        if (nt != num_tiles) {
            num_tiles = nt;
            tile_bins = mtensor_empty(dev, {nt, 2}, DType::Int32);
            tile_offsets = mtensor_empty(dev, {nt}, DType::Int32);
            tile_scatter_counters = mtensor_empty(dev, {nt}, DType::Int32);
            prealloc_bins = mtensor_empty(dev, {(int64_t)nt * 2048}, DType::Int64);
        }
        if (!loss_sum.defined()) {
            loss_sum = mtensor_empty(dev, {1}, DType::Float32);
        }
        if (!overflow_flag.defined()) {
            overflow_flag = mtensor_empty(dev, {1}, DType::Int32);
        }
    }

    void ensure_chunks(int K, int ih, int iw, id<MTLDevice> dev) {
        if (K <= chunk_K_max && ih == chunk_img_height && iw == chunk_img_width) return;
        chunk_K_max = K;
        chunk_img_height = ih;
        chunk_img_width = iw;
        chunk_T = mtensor_empty(dev, {K, ih, iw}, DType::Float32);
        chunk_C = mtensor_empty(dev, {K, ih, iw, 3}, DType::Float32);
        chunk_final_idx = mtensor_empty(dev, {K, ih, iw}, DType::Int32);
        prefix_T = mtensor_empty(dev, {K, ih, iw}, DType::Float32);
        after_C = mtensor_empty(dev, {K, ih, iw, 3}, DType::Float32);
    }

    void ensure_backward(int np, int frb, id<MTLDevice> dev) {
        bwd_num_points = np;
        if (np > bwd_allocated || frb != features_rest_bases || !v_xy.defined()) {
            const int64_t n = np + np / 8;
            bwd_allocated = (int)n;
            features_rest_bases = frb;
            v_xy = mtensor_empty(dev, {n, 2}, DType::Float32);
            v_conic = mtensor_empty(dev, {n, 3}, DType::Float32);
            v_colors_rast = mtensor_empty(dev, {n, 3}, DType::Float32);
            v_opacity = mtensor_empty(dev, {n, 1}, DType::Float32);
            v_depth = mtensor_empty(dev, {n}, DType::Float32);
            v_mean3d = mtensor_empty(dev, {n, 3}, DType::Float32);
            v_scale = mtensor_empty(dev, {n, 3}, DType::Float32);
            v_quat = mtensor_empty(dev, {n, 4}, DType::Float32);
            v_features_dc = mtensor_empty(dev, {n, 3}, DType::Float32);
            v_features_rest = mtensor_empty(dev, {n, (int64_t)frb, 3}, DType::Float32);
        }
    }
};
static FusedTensorCache g_tcache;

void cleanup_msplat_metal() {
    g_tcache = FusedTensorCache{};
}

// Internal forward pipeline — used by both msplat_render and msplat_train_step.
// When compute_loss=false, gt/window2d/ssim_weight are ignored.
static void forward_pipeline(
    int num_points, MTensor &means3d, MTensor &scales, float glob_scale,
    MTensor &quats, MTensor &viewmat, MTensor &projmat,
    float fx, float fy, float cx, float cy,
    unsigned img_height, unsigned img_width,
    const std::tuple<int, int, int> tile_bounds, float clip_thresh,
    unsigned degree, unsigned degrees_to_use, float cam_pos[3],
    MTensor &features_dc, MTensor &features_rest,
    MTensor &opacities, MTensor &background,
    MTensor &gt, MTensor &window2d, float ssim_weight,
    bool compute_loss
) {
    MetalContext* ctx = get_global_context();
    int tile_bounds_x = std::get<0>(tile_bounds);
    int tile_bounds_y = std::get<1>(tile_bounds);
    int num_tiles = tile_bounds_x * tile_bounds_y;

    // --- Overflow check: detect per-tile or packed-output intersection overflow ---
    // Only warn once to avoid noisy output in very dense scenes.
    static bool overflow_warned = false;
    static int iter_count_oc = 0;
    iter_count_oc++;
    bool num_points_changed = (num_points != g_tcache.fwd_num_points && g_tcache.fwd_num_points > 0);
    if (!overflow_warned && g_tcache.overflow_flag.defined() && g_tcache.fwd_num_points > 0
        && (num_points_changed || (iter_count_oc % 100) == 1)) {
        ctx->syncCB();
        int32_t flag_val = *g_tcache.overflow_flag.data<int32_t>();
        if (flag_val > 0) {
            // Mostly in the early low-resolution stages, where each tile covers much of the scene. On a 501-view
            // room at full size about 3 of 2700 tiles overflowed, and doubling the limit changed held-out PSNR by
            // 0.02 dB, so it is reported once as information.
            fprintf(stderr, "[tiles] some image tiles are covered by more than 2048 splats; the extras are left out "
                    "of those tiles (expected while training at low resolution)\n");
            overflow_warned = true;
        }
    }
    int64_t capacity = std::min(
        (int64_t)num_points * g_tcache.capacity_multiplier,
        (int64_t)num_tiles * 2048
    );
    uint32_t channels = 3;

    // --- Cached buffer pool: only reallocate on dimension change (densification) ---
    g_tcache.ensure_forward(num_points, capacity, img_height, img_width, num_tiles, ctx->device);
    MTensor &xys = g_tcache.xys;
    MTensor &depths = g_tcache.depths;
    MTensor &radii_out = g_tcache.radii_out;
    MTensor &conics = g_tcache.conics;
    MTensor &num_tiles_hit = g_tcache.num_tiles_hit;
    MTensor &colors = g_tcache.colors;
    MTensor &aabb = g_tcache.aabb;
    MTensor &gaussian_ids = g_tcache.gaussian_ids;
    MTensor &tile_bins = g_tcache.tile_bins;
    MTensor &loss_sum = g_tcache.loss_sum;
    MTensor &packed_xy_opac = g_tcache.packed_xy_opac;
    MTensor &packed_conic = g_tcache.packed_conic;
    MTensor &packed_rgb = g_tcache.packed_rgb;
    MTensor &out_img = g_tcache.out_img;
    MTensor &final_Ts = g_tcache.final_Ts;
    MTensor &final_idx = g_tcache.final_idx;

    auto loss_img_size = std::make_shared<std::array<uint32_t, 2>>(std::array<uint32_t, 2>{img_width, img_height});

    // --- Constants (heap-allocated for Obj-C block) ---
    auto proj_intrins = std::make_shared<std::array<float, 4>>(std::array<float, 4>{fx, fy, cx, cy});
    auto proj_img_size = std::make_shared<std::array<uint32_t, 2>>(std::array<uint32_t, 2>{img_width, img_height});
    auto tile_bounds_arr = std::make_shared<std::array<uint32_t, 4>>(std::array<uint32_t, 4>{
        (uint32_t)tile_bounds_x, (uint32_t)tile_bounds_y,
        (uint32_t)std::get<2>(tile_bounds), 0xDEAD
    });
    auto cam_pos_arr = std::make_shared<std::array<float, 4>>(std::array<float, 4>{cam_pos[0], cam_pos[1], cam_pos[2], 0.0f});
    uint32_t num_points_u32 = (uint32_t)num_points;
    uint32_t capacity_u32 = (uint32_t)capacity;
    uint32_t prefix_N = (uint32_t)num_points;
    auto img_size_dim3 = std::make_shared<std::array<uint32_t, 4>>(std::array<uint32_t, 4>{img_width, img_height, 1, 0xDEAD});
    auto block_size_dim2 = std::make_shared<std::array<int32_t, 2>>(std::array<int32_t, 2>{RAST_BLOCK_X, RAST_BLOCK_Y});

    // Periodic diagnostic: print key dimensions for roofline analysis
    static int diag_count = 0;
    diag_count++;
    if (std::getenv("BENCHMARK") && (diag_count == 100 || diag_count == 500 || diag_count == 1500)) {
            fprintf(stderr, "\n=== Roofline Dimensions (iter %d) ===\n", diag_count);
            fprintf(stderr, "  num_points:     %d\n", num_points);
            fprintf(stderr, "  capacity:       %lld (= num_points * %lld)\n", (long long)capacity, (long long)g_tcache.capacity_multiplier);
            fprintf(stderr, "  img:            %u x %u = %u pixels\n", img_width, img_height, img_width * img_height);
            fprintf(stderr, "  tiles:          %d x %d = %d\n", tile_bounds_x, tile_bounds_y, num_tiles);
            fprintf(stderr, "  SH degree:      %u (bases: %u)\n", degree, (degree + 1) * (degree + 1));
            fprintf(stderr, "  features_rest:  [%lld x %lld x %lld]\n",
                (long long)features_rest.size(0), (long long)features_rest.size(1), (long long)features_rest.size(2));
            fprintf(stderr, "  sort:           tile-local (bitonic, max 2048/tile)\n");
            fprintf(stderr, "  sort buffer:    %.1f MB (sort_pairs)\n", (double)capacity * 8.0 / 1e6);
            fprintf(stderr, "  opacities:      [%lld]\n", (long long)opacities.size(0));
            fprintf(stderr, "===========================\n\n");
    }

    // Helper lambdas to encode each stage onto a given encoder
    auto encode_proj_sh = [&](id<MTLComputeCommandEncoder> enc) {
        NSUInteger tpg = MIN(ctx->project_and_sh_forward_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)num_points);
        [enc setComputePipelineState:ctx->project_and_sh_forward_kernel_cpso];
        ENC_SCALAR(enc, num_points_u32, 0);
        ENC_BUF(enc, means3d, 1); ENC_BUF(enc, scales, 2);
        ENC_SCALAR(enc, glob_scale, 3); ENC_BUF(enc, quats, 4);
        ENC_BUF(enc, viewmat, 5); ENC_BUF(enc, projmat, 6);
        [enc setBytes:proj_intrins->data() length:sizeof(*proj_intrins) atIndex:7];
        [enc setBytes:proj_img_size->data() length:sizeof(*proj_img_size) atIndex:8];
        [enc setBytes:tile_bounds_arr->data() length:sizeof(*tile_bounds_arr) atIndex:9];
        ENC_SCALAR(enc, clip_thresh, 10);
        ENC_BUF(enc, xys, 11); ENC_BUF(enc, depths, 12);
        ENC_BUF(enc, radii_out, 13); ENC_BUF(enc, conics, 14);
        ENC_BUF(enc, num_tiles_hit, 15);
        ENC_SCALAR(enc, degree, 16); ENC_SCALAR(enc, degrees_to_use, 17);
        [enc setBytes:cam_pos_arr->data() length:sizeof(*cam_pos_arr) atIndex:18];
        ENC_BUF(enc, features_dc, 19); ENC_BUF(enc, features_rest, 20);
        ENC_BUF(enc, colors, 21); ENC_BUF(enc, aabb, 22);
        // buffer 23 removed (was opacity-aware AABB, reverted)

        [enc dispatchThreads:MTLSizeMake(num_points, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    };

    auto encode_prefix_map = [&](id<MTLComputeCommandEncoder> enc) {
        uint32_t num_tiles_u32 = (uint32_t)num_tiles;
        // 1. scatter_to_prealloc_bins (replaces count_intersections + scatter_to_tiles)
        {
            NSUInteger tpg = MIN(ctx->scatter_to_prealloc_bins_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)num_points);
            [enc setComputePipelineState:ctx->scatter_to_prealloc_bins_kernel_cpso];
            ENC_SCALAR(enc, num_points_u32, 0); ENC_BUF(enc, xys, 1); ENC_BUF(enc, depths, 2);
            ENC_BUF(enc, radii_out, 3); ENC_BUF(enc, aabb, 4);
            [enc setBytes:tile_bounds_arr->data() length:sizeof(*tile_bounds_arr) atIndex:5];
            ENC_BUF(enc, g_tcache.tile_scatter_counters, 6);
            ENC_BUF(enc, g_tcache.prealloc_bins, 7);
            ENC_BUF(enc, g_tcache.overflow_flag, 8);
            [enc dispatchThreads:MTLSizeMake(num_points, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // 2. prefix_sum(tile_scatter_counters -> tile_offsets)
        {
            NSUInteger tg2 = MIN(ctx->prefix_sum_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)1024);
            [enc setComputePipelineState:ctx->prefix_sum_kernel_cpso];
            ENC_SCALAR(enc, num_tiles_u32, 0); ENC_BUF(enc, g_tcache.tile_scatter_counters, 1); ENC_BUF(enc, g_tcache.tile_offsets, 2);
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg2, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // 3. bitonic_sort_per_tile (reads prealloc_bins, writes packed + tile_bins)
        {
            [enc setComputePipelineState:ctx->bitonic_sort_per_tile_kernel_cpso];
            ENC_BUF(enc, g_tcache.tile_offsets, 0); ENC_BUF(enc, g_tcache.tile_scatter_counters, 1);
            ENC_BUF(enc, g_tcache.prealloc_bins, 2);
            ENC_BUF(enc, gaussian_ids, 3);
            ENC_SCALAR(enc, num_tiles_u32, 4);
            ENC_BUF(enc, xys, 5); ENC_BUF(enc, conics, 6);
            ENC_BUF(enc, colors, 7); ENC_BUF(enc, opacities, 8);
            ENC_BUF(enc, packed_xy_opac, 9); ENC_BUF(enc, packed_conic, 10); ENC_BUF(enc, packed_rgb, 11);
            ENC_BUF(enc, tile_bins, 12);
            ENC_SCALAR(enc, capacity_u32, 13);
            ENC_BUF(enc, g_tcache.overflow_flag, 14);
            [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    };

    // K_max for chunked rasterization — set after GPU readback
    uint32_t K_max = 1;
    constexpr uint32_t CHUNK_SIZE = 512;

    auto encode_rast_fwd_monolithic = [&](id<MTLComputeCommandEncoder> enc) {
        MTLSize num_tg = MTLSizeMake((img_width + RAST_BLOCK_X - 1) / RAST_BLOCK_X, (img_height + RAST_BLOCK_Y - 1) / RAST_BLOCK_Y, 1);
        MTLSize tg_size = MTLSizeMake(RAST_BLOCK_X, RAST_BLOCK_Y, 1);
        [enc setComputePipelineState:ctx->nd_rasterize_forward_kernel_cpso];
        [enc setBytes:tile_bounds_arr->data() length:sizeof(*tile_bounds_arr) atIndex:0];
        [enc setBytes:img_size_dim3->data() length:sizeof(*img_size_dim3) atIndex:1];
        ENC_SCALAR(enc, channels, 2); ENC_BUF(enc, tile_bins, 3);
        ENC_BUF(enc, packed_xy_opac, 4); ENC_BUF(enc, packed_conic, 5); ENC_BUF(enc, packed_rgb, 6);
        ENC_BUF(enc, final_Ts, 7); ENC_BUF(enc, final_idx, 8); ENC_BUF(enc, out_img, 9);
        [enc setBuffer:background.buffer() offset:g_background_offset atIndex:10];
        [enc setBytes:block_size_dim2->data() length:sizeof(*block_size_dim2) atIndex:11];
        [enc dispatchThreadgroups:num_tg threadsPerThreadgroup:tg_size];
    };

    auto encode_rast_fwd_chunked = [&](id<MTLComputeCommandEncoder> enc) {
        // Phase 1: dispatch forward chunked kernel — grid (tile_x, tile_y, K_max)
        uint32_t tile_x = (img_width + RAST_BLOCK_X - 1) / RAST_BLOCK_X;
        uint32_t tile_y = (img_height + RAST_BLOCK_Y - 1) / RAST_BLOCK_Y;
        uint32_t num_pix = img_width * img_height;
        auto img_sz_2 = std::make_shared<std::array<uint32_t, 2>>(std::array<uint32_t, 2>{img_width, img_height});
        MTLSize chunked_tg = MTLSizeMake(tile_x, tile_y, K_max);
        MTLSize tg_size = MTLSizeMake(RAST_BLOCK_X, RAST_BLOCK_Y, 1);
        [enc setComputePipelineState:ctx->rasterize_forward_chunked_kernel_cpso];
        [enc setBytes:tile_bounds_arr->data() length:sizeof(*tile_bounds_arr) atIndex:0];
        [enc setBytes:img_size_dim3->data() length:sizeof(*img_size_dim3) atIndex:1];
        ENC_SCALAR(enc, channels, 2); ENC_BUF(enc, tile_bins, 3);
        ENC_BUF(enc, packed_xy_opac, 4); ENC_BUF(enc, packed_conic, 5); ENC_BUF(enc, packed_rgb, 6);
        ENC_BUF(enc, g_tcache.chunk_T, 7); ENC_BUF(enc, g_tcache.chunk_C, 8); ENC_BUF(enc, g_tcache.chunk_final_idx, 9);
        ENC_SCALAR(enc, CHUNK_SIZE, 10); ENC_SCALAR(enc, K_max, 11);
        [enc setBytes:block_size_dim2->data() length:sizeof(*block_size_dim2) atIndex:12];
        [enc dispatchThreadgroups:chunked_tg threadsPerThreadgroup:tg_size];

        // Phase 2: merge kernel — one thread per pixel
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        NSUInteger merge_tpg = 256;
        [enc setComputePipelineState:ctx->rasterize_forward_merge_kernel_cpso];
        ENC_SCALAR(enc, num_pix, 0); ENC_SCALAR(enc, K_max, 1);
        ENC_BUF(enc, g_tcache.chunk_T, 2); ENC_BUF(enc, g_tcache.chunk_C, 3); ENC_BUF(enc, g_tcache.chunk_final_idx, 4);
        ENC_BUF(enc, final_Ts, 5); ENC_BUF(enc, final_idx, 6); ENC_BUF(enc, out_img, 7);
        [enc setBuffer:background.buffer() offset:g_background_offset atIndex:8];
        [enc setBytes:img_sz_2->data() length:sizeof(*img_sz_2) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(img_width, img_height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    };

    auto encode_rast_fwd = [&](id<MTLComputeCommandEncoder> enc) {
        if (K_max <= 1) {
            encode_rast_fwd_monolithic(enc);
        } else {
            encode_rast_fwd_chunked(enc);
        }
    };

    auto encode_loss_fwd = [&](id<MTLComputeCommandEncoder> enc) {
        // The SSIM loss's forward pass (its derivative fields are written too); whole 16x16 groups, as it needs.
        [enc setComputePipelineState:ctx->ssim_fwd_kernel_cpso];
        ENC_BUF(enc, out_img, 0); ENC_BUF(enc, gt, 1);
        [enc setBytes:loss_img_size->data() length:sizeof(*loss_img_size) atIndex:2];
        ENC_SCALAR(enc, ssim_weight, 3); ENC_BUF(enc, g_tcache.ssim_deriv, 4); ENC_BUF(enc, loss_sum, 5);
        [enc dispatchThreadgroups:MTLSizeMake((img_width + 15) / 16, (img_height + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    };

    // Zero cached buffers will be done inside the command encoder via blit.
    // (CPU memset would race with previous CB's GPU reads.)

    // Compute K_max conservatively from CPU-side data (no GPU sync needed).
    // avg_per_tile = capacity / num_tiles. Use 6x average to cover heavy-tailed
    // tile distributions. Overestimate is cheap: empty chunks early-exit immediately.
    // If the densest tile exceeds K_max * CHUNK_SIZE, those gaussians are silently
    // skipped — but 6x covers typical skew (measured max/avg ratio: ~1.5-2.5x).
    if (num_tiles >= 400) {
        // High-res: enough tiles for good GPU occupancy, skip chunking
        K_max = 1;
    } else {
        uint32_t avg_per_tile = (uint32_t)(capacity / std::max(1, num_tiles));
        uint32_t conservative_max = avg_per_tile * 6;  // 6x average — covers heavy-tailed distributions
        K_max = (conservative_max + CHUNK_SIZE - 1) / CHUNK_SIZE;
        if (K_max < 2) K_max = 2;
        uint32_t abs_max = (uint32_t)((capacity + CHUNK_SIZE - 1) / CHUNK_SIZE);
        if (K_max > abs_max) K_max = abs_max;
    }
    g_tcache.current_K_max = K_max;
    if (K_max > 1) {
        g_tcache.ensure_chunks(K_max, img_height, img_width, ctx->device);
    }

    {
        id<MTLCommandBuffer> command_buffer = ctx->getCommandBuffer();
        assert(command_buffer && "Failed to retrieve command buffer reference");

        dispatch_sync(ctx->d_queue, ^(){
            // Blit-zero buffers that accumulate across gaussians (must be GPU-side
            // to avoid racing with previous CB's reads on pipelined execution)
            id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
            // tile_bins written by sort kernel, tile_counts no longer used
            [blit fillBuffer:loss_sum.buffer() range:NSMakeRange(0, loss_sum.nbytes()) value:0];
            [blit fillBuffer:g_tcache.overflow_flag.buffer() range:NSMakeRange(0, g_tcache.overflow_flag.nbytes()) value:0];
            [blit fillBuffer:g_tcache.tile_scatter_counters.buffer() range:NSMakeRange(0, g_tcache.tile_scatter_counters.nbytes()) value:0];
            [blit endEncoding];

            id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
            assert(encoder && "Failed to create compute command encoder");

            encode_proj_sh(encoder);
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_prefix_map(encoder);
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_rast_fwd(encoder);
            if (compute_loss) {
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                encode_loss_fwd(encoder);
            }

            [encoder endEncoding];
        });
    }

    // All outputs are in g_tcache — no return needed
}

MTensor msplat_render(
    int num_points, MTensor &means3d, MTensor &scales, float glob_scale,
    MTensor &quats, MTensor &viewmat, MTensor &projmat,
    float fx, float fy, float cx, float cy,
    unsigned img_height, unsigned img_width,
    const std::tuple<int, int, int> tile_bounds, float clip_thresh,
    unsigned degree, unsigned degrees_to_use, float cam_pos[3],
    MTensor &features_dc, MTensor &features_rest,
    MTensor &opacities, MTensor &background
) {
    MTensor dummyGt, dummyWindow;
    forward_pipeline(num_points, means3d, scales, glob_scale,
        quats, viewmat, projmat, fx, fy, cx, cy,
        img_height, img_width, tile_bounds, clip_thresh,
        degree, degrees_to_use, cam_pos, features_dc, features_rest,
        opacities, background, dummyGt, dummyWindow, 0.0f, false);
    return g_tcache.out_img;
}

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
) {
    MetalContext* ctx = get_global_context();
    int tile_bounds_x = std::get<0>(tile_bounds);
    int tile_bounds_y = std::get<1>(tile_bounds);
    int num_tiles = tile_bounds_x * tile_bounds_y;

    // --- Overflow check: detect per-tile or packed-output intersection overflow ---
    // Only warn once to avoid noisy output in very dense scenes.
    static bool overflow_warned = false;
    static int iter_count_oc = 0;
    iter_count_oc++;
    bool num_points_changed = (num_points != g_tcache.fwd_num_points && g_tcache.fwd_num_points > 0);
    if (!overflow_warned && g_tcache.overflow_flag.defined() && g_tcache.fwd_num_points > 0
        && (num_points_changed || (iter_count_oc % 100) == 1)) {
        ctx->syncCB();
        int32_t flag_val = *g_tcache.overflow_flag.data<int32_t>();
        if (flag_val > 0) {
            // Mostly in the early low-resolution stages, where each tile covers much of the scene. On a 501-view
            // room at full size about 3 of 2700 tiles overflowed, and doubling the limit changed held-out PSNR by
            // 0.02 dB, so it is reported once as information.
            fprintf(stderr, "[tiles] some image tiles are covered by more than 2048 splats; the extras are left out "
                    "of those tiles (expected while training at low resolution)\n");
            overflow_warned = true;
        }
    }
    int64_t capacity = std::min(
        (int64_t)num_points * g_tcache.capacity_multiplier,
        (int64_t)num_tiles * 2048
    );
    uint32_t channels = 3;

    // --- Cached buffer pool ---
    g_tcache.ensure_forward(num_points, capacity, img_height, img_width, num_tiles, ctx->device);
    g_tcache.ensure_backward(num_points, features_rest_bases, ctx->device);

    MTensor &xys = g_tcache.xys;
    MTensor &depths = g_tcache.depths;
    MTensor &radii_out = g_tcache.radii_out;
    MTensor &conics = g_tcache.conics;
    MTensor &num_tiles_hit = g_tcache.num_tiles_hit;
    MTensor &colors = g_tcache.colors;
    MTensor &aabb = g_tcache.aabb;
    MTensor &gaussian_ids = g_tcache.gaussian_ids;
    MTensor &tile_bins = g_tcache.tile_bins;
    MTensor &loss_sum = g_tcache.loss_sum;
    MTensor &packed_xy_opac = g_tcache.packed_xy_opac;
    MTensor &packed_conic = g_tcache.packed_conic;
    MTensor &packed_rgb = g_tcache.packed_rgb;
    MTensor &out_img = g_tcache.out_img;
    MTensor &final_Ts = g_tcache.final_Ts;
    MTensor &final_idx = g_tcache.final_idx;

    MTensor &v_rendered = g_tcache.v_rendered;
    MTensor &v_xy = g_tcache.v_xy;
    MTensor &v_conic = g_tcache.v_conic;
    MTensor &v_colors_rast = g_tcache.v_colors_rast;
    MTensor &v_opacity = g_tcache.v_opacity;
    MTensor &v_depth = g_tcache.v_depth;
    MTensor &v_mean3d = g_tcache.v_mean3d;
    MTensor &v_scale = g_tcache.v_scale;
    MTensor &v_quat = g_tcache.v_quat;
    MTensor &v_features_dc = g_tcache.v_features_dc;
    MTensor &v_features_rest = g_tcache.v_features_rest;

    // Wire backward outputs as Adam grads (MTensor references for gradient buffers)
    auto adam_grads = std::make_shared<std::array<MTensor, 6>>(
        std::array<MTensor, 6>{v_mean3d, v_scale, v_quat, v_features_dc, v_features_rest, v_opacity});

    // --- Constants (heap-allocated for Obj-C block capture) ---
    auto loss_img_size = std::make_shared<std::array<uint32_t, 2>>(std::array<uint32_t, 2>{img_width, img_height});
    auto proj_intrins = std::make_shared<std::array<float, 4>>(std::array<float, 4>{fx, fy, cx, cy});
    auto proj_img_size = std::make_shared<std::array<uint32_t, 2>>(std::array<uint32_t, 2>{img_width, img_height});
    auto tile_bounds_arr = std::make_shared<std::array<uint32_t, 4>>(std::array<uint32_t, 4>{
        (uint32_t)tile_bounds_x, (uint32_t)tile_bounds_y,
        (uint32_t)std::get<2>(tile_bounds), 0xDEAD
    });
    auto cam_pos_arr = std::make_shared<std::array<float, 4>>(std::array<float, 4>{cam_pos[0], cam_pos[1], cam_pos[2], 0.0f});
    uint32_t num_points_u32 = (uint32_t)num_points;
    uint32_t capacity_u32 = (uint32_t)capacity;
    uint32_t prefix_N = (uint32_t)num_points;
    auto img_size_dim3 = std::make_shared<std::array<uint32_t, 4>>(std::array<uint32_t, 4>{img_width, img_height, 1, 0xDEAD});
    auto block_size_dim2 = std::make_shared<std::array<int32_t, 2>>(std::array<int32_t, 2>{RAST_BLOCK_X, RAST_BLOCK_Y});
    // tile_bounds for rasterize kernels must be 16x16 tile counts (tile_bins granularity)
    auto rast_tb = std::make_shared<std::array<uint32_t, 4>>(std::array<uint32_t, 4>{
        (img_width + 15u) / 16u,
        (img_height + 15u) / 16u, 1, 0xDEAD});
    auto rast_isz = std::make_shared<std::array<uint32_t, 2>>(std::array<uint32_t, 2>{img_width, img_height});
    auto proj_bwd_intr = std::make_shared<std::array<float, 4>>(std::array<float, 4>{fx, fy, cx, cy});
    auto proj_bwd_isz = std::make_shared<std::array<uint32_t, 2>>(std::array<uint32_t, 2>{img_width, img_height});

    // --- K_max for chunked rasterization ---
    uint32_t K_max = 1;
    constexpr uint32_t CHUNK_SIZE = 512;
    if (num_tiles >= 400) {
        K_max = 1;
    } else {
        uint32_t avg_per_tile = (uint32_t)(capacity / std::max(1, num_tiles));
        uint32_t conservative_max = avg_per_tile * 6;
        K_max = (conservative_max + CHUNK_SIZE - 1) / CHUNK_SIZE;
        if (K_max < 2) K_max = 2;
        uint32_t abs_max = (uint32_t)((capacity + CHUNK_SIZE - 1) / CHUNK_SIZE);
        if (K_max > abs_max) K_max = abs_max;
    }
    g_tcache.current_K_max = K_max;
    if (K_max > 1) {
        g_tcache.ensure_chunks(K_max, img_height, img_width, ctx->device);
    }

    uint32_t bwd_K_max = K_max;
    constexpr uint32_t BWD_CHUNK_SIZE = 512;

    // ========================== FORWARD ENCODE LAMBDAS ==========================

    auto encode_proj_sh = [&](id<MTLComputeCommandEncoder> enc) {
        NSUInteger tpg = MIN(ctx->project_and_sh_forward_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)num_points);
        [enc setComputePipelineState:ctx->project_and_sh_forward_kernel_cpso];
        ENC_SCALAR(enc, num_points_u32, 0);
        ENC_BUF(enc, means3d, 1); ENC_BUF(enc, scales, 2);
        ENC_SCALAR(enc, glob_scale, 3); ENC_BUF(enc, quats, 4);
        ENC_BUF(enc, viewmat, 5); ENC_BUF(enc, projmat, 6);
        [enc setBytes:proj_intrins->data() length:sizeof(*proj_intrins) atIndex:7];
        [enc setBytes:proj_img_size->data() length:sizeof(*proj_img_size) atIndex:8];
        [enc setBytes:tile_bounds_arr->data() length:sizeof(*tile_bounds_arr) atIndex:9];
        ENC_SCALAR(enc, clip_thresh, 10);
        ENC_BUF(enc, xys, 11); ENC_BUF(enc, depths, 12);
        ENC_BUF(enc, radii_out, 13); ENC_BUF(enc, conics, 14);
        ENC_BUF(enc, num_tiles_hit, 15);
        ENC_SCALAR(enc, degree, 16); ENC_SCALAR(enc, degrees_to_use, 17);
        [enc setBytes:cam_pos_arr->data() length:sizeof(*cam_pos_arr) atIndex:18];
        ENC_BUF(enc, features_dc, 19); ENC_BUF(enc, features_rest, 20);
        ENC_BUF(enc, colors, 21); ENC_BUF(enc, aabb, 22);
        // buffer 23 removed (was opacity-aware AABB, reverted)

        [enc dispatchThreads:MTLSizeMake(num_points, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    };

    auto encode_prefix_map = [&](id<MTLComputeCommandEncoder> enc) {
        uint32_t num_tiles_u32 = (uint32_t)num_tiles;
        // 1. scatter_to_prealloc_bins
        {
            NSUInteger tpg = MIN(ctx->scatter_to_prealloc_bins_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)num_points);
            [enc setComputePipelineState:ctx->scatter_to_prealloc_bins_kernel_cpso];
            ENC_SCALAR(enc, num_points_u32, 0); ENC_BUF(enc, xys, 1); ENC_BUF(enc, depths, 2);
            ENC_BUF(enc, radii_out, 3); ENC_BUF(enc, aabb, 4);
            [enc setBytes:tile_bounds_arr->data() length:sizeof(*tile_bounds_arr) atIndex:5];
            ENC_BUF(enc, g_tcache.tile_scatter_counters, 6);
            ENC_BUF(enc, g_tcache.prealloc_bins, 7);
            ENC_BUF(enc, g_tcache.overflow_flag, 8);
            [enc dispatchThreads:MTLSizeMake(num_points, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // 2. prefix_sum(tile_scatter_counters -> tile_offsets)
        {
            NSUInteger tg2 = MIN(ctx->prefix_sum_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)1024);
            [enc setComputePipelineState:ctx->prefix_sum_kernel_cpso];
            ENC_SCALAR(enc, num_tiles_u32, 0); ENC_BUF(enc, g_tcache.tile_scatter_counters, 1); ENC_BUF(enc, g_tcache.tile_offsets, 2);
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg2, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // 3. bitonic_sort_per_tile (reads prealloc_bins, writes packed + tile_bins)
        {
            [enc setComputePipelineState:ctx->bitonic_sort_per_tile_kernel_cpso];
            ENC_BUF(enc, g_tcache.tile_offsets, 0); ENC_BUF(enc, g_tcache.tile_scatter_counters, 1);
            ENC_BUF(enc, g_tcache.prealloc_bins, 2);
            ENC_BUF(enc, gaussian_ids, 3);
            ENC_SCALAR(enc, num_tiles_u32, 4);
            ENC_BUF(enc, xys, 5); ENC_BUF(enc, conics, 6);
            ENC_BUF(enc, colors, 7); ENC_BUF(enc, opacities, 8);
            ENC_BUF(enc, packed_xy_opac, 9); ENC_BUF(enc, packed_conic, 10); ENC_BUF(enc, packed_rgb, 11);
            ENC_BUF(enc, tile_bins, 12);
            ENC_SCALAR(enc, capacity_u32, 13);
            ENC_BUF(enc, g_tcache.overflow_flag, 14);
            [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    };

    auto encode_rast_fwd = [&](id<MTLComputeCommandEncoder> enc) {
        if (K_max <= 1) {
            // Monolithic
            MTLSize num_tg = MTLSizeMake((img_width + RAST_BLOCK_X - 1) / RAST_BLOCK_X, (img_height + RAST_BLOCK_Y - 1) / RAST_BLOCK_Y, 1);
            [enc setComputePipelineState:ctx->nd_rasterize_forward_kernel_cpso];
            [enc setBytes:tile_bounds_arr->data() length:sizeof(*tile_bounds_arr) atIndex:0];
            [enc setBytes:img_size_dim3->data() length:sizeof(*img_size_dim3) atIndex:1];
            ENC_SCALAR(enc, channels, 2); ENC_BUF(enc, tile_bins, 3);
            ENC_BUF(enc, packed_xy_opac, 4); ENC_BUF(enc, packed_conic, 5); ENC_BUF(enc, packed_rgb, 6);
            ENC_BUF(enc, final_Ts, 7); ENC_BUF(enc, final_idx, 8); ENC_BUF(enc, out_img, 9);
            [enc setBuffer:background.buffer() offset:g_background_offset atIndex:10];
            [enc setBytes:block_size_dim2->data() length:sizeof(*block_size_dim2) atIndex:11];
            [enc dispatchThreadgroups:num_tg threadsPerThreadgroup:MTLSizeMake(RAST_BLOCK_X, RAST_BLOCK_Y, 1)];
        } else {
            // Chunked
            uint32_t tile_x = (img_width + RAST_BLOCK_X - 1) / RAST_BLOCK_X;
            uint32_t tile_y = (img_height + RAST_BLOCK_Y - 1) / RAST_BLOCK_Y;
            uint32_t num_pix = img_width * img_height;
            auto img_sz_2 = std::make_shared<std::array<uint32_t, 2>>(std::array<uint32_t, 2>{img_width, img_height});
            [enc setComputePipelineState:ctx->rasterize_forward_chunked_kernel_cpso];
            [enc setBytes:tile_bounds_arr->data() length:sizeof(*tile_bounds_arr) atIndex:0];
            [enc setBytes:img_size_dim3->data() length:sizeof(*img_size_dim3) atIndex:1];
            ENC_SCALAR(enc, channels, 2); ENC_BUF(enc, tile_bins, 3);
            ENC_BUF(enc, packed_xy_opac, 4); ENC_BUF(enc, packed_conic, 5); ENC_BUF(enc, packed_rgb, 6);
            ENC_BUF(enc, g_tcache.chunk_T, 7); ENC_BUF(enc, g_tcache.chunk_C, 8); ENC_BUF(enc, g_tcache.chunk_final_idx, 9);
            ENC_SCALAR(enc, CHUNK_SIZE, 10); ENC_SCALAR(enc, K_max, 11);
            [enc setBytes:block_size_dim2->data() length:sizeof(*block_size_dim2) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(tile_x, tile_y, K_max) threadsPerThreadgroup:MTLSizeMake(RAST_BLOCK_X, RAST_BLOCK_Y, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            // Merge
            [enc setComputePipelineState:ctx->rasterize_forward_merge_kernel_cpso];
            ENC_SCALAR(enc, num_pix, 0); ENC_SCALAR(enc, K_max, 1);
            ENC_BUF(enc, g_tcache.chunk_T, 2); ENC_BUF(enc, g_tcache.chunk_C, 3); ENC_BUF(enc, g_tcache.chunk_final_idx, 4);
            ENC_BUF(enc, final_Ts, 5); ENC_BUF(enc, final_idx, 6); ENC_BUF(enc, out_img, 7);
            [enc setBuffer:background.buffer() offset:g_background_offset atIndex:8];
            [enc setBytes:img_sz_2->data() length:sizeof(*img_sz_2) atIndex:9];
            [enc dispatchThreads:MTLSizeMake(img_width, img_height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }
    };

    // The loss (L1 and SSIM) and its gradient on the render, in two passes (see ssim_fwd_kernel in the shader).
    // The photo the loss reads: the warped copy when the calibration warp is on. The render it reads: the colour-corrected
    // one when the correction is on (its gradient then goes back through the correction to the render).
    g_loss_gt = &gt;
    MTensor* loss_render = &out_img;
    auto encode_loss_fwd_bwd = [&](id<MTLComputeCommandEncoder> enc) {
        // Whole 16x16 groups: the kernels load their tiles with all 256 threads.
        const MTLSize groups = MTLSizeMake((img_width + 15) / 16, (img_height + 15) / 16, 1), tg = MTLSizeMake(16, 16, 1);
        [enc setComputePipelineState:ctx->ssim_fwd_kernel_cpso];
        ENC_BUF(enc, (*loss_render), 0); ENC_BUF(enc, (*g_loss_gt), 1);
        [enc setBytes:loss_img_size->data() length:sizeof(*loss_img_size) atIndex:2];
        ENC_SCALAR(enc, ssim_weight, 3); ENC_BUF(enc, g_tcache.ssim_deriv, 4); ENC_BUF(enc, loss_sum, 5);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:ctx->ssim_bwd_kernel_cpso];
        ENC_BUF(enc, (*loss_render), 0); ENC_BUF(enc, (*g_loss_gt), 1); ENC_BUF(enc, g_tcache.ssim_deriv, 2);
        [enc setBytes:loss_img_size->data() length:sizeof(*loss_img_size) atIndex:3];
        ENC_SCALAR(enc, ssim_weight, 4); ENC_SCALAR(enc, loss_inv_n, 5); ENC_BUF(enc, v_rendered, 6);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
    };

    auto encode_rast_bwd = [&](id<MTLComputeCommandEncoder> enc) {
        if (bwd_K_max <= 1) {
            // Monolithic
            MTLSize num_tg = MTLSizeMake((img_width+RAST_BLOCK_X-1)/RAST_BLOCK_X, (img_height+RAST_BLOCK_Y-1)/RAST_BLOCK_Y, 1);
            [enc setComputePipelineState:ctx->rasterize_backward_kernel_cpso];
            [enc setBytes:rast_tb->data() length:sizeof(*rast_tb) atIndex:0];
            [enc setBytes:rast_isz->data() length:sizeof(*rast_isz) atIndex:1];
            ENC_BUF(enc, gaussian_ids, 2); ENC_BUF(enc, tile_bins, 3);
            ENC_BUF(enc, packed_xy_opac, 4); ENC_BUF(enc, packed_conic, 5);
            ENC_BUF(enc, packed_rgb, 6);
            [enc setBuffer:background.buffer() offset:g_background_offset atIndex:7]; ENC_BUF(enc, final_Ts, 8);
            ENC_BUF(enc, final_idx, 9); ENC_BUF(enc, v_rendered, 10);
            ENC_BUF(enc, v_xy, 11); ENC_BUF(enc, v_conic, 12);
            ENC_BUF(enc, v_colors_rast, 13); ENC_BUF(enc, v_opacity, 14);
            [enc dispatchThreadgroups:num_tg threadsPerThreadgroup:MTLSizeMake(RAST_BLOCK_X, RAST_BLOCK_Y, 1)];
        } else {
            // Chunked backward
            uint32_t tile_x = (img_width + RAST_BLOCK_X - 1) / RAST_BLOCK_X;
            uint32_t tile_y = (img_height + RAST_BLOCK_Y - 1) / RAST_BLOCK_Y;
            uint32_t num_pix = img_width * img_height;
            auto bwd_img_sz = std::make_shared<std::array<uint32_t, 2>>(std::array<uint32_t, 2>{img_width, img_height});
            // Phase 1: prefix_T and after_C
            [enc setComputePipelineState:ctx->compute_chunk_prefix_suffix_kernel_cpso];
            ENC_SCALAR(enc, num_pix, 0); ENC_SCALAR(enc, bwd_K_max, 1);
            ENC_BUF(enc, g_tcache.chunk_T, 2); ENC_BUF(enc, g_tcache.chunk_C, 3);
            ENC_BUF(enc, g_tcache.chunk_final_idx, 4);
            ENC_BUF(enc, g_tcache.prefix_T, 5); ENC_BUF(enc, g_tcache.after_C, 6);
            [enc setBytes:bwd_img_sz->data() length:sizeof(*bwd_img_sz) atIndex:7];
            [enc dispatchThreads:MTLSizeMake(img_width, img_height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            // Phase 2: backward chunked
            [enc setComputePipelineState:ctx->rasterize_backward_chunked_kernel_cpso];
            [enc setBytes:rast_tb->data() length:sizeof(*rast_tb) atIndex:0];
            [enc setBytes:rast_isz->data() length:sizeof(*rast_isz) atIndex:1];
            ENC_BUF(enc, gaussian_ids, 2); ENC_BUF(enc, tile_bins, 3);
            ENC_BUF(enc, packed_xy_opac, 4); ENC_BUF(enc, packed_conic, 5);
            ENC_BUF(enc, packed_rgb, 6);
            [enc setBuffer:background.buffer() offset:g_background_offset atIndex:7]; ENC_BUF(enc, final_Ts, 8);
            ENC_BUF(enc, g_tcache.chunk_final_idx, 9);
            ENC_BUF(enc, g_tcache.prefix_T, 10); ENC_BUF(enc, g_tcache.chunk_T, 11);
            ENC_BUF(enc, g_tcache.after_C, 12);
            ENC_BUF(enc, v_rendered, 13);
            ENC_BUF(enc, v_xy, 14); ENC_BUF(enc, v_conic, 15);
            ENC_BUF(enc, v_colors_rast, 16); ENC_BUF(enc, v_opacity, 17);
            ENC_SCALAR(enc, BWD_CHUNK_SIZE, 18); ENC_SCALAR(enc, bwd_K_max, 19);
            [enc dispatchThreadgroups:MTLSizeMake(tile_x, tile_y, bwd_K_max) threadsPerThreadgroup:MTLSizeMake(RAST_BLOCK_X, RAST_BLOCK_Y, 1)];
        }
    };

    // Packed SH Adam hyperparameters (must match SHAdamParams in .metal)
    struct SHAdamParams {
        float dc_step_size, dc_bc2_sqrt;
        float rest_step_size, rest_bc2_sqrt;
        float beta1, beta2, eps;
    };
    auto sh_adam_hp = std::make_shared<SHAdamParams>();
    if (num_adam_groups >= 5) {
        sh_adam_hp->dc_step_size = adam_step_sizes[3];
        sh_adam_hp->dc_bc2_sqrt = adam_bc2_sqrts[3];
        sh_adam_hp->rest_step_size = adam_step_sizes[4];
        sh_adam_hp->rest_bc2_sqrt = adam_bc2_sqrts[4];
        sh_adam_hp->beta1 = adam_beta1;
        sh_adam_hp->beta2 = adam_beta2;
        sh_adam_hp->eps = adam_eps;
    }

    auto encode_proj_sh_bwd_adam = [&](id<MTLComputeCommandEncoder> enc) {
        NSUInteger tpg = MIN(ctx->project_and_sh_backward_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)num_points);
        [enc setComputePipelineState:ctx->project_and_sh_backward_kernel_cpso];
        ENC_SCALAR(enc, num_points, 0); ENC_BUF(enc, means3d, 1); ENC_BUF(enc, scales, 2);
        ENC_SCALAR(enc, glob_scale, 3); ENC_BUF(enc, quats, 4);
        ENC_BUF(enc, viewmat, 5); ENC_BUF(enc, projmat, 6);
        [enc setBytes:proj_bwd_intr->data() length:sizeof(*proj_bwd_intr) atIndex:7];
        [enc setBytes:proj_bwd_isz->data() length:sizeof(*proj_bwd_isz) atIndex:8];
        ENC_BUF(enc, radii_out, 9); ENC_BUF(enc, conics, 10);
        ENC_BUF(enc, v_xy, 11); ENC_BUF(enc, v_depth, 12); ENC_BUF(enc, v_conic, 13);
        ENC_BUF(enc, v_mean3d, 14); ENC_BUF(enc, v_scale, 15); ENC_BUF(enc, v_quat, 16);
        ENC_SCALAR(enc, degree, 17); ENC_SCALAR(enc, degrees_to_use, 18);
        [enc setBytes:cam_pos_arr->data() length:sizeof(*cam_pos_arr) atIndex:19];
        ENC_BUF(enc, v_colors_rast, 20);
        // Fused SH backward + Adam: pass params + optimizer state instead of gradient buffers
        [enc setBuffer:adam_params[3].buffer() offset:0 atIndex:21];  // features_dc params
        [enc setBuffer:adam_params[4].buffer() offset:0 atIndex:22];  // features_rest params
        [enc setBuffer:adam_exp_avg[3].buffer() offset:0 atIndex:23]; // dc exp_avg
        [enc setBuffer:adam_exp_avg_sq[3].buffer() offset:0 atIndex:24]; // dc exp_avg_sq
        [enc setBuffer:adam_exp_avg[4].buffer() offset:0 atIndex:25]; // rest exp_avg
        [enc setBuffer:adam_exp_avg_sq[4].buffer() offset:0 atIndex:26]; // rest exp_avg_sq
        [enc setBytes:sh_adam_hp.get() length:sizeof(SHAdamParams) atIndex:27];
        [enc dispatchThreads:MTLSizeMake(num_points, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        if (g_pose_gradient_on) {
            const uint32_t groups = ((uint32_t)num_points + 255) / 256;
            if (!g_pose_partial.defined() || g_pose_partial.numel() < (int64_t)groups * 8)
                g_pose_partial = mtensor_empty(ctx->device, {(int64_t)groups * 8 + 8192}, DType::Float32);
            g_pose_groups = groups;
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:ctx->pose_grad_reduce_kernel_cpso];
            ENC_SCALAR(enc, num_points, 0);
            ENC_BUF(enc, means3d, 1); ENC_BUF(enc, v_mean3d, 2);
            ENC_BUF(enc, quats, 3); ENC_BUF(enc, v_quat, 4);
            [enc setBytes:g_pose_pivot length:sizeof(g_pose_pivot) atIndex:5];
            ENC_BUF(enc, g_pose_partial, 6);
            [enc dispatchThreads:MTLSizeMake(groups * 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // Adam for remaining groups (skip 3=featuresDc, 4=featuresRest — fused above)
        if (num_adam_groups > 0) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            for (int g = 0; g < num_adam_groups; ++g) {
                if (g == 3 || g == 4) continue;  // fused into backward kernel
                uint32_t n = adam_params[g].numel();
                if (n == 0) continue;
                NSUInteger atpg = MIN(ctx->fused_adam_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)n);
                [enc setComputePipelineState:ctx->fused_adam_kernel_cpso];
                [enc setBuffer:adam_params[g].buffer() offset:0 atIndex:0];
                [enc setBuffer:(*adam_grads)[g].buffer() offset:0 atIndex:1];
                [enc setBuffer:adam_exp_avg[g].buffer() offset:0 atIndex:2];
                [enc setBuffer:adam_exp_avg_sq[g].buffer() offset:0 atIndex:3];
                ENC_SCALAR(enc, adam_step_sizes[g], 4);
                ENC_SCALAR(enc, adam_beta1, 5);
                ENC_SCALAR(enc, adam_beta2, 6);
                ENC_SCALAR(enc, adam_bc2_sqrts[g], 7);
                ENC_SCALAR(enc, adam_eps, 8);
                ENC_SCALAR(enc, n, 9);
                float reg = (g == 5) ? g_opacity_reg : 0.0f;
                ENC_SCALAR(enc, reg, 10);
                [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(atpg, 1, 1)];
            }
        }
    };

    // ========================== DISPATCH ==========================

    // Encode accumulate_grad_stats as a lambda (shared by both paths)
    auto encode_grad_stats = [&](id<MTLComputeCommandEncoder> enc) {
        NSUInteger tpg = MIN(ctx->accumulate_grad_stats_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)num_points);
        [enc setComputePipelineState:ctx->accumulate_grad_stats_kernel_cpso];
        ENC_SCALAR(enc, num_points, 0);
        ENC_BUF(enc, radii_out, 1);
        ENC_BUF(enc, v_xy, 2);
        ENC_BUF(enc, vis_counts, 3);
        ENC_BUF(enc, xys_grad_norm, 4);
        ENC_BUF(enc, max_2d_size, 5);
        ENC_SCALAR(enc, inv_max_dim, 6);
        [enc dispatchThreads:MTLSizeMake(num_points, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    };

    // Blit-zero helper (shared by both paths)
    auto do_blit_zero = [&](id<MTLCommandBuffer> cb) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        // tile_bins written by sort kernel, tile_counts no longer used
        [blit fillBuffer:loss_sum.buffer() range:NSMakeRange(0, loss_sum.nbytes()) value:0];
        [blit fillBuffer:g_tcache.overflow_flag.buffer() range:NSMakeRange(0, g_tcache.overflow_flag.nbytes()) value:0];
        [blit fillBuffer:g_tcache.tile_scatter_counters.buffer() range:NSMakeRange(0, g_tcache.tile_scatter_counters.nbytes()) value:0];
        [blit fillBuffer:v_xy.buffer() range:NSMakeRange(0, v_xy.nbytes()) value:0];
        [blit fillBuffer:v_conic.buffer() range:NSMakeRange(0, v_conic.nbytes()) value:0];
        [blit fillBuffer:v_colors_rast.buffer() range:NSMakeRange(0, v_colors_rast.nbytes()) value:0];
        [blit fillBuffer:v_opacity.buffer() range:NSMakeRange(0, v_opacity.nbytes()) value:0];
        [blit fillBuffer:v_depth.buffer() range:NSMakeRange(0, v_depth.nbytes()) value:0];
        [blit fillBuffer:v_mean3d.buffer() range:NSMakeRange(0, v_mean3d.nbytes()) value:0];
        [blit fillBuffer:v_scale.buffer() range:NSMakeRange(0, v_scale.nbytes()) value:0];
        [blit fillBuffer:v_quat.buffer() range:NSMakeRange(0, v_quat.nbytes()) value:0];
        // v_features_dc and v_features_rest no longer needed — SH grads fused into Adam
        [blit endEncoding];
    };

    if (!g_profile_stages_checked) {
        g_profile_stages = std::getenv("PROFILE_STAGES") != nullptr;
        g_profile_stages_checked = true;
    }

    if (g_profile_stages && ctx->counterSamplingAvailable) {
        // Per-stage profiling: separate encoders on the SAME command buffer,
        // each with start/end timestamp sampling via the pass descriptor.
        // Metal handles inter-encoder resource hazard tracking automatically.
        id<MTLCommandBuffer> command_buffer = ctx->getCommandBuffer();
        assert(command_buffer && "Failed to retrieve command buffer reference");

        id<MTLCounterSampleBuffer> csb = ctx->counterSampleBuffer;
        double ticksToMs = ctx->ticksToMs;

        // Encode each stage in its own encoder with timestamp bookends
        typedef void (^encode_fn_t)(id<MTLComputeCommandEncoder>);
        struct StageInfo {
            const char* name;
            bool isBlit;  // true = blit encoder, false = compute encoder
        };

        dispatch_sync(ctx->d_queue, ^(){
            // Stage 0: blit_zero (use blit encoder, no timestamp — blit pass descriptors
            // don't support counter sampling the same way, so we just wrap it)
            // Use a compute pass with start/end timestamps for the blit stage
            // Actually, blit must use blit encoder. We'll measure it via a dummy compute
            // encoder with timestamps before and after.

            // -- Blit zero (no direct timestamp, included in first compute stage overhead) --
            do_blit_zero(command_buffer);

            // Stage encoders with timestamps
            // We have 8 compute stages (indices 0-7 in counter sample buffer)
            // Each stage uses sample indices: start = stage*2, end = stage*2+1
            auto make_profiled_encoder = [&](int stage_idx) -> id<MTLComputeCommandEncoder> {
                MTLComputePassDescriptor *passDesc = [MTLComputePassDescriptor computePassDescriptor];
                passDesc.sampleBufferAttachments[0].sampleBuffer = csb;
                passDesc.sampleBufferAttachments[0].startOfEncoderSampleIndex = stage_idx * 2;
                passDesc.sampleBufferAttachments[0].endOfEncoderSampleIndex = stage_idx * 2 + 1;
                return [command_buffer computeCommandEncoderWithDescriptor:passDesc];
            };

            id<MTLComputeCommandEncoder> enc;

            // Stage 1: proj_sh_fwd
            enc = make_profiled_encoder(0);
            encode_proj_sh(enc);
            [enc endEncoding];

            // Stage 2: prefix_sort_pack
            enc = make_profiled_encoder(1);
            encode_prefix_map(enc);
            [enc endEncoding];

            // Stage 3: rast_fwd
            enc = make_profiled_encoder(2);
            encode_rast_fwd(enc);
            [enc endEncoding];

            // Stage 4+5: loss_fwd_bwd (fused)
            enc = make_profiled_encoder(3);
            encode_loss_fwd_bwd(enc);
            [enc endEncoding];

            // Stage 5: rast_bwd
            enc = make_profiled_encoder(4);
            encode_rast_bwd(enc);
            [enc endEncoding];

            // Stage 6: proj_sh_bwd + Adam
            enc = make_profiled_encoder(5);
            encode_proj_sh_bwd_adam(enc);
            [enc endEncoding];

            // Stage 7: grad_stats
            enc = make_profiled_encoder(6);
            encode_grad_stats(enc);
            [enc endEncoding];
        });

        // Add completion handler to read timestamps after GPU finishes
        const uint32_t profiled_width = img_width, profiled_height = img_height;
        [command_buffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            @autoreleasepool {
                NSData *data = [csb resolveCounterRange:NSMakeRange(0, (N_TRAIN_STAGES - 1) * 2)];
                if (!data) return;
                const MTLCounterResultTimestamp *samples =
                    (const MTLCounterResultTimestamp *)[data bytes];

                std::lock_guard<std::mutex> lock(g_stage_timing_mutex);
                for (int i = 0; i < N_TRAIN_STAGES - 1; i++) {
                    uint64_t start = samples[i * 2].timestamp;
                    uint64_t end = samples[i * 2 + 1].timestamp;
                    if (start == MTLCounterErrorValue || end == MTLCounterErrorValue) continue;
                    // stage_idx 0-7 maps to g_train_stage_names[1-8] (skip blit_zero)
                    g_stage_times[i + 1].push_back((double)(end - start) * ticksToMs);
                }
                g_stage_report_count++;

                // Each report covers its own 500 steps, with the image size of the last one, so the low-resolution
                // stages and the full-size one of a run are told apart.
                if (g_stage_report_count % 500 == 0) {
                    fprintf(stderr, "\n  === GPU Stage Profile (steps %d to %d, %ux%u) ===\n", g_stage_report_count - 499,
                            g_stage_report_count, profiled_width, profiled_height);
                    double medians[N_TRAIN_STAGES] = {0}, means[N_TRAIN_STAGES] = {0}, total_median = 0;
                    for (int i = 1; i < N_TRAIN_STAGES; i++) {
                        auto &v = g_stage_times[i];
                        if (v.empty()) continue;
                        auto sorted = v;
                        std::sort(sorted.begin(), sorted.end());
                        medians[i] = sorted[sorted.size() / 2];
                        double sum = 0;
                        for (auto x : sorted) sum += x;
                        means[i] = sum / sorted.size();
                        total_median += medians[i];
                    }
                    for (int i = 1; i < N_TRAIN_STAGES; i++) {
                        if (g_stage_times[i].empty()) continue;
                        fprintf(stderr, "  %-20s median=%.3fms  mean=%.3fms  %4.1f%%\n", g_train_stage_names[i], medians[i],
                                means[i], 100.0 * medians[i] / std::max(total_median, 1e-9));
                    }
                    fprintf(stderr, "  %-20s %.3fms\n", "TOTAL (sum medians)", total_median);
                    for (auto &v : g_stage_times) v.clear();
                }
            }
        }];

    } else {
        // The calibration warp of this step (the profiling path above trains without it).
        const bool cw_active = g_cw_on;
        CalibWarpParams cw_params = {img_width, img_height, (uint32_t)g_cw_grid, fx, fy, 1.0f / (loss_inv_n * (1.0f - ssim_weight))};
        const NSUInteger cw_table_offset = (NSUInteger)g_cw_camera * g_cw_grid * g_cw_grid * 2 * sizeof(float);
        if (cw_active) {
            if (g_tcache.cw_height != (int)img_height || g_tcache.cw_width != (int)img_width || !g_tcache.cw_warped.defined()) {
                g_tcache.cw_warped = mtensor_empty(ctx->device, {(int64_t)img_height, (int64_t)img_width, 3}, DType::UInt8);
                g_tcache.cw_height = img_height; g_tcache.cw_width = img_width;
            }
            if (g_tcache.cw_grid != g_cw_grid || !g_tcache.cw_acc.defined()) {
                g_tcache.cw_acc = mtensor_empty(ctx->device, {(int64_t)g_cw_grid * g_cw_grid * 5}, DType::Float32);
                g_tcache.cw_grid = g_cw_grid;
            }
        }
        // The colour correction of this step's photo (also only here).
        const bool pp_active = g_pp_on;
        const uint32_t pp_nodes = kPpGridW * kPpGridH * kPpGridD;
        PpispParams pp_params = {img_width, img_height, kPpGridW, kPpGridH, kPpGridD, (uint32_t)g_pp_count, (uint32_t)g_pp_camera,
                                 kPpRateGrid, kPpRatePhoto, kPpSmoothness, kPpFadeFrom, kPpFadeTo};
        const NSUInteger pp_grid_offset = (NSUInteger)g_pp_camera * pp_nodes * 9 * sizeof(float);
        const NSUInteger pp_photo_offset = (NSUInteger)g_pp_camera * 9 * sizeof(float);
        if (pp_active) {
            auto sized = [&](MTensor& t, std::vector<int64_t> shape) {
                int64_t n = 1; for (auto d : shape) n *= d;
                if (!t.defined() || t.numel() != n) t = mtensor_empty(ctx->device, shape, DType::Float32);
            };
            sized(g_tcache.pp_c1, {(int64_t)img_height, (int64_t)img_width, 3});
            sized(g_tcache.pp_c2, {(int64_t)img_height, (int64_t)img_width, 3});
            sized(g_tcache.pp_node_H, {(int64_t)(pp_nodes + 1) * 9});
            sized(g_tcache.pp_node_dH, {(int64_t)(pp_nodes + 1) * 72});
            sized(g_tcache.pp_node_grad, {(int64_t)pp_nodes * 10});
            sized(g_tcache.pp_photo_grad, {10});
            sized(g_tcache.pp_grid_grad, {(int64_t)pp_nodes * 9});
        }
        // Set before the block below, which captures it as it is.
        loss_render = pp_active ? &g_tcache.pp_c2 : &out_img;
        // Production: single encoder for everything
        id<MTLCommandBuffer> command_buffer = ctx->getCommandBuffer();
        assert(command_buffer && "Failed to retrieve command buffer reference");

        dispatch_sync(ctx->d_queue, ^(){
            do_blit_zero(command_buffer);
            if (cw_active) {
                id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
                [blit fillBuffer:g_tcache.cw_acc.buffer() range:NSMakeRange(0, g_tcache.cw_acc.nbytes()) value:0];
                [blit endEncoding];
            }
            if (pp_active) {
                id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
                [blit fillBuffer:g_tcache.pp_node_grad.buffer() range:NSMakeRange(0, g_tcache.pp_node_grad.nbytes()) value:0];
                [blit fillBuffer:g_tcache.pp_photo_grad.buffer() range:NSMakeRange(0, g_tcache.pp_photo_grad.nbytes()) value:0];
                [blit endEncoding];
            }

            id<MTLComputeCommandEncoder> enc = [command_buffer computeCommandEncoder];
            assert(enc && "Failed to create compute command encoder");

            // --- Forward: proj_sh → prefix_map → rast_fwd → loss_fwd ---
            encode_proj_sh(enc);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_prefix_map(enc);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_rast_fwd(enc);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (pp_active) {
                // This photo's homographies, then its render through the whole-photo set and the grid, for the loss.
                [enc setComputePipelineState:ctx->ppisp_prepare_kernel_cpso];
                [enc setBuffer:g_pp_grids->buffer() offset:pp_grid_offset atIndex:0];
                [enc setBuffer:g_pp_photos->buffer() offset:pp_photo_offset atIndex:1];
                [enc setBytes:&pp_params length:sizeof(pp_params) atIndex:2];
                ENC_BUF(enc, g_tcache.pp_node_H, 3); ENC_BUF(enc, g_tcache.pp_node_dH, 4);
                [enc dispatchThreads:MTLSizeMake(pp_nodes + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:ctx->ppisp_forward_kernel_cpso];
                ENC_BUF(enc, out_img, 0);
                [enc setBuffer:g_pp_grids->buffer() offset:pp_grid_offset atIndex:1];
                [enc setBuffer:g_pp_photos->buffer() offset:pp_photo_offset atIndex:2];
                ENC_BUF(enc, g_tcache.pp_node_H, 3);
                [enc setBytes:&pp_params length:sizeof(pp_params) atIndex:4];
                ENC_BUF(enc, g_tcache.pp_c1, 5); ENC_BUF(enc, g_tcache.pp_c2, 6); ENC_BUF(enc, gt, 7);
                [enc dispatchThreads:MTLSizeMake(img_width, img_height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            if (cw_active) {
                // The photo through this camera's table, for the loss.
                [enc setComputePipelineState:ctx->calib_warp_forward_kernel_cpso];
                ENC_BUF(enc, gt, 0); ENC_BUF(enc, (*loss_render), 1);
                [enc setBuffer:g_cw_table->buffer() offset:cw_table_offset atIndex:2];
                [enc setBytes:&cw_params length:sizeof(cw_params) atIndex:3];
                ENC_BUF(enc, g_tcache.cw_warped, 4);
                [enc dispatchThreads:MTLSizeMake(img_width, img_height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                g_loss_gt = &g_tcache.cw_warped;
            }
            // --- Fused loss forward + backward ---
            encode_loss_fwd_bwd(enc);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (cw_active) {
                // Fit the table: the Gauss-Newton sums from the loss gradient, then one damped step.
                [enc setComputePipelineState:ctx->calib_warp_accumulate_kernel_cpso];
                ENC_BUF(enc, g_tcache.cw_warped, 0); ENC_BUF(enc, (*loss_render), 1); ENC_BUF(enc, v_rendered, 2);
                [enc setBuffer:g_cw_table->buffer() offset:cw_table_offset atIndex:3];
                [enc setBytes:&cw_params length:sizeof(cw_params) atIndex:4];
                ENC_BUF(enc, g_tcache.cw_acc, 5);
                [enc dispatchThreads:MTLSizeMake(img_width, img_height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:ctx->calib_warp_update_kernel_cpso];
                [enc setBuffer:g_cw_table->buffer() offset:cw_table_offset atIndex:0];
                ENC_BUF(enc, g_tcache.cw_acc, 1);
                [enc setBytes:&cw_params length:sizeof(cw_params) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                g_loss_gt = &gt;
            }
            if (pp_active) {
                // Back through the grid and the whole-photo set to the render, then AdaGrad on every photo's grid and
                // whole-photo set. After the warp's fit, which reads the gradient on the corrected render.
                [enc setComputePipelineState:ctx->ppisp_backward_kernel_cpso];
                ENC_BUF(enc, out_img, 0); ENC_BUF(enc, g_tcache.pp_c1, 1); ENC_BUF(enc, v_rendered, 2);
                [enc setBuffer:g_pp_grids->buffer() offset:pp_grid_offset atIndex:3];
                [enc setBuffer:g_pp_photos->buffer() offset:pp_photo_offset atIndex:4];
                ENC_BUF(enc, g_tcache.pp_node_H, 5);
                [enc setBytes:&pp_params length:sizeof(pp_params) atIndex:6];
                ENC_BUF(enc, g_tcache.pp_node_grad, 7); ENC_BUF(enc, g_tcache.pp_photo_grad, 8); ENC_BUF(enc, gt, 9);
                [enc dispatchThreadgroups:MTLSizeMake((img_width + 15) / 16, (img_height + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:ctx->ppisp_grid_gradient_kernel_cpso];
                ENC_BUF(enc, g_tcache.pp_node_grad, 0); ENC_BUF(enc, g_tcache.pp_node_dH, 1);
                [enc setBytes:&pp_params length:sizeof(pp_params) atIndex:2];
                ENC_BUF(enc, g_tcache.pp_grid_grad, 3);
                [enc dispatchThreads:MTLSizeMake(pp_nodes * 9, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                // Every photo's grid, every step: its smoothness, and this photo's image gradient.
                [enc setComputePipelineState:ctx->ppisp_grids_update_kernel_cpso];
                ENC_BUF(enc, (*g_pp_grids), 0); ENC_BUF(enc, (*g_pp_grid_acc), 1);
                ENC_BUF(enc, g_tcache.pp_grid_grad, 2);
                [enc setBytes:&pp_params length:sizeof(pp_params) atIndex:3];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)g_pp_count * pp_nodes * 9, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:ctx->ppisp_photo_update_kernel_cpso];
                ENC_BUF(enc, (*g_pp_photos), 0); ENC_BUF(enc, (*g_pp_photo_acc), 1);
                ENC_BUF(enc, g_tcache.pp_photo_grad, 2); ENC_BUF(enc, g_tcache.pp_node_dH, 3);
                [enc setBytes:&pp_params length:sizeof(pp_params) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            encode_rast_bwd(enc);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_proj_sh_bwd_adam(enc);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // --- Accumulate grad stats ---
            encode_grad_stats(enc);

            [enc endEncoding];
        });
    }

    float loss_val = *loss_sum.data<float>() / (float)(img_height * img_width);
    return std::make_tuple(radii_out, loss_val);
}

// ============================================================================
// GPU-native densification (v34 Phase 3)
// Entire classify → grow → cull → compact pipeline in one compute encoder.
// Returns new num_active after densification.
// ============================================================================
// Subject region for densification (normalized frame): centre xyz + radius, and the gradient-threshold
// multipliers inside and outside it. Radius <= 0 turns the region off.
static float g_subject_region[4] = {0, 0, 0, 0};
static float g_subject_scales[2] = {1, 1};

void msplat_set_calib_warp(bool on, MTensor* table, int camera, int grid) {
    g_cw_on = on && table && table->defined();
    g_cw_table = table; g_cw_camera = camera; g_cw_grid = grid;
}

void msplat_set_ppisp(bool on, MTensor* photos, MTensor* photo_acc, MTensor* grids, MTensor* grid_acc, int camera, int count) {
    g_pp_on = on && photos && photo_acc && grids && grid_acc && grids->defined() && count > 0;
    g_pp_photos = photos; g_pp_photo_acc = photo_acc; g_pp_grids = grids; g_pp_grid_acc = grid_acc;
    g_pp_camera = camera; g_pp_count = count;
}

void msplat_set_background_offset(size_t bytes) {
    g_background_offset = bytes;
}

void msplat_request_pose_gradient(bool on, const float pivot[3]) {
    g_pose_gradient_on = on;
    if (on) { g_pose_pivot[0] = pivot[0]; g_pose_pivot[1] = pivot[1]; g_pose_pivot[2] = pivot[2]; }
}

bool msplat_read_pose_gradient(float out[6]) {
    if (g_pose_groups == 0 || !g_pose_partial.defined()) return false;
    get_global_context()->syncCB();
    const float* p = g_pose_partial.data<float>();
    double sum[6] = {0, 0, 0, 0, 0, 0};
    for (uint32_t t = 0; t < g_pose_groups; t++)
        for (int k = 0; k < 6; k++) sum[k] += p[t * 8 + k];
    for (int k = 0; k < 6; k++) out[k] = (float)sum[k];
    g_pose_groups = 0;
    return true;
}

void msplat_set_opacity_reg(float perSplatWeight) {
    g_opacity_reg = perSplatWeight;
}

void msplat_set_subject_region(const float centre[3], float radius, float insideScale, float outsideScale) {
    g_subject_region[0] = centre[0]; g_subject_region[1] = centre[1]; g_subject_region[2] = centre[2];
    g_subject_region[3] = radius;
    g_subject_scales[0] = insideScale; g_subject_scales[1] = outsideScale;
}

// Runs the classification and the two prefix sums of msplat_densify and returns the population before culling
// (N + 2 * splits + dups), plus the number of splits. The caller grows its buffers to that size, then calls
// msplat_densify with it.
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
) {
    MetalContext* ctx = get_global_context();
    uint32_t N_u32 = (uint32_t)N;
    uint32_t K = (uint32_t)((N + 1023) / 1024);
    int check_screen_int = check_screen;
    id<MTLCommandBuffer> command_buffer = ctx->getCommandBuffer();

    dispatch_sync(ctx->d_queue, ^(){
        id<MTLComputeCommandEncoder> enc = [command_buffer computeCommandEncoder];
        {
            NSUInteger tpg = MIN(ctx->densify_classify_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)N);
            [enc setComputePipelineState:ctx->densify_classify_kernel_cpso];
            ENC_SCALAR(enc, N_u32, 0);
            ENC_BUF(enc, xys_grad_norm, 1);
            ENC_BUF(enc, vis_counts, 2);
            ENC_BUF(enc, scales_buf, 3);
            ENC_BUF(enc, max_2d_size, 4);
            ENC_SCALAR(enc, half_max_dim, 5);
            ENC_SCALAR(enc, grad_thresh, 6);
            ENC_SCALAR(enc, size_thresh, 7);
            ENC_SCALAR(enc, screen_thresh, 8);
            ENC_SCALAR(enc, check_screen_int, 9);
            ENC_BUF(enc, split_flag, 10);
            ENC_BUF(enc, dup_flag, 11);
            ENC_BUF(enc, means_buf, 12);
            [enc setBytes:g_subject_region length:sizeof(g_subject_region) atIndex:13];
            [enc setBytes:g_subject_scales length:sizeof(g_subject_scales) atIndex:14];
            [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        MTensor* flags[2] = {&split_flag, &dup_flag};
        MTensor* prefixes[2] = {&split_prefix, &dup_prefix};
        for (int i = 0; i < 2; i++) {
            [enc setComputePipelineState:ctx->block_reduce_kernel_cpso];
            ENC_SCALAR(enc, N_u32, 0); ENC_BUF(enc, (*flags[i]), 1);
            ENC_BUF(enc, block_totals, 2);
            [enc dispatchThreadgroups:MTLSizeMake(K, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:ctx->block_scan_propagate_kernel_cpso];
            ENC_SCALAR(enc, N_u32, 0); ENC_BUF(enc, (*flags[i]), 1);
            ENC_BUF(enc, (*prefixes[i]), 2); ENC_BUF(enc, block_totals, 3);
            [enc dispatchThreadgroups:MTLSizeMake(K, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding];
    });
    ctx->syncCB();
    const int splits = N > 0 ? split_prefix.data<int32_t>()[N - 1] : 0;
    const int dups = N > 0 ? dup_prefix.data<int32_t>()[N - 1] : 0;
    if (out_splits) *out_splits = splits;
    return N + 2 * splits + dups;
}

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
    int pre_cull_count
) {
    MetalContext* ctx = get_global_context();

    // The population before culling is N + 2 * splits + dups. Callers that counted it (msplat_densify_count)
    // pass it, so the buffers only need that many slots; otherwise assume the worst case, every gaussian
    // splitting (2 children) plus a duplicate: 3N.
    int worst_case = pre_cull_count > 0 ? pre_cull_count : 3 * N;
    assert(worst_case <= buf_capacity && "gpu_densify: the grown population exceeds buf_capacity");

    float log_size_fac = std::log(1.6f);

    // Strides for each of the 18 buffers (6 params + 12 optimizer states)
    // Order: means(3), scales(3), quats(4), featuresDc(3), featuresRest(fr_stride), opacities(1)
    int strides[6] = {3, 3, 4, 3, fr_stride, 1};
    int max_stride = fr_stride;  // featuresRest has the largest stride

    // Collect all 18 buffers in order for compact loops (std::array for block capture)
    std::array<MTensor*, 18> all_bufs = {{
        &means_buf, &scales_buf, &quats_buf, &featuresDc_buf, &featuresRest_buf, &opacities_buf,
        &adam_exp_avg_buf[0], &adam_exp_avg_buf[1], &adam_exp_avg_buf[2],
        &adam_exp_avg_buf[3], &adam_exp_avg_buf[4], &adam_exp_avg_buf[5],
        &adam_exp_avg_sq_buf[0], &adam_exp_avg_sq_buf[1], &adam_exp_avg_sq_buf[2],
        &adam_exp_avg_sq_buf[3], &adam_exp_avg_sq_buf[4], &adam_exp_avg_sq_buf[5]
    }};
    std::array<int, 18> all_strides = {{
        3, 3, 4, 3, fr_stride, 1,
        3, 3, 4, 3, fr_stride, 1,
        3, 3, 4, 3, fr_stride, 1
    }};

    uint32_t N_u32 = (uint32_t)N;
    uint32_t K = (uint32_t)((N + 1023) / 1024);  // threadgroups for prefix sum on N elements
    int check_screen_int = check_screen;
    int check_huge_int = check_huge;

    id<MTLCommandBuffer> command_buffer = ctx->getCommandBuffer();
    assert(command_buffer && "Failed to retrieve command buffer reference");

    dispatch_sync(ctx->d_queue, ^(){
        id<MTLComputeCommandEncoder> enc = [command_buffer computeCommandEncoder];
        assert(enc && "Failed to create compute command encoder");

        // ---- Stage 1: Classify (split/dup) ----
        {
            NSUInteger tpg = MIN(ctx->densify_classify_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)N);
            [enc setComputePipelineState:ctx->densify_classify_kernel_cpso];
            ENC_SCALAR(enc, N_u32, 0);
            ENC_BUF(enc, xys_grad_norm, 1);
            ENC_BUF(enc, vis_counts, 2);
            ENC_BUF(enc, scales_buf, 3);
            ENC_BUF(enc, max_2d_size, 4);
            ENC_SCALAR(enc, half_max_dim, 5);
            ENC_SCALAR(enc, grad_thresh, 6);
            ENC_SCALAR(enc, size_thresh, 7);
            ENC_SCALAR(enc, screen_thresh, 8);
            ENC_SCALAR(enc, check_screen_int, 9);
            ENC_BUF(enc, split_flag, 10);
            ENC_BUF(enc, dup_flag, 11);
            ENC_BUF(enc, means_buf, 12);
            [enc setBytes:g_subject_region length:sizeof(g_subject_region) atIndex:13];
            [enc setBytes:g_subject_scales length:sizeof(g_subject_scales) atIndex:14];
            [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // ---- Stage 2: Prefix sum on split_flag → split_prefix ----
        {
            [enc setComputePipelineState:ctx->block_reduce_kernel_cpso];
            ENC_SCALAR(enc, N_u32, 0); ENC_BUF(enc, split_flag, 1);
            ENC_BUF(enc, block_totals, 2);
            [enc dispatchThreadgroups:MTLSizeMake(K, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        {
            [enc setComputePipelineState:ctx->block_scan_propagate_kernel_cpso];
            ENC_SCALAR(enc, N_u32, 0); ENC_BUF(enc, split_flag, 1);
            ENC_BUF(enc, split_prefix, 2); ENC_BUF(enc, block_totals, 3);
            [enc dispatchThreadgroups:MTLSizeMake(K, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // ---- Stage 3: Prefix sum on dup_flag → dup_prefix ----
        {
            [enc setComputePipelineState:ctx->block_reduce_kernel_cpso];
            ENC_SCALAR(enc, N_u32, 0); ENC_BUF(enc, dup_flag, 1);
            ENC_BUF(enc, block_totals, 2);
            [enc dispatchThreadgroups:MTLSizeMake(K, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        {
            [enc setComputePipelineState:ctx->block_scan_propagate_kernel_cpso];
            ENC_SCALAR(enc, N_u32, 0); ENC_BUF(enc, dup_flag, 1);
            ENC_BUF(enc, dup_prefix, 2); ENC_BUF(enc, block_totals, 3);
            [enc dispatchThreadgroups:MTLSizeMake(K, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // ---- Stage 4: Append split children ----
        {
            NSUInteger tpg = MIN(ctx->densify_append_split_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)N);
            [enc setComputePipelineState:ctx->densify_append_split_kernel_cpso];
            ENC_SCALAR(enc, N_u32, 0);
            ENC_BUF(enc, split_flag, 1);
            ENC_BUF(enc, split_prefix, 2);
            ENC_BUF(enc, random_samples, 3);
            ENC_SCALAR(enc, log_size_fac, 4);
            ENC_BUF(enc, means_buf, 5);
            ENC_BUF(enc, scales_buf, 6);
            ENC_BUF(enc, quats_buf, 7);
            ENC_BUF(enc, featuresDc_buf, 8);
            ENC_BUF(enc, featuresRest_buf, 9);
            ENC_BUF(enc, opacities_buf, 10);
            int fr_stride_val = fr_stride;
            ENC_SCALAR(enc, fr_stride_val, 11);
            ENC_BUF(enc, adam_exp_avg_buf[0], 12);
            ENC_BUF(enc, adam_exp_avg_buf[1], 13);
            ENC_BUF(enc, adam_exp_avg_buf[2], 14);
            ENC_BUF(enc, adam_exp_avg_buf[3], 15);
            ENC_BUF(enc, adam_exp_avg_buf[4], 16);
            ENC_BUF(enc, adam_exp_avg_buf[5], 17);
            ENC_BUF(enc, adam_exp_avg_sq_buf[0], 18);
            ENC_BUF(enc, adam_exp_avg_sq_buf[1], 19);
            ENC_BUF(enc, adam_exp_avg_sq_buf[2], 20);
            ENC_BUF(enc, adam_exp_avg_sq_buf[3], 21);
            ENC_BUF(enc, adam_exp_avg_sq_buf[4], 22);
            ENC_BUF(enc, adam_exp_avg_sq_buf[5], 23);
            [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // ---- Stage 5: Append duplicates ----
        {
            NSUInteger tpg = MIN(ctx->densify_append_dup_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)N);
            [enc setComputePipelineState:ctx->densify_append_dup_kernel_cpso];
            ENC_SCALAR(enc, N_u32, 0);
            ENC_BUF(enc, dup_flag, 1);
            ENC_BUF(enc, dup_prefix, 2);
            ENC_BUF(enc, split_prefix, 3);
            ENC_BUF(enc, means_buf, 4);
            ENC_BUF(enc, scales_buf, 5);
            ENC_BUF(enc, quats_buf, 6);
            ENC_BUF(enc, featuresDc_buf, 7);
            ENC_BUF(enc, featuresRest_buf, 8);
            ENC_BUF(enc, opacities_buf, 9);
            int fr_stride_val = fr_stride;
            ENC_SCALAR(enc, fr_stride_val, 10);
            ENC_BUF(enc, adam_exp_avg_buf[0], 11);
            ENC_BUF(enc, adam_exp_avg_buf[1], 12);
            ENC_BUF(enc, adam_exp_avg_buf[2], 13);
            ENC_BUF(enc, adam_exp_avg_buf[3], 14);
            ENC_BUF(enc, adam_exp_avg_buf[4], 15);
            ENC_BUF(enc, adam_exp_avg_buf[5], 16);
            ENC_BUF(enc, adam_exp_avg_sq_buf[0], 17);
            ENC_BUF(enc, adam_exp_avg_sq_buf[1], 18);
            ENC_BUF(enc, adam_exp_avg_sq_buf[2], 19);
            ENC_BUF(enc, adam_exp_avg_sq_buf[3], 20);
            ENC_BUF(enc, adam_exp_avg_sq_buf[4], 21);
            ENC_BUF(enc, adam_exp_avg_sq_buf[5], 22);
            [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // ---- Stage 6: Cull classify (on post-growth population) ----
        // Dispatch worst_case threads; kernel reads N_new from prefix sums
        {
            uint32_t wc = (uint32_t)worst_case;
            NSUInteger tpg = MIN(ctx->densify_cull_classify_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)worst_case);
            [enc setComputePipelineState:ctx->densify_cull_classify_kernel_cpso];
            ENC_SCALAR(enc, N_u32, 0);
            ENC_BUF(enc, split_prefix, 1);
            ENC_BUF(enc, dup_prefix, 2);
            ENC_BUF(enc, split_flag, 3);
            ENC_BUF(enc, opacities_buf, 4);
            ENC_BUF(enc, scales_buf, 5);
            ENC_BUF(enc, max_2d_size, 6);
            ENC_SCALAR(enc, cull_alpha_thresh, 7);
            ENC_SCALAR(enc, cull_scale_thresh, 8);
            ENC_SCALAR(enc, cull_screen_size, 9);
            ENC_SCALAR(enc, check_huge_int, 10);
            ENC_SCALAR(enc, check_screen_int, 11);
            ENC_BUF(enc, keep_flag, 12);
            [enc dispatchThreads:MTLSizeMake(worst_case, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // ---- Stage 7: Prefix sum on keep_flag → keep_prefix ----
        // Over worst_case elements (includes padding zeros for unused slots)
        {
            uint32_t wc = (uint32_t)worst_case;
            uint32_t K2 = (uint32_t)((worst_case + 1023) / 1024);
            [enc setComputePipelineState:ctx->block_reduce_kernel_cpso];
            ENC_SCALAR(enc, wc, 0); ENC_BUF(enc, keep_flag, 1);
            ENC_BUF(enc, block_totals, 2);
            [enc dispatchThreadgroups:MTLSizeMake(K2, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        {
            uint32_t wc = (uint32_t)worst_case;
            uint32_t K2 = (uint32_t)((worst_case + 1023) / 1024);
            [enc setComputePipelineState:ctx->block_scan_propagate_kernel_cpso];
            ENC_SCALAR(enc, wc, 0); ENC_BUF(enc, keep_flag, 1);
            ENC_BUF(enc, keep_prefix, 2); ENC_BUF(enc, block_totals, 3);
            [enc dispatchThreadgroups:MTLSizeMake(K2, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // ---- Stage 8: Compact scatter (18 buffers → scratch) ----
        // For each buffer: scatter kept elements into compact_scratch
        // Then copy back. We reuse compact_scratch at different offsets per stride.
        for (int b = 0; b < 18; b++) {
            uint32_t wc = (uint32_t)worst_case;
            uint32_t stride_u32 = (uint32_t)all_strides[b];
            uint32_t total_threads = wc * stride_u32;
            NSUInteger tpg = MIN(ctx->compact_scatter_kernel_cpso.maxTotalThreadsPerThreadgroup, (NSUInteger)total_threads);
            [enc setComputePipelineState:ctx->compact_scatter_kernel_cpso];
            [enc setBuffer:all_bufs[b]->buffer() offset:0 atIndex:0];
            ENC_BUF(enc, compact_scratch, 1);
            ENC_BUF(enc, keep_prefix, 2);
            ENC_BUF(enc, keep_flag, 3);
            ENC_SCALAR(enc, wc, 4);
            ENC_SCALAR(enc, stride_u32, 5);
            [enc dispatchThreads:MTLSizeMake(total_threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Copy back from scratch to buffer
            uint32_t last_idx = wc - 1;
            [enc setComputePipelineState:ctx->compact_copy_back_kernel_cpso];
            ENC_BUF(enc, compact_scratch, 0);
            [enc setBuffer:all_bufs[b]->buffer() offset:0 atIndex:1];
            ENC_BUF(enc, keep_prefix, 2);
            ENC_SCALAR(enc, last_idx, 3);
            ENC_SCALAR(enc, stride_u32, 4);
            [enc dispatchThreads:MTLSizeMake(total_threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [enc endEncoding];
    });

    // Single GPU→CPU sync: read new_count from keep_prefix[worst_case - 1]
    ctx->syncCB();
    int new_count = keep_prefix.data<int32_t>()[worst_case - 1];
    return new_count;
}
