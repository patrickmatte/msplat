#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#include "model.hpp"
#include "kdtree_tensor.hpp"
#include "msplat.hpp"
#include "loaders.hpp"

namespace fs = std::filesystem;

static const double C0 = 0.28209479177387814;

int numShBases(int degree){
    switch(degree){
        case 0: return 1;
        case 1: return 4;
        case 2: return 9;
        case 3: return 16;
        default: return 25;
    }
}

// Metrics on CPU MTensor data
float psnr(const MTensor& rendered, const MTensor& gt) {
    int64_t n = rendered.numel();
    const float *r = rendered.data<float>(), *g = gt.data<float>();
    double mse = 0;
    for (int64_t i = 0; i < n; i++) { double d = r[i] - g[i]; mse += d * d; }
    mse /= n;
    return 10.0f * std::log10(1.0 / mse);
}

float l1_loss(const MTensor& rendered, const MTensor& gt) {
    int64_t n = rendered.numel();
    const float *r = rendered.data<float>(), *g = gt.data<float>();
    double sum = 0;
    for (int64_t i = 0; i < n; i++) sum += std::abs(r[i] - g[i]);
    return (float)(sum / n);
}

// Model constructor
Model::Model(const InputData &inputData, int numCameras,
    int numDownscales, int resolutionSchedule, int shDegree, int shDegreeInterval,
    int refineEvery, int warmupLength, int resetAlphaEvery, float densifyGradThresh, float densifySizeThresh, int stopScreenSizeAt, float splitScreenSize,
    int maxSteps, bool keepCrs,
    const float* bgColor)
    : numCameras(numCameras), numDownscales(numDownscales), resolutionSchedule(resolutionSchedule),
      shDegree(shDegree), shDegreeInterval(shDegreeInterval),
      refineEvery(refineEvery), warmupLength(warmupLength), resetAlphaEvery(resetAlphaEvery),
      stopSplitAt(maxSteps / 2), densifyGradThresh(densifyGradThresh), densifySizeThresh(densifySizeThresh),
      stopScreenSizeAt(stopScreenSizeAt), splitScreenSize(splitScreenSize),
      maxSteps(maxSteps), keepCrs(keepCrs) {

    int64_t numPoints = inputData.points.count;
    scale = inputData.scale;
    memcpy(translation, inputData.translation, sizeof(translation));

    // Means: copy xyz directly to GPU
    means = gpu_empty({numPoints, 3}, DType::Float32);
    memcpy(means.data_ptr(), inputData.points.xyz.data(), numPoints * 3 * sizeof(float));

    // Scales: KD-tree nearest neighbor distances, log'd, repeated 3x
    {
        PointsTensor pt(inputData.points.xyz.data(), numPoints);
        auto sc = pt.scales();  // vector<float> of length numPoints
        scales = gpu_empty({numPoints, 3}, DType::Float32);
        float *sp = scales.data<float>();
        for (int64_t i = 0; i < numPoints; i++) {
            float v = std::log(sc[i]);
            sp[i*3] = sp[i*3+1] = sp[i*3+2] = v;
        }
    }

    // Random quaternions
    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        quats = gpu_empty({numPoints, 4}, DType::Float32);
        float *qp = quats.data<float>();
        for (int64_t i = 0; i < numPoints; i++) {
            float u = dist(rng), v = dist(rng), w = dist(rng);
            qp[i*4+0] = std::sqrt(1-u) * std::sin(2*M_PI*v);
            qp[i*4+1] = std::sqrt(1-u) * std::cos(2*M_PI*v);
            qp[i*4+2] = std::sqrt(u) * std::sin(2*M_PI*w);
            qp[i*4+3] = std::sqrt(u) * std::cos(2*M_PI*w);
        }
    }

    // SH features: f_dc = rgb2sh(rgb), f_rest = zeros
    int dimSh = numShBases(shDegree);
    {
        featuresDc = gpu_empty({numPoints, 3}, DType::Float32);
        float *dp = featuresDc.data<float>();
        const uint8_t *rgb = inputData.points.rgb.data();
        for (int64_t i = 0; i < numPoints; i++) {
            for (int c = 0; c < 3; c++)
                dp[i*3+c] = (float)((rgb[i*3+c] / 255.0 - 0.5) / C0);
        }
        featuresRest = gpu_zeros({numPoints, (int64_t)(dimSh - 1), 3}, DType::Float32);
    }

    // Opacities: logit(0.1) = log(0.1/0.9)
    {
        float logit01 = std::log(0.1f / 0.9f);
        opacities = gpu_empty({numPoints, 1}, DType::Float32);
        float *op = opacities.data<float>();
        for (int64_t i = 0; i < numPoints; i++) op[i] = logit01;
    }

    // Background color — default is magenta (high-contrast against typical scenes,
    // makes under-reconstructed regions obvious during training)
    backgroundColor = gpu_empty({3}, DType::Float32);
    static const float defaultBg[3] = {0.6130f, 0.0101f, 0.3984f};
    memcpy(backgroundColor.data_ptr(), bgColor ? bgColor : defaultBg, 3 * sizeof(float));
    setupOptimizers();
}

void Model::setupOptimizers(){
    releaseOptimizers();


    num_active = means.size(0);
    buf_capacity = num_active + num_active / 2 + 1024;   // densification grows it to exactly what it needs
    auto allocBuf = [&](MTensor &buf, const MTensor &param) {
        auto shape = param.shape();
        shape[0] = buf_capacity;
        buf = gpu_zeros(shape, DType::Float32);
        memcpy(buf.data_ptr(), param.data_ptr(), param.nbytes());
    };
    allocBuf(means_buf, means);
    allocBuf(scales_buf, scales);
    allocBuf(quats_buf, quats);
    allocBuf(featuresDc_buf, featuresDc);
    allocBuf(featuresRest_buf, featuresRest);
    allocBuf(opacities_buf, opacities);

    // Opacity at 0.012 rather than 3DGS's 0.05: on held-out photos +0.2 to +0.4 dB with the same splat
    // count (it keeps splats translucent, so overlapping ones share a surface instead of fighting over it).
    // SH bands above the base colour at 0.002 rather than 3DGS's 0.000125: the bands have little gradient and a
    // short run never trains them. On held-out photos +0.6 to +0.8 dB on four scans, at 5K, 7K and 10K steps.
    static constexpr float lr_init[] = {0.00016f, 0.005f, 0.001f, 0.0025f, 0.002f, 0.012f};
    MTensor *params[] = {&means, &scales, &quats, &featuresDc, &featuresRest, &opacities};
    for (int g = 0; g < N_ADAM_GROUPS; g++) {
        auto shape = params[g]->shape();
        shape[0] = buf_capacity;
        adam_exp_avg_buf[g] = gpu_zeros(shape, DType::Float32);
        adam_exp_avg_sq_buf[g] = gpu_zeros(shape, DType::Float32);
        adam_lr[g] = lr_init[g];
    }
    adam_step_count = 0;
    means_lr_init = 0.00016f;
    means_lr_final = 0.0000016f;

    densify_split_flag = gpu_zeros({buf_capacity}, DType::Int32);
    densify_dup_flag = gpu_zeros({buf_capacity}, DType::Int32);
    densify_split_prefix = gpu_zeros({buf_capacity}, DType::Int32);
    densify_dup_prefix = gpu_zeros({buf_capacity}, DType::Int32);
    densify_keep_flag = gpu_zeros({buf_capacity}, DType::Int32);
    densify_keep_prefix = gpu_zeros({buf_capacity}, DType::Int32);
    int max_blocks = (buf_capacity + 1023) / 1024;
    densify_block_totals = gpu_zeros({max_blocks}, DType::Int32);
    int64_t fr_stride = featuresRest.numel() / featuresRest.size(0);
    densify_compact_scratch = gpu_zeros({(int64_t)buf_capacity * fr_stride}, DType::Float32);
    densify_random_samples = gpu_zeros({buf_capacity, 3}, DType::Float32);

    refreshViews();
}

void Model::setLearningRates(float means, float meansFinal, float quats, float featuresDc){
    means_lr_init = means;
    means_lr_final = meansFinal;
    adam_lr[0] = means;
    adam_lr[2] = quats;
    adam_lr[3] = featuresDc;
}

void Model::releaseOptimizers(){
    for (int g = 0; g < N_ADAM_GROUPS; g++) {
        adam_exp_avg[g].reset(); adam_exp_avg_sq[g].reset();
        adam_exp_avg_buf[g].reset(); adam_exp_avg_sq_buf[g].reset();
    }
    means_buf.reset(); scales_buf.reset(); quats_buf.reset();
    featuresDc_buf.reset(); featuresRest_buf.reset(); opacities_buf.reset();
    densify_split_flag.reset(); densify_dup_flag.reset();
    densify_split_prefix.reset(); densify_dup_prefix.reset();
    densify_keep_flag.reset(); densify_keep_prefix.reset();
    densify_block_totals.reset(); densify_compact_scratch.reset(); densify_random_samples.reset();
}

void Model::schedulersStep(int step){
    float t = std::clamp((float)step / (float)maxSteps, 0.f, 1.f);
    adam_lr[0] = std::exp(std::log(means_lr_init) * (1.f - t) + std::log(means_lr_final) * t);
}

void Model::refreshViews(){
    means = means_buf.view(num_active);
    scales = scales_buf.view(num_active);
    quats = quats_buf.view(num_active);
    featuresDc = featuresDc_buf.view(num_active);
    featuresRest = featuresRest_buf.view(num_active);
    opacities = opacities_buf.view(num_active);
    for (int g = 0; g < N_ADAM_GROUPS; g++) {
        adam_exp_avg[g] = adam_exp_avg_buf[g].view(num_active);
        adam_exp_avg_sq[g] = adam_exp_avg_sq_buf[g].view(num_active);
    }
}

void Model::ensureCapacity(int needed){
    if (needed <= buf_capacity) return;
    // Grow to what is needed plus 10%: the exact population before culling is known (msplat_densify_count), so
    // there is no worst case to reserve for.
    int new_cap = needed + needed / 10;

    // Let the GPU finish so the command buffer lets go of the old buffers: otherwise each one
    // stays alive next to its replacement and growth briefly needs double the memory.
    msplat_gpu_sync();

    // The views (means, scales, ... and the optimiser moments) keep the old buffers alive until
    // refreshViews(). Drop them now, so each old buffer is freed as soon as its replacement exists.
    means = MTensor(); scales = MTensor(); quats = MTensor();
    featuresDc = MTensor(); featuresRest = MTensor(); opacities = MTensor();
    for (int g = 0; g < N_ADAM_GROUPS; g++) { adam_exp_avg[g] = MTensor(); adam_exp_avg_sq[g] = MTensor(); }
    densify_split_flag.reset(); densify_dup_flag.reset(); densify_split_prefix.reset(); densify_dup_prefix.reset();
    densify_keep_flag.reset(); densify_keep_prefix.reset(); densify_block_totals.reset();
    densify_compact_scratch.reset(); densify_random_samples.reset();

    auto grow = [&](MTensor &buf) {
        auto shape = buf.shape();
        shape[0] = new_cap;
        MTensor new_buf = gpu_zeros(shape, DType::Float32);
        size_t copy_bytes = num_active * buf.stride0() * sizeof(float);
        memcpy(new_buf.data_ptr(), buf.data_ptr(), copy_bytes);
        buf = new_buf;
    };
    grow(means_buf); grow(scales_buf); grow(quats_buf);
    grow(featuresDc_buf); grow(featuresRest_buf); grow(opacities_buf);
    for (int g = 0; g < N_ADAM_GROUPS; g++) {
        grow(adam_exp_avg_buf[g]);
        grow(adam_exp_avg_sq_buf[g]);
    }
    densify_split_flag = gpu_zeros({new_cap}, DType::Int32);
    densify_dup_flag = gpu_zeros({new_cap}, DType::Int32);
    densify_split_prefix = gpu_zeros({new_cap}, DType::Int32);
    densify_dup_prefix = gpu_zeros({new_cap}, DType::Int32);
    densify_keep_flag = gpu_zeros({new_cap}, DType::Int32);
    densify_keep_prefix = gpu_zeros({new_cap}, DType::Int32);
    int max_blocks = (new_cap + 1023) / 1024;
    densify_block_totals = gpu_zeros({max_blocks}, DType::Int32);
    int64_t fr_stride = featuresRest_buf.stride0();
    densify_compact_scratch = gpu_zeros({(int64_t)new_cap * fr_stride}, DType::Float32);
    densify_random_samples = gpu_zeros({new_cap, 3}, DType::Float32);

    buf_capacity = new_cap;
    refreshViews();
}

int Model::getDownscaleFactor(int step) {
    int remaining = numDownscales - step / resolutionSchedule;
    return std::max(1 << std::max(remaining, 0), holdDownscale);
}

// Memory the app may still take. On iOS the real figure. Elsewhere unlimited, unless a test pretends otherwise:
// SIM_BLOCK_AFTER_STEP=n says none is left after step n; SIM_PHONE_MB=m models an iPhone that kills the app at m MB,
// with the footprint fitted to phone logs: about 41 bytes per float of every splat (59 floats with SH 3) plus about
// 600 bytes per pixel of the image size training is at (3.2 GB limit seen: 3376 MB).
static int64_t availableMemory(int step, int splats, int64_t floatsPerSplat, int64_t pixels) {
#if TARGET_OS_IPHONE
    (void)step; (void)splats; (void)floatsPerSplat; (void)pixels;
    return (int64_t)os_proc_available_memory();
#else
    static const char *block = getenv("SIM_BLOCK_AFTER_STEP");
    static const char *phone = getenv("SIM_PHONE_MB");
    if (block && step > atoi(block)) return 0;
    if (phone) {
        // The phone's footprint also crept up by about 28 MB at every densification round from step 1000 on (3.36 GB at
        // full size, 350 MB more than splats and pixels explain): SIM_CREEP_MB per round, up to step SIM_CREEP_STOP.
        const char *creep = getenv("SIM_CREEP_MB"), *creepStop = getenv("SIM_CREEP_STOP");
        const double creepMB = creep ? atof(creep) * std::max(0, std::min(step, creepStop ? atoi(creepStop) : 3000) - 1000) / 100 : 0;
        return (int64_t)((atof(phone) - creepMB) * 1048576.0) - ((int64_t)splats * floatsPerSplat * 41 + pixels * 600);
    }
    return (int64_t)1 << 40;
#endif
}

#if !TARGET_OS_IPHONE
#include <mach/mach.h>
// test only: MEM_LOG=1 prints the process footprint at every densification round
static void logFootprint(int step, int splats, int capacity) {
    if (!getenv("MEM_LOG")) return;
    task_vm_info_data_t info; mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS)
        fprintf(stderr, "[footprint] step %d splats %d capacity %d: %.0f MB\n", step, splats, capacity, info.phys_footprint / 1048576.0);
}
#endif

// What stepping up to a larger image costs, per extra pixel. On a phone, 960x720 to 1920x1440 took 929 MB (about 448 bytes
// a pixel) with 1.43M splats and the photo warp, since the SSIM loss keeps 9 floats a pixel instead of 30; 1092 to
// 1100 MB before that, in four runs of 792k to 1.18M splats, whatever the splat count. It was 650, measured on an older
// build (+1.3 GB), where a run reached 3357 MB of the 3376 MB limit and was killed by the first preview render; with 650
// the guard below stopped a 1.5M-limit run at 1.2M splats with 900 MB still free at its peak.
static constexpr int64_t kBytesPerExtraPixel = 470;
// The colour correction keeps two more colour images a pixel (the render after each of its two steps).
static constexpr int64_t kColourCorrectionBytesPerPixel = 24;

int64_t Model::bytesPerExtraPixel() const {
    return kBytesPerExtraPixel + (colourCorrection ? kColourCorrectionBytesPerPixel : 0);
}

void Model::afterTrain(int step){
    if (!radii.defined()) return;

    // Without the room for a larger image, the run finishes at the size it is at: a little less sharp, but it finishes.
    {
        const int now = getDownscaleFactor(step), next = getDownscaleFactor(step + 1);
        if (next < now && fullPixels > 0) {
            const int64_t extraPixels = fullPixels / ((int64_t)next * next) - fullPixels / ((int64_t)now * now);
            const int64_t needed = extraPixels * bytesPerExtraPixel() + 150LL * 1024 * 1024;
            const int64_t available = availableMemory(step, num_active, 14 + featuresRest_buf.stride0(), (int64_t)lastWidth * lastHeight);
            if (available < needed) {
                holdDownscale = now;
                fprintf(stderr, "[mem] %lld MB available, %lld MB needed for larger images: training stays at 1/%d size\n",
                        (long long)(available >> 20), (long long)(needed >> 20), now);
            }
        }
    }

    if (step % refineEvery == 0 && step > warmupLength){
#if !TARGET_OS_IPHONE
        logFootprint(step, num_active, buf_capacity);
#endif
        int resetInterval = resetAlphaEvery * refineEvery;
        bool doDensification = step < stopSplitAt && step % resetInterval > numCameras + refineEvery;

        // Out of memory kills the app, so look before adding anything: stop growing the buffers when little is left.
        // Training will still step up to larger images (and a preview render needs room too): keep what that takes
        // free. Blocked growth does not end densification: rounds that fit in the buffers already allocated still run.
        const int64_t currentPixels = (int64_t)lastWidth * lastHeight;
        const int64_t resolutionReserve = std::max<int64_t>(fullPixels - currentPixels, 0) * bytesPerExtraPixel() + fullPixels * 50;
        if (doDensification && !memoryStopped && availableMemory(step, num_active, 14 + featuresRest_buf.stride0(), currentPixels) < 250LL * 1024 * 1024 + resolutionReserve) {
            memoryStopped = true;
            fprintf(stderr, "[mem] the splat buffers stop growing at %d splats: %lld MB available, %lld MB kept for larger images\n", num_active,
                    (long long)(availableMemory(step, num_active, 14 + featuresRest_buf.stride0(), currentPixels) >> 20), (long long)(resolutionReserve >> 20));
        }

        if (doDensification){
            int numPointsBefore = num_active;

            float half_max_dim = 0.5f * static_cast<float>((std::max)(lastWidth, lastHeight));
            int check_screen = (step < stopScreenSizeAt) ? 1 : 0;
            bool checkHuge = step > 3000;       // not tied to the opacity reset, which a run can switch off
            int fr_stride = (int)featuresRest_buf.stride0();

            if (subjectRadius > 0) {
                float c[3] = {(subjectCenter[0] - translation[0]) * scale,
                              (subjectCenter[1] - translation[1]) * scale,
                              (subjectCenter[2] - translation[2]) * scale};
                msplat_set_subject_region(c, subjectRadius * scale, subjectInsideScale, subjectOutsideScale);
            } else {
                float zero[3] = {0, 0, 0};
                msplat_set_subject_region(zero, 0, 1, 1);
            }

            // How many slots does this round need?
            int splits = 0;
            int populationBeforeCull = msplat_densify_count(
                num_active, densifyGradThresh, densifySizeThresh, splitScreenSize, check_screen,
                xysGradNorm, visCounts, max2DSize, half_max_dim, means_buf, scales_buf,
                densify_split_flag, densify_dup_flag, densify_split_prefix, densify_dup_prefix,
                densify_block_totals, &splits);
            // The most the round may reach before its cull: what the buffers hold once they cannot grow (the phone is
            // short of memory), and never more than the splat limit. The buffers alone do not keep to the limit: they
            // start at 1.5 times the seed points, and a room capture can have more of those than the limit (623k seeds
            // for a 500k limit reached 915k splats).
            const int64_t room = std::min<int64_t>(memoryStopped ? buf_capacity : INT64_MAX,
                                                   maxGaussians > 0 ? std::max(maxGaussians, numPointsBefore) : INT64_MAX);
            // A round that needs more still runs, with a higher split threshold: only the splats with the strongest
            // gradient split, and the faint ones it prunes make room, so the budget moves to where the detail is
            // instead of freezing where it happened to be. If even that is too many (seeds past the limit), the round
            // only prunes: culling noisy seed points helps quality.
            float splitThreshold = densifyGradThresh;
            if (doDensification && populationBeforeCull > room) {
                for (int attempt = 0; attempt < 11 && populationBeforeCull > room; attempt++) {
                    splitThreshold = attempt < 10 ? splitThreshold * 1.5f : INFINITY;
                    populationBeforeCull = msplat_densify_count(
                        num_active, splitThreshold, densifySizeThresh, splitScreenSize, check_screen,
                        xysGradNorm, visCounts, max2DSize, half_max_dim, means_buf, scales_buf,
                        densify_split_flag, densify_dup_flag, densify_split_prefix, densify_dup_prefix,
                        densify_block_totals, &splits);
                }
            }
            bool fits = populationBeforeCull <= buf_capacity;
#if !TARGET_OS_IPHONE
            if (getenv("GOV_OLD") && memoryStopped) doDensification = false;     // test only: the old rule, no rounds once the memory is short
#endif

            // Memory governor. Growing the buffers costs about 40 bytes per float of a splat per new slot (an
            // SH 3 splat has 59 floats: about 2.4 KB), plus the largest array, the SH coefficients, alive
            // twice while it is copied. If iOS says there is no room for that plus a margin, stop adding
            // splats rather than be killed.
            if (doDensification && !fits) {
                const int64_t newCap = populationBeforeCull + populationBeforeCull / 10;
                const int64_t floatsPerSlot = 14 + featuresRest_buf.stride0();
                const int64_t growBytes = (newCap - buf_capacity) * floatsPerSlot * 40
                    + newCap * featuresRest_buf.stride0() * 4;
                const int64_t margin = 300LL * 1024 * 1024 + resolutionReserve;
                const int64_t available = availableMemory(step, num_active, 14 + featuresRest_buf.stride0(), currentPixels);
                if (available < growBytes + margin) {
                    memoryStopped = true;
                    doDensification = false;
                    fprintf(stderr, "[mem] the splat buffers stop growing at %d splats: %lld MB available, about %lld MB needed\n",
                            num_active, (long long)(available >> 20), (long long)((growBytes + margin) >> 20));
                }
            }

            if (doDensification) {
                ensureCapacity(populationBeforeCull);
                fr_stride = (int)featuresRest_buf.stride0();

                // Random offsets for the split children (CPU randn, shared memory)
                {
                    std::mt19937 rng(step);
                    std::normal_distribution<float> dist(0.0f, 1.0f);
                    float *p = densify_random_samples.data<float>();
                    for (int64_t i = 0; i < 2 * (int64_t)splits * 3; i++) p[i] = dist(rng);
                }

                int new_count = msplat_densify(
                    num_active, buf_capacity,
                    splitThreshold, densifySizeThresh, splitScreenSize, check_screen,
                    cullAlpha, 0.5f, 0.15f, checkHuge ? 1 : 0,
                    xysGradNorm, visCounts, max2DSize, half_max_dim,
                    means_buf, scales_buf, quats_buf,
                    featuresDc_buf, featuresRest_buf, opacities_buf, fr_stride,
                    adam_exp_avg_buf, adam_exp_avg_sq_buf,
                    densify_split_flag, densify_dup_flag,
                    densify_split_prefix, densify_dup_prefix,
                    densify_keep_flag, densify_keep_prefix,
                    densify_block_totals, densify_compact_scratch,
                    densify_random_samples, populationBeforeCull
                );

                num_active = new_count;
                refreshViews();
                std::cout << "Densified: " << numPointsBefore << " -> " << num_active << " gaussians" << std::endl;
            }
        }

        if (step < stopSplitAt && step % resetInterval == refineEvery){
            msplat_gpu_sync();
            constexpr float resetLogit = -1.3862943611198906f;
            float *op = opacities.data<float>();
            for (int64_t i = 0; i < opacities.numel(); i++)
                if (op[i] > resetLogit) op[i] = resetLogit;

            adam_exp_avg[5].zero();
            adam_exp_avg_sq[5].zero();
            fprintf(stderr, "Opacity reset at step %d\n", step);
        }

        if ((maxAnisotropy > 1 || maxSplatSize > 0) && step > warmupLength) limitAnisotropy();

        xysGradNorm.reset();
        visCounts.reset();
        max2DSize.reset();
    }
}

void Model::limitAnisotropy() {
    msplat_gpu_sync();
    float *s = scales.data<float>();                 // log scales, one row of three per splat
    const int64_t n = scales.size(0);
    const float ratioLimit = maxAnisotropy > 1 ? std::log(maxAnisotropy) : 1e30f;
    // training works in a normalised frame: metres times `scale`
    const float sizeLimit = maxSplatSize > 0 ? std::log(maxSplatSize * scale) : 1e30f;
    int64_t shortened = 0, capped = 0;
    for (int64_t i = 0; i < n; i++) {
        float *a = s + i * 3;
        for (int k = 0; k < 3; k++) if (a[k] > sizeLimit) { a[k] = sizeLimit; capped++; }
        int hi = 0;
        for (int k = 1; k < 3; k++) if (a[k] > a[hi]) hi = k;
        float mid = -1e30f;
        for (int k = 0; k < 3; k++) if (k != hi && a[k] > mid) mid = a[k];
        if (a[hi] - mid > ratioLimit) { a[hi] = mid + ratioLimit; shortened++; }
    }
    if ((shortened > 0 || capped > 0) && (anisotropyReports++ % 10) == 0) {
        if (shortened > 0)
            fprintf(stderr, "[shape] %lld of %lld splats shortened to %.1fx their middle axis\n",
                    (long long)shortened, (long long)n, maxAnisotropy);
        if (capped > 0)
            fprintf(stderr, "[shape] %lld splat axes capped at %.1f m\n", (long long)capped, maxSplatSize);
    }
}

void Model::save(const std::string &filename, int step) {
    std::string ext = fs::path(filename).extension().string();
    if (ext == ".splat")
        saveSplat(filename);
    else
        savePly(filename, step);
    fprintf(stderr, "Saved %s\n", filename.c_str());
}

void Model::savePly(const std::string &filename, int step){
    GaussianParams p{means, scales, quats, featuresDc, featuresRest, opacities,
                     scale, {translation[0], translation[1], translation[2]}, keepCrs};
    saveGaussianPly(filename, p, step);
}

void Model::saveSplat(const std::string &filename){
    GaussianParams p{means, scales, quats, featuresDc, featuresRest, opacities,
                     scale, {translation[0], translation[1], translation[2]}, keepCrs};
    saveGaussianSplat(filename, p);
}

int Model::loadPly(const std::string &filename){
    auto g = loadGaussianPly(filename, scale, translation, keepCrs);
    means = g.means;
    scales = g.scales;
    quats = g.quats;
    featuresDc = g.featuresDc;
    featuresRest = g.featuresRest;
    opacities = g.opacities;
    setupOptimizers();
    return g.step;
}

// ── Checkpoint save/load ────────────────────────────────────────────────────

static constexpr uint32_t CKPT_MAGIC = 0x4C50534D; // "MSPL"
static constexpr uint32_t CKPT_VERSION = 1;

static void writeTensor(std::ofstream &f, MTensor &t) {
    uint32_t ndim = t.ndim();
    f.write(reinterpret_cast<const char*>(&ndim), sizeof(ndim));
    for (int i = 0; i < (int)ndim; i++) {
        int64_t s = t.size(i);
        f.write(reinterpret_cast<const char*>(&s), sizeof(s));
    }
    uint64_t bytes = t.nbytes();
    f.write(reinterpret_cast<const char*>(&bytes), sizeof(bytes));
    f.write(reinterpret_cast<const char*>(t.data_ptr()), bytes);
}

static MTensor readTensor(std::ifstream &f) {
    uint32_t ndim;
    f.read(reinterpret_cast<char*>(&ndim), sizeof(ndim));
    std::vector<int64_t> shape(ndim);
    for (uint32_t i = 0; i < ndim; i++)
        f.read(reinterpret_cast<char*>(&shape[i]), sizeof(int64_t));
    uint64_t bytes;
    f.read(reinterpret_cast<char*>(&bytes), sizeof(bytes));
    MTensor t = gpu_empty(shape, DType::Float32);
    f.read(reinterpret_cast<char*>(t.data_ptr()), bytes);
    return t;
}

void Model::saveCheckpoint(const std::string &filename, int step) {
    msplat_gpu_sync();

    std::ofstream f(filename, std::ios::binary);
    if (!f.is_open()) throw std::runtime_error("Cannot open checkpoint file for writing: " + filename);

    // Header
    f.write(reinterpret_cast<const char*>(&CKPT_MAGIC), sizeof(CKPT_MAGIC));
    f.write(reinterpret_cast<const char*>(&CKPT_VERSION), sizeof(CKPT_VERSION));

    // Scalar state
    uint32_t u;
    u = (uint32_t)step;            f.write(reinterpret_cast<const char*>(&u), sizeof(u));
    u = (uint32_t)num_active;      f.write(reinterpret_cast<const char*>(&u), sizeof(u));
    u = (uint32_t)shDegree;        f.write(reinterpret_cast<const char*>(&u), sizeof(u));
    u = (uint32_t)adam_step_count;  f.write(reinterpret_cast<const char*>(&u), sizeof(u));

    // Adam learning rates
    f.write(reinterpret_cast<const char*>(adam_lr), sizeof(adam_lr));
    f.write(reinterpret_cast<const char*>(&means_lr_init), sizeof(means_lr_init));
    f.write(reinterpret_cast<const char*>(&means_lr_final), sizeof(means_lr_final));

    // Gaussian parameters (views — only num_active elements)
    writeTensor(f, means);
    writeTensor(f, scales);
    writeTensor(f, quats);
    writeTensor(f, featuresDc);
    writeTensor(f, featuresRest);
    writeTensor(f, opacities);

    // Optimizer state
    for (int g = 0; g < N_ADAM_GROUPS; g++) writeTensor(f, adam_exp_avg[g]);
    for (int g = 0; g < N_ADAM_GROUPS; g++) writeTensor(f, adam_exp_avg_sq[g]);

    f.close();
    std::cout << "Checkpoint saved: " << filename << " (step " << step
              << ", " << num_active << " gaussians, "
              << fs::file_size(filename) / (1024*1024) << " MB)" << std::endl;
}

int Model::loadCheckpoint(const std::string &filename) {
    std::ifstream f(filename, std::ios::binary);
    if (!f.is_open()) throw std::runtime_error("Cannot open checkpoint file: " + filename);

    // Header
    uint32_t magic, version;
    f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    f.read(reinterpret_cast<char*>(&version), sizeof(version));
    if (magic != CKPT_MAGIC) throw std::runtime_error("Not a valid msplat checkpoint file");
    if (version != CKPT_VERSION) throw std::runtime_error("Unsupported checkpoint version: " + std::to_string(version));

    // Scalar state
    uint32_t step, numPts, shDeg, adamSteps;
    f.read(reinterpret_cast<char*>(&step), sizeof(step));
    f.read(reinterpret_cast<char*>(&numPts), sizeof(numPts));
    f.read(reinterpret_cast<char*>(&shDeg), sizeof(shDeg));
    f.read(reinterpret_cast<char*>(&adamSteps), sizeof(adamSteps));

    f.read(reinterpret_cast<char*>(adam_lr), sizeof(adam_lr));
    f.read(reinterpret_cast<char*>(&means_lr_init), sizeof(means_lr_init));
    f.read(reinterpret_cast<char*>(&means_lr_final), sizeof(means_lr_final));
    adam_step_count = (int)adamSteps;

    // Gaussian parameters — read into fresh tensors
    means = readTensor(f);
    scales = readTensor(f);
    quats = readTensor(f);
    featuresDc = readTensor(f);
    featuresRest = readTensor(f);
    opacities = readTensor(f);

    // Optimizer state
    for (int g = 0; g < N_ADAM_GROUPS; g++) adam_exp_avg[g] = readTensor(f);
    for (int g = 0; g < N_ADAM_GROUPS; g++) adam_exp_avg_sq[g] = readTensor(f);

    f.close();

    // Rebuild backing buffers with loaded data (don't call setupOptimizers —
    // it would zero the optimizer state we just loaded)
    num_active = (int)numPts;
    // Room for the next densification round; densification grows it to exactly what it needs. With a splat limit, no
    // more room than a normal run would have: past the limit a round only runs in the room the buffers already have,
    // so 50% spare let a run paused and resumed at step 3000 of 7000 grow to 722k splats for a 500k limit.
    int64_t room = num_active / 2 + 1024;
    if (maxGaussians > 0)
        room = std::min<int64_t>(room, std::max<int64_t>(maxGaussians - num_active, 0) + num_active / 10 + 1024);
    buf_capacity = num_active + (int)room;

    // Copy gaussian params into oversized backing buffers
    auto allocBuf = [&](MTensor &buf, const MTensor &param) {
        auto shape = param.shape();
        shape[0] = buf_capacity;
        buf = gpu_zeros(shape, DType::Float32);
        memcpy(buf.data_ptr(), param.data_ptr(), param.nbytes());
    };
    allocBuf(means_buf, means);
    allocBuf(scales_buf, scales);
    allocBuf(quats_buf, quats);
    allocBuf(featuresDc_buf, featuresDc);
    allocBuf(featuresRest_buf, featuresRest);
    allocBuf(opacities_buf, opacities);

    // Copy optimizer state into oversized backing buffers
    for (int g = 0; g < N_ADAM_GROUPS; g++) {
        auto shape = adam_exp_avg[g].shape();
        shape[0] = buf_capacity;
        MTensor avg_buf = gpu_zeros(shape, DType::Float32);
        MTensor sq_buf = gpu_zeros(shape, DType::Float32);
        memcpy(avg_buf.data_ptr(), adam_exp_avg[g].data_ptr(), adam_exp_avg[g].nbytes());
        memcpy(sq_buf.data_ptr(), adam_exp_avg_sq[g].data_ptr(), adam_exp_avg_sq[g].nbytes());
        adam_exp_avg_buf[g] = avg_buf;
        adam_exp_avg_sq_buf[g] = sq_buf;
    }

    // Allocate densification scratch buffers
    densify_split_flag = gpu_zeros({buf_capacity}, DType::Int32);
    densify_dup_flag = gpu_zeros({buf_capacity}, DType::Int32);
    densify_split_prefix = gpu_zeros({buf_capacity}, DType::Int32);
    densify_dup_prefix = gpu_zeros({buf_capacity}, DType::Int32);
    densify_keep_flag = gpu_zeros({buf_capacity}, DType::Int32);
    densify_keep_prefix = gpu_zeros({buf_capacity}, DType::Int32);
    int max_blocks = (buf_capacity + 1023) / 1024;
    densify_block_totals = gpu_zeros({max_blocks}, DType::Int32);
    int64_t fr_stride = featuresRest.numel() / featuresRest.size(0);
    densify_compact_scratch = gpu_zeros({(int64_t)buf_capacity * fr_stride}, DType::Float32);
    densify_random_samples = gpu_zeros({buf_capacity, 3}, DType::Float32);

    refreshViews();

    std::cout << "Checkpoint loaded: " << filename << " (step " << step
              << ", " << num_active << " gaussians)" << std::endl;

    return (int)step;
}

Model::CamSetup Model::prepareCam(Camera& cam, int step) {
    const float sf = getDownscaleFactor(step);
    CamSetup s;
    s.fx = cam.fx / sf; s.fy = cam.fy / sf;
    s.cx = cam.cx / sf; s.cy = cam.cy / sf;
    s.height = static_cast<int>(cam.height / sf);
    s.width = static_cast<int>(cam.width / sf);

    float fovX = 2.0f * std::atan(s.width / (2.0f * s.fx));
    float fovY = 2.0f * std::atan(s.height / (2.0f * s.fy));

    if (!cam.cachedViewMat.defined() || cam.cachedFovX != fovX || cam.cachedFovY != fovY) {
        const float *d = cam.camToWorld;
        float R[3][3], Rinv[3][3], T[3], Tinv[3];
        for (int i = 0; i < 3; i++) {
            R[i][0] = d[i*4+0]; R[i][1] = -d[i*4+1]; R[i][2] = -d[i*4+2]; T[i] = d[i*4+3];
        }
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Rinv[i][j] = R[j][i];
        for (int i = 0; i < 3; i++) Tinv[i] = -(Rinv[i][0]*T[0] + Rinv[i][1]*T[1] + Rinv[i][2]*T[2]);
        float vm[16] = { Rinv[0][0],Rinv[0][1],Rinv[0][2],Tinv[0], Rinv[1][0],Rinv[1][1],Rinv[1][2],Tinv[1], Rinv[2][0],Rinv[2][1],Rinv[2][2],Tinv[2], 0,0,0,1 };
        float t_p = 0.001f * std::tan(0.5f * fovY), r_p = 0.001f * std::tan(0.5f * fovX);
        float pm[16] = { 0.001f/r_p,0,0,0, 0,0.001f/t_p,0,0, 0,0,(1000.0f+0.001f)/(1000.0f-0.001f),-1000.0f*0.001f/(1000.0f-0.001f), 0,0,1,0 };
        float pvm[16] = {};
        for (int i=0;i<4;i++) for (int j=0;j<4;j++) for (int k=0;k<4;k++) pvm[i*4+j] += pm[i*4+k] * vm[k*4+j];

        cam.cachedViewMat = gpu_empty({4, 4}, DType::Float32);
        memcpy(cam.cachedViewMat.data_ptr(), vm, sizeof(vm));
        cam.cachedProjViewMat = gpu_empty({4, 4}, DType::Float32);
        memcpy(cam.cachedProjViewMat.data_ptr(), pvm, sizeof(pvm));
        cam.cachedCamPos[0] = T[0]; cam.cachedCamPos[1] = T[1]; cam.cachedCamPos[2] = T[2];
        cam.cachedFovX = fovX; cam.cachedFovY = fovY;
    }

    s.degreesToUse = (std::min<int>)(step / shDegreeInterval, shDegree);
    int b = featuresRest.size(-2) + 1;
    s.degree = (b <= 1) ? 0 : (b <= 4) ? 1 : (b <= 9) ? 2 : (b <= 16) ? 3 : 4;
    s.tileBounds = std::make_tuple(
        (s.width + BLOCK_X - 1) / BLOCK_X,
        (s.height + BLOCK_Y - 1) / BLOCK_Y, 1);
    s.cam_pos[0] = cam.cachedCamPos[0];
    s.cam_pos[1] = cam.cachedCamPos[1];
    s.cam_pos[2] = cam.cachedCamPos[2];

    return s;
}

MTensor Model::render(Camera& cam, int step){
    auto s = prepareCam(cam, step);
    return msplat_render(
        means.size(0), means, scales, 1.0f,
        quats, cam.cachedViewMat, cam.cachedProjViewMat, s.fx, s.fy, s.cx, s.cy,
        s.height, s.width, s.tileBounds, 0.01f,
        s.degree, s.degreesToUse, s.cam_pos, featuresDc, featuresRest,
        opacities, backgroundColor);
}

void Model::fullIteration(Camera& cam, int step, MTensor &gt, float ssimWeight){
    auto s = prepareCam(cam, step);
    lastHeight = s.height; lastWidth = s.width;
    fullPixels = std::max<int64_t>(fullPixels, (int64_t)cam.width * cam.height);
    int numPoints = means.size(0);

    // Initialize SSIM window (once)
    if (!window2d.defined()) {
        auto w = createSSIMWindow(11, 1.5f);
        window2d = gpu_empty({11, 11}, DType::Float32);
        memcpy(window2d.data_ptr(), w.data(), w.size() * sizeof(float));
    }

    adam_step_count++;
    float bc1 = 1.0f - std::pow(adam_beta1, adam_step_count);
    float bc2 = 1.0f - std::pow(adam_beta2, adam_step_count);
    MTensor adam_p[N_ADAM_GROUPS];
    MTensor adam_ea[N_ADAM_GROUPS], adam_eas[N_ADAM_GROUPS];
    float adam_ss[N_ADAM_GROUPS], adam_bc2s[N_ADAM_GROUPS];
    MTensor *params[] = {&means, &scales, &quats, &featuresDc, &featuresRest, &opacities};
    for (int i = 0; i < N_ADAM_GROUPS; ++i) {
        adam_p[i] = *params[i];
        adam_ea[i] = adam_exp_avg[i];
        adam_eas[i] = adam_exp_avg_sq[i];
        adam_ss[i] = adam_lr[i] / bc1;
        adam_bc2s[i] = std::sqrt(bc2);
    }

    if (!xysGradNorm.defined()) {

        xysGradNorm = gpu_zeros({numPoints}, DType::Float32);
        visCounts = gpu_zeros({numPoints}, DType::Float32);
        max2DSize = gpu_zeros({numPoints}, DType::Float32);
    }

    float invMaxDim = 1.0f / static_cast<float>((std::max)(lastHeight, lastWidth));
    float lossInvN = 1.0f / (float)(s.height * s.width * 3);

    // Spread over the splats, but never over fewer than 50k: the pull on each splat grows as their number
    // shrinks, so a small object (a few thousand splats) would otherwise be pruned away to almost nothing.
    msplat_set_opacity_reg(opacityReg / (float)std::max(50000, numPoints));

    MTensor* background = &backgroundColor;
    if (randomBackground) {
        constexpr int kSlots = 256;
        if (!backgroundRing.defined()) backgroundRing = gpu_zeros({kSlots, 4}, DType::Float32);
        static std::mt19937 bgRng(12345);
        std::uniform_real_distribution<float> uniform(0.f, 1.f);
        const int slot = backgroundSlot++ % kSlots;
        float* colour = backgroundRing.data<float>() + slot * 4;
        for (int c = 0; c < 3; c++) colour[c] = uniform(bgRng);
        msplat_set_background_offset((size_t)slot * 4 * sizeof(float));
        background = &backgroundRing;
    }

    msplat_request_pose_gradient(wantPoseGradient, s.cam_pos);
    // Each training photo warped through its own table, fitted as it trains: the camera's small calibration errors
    // (focus breathing, rolling shutter, a pose a little off) stop blurring the scene. Off for the first steps, while
    // the splats are far from the photos.
    const bool warpThis = calibWarp && warpCamera >= 0 && warpCamera < numCameras && step >= calibWarpStart;
    if (warpThis && !calibTable.defined())
        calibTable = gpu_zeros({(int64_t)numCameras * kCalibGrid * kCalibGrid * 2}, DType::Float32);
    msplat_set_calib_warp(warpThis, &calibTable, warpCamera, kCalibGrid);
    // Each training photo's render corrected for the photo's exposure and colour before the loss, from the first step.
    const bool correctThis = colourCorrection && warpCamera >= 0 && warpCamera < numCameras;
    if (correctThis && !ppGrids.defined()) {
        const int64_t nodes = (int64_t)kPpGridW * kPpGridH * kPpGridD;
        ppPhotos = gpu_zeros({(int64_t)numCameras * 9}, DType::Float32);
        ppPhotoAcc = gpu_zeros({(int64_t)numCameras * 9}, DType::Float32);
        ppGrids = gpu_zeros({(int64_t)numCameras * nodes * 9}, DType::Float32);
        ppGridAcc = gpu_zeros({(int64_t)numCameras * nodes * 9}, DType::Float32);
    }
    msplat_set_ppisp(correctThis, &ppPhotos, &ppPhotoAcc, &ppGrids, &ppGridAcc, warpCamera, numCameras);

    auto [r, loss] = msplat_train_step(
        numPoints, means, scales, 1.0f,
        quats, cam.cachedViewMat, cam.cachedProjViewMat, s.fx, s.fy, s.cx, s.cy,
        s.height, s.width, s.tileBounds, 0.01f,
        s.degree, s.degreesToUse, s.cam_pos, featuresDc, featuresRest,
        opacities, *background, gt, window2d, ssimWeight,
        lossInvN, (int)featuresRest.size(-2),
        N_ADAM_GROUPS,
        adam_p, adam_ea, adam_eas,
        adam_ss, adam_bc2s,
        adam_beta1, adam_beta2, adam_eps,
        visCounts, xysGradNorm, max2DSize, invMaxDim);
    msplat_set_background_offset(0);
    msplat_request_pose_gradient(false, s.cam_pos);
    msplat_set_calib_warp(false, nullptr, 0, kCalibGrid);
    msplat_set_ppisp(false, nullptr, nullptr, nullptr, nullptr, 0, 0);

    radii = r;
}
