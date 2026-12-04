import MsplatCore

/// Configuration for Gaussian splatting training.
public struct TrainingConfig {
    public var iterations: Int32 = 30_000
    public var shDegree: Int32 = 3
    public var shDegreeInterval: Int32 = 1_000
    public var ssimWeight: Float = 0.2
    public var numDownscales: Int32 = 2
    public var resolutionSchedule: Int32 = 3_000
    public var refineEvery: Int32 = 100
    public var warmupLength: Int32 = 500
    public var resetAlphaEvery: Int32 = 30
    public var densifyGradThresh: Float = 0.0002
    public var densifySizeThresh: Float = 0.01
    public var stopScreenSizeAt: Int32 = 4_000
    public var splitScreenSize: Float = 0.05
    public var keepCrs: Bool = false
    public var downscaleFactor: Float = 1.0
    /// Stop adding Gaussians once this many exist (0 = no limit). Bounds memory on devices.
    public var maxGaussians: Int32 = 0
    /// Object mode: a sphere around the subject in the dataset's world frame. Radius 0 turns it off.
    public var subjectCenter: (Float, Float, Float) = (0, 0, 0)
    public var subjectRadius: Float = 0
    /// Splitting thresholds relative to normal inside and outside the sphere (outside <= 0: never split).
    public var subjectInsideScale: Float = 1
    public var subjectOutsideScale: Float = 1
    /// Fraction of the starting points kept outside the sphere.
    public var subjectOutsideSeedKeep: Float = 1
    /// Total weight of an L1 pull on the opacities (0 = off). 0.01 trims about a quarter of the splats,
    /// 0.03 about two thirds, at nearly the same held-out quality.
    public var opacityReg: Float = 0
    /// Longest axis over the middle one a splat may have; 0 = no limit.
    public var maxAnisotropy: Float = 0
    /// Longest axis of a splat in metres (for a capture); 0 = no limit.
    public var maxSplatSize: Float = 0
    /// Splitting, cloning and pruning rounds end at this step (0 = half the iterations).
    public var stopSplitAt: Int32 = 0
    /// Train against a random colour behind the splats each step, which makes haze and floaters costly.
    public var randomBackground: Bool = false
    /// Adjust each training camera's pose while training. On a close-up bowl with ARKit poses this gave +0.9 dB
    /// (+3 dB when the only error was a 5 mm position noise on synthetic views).
    public var refinePoses: Bool = false
    /// Radians (rotation) and scene units (shift) per update, with Adam.
    public var poseLearningRate: Float = 0.0005
    /// Pose updates begin at this step, once the splats are roughly in place.
    public var poseStartStep: Int32 = 500
    /// Warp each training photo through its own 9x9 table of small offsets, fitted while training from step 1000, so a
    /// photo's calibration error (focus breathing, rolling shutter, a pose a little off) stops blurring the scene.
    /// Replaces pose refinement: on a 501-photo bowl room at the High schedule, a shift-tolerant detail match of 0.714
    /// against 0.687 with refinement, for about the same time.
    public var calibWarp: Bool = false
    /// Correct each training photo's render for the photo's exposure and colour before the loss: one exposure and
    /// colour balance for the whole photo, then a smooth 16x16 grid of them over the photo and eight brightness levels,
    /// fitted while training (the model after NVIDIA's PPISP, the grid after bilateral guided radiance fields). The phone
    /// changes exposure, white balance and tone mapping from photo to photo, and without the correction the splats take
    /// those differences on themselves: faint coloured blobs in empty space that only show from where no photo was taken.
    /// It fades out over the photos' highlights (70% to 90% brightness), which the phone's tone mapping keeps from
    /// following its exposure: corrected there, windows turned pink and blue seen from new angles. On a 501-photo bowl room
    /// at 10K steps and 1.5M splats, the floaters became much fainter with the windows as before, for the same time. About
    /// 150 KB per training photo, and 24 bytes per pixel of the training image.
    public var colourCorrection: Bool = false
    /// Densification rounds delete splats fainter than this. 0.02 keeps the faint layers fine texture is made of: on a
    /// bowl room at 10K steps and 1.5M splats, a chair's fabric in a close view had 72% of Spirula Studio's fine texture
    /// with it (with the rates below) against 59% at 0.1, and held-out PSNR went from 26.65 to 26.78 dB. With 500k
    /// splats the far parts of a room lost too much to it.
    public var cullOpacity: Float = 0.1
    /// The positions' learning rate, decaying exponentially to `meansLearningRateFinal` at the last step; the
    /// rotations' and the base colours'. Spirula Studio's 0.000256, 3.2e-6, 0.0015 and 0.005 go with `cullOpacity` 0.02.
    public var meansLearningRate: Float = 0.00016
    public var meansLearningRateFinal: Float = 0.0000016
    public var quatsLearningRate: Float = 0.001
    public var featuresDcLearningRate: Float = 0.0025
    /// Background color as (R, G, B) in [0, 1]. Default magenta — high contrast
    /// against typical scenes, makes under-reconstructed regions obvious.
    public var bgColor: (Float, Float, Float) = (0.6130, 0.0101, 0.3984)

    public init() {}

    func toC() -> MsplatConfig {
        var c = msplat_default_config()
        c.iterations = iterations
        c.shDegree = shDegree
        c.shDegreeInterval = shDegreeInterval
        c.ssimWeight = ssimWeight
        c.numDownscales = numDownscales
        c.resolutionSchedule = resolutionSchedule
        c.refineEvery = refineEvery
        c.warmupLength = warmupLength
        c.resetAlphaEvery = resetAlphaEvery
        c.densifyGradThresh = densifyGradThresh
        c.densifySizeThresh = densifySizeThresh
        c.stopScreenSizeAt = stopScreenSizeAt
        c.splitScreenSize = splitScreenSize
        c.keepCrs = keepCrs
        c.downscaleFactor = downscaleFactor
        c.maxGaussians = maxGaussians
        c.subjectCenter = (subjectCenter.0, subjectCenter.1, subjectCenter.2)
        c.subjectRadius = subjectRadius
        c.subjectInsideScale = subjectInsideScale
        c.subjectOutsideScale = subjectOutsideScale
        c.subjectOutsideSeedKeep = subjectOutsideSeedKeep
        c.opacityReg = opacityReg
        c.maxAnisotropy = maxAnisotropy
        c.maxSplatSize = maxSplatSize
        c.stopSplitAt = stopSplitAt
        c.randomBackground = randomBackground
        c.refinePoses = refinePoses
        c.poseLearningRate = poseLearningRate
        c.poseStartStep = poseStartStep
        c.calibWarp = calibWarp
        c.colourCorrection = colourCorrection
        c.cullOpacity = cullOpacity
        c.meansLearningRate = meansLearningRate
        c.meansLearningRateFinal = meansLearningRateFinal
        c.quatsLearningRate = quatsLearningRate
        c.featuresDcLearningRate = featuresDcLearningRate
        c.bgColor = (bgColor.0, bgColor.1, bgColor.2)
        return c
    }
}
