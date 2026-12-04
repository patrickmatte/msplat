import MsplatCore
import Foundation

/// Trains a 3D Gaussian Splatting scene on a dataset.
public class GaussianTrainer {
    private let handle: MsplatTrainer

    /// Create a trainer.
    /// - Parameters:
    ///   - dataset: The loaded dataset. Must outlive the trainer.
    ///   - config: Training configuration.
    public init(dataset: GaussianDataset, config: TrainingConfig = TrainingConfig()) {
        handle = msplat_trainer_create(dataset.handle, config.toC())
    }

    deinit {
        msplat_trainer_destroy(handle)
        msplat_cleanup()
    }

    /// Run one training step.
    @discardableResult
    public func step() -> TrainingStats {
        TrainingStats(from: msplat_trainer_step(handle))
    }

    /// Train for all remaining iterations (blocking, no progress callbacks).
    /// For progress reporting, use `step()` in a loop instead.
    public func train() {
        msplat_trainer_train(handle)
    }

    /// Evaluate on held-out test views.
    public func evaluate() -> EvalMetrics {
        EvalMetrics(from: msplat_trainer_evaluate(handle))
    }

    /// Evaluate on held-out views after a few pose-only updates of each one. Use it when the training cameras
    /// were refined (`TrainingConfig.refinePoses`): the held-out poses are still ARKit's. It disturbs the
    /// optimiser state, so call it after the checkpoint is saved.
    public func evaluateAligned(steps: Int = 30, learningRate: Float = 0.003) -> EvalMetrics {
        EvalMetrics(from: msplat_trainer_evaluate_aligned(handle, Int32(steps), learningRate))
    }

    /// Saves the (refined) training camera poses; pair it with a checkpoint.
    @discardableResult
    public func savePoses(to path: String) -> Bool {
        msplat_trainer_save_poses(handle, path)
    }

    /// Restores poses saved by `savePoses`. False when the file is missing or was made for another set of views.
    @discardableResult
    public func loadPoses(from path: String) -> Bool {
        msplat_trainer_load_poses(handle, path)
    }

    /// Saves the training photos' calibration warp tables (`TrainingConfig.calibWarp`); pair it with a checkpoint.
    /// Before the warp has started there is nothing to save, and it succeeds.
    @discardableResult
    public func saveCalibWarp(to path: String) -> Bool {
        msplat_trainer_save_calib_warp(handle, path)
    }

    /// Restores tables saved by `saveCalibWarp`. False when the file is missing or was made for another set of views.
    @discardableResult
    public func loadCalibWarp(from path: String) -> Bool {
        msplat_trainer_load_calib_warp(handle, path)
    }

    /// Saves the training photos' colour corrections (`TrainingConfig.colourCorrection`); pair it with a checkpoint.
    /// Before the first corrected step there is nothing to save, and it succeeds.
    @discardableResult
    public func saveColourCorrection(to path: String) -> Bool {
        msplat_trainer_save_colour_correction(handle, path)
    }

    /// Restores corrections saved by `saveColourCorrection`. False when the file is missing or was made for another set
    /// of views.
    @discardableResult
    public func loadColourCorrection(from path: String) -> Bool {
        msplat_trainer_load_colour_correction(handle, path)
    }

    /// Render a camera view as RGB float32 pixel data.
    public func render(cameraIndex: Int, useTest: Bool = false) -> PixelData {
        let buf = msplat_trainer_render(handle, Int32(cameraIndex), useTest)
        let count = Int(buf.width) * Int(buf.height) * 3
        let data = Array(UnsafeBufferPointer(start: buf.data, count: count))
        free(buf.data)
        return PixelData(pixels: data, width: Int(buf.width), height: Int(buf.height))
    }

    /// Render from an arbitrary camera-to-world pose (4x4 row-major, OpenGL convention).
    /// Uses intrinsics (focal length, resolution) from the given reference camera.
    public func renderFromPose(camToWorld: [Float], refCameraIndex: Int = 0) -> PixelData {
        precondition(camToWorld.count == 16)
        let buf = camToWorld.withUnsafeBufferPointer { ptr in
            msplat_trainer_render_pose(handle, ptr.baseAddress!, Int32(refCameraIndex))
        }
        let count = Int(buf.width) * Int(buf.height) * 3
        let data = Array(UnsafeBufferPointer(start: buf.data, count: count))
        free(buf.data)
        return PixelData(pixels: data, width: Int(buf.width), height: Int(buf.height))
    }

    /// Zero-copy render from an arbitrary camera pose into a pre-allocated RGBA uint8 buffer.
    /// For real-time display loops where allocation overhead matters.
    ///
    /// Pass `nil` for `rgba` to query dimensions without rendering (for buffer pre-allocation).
    /// Buffer must hold at least `width × height × 4` bytes.
    public func renderFromPoseToBuffer(camToWorld: [Float], refCameraIndex: Int = 0,
                                       rgba: UnsafeMutablePointer<UInt8>?,
                                       width: inout Int32, height: inout Int32) {
        precondition(camToWorld.count == 16)
        camToWorld.withUnsafeBufferPointer { ptr in
            msplat_trainer_render_pose_to_buffer(handle, ptr.baseAddress!, Int32(refCameraIndex),
                                                 rgba, &width, &height)
        }
    }

    /// Export scene as PLY.
    public func exportPly(to path: String) {
        msplat_trainer_export_ply(handle, path)
    }

    /// Writes the PLY without the splats that fall outside the subject masks in too many views.
    /// `maskFolder` holds `<image name>.png` per training view (white = subject). Returns the number
    /// of splats written, or nil when too few masks were readable (nothing is written then).
    public func exportPly(to path: String, insideMasksOf maskFolder: String, maxOutsideShare: Float = 0.18) -> Int? {
        let kept = msplat_trainer_export_ply_inside_masks(handle, path, maskFolder, maxOutsideShare)
        return kept > 0 ? Int(kept) : nil
    }

    /// Export scene as .splat.
    public func exportSplat(to path: String) {
        msplat_trainer_export_splat(handle, path)
    }

    /// Save full training state for resume.
    @discardableResult
    public func saveCheckpoint(to path: String) -> Bool {
        msplat_trainer_save_checkpoint(handle, path)
    }

    /// Load checkpoint and resume training. Returns the saved iteration.
    @discardableResult
    public func loadCheckpoint(from path: String) -> Int? {
        let iteration = msplat_trainer_load_checkpoint(handle, path)
        return iteration >= 0 ? Int(iteration) : nil
    }

    /// Current number of gaussians.
    public var splatCount: Int { Int(msplat_trainer_splat_count(handle)) }

    /// Current training iteration.
    public var iteration: Int { Int(msplat_trainer_iteration(handle)) }
}

/// RGB float32 pixel data from a render.
public struct PixelData {
    public let pixels: [Float]  // RGB, HWC layout
    public let width: Int
    public let height: Int
}

/// Synchronize the GPU (wait for all commands to complete).
public func msplatSync() {
    msplat_sync()
}

/// Release cached GPU resources. Called automatically when GaussianTrainer is deallocated.
/// Only needed if you want to free GPU memory early in a long-running process.
public func msplatCleanup() {
    msplat_cleanup()
}
