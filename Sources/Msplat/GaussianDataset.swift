import MsplatCore
import Foundation

nonisolated(unsafe) private var _metallibConfigured = false

func ensureMetallibConfigured() {
    guard !_metallibConfigured else { return }
    _metallibConfigured = true
    if let path = Bundle.module.path(forResource: "default", ofType: "metallib") {
        msplat_set_metallib_path(path)
    }
}

/// A loaded dataset of camera views for training.
public class GaussianDataset {
    let handle: MsplatDataset

    /// Load a dataset from disk.
    /// - Parameters:
    ///   - path: Path to COLMAP, Nerfstudio, or other supported format.
    ///   - downscaleFactor: Image downscale factor (1.0 = full resolution).
    ///   - evalMode: If true, split cameras into train/test sets.
    ///   - testEvery: Hold out every Nth image for evaluation.
    ///   - maxViews: If positive, train on an evenly spaced subset of this many views, to bound
    ///     memory on devices.
    ///   - streamImages: Decode each photo from disk when a step needs it instead of holding all of them in
    ///     memory. Loading is instant and memory does not grow with the number of views, so photos can train
    ///     at 75% or 100% of their size; the CPU decodes one photo per step.
    ///   - exposureLift: Brighten every photo by this many stops as it is loaded, with the highlights rolled off
    ///     instead of clipped: for a capture exposed under to keep them. 0 trains on the photos as stored.
    public init(path: String, downscaleFactor: Float = 1.0,
                evalMode: Bool = false, testEvery: Int32 = 8, maxViews: Int32 = 0, streamImages: Bool = false,
                exposureLift: Float = 0) {
        ensureMetallibConfigured()
        handle = msplat_dataset_create(path, downscaleFactor, evalMode, testEvery, maxViews, streamImages, exposureLift)
    }

    deinit {
        msplat_dataset_destroy(handle)
    }

    /// Number of training cameras.
    public var numTrain: Int { Int(msplat_dataset_num_train(handle)) }

    /// Number of test cameras (0 if evalMode was false).
    public var numTest: Int { Int(msplat_dataset_num_test(handle)) }

    /// The image file of a training camera.
    public func trainImagePath(at index: Int) -> String {
        var buffer = [CChar](repeating: 0, count: 2048)
        msplat_dataset_train_image_path(handle, Int32(index), &buffer, Int32(buffer.count))
        return String(cString: buffer)
    }

    /// Get the camera-to-world pose (4x4 row-major, OpenGL convention) for a training camera.
    public func cameraPose(at index: Int) -> [Float] {
        var pose = [Float](repeating: 0, count: 16)
        pose.withUnsafeMutableBufferPointer { ptr in
            msplat_dataset_camera_pose(handle, Int32(index), ptr.baseAddress!)
        }
        return pose
    }
}

/// Receives (done, total) while a dataset decodes its images. Set before creating the dataset.
private nonisolated(unsafe) var loadProgressHandler: (@Sendable (Int, Int) -> Void)?

extension GaussianDataset {
    /// Reports image loading progress for datasets created afterwards. Pass nil to stop.
    public static func setLoadProgress(_ handler: (@Sendable (Int, Int) -> Void)?) {
        loadProgressHandler = handler
        if handler == nil {
            msplat_set_load_progress(nil, nil)
        } else {
            msplat_set_load_progress({ done, total, _ in loadProgressHandler?(Int(done), Int(total)) }, nil)
        }
    }
}
