import MsplatCore
import Foundation

/// Solves the camera poses of a capture from its photos, starting from ARKit's poses. ARKit drifts by a centimetre
/// or two and a degree or less, which is the size of a pixel of detail: splats trained on those poses settle on
/// blurry, translucent surfaces. This matches corners between neighbouring photos (guided by the LiDAR seed
/// cloud's depth) and adjusts all cameras together, like the structure-from-motion step of a photogrammetry app.
public enum PoseSolver {
    public struct Result: Sendable {
        public var views: Int
        public var points: Int
        public var observations: Int
        /// Median reprojection error of the matches, in pixels of the photos at the matching scale, with the
        /// captured poses and with the solved ones.
        public var errorBefore: Float
        public var errorAfter: Float
        /// How far the solved cameras moved from the captured ones, on average.
        public var meanShiftCentimetres: Float
        public var meanTurnDegrees: Float
        /// Corners the solver triangulated that the seed cloud had nothing close to (0 unless `pointsOutput` is set).
        public var newPoints: Int
    }

    public struct SolveError: Error, LocalizedError, Sendable {
        public var message: String
        public var errorDescription: String? { message }
    }

    /// The most views `solve` takes.
    public static let maxViews = Int(MSPLAT_SOLVER_MAX_VIEWS)

    private final class Progress {
        let handler: (String, Double) -> Bool
        init(_ handler: @escaping (String, Double) -> Bool) { self.handler = handler }
    }

    /// Reads `datasetDirectory/transforms.json` and its LiDAR seed cloud, and writes `outputTransforms`: the same
    /// camera list with solved poses and absolute image paths. `progress` gets a stage and 0...1; return false to
    /// cancel. With `pointsOutput`, also writes a PLY of the seed cloud plus those triangulated corners that are far from
    /// every seed (thin or distant things, out of the LiDAR's reach, still get a splat to grow from). Synchronous and
    /// CPU heavy: call it off the main thread.
    public static func solve(
        datasetDirectory: String,
        outputTransforms: String,
        pointsOutput: String? = nil,
        scale: Float = 0.5,
        keypoints: Int = 1200,
        neighbours: Int = 14,
        iterations: Int = 12,
        otherPasses: Int = 0,
        progress: @escaping (String, Double) -> Bool
    ) throws -> Result {
        ensureMetallibConfigured()
        let box = Progress(progress)
        var result = MsplatSolveResult()
        var error = [CChar](repeating: 0, count: 512)
        let ok = withExtendedLifetime(box) {
            msplat_solve_poses(
                datasetDirectory, outputTransforms, pointsOutput ?? "", scale, Int32(keypoints), Int32(neighbours), Int32(iterations), Int32(otherPasses),
                { stage, fraction, userData in
                    let box = Unmanaged<Progress>.fromOpaque(userData!).takeUnretainedValue()
                    return box.handler(stage.map { String(cString: $0) } ?? "", Double(fraction))
                },
                Unmanaged.passUnretained(box).toOpaque(),
                &result, &error, Int32(error.count))
        }
        guard ok else { throw SolveError(message: String(cString: error)) }
        return Result(
            views: Int(result.views), points: Int(result.points), observations: Int(result.observations),
            errorBefore: result.errorBefore, errorAfter: result.errorAfter,
            meanShiftCentimetres: result.meanShiftCm, meanTurnDegrees: result.meanTurnDeg,
            newPoints: Int(result.newPoints))
    }
}
