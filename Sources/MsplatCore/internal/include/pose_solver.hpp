#ifndef POSE_SOLVER_H
#define POSE_SOLVER_H

#include <functional>
#include <string>

// Solves the camera poses of a capture from its photos, starting from ARKit's poses.
//
// ARKit's poses drift by a centimetre or two and a degree or less. That is invisible in the photos but it is
// the same size as a pixel of detail, so a splat trained on them settles on blurry, translucent surfaces: with
// 2.6 px of render-versus-photo misregistration the bowl scan scored 24.1 dB held out; with the poses below
// (0.9 px) it scores 25.5 dB with visibly sharper edges.
//
// Method (a small structure-from-motion step seeded by ARKit):
//   1. Shi-Tomasi corners in every photo.
//   2. A rough depth per view from the LiDAR seed cloud (points3D.ply) predicts where each corner should be in the
//      nearest views; the real position is found by patch matching between the two photos (an integer search with
//      normalised cross-correlation, then a sub-pixel Gauss-Newton fit).
//   3. Bundle adjustment of all poses and one 3D point per corner (Huber loss, Levenberg-Marquardt, Schur
//      complement with a dense reduced camera system). A weak prior on ARKit's poses fixes the free origin.
namespace posesolver {

struct Options {
    float scale = 0.5f;      // photos are matched at this share of their size
    // Measured on a 398-view capture (held-out PSNR with no alignment, 50% images, ARKit poses 24.10):
    // 600 corners x 5 neighbours 25.44, 1200 x 8 25.71, 1200 x 14 25.91, 1200 x 24 25.98, 2400 x 16 25.92.
    // The app asks for 2400: the poses are as good, but the corners triangulated along the way seed the splat, and with
    // 1200 a thin faucet 2.7 m away got a seed on its top arm only by chance (1 of 8 solves; 2 of 2 with 2400). 25% slower.
    int keypoints = 1200;    // corners per photo
    int neighbours = 14;     // views each corner is looked for in
    // Of those, how many come from other passes over the same place (views at least `passGap` frames away in the
    // capture). The nearest views by pose are almost always the frames just before and after, so without these a capture
    // that circles a room several times is solved as separate strands. This only links passes the starting poses already
    // line up to a few pixels: ARKit's drift between the passes of a room capture is larger (4 cm on a 797-view bedroom,
    // where wider searches found few more links), so the app first lines the passes up with Object Capture and asks for
    // these then (bedroom +0.1 dB held out). From ARKit's poses they cost fine detail: on a bowl they take local
    // neighbours away and a thin faucet's top arm came out weaker. 0: off.
    int otherPasses = 0;
    int passGap = 40;
    int otherPassRadius = 0;  // search half-size for those, at 960 px wide; 0: the normal one
    int iterations = 12;
    int threads = 0;         // 0: one per core
    int radius = 0;          // half-size of the patch search window at 960 px wide; 0: the default
    bool refineFocal = true; // also fit each view's focal length (the lens refocuses when the phone is close)
    // If set, writes the seed cloud (the capture's own points plus the corners the solver triangulated where the capture
    // has none within `pointGap` metres) as a PLY here: the LiDAR sees a few metres, the photos see the whole room.
    // The gap is also the spacing of the added points. On the HDR bowl scan the faucet's thin top arm matched the photos
    // (structure correlation 0.79-0.83) in 7 of 7 training runs with a 1 cm gap (41 seeds on the faucet), against
    // 0.65-0.74 in 7 of 8 runs with 3 cm (27 seeds).
    std::string pointsOut;
    float pointGap = 0.01f;
    int maxNewPoints = 150000;
};

struct Result {
    int views = 0;
    int points = 0;
    int observations = 0;
    int newPoints = 0;       // triangulated corners added to the seed cloud
    float errorBefore = 0;   // median reprojection error of the matches under ARKit's poses, in photo pixels
    float errorAfter = 0;
    float meanShiftCm = 0;   // how far the solved cameras moved from ARKit's
    float meanTurnDeg = 0;
};

// `progress` gets a stage name and 0...1; returning false cancels. Writes `outTransforms`: the dataset's
// transforms.json with the solved poses and absolute image paths. Returns false on failure or cancel.
bool solve(const std::string& datasetDir, const std::string& outTransforms, const Options& options,
           const std::function<bool(const char*, float)>& progress, Result& result, std::string& error);

}

#endif
