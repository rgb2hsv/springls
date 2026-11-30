#pragma once
// A view's depth map. Depth is only used inside cells, or parts of cells, whose pixels are on one surface. Normals
// come from up to 5 x 5 pixels that joined cells connect. Errors in the depths tilt single cells, and that would
// always make the cosines, and so the fused distances, too small.
#include <core/Common3D.hpp>
#include <tsdf/TsdfMesh.hpp>

#include <array>
#include <functional>
#include <optional>
#include <vector>

namespace springls::tsdf
{
// Surfaces at more than 80 degrees to the ray aren't used.
constexpr double kMinCosine = 0.17364817766693033;

// A part of a cell that's on one surface: 3 corners, or all 4.
struct DepthPatch {
    std::array<Vec3d, 4> world;
    int corners = 0;
    double footprint = 0;  // the largest of its corners
    double cosine = 0;     // between the ray and the surface's normal; the smallest of its corners
};

// The surface at a position in the map.
struct DepthSample {
    double depth = 0;               // along the camera's axis
    double footprint = 0;           // a pixel's width at that depth
    double cosine = 0;              // between the ray and the normal
    double edge = 0;                // from 0 to 1, over the 4 pixels nearest to one without depth
    Vec3d normal = Vec3d::Zero();   // in the world, facing the camera
};

class DepthMap
{
public:
    // Throws std::invalid_argument if the sizes don't match, or there are invalid values.
    DepthMap(const DepthCamera &camera, DepthImage image);

    const DepthCamera &camera() const { return mCamera; }
    // Calls visit() for each usable patch, row by row. Patches with a missing corner, or that are too steep, aren't used.
    void forEachPatch(const std::function<void(const DepthPatch &)> &visit) const;
    // The same, for one row of cells (0 to height - 2).
    void forEachPatchInRow(int y, const std::function<void(const DepthPatch &)> &visit) const;

    // Interpolates the surface at a position in pixels. Returns nothing if it isn't on one, or is too steep.
    std::optional<DepthSample> sample(double u, double v) const;
    double minDepth() const { return mMinDepth; }  // of the pixels with depth
    double maxDepth() const { return mMaxDepth; }  // 0 if none have depth

private:
    DepthCamera mCamera;
    DepthImage mImage;
    std::vector<float> mEdge;    // each pixel's edge factor
    std::vector<Vec2> mSlope;  // how 1 / depth changes around each pixel, per pixel
    double mMinDepth = 0, mMaxDepth = 0;
    double mFocal = 1;

    void findEdges();
    void findSlopes();
};
}  // namespace springls::tsdf
