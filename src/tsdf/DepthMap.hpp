#pragma once
// A view's depth map. Depth is only used inside cells, or parts of cells, whose pixels are on one surface.
#include <core/Common3D.hpp>
#include <tsdf/TsdfMesh.hpp>

#include <array>
#include <functional>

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

private:
    DepthCamera mCamera;
    DepthImage mImage;
    double mFocal = 1;
};
}  // namespace springls::tsdf
