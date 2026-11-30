#pragma once
// Fuses depth maps into an adaptive TSDF and meshes it, with triangle sizes chosen by their size in the views.
// This is the library's public header. It works in C++17 and only uses standard types.
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace springls::tsdf
{
// Which parts of a cell of 2 x 2 pixels are on one surface. Depth is only interpolated inside them.
// Corners: 0 = (x, y), 1 = (x+1, y), 2 = (x+1, y+1), 3 = (x, y+1).
enum class CellJoin : uint8_t {
    None,
    Quad,        // all four pixels
    Diagonal02,  // triangles 0 1 2 and 0 2 3
    Diagonal13,  // triangles 0 1 3 and 1 2 3
    Without0,    // one triangle, without that corner
    Without1,
    Without2,
    Without3
};

struct DepthCamera {
    int width = 0, height = 0;
    double fx = 0, fy = 0, cx = 0, cy = 0;  // pixel centres are whole numbers
    std::array<double, 9> cameraToWorld{};  // rows; OpenCV axes (x right, y down, z forward)
    std::array<double, 3> centre{};
};

struct DepthImage {
    std::vector<float> depth;     // width * height, along the camera's axis in world units; 0 = not good
    std::vector<CellJoin> cells;  // (width - 1) * (height - 1)
};

using LoadDepth = std::function<DepthImage(size_t view)>;
// A photo's colour (0 to 1) at a position in the depth map's pixels.
using SampleColour = std::function<std::array<double, 3>(double u, double v)>;
using LoadColour = std::function<SampleColour(size_t view)>;

struct Settings {
    double voxelPixels = 2;      // the smallest voxel width in any view that sees it; at least 2
    double triangleArea = 12;    // target median area in pixels, as if triangles faced the camera
    double minTriangleArea = 1;  // smallest area in a triangle's farthest view, in pixels
    size_t maxTriangles = 0;     // 0 = no limit
    int minPieceTriangles = 50;  // smaller connected pieces of the TSDF mesh are removed as noise
    int meshletLevels = 4;       // above the TSDF mesh
};

// Throws std::invalid_argument if a setting is out of range.
void checkSettings(const Settings &settings);
}  // namespace springls::tsdf
