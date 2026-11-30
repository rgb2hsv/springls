#pragma once
// Fuses depth maps into an adaptive TSDF and meshes it, with triangle sizes chosen by their size in the views.
// This is the library's public header. It works in C++17 and only uses standard types.
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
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

struct Triangle {
    std::array<std::array<float, 3>, 3> v{};  // counter-clockwise as seen from the cameras
    std::array<float, 3> rgb{0.5f, 0.5f, 0.5f};
    int level = 0;  // meshlet level
    float h = 0;    // the voxel width at its centre
    // Area in pixels as if it faced the camera, in the typical (median) and farthest views that see its centre.
    float typicalArea = 0, smallestArea = 0;
    bool seen = false;  // if no view sees it, its sizes use the nearest seen triangle's views
};

struct Report {
    std::vector<std::pair<double, size_t>> blocksByWidth;  // voxel width, and how many blocks have any data
    std::vector<size_t> trianglesByLevel;                  // in each whole meshlet level
    std::vector<double> viewMedianAreas;                   // of the final triangles each view sees; NaN without any
    double chosenSize = 0, wantedSize = 0;                 // median of the views' medians, after and before fitting the limit
    size_t tsdfTriangles = 0;                              // before meshlets
    size_t replacedBlocks = 0, raisedPatches = 0;
    size_t patchesUnderMinimum = 0;  // in cells that are too narrow, which is always a bug
    size_t piecesRemoved = 0, trianglesRemoved = 0, verticesCopied = 0, verticesMoved = 0, edgesSplit = 0;  // by the repair
    // The minimum area can make regions coarser than the target. This is the closest size to the target without it, how
    // many more times the levels had to be chosen, and how many groups it changed.
    double sizeWithoutMinimum = 0;
    size_t minimumPasses = 0, groupsLowered = 0;
    size_t smallPiecesRemoved = 0;  // with every triangle under the minimum area
    size_t smallTrianglesKept = 0;  // others under the minimum area
    size_t degenerateLeftOut = 0;   // too thin, or not finite
    double smallestArea = 0;        // of the final triangles, in their farthest views
    std::vector<std::pair<std::string, double>> seconds;  // for each step
};

struct Result {
    std::vector<Triangle> triangles;
    std::vector<Triangle> tsdfTriangles;  // the mesh before meshlets, if it's wanted, with only v and h
    Report report;
};

// Fuses every view's depth map, meshes the result and chooses its triangle sizes. `load` is called up to four times
// for each view, always in the same order. Only one depth map is kept at a time. Without `colour`, triangles are
// grey. Throws std::invalid_argument for bad settings or depth maps, std::runtime_error if it can't make a mesh, and
// anything that `load` or `colour` throws.
Result buildTsdfMesh(const std::vector<DepthCamera> &cameras, const LoadDepth &load, const LoadColour &colour, const Settings &settings,
                     bool keepTsdfTriangles = false);
}  // namespace springls::tsdf
