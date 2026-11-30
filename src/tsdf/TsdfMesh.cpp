#include <tsdf/TsdfMesh.hpp>

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace springls::tsdf
{
namespace
{
template <class T>
void require(bool ok, const char *name, T value, const char *range)
{
    if (ok) return;
    std::ostringstream message;
    message << name << " is " << value << ", but it has to be " << range;
    throw std::invalid_argument(message.str());
}
}  // namespace

void checkSettings(const Settings &s)
{
    require(std::isfinite(s.voxelPixels) && s.voxelPixels >= 2, "The voxel width in pixels", s.voxelPixels, "at least 2");
    require(std::isfinite(s.minTriangleArea) && s.minTriangleArea > 0, "The minimum triangle area", s.minTriangleArea, "above 0");
    require(std::isfinite(s.triangleArea) && s.triangleArea >= s.minTriangleArea, "The target triangle area", s.triangleArea,
            "at least the minimum triangle area");
    require(s.minPieceTriangles >= 0, "The smallest piece's triangle count", s.minPieceTriangles, "at least 0");
    require(s.meshletLevels >= 1, "The number of meshlet levels", s.meshletLevels, "at least 1");
}
}  // namespace springls::tsdf
