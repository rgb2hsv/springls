#include <lod/ChartBorders.hpp>

#include <hierarchy/BorderSimplification.hpp>
#include <mesh/Mesh.hpp>

namespace springls
{
bool SimplifyChartBorders(TriangleSurface &surface, double targetScale, double maxNormalChangeDegrees)
{
    if (surface.triangles.empty()) return false;
    if (surface.faceRegion.size() != surface.triangles.size()) surface.faceRegion.resize(surface.triangles.size(), 0);
    mopt::Mesh mesh;
    mesh.vertexLocations.reserve(surface.vertexes.size());
    for (const Vec3 &p : surface.vertexes) mesh.vertexLocations.emplace_back(p.x(), p.y(), p.z());
    mesh.triIndexes.reserve(surface.triangles.size());
    for (const auto &t : surface.triangles) mesh.triIndexes.emplace_back(t[0], t[1], t[2]);
    const size_t before = surface.triangles.size();
    mopt::BorderSimplificationParams params;
    params.targetScale = targetScale;
    params.maxNormalChangeDegrees = maxNormalChangeDegrees;
    mopt::SimplifyRegionBorders(mesh, surface.faceRegion, params);
    surface.vertexes.clear();
    surface.vertexes.reserve(mesh.vertexLocations.size());
    for (const auto &p : mesh.vertexLocations) surface.vertexes.emplace_back(p.x(), p.y(), p.z());
    surface.triangles.clear();
    surface.triangles.reserve(mesh.triIndexes.size());
    for (const auto &t : mesh.triIndexes) surface.triangles.push_back({t[0], t[1], t[2]});
    return surface.triangles.size() != before;
}
}  // namespace springls
