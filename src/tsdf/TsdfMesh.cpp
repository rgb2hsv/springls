#include <tsdf/MeshletCut.hpp>
#include <tsdf/TsdfGrid3D.hpp>
#include <tsdf/TsdfMesh.hpp>
#include <tsdf/ViewSizes.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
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

namespace
{
Vec3d toVec(const std::array<float, 3> &p) { return Vec3d(p[0], p[1], p[2]); }

Corners cornersOf(const TriMesh &mesh, size_t triangle)
{
    Corners corners;
    for (int k = 0; k < 3; k++) {
        const Vec3 &p = mesh.vertexes[mesh.triangles[triangle][k]];
        corners[k] = {p.x(), p.y(), p.z()};
    }
    return corners;
}
Vec3d centreOf(const Corners &t) { return (toVec(t[0]) + toVec(t[1]) + toVec(t[2])) / 3; }
double areaOf(const Corners &t) { return 0.5 * (toVec(t[1]) - toVec(t[0])).cross(toVec(t[2]) - toVec(t[0])).norm(); }

// Whether OpenSplat can use a triangle. This is the same as its FogMinInradius limit.
bool isUsable(const Corners &t)
{
    double longest = 0, perimeter = 0;
    for (int k = 0; k < 3; k++) {
        const double length = (toVec(t[(k + 1) % 3]) - toVec(t[k])).norm();
        longest = std::max(longest, length);
        perimeter += length;
    }
    return std::isfinite(perimeter) && perimeter > 0 && 2 * areaOf(t) / perimeter > 1e-7 * longest;
}

size_t countNarrowPatches(const TsdfGrid3D &grid, const DepthMap &map, double voxelPixels)
{
    size_t narrow = 0;
    const int rows = map.camera().height - 1;
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 8) reduction(+ : narrow))
    for (int y = 0; y < rows; y++) {
        map.forEachPatchInRow(y, [&](const DepthPatch &patch) {
            bool bad = false;
            for (int k = 0; k < patch.corners; k++) {
                const std::optional<double> h = grid.cellWidth(patch.world[k]);
                bad |= !h || *h < voxelPixels * patch.footprint;
            }
            narrow += bad;
        });
    }
    return narrow;
}
}  // namespace

Result buildTsdfMesh(const std::vector<DepthCamera> &cameras, const LoadDepth &load, const LoadColour &colour, const Settings &settings,
                     bool keepTsdfTriangles)
{
    checkSettings(settings);
    if (cameras.empty()) throw std::runtime_error("There aren't any depth maps");
    const size_t views = cameras.size();
    const LoadMap loadMap = [&](size_t view) { return DepthMap(cameras[view], load(view)); };
    Result result;
    Report &report = result.report;
    auto stepStart = std::chrono::steady_clock::now();
    const auto finished = [&](const char *step) {
        const auto now = std::chrono::steady_clock::now();
        report.seconds.emplace_back(step, std::chrono::duration<double>(now - stepStart).count());
        stepStart = now;
    };

    // Fuse the depth maps and mesh the result.
    TsdfGrid3D grid(settings.voxelPixels);
    for (size_t view = 0; view < views; view++) grid.mark(loadMap(view));
    grid.finishLayout();
    report.replacedBlocks = grid.replacedBlocks();
    report.raisedPatches = grid.raisedPatches();
    finished("layout");
    for (size_t view = 0; view < views; view++) {
        const DepthMap map = loadMap(view);
        grid.integrate(map);
        report.patchesUnderMinimum += countNarrowPatches(grid, map, settings.voxelPixels);
    }
    std::map<double, size_t> blocks;
    for (const TsdfGrid3D::Block &block : grid.blocks()) {
        if (!block.weight.empty()) blocks[block.h]++;
    }
    report.blocksByWidth.assign(blocks.begin(), blocks.end());
    finished("fusion");
    grid.synchronize();
    TriMesh mesh = grid.extractSurface();
    grid.freeValues();
    if (mesh.triangles.empty()) throw std::runtime_error("The TSDF has no surface with enough depth data around it");
    const RepairReport repair = repairMesh(mesh, settings.minPieceTriangles);
    report.piecesRemoved = repair.piecesRemoved;
    report.trianglesRemoved = repair.trianglesRemoved;
    report.verticesCopied = repair.verticesCopied;
    report.edgesSplit = repair.edgesSplit;
    report.verticesMoved = repair.verticesMoved;
    report.tsdfTriangles = mesh.triangles.size();
    if (mesh.triangles.empty()) {
        throw std::runtime_error("Every piece of the TSDF mesh has fewer than " + std::to_string(settings.minPieceTriangles) + " triangles");
    }
    // Points just outside the blocks use the nearest vertex's width.
    std::vector<Vec3d> vertices;
    for (const Vec3 &p : mesh.vertexes) vertices.push_back(p.cast<double>());
    const NearestPoint nearestVertex(std::move(vertices));
    const auto widthAt = [&](const Vec3d &p) {
        const std::optional<double> h = grid.cellWidth(p);
        return h ? *h : static_cast<double>(mesh.vertexScales[static_cast<size_t>(nearestVertex.find(p))]);
    };
    if (keepTsdfTriangles) {
        for (size_t t = 0; t < mesh.triangles.size(); t++) {
            Triangle triangle;
            triangle.v = cornersOf(mesh, t);
            triangle.h = static_cast<float>(widthAt(centreOf(triangle.v)));
            result.tsdfTriangles.push_back(triangle);
        }
    }
    finished("mesh");

    const MeshletLevels levels = buildMeshletLevels(mesh, settings.meshletLevels);
    finished("meshlets");

    // Number every level's triangles together, then find which views see each one's centre.
    std::vector<size_t> firstTriangle{0};
    std::vector<Corners> corners;
    for (const TriMesh &level : levels.meshes) {
        for (size_t t = 0; t < level.triangles.size(); t++) corners.push_back(cornersOf(level, t));
        report.trianglesByLevel.push_back(level.triangles.size());
        firstTriangle.push_back(corners.size());
    }
    const int64_t count = static_cast<int64_t>(corners.size());
    std::vector<Vec3d> centres(corners.size());
    std::vector<double> widths(corners.size()), areas(corners.size());
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 1024) if (count >= kParallelMinLightItems))
    for (int64_t i = 0; i < count; i++) {
        centres[i] = centreOf(corners[i]);
        widths[i] = widthAt(centres[i]);
        areas[i] = areaOf(corners[i]);
    }
    const std::vector<Sightings> sightings = findSightings(centres, widths, views, loadMap);
    const Footprints footprints = findFootprints(centres, sightings);
    const auto pixels = [&](size_t i, float footprint) { return areas[i] / (static_cast<double>(footprint) * footprint); };
    finished("views");

    // Choose each region's level.
    const auto triangleOf = [&](const MeshletRegion &region, uint32_t t) { return firstTriangle[static_cast<size_t>(region.level)] + t; };
    std::vector<double> groupSize, values;
    for (const MeshletGroup &group : levels.groups) {
        values.clear();
        for (int r : group.to) {
            for (uint32_t t : levels.regions[r].triangles) {
                const size_t i = triangleOf(levels.regions[r], t);
                values.push_back(pixels(i, footprints.typical[i]));
            }
        }
        groupSize.push_back(values.empty() ? 0 : lowerMedian(values));
    }
    std::vector<size_t> regionSmall;
    for (const MeshletRegion &region : levels.regions) {
        size_t small = 0;
        for (uint32_t t : region.triangles) {
            const size_t i = triangleOf(region, t);
            small += pixels(i, footprints.farthest[i]) < settings.minTriangleArea;
        }
        regionSmall.push_back(small);
    }
    // The median area of the marked triangles that each view sees.
    const auto viewMedians = [&](const std::vector<uint8_t> &marked) {
        std::vector<double> medians(views);
        SPRINGLS_OMP(omp parallel for schedule(dynamic, 1))
        for (int64_t view = 0; view < static_cast<int64_t>(views); view++) {
            const Sightings &seen = sightings[view];
            std::vector<double> sizes;
            for (size_t k = 0; k < seen.points.size(); k++) {
                if (marked[seen.points[k]]) sizes.push_back(pixels(seen.points[k], seen.footprints[k]));
            }
            medians[view] = lowerMedian(sizes);
        }
        return medians;
    };
    const auto overall = [](std::vector<double> medians) {
        medians.erase(std::remove_if(medians.begin(), medians.end(), [](double m) { return std::isnan(m); }), medians.end());
        return lowerMedian(medians);
    };
    std::vector<uint8_t> marked;
    constexpr double kMaxSmallShare = 0.01;
    const CutChoice choice = chooseCutWithMinimum(levels, groupSize, regionSmall, kMaxSmallShare, settings.triangleArea, settings.maxTriangles,
                                                  [&](const std::vector<int> &regions) {
                                                      marked.assign(corners.size(), 0);
                                                      for (int r : regions) {
                                                          for (uint32_t t : levels.regions[r].triangles) marked[triangleOf(levels.regions[r], t)] = 1;
                                                      }
                                                      return overall(viewMedians(marked));
                                                  },
                                                  report.groupsLowered);
    report.chosenSize = choice.size;
    report.wantedSize = choice.wantedSize;
    report.sizeWithoutMinimum = choice.sizeWithoutMinimum;
    report.minimumPasses = choice.minimumPasses;

    // Remove pieces with only small triangles, and triangles that can't be used.
    std::vector<size_t> chosen;
    for (int r : choice.regions) {
        for (uint32_t t : levels.regions[r].triangles) chosen.push_back(triangleOf(levels.regions[r], t));
    }
    std::sort(chosen.begin(), chosen.end());
    std::vector<Corners> chosenCorners;
    std::vector<uint8_t> small;
    for (size_t i : chosen) {
        chosenCorners.push_back(corners[i]);
        small.push_back(pixels(i, footprints.farthest[i]) < settings.minTriangleArea);
    }
    const std::vector<uint8_t> keep = keepLargePieces(chosenCorners, small, report.smallPiecesRemoved);
    marked.assign(corners.size(), 0);
    std::vector<Corners> finalCorners;
    std::vector<double> finalWidths;
    report.smallestArea = std::numeric_limits<double>::infinity();
    for (size_t n = 0; n < chosen.size(); n++) {
        const size_t i = chosen[n];
        if (!keep[n]) continue;
        if (!isUsable(corners[i])) {
            report.degenerateLeftOut++;
            continue;
        }
        Triangle triangle;
        triangle.v = corners[i];
        triangle.level = static_cast<int>(std::upper_bound(firstTriangle.begin(), firstTriangle.end(), i) - firstTriangle.begin()) - 1;
        triangle.h = static_cast<float>(widths[i]);
        triangle.typicalArea = static_cast<float>(pixels(i, footprints.typical[i]));
        triangle.smallestArea = static_cast<float>(pixels(i, footprints.farthest[i]));
        triangle.seen = footprints.seen[i] != 0;
        report.smallTrianglesKept += small[n];
        report.smallestArea = std::min<double>(report.smallestArea, triangle.smallestArea);
        marked[i] = 1;
        finalCorners.push_back(corners[i]);
        finalWidths.push_back(widths[i]);
        result.triangles.push_back(triangle);
    }
    if (result.triangles.empty()) throw std::runtime_error("Every piece of the mesh only has triangles that are too small or too thin");
    report.viewMedianAreas = viewMedians(marked);
    finished("sizes");

    if (colour) {
        const std::vector<std::array<float, 3>> colours = findColours(finalCorners, finalWidths, views, loadMap, colour);
        for (size_t i = 0; i < colours.size(); i++) result.triangles[i].rgb = colours[i];
        finished("colours");
    }
    return result;
}
}  // namespace springls::tsdf
