#include <tsdf-metasphere/Evaluate.hpp>

#include <spatial/TriangleTree3D.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>

namespace springls::tsdf_example
{
using tsdf::CellJoin;
using tsdf::DepthCamera;
using tsdf::Triangle;

namespace
{
constexpr double kPiD = 3.14159265358979323846;
const double kSteepest = std::cos(80 * kPiD / 180);

Vec3 toVec(const std::array<float, 3> &p) { return Vec3(p[0], p[1], p[2]); }
Vec3d centreOf(const Triangle &t) { return ((toVec(t.v[0]) + toVec(t.v[1]) + toVec(t.v[2])) / 3).cast<double>(); }
double areaOf(const Triangle &t) { return 0.5 * (toVec(t.v[1]) - toVec(t.v[0])).cast<double>().cross((toVec(t.v[2]) - toVec(t.v[0])).cast<double>()).norm(); }

TriangleTree3D treeOf(const std::vector<Triangle> &list)
{
    TriangleTree3D tree;
    for (size_t i = 0; i < list.size(); i++) tree.append(toVec(list[i].v[0]), toVec(list[i].v[1]), toVec(list[i].v[2]), static_cast<int>(i));
    tree.finish();
    return tree;
}
TriangleTree3D treeOf(const Points3 &vertices, const Triangles &triangles)
{
    TriangleTree3D tree;
    for (size_t i = 0; i < triangles.size(); i++) tree.append(vertices[triangles[i][0]], vertices[triangles[i][1]], vertices[triangles[i][2]], static_cast<int>(i));
    tree.finish();
    return tree;
}

// A cell's corners, going around it.
struct Cell {
    CellJoin join = CellJoin::None;
    std::array<double, 4> depth{};
};
constexpr int kCornerX[4] = {0, 1, 1, 0}, kCornerY[4] = {0, 0, 1, 1};
Cell cellAt(const SyntheticScene &scene, size_t view, int x, int y, const std::vector<float> &depths)
{
    const size_t w = static_cast<size_t>(scene.cameras[view].width);
    Cell cell;
    cell.join = scene.images[view].cells[static_cast<size_t>(y) * (w - 1) + static_cast<size_t>(x)];
    for (int k = 0; k < 4; k++) cell.depth[k] = depths[static_cast<size_t>(y + kCornerY[k]) * w + static_cast<size_t>(x + kCornerX[k])];
    return cell;
}
bool usesCorner(CellJoin join, int k) { return join != CellJoin::None && static_cast<int>(join) - static_cast<int>(CellJoin::Without0) != k; }

// The exact depth at a position, if it's somewhere that's joined.
std::optional<double> exactDepth(const SyntheticScene &scene, size_t view, double u, double v)
{
    const DepthCamera &camera = scene.cameras[view];
    if (!(u >= 0 && v >= 0 && u <= camera.width - 1 && v <= camera.height - 1)) return std::nullopt;
    const int x = std::min(static_cast<int>(u), camera.width - 2), y = std::min(static_cast<int>(v), camera.height - 2);
    const Cell cell = cellAt(scene, view, x, y, scene.exactDepths[view]);
    const double s = u - x, t = v - y;
    std::array<double, 4> share{};
    const bool diagonal13 = cell.join == CellJoin::Diagonal13 || cell.join == CellJoin::Without0 || cell.join == CellJoin::Without2;
    if (cell.join == CellJoin::None) return std::nullopt;
    if (cell.join == CellJoin::Quad) share = {(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t};
    else if (diagonal13) share = s + t <= 1 ? std::array<double, 4>{1 - s - t, s, 0, t} : std::array<double, 4>{0, 1 - t, s + t - 1, 1 - s};
    else share = s >= t ? std::array<double, 4>{1 - s, s - t, t, 0} : std::array<double, 4>{1 - t, 0, s, t - s};
    double inverse = 0;
    for (int k = 0; k < 4; k++) {
        if (share[k] == 0) continue;
        if (!usesCorner(cell.join, k) || !(cell.depth[k] > 0)) return std::nullopt;
        inverse += share[k] / cell.depth[k];
    }
    return 1 / inverse;
}

// The 95th percentile of the distances from random points on a mesh to the input, in voxels.
double distance95(const std::vector<Triangle> &list, const TriangleTree3D &input)
{
    std::vector<double> total;
    double sum = 0;
    for (const Triangle &t : list) total.push_back(sum += areaOf(t));
    if (!(sum > 0)) return std::numeric_limits<double>::infinity();
    constexpr int kPoints = 100000;
    std::vector<double> distances(kPoints);
    SPRINGLS_OMP(omp parallel for schedule(static))
    for (int i = 0; i < kPoints; i++) {
        // The points don't depend on the number of threads.
        std::mt19937_64 rng(1234567 + static_cast<uint64_t>(i));
        const auto uniform = [&] { return static_cast<double>(rng() >> 11) / 9007199254740992.0; };
        const size_t t = std::min<size_t>(static_cast<size_t>(std::upper_bound(total.begin(), total.end(), uniform() * sum) - total.begin()), list.size() - 1);
        const double r = std::sqrt(uniform()), q = uniform();
        const Vec3 p = static_cast<float>(1 - r) * toVec(list[t].v[0]) + static_cast<float>(r * (1 - q)) * toVec(list[t].v[1]) + static_cast<float>(r * q) * toVec(list[t].v[2]);
        distances[i] = input.distance(p, std::numeric_limits<float>::infinity()) / list[t].h;
    }
    const auto at = distances.begin() + kPoints * 95 / 100;
    std::nth_element(distances.begin(), at, distances.end());
    return *at;
}

// Edges that triangles don't use equally often in each direction, smaller end first.
using Edge = std::array<std::array<float, 3>, 2>;
std::vector<Edge> singleEdges(const std::vector<Triangle> &list)
{
    std::vector<std::pair<Edge, int>> all;
    for (const Triangle &t : list) {
        for (int k = 0; k < 3; k++) {
            const auto &a = t.v[k], &b = t.v[(k + 1) % 3];
            all.emplace_back(Edge{std::min(a, b), std::max(a, b)}, a < b ? 1 : -1);
        }
    }
    std::sort(all.begin(), all.end());
    std::vector<Edge> single;
    for (size_t first = 0; first < all.size();) {
        size_t last = first;
        int direction = 0;
        for (; last < all.size() && all[last].first == all[first].first; last++) direction += all[last].second;
        if (direction != 0) single.push_back(all[first].first);
        first = last;
    }
    return single;
}

// The final mesh's open edges: single ones that aren't along others. Levels can meet with one longer edge beside
// several shorter ones.
std::vector<Edge> finalOpenEdges(const tsdf::Result &result)
{
    const std::vector<Edge> edges = singleEdges(result.triangles);
    double total = 0;
    for (const Triangle &t : result.triangles) {
        for (int k = 0; k < 3; k++) total += distance(toVec(t.v[k]), toVec(t.v[(k + 1) % 3]));
    }
    const float tolerance = static_cast<float>(1e-3 * total / std::max<double>(1.0, 3.0 * static_cast<double>(result.triangles.size())));
    TriangleTree3D tree;
    for (size_t i = 0; i < edges.size(); i++) tree.append(toVec(edges[i][0]), toVec(edges[i][1]), toVec(edges[i][1]), static_cast<int>(i));
    tree.finish();
    std::vector<Edge> open;
    for (size_t i = 0; i < edges.size(); i++) {
        bool covered = true;
        for (const float s : {0.1f, 0.3f, 0.5f, 0.7f, 0.9f}) {
            bool found = false;
            tree.forEachWithin((1 - s) * toVec(edges[i][0]) + s * toVec(edges[i][1]), tolerance, [&](int other, const Vec3 &, float) { found |= other != static_cast<int>(i); });
            covered &= found;
        }
        if (!covered) open.push_back(edges[i]);
    }
    return open;
}
}  // namespace

std::vector<Limit> evaluate(const Points3 &vertices, const Triangles &triangles, const SyntheticScene &scene, const tsdf::Result &result,
                            const SyntheticOptions &options)
{
    std::vector<Limit> limits;
    const auto add = [&](const std::string &name, double value, double limit, bool atLeast) {
        limits.push_back({name, value, limit, atLeast, atLeast ? value >= limit : value <= limit});
    };
    const size_t views = scene.cameras.size();
    const TriangleTree3D input = treeOf(vertices, triangles), tsdfTree = treeOf(result.tsdfTriangles), finalTree = treeOf(result.triangles);
    add("voxel sizes used", static_cast<double>(result.report.blocksByWidth.size()), 2, true);

    // Every few joined cells, compare the voxels there with the pixels. Cells near 80 degrees might not be used.
    size_t narrow = result.report.patchesUnderMinimum;
    const double notSteep = std::cos(70 * kPiD / 180);
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 1) reduction(+ : narrow))
    for (int64_t view = 0; view < static_cast<int64_t>(views); view++) {
        const DepthCamera &camera = scene.cameras[view];
        for (int y = 0; y + 1 < camera.height; y++) {
            for (int x = (3 * y) % 7; x + 1 < camera.width; x += 7) {
                const Cell noisy = cellAt(scene, view, x, y, scene.images[view].depth), exact = cellAt(scene, view, x, y, scene.exactDepths[view]);
                if (noisy.join == CellJoin::None) continue;
                double footprint = 0;
                std::vector<Vec3d> points;
                for (int k = 0; k < 4; k++) {
                    if (!usesCorner(noisy.join, k)) continue;
                    footprint = std::max(footprint, noisy.depth[k] / camera.fx);
                    points.push_back(exact.depth[k] * rayOf(camera, x + kCornerX[k], y + kCornerY[k]));
                }
                const Vec3d normal = (points[1] - points[0]).cross(points[2] - points[0]).normalized();
                if (std::abs(normal.dot(points[0].normalized())) < notSteep) continue;
                const auto hit = tsdfTree.nearest((springls::tsdf_example::centreOf(camera) + points[0]).cast<float>(), static_cast<float>(4 * footprint));
                if (hit) narrow += result.tsdfTriangles[static_cast<size_t>(hit->id)].h < 2 * footprint;
            }
        }
    }
    add("places with voxels under 2 pixels wide", static_cast<double>(narrow), 0, false);

    add("voxels that 95% of the TSDF mesh is within, of the input", distance95(result.tsdfTriangles, input), options.noise > 0 ? 1.0 : 0.5, false);
    add("voxels that 95% of the meshlet mesh is within, of the input", distance95(result.triangles, input), 1.0, false);

    // Input vertices that a view can use.
    std::vector<Vec3d> normals(vertices.size(), Vec3d::Zero());
    for (const auto &t : triangles) {
        const Vec3d n = (vertices[t[1]] - vertices[t[0]]).cast<double>().cross((vertices[t[2]] - vertices[t[0]]).cast<double>());
        for (uint32_t v : t) normals[v] += n;
    }
    size_t visible = 0, nearTsdf = 0, nearFinal = 0;
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 64) reduction(+ : visible, nearTsdf, nearFinal))
    for (int64_t i = 0; i < static_cast<int64_t>(vertices.size()); i++) {
        const Vec3d p = vertices[i].cast<double>(), normal = normals[i].normalized();
        if (options.holeDegrees > 0) {
            // Leave out the removed part, and anything within a voxel of the cut. Distances past the cut aren't valid,
            // so the surface has to stop before it.
            const auto closest = tsdfTree.nearest(vertices[i]);
            const double h = closest ? result.tsdfTriangles[static_cast<size_t>(closest->id)].h : 0.0;
            if (insideHole(p, scene.centre, options.holeDegrees) >= -h) continue;
        }
        bool seen = false;
        for (size_t view = 0; view < views && !seen; view++) {
            const DepthCamera &camera = scene.cameras[view];
            const Vec3d at = project(camera, p);
            if (!(at.z() > 0) || normal.dot((springls::tsdf_example::centreOf(camera) - p).normalized()) < kSteepest) continue;
            const std::optional<double> depth = exactDepth(scene, view, at.x(), at.y());
            seen = depth && std::abs(*depth - at.z()) <= at.z() / camera.fx;
        }
        if (!seen) continue;
        visible++;
        const auto isNear = [&](const TriangleTree3D &tree, const std::vector<Triangle> &list) {
            const auto hit = tree.nearest(vertices[i]);
            return hit && std::sqrt(hit->distanceSqr) <= list[static_cast<size_t>(hit->id)].h;
        };
        nearTsdf += isNear(tsdfTree, result.tsdfTriangles);
        nearFinal += isNear(finalTree, result.triangles);
    }
    const std::string cutNote = options.holeDegrees > 0 ? "away from the cut, " : "";
    const double visibleCount = static_cast<double>(std::max<size_t>(1, visible));
    add(cutNote + "share of the visible vertices are near the TSDF mesh", static_cast<double>(nearTsdf) / visibleCount, 0.99, true);
    add(cutNote + "share of the visible vertices are near the meshlet mesh", static_cast<double>(nearFinal) / visibleCount, 0.99, true);

    // Triangle sizes in the farthest views that see them, and which way they face.
    size_t sized = 0, small = 0, inward = 0;
    const int64_t finalCount = static_cast<int64_t>(result.triangles.size());
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 64) reduction(+ : sized, small, inward))
    for (int64_t i = 0; i < finalCount; i++) {
        const Triangle &t = result.triangles[i];
        const Vec3d centre = centreOf(t);
        double footprint = 0;
        for (size_t view = 0; view < views; view++) {
            const DepthCamera &camera = scene.cameras[view];
            const Vec3d at = project(camera, centre);
            if (!(at.z() > 0)) continue;
            const std::optional<double> depth = exactDepth(scene, view, at.x(), at.y());
            if (depth && std::abs(*depth - at.z()) <= 2 * t.h) footprint = std::max(footprint, at.z() / camera.fx);
        }
        if (footprint > 0) {
            sized++;
            small += areaOf(t) < footprint * footprint;
        }
        const auto hit = input.nearest(centre.cast<float>());
        if (!hit) continue;
        const auto &from = triangles[static_cast<size_t>(hit->id)];
        const Vec3 inputNormal = (vertices[from[1]] - vertices[from[0]]).cross(vertices[from[2]] - vertices[from[0]]);
        inward += (toVec(t.v[1]) - toVec(t.v[0])).cross(toVec(t.v[2]) - toVec(t.v[0])).dot(inputNormal) < 0;
    }
    add("share of triangles under 1 pixel", sized == 0 ? 1.0 : static_cast<double>(small) / static_cast<double>(sized), 0.01, false);
    add("share of triangles facing inward", finalCount == 0 ? 1.0 : static_cast<double>(inward) / static_cast<double>(finalCount), 0.001, false);
    const std::vector<Edge> tsdfOpen = singleEdges(result.tsdfTriangles), finalOpen = finalOpenEdges(result);
    const auto missingFrom = [](const std::vector<Edge> &edges, const std::vector<Edge> &from) {
        return static_cast<double>(std::count_if(edges.begin(), edges.end(), [&](const Edge &e) { return !std::binary_search(from.begin(), from.end(), e); }));
    };
    add("cracks, or open edges added to the meshlet mesh", missingFrom(finalOpen, tsdfOpen), 0, false);
    add("open edges missing from the meshlet mesh", missingFrom(tsdfOpen, finalOpen), 0, false);

    if (options.holeDegrees > 0) {
        size_t inside = 0;
        for (const auto *list : {&result.tsdfTriangles, &result.triangles}) {
            for (const Triangle &t : *list) inside += insideHole(centreOf(t), scene.centre, options.holeDegrees) > t.h;
        }
        add("triangles more than 1 voxel inside the hole", static_cast<double>(inside), 0, false);
        add("open edges", static_cast<double>(tsdfOpen.size()), 1, true);
        // The surface should only be open where it was cut, so this finds holes anywhere else.
        size_t elsewhere = 0;
        for (const Edge &e : tsdfOpen) {
            const Vec3 middle = 0.5f * (toVec(e[0]) + toVec(e[1]));
            const auto hit = tsdfTree.nearest(middle);
            elsewhere += !hit || std::abs(insideHole(middle.cast<double>(), scene.centre, options.holeDegrees)) >
                                     3 * result.tsdfTriangles[static_cast<size_t>(hit->id)].h;
        }
        add("TSDF mesh's open edges more than 3 voxels from the cut", static_cast<double>(elsewhere), 0, false);
    }
    return limits;
}

std::vector<std::pair<std::string, double>> measureDetails(const Points3 &vertices, const Triangles &triangles, const tsdf::Result &result)
{
    std::vector<std::pair<std::string, double>> details;
    const TriangleTree3D input = treeOf(vertices, triangles);
    for (const bool isFinal : {false, true}) {
        const std::vector<Triangle> &list = isFinal ? result.triangles : result.tsdfTriangles;
        const std::string name = isFinal ? "meshlet mesh" : "TSDF mesh";
        const TriangleTree3D tree = treeOf(list);
        double toInput = 0, fromInput = 0, area = 0;
        for (const Triangle &t : list) {
            const double d = input.distance(centreOf(t).cast<float>(), std::numeric_limits<float>::infinity()), a = areaOf(t);
            toInput += a * d * d;
            area += a;
        }
        for (const Vec3 &p : vertices) {
            const double d = tree.distance(p, 1e30f);
            fromInput += d * d;
        }
        details.emplace_back(name + ": RMS distance to the input", std::sqrt(toInput / area));
        details.emplace_back(name + ": RMS distance from the input's vertices", std::sqrt(fromInput / static_cast<double>(vertices.size())));
        if (!isFinal) details.emplace_back(name + ": open edges", static_cast<double>(singleEdges(list).size()));
    }
    return details;
}
}  // namespace springls::tsdf_example
