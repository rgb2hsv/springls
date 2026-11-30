#include <tsdf/TsdfGrid3D.hpp>
#include <tsdf/ViewSizes.hpp>

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace springls::tsdf
{
namespace
{
Vec3d toVec(const std::array<float, 3> &p) { return Vec3d(p[0], p[1], p[2]); }
Vec3d centreOf(const Corners &t) { return (toVec(t[0]) + toVec(t[1]) + toVec(t[2])) / 3; }
}  // namespace

NearestPoint::NearestPoint(std::vector<Vec3d> points) : mPoints(std::move(points)), mOrder(mPoints.size()), mAxis(mPoints.size(), 0)
{
    std::iota(mOrder.begin(), mOrder.end(), 0);
    build(0, static_cast<int>(mOrder.size()));
}

namespace
{
// The axis that a range of points is widest along.
int widestAxis(const std::vector<Vec3d> &points, const std::vector<int> &order, int first, int last)
{
    Vec3d lo = points[order[first]], hi = lo;
    for (int i = first + 1; i < last; i++) {
        lo = lo.cwiseMin(points[order[i]]);
        hi = hi.cwiseMax(points[order[i]]);
    }
    int axis = 0;
    (hi - lo).maxCoeff(&axis);
    return axis;
}
}  // namespace

void NearestPoint::build(int first, int last)
{
    if (last - first <= 1) return;
    const int middle = (first + last) / 2;
    const int axis = widestAxis(mPoints, mOrder, first, last);
    std::nth_element(mOrder.begin() + first, mOrder.begin() + middle, mOrder.begin() + last, [&](int a, int b) {
        return mPoints[a][axis] != mPoints[b][axis] ? mPoints[a][axis] < mPoints[b][axis] : a < b;
    });
    mAxis[middle] = static_cast<uint8_t>(axis);
    build(first, middle);
    build(middle + 1, last);
}

int NearestPoint::find(const Vec3d &p) const
{
    int best = -1;
    double bestDistance = std::numeric_limits<double>::infinity();
    search(0, static_cast<int>(mOrder.size()), p, best, bestDistance);
    return best;
}

void NearestPoint::search(int first, int last, const Vec3d &p, int &best, double &bestDistance) const
{
    if (first >= last) return;
    const int middle = (first + last) / 2, node = mOrder[middle];
    const double distance = (mPoints[node] - p).squaredNorm();
    if (distance < bestDistance || (distance == bestDistance && node < best)) {
        best = node;
        bestDistance = distance;
    }
    const double offset = p[mAxis[middle]] - mPoints[node][mAxis[middle]];
    const bool lower = offset < 0;
    if (lower) search(first, middle, p, best, bestDistance);
    else search(middle + 1, last, p, best, bestDistance);
    if (offset * offset > bestDistance) return;
    if (lower) search(middle + 1, last, p, best, bestDistance);
    else search(first, middle, p, best, bestDistance);
}

bool sees(const DepthMap &map, const Vec3d &point, double h, Sight &sight)
{
    const DepthCamera &c = map.camera();
    const auto &R = c.cameraToWorld;
    const Vec3d p = point - Vec3d(c.centre[0], c.centre[1], c.centre[2]);
    sight.depth = R[2] * p.x() + R[5] * p.y() + R[8] * p.z();
    if (!(sight.depth > 0)) return false;
    sight.u = (R[0] * p.x() + R[3] * p.y() + R[6] * p.z()) / sight.depth * c.fx + c.cx;
    sight.v = (R[1] * p.x() + R[4] * p.y() + R[7] * p.z()) / sight.depth * c.fy + c.cy;
    const std::optional<DepthSample> sample = map.sample(sight.u, sight.v);
    if (!sample || !(std::abs(sample->depth - sight.depth) <= 2 * h)) return false;
    sight.sample = *sample;
    return true;
}

std::vector<Sightings> findSightings(const std::vector<Vec3d> &points, const std::vector<double> &h, size_t views, const LoadMap &load)
{
    std::vector<Sightings> all(views);
    std::vector<float> footprints(points.size());
    const int64_t count = static_cast<int64_t>(points.size());
    for (size_t view = 0; view < views; view++) {
        const DepthMap map = load(view);
        const double focal = 0.5 * (map.camera().fx + map.camera().fy);
        SPRINGLS_OMP(omp parallel for schedule(static) if (count >= kParallelMinHeavyItems))
        for (int64_t i = 0; i < count; i++) {
            Sight sight;
            footprints[i] = sees(map, points[i], h[i], sight) ? static_cast<float>(sight.depth / focal) : 0.0f;
        }
        for (int64_t i = 0; i < count; i++) {
            if (!(footprints[i] > 0)) continue;
            all[view].points.push_back(static_cast<uint32_t>(i));
            all[view].footprints.push_back(footprints[i]);
        }
        all[view].points.shrink_to_fit();
        all[view].footprints.shrink_to_fit();
    }
    return all;
}

Footprints findFootprints(const std::vector<Vec3d> &points, const std::vector<Sightings> &sightings)
{
    // Put each point's footprints together.
    std::vector<size_t> start(points.size() + 1, 0);
    for (const Sightings &s : sightings) {
        for (uint32_t i : s.points) start[i + 1]++;
    }
    std::partial_sum(start.begin(), start.end(), start.begin());
    if (start.back() == 0) throw std::runtime_error("No view sees any of the mesh, so triangle sizes can't be chosen");
    std::vector<float> values(start.back());
    std::vector<size_t> next(start.begin(), start.end() - 1);
    for (const Sightings &s : sightings) {
        for (size_t k = 0; k < s.points.size(); k++) values[next[s.points[k]]++] = s.footprints[k];
    }

    Footprints result;
    result.typical.assign(points.size(), 0);
    result.farthest.assign(points.size(), 0);
    result.seen.assign(points.size(), 0);
    std::vector<Vec3d> seenPoints;
    std::vector<size_t> seenIndex;
    for (size_t i = 0; i < points.size(); i++) {
        if (start[i] == start[i + 1]) continue;
        const auto first = values.begin() + static_cast<std::ptrdiff_t>(start[i]), last = values.begin() + static_cast<std::ptrdiff_t>(start[i + 1]);
        std::sort(first, last);
        result.typical[i] = *(first + (last - first - 1) / 2);
        result.farthest[i] = *(last - 1);
        result.seen[i] = 1;
        seenPoints.push_back(points[i]);
        seenIndex.push_back(i);
    }
    if (seenPoints.size() == points.size()) return result;
    const NearestPoint nearest(std::move(seenPoints));
    const int64_t count = static_cast<int64_t>(points.size());
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 64) if (count >= kParallelMinHeavyItems))
    for (int64_t i = 0; i < count; i++) {
        if (result.seen[i]) continue;
        const size_t from = seenIndex[static_cast<size_t>(nearest.find(points[i]))];
        result.typical[i] = result.typical[from];
        result.farthest[i] = result.farthest[from];
    }
    return result;
}

double lowerMedian(std::vector<double> &values)
{
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>((values.size() - 1) / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

std::vector<uint8_t> keepLargePieces(const std::vector<Corners> &triangles, const std::vector<uint8_t> &small, size_t &piecesRemoved)
{
    std::vector<uint32_t> parent(triangles.size());
    std::iota(parent.begin(), parent.end(), 0u);
    const auto find = [&](uint32_t i) {
        while (parent[i] != i) i = parent[i] = parent[parent[i]];
        return i;
    };
    const auto join = [&](uint32_t a, uint32_t b) {
        a = find(a);
        b = find(b);
        parent[std::max(a, b)] = std::min(a, b);
    };

    // Join triangles whose edges have the same ends.
    struct Edge {
        std::array<float, 3> a, b;
        uint32_t triangle;
    };
    std::vector<Edge> edges;
    double total = 0;
    for (uint32_t t = 0; t < triangles.size(); t++) {
        for (int k = 0; k < 3; k++) {
            const auto &p = triangles[t][k], &q = triangles[t][(k + 1) % 3];
            edges.push_back({std::min(p, q), std::max(p, q), t});
            total += (toVec(p) - toVec(q)).norm();
        }
    }
    std::sort(edges.begin(), edges.end(), [](const Edge &p, const Edge &q) { return std::tie(p.a, p.b, p.triangle) < std::tie(q.a, q.b, q.triangle); });
    std::vector<Edge> single;
    for (size_t first = 0; first < edges.size();) {
        size_t last = first + 1;
        while (last < edges.size() && edges[last].a == edges[first].a && edges[last].b == edges[first].b) {
            join(edges[first].triangle, edges[last].triangle);
            last++;
        }
        if (last == first + 1 && edges[first].a != edges[first].b) single.push_back(edges[first]);
        first = last;
    }

    // Then join those that meet along part of an edge. Each edge is stored in cells about its own length, so it only
    // touches a few, however much lengths differ. Each looks for others at its own size and larger ones.
    const double tolerance = edges.empty() ? 0 : 1e-4 * total / static_cast<double>(edges.size());
    using Key = TsdfGrid3D::Key;
    std::unordered_map<Key, std::vector<uint32_t>, TsdfGrid3D::KeyHash> cells;
    const auto forEachCell = [&](const Edge &e, int exponent, const auto &visit) {
        const double size = std::ldexp(1.0, exponent);
        const Vec3d a = toVec(e.a), b = toVec(e.b);
        std::array<int64_t, 3> lo, hi;
        for (int k = 0; k < 3; k++) {
            lo[k] = static_cast<int64_t>(std::floor((std::min(a[k], b[k]) - tolerance) / size));
            hi[k] = static_cast<int64_t>(std::floor((std::max(a[k], b[k]) + tolerance) / size));
        }
        for (int64_t z = lo[2]; z <= hi[2]; z++) {
            for (int64_t y = lo[1]; y <= hi[1]; y++) {
                for (int64_t x = lo[0]; x <= hi[0]; x++) visit(Key{exponent, {x, y, z}});
            }
        }
    };
    const auto exponentOf = [&](const Edge &e) { return static_cast<int>(std::ceil(std::log2(std::max((toVec(e.a) - toVec(e.b)).norm(), tolerance)))); };
    int coarsest = std::numeric_limits<int>::min();
    for (uint32_t i = 0; i < single.size(); i++) {
        const int exponent = exponentOf(single[i]);
        coarsest = std::max(coarsest, exponent);
        forEachCell(single[i], exponent, [&](const Key &key) { cells[key].push_back(i); });
    }
    const auto meet = [&](const Edge &p, const Edge &q) {
        Vec3d a = toVec(p.a), b = toVec(p.b), c = toVec(q.a), d = toVec(q.b);
        if ((d - c).squaredNorm() > (b - a).squaredNorm()) {
            std::swap(a, c);
            std::swap(b, d);
        }
        const double length = (b - a).norm();
        const Vec3d along = (b - a) / length;
        const double s = along.dot(c - a), t = along.dot(d - a);
        if ((c - a - s * along).norm() > tolerance || (d - a - t * along).norm() > tolerance) return false;
        return std::min(length, std::max(s, t)) - std::max(0.0, std::min(s, t)) > tolerance;
    };
    for (uint32_t i = 0; i < single.size(); i++) {
        for (int exponent = exponentOf(single[i]); exponent <= coarsest; exponent++) {
            forEachCell(single[i], exponent, [&](const Key &key) {
                const auto found = cells.find(key);
                if (found == cells.end()) return;
                for (uint32_t other : found->second) {
                    if (find(single[i].triangle) != find(single[other].triangle) && meet(single[i], single[other])) join(single[i].triangle, single[other].triangle);
                }
            });
        }
    }

    std::vector<uint8_t> large(triangles.size(), 0), keep(triangles.size(), 0);
    for (uint32_t t = 0; t < triangles.size(); t++) large[find(t)] |= !small[t];
    for (uint32_t t = 0; t < triangles.size(); t++) {
        keep[t] = large[find(t)];
        piecesRemoved += find(t) == t && !keep[t];
    }
    return keep;
}

std::vector<std::array<float, 3>> findColours(const std::vector<Corners> &triangles, const std::vector<double> &h, size_t views, const LoadMap &load,
                                              const LoadColour &colour)
{
    const int64_t count = static_cast<int64_t>(triangles.size());
    std::vector<Vec3d> sum(triangles.size(), Vec3d::Zero());
    std::vector<double> total(triangles.size(), 0.0);
    std::vector<std::array<float, 3>> colours(triangles.size(), {0.5f, 0.5f, 0.5f});
    for (size_t view = 0; view < views; view++) {
        const DepthMap map = load(view);
        const SampleColour sampleAt = colour(view);
        const DepthCamera &c = map.camera();
        const auto &R = c.cameraToWorld;
        const Vec3d eye(c.centre[0], c.centre[1], c.centre[2]);
        // Exceptions can't leave a parallel loop, so the first one is thrown again afterwards.
        std::exception_ptr error;
        SPRINGLS_OMP(omp parallel for schedule(dynamic, 256) if (count >= kParallelMinHeavyItems))
        for (int64_t i = 0; i < count; i++) {
            const Corners &t = triangles[i];
            const Vec3d centre = centreOf(t);
            Sight sight;
            if (!sees(map, centre, h[i], sight)) continue;
            const Vec3d normal = (toVec(t[1]) - toVec(t[0])).cross(toVec(t[2]) - toVec(t[0])).normalized();
            const double weight = normal.dot((eye - centre).normalized()) * sight.sample.edge;
            if (!(weight > 0)) continue;
            Vec3d average = Vec3d::Zero();
            int found = 0;
            for (int k = 0; k < 4; k++) {
                const Vec3d p = (k == 3 ? centre : 0.5 * (centre + toVec(t[k]))) - eye;
                const double z = R[2] * p.x() + R[5] * p.y() + R[8] * p.z();
                if (!(z > 0)) continue;
                const double u = (R[0] * p.x() + R[3] * p.y() + R[6] * p.z()) / z * c.fx + c.cx;
                const double v = (R[1] * p.x() + R[4] * p.y() + R[7] * p.z()) / z * c.fy + c.cy;
                if (!(u >= 0 && v >= 0 && u <= c.width - 1 && v <= c.height - 1)) continue;
                try {
                    const std::array<double, 3> rgb = sampleAt(u, v);
                    average += Vec3d(rgb[0], rgb[1], rgb[2]);
                    found++;
                } catch (...) {
                    SPRINGLS_OMP(omp critical(tsdf_colour_error))
                    if (!error) error = std::current_exception();
                }
            }
            if (found == 0) continue;
            sum[i] += weight * average / found;
            total[i] += weight;
        }
        if (error) std::rethrow_exception(error);
    }

    std::vector<Vec3d> colouredPoints;
    std::vector<size_t> colouredIndex;
    for (size_t i = 0; i < triangles.size(); i++) {
        if (!(total[i] > 0)) continue;
        for (int k = 0; k < 3; k++) colours[i][k] = static_cast<float>(std::clamp(sum[i][k] / total[i], 0.0, 1.0));
        colouredPoints.push_back(centreOf(triangles[i]));
        colouredIndex.push_back(i);
    }
    const NearestPoint nearest(std::move(colouredPoints));
    for (size_t i = 0; i < triangles.size(); i++) {
        if (total[i] > 0) continue;
        const int found = nearest.find(centreOf(triangles[i]));
        if (found >= 0) colours[i] = colours[colouredIndex[static_cast<size_t>(found)]];
    }
    return colours;
}
}  // namespace springls::tsdf
