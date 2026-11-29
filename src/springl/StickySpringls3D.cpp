#include "StickySpringls3D.hpp"

#include <core/Common.hpp>
#include <io/Ply.hpp>
#include <lod/MeshCheck3D.hpp>
#include <spatial/SpringlHashGrid3D.hpp>

#include <algorithm>
#include <map>
#include <unordered_map>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

namespace springls
{
namespace
{
constexpr uint32_t kNone = ~0u;
// Welds that snap closer than this (voxels, per axis) are one vertex.
constexpr float kDuplicateDistance = 1E-5f;
// A reused springl index searches this much (a fraction of the reach) beyond the reach: relaxation may have moved
// the springls a little since it was built.
constexpr float kGridSlack = 0.5f;

// Uniform hash of springl edges by the cells their bounding boxes touch, as a sorted (cell, edge) list.
class EdgeHash
{
public:
    EdgeHash(const Points3 &vertexes, const std::vector<uint32_t> &edges, const std::vector<uint32_t> &next, float cell) : mCell(cell)
    {
        for (uint32_t e : edges) {
            const Vec3 &a = vertexes[e], &b = vertexes[next[e]];
            const Vec3i lo = cellOf(a.cwiseMin(b)), hi = cellOf(a.cwiseMax(b));
            for (int z = lo.z(); z <= hi.z(); z++) {
                for (int y = lo.y(); y <= hi.y(); y++) {
                    for (int x = lo.x(); x <= hi.x(); x++) mEntries.emplace_back(key(x, y, z), e);
                }
            }
        }
        std::sort(mEntries.begin(), mEntries.end());
    }
    // Calls fn(edge) for every edge in a cell within `radius` of p (an edge may come up more than once).
    template <class Fn>
    void query(const Vec3 &p, float radius, Fn &&fn) const
    {
        const Vec3i lo = cellOf(p - Vec3::Constant(radius)), hi = cellOf(p + Vec3::Constant(radius));
        for (int z = lo.z(); z <= hi.z(); z++) {
            for (int y = lo.y(); y <= hi.y(); y++) {
                for (int x = lo.x(); x <= hi.x(); x++) {
                    const uint64_t k = key(x, y, z);
                    auto it = std::lower_bound(mEntries.begin(), mEntries.end(), std::make_pair(k, 0u));
                    for (; it != mEntries.end() && it->first == k; ++it) fn(it->second);
                }
            }
        }
    }

private:
    float mCell;
    std::vector<std::pair<uint64_t, uint32_t>> mEntries;
    Vec3i cellOf(const Vec3 &p) const { return Vec3i(static_cast<int>(std::floor(p.x() / mCell)), static_cast<int>(std::floor(p.y() / mCell)), static_cast<int>(std::floor(p.z() / mCell))); }
    static uint64_t key(int x, int y, int z)
    {
        constexpr int kOffset = 1 << 20;
        constexpr uint64_t kMask = (1u << 21) - 1u;
        return ((static_cast<uint64_t>(x + kOffset) & kMask) << 42) | ((static_cast<uint64_t>(y + kOffset) & kMask) << 21) | (static_cast<uint64_t>(z + kOffset) & kMask);
    }
};

// Union-find over springl corners; each set keeps the sum of its corners' springl positions and
// the springls it holds a corner of.
struct Welds {
    std::vector<uint32_t> parent;
    std::vector<Vec3d> sum;
    std::vector<uint32_t> count;
    std::vector<std::vector<uint32_t>> springls;

    Welds(const Manifold3D &m) : parent(m.springlVertexes.size()), sum(m.springlVertexes.size()), count(m.springlVertexes.size(), 1), springls(m.springlVertexes.size())
    {
        for (size_t i = 0; i < parent.size(); i++) {
            parent[i] = static_cast<uint32_t>(i);
            sum[i] = m.springlVertexes[i].cast<double>();
            springls[i] = {m.vertexSpringl[i]};
        }
    }
    uint32_t find(uint32_t i)
    {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }
    Vec3 position(uint32_t i)
    {
        const uint32_t r = find(i);
        return (sum[r] / static_cast<double>(count[r])).cast<float>();
    }
    // Whether roots r and s hold corners of a common springl.
    bool share(uint32_t r, uint32_t s) const
    {
        for (uint32_t a : springls[r]) {
            if (std::find(springls[s].begin(), springls[s].end(), a) != springls[s].end()) return true;
        }
        return false;
    }
    void unite(uint32_t r, uint32_t s)
    {
        if (r == s) return;
        if (count[r] < count[s]) std::swap(r, s);
        parent[s] = r;
        sum[r] += sum[s];
        count[r] += count[s];
        springls[r].insert(springls[r].end(), springls[s].begin(), springls[s].end());
        springls[s].clear();
        springls[s].shrink_to_fit();
    }
};

// Overlap of segment [a, b] projected onto segment [c, d], as a length along [c, d].
float ProjectedOverlap(const Vec3 &a, const Vec3 &b, const Vec3 &c, const Vec3 &d)
{
    const Vec3 u = d - c;
    const float len2 = u.squaredNorm();
    if (len2 <= 0.0f) return 0.0f;
    const float sa = (a - c).dot(u) / len2, sb = (b - c).dot(u) / len2;
    const float lo = std::max(0.0f, std::min(sa, sb)), hi = std::min(1.0f, std::max(sa, sb));
    return std::max(0.0f, hi - lo) * std::sqrt(len2);
}

// Snapping before welding (StickyOptions::snapFirst): moves the springl corners of `m` in place, in two passes, and
// counts what it did in `out`. Nothing is welded here; the welding that follows sees the snapped springls.
//  a. Vertex to vertex: corners of different springls (same constellation, facing the same way) within
//     snapFirstCornerFraction of the shorter of their adjacent edges of each other gather at their mean, nearest pairs first, never two corners of
//     one springl in a cluster. Two corners match only where welding would join them: an edge ending at one runs
//     against an edge starting at the other (so a corner never slides along a neighbor's edge to its far corner).
//  b. Vertex to edge (snapFirstToEdges): each cluster (a lone corner is a cluster of one) projects onto the nearest edge of a springl it
//     does not hold that runs against one of its corners' edges, within the reach (the smaller of the tolerance and
//     its corners' longer edge), when it lands inside that edge (a T-vertex) rather than near an end, nearest first.
//     The ends of every target edge then stay where they are, so nothing slides past anything.
//  c. A springl turned against its own normal has its corners' moves halved, then quartered, then undone, until
//     none is.
void SnapSpringlsFirst(Manifold3D &m, const StickyOptions &options, StickySpringls &out)
{
    const size_t N = m.springlCount();
    const size_t C = m.springlVertexes.size();
    if (N == 0 || C == 0 || m.vertexSpringl.size() != C) return;
    const bool tagged = m.springlConstellations.size() == N;
    const auto group = [&](uint32_t n) { return tagged ? static_cast<int>(m.springlConstellations[n]) : 0; };
    std::vector<uint32_t> next(C), prev(C), corners;
    double lengthSum = 0.0;
    for (size_t n = 0; n < N; n++) {
        if (options.constellation >= 0 && tagged && group(static_cast<uint32_t>(n)) != options.constellation) continue;
        const uint32_t s = m.springlBegin(n);
        const int K = m.springlSize(n);
        for (int k = 0; k < K; k++) {
            next[s + k] = s + (k + 1) % K;
            prev[s + k] = s + (k + K - 1) % K;
            corners.push_back(s + k);
            lengthSum += distance(m.springlVertexes[s + k], m.springlVertexes[s + (k + 1) % K]);
        }
    }
    if (corners.empty()) return;
    const Points3 original = m.springlVertexes;
    const Points3 &P0 = original;
    std::vector<Vec3> facing(N, Vec3::Zero());
    for (size_t n = 0; n < N; n++) facing[n] = normalizedOrZero(FanNormal(m.springlParticles[n], m.springl(n), m.springlSize(n)));
    const float tolerance = 2.0f * std::max(0.0f, options.capsuleRadius);
    const float cell = std::max({tolerance, static_cast<float>(lengthSum / static_cast<double>(corners.size())), 1E-3f});
    const EdgeHash hash(P0, corners, next, cell);
    const auto compatible = [&](uint32_t a, uint32_t b) {
        const uint32_t n = m.vertexSpringl[a], t = m.vertexSpringl[b];
        return n != t && group(n) == group(t) && facing[n].dot(facing[t]) > 0.0f;
    };
    const int K = static_cast<int>(corners.size());

    // a. Vertex to vertex.
    std::vector<float> radius(C, 0.0f);
    const float fraction = std::max(0.0f, options.snapFirstCornerFraction);
    for (uint32_t k : corners) radius[k] = std::min(tolerance, fraction * std::min(distance(P0[k], P0[prev[k]]), distance(P0[k], P0[next[k]])));
    const auto incoming = [&](uint32_t k) { return normalizedOrZero(Vec3(P0[k] - P0[prev[k]])); };
    const auto outgoing = [&](uint32_t k) { return normalizedOrZero(Vec3(P0[next[k]] - P0[k])); };
    constexpr float kAgainstCos = -0.5f;  // within 60 degrees of opposite
    const auto weldable = [&](uint32_t k, uint32_t w) { return incoming(k).dot(outgoing(w)) < kAgainstCos || outgoing(k).dot(incoming(w)) < kAgainstCos; };
    std::vector<std::vector<std::pair<float, uint32_t>>> near(C);
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 256) if (K >= kParallelMinLightItems))
    for (int i = 0; i < K; i++) {
        const uint32_t k = corners[i];
        hash.query(P0[k], radius[k], [&](uint32_t f) {
            for (const uint32_t w : {f, next[f]}) {
                if (w <= k || !compatible(k, w) || !weldable(k, w)) continue;
                const float r = std::min(radius[k], radius[w]), d2 = distanceSqr(P0[k], P0[w]);
                if (d2 > r * r) continue;
                auto &list = near[k];
                if (std::find_if(list.begin(), list.end(), [&](const auto &x) { return x.second == w; }) == list.end()) list.emplace_back(d2, w);
            }
        });
    }
    std::vector<std::tuple<float, uint32_t, uint32_t>> closePairs;
    for (uint32_t k : corners) {
        for (const auto &[d2, w] : near[k]) closePairs.emplace_back(d2, k, w);
    }
    near = {};
    std::sort(closePairs.begin(), closePairs.end());
    std::vector<uint32_t> cluster(C);
    std::vector<std::vector<uint32_t>> clusterSpringls(C);
    for (uint32_t k : corners) {
        cluster[k] = k;
        clusterSpringls[k] = {m.vertexSpringl[k]};
    }
    const auto root = [&](uint32_t k) {
        while (cluster[k] != k) k = cluster[k] = cluster[cluster[k]];
        return k;
    };
    for (const auto &[d2, k, w] : closePairs) {
        const uint32_t r = root(k), q = root(w);
        if (r == q) continue;
        bool shares = false;
        for (uint32_t x : clusterSpringls[r]) shares = shares || std::find(clusterSpringls[q].begin(), clusterSpringls[q].end(), x) != clusterSpringls[q].end();
        if (shares) continue;
        cluster[q] = r;
        clusterSpringls[r].insert(clusterSpringls[r].end(), clusterSpringls[q].begin(), clusterSpringls[q].end());
        clusterSpringls[q].clear();
    }
    std::vector<Vec3> sum(C, Vec3::Zero());
    std::vector<uint32_t> size(C, 0);
    for (uint32_t k : corners) {
        sum[root(k)] += P0[k];
        size[root(k)]++;
    }
    Points3 &Q = m.springlVertexes;  // the snapped positions
    std::vector<uint8_t> locked(C, 0);  // by cluster root: stays where it is
    for (uint32_t k : corners) {
        const uint32_t r = root(k);
        if (size[r] < 2) continue;
        Q[k] = sum[r] / static_cast<float>(size[r]);
        out.clusteredVertexes++;
    }

    // b. Vertex to edge, by cluster (a lone corner is a cluster of one): a cluster projects onto the nearest edge of
    //    a springl it does not hold that runs against one of its corners' edges, within the reach, landing inside the
    //    edge (a T-vertex), not at its ends (where a corner meets its neighbors' corners, already gathered above).
    std::vector<uint32_t> roots;
    for (uint32_t k : corners) {
        if (options.snapFirstToEdges && root(k) == k) roots.push_back(k);
    }
    std::vector<std::vector<uint32_t>> members(C);
    for (uint32_t k : corners) members[root(k)].push_back(k);
    constexpr float kInside = 0.1f;  // the landing point stays this far (a fraction of the edge) from either end
    const int R = static_cast<int>(roots.size());
    std::vector<std::tuple<float, uint32_t, uint32_t>> toEdges;  // (distance squared, cluster root, edge)
    std::vector<float> reachSqr(C, 0.0f);
    std::vector<std::pair<float, uint32_t>> bestEdge(C, {std::numeric_limits<float>::infinity(), kNone});
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 256) if (R >= kParallelMinLightItems))
    for (int i = 0; i < R; i++) {
        const uint32_t r = roots[i];
        const Vec3 &p = Q[r];
        float longer = 0.0f;
        for (uint32_t k : members[r]) longer = std::max({longer, distance(P0[k], P0[prev[k]]), distance(P0[k], P0[next[k]])});
        const float reach = std::min(tolerance, longer);
        reachSqr[r] = reach * reach;
        const auto &held = clusterSpringls[r];
        auto &best = bestEdge[r];
        hash.query(p, reach + tolerance, [&](uint32_t f) {
            const uint32_t t = m.vertexSpringl[f];
            if (std::find(held.begin(), held.end(), t) != held.end()) return;
            const Vec3 uf = normalizedOrZero(Vec3(P0[next[f]] - P0[f]));
            bool against = false;
            for (uint32_t k : members[r]) against = against || (compatible(k, f) && (incoming(k).dot(uf) < 0.0f || outgoing(k).dot(uf) < 0.0f));
            if (!against) return;
            const Vec3 a = Q[f], b = Q[next[f]];
            const float len2 = (b - a).squaredNorm();
            if (len2 <= 0.0f) return;
            const float along = (p - a).dot(b - a) / len2;
            if (along < kInside || along > 1.0f - kInside) return;
            const float d2 = distanceSqr(a + along * (b - a), p);
            if (d2 > reach * reach) return;
            if (d2 < best.first || (d2 == best.first && f < best.second)) best = {d2, f};
        });
    }
    for (uint32_t r : roots) {
        if (bestEdge[r].second != kNone) toEdges.emplace_back(bestEdge[r].first, r, bestEdge[r].second);
    }
    std::sort(toEdges.begin(), toEdges.end());
    for (const auto &[d2, r, f] : toEdges) {
        if (locked[r]) continue;
        const Vec3 a = Q[f], b = Q[next[f]];
        const float along = (Q[r] - a).dot(b - a) / std::max((b - a).squaredNorm(), 1E-12f);
        if (along < kInside || along > 1.0f - kInside) continue;
        const Vec3 onEdge = a + along * (b - a);
        if (distanceSqr(onEdge, Q[r]) > reachSqr[r]) continue;
        for (uint32_t k : members[r]) {
            Q[k] = onEdge;
            out.cornersOnEdges++;
        }
        locked[r] = locked[root(f)] = locked[root(next[f])] = 1;
    }

    // c. No springl turned over: halve, quarter, then undo the moves of a springl that is.
    std::vector<float> scale(C, 1.0f);
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t n = 0; n < N; n++) {
            const uint32_t s0 = m.springlBegin(n);
            const int L = m.springlSize(n);
            bool moved = false;
            for (int j = 0; j < L; j++) moved = moved || (scale[s0 + j] > 0.0f && Q[s0 + j] != P0[s0 + j]);
            if (!moved) continue;
            Vec3 center = Vec3::Zero();
            for (int j = 0; j < L; j++) center += Q[s0 + j];
            center /= static_cast<float>(L);
            bool turned = false;
            for (int j = 0; j < L; j++) turned = turned || (Q[s0 + j] - center).cross(Q[s0 + (j + 1) % L] - center).dot(facing[n]) <= 0.0f;
            if (!turned) continue;
            for (int j = 0; j < L; j++) {
                const uint32_t k = s0 + j;
                if (scale[k] <= 0.0f || Q[k] == P0[k]) continue;
                const Vec3 full = (Q[k] - P0[k]) / scale[k];
                scale[k] = scale[k] > 0.3f ? 0.5f * scale[k] : 0.0f;
                Q[k] = P0[k] + scale[k] * full;
                changed = true;
            }
        }
    }
    for (uint32_t k : corners) {
        if (scale[k] <= 0.0f) {
            out.snapsUndone++;
        } else if (scale[k] < 1.0f) {
            out.snapsShortened++;
        }
    }
}

// Step 8, zippering (StickyOptions::zipperOpenEdges): turns seams that line up into shared edges, on the finished
// mesh, in sweeps until nothing changes. A boundary edge (one triangle) a->b is split at a boundary vertex v of another
// springl that runs against it, faces the same way, lies within the reach and projects inside the edge: triangle
// (a, b, c) becomes (a, v, c) and (v, b, c), with v moved halfway onto the edge. Two boundary edges x->u and w->x
// leaving one vertex alongside each other have their far ends merged (at their midpoint), so they become one shared
// edge. Every split and merge is checked first: no edge with more than two triangles or two running the same way, no
// pinched vertex, no triangle turned against its springl or degenerate, no fold past foldDegrees. Regions, open edges
// and watertightness are then recomputed from the mesh.
void ZipperOpenEdges(StickySpringls &out, const std::vector<Vec3> &facing, const std::vector<int> &groupOf, float tolerance, float foldCos)
{
    Points3 &X = out.vertexes;
    auto &T = out.triangles;
    auto &TS = out.triangleSpringl;
    constexpr float kInside = 0.1f;        // a split lands this far (a fraction of the edge) from either end, at least
    constexpr float kMinArea2 = 1E-10f;    // twice a triangle's area, squared: below this it is degenerate
    constexpr float kAlongCos = 0.866f;    // two edges zipped together run within 30 degrees of each other
    constexpr int kMaxSweeps = 64;
    constexpr uint32_t kMany = kNone - 1;  // a directed edge used by more than one triangle
    const auto key = [](uint32_t a, uint32_t b) { return (static_cast<uint64_t>(a) << 32) | b; };
    std::vector<uint32_t> mergedInto(X.size(), kNone);
    const auto normalOf = [&](const Vec3 &a, const Vec3 &b, const Vec3 &c) { return Vec3((b - a).cross(c - a)); };
    // A triangle of springl n with these corners is sound: not degenerate, facing its springl.
    const auto sound = [&](const Vec3 &a, const Vec3 &b, const Vec3 &c, uint32_t n) {
        const Vec3 nrm = normalOf(a, b, c);
        return nrm.squaredNorm() > kMinArea2 && nrm.dot(facing[n]) > 0.0f;
    };
    for (int sweep = 0; sweep < kMaxSweeps; sweep++) {
        const uint32_t V = static_cast<uint32_t>(X.size()), TN = static_cast<uint32_t>(T.size());
        std::unordered_map<uint64_t, uint32_t> directed;
        directed.reserve(3 * static_cast<size_t>(TN));
        std::vector<std::vector<uint32_t>> around(V);
        for (uint32_t t = 0; t < TN; t++) {
            for (int k = 0; k < 3; k++) {
                const auto [it, fresh] = directed.emplace(key(T[t][k], T[t][(k + 1) % 3]), t);
                if (!fresh) it->second = kMany;
                around[T[t][k]].push_back(t);
            }
        }
        const auto has = [&](uint32_t a, uint32_t b) { return directed.count(key(a, b)) > 0; };
        // Boundary edges: a->b of one triangle with no b->a.
        struct Boundary {
            uint32_t a, b, t;
        };
        std::vector<Boundary> boundary;
        std::vector<std::vector<uint32_t>> boundaryAt(V);
        double lengthSum = 0.0;
        for (const auto &[k, t] : directed) {
            if (t == kMany) continue;
            const uint32_t a = static_cast<uint32_t>(k >> 32), b = static_cast<uint32_t>(k & 0xffffffffu);
            if (has(b, a)) continue;
            boundaryAt[a].push_back(static_cast<uint32_t>(boundary.size()));
            boundaryAt[b].push_back(static_cast<uint32_t>(boundary.size()));
            boundary.push_back({a, b, t});
            lengthSum += distance(X[a], X[b]);
        }
        if (boundary.empty()) break;
        // Sort for determinism (the map's order is not).
        {
            std::vector<uint32_t> order(boundary.size());
            for (uint32_t i = 0; i < order.size(); i++) order[i] = i;
            std::sort(order.begin(), order.end(), [&](uint32_t x, uint32_t y) { return std::tie(boundary[x].a, boundary[x].b) < std::tie(boundary[y].a, boundary[y].b); });
            std::vector<Boundary> sorted(boundary.size());
            for (uint32_t i = 0; i < order.size(); i++) sorted[i] = boundary[order[i]];
            boundary.swap(sorted);
            for (auto &list : boundaryAt) list.clear();
            for (uint32_t i = 0; i < boundary.size(); i++) {
                boundaryAt[boundary[i].a].push_back(i);
                boundaryAt[boundary[i].b].push_back(i);
            }
        }
        const float cell = std::max({tolerance, static_cast<float>(lengthSum / static_cast<double>(boundary.size())), 1E-3f});
        const auto cellOf = [&](const Vec3 &p) { return Vec3i(static_cast<int>(std::floor(p.x() / cell)), static_cast<int>(std::floor(p.y() / cell)), static_cast<int>(std::floor(p.z() / cell))); };
        const auto cellKey = [](const Vec3i &c) { return (static_cast<int64_t>(c.x() + 1048576) << 42) ^ (static_cast<int64_t>(c.y() + 1048576) << 21) ^ static_cast<int64_t>(c.z() + 1048576); };
        std::unordered_map<int64_t, std::vector<uint32_t>> bins;
        for (uint32_t i = 0; i < boundary.size(); i++) {
            const Vec3i lo = cellOf(X[boundary[i].a].cwiseMin(X[boundary[i].b])), hi = cellOf(X[boundary[i].a].cwiseMax(X[boundary[i].b]));
            for (int z = lo.z(); z <= hi.z(); z++)
                for (int y = lo.y(); y <= hi.y(); y++)
                    for (int x = lo.x(); x <= hi.x(); x++) bins[cellKey(Vec3i(x, y, z))].push_back(i);
        }
        // Candidates: (distance squared, kind, vertex, boundary edge or partner vertex, shared vertex).
        struct Op {
            float d2;
            int kind;  // 0: split edge `edge` at `v`; 1: merge `v` into `u` (their edges leave `x`)
            uint32_t v, u, x, edge;
            bool operator<(const Op &o) const { return std::tie(d2, kind, v, u, edge) < std::tie(o.d2, o.kind, o.v, o.u, o.edge); }
        };
        std::vector<Op> ops;
        for (uint32_t v = 0; v < V; v++) {
            if (boundaryAt[v].empty()) continue;
            float longest = 0.0f;
            for (uint32_t i : boundaryAt[v]) longest = std::max(longest, distance(X[boundary[i].a], X[boundary[i].b]));
            const float reach = std::min(tolerance, longest);
            // Splits.
            const Vec3i lo = cellOf(X[v] - Vec3::Constant(reach)), hi = cellOf(X[v] + Vec3::Constant(reach));
            std::vector<uint32_t> seen;
            for (int z = lo.z(); z <= hi.z(); z++)
                for (int y = lo.y(); y <= hi.y(); y++)
                    for (int x = lo.x(); x <= hi.x(); x++) {
                        const auto it = bins.find(cellKey(Vec3i(x, y, z)));
                        if (it == bins.end()) continue;
                        for (uint32_t i : it->second) {
                            const Boundary &e = boundary[i];
                            if (e.a == v || e.b == v || std::find(seen.begin(), seen.end(), i) != seen.end()) continue;
                            seen.push_back(i);
                            const uint32_t n = TS[e.t];
                            const Vec3 ab = X[e.b] - X[e.a];
                            const float len2 = ab.squaredNorm();
                            if (len2 <= 0.0f) continue;
                            const float along = (X[v] - X[e.a]).dot(ab) / len2;
                            if (along < kInside || along > 1.0f - kInside) continue;
                            const float d2 = distanceSqr(X[e.a] + along * ab, X[v]);
                            if (d2 > reach * reach) continue;
                            bool against = false;
                            for (uint32_t j : boundaryAt[v]) {
                                const Boundary &f = boundary[j];
                                const uint32_t m2 = TS[f.t];
                                against = against || (m2 != n && groupOf[m2] == groupOf[n] && facing[m2].dot(facing[n]) > 0.0f && (X[f.b] - X[f.a]).dot(ab) < 0.0f);
                            }
                            if (against) ops.push_back({d2, 0, v, kNone, kNone, i});
                        }
                    }
        }
        // Merges, from each vertex x: an outgoing boundary edge x->u and an incoming one w->x running alongside.
        for (uint32_t x = 0; x < V; x++) {
            for (uint32_t i : boundaryAt[x]) {
                const Boundary &out1 = boundary[i];
                if (out1.a != x) continue;
                for (uint32_t j : boundaryAt[x]) {
                    const Boundary &in1 = boundary[j];
                    if (in1.b != x || in1.a == out1.b) continue;
                    const uint32_t u = out1.b, w = in1.a;
                    const uint32_t nu = TS[out1.t], nw = TS[in1.t];
                    if (groupOf[nu] != groupOf[nw] || facing[nu].dot(facing[nw]) <= 0.0f) continue;
                    const Vec3 du = X[u] - X[x], dw = X[w] - X[x];
                    const float lu = du.norm(), lw = dw.norm();
                    if (lu <= 0.0f || lw <= 0.0f || du.dot(dw) < kAlongCos * lu * lw) continue;
                    const float r = std::min(tolerance, 0.5f * std::min(lu, lw));
                    const float d2 = distanceSqr(X[u], X[w]);
                    if (d2 > r * r) continue;
                    ops.push_back({d2, 1, w, u, x, kNone});
                }
            }
        }
        std::sort(ops.begin(), ops.end());
        std::vector<uint8_t> dirty(V, 0);
        const auto touch = [&](uint32_t v) {
            for (uint32_t t : around[v]) {
                for (uint32_t y : T[t]) dirty[y] = 1;
            }
            dirty[v] = 1;
        };
        size_t applied = 0;
        for (const Op &op : ops) {
            if (op.kind == 0) {
                const Boundary &e = boundary[op.edge];
                const uint32_t v = op.v, a = e.a, b = e.b, t = e.t;
                if (dirty[v] || dirty[a] || dirty[b]) continue;
                uint32_t c = kNone;
                for (uint32_t y : T[t]) {
                    if (y != a && y != b) c = y;
                }
                if (c == kNone || c == v || dirty[c]) continue;
                // No edge v-c yet, no a->v or v->b yet (their reverses may exist: that is the zip).
                if (has(v, c) || has(c, v) || has(a, v) || has(v, b)) continue;
                const Vec3 ab = X[b] - X[a];
                const Vec3 onEdge = X[a] + ((X[v] - X[a]).dot(ab) / ab.squaredNorm()) * ab;
                const Vec3 p = 0.5f * (X[v] + onEdge);
                const uint32_t n = TS[t];
                if (!sound(X[a], p, X[c], n) || !sound(p, X[b], X[c], n)) continue;
                bool ok = true;
                for (uint32_t s : around[v]) {
                    Vec3 q[3];
                    for (int k = 0; k < 3; k++) q[k] = T[s][k] == v ? p : X[T[s][k]];
                    ok = ok && sound(q[0], q[1], q[2], TS[s]);
                }
                // Folds across the edges that zip: a->v against v->a's triangle, v->b against b->v's.
                const auto foldsWith = [&](uint32_t from, uint32_t to, const Vec3 &nrm) {
                    const auto it = directed.find(key(to, from));
                    if (it == directed.end() || it->second == kMany) return false;
                    const auto &o = T[it->second];
                    Vec3 q[3];
                    for (int k = 0; k < 3; k++) q[k] = o[k] == v ? p : X[o[k]];
                    return normalizedOrZero(normalOf(q[0], q[1], q[2])).dot(normalizedOrZero(nrm)) < foldCos;
                };
                ok = ok && !foldsWith(a, v, normalOf(X[a], p, X[c])) && !foldsWith(v, b, normalOf(p, X[b], X[c]));
                if (!ok) continue;
                touch(v);
                touch(a);
                touch(b);
                touch(c);
                X[v] = p;
                T[t] = {a, v, c};
                T.push_back({v, b, c});
                TS.push_back(n);
                out.zipperSplits++;
                applied++;
            } else {
                const uint32_t w = op.v, u = op.u, x = op.x;
                if (dirty[w] || dirty[u] || dirty[x]) continue;
                const Vec3 mid = 0.5f * (X[u] + X[w]);
                // w's triangles with w replaced by u, and u's own: none degenerate, edges at u used at most once each way
                // and by at most two triangles, the triangles around u one fan, none turned over or folded.
                std::vector<std::array<uint32_t, 3>> star;
                std::vector<uint32_t> starSpringl;
                bool ok = true;
                for (uint32_t s : around[w]) {
                    auto tri = T[s];
                    for (auto &y : tri) {
                        if (y == w) y = u;
                    }
                    ok = ok && tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0];
                    star.push_back(tri);
                    starSpringl.push_back(TS[s]);
                }
                for (uint32_t s : around[u]) {
                    star.push_back(T[s]);
                    starSpringl.push_back(TS[s]);
                }
                if (!ok) continue;
                std::map<std::pair<uint32_t, uint32_t>, std::vector<size_t>> edgesAtU;  // directed edge -> triangles
                for (size_t q = 0; q < star.size(); q++) {
                    for (int k = 0; k < 3; k++) {
                        const uint32_t from = star[q][k], to = star[q][(k + 1) % 3];
                        if (from == u || to == u) edgesAtU[{from, to}].push_back(q);
                    }
                }
                for (const auto &[edge, list] : edgesAtU) {
                    const auto reverse = edgesAtU.find({edge.second, edge.first});
                    ok = ok && list.size() == 1 && (reverse == edgesAtU.end() || reverse->second.size() == 1);
                }
                if (!ok) continue;
                // One fan: triangles joined through shared edges at u.
                std::vector<size_t> fan(star.size());
                for (size_t q = 0; q < fan.size(); q++) fan[q] = q;
                const auto find = [&](size_t q) {
                    while (fan[q] != q) q = fan[q] = fan[fan[q]];
                    return q;
                };
                for (const auto &[edge, list] : edgesAtU) {
                    const auto reverse = edgesAtU.find({edge.second, edge.first});
                    if (reverse != edgesAtU.end()) fan[find(list[0])] = find(reverse->second[0]);
                }
                size_t pieces = 0;
                for (size_t q = 0; q < fan.size(); q++) pieces += find(q) == q ? 1 : 0;
                if (pieces != 1) continue;
                const auto at = [&](uint32_t y) { return y == u ? mid : X[y]; };
                for (size_t q = 0; q < star.size() && ok; q++) ok = sound(at(star[q][0]), at(star[q][1]), at(star[q][2]), starSpringl[q]);
                for (const auto &[edge, list] : edgesAtU) {
                    const auto reverse = edgesAtU.find({edge.second, edge.first});
                    if (!ok || reverse == edgesAtU.end()) continue;
                    const auto &t0 = star[list[0]], &t1 = star[reverse->second[0]];
                    const Vec3 n0 = normalizedOrZero(normalOf(at(t0[0]), at(t0[1]), at(t0[2]))), n1 = normalizedOrZero(normalOf(at(t1[0]), at(t1[1]), at(t1[2])));
                    ok = n0.dot(n1) >= foldCos;
                }
                if (!ok) continue;
                touch(w);
                touch(u);
                touch(x);
                for (uint32_t s : around[w]) {
                    for (auto &y : T[s]) {
                        if (y == w) y = u;
                    }
                }
                X[u] = mid;
                mergedInto[w] = u;
                out.zipperMerges++;
                applied++;
            }
        }
        if (applied == 0) break;
    }

    // Compact: drop merged vertexes, follow merges for the springl corners.
    const auto follow = [&](uint32_t v) {
        while (v != kNone && mergedInto[v] != kNone) v = mergedInto[v];
        return v;
    };
    std::vector<uint8_t> used(X.size(), 0);
    for (const auto &tri : T) {
        for (uint32_t y : tri) used[y] = 1;
    }
    for (uint32_t &cv : out.cornerVertex) {
        if (cv != kNone) cv = follow(cv);
    }
    for (uint32_t cv : out.cornerVertex) {
        if (cv != kNone) used[cv] = 1;
    }
    std::vector<uint32_t> index(X.size(), kNone);
    Points3 kept;
    for (uint32_t v = 0; v < X.size(); v++) {
        if (!used[v]) continue;
        index[v] = static_cast<uint32_t>(kept.size());
        kept.push_back(X[v]);
    }
    X.swap(kept);
    for (auto &tri : T) {
        for (auto &y : tri) y = index[y];
    }
    for (uint32_t &cv : out.cornerVertex) {
        if (cv != kNone) cv = index[cv];
    }

    // Regions from the mesh: springls joined through shared edges; open edges are the boundary edges.
    const size_t N = facing.size();
    std::vector<uint32_t> region(N);
    for (size_t n = 0; n < N; n++) region[n] = static_cast<uint32_t>(n);
    const auto root = [&](uint32_t n) {
        while (region[n] != n) n = region[n] = region[region[n]];
        return n;
    };
    std::unordered_map<uint64_t, uint32_t> directed;
    for (uint32_t t = 0; t < T.size(); t++) {
        for (int k = 0; k < 3; k++) directed.emplace(key(T[t][k], T[t][(k + 1) % 3]), t);
    }
    std::vector<std::pair<uint32_t, uint32_t>> open;
    for (const auto &[k, t] : directed) {
        const uint32_t a = static_cast<uint32_t>(k >> 32), b = static_cast<uint32_t>(k & 0xffffffffu);
        const auto it = directed.find(key(b, a));
        if (it == directed.end()) {
            open.emplace_back(a, b);
        } else {
            const uint32_t r = root(TS[t]), q = root(TS[it->second]);
            if (r != q) region[std::max(r, q)] = std::min(r, q);
        }
    }
    std::sort(open.begin(), open.end());
    std::vector<int> regionIndex(N, -1);
    out.regionClosed.clear();
    std::vector<uint8_t> hasTriangles(N, 0);
    for (uint32_t n : TS) hasTriangles[n] = 1;
    for (size_t n = 0; n < N; n++) {
        if (!hasTriangles[n]) {
            out.springlRegion[n] = -1;
            continue;
        }
        const uint32_t r = root(static_cast<uint32_t>(n));
        if (regionIndex[r] < 0) {
            regionIndex[r] = static_cast<int>(out.regionClosed.size());
            out.regionClosed.push_back(true);
        }
        out.springlRegion[n] = regionIndex[r];
    }
    out.openEdges.clear();
    for (const auto &[a, b] : open) {
        out.openEdges.push_back({a, b});
        out.regionClosed[out.springlRegion[TS[directed.at(key(a, b))]]] = false;
    }
}
}  // namespace

StickySpringls StitchSpringls(const Manifold3D &m, const StickyOptions &options, const SpringlHashGrid3D *grid)
{
    if (options.snapFirst) {
        // Snap first, then weld the snapped springls (the caller's index no longer matches them).
        StickySpringls snaps;
        Manifold3D snapped = m;
        const auto started = std::chrono::steady_clock::now();
        SnapSpringlsFirst(snapped, options, snaps);
        StickyOptions weld = options;
        weld.snapFirst = false;
        // snapOpenEdges: also snap the open edges left after welding (step 7).
        StickySpringls out = StitchSpringls(snapped, weld, nullptr);
        out.snapFirstMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        out.clusteredVertexes = snaps.clusteredVertexes;
        out.cornersOnEdges = snaps.cornersOnEdges;
        out.snapsShortened = snaps.snapsShortened;
        out.snapsUndone = snaps.snapsUndone;
        return out;
    }
    const auto started = std::chrono::steady_clock::now();
    StickySpringls out;
    const size_t N = m.springlCount();
    const size_t C = m.springlVertexes.size();
    out.cornerVertex.assign(C, kNone);
    out.edgePartner.assign(C, -1);
    out.springlRegion.assign(N, -1);
    if (N == 0 || C == 0 || m.vertexSpringl.size() != C) return out;
    const bool tagged = m.springlConstellations.size() == N;
    const auto group = [&](uint32_t n) { return tagged ? static_cast<int>(m.springlConstellations[n]) : 0; };
    std::vector<bool> included(N);
    for (size_t n = 0; n < N; n++) included[n] = options.constellation < 0 || !tagged || group(static_cast<uint32_t>(n)) == options.constellation;

    // Springl edge e runs from corner e to corner next[e] of the same springl.
    std::vector<uint32_t> next(C), prev(C), edges;
    double lengthSum = 0.0;
    for (size_t n = 0; n < N; n++) {
        const uint32_t s = m.springlBegin(n);
        const int K = m.springlSize(n);
        for (int k = 0; k < K; k++) {
            next[s + k] = s + (k + 1) % K;
            prev[s + k] = s + (k + K - 1) % K;
            if (!included[n]) continue;
            edges.push_back(s + k);
            lengthSum += distance(m.springlVertexes[s + k], m.springlVertexes[s + (k + 1) % K]);
        }
    }
    out.edgeCount = edges.size();
    if (edges.empty()) return out;
    // Two springls' capsules touch when their gap is under twice the capsule radius.
    const float tolerance = 2.0f * std::max(0.0f, options.capsuleRadius);
    // The springls are indexed here unless the caller's index (the simulation's) already covers them.
    std::optional<EdgeHash> hash;
    if (!grid) {
        const float cell = std::max({tolerance, static_cast<float>(lengthSum / static_cast<double>(edges.size())), 1E-3f});
        hash.emplace(m.springlVertexes, edges, next, cell);
    }
    out.reusedGrid = grid != nullptr;

    // 1. Each vertex's closest edge on every neighboring springl of its constellation, within the tolerance (2 r).
    struct Correspondence {
        uint32_t springl, edge;
        float distanceSqr;
    };
    std::vector<std::vector<Correspondence>> corresponding(C);
    const int E = static_cast<int>(edges.size());
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 256) if (E >= kParallelMinHeavyItems))
    for (int i = 0; i < E; i++) {
        const uint32_t v = edges[i];  // every included corner starts one edge
        const uint32_t n = m.vertexSpringl[v];
        const Vec3 &p = m.springlVertexes[v];
        // No farther than the vertex's longer edge: finer (adaptive) springls reach less far.
        const float reach = std::min(tolerance, std::max(distance(p, m.springlVertexes[prev[v]]), distance(p, m.springlVertexes[next[v]])));
        std::vector<Correspondence> &found = corresponding[v];
        if (grid) {
            // The closest edge of each other springl, nearest first. The index may predate the last relaxation,
            // so the search reaches kGridSlack further and the distances (from the current vertexes) decide.
            std::vector<SpringlEdge> near;
            grid->nearestEdges(
                m.springlParticles, m.springlVertexes, p, reach * (1.0f + kGridSlack), n, std::numeric_limits<size_t>::max(),
                [&](size_t other) { return included[other] && group(static_cast<uint32_t>(other)) == group(n); }, near);
            for (const SpringlEdge &e : near) {
                if (e.distanceSqr <= reach * reach) found.push_back({e.springl, m.springlStart[e.springl] + static_cast<uint32_t>(e.edge), e.distanceSqr});
            }
            continue;
        }
        hash->query(p, reach, [&](uint32_t f) {
            const uint32_t other = m.vertexSpringl[f];
            if (other == n || group(other) != group(n)) return;
            const float d2 = SegmentDistanceSqr(m.springlVertexes[f], m.springlVertexes[next[f]], p);
            if (d2 > reach * reach) return;
            auto it = std::find_if(found.begin(), found.end(), [&](const Correspondence &c) { return c.springl == other; });
            if (it == found.end()) {
                found.push_back({other, f, d2});
            } else if (d2 < it->distanceSqr || (d2 == it->distanceSqr && f < it->edge)) {
                // Ties go to the lowest edge (an edge may come up in several cells, in any order).
                it->edge = f;
                it->distanceSqr = d2;
            }
        });
    }

    // 2. Candidate edge pairs: a vertex's corresponding edges, each with both edges at the vertex.
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    for (uint32_t v : edges) {
        out.correspondences += corresponding[v].size();
        for (const Correspondence &c : corresponding[v]) {
            for (uint32_t e : {prev[v], v}) pairs.emplace_back(std::min(e, c.edge), std::max(e, c.edge));
        }
    }
    corresponding = {};
    out.correspondenceMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    out.candidatePairs = pairs.size();

    // 3. Greedy pair selection, nearest first, on the springls as they are: nothing moves until every pair is
    //    chosen. The welds a selection implies are tracked (topology only) so later choices respect them.
    const Points3 &P = m.springlVertexes;
    const float minOverlap = options.minOverlap;
    // Rank of stitching (a, b) to (c, d) as a with d and b with c: the smallest vertex-to-edge distance, then the
    // weld (squared), or nothing if the pair does not stitch.
    const auto measure = [&](uint32_t e, uint32_t f) -> std::optional<std::pair<float, float>> {
        const Vec3 &a = P[e], &b = P[next[e]], &c = P[f], &d = P[next[f]];
        const Vec3 ue = b - a, uf = d - c;
        const float le = ue.norm(), lf = uf.norm();
        if (le <= 1E-12f || lf <= 1E-12f || ue.dot(uf) >= 0.0f) return std::nullopt;  // oppositely wound only
        const float gap2 = std::min({SegmentDistanceSqr(c, d, a), SegmentDistanceSqr(c, d, b), SegmentDistanceSqr(a, b, c), SegmentDistanceSqr(a, b, d)});
        const float longer = std::max(le, lf), reach = std::min(tolerance, longer);
        if (gap2 > reach * reach) return std::nullopt;
        if (std::min(ProjectedOverlap(a, b, c, d), ProjectedOverlap(c, d, a, b)) <= minOverlap * longer) return std::nullopt;
        return std::make_pair(gap2, distanceSqr(a, d) + distanceSqr(b, c));
    };
    // Every pair scores independently (in parallel); the qualifying ones are then ranked.
    const int pairCount = static_cast<int>(pairs.size());
    std::vector<std::pair<float, float>> score(pairs.size());
    std::vector<uint8_t> qualifies(pairs.size(), 0);
    SPRINGLS_OMP(omp parallel for schedule(static) if (pairCount >= kParallelMinHeavyItems))
    for (int i = 0; i < pairCount; i++) {
        if (const auto cost = measure(pairs[i].first, pairs[i].second)) {
            score[i] = *cost;
            qualifies[i] = 1;
        }
    }
    std::vector<std::pair<std::pair<float, float>, uint32_t>> ranked;  // (distance, weld), pair
    for (uint32_t i = 0; i < pairs.size(); i++) {
        if (qualifies[i]) ranked.emplace_back(score[i], i);
    }
    std::sort(ranked.begin(), ranked.end());

    // Each springl's own normal, which its snapped polygon must keep facing (no fold-over).
    std::vector<Vec3> facing(N, Vec3::Zero());
    for (size_t n = 0; n < N; n++) {
        if (included[n]) facing[n] = normalizedOrZero(FanNormal(m.springlParticles[n], m.springl(n), m.springlSize(n)));
    }
    // Whether springl n, its corners snapped to `at(corner)`, still faces its own normal: every triangle of the
    // fan about the snapped corners' centroid turns the same way as the springl.
    const auto keepsFacing = [&](uint32_t n, const auto &at) {
        const uint32_t s0 = m.springlBegin(n);
        const int K = m.springlSize(n);
        std::array<Vec3, kMaxSpringlSize> v;
        Vec3 center = Vec3::Zero();
        for (int k = 0; k < K; k++) center += (v[k] = at(s0 + k));
        center /= static_cast<float>(K);
        for (int k = 0; k < K; k++) {
            if ((v[k] - center).cross(v[(k + 1) % K] - center).dot(facing[n]) <= 0.0f) return false;
        }
        return true;
    };

    // Per included springl: its first triangle and, for fanned springls, its particle's vertex slot.
    std::vector<uint32_t> includedSpringls, firstTriangle(N + 1, 0), particleSlot(N, kNone);
    uint32_t triangleTotal = 0, particleTotal = 0;
    for (size_t n = 0; n < N; n++) {
        firstTriangle[n] = triangleTotal;
        if (!included[n]) continue;
        includedSpringls.push_back(static_cast<uint32_t>(n));
        const int K = m.springlSize(n);
        triangleTotal += (K == 3) ? 1 : (K == 4) ? 2 : static_cast<uint32_t>(K);
        if (K > 4) particleSlot[n] = particleTotal++;
    }
    firstTriangle[N] = triangleTotal;
    const int edgeTotal = static_cast<int>(edges.size());
    std::vector<uint32_t> rootOf(C, kNone), weldVertex(C, kNone), vertexRoot;
    // Builds the mesh of the welds: one vertex per weld at the mean of its corners (snapping), and the
    // triangles of every springl. Numbering is sequential (cheap); positions and triangles are filled in parallel.
    const auto buildMesh = [&](Welds &welds) {
        // find() compresses paths, so the roots are flattened first, on one thread.
        std::fill(weldVertex.begin(), weldVertex.end(), kNone);
        vertexRoot.clear();
        for (uint32_t v : edges) {
            const uint32_t r = rootOf[v] = welds.find(v);
            if (weldVertex[r] == kNone) {
                weldVertex[r] = static_cast<uint32_t>(vertexRoot.size());
                vertexRoot.push_back(r);
            }
        }
        const int W = static_cast<int>(vertexRoot.size());
        out.vertexes.resize(static_cast<size_t>(W) + particleTotal);
        out.cornerVertex.assign(C, kNone);
        out.triangles.resize(triangleTotal);
        out.triangleSpringl.resize(triangleTotal);
        SPRINGLS_OMP(omp parallel for schedule(static) if (W >= kParallelMinLightItems))
        for (int i = 0; i < W; i++) {
            const uint32_t r = vertexRoot[i];
            out.vertexes[i] = (welds.sum[r] / static_cast<double>(welds.count[r])).cast<float>();
        }
        SPRINGLS_OMP(omp parallel for schedule(static) if (edgeTotal >= kParallelMinLightItems))
        for (int i = 0; i < edgeTotal; i++) out.cornerVertex[edges[i]] = weldVertex[rootOf[edges[i]]];
        const int S = static_cast<int>(includedSpringls.size());
        SPRINGLS_OMP(omp parallel for schedule(static) if (S >= kParallelMinLightItems))
        for (int j = 0; j < S; j++) {
            const uint32_t n = includedSpringls[j];
            const uint32_t s0 = m.springlBegin(n);
            const int K = m.springlSize(n);
            const uint32_t *vertex = out.cornerVertex.data() + s0;
            const uint32_t center = (particleSlot[n] == kNone) ? kNone : static_cast<uint32_t>(W) + particleSlot[n];
            uint32_t t = firstTriangle[n];
            const auto push = [&](uint32_t a, uint32_t b, uint32_t c) {
                const auto mesh = [&](uint32_t i) { return i == kNone ? center : vertex[i - s0]; };
                out.triangles[t] = {mesh(a), mesh(b), mesh(c)};
                out.triangleSpringl[t] = n;
                t++;
            };
            if (K == 3) {
                push(s0, s0 + 1, s0 + 2);
            } else if (K == 4) {
                // Split along the shorter diagonal.
                const Points3 &V = out.vertexes;
                if (distanceSqr(V[vertex[0]], V[vertex[2]]) <= distanceSqr(V[vertex[1]], V[vertex[3]])) {
                    push(s0, s0 + 1, s0 + 2);
                    push(s0, s0 + 2, s0 + 3);
                } else {
                    push(s0 + 1, s0 + 2, s0 + 3);
                    push(s0 + 1, s0 + 3, s0);
                }
            } else {
                // Dual cells need not be convex: fan from the particle.
                out.vertexes[center] = m.springlParticles[n];
                for (int k = 0; k < K; k++) push(kNone, s0 + k, s0 + (k + 1) % K);
            }
        }
    };

    // Regions: springls joined by the current stitches (out.edgePartner); regionRoot[n] is the smallest springl of n's.
    std::vector<uint32_t> regionRoot(N);
    const auto findRegions = [&]() {
        for (size_t n = 0; n < N; n++) regionRoot[n] = static_cast<uint32_t>(n);
        const auto root = [&](uint32_t n) {
            while (regionRoot[n] != n) n = regionRoot[n] = regionRoot[regionRoot[n]];
            return n;
        };
        for (uint32_t e : edges) {
            if (out.edgePartner[e] < 0) continue;
            const uint32_t r = root(m.vertexSpringl[e]), s = root(m.vertexSpringl[static_cast<uint32_t>(out.edgePartner[e])]);
            if (r != s) regionRoot[std::max(r, s)] = std::min(r, s);
        }
        for (size_t n = 0; n < N; n++) regionRoot[n] = root(static_cast<uint32_t>(n));
    };

    // Selection, snapping and the check, in rounds: stitches whose snapped mesh folds over or overlaps within its
    // own region, or breaks the topology, are banned, and the pairs are chosen again without them.
    const float foldCos = std::cos(options.foldDegrees * kPi / 180.0f);
    std::vector<uint8_t> banned(pairs.size(), 0);
    std::vector<uint8_t> noDedupe(N, 0), deduped(N, 0);  // springls kept out of / merged by de-duplication
    std::vector<uint32_t> pairOfEdge(C, kNone);
    for (int round = 0;; round++) {
        out.rounds = round + 1;
        out.edgePartner.assign(C, -1);
        out.stitchedPairs = 0;
        out.duplicatesMerged = 0;
        std::fill(pairOfEdge.begin(), pairOfEdge.end(), kNone);
        std::fill(deduped.begin(), deduped.end(), 0);
        Welds welds(m);
        std::vector<uint32_t> chosen;
        for (const auto &[cost, i] : ranked) {
            if (banned[i]) continue;
            const auto [e, f] = pairs[i];
            if (out.edgePartner[e] >= 0 || out.edgePartner[f] >= 0) continue;
            const uint32_t ra = welds.find(e), rb = welds.find(next[e]), rc = welds.find(f), rd = welds.find(next[f]);
            // No collapsed edge, and no weld gathering two corners of one springl.
            if (ra == rb || rc == rd || ra == rc || rb == rd) continue;
            if ((ra != rd && welds.share(ra, rd)) || (rb != rc && welds.share(rb, rc))) continue;
            // No springl at either weld folding over once the welds snap (positions predicted, nothing moves yet).
            const Vec3 ad = ((welds.sum[ra] + (ra != rd ? welds.sum[rd] : Vec3d::Zero())) / (welds.count[ra] + (ra != rd ? welds.count[rd] : 0u))).cast<float>();
            const Vec3 bc = ((welds.sum[rb] + (rb != rc ? welds.sum[rc] : Vec3d::Zero())) / (welds.count[rb] + (rb != rc ? welds.count[rc] : 0u))).cast<float>();
            const auto at = [&](uint32_t corner) {
                const uint32_t r = welds.find(corner);
                return (r == ra || r == rd) ? ad : (r == rb || r == rc) ? bc : welds.position(corner);
            };
            bool folds = false;
            if (options.avoidFoldsAndOverlaps) {
                for (uint32_t r : {ra, rb, rc, rd}) {
                    for (uint32_t n : welds.springls[r]) folds = folds || !keepsFacing(n, at);
                }
            }
            if (folds) {
                out.foldsAvoided++;
                continue;
            }
            welds.unite(ra, rd);
            welds.unite(rb, rc);
            out.edgePartner[e] = static_cast<int>(f);
            out.edgePartner[f] = static_cast<int>(e);
            pairOfEdge[e] = pairOfEdge[f] = i;
            out.stitchedPairs++;
            chosen.push_back(i);
        }
        // De-duplicate: welds that snap to the same point (and share no springl) become one vertex.
        {
            std::vector<std::pair<std::array<int64_t, 4>, uint32_t>> keyed;  // (group, quantized position), root
            for (uint32_t v : edges) {
                if (welds.find(v) != v) continue;  // one entry per weld (its root is one of its corners)
                const Vec3 p = welds.position(v) / kDuplicateDistance;
                keyed.push_back({{group(m.vertexSpringl[v]), std::llround(p.x()), std::llround(p.y()), std::llround(p.z())}, v});
            }
            std::sort(keyed.begin(), keyed.end());
            for (size_t j = 1; j < keyed.size(); j++) {
                if (keyed[j].first != keyed[j - 1].first) continue;
                const uint32_t r = welds.find(keyed[j - 1].second), s = welds.find(keyed[j].second);
                if (r == s || welds.share(r, s)) continue;
                const auto excluded = [&](uint32_t w) {
                    return std::any_of(welds.springls[w].begin(), welds.springls[w].end(), [&](uint32_t n) { return noDedupe[n] != 0; });
                };
                if (options.avoidFoldsAndOverlaps && (excluded(r) || excluded(s))) continue;
                for (uint32_t w : {r, s}) {
                    for (uint32_t n : welds.springls[w]) deduped[n] = 1;
                }
                welds.unite(r, s);
                out.duplicatesMerged++;
            }
        }
        // 4. Snap every weld to the mean of the springl vertexes it gathers.
        buildMesh(welds);
        if (!options.avoidFoldsAndOverlaps) break;

        // Check the snapped mesh. Every fold-over or overlap within a region, and every topology break, implicates
        // the springls of its triangles: their stitches are banned (and their welds left out of de-duplication),
        // and the round runs again. Separate regions may cover each other. Bans only grow, so the rounds end; with
        // every stitch banned the springls are as they were.
        findRegions();
        size_t newlyBanned = 0;
        const auto implicate = [&](uint32_t n) {
            for (uint32_t e = m.springlBegin(n); e < m.springlStart[n + 1]; e++) {
                if (pairOfEdge[e] != kNone && !banned[pairOfEdge[e]]) {
                    banned[pairOfEdge[e]] = 1;
                    newlyBanned++;
                }
            }
        };
        const int T = static_cast<int>(out.triangles.size());
        const int V = static_cast<int>(out.vertexes.size());
        // The chosen stitches at each mesh vertex: the pairs whose welds snapped to it.
        std::vector<std::vector<uint32_t>> vertexPairs(options.ban == StickyBan::Weakest ? V : 0);
        if (options.ban == StickyBan::Weakest) {
            for (uint32_t i : chosen) {
                const uint32_t e = pairs[i].first;
                vertexPairs[out.cornerVertex[e]].push_back(i);
                vertexPairs[out.cornerVertex[next[e]]].push_back(i);
            }
        }
        // One problem (a fold-over, overlap or topology break) among `triangles`: bans stitches by options.ban, and
        // leaves the welds of de-duplicated springls among them out of de-duplication.
        std::vector<uint32_t> blamed;
        const auto blame = [&](const auto &triangles) {
            for (uint32_t t : triangles) {
                const uint32_t n = out.triangleSpringl[t];
                if (deduped[n] && !noDedupe[n]) {
                    noDedupe[n] = 1;
                    newlyBanned++;
                }
            }
            if (options.ban == StickyBan::Weakest) {
                // The weakest stitch (widest gap, then largest weld) that snapped one of the triangles' corners.
                blamed.clear();
                for (uint32_t t : triangles) {
                    for (uint32_t v : out.triangles[t]) {
                        for (uint32_t i : vertexPairs[v]) {
                            if (!banned[i]) blamed.push_back(i);
                        }
                    }
                }
                if (!blamed.empty()) {
                    const uint32_t worst = *std::max_element(blamed.begin(), blamed.end(), [&](uint32_t x, uint32_t y) { return std::tie(score[x], x) < std::tie(score[y], y); });
                    banned[worst] = 1;
                    newlyBanned++;
                    return;
                }
            }
            for (uint32_t t : triangles) implicate(out.triangleSpringl[t]);
        };
        // Triangles: normals, and whether each is turned against its springl (a fold-over).
        std::vector<Vec3> triangleNormal(T);
        std::vector<uint8_t> flipped(T, 0);
        SPRINGLS_OMP(omp parallel for schedule(static) if (T >= kParallelMinLightItems))
        for (int t = 0; t < T; t++) {
            const auto &tri = out.triangles[t];
            triangleNormal[t] = normalizedOrZero((out.vertexes[tri[1]] - out.vertexes[tri[0]]).cross(out.vertexes[tri[2]] - out.vertexes[tri[0]]));
            flipped[t] = triangleNormal[t].dot(facing[out.triangleSpringl[t]]) <= 0.0f ? 1 : 0;
        }
        for (int t = 0; t < T; t++) {
            if (!flipped[t]) continue;
            out.foldsAvoided++;
            blame(std::array<uint32_t, 1>{static_cast<uint32_t>(t)});
        }
        // The triangles about each vertex (counting sort: vertex -> its triangles).
        std::vector<uint32_t> aroundStart(static_cast<size_t>(V) + 1, 0), around(3 * static_cast<size_t>(T));
        for (const auto &tri : out.triangles) {
            for (uint32_t v : tri) aroundStart[v + 1]++;
        }
        for (int v = 0; v < V; v++) aroundStart[v + 1] += aroundStart[v];
        {
            std::vector<uint32_t> fill(aroundStart.begin(), aroundStart.end() - 1);
            for (int t = 0; t < T; t++) {
                for (uint32_t v : out.triangles[t]) around[fill[v]++] = static_cast<uint32_t>(t);
            }
        }
        // Checks vertex v: its edges to higher vertexes (each edge once) carry at most two triangles, wound
        // oppositely, turning no more than foldDegrees; and its triangles form one fan, or the weld pinches
        // separate pieces of surface together. Reports each problem through the callbacks; returns their count.
        const auto checkVertex = [&](uint32_t v, const auto &badEdge, const auto &foldEdge, const auto &pinched) {
            const uint32_t begin = aroundStart[v], end = aroundStart[v + 1];
            const uint32_t F = end - begin;
            int problems = 0;
            // Half-edges at v: (other vertex, triangle, forward = runs from the lower vertex to the higher).
            std::vector<std::tuple<uint32_t, uint32_t, bool>> spokes;
            spokes.reserve(2 * F);
            for (uint32_t q = begin; q < end; q++) {
                const uint32_t t = around[q];
                for (int k = 0; k < 3; k++) {
                    const uint32_t a = out.triangles[t][k], b = out.triangles[t][(k + 1) % 3];
                    if (a == v) spokes.emplace_back(b, t, a < b);
                    if (b == v) spokes.emplace_back(a, t, a < b);
                }
            }
            std::sort(spokes.begin(), spokes.end());
            // Fan: triangles joined through a shared spoke.
            std::vector<uint32_t> fan(F);
            for (uint32_t q = 0; q < F; q++) fan[q] = q;
            const auto slot = [&](uint32_t t) { return static_cast<uint32_t>(std::find(around.begin() + begin, around.begin() + end, t) - (around.begin() + begin)); };
            const auto find = [&](uint32_t q) {
                while (fan[q] != q) q = fan[q] = fan[fan[q]];
                return q;
            };
            size_t pieces = F;
            for (size_t j = 0; j < spokes.size();) {
                size_t k = j;
                while (k < spokes.size() && std::get<0>(spokes[k]) == std::get<0>(spokes[j])) k++;
                for (size_t q = j + 1; q < k; q++) {
                    const uint32_t x = find(slot(std::get<1>(spokes[q]))), y = find(slot(std::get<1>(spokes[j])));
                    if (x != y) {
                        fan[x] = y;
                        pieces--;
                    }
                }
                if (std::get<0>(spokes[j]) > v) {  // the edge (v, w), checked from its lower vertex
                    if (k - j > 2 || (k - j == 2 && std::get<2>(spokes[j]) == std::get<2>(spokes[j + 1]))) {
                        problems++;
                        badEdge(spokes.begin() + j, spokes.begin() + k);
                    } else if (k - j == 2 && triangleNormal[std::get<1>(spokes[j])].dot(triangleNormal[std::get<1>(spokes[j + 1])]) < foldCos) {
                        problems++;
                        foldEdge(std::get<1>(spokes[j]), std::get<1>(spokes[j + 1]));
                    }
                }
                j = k;
            }
            if (F > 1 && pieces > 1) {
                problems++;
                pinched(begin, end);
            }
            return problems;
        };
        std::vector<uint8_t> troubled(V, 0);
        {
            const auto none2 = [](auto, auto) {};
            SPRINGLS_OMP(omp parallel for schedule(dynamic, 1024) if (V >= kParallelMinLightItems))
            for (int v = 0; v < V; v++) troubled[v] = checkVertex(static_cast<uint32_t>(v), none2, none2, none2) > 0 ? 1 : 0;
        }
        for (int v = 0; v < V; v++) {
            if (!troubled[v]) continue;
            checkVertex(
                static_cast<uint32_t>(v),
                [&](auto first, auto last) {
                    out.topologyAvoided++;
                    std::vector<uint32_t> triangles;
                    for (auto it = first; it != last; ++it) triangles.push_back(std::get<1>(*it));
                    blame(triangles);
                },
                [&](uint32_t t0, uint32_t t1) {
                    // Only a region folding over on itself (separate regions meet only through de-duplicated welds).
                    if (regionRoot[out.triangleSpringl[t0]] != regionRoot[out.triangleSpringl[t1]]) return;
                    out.foldsAvoided++;
                    blame(std::array<uint32_t, 2>{t0, t1});
                },
                [&](uint32_t begin, uint32_t end) {
                    out.topologyAvoided++;
                    blame(std::vector<uint32_t>(around.begin() + begin, around.begin() + end));
                });
        }
        // A region overlaps itself where two of its triangles (sharing no vertex) intersect once snapped, whether or
        // not their springls did. Triangles of separate regions (or constellations) may intersect.
        TriangleSurface snapped;
        snapped.vertexes = out.vertexes;
        snapped.triangles = out.triangles;
        const std::vector<std::pair<uint32_t, uint32_t>> intersecting = FindIntersectingPairs(snapped);
        // Triangles that only touch where a corner of one coincides with a corner of the other (springls snapped
        // together but not welded there) do not overlap, as triangles sharing a vertex do not.
        const auto touchOnly = [&](uint32_t t, uint32_t u) {
            for (uint32_t a : out.triangles[t]) {
                for (uint32_t b : out.triangles[u]) {
                    if (distanceSqr(out.vertexes[a], out.vertexes[b]) <= kDuplicateDistance * kDuplicateDistance) return true;
                }
            }
            return false;
        };
        for (const auto &[t, u] : intersecting) {
            const uint32_t A = out.triangleSpringl[t], B = out.triangleSpringl[u];
            if (regionRoot[A] != regionRoot[B] || touchOnly(t, u)) continue;
            out.overlapsAvoided++;
            blame(std::array<uint32_t, 2>{t, u});
        }
        if (newlyBanned == 0) break;
    }

    // Regions: springls joined by stitches; closed when no edge in them is open.
    findRegions();

    // 7. Snapping without welding: each open edge at a mesh vertex pairs with the nearest open edge of another
    //    springl facing it, giving the average of the two edges' lines (no overlap needed, so T-junctions and short
    //    overlaps close too; the other edge's ends move onto the same line from their side). A vertex moves onto its
    //    line, or at a corner to where its lines cross; open vertexes still close together then gather at their
    //    mean. Nothing is merged, so regions and open edges stay as they are; overlaps are allowed, fold-overs are not.
    // Step 7 runs snapPasses times, each pass reaching snapReachGrowth times further than the one before, so gaps the
    // first pass leaves just out of reach close in the next. A vertex moves in one pass at most: once it has snapped
    // (or been cut back for folding), later passes leave it where it is, so no vertex creeps closer to a fold-over.
    std::vector<uint8_t> settled;
    for (int pass = 0; pass < std::max(1, options.snapPasses) && options.snapOpenEdges; pass++) {
        const float grow = std::pow(std::max(1.0f, options.snapReachGrowth), static_cast<float>(pass));
        const int V = static_cast<int>(out.vertexes.size());
        const Points3 welded = out.vertexes;  // positions before snapping, to scale back or undo a snap
        settled.resize(V, 0);
        std::vector<uint32_t> open;
        for (uint32_t e : edges) {
            if (out.edgePartner[e] < 0) open.push_back(e);
        }
        // The open edges at each mesh vertex, and the springl corners' mesh positions (for the hash).
        std::vector<std::vector<uint32_t>> openAt(V);
        Points3 cornerAt(C, Vec3::Zero());
        for (uint32_t e : edges) cornerAt[e] = out.vertexes[out.cornerVertex[e]];
        for (uint32_t e : open) {
            openAt[out.cornerVertex[e]].push_back(e);
            openAt[out.cornerVertex[next[e]]].push_back(e);
        }
        const float cell = std::max({tolerance, static_cast<float>(lengthSum / static_cast<double>(edges.size())), 1E-3f});
        const EdgeHash openHash(cornerAt, open, next, cell);
        std::vector<Vec3> shift(V, Vec3::Zero());  // each vertex's move from its welded position
        std::vector<float> scale(V, 0.0f);         // fraction of the move applied: 1, then halved while it folds, then 0
        // a. Lines. Each open edge e at a vertex finds its partner: the nearest open edge f running against it, with the
        //    vertex alongside it, of a springl the vertex is no corner of, in the same constellation and facing the
        //    same way, within the reach
        //    (the smaller of the tolerance and the vertex's longest open edge). The pair gives an average line: the
        //    mean of their directions (f reversed) through the mean of their midpoints.
        constexpr float kAlongSlack = 0.25f;
        struct Line {
            Vec3 origin, direction;
            float distanceSqr;  // from the vertex to f
        };
        const auto findLines = [&](uint32_t v, float reach, std::vector<Line> &lines) {
            const Vec3 &p = welded[v];
            for (uint32_t e : openAt[v]) {
                const uint32_t n = m.vertexSpringl[e];
                const Vec3 ue = normalizedOrZero(Vec3(cornerAt[next[e]] - cornerAt[e]));
                float bestD2 = std::numeric_limits<float>::infinity();
                uint32_t bestF = kNone;
                openHash.query(p, reach, [&](uint32_t f) {
                    const uint32_t t = m.vertexSpringl[f];
                    if (group(n) != group(t) || facing[n].dot(facing[t]) <= 0.0f) return;
                    const Vec3 uf = normalizedOrZero(Vec3(cornerAt[next[f]] - cornerAt[f]));
                    if (uf.dot(ue) >= 0.0f) return;
                    // Alongside f: the vertex's foot on f's line lands within f, extended by a quarter of its length at
                    // either end (so a vertex never pairs with an edge it is only near past an end, as the outer
                    // sides of two neighbors of its springl are).
                    const float lengthF = distance(cornerAt[f], cornerAt[next[f]]);
                    const float along = (p - cornerAt[f]).dot(uf);
                    if (along < -kAlongSlack * lengthF || along > (1.0f + kAlongSlack) * lengthF) return;
                    for (uint32_t k = m.springlBegin(t); k < m.springlStart[t + 1]; k++) {
                        if (out.cornerVertex[k] == v) return;
                    }
                    const float d2 = SegmentDistanceSqr(cornerAt[f], cornerAt[next[f]], p);
                    if (d2 > reach * reach) return;
                    if (d2 < bestD2 || (d2 == bestD2 && f < bestF)) {
                        bestD2 = d2;
                        bestF = f;
                    }
                });
                if (bestF == kNone) continue;
                const Vec3 &a = cornerAt[e], &b = cornerAt[next[e]], &c = cornerAt[bestF], &d = cornerAt[next[bestF]];
                const Vec3 direction = normalizedOrZero(Vec3(normalizedOrZero(Vec3(b - a)) - normalizedOrZero(Vec3(d - c))));
                if (direction.squaredNorm() > 0.0f) lines.push_back({0.25f * (a + b + c + d), direction, bestD2});
            }
        };
        // b. Where each vertex goes: onto its one line, perpendicularly; or, at a corner with two or more lines, to the
        //    point nearest all of them (least squares: where two cross). A corner falls back to its nearest line when
        //    the lines run nearly parallel or cross out of reach.
        std::vector<Vec3> placed = welded;   // after the lines (step c clusters from here)
        std::vector<float> reachOf(V, 0.0f);
        std::vector<uint8_t> onLines(V, 0);  // 1: one line, 2: a corner
        SPRINGLS_OMP(omp parallel for schedule(dynamic, 256) if (V >= kParallelMinLightItems))
        for (int v = 0; v < V; v++) {
            if (openAt[v].empty() || settled[v]) continue;
            const Vec3 &p = welded[v];
            float longest = 0.0f;
            for (uint32_t e : openAt[v]) longest = std::max(longest, distance(cornerAt[e], cornerAt[next[e]]));
            const float reach = reachOf[v] = grow * std::min(tolerance, longest);
            std::vector<Line> lines;
            findLines(static_cast<uint32_t>(v), reach, lines);
            if (lines.empty()) continue;
            const auto project = [&](const Line &l) { return Vec3(l.origin + (p - l.origin).dot(l.direction) * l.direction); };
            const Line &nearest = *std::min_element(lines.begin(), lines.end(), [](const Line &x, const Line &y) { return x.distanceSqr < y.distanceSqr; });
            Vec3 target = project(nearest);
            uint8_t kind = 1;
            if (lines.size() >= 2) {
                // Minimize the summed squared distance to the lines: sum (I - d d^T) (x - o) = 0, solved by cofactors,
                // with a light pull toward the vertex so the system stays solvable.
                constexpr float kPull = 1E-3f;
                Eigen::Matrix3f A = kPull * Eigen::Matrix3f::Identity();
                Vec3 rhs = kPull * p;
                float maxCos = 0.0f;
                for (const Line &l : lines) {
                    const Eigen::Matrix3f P = Eigen::Matrix3f::Identity() - l.direction * l.direction.transpose();
                    A += P;
                    rhs += P * l.origin;
                    for (const Line &k : lines) {
                        if (&k != &l) maxCos = std::max(maxCos, std::abs(k.direction.dot(l.direction)));
                    }
                }
                const Vec3 c0 = A.col(0), c1 = A.col(1), c2 = A.col(2);
                const float det = c0.dot(c1.cross(c2));
                constexpr float kParallelCos = 0.95f;  // lines within about 18 degrees: no crossing to speak of
                if (maxCos < kParallelCos && std::abs(det) > 1E-8f) {
                    const Vec3 crossing = Vec3(c1.cross(c2).dot(rhs), c2.cross(c0).dot(rhs), c0.cross(c1).dot(rhs)) / det;
                    if (distanceSqr(crossing, p) <= reach * reach) {
                        target = crossing;
                        kind = 2;
                    }
                }
            }
            if (distanceSqr(target, p) > reach * reach) continue;
            placed[v] = target;
            onLines[v] = kind;
        }
        // c. Clusters: open-edge vertexes of different springls still within half the shorter of their open edges (at
        //    most the reach) of each other, facing the same way, gather at their mean, nearest pairs first. No cluster
        //    holds two corners of one springl.
        std::vector<std::vector<uint32_t>> springlsAt(V);
        for (uint32_t k : edges) {
            auto &list = springlsAt[out.cornerVertex[k]];
            if (std::find(list.begin(), list.end(), m.vertexSpringl[k]) == list.end()) list.push_back(m.vertexSpringl[k]);
        }
        std::vector<float> clusterRadius(V, 0.0f);
        for (int v = 0; v < V; v++) {
            if (openAt[v].empty() || settled[v]) continue;
            float shortest = std::numeric_limits<float>::infinity();
            for (uint32_t e : openAt[v]) shortest = std::min(shortest, distance(cornerAt[e], cornerAt[next[e]]));
            clusterRadius[v] = std::min(reachOf[v], 0.5f * shortest);
        }
        std::vector<std::vector<std::pair<float, uint32_t>>> near(V);  // (distance squared, other vertex > v)
        SPRINGLS_OMP(omp parallel for schedule(dynamic, 256) if (V >= kParallelMinLightItems))
        for (int v = 0; v < V; v++) {
            if (clusterRadius[v] <= 0.0f) continue;
            const uint32_t sv = m.vertexSpringl[openAt[v][0]];
            openHash.query(welded[v], clusterRadius[v] + grow * tolerance, [&](uint32_t f) {
                for (const uint32_t w : {out.cornerVertex[f], out.cornerVertex[next[f]]}) {
                    if (w <= static_cast<uint32_t>(v) || clusterRadius[w] <= 0.0f) continue;
                    const uint32_t sw = m.vertexSpringl[openAt[w][0]];
                    if (group(sv) != group(sw) || facing[sv].dot(facing[sw]) <= 0.0f) continue;
                    const float r = std::min(clusterRadius[v], clusterRadius[w]);
                    const float d2 = distanceSqr(placed[v], placed[w]);
                    if (d2 > r * r) continue;
                    auto &list = near[v];
                    if (std::find_if(list.begin(), list.end(), [&](const auto &x) { return x.second == w; }) == list.end()) list.emplace_back(d2, w);
                }
            });
        }
        std::vector<std::tuple<float, uint32_t, uint32_t>> closePairs;
        for (int v = 0; v < V; v++) {
            for (const auto &[d2, w] : near[v]) closePairs.emplace_back(d2, static_cast<uint32_t>(v), w);
        }
        std::sort(closePairs.begin(), closePairs.end());
        std::vector<uint32_t> cluster(V);
        for (int v = 0; v < V; v++) cluster[v] = static_cast<uint32_t>(v);
        const auto rootOfCluster = [&](uint32_t v) {
            while (cluster[v] != v) v = cluster[v] = cluster[cluster[v]];
            return v;
        };
        for (const auto &[d2, v, w] : closePairs) {
            const uint32_t r = rootOfCluster(v), q = rootOfCluster(w);
            if (r == q) continue;
            bool shares = false;
            for (uint32_t x : springlsAt[r]) shares = shares || std::find(springlsAt[q].begin(), springlsAt[q].end(), x) != springlsAt[q].end();
            if (shares) continue;
            cluster[q] = r;
            springlsAt[r].insert(springlsAt[r].end(), springlsAt[q].begin(), springlsAt[q].end());
            springlsAt[q].clear();
        }
        std::vector<Vec3> clusterSum(V, Vec3::Zero());
        std::vector<uint32_t> clusterSize(V, 0);
        for (int v = 0; v < V; v++) {
            if (openAt[v].empty()) continue;
            const uint32_t r = rootOfCluster(static_cast<uint32_t>(v));
            clusterSum[r] += placed[v];
            clusterSize[r]++;
        }
        for (int v = 0; v < V; v++) {
            if (openAt[v].empty()) continue;
            const uint32_t r = rootOfCluster(static_cast<uint32_t>(v));
            if (clusterSize[r] < 2) continue;
            placed[v] = clusterSum[r] / static_cast<float>(clusterSize[r]);
            out.clusteredVertexes++;
        }
        for (int v = 0; v < V; v++) {
            if (onLines[v] == 2) out.cornersSnapped++;
            if (placed[v] == welded[v]) continue;
            shift[v] = placed[v] - welded[v];
            scale[v] = 1.0f;
            out.vertexes[v] = placed[v];
        }
        // Fold-overs: a triangle turned against its springl, or two triangles of one region turning more than
        // foldDegrees across their edge, halves the snaps of its vertexes (to a quarter, then none); repeated until
        // nothing folds.
        const int T = static_cast<int>(out.triangles.size());
        std::vector<std::pair<uint64_t, uint32_t>> triangleEdges;  // (edge key, triangle), sorted
        triangleEdges.reserve(3 * static_cast<size_t>(T));
        for (int t = 0; t < T; t++) {
            const auto &tri = out.triangles[t];
            for (int k = 0; k < 3; k++) {
                const uint32_t u = tri[k], w = tri[(k + 1) % 3];
                triangleEdges.emplace_back((static_cast<uint64_t>(std::min(u, w)) << 32) | std::max(u, w), static_cast<uint32_t>(t));
            }
        }
        std::sort(triangleEdges.begin(), triangleEdges.end());
        const auto normalOf = [&](uint32_t t) {
            const auto &tri = out.triangles[t];
            return normalizedOrZero((out.vertexes[tri[1]] - out.vertexes[tri[0]]).cross(out.vertexes[tri[2]] - out.vertexes[tri[0]]));
        };
        const auto touchesMoved = [&](uint32_t t) { return scale[out.triangles[t][0]] > 0.0f || scale[out.triangles[t][1]] > 0.0f || scale[out.triangles[t][2]] > 0.0f; };
        std::vector<uint8_t> bad(T), backedOff(V);
        for (bool changed = true; changed;) {
            changed = false;
            std::fill(bad.begin(), bad.end(), 0);
            std::fill(backedOff.begin(), backedOff.end(), 0);
            SPRINGLS_OMP(omp parallel for schedule(static) if (T >= kParallelMinLightItems))
            for (int t = 0; t < T; t++) {
                if (touchesMoved(static_cast<uint32_t>(t)) && normalOf(static_cast<uint32_t>(t)).dot(facing[out.triangleSpringl[t]]) <= 0.0f) bad[t] = 1;
            }
            for (size_t i = 0; i < triangleEdges.size();) {
                size_t j = i + 1;
                while (j < triangleEdges.size() && triangleEdges[j].first == triangleEdges[i].first) j++;
                if (j - i == 2) {
                    const uint32_t t0 = triangleEdges[i].second, t1 = triangleEdges[i + 1].second;
                    if ((touchesMoved(t0) || touchesMoved(t1)) && regionRoot[out.triangleSpringl[t0]] == regionRoot[out.triangleSpringl[t1]] &&
                        normalOf(t0).dot(normalOf(t1)) < foldCos) {
                        bad[t0] = bad[t1] = 1;
                    }
                }
                i = j;
            }
            for (int t = 0; t < T; t++) {
                if (!bad[t]) continue;
                for (uint32_t v : out.triangles[t]) {
                    if (scale[v] <= 0.0f || backedOff[v]) continue;  // each vertex backs off once per pass
                    backedOff[v] = 1;
                    scale[v] = scale[v] > 0.3f ? 0.5f * scale[v] : 0.0f;
                    out.vertexes[v] = welded[v] + scale[v] * shift[v];
                    changed = true;
                }
            }
        }
        for (int v = 0; v < V; v++) {
            if (shift[v] != Vec3::Zero()) settled[v] = 1;
            if (scale[v] >= 1.0f) {
                out.snappedVertexes++;
            } else if (scale[v] > 0.0f) {
                out.snapsShortened++;
            } else if (shift[v] != Vec3::Zero()) {
                out.snapsUndone++;
            }
        }
    }
    std::vector<int> regionIndex(N, -1);
    for (size_t n = 0; n < N; n++) {
        if (!included[n]) continue;
        const uint32_t r = regionRoot[n];
        if (regionIndex[r] < 0) {
            regionIndex[r] = static_cast<int>(out.regionClosed.size());
            out.regionClosed.push_back(true);
        }
        out.springlRegion[n] = regionIndex[r];
    }
    for (uint32_t e : edges) {
        if (out.edgePartner[e] < 0) out.regionClosed[out.springlRegion[m.vertexSpringl[e]]] = false;
    }

    for (uint32_t e : edges) {
        if (out.edgePartner[e] < 0) out.openEdges.push_back({out.cornerVertex[e], out.cornerVertex[next[e]]});
    }
    if (options.zipperOpenEdges && !out.triangles.empty()) {
        std::vector<int> groupOf(N);
        for (size_t n = 0; n < N; n++) groupOf[n] = group(static_cast<uint32_t>(n));
        ZipperOpenEdges(out, facing, groupOf, tolerance, foldCos);
    }
    return out;
}

bool WriteStickyPly(std::ostream &out, const StickySpringls &s, std::string &error)
{
    const auto scalar = [](const char *name, PlyType type) {
        PlyProperty p;
        p.name = name;
        p.type = type;
        return p;
    };
    PlyTable table;
    table.comments = {"sticky springls", "edges " + std::to_string(s.edgeCount) + ", stitched pairs " + std::to_string(s.stitchedPairs) + ", open edges " +
                                             std::to_string(s.openEdges.size()) + ", regions " + std::to_string(s.regionClosed.size()) + ", watertight " +
                                             std::to_string(s.closedRegions()) + ", snapped vertexes " + std::to_string(s.snappedVertexes)};
    PlyElement &vertex = table.elements.emplace_back();
    vertex.name = "vertex";
    vertex.count = s.vertexes.size();
    vertex.properties = {scalar("x", PlyType::Float32), scalar("y", PlyType::Float32), scalar("z", PlyType::Float32)};
    for (const Vec3 &p : s.vertexes) {
        for (int k = 0; k < 3; k++) vertex.properties[k].values.push_back(p[k]);
    }
    PlyElement &face = table.elements.emplace_back();
    face.name = "face";
    face.count = s.triangles.size();
    PlyProperty indices = scalar("vertex_indices", PlyType::UInt32);
    indices.isList = true;
    face.properties = {indices, scalar("springl", PlyType::UInt32), scalar("region", PlyType::Int32), scalar("closed", PlyType::UInt8)};
    for (size_t f = 0; f < s.triangles.size(); f++) {
        for (uint32_t v : s.triangles[f]) face.properties[0].values.push_back(v);
        face.properties[0].listStart.push_back(static_cast<uint32_t>(face.properties[0].values.size()));
        const uint32_t n = s.triangleSpringl[f];
        const int region = s.springlRegion[n];
        face.properties[1].values.push_back(n);
        face.properties[2].values.push_back(region);
        face.properties[3].values.push_back(region >= 0 && s.regionClosed[region] ? 1.0 : 0.0);
    }
    PlyElement &open = table.elements.emplace_back();
    open.name = "open_edge";
    open.count = s.openEdges.size();
    open.properties = {scalar("vertex1", PlyType::UInt32), scalar("vertex2", PlyType::UInt32)};
    for (const auto &e : s.openEdges) {
        open.properties[0].values.push_back(e[0]);
        open.properties[1].values.push_back(e[1]);
    }
    return WritePly(out, table, error);
}
}  // namespace springls
