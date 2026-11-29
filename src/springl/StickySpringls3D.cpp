#include "StickySpringls3D.hpp"

#include <core/Common.hpp>
#include <io/Ply.hpp>
#include <lod/MeshCheck3D.hpp>
#include <spatial/SpringlHashGrid3D.hpp>

#include <algorithm>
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
}  // namespace

StickySpringls StitchSpringls(const Manifold3D &m, const StickyOptions &options, const SpringlHashGrid3D *grid)
{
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
        for (const auto &[t, u] : intersecting) {
            const uint32_t A = out.triangleSpringl[t], B = out.triangleSpringl[u];
            if (regionRoot[A] != regionRoot[B]) continue;
            out.overlapsAvoided++;
            blame(std::array<uint32_t, 2>{t, u});
        }
        if (newlyBanned == 0) break;
    }

    // Regions: springls joined by stitches; closed when no edge in them is open.
    findRegions();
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
                                             std::to_string(s.closedRegions())};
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
