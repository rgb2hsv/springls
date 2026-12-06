#include "IsoCoverage3D.hpp"

#include <core/Common.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace springls
{
namespace
{
// Whether the line p + s n, |s| <= reach, crosses triangle (a, b, c) facing along n. The triangle counts as slightly
// larger than it is, so points on the edge between two triangles are not missed by both.
bool Covers(const Vec3 &p, const Vec3 &n, float reach, const Vec3 &a, const Vec3 &b, const Vec3 &c)
{
    constexpr float kSlack = 1E-3f;
    const Vec3 e1 = b - a, e2 = c - a, q = n.cross(e2);
    const float det = e1.dot(q);  // = -n . (e1 x e2): negative when the triangle faces along n
    if (det > -1E-9f) return false;
    const Vec3 t = p - a;
    const float u = t.dot(q) / det;
    if (u < -kSlack || u > 1.0f + kSlack) return false;
    const Vec3 r = t.cross(e1);
    const float v = n.dot(r) / det;
    if (v < -kSlack || u + v > 1.0f + kSlack) return false;
    return std::abs(e2.dot(r) / det) <= reach;
}
Vec3i CellOf(const Vec3 &p, float cell)
{
    return Vec3i(static_cast<int>(std::floor(p.x() / cell)), static_cast<int>(std::floor(p.y() / cell)), static_cast<int>(std::floor(p.z() / cell)));
}
int64_t CellKey(int x, int y, int z)
{
    constexpr int64_t kOffset = 1 << 20;
    return ((x + kOffset) << 42) | ((y + kOffset) << 21) | (z + kOffset);
}
// Calls fn(key) for every cell the box [lo, hi] touches.
template <class Fn>
void ForCells(const Vec3 &lo, const Vec3 &hi, float cell, Fn &&fn)
{
    const Vec3i a = CellOf(lo, cell), b = CellOf(hi, cell);
    for (int z = a.z(); z <= b.z(); z++)
        for (int y = a.y(); y <= b.y(); y++)
            for (int x = a.x(); x <= b.x(); x++) fn(CellKey(x, y, z));
}
}  // namespace

IsoCoverage3D::IsoCoverage3D(const SurfaceMesh3D &iso, float spacing, float reach)
    : mReach(reach), mVertexes(iso.vertexes), mCell(std::max(reach, 0.5f))
{
    const int K = iso.elementSize();
    for (size_t f = 0; f < iso.faceCount(); f++) {
        const uint32_t *face = iso.face(f);
        for (int k = 1; k + 1 < K; k++) mTriangles.push_back({face[0], face[k], face[k + 1]});
    }
    for (uint32_t t = 0; t < mTriangles.size(); t++) {
        const Vec3 &a = mVertexes[mTriangles[t][0]], &b = mVertexes[mTriangles[t][1]], &c = mVertexes[mTriangles[t][2]];
        ForCells(a.cwiseMin(b).cwiseMin(c), a.cwiseMax(b).cwiseMax(c), mCell, [&](int64_t key) { mBins[key].push_back(t); });
    }
    mSpacing.assign(mTriangles.size(), spacing);
    sample();
}

void IsoCoverage3D::refine(const std::vector<uint32_t> &triangles, float spacing)
{
    for (uint32_t t : triangles) mSpacing[t] = spacing;
    sample();
}

std::vector<uint32_t> IsoCoverage3D::near(const Points3 &points, const std::vector<std::array<uint32_t, 2>> &edges, float reach) const
{
    std::vector<uint8_t> found(mTriangles.size(), 0);
    for (const auto &e : edges) {
        const Vec3 lo = points[e[0]].cwiseMin(points[e[1]]) - Vec3::Constant(reach), hi = points[e[0]].cwiseMax(points[e[1]]) + Vec3::Constant(reach);
        ForCells(lo, hi, mCell, [&](int64_t key) {
            const auto it = mBins.find(key);
            if (it == mBins.end()) return;
            for (uint32_t t : it->second) {
                if (found[t]) continue;
                const Vec3 &a = mVertexes[mTriangles[t][0]], &b = mVertexes[mTriangles[t][1]], &c = mVertexes[mTriangles[t][2]];
                found[t] = (a.cwiseMin(b).cwiseMin(c).array() <= hi.array()).all() && (a.cwiseMax(b).cwiseMax(c).array() >= lo.array()).all();
            }
        });
    }
    std::vector<uint32_t> result;
    for (uint32_t t = 0; t < found.size(); t++) {
        if (found[t]) result.push_back(t);
    }
    return result;
}

void IsoCoverage3D::sample()
{
    constexpr int kMaxSplits = 64;
    mSamples.clear();
    mFirstSample.clear();
    mArea = 0.0;
    for (uint32_t t = 0; t < mTriangles.size(); t++) {
        mFirstSample.push_back(static_cast<uint32_t>(mSamples.size()));
        const Vec3 &a = mVertexes[mTriangles[t][0]], &b = mVertexes[mTriangles[t][1]], &c = mVertexes[mTriangles[t][2]];
        const Vec3 cross = (b - a).cross(c - a);
        const float area = 0.5f * cross.norm();
        if (!(area > 1E-8f)) continue;
        const Vec3 normal = normalizedOrZero(cross);
        mArea += area;
        // Split into S^2 equal triangles, one sample at the middle of each.
        const float longest = std::max({distance(a, b), distance(b, c), distance(c, a)});
        const int S = std::clamp(static_cast<int>(std::ceil(longest / std::max(mSpacing[t], 1E-3f))), 1, kMaxSplits);
        for (int i = 0; i < S; i++) {
            for (int j = 0; i + j < S; j++) {
                for (int flip = 0; flip < (i + j + 1 < S ? 2 : 1); flip++) {
                    const float third = flip ? 2.0f / 3.0f : 1.0f / 3.0f;
                    const float u = (static_cast<float>(i) + third) / static_cast<float>(S), v = (static_cast<float>(j) + third) / static_cast<float>(S);
                    mSamples.push_back({a + u * (b - a) + v * (c - a), normal, t, area / static_cast<float>(S * S)});
                }
            }
        }
    }
    mFirstSample.push_back(static_cast<uint32_t>(mSamples.size()));
}

std::vector<uint32_t> IsoCoverage3D::all() const
{
    std::vector<uint32_t> which(mSamples.size());
    std::iota(which.begin(), which.end(), 0u);
    return which;
}

std::vector<uint32_t> IsoCoverage3D::cover(const Points3 &X, const std::vector<std::array<uint32_t, 3>> &T, const std::function<bool(uint32_t)> &use,
                                           const std::vector<uint32_t> &which) const
{
    std::vector<uint32_t> result(which.size(), kExposed);
    if (which.empty()) return result;
    // Triangles by the cells their bounding boxes touch.
    std::unordered_map<int64_t, std::vector<uint32_t>> bins;
    for (uint32_t t = 0; t < T.size(); t++) {
        if (!use(t)) continue;
        const Vec3 &a = X[T[t][0]], &b = X[T[t][1]], &c = X[T[t][2]];
        ForCells(a.cwiseMin(b).cwiseMin(c), a.cwiseMax(b).cwiseMax(c), mCell, [&](int64_t key) { bins[key].push_back(t); });
    }
    const int W = static_cast<int>(which.size());
    SPRINGLS_OMP(omp parallel for schedule(SPRINGLS_DYNAMIC, 1024) if (W >= kParallelMinHeavyItems))
    for (int i = 0; i < W; i++) {
        const Sample &s = mSamples[which[i]];
        const Vec3 s0 = s.point - mReach * s.normal, s1 = s.point + mReach * s.normal;
        // A triangle whose edge slack is all that covers the sample may be binned just past the segment.
        const Vec3 pad = Vec3::Constant(0.01f);
        const Vec3i lo = CellOf(Vec3(s0.cwiseMin(s1) - pad), mCell), hi = CellOf(Vec3(s0.cwiseMax(s1) + pad), mCell);
        for (int z = lo.z(); z <= hi.z() && result[i] == kExposed; z++)
            for (int y = lo.y(); y <= hi.y() && result[i] == kExposed; y++)
                for (int x = lo.x(); x <= hi.x() && result[i] == kExposed; x++) {
                    const auto it = bins.find(CellKey(x, y, z));
                    if (it == bins.end()) continue;
                    for (uint32_t t : it->second) {
                        if (!Covers(s.point, s.normal, mReach, X[T[t][0]], X[T[t][1]], X[T[t][2]])) continue;
                        result[i] = t;
                        break;
                    }
                }
    }
    return result;
}

std::vector<uint32_t> IsoCoverage3D::exposed(const Points3 &X, const std::vector<std::array<uint32_t, 3>> &T, const std::function<bool(uint32_t)> &use,
                                             const std::vector<uint32_t> &which) const
{
    const std::vector<uint32_t> by = cover(X, T, use, which);
    std::vector<uint32_t> left;
    for (size_t i = 0; i < which.size(); i++) {
        if (by[i] == kExposed) left.push_back(which[i]);
    }
    return left;
}

double IsoCoverage3D::fraction(const std::vector<uint32_t> &which) const
{
    double sum = 0.0;
    for (uint32_t i : which) sum += mSamples[i].area;
    return mArea > 0.0 ? sum / mArea : 0.0;
}

std::vector<uint32_t> IsoCoverage3D::trianglesOf(const std::vector<uint32_t> &which) const
{
    std::vector<uint32_t> result;
    for (uint32_t i : which) result.push_back(mSamples[i].triangle);
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

std::vector<uint32_t> IsoCoverage3D::samplesOf(const std::vector<uint32_t> &triangles) const
{
    std::vector<uint32_t> result;
    for (uint32_t t : triangles) {
        for (uint32_t i = mFirstSample[t]; i < mFirstSample[t + 1]; i++) result.push_back(i);
    }
    return result;
}

std::vector<std::vector<uint32_t>> IsoCoverage3D::connected(const std::vector<uint32_t> &hit) const
{
    std::vector<size_t> parent(hit.size());
    std::iota(parent.begin(), parent.end(), size_t(0));
    const auto find = [&](size_t i) {
        while (parent[i] != i) i = parent[i] = parent[parent[i]];
        return i;
    };
    std::unordered_map<uint32_t, size_t> firstAt;  // iso vertex -> the first triangle of `hit` there
    for (size_t i = 0; i < hit.size(); i++) {
        for (uint32_t v : mTriangles[hit[i]]) {
            const auto [it, fresh] = firstAt.emplace(v, i);
            if (fresh) continue;
            const size_t r = find(i), q = find(it->second);
            parent[std::max(r, q)] = std::min(r, q);
        }
    }
    std::vector<std::vector<uint32_t>> result;
    std::unordered_map<size_t, size_t> index;
    for (size_t i = 0; i < hit.size(); i++) {
        const auto [it, fresh] = index.emplace(find(i), result.size());
        if (fresh) result.emplace_back();
        result[it->second].push_back(hit[i]);
    }
    return result;
}
}  // namespace springls
