#pragma once
// Shared types and helpers for the springls library: Eigen vector aliases, small 2D vector
// helpers, and the optional OpenMP pragma wrapper.
#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <numbers>
#include <vector>

namespace springls
{
using Vec2 = Eigen::Vector2f;
using Vec2d = Eigen::Vector2d;
using Vec2i = Eigen::Vector2i;
using Points2 = std::vector<Vec2>;
// Iso-contour curve as indexes into a vertex array. Closed curves repeat their first index at the end.
using Curve = std::vector<uint32_t>;
using Curves = std::vector<Curve>;

constexpr float kPi = std::numbers::pi_v<float>;

inline float cross2(const Vec2 &a, const Vec2 &b) { return a.x() * b.y() - a.y() * b.x(); }
inline float distance(const Vec2 &a, const Vec2 &b) { return (a - b).norm(); }
inline float distanceSqr(const Vec2 &a, const Vec2 &b) { return (a - b).squaredNorm(); }
// Unit vector along v, or zero when v is (nearly) zero.
inline Vec2 normalizedOrZero(const Vec2 &v)
{
    const float n = v.norm();
    return (n > 1E-12f) ? Vec2(v / n) : Vec2::Zero();
}
inline float signOf(float a) { return (a > 0.0f) ? 1.0f : ((a < 0.0f) ? -1.0f : 0.0f); }
inline Vec2 cwiseClamp(const Vec2 &p, const Vec2 &lo, const Vec2 &hi) { return p.cwiseMax(lo).cwiseMin(hi); }

// Squared distance from p to segment [a, b], and the closest point on it.
inline float SegmentDistanceSqr(const Vec2 &a, const Vec2 &b, const Vec2 &p, Vec2 *closest = nullptr)
{
    const Vec2 ab = b - a;
    const float len2 = ab.squaredNorm();
    const float t = (len2 > 0.0f) ? std::clamp((p - a).dot(ab) / len2, 0.0f, 1.0f) : 0.0f;
    const Vec2 q = a + t * ab;
    if (closest) *closest = q;
    return (p - q).squaredNorm();
}

// Optional OpenMP: SPRINGLS_OMP(omp parallel for if(n >= kParallelMinLightItems)) expands to the
// pragma when built with SPRINGLS_OPENMP, and to nothing otherwise.
#define SPRINGLS_STRINGIFY(...) #__VA_ARGS__
#ifdef SPRINGLS_OPENMP
#define SPRINGLS_OMP(...) _Pragma(SPRINGLS_STRINGIFY(__VA_ARGS__))
#else
#define SPRINGLS_OMP(...)
#endif
// Dynamic schedule kind for SPRINGLS_OMP: schedule(SPRINGLS_DYNAMIC, 64). Since OpenMP 5.0 a bare `dynamic` is
// nonmonotonic, which LLVM's libomp runs with its work-stealing dispatcher; that dispatcher aborts with an
// assertion (kmp_dispatch.cpp, "vnew.p.ub * (UT)chunk <= trip") in the intrinsic springls loops on libomp 21/22
// with more than two threads. Ask for monotonic dynamic scheduling explicitly. MSVC implements OpenMP 2.0, where
// dynamic is already monotonic, and its front end does not take the 4.5 modifier.
#ifdef _MSC_VER
#define SPRINGLS_DYNAMIC dynamic
#else
#define SPRINGLS_DYNAMIC monotonic : dynamic
#endif
// Minimum loop sizes for a parallel region; below these the fork/join cost outweighs the work.
constexpr int kParallelMinLightItems = 16384;  // a few arithmetic operations per item
constexpr int kParallelMinHeavyItems = 256;    // a spatial query or full stencil per item
constexpr int kParallelMinBlocks = 16;         // adaptive-grid blocks (81 corners each)

// Number of threads OpenMP will use (1 without OpenMP).
int MaxThreads();
// Sets the OpenMP thread count (no-op without OpenMP). n <= 0 leaves the default.
void SetThreads(int n);

// Sorts [begin, end) with OpenMP: fixed-size chunks are sorted in parallel, then neighbouring runs are merged
// pairwise in parallel. Chunk boundaries depend only on the length, and the merges are stable, so the result
// (including the order of equivalent elements) is the same for any thread count. Small ranges, `parallel`
// false, or builds without OpenMP use std::sort.
template <class It, class Less = std::less<>>
void ParallelSort(It begin, It end, Less less = Less(), bool parallel = true)
{
    const std::ptrdiff_t n = end - begin;
    constexpr std::ptrdiff_t kChunk = kParallelMinLightItems;
    if (!parallel || n < 2 * kChunk) {
        std::sort(begin, end, less);
        return;
    }
    const std::ptrdiff_t chunks = (n + kChunk - 1) / kChunk;
    SPRINGLS_OMP(omp parallel for schedule(SPRINGLS_DYNAMIC, 1))
    for (std::ptrdiff_t c = 0; c < chunks; c++) std::sort(begin + c * kChunk, begin + std::min(n, (c + 1) * kChunk), less);
    for (std::ptrdiff_t width = kChunk; width < n; width *= 2) {
        const std::ptrdiff_t pairs = (n + 2 * width - 1) / (2 * width);
        SPRINGLS_OMP(omp parallel for schedule(SPRINGLS_DYNAMIC, 1))
        for (std::ptrdiff_t p = 0; p < pairs; p++) {
            const std::ptrdiff_t lo = p * 2 * width, mid = std::min(n, lo + width), hi = std::min(n, lo + 2 * width);
            if (mid < hi) std::inplace_merge(begin + lo, begin + mid, begin + hi, less);
        }
    }
}
}  // namespace springls
