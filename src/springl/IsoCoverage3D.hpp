#pragma once
// Where an iso-surface shows through a triangle mesh lying on it. Points are sampled over the iso-surface, and one is
// covered when a mesh triangle facing the same way crosses its normal line within `reach`, on either side (so the far
// side of a thin sheet never covers it). The rest are exposed, whatever the mesh's boundary looks like there. The
// answer holds at the samples: a gap narrower than their spacing can fall between them.
#include <levelset/IsoSurface3D.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace springls
{
class IsoCoverage3D
{
public:
    struct Sample {
        Vec3 point, normal;  // the normal of its iso-surface triangle
        uint32_t triangle;   // into triangles()
        float area;          // the part of the surface it stands for
    };
    static constexpr uint32_t kExposed = ~0u;

    // Samples at most `spacing` apart along each edge direction. Degenerate triangles have no samples.
    IsoCoverage3D(const SurfaceMesh3D &iso, float spacing, float reach);

    // Samples `triangles` (of triangles()) at most `spacing` apart instead. Every sample's index changes.
    void refine(const std::vector<uint32_t> &triangles, float spacing);
    // The iso-surface triangles whose bounding boxes come within `reach` of an edge's (pairs of indexes into `points`).
    std::vector<uint32_t> near(const Points3 &points, const std::vector<std::array<uint32_t, 2>> &edges, float reach) const;

    const std::vector<Sample> &samples() const { return mSamples; }
    const std::vector<std::array<uint32_t, 3>> &triangles() const { return mTriangles; }  // iso faces, as triangles
    const Points3 &vertexes() const { return mVertexes; }
    double area() const { return mArea; }

    // Per entry of `which` (indexes of samples): a triangle of the mesh that covers it, or kExposed. Only triangles t
    // with use(t) count.
    std::vector<uint32_t> cover(const Points3 &vertexes, const std::vector<std::array<uint32_t, 3>> &triangles,
                                const std::function<bool(uint32_t)> &use, const std::vector<uint32_t> &which) const;
    // The samples of `which` that nothing covers, in order.
    std::vector<uint32_t> exposed(const Points3 &vertexes, const std::vector<std::array<uint32_t, 3>> &triangles,
                                  const std::function<bool(uint32_t)> &use, const std::vector<uint32_t> &which) const;
    // Every sample's index.
    std::vector<uint32_t> all() const;
    // The area `which` stands for, as a fraction of the surface (0 when it has none).
    double fraction(const std::vector<uint32_t> &which) const;
    // The iso-surface triangles holding a sample of `which`; a set of them split into groups joined through shared
    // vertexes; and the samples on a set of them.
    std::vector<uint32_t> trianglesOf(const std::vector<uint32_t> &which) const;
    std::vector<std::vector<uint32_t>> connected(const std::vector<uint32_t> &triangles) const;
    std::vector<uint32_t> samplesOf(const std::vector<uint32_t> &triangles) const;
    // The exposed spots: connected(trianglesOf(which)).
    std::vector<std::vector<uint32_t>> spots(const std::vector<uint32_t> &which) const { return connected(trianglesOf(which)); }

private:
    void sample();

    float mReach;
    double mArea = 0.0;
    std::vector<float> mSpacing;  // of each triangle
    Points3 mVertexes;
    std::vector<uint32_t> mFirstSample;  // first sample of each triangle, then the end
    float mCell = 1.0f;
    std::unordered_map<int64_t, std::vector<uint32_t>> mBins;  // triangles by the cells their bounding boxes touch
    std::vector<std::array<uint32_t, 3>> mTriangles;
    std::vector<Sample> mSamples;
};
}  // namespace springls
