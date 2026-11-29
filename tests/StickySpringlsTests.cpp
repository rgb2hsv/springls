// Sticky springls: neighboring springls snap together into watertight mesh regions.
#include "Check.hpp"

#include <lod/MeshCheck3D.hpp>
#include <spatial/SpringlHashGrid3D.hpp>
#include <springl/StickySpringls3D.hpp>

#include <array>
#include <cmath>
#include <map>
#include <utility>

using namespace springls;

namespace
{
// Appends one quad springl (counterclockwise about its outward normal), shrunk about its particle.
void AddQuad(Manifold3D &m, const std::array<Vec3, 4> &corners, float shrink)
{
    const Vec3 particle = 0.25f * (corners[0] + corners[1] + corners[2] + corners[3]);
    std::array<Vec3, 4> v;
    for (int k = 0; k < 4; k++) v[k] = particle + shrink * (corners[k] - particle);
    m.springlParticles.push_back(particle);
    m.appendSpringlVertexes(v);
}

// The surface of the cube [0, 2]^3 as 2 x 2 unit quads per face, each its own springl shrunk by `shrink`.
// flipped >= 0 reverses the winding of that springl.
Manifold3D CubeSpringls(float shrink, int flipped = -1)
{
    Manifold3D m;
    m.elementType = ElementType::Quad;
    for (int axis = 0; axis < 3; axis++) {
        for (int side = 0; side < 2; side++) {
            const Vec3 n = (side ? 1.0f : -1.0f) * Vec3::Unit(axis);
            Vec3 u = Vec3::Unit((axis + 1) % 3), w = Vec3::Unit((axis + 2) % 3);
            if (u.cross(w).dot(n) < 0.0f) std::swap(u, w);
            const Vec3 base = side ? Vec3(2.0f * Vec3::Unit(axis)) : Vec3::Zero().eval();
            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < 2; j++) {
                    const Vec3 p = base + static_cast<float>(i) * u + static_cast<float>(j) * w;
                    std::array<Vec3, 4> q = {p, p + u, p + u + w, p + w};
                    if (static_cast<int>(m.springlCount()) == flipped) std::swap(q[1], q[3]);
                    AddQuad(m, q, shrink);
                }
            }
        }
    }
    m.updateNormals();
    return m;
}

// Every directed mesh edge appears once and its reverse once: closed and consistently oriented.
bool Watertight(const StickySpringls &s)
{
    std::map<std::pair<uint32_t, uint32_t>, int> directed;
    for (const auto &t : s.triangles) {
        for (int k = 0; k < 3; k++) directed[{t[k], t[(k + 1) % 3]}]++;
    }
    for (const auto &[edge, count] : directed) {
        if (count != 1) return false;
        const auto reverse = directed.find({edge.second, edge.first});
        if (reverse == directed.end() || reverse->second != 1) return false;
    }
    return true;
}
}  // namespace

TEST(StickySpringlsCubeIsWatertight)
{
    const Manifold3D m = CubeSpringls(0.9f);
    const Manifold3D original = m;
    StickyOptions options;
    options.capsuleRadius = 0.25f;
    const StickySpringls s = StitchSpringls(m, options);
    CHECK(s.edgeCount == 96);
    CHECK(s.stitchedPairs == 48);
    CHECK(s.openEdges.empty());
    CHECK(s.vertexes.size() == 26);  // the cube's 2 x 2 x 2 lattice surface points
    CHECK(s.triangles.size() == 48);
    CHECK(s.regionClosed.size() == 1);
    CHECK(s.closedRegions() == 1);
    CHECK_NEAR(s.stitchedFraction(), 1.0, 1E-9);
    CHECK(Watertight(s));
    // Welded vertexes sit near the lattice points they stand for.
    for (const Vec3 &p : s.vertexes) {
        const Vec3 lattice = p.array().round().matrix();
        CHECK(distance(p, lattice) < 0.15f);
    }
    // The springls themselves are untouched.
    CHECK(m.springlVertexes == original.springlVertexes);
    CHECK(m.springlParticles == original.springlParticles);
}

TEST(StickySpringlsBeyondToleranceStayApart)
{
    StickyOptions options;
    options.capsuleRadius = 0.005f;
    const StickySpringls s = StitchSpringls(CubeSpringls(0.9f), options);
    CHECK(s.stitchedPairs == 0);
    CHECK(s.correspondences == 0);
    CHECK(s.openEdges.size() == 96);
    CHECK(s.vertexes.size() == 96);
    CHECK(s.regionClosed.size() == 24);
    CHECK(s.closedRegions() == 0);
}

TEST(StickySpringlsSkipsMisorientedNeighbors)
{
    // A springl wound the wrong way meets its neighbors along parallel, not opposite, edges.
    const StickySpringls s = StitchSpringls(CubeSpringls(0.9f, 5));
    CHECK(s.stitchedPairs == 44);
    CHECK(s.openEdges.size() == 8);
    for (int k = 0; k < 4; k++) CHECK(s.edgePartner[5 * 4 + k] == -1);  // springl 5's edges
    CHECK(s.closedRegions() == 0);
}

TEST(StickySpringlsNeedsMinOverlap)
{
    // Two coplanar unit quads side by side (sharing x = 1), the second slid along the shared edge (0.95 long), so
    // the edges overlap by 0.95 - slide.
    const auto stitched = [](float slide, float minOverlap) {
        Manifold3D m;
        const Vec3 o(0.0f, slide, 0.0f);
        AddQuad(m, {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)}, 0.95f);
        AddQuad(m, {Vec3(1, 0, 0) + o, Vec3(2, 0, 0) + o, Vec3(2, 1, 0) + o, Vec3(1, 1, 0) + o}, 0.95f);
        m.updateNormals();
        StickyOptions options;
        options.minOverlap = minOverlap;
        return StitchSpringls(m, options).stitchedPairs;
    };
    // Half the edge.
    CHECK(stitched(0.0f, 0.5f) == 1);
    CHECK(stitched(0.3f, 0.5f) == 1);
    CHECK(stitched(0.6f, 0.5f) == 0);
    // The default, 0.3.
    CHECK(StickyOptions().minOverlap == 0.3f);
    CHECK(stitched(0.6f, 0.3f) == 1);
    CHECK(stitched(0.7f, 0.3f) == 0);
}

TEST(StickySpringlsStitchWithinConstellation)
{
    // The same cube twice, tagged primal and dual: each copy closes on its own.
    Manifold3D m = CubeSpringls(0.9f);
    const Manifold3D copy = m;
    m.springlConstellations.assign(m.springlCount(), 0);
    for (size_t n = 0; n < copy.springlCount(); n++) {
        m.springlParticles.push_back(copy.springlParticles[n]);
        m.appendSpringlVertexes({copy.springl(n), static_cast<size_t>(copy.springlSize(n))});
        m.springlConstellations.push_back(1);
    }
    m.updateNormals();
    const StickySpringls both = StitchSpringls(m);
    CHECK(both.stitchedPairs == 96);
    CHECK(both.closedRegions() == 2);
    StickyOptions primal;
    primal.constellation = 0;
    const StickySpringls one = StitchSpringls(m, primal);
    CHECK(one.edgeCount == 96);
    CHECK(one.stitchedPairs == 48);
    CHECK(one.closedRegions() == 1);
    CHECK(Watertight(one));
}

TEST(StickySpringlsAvoidFoldOvers)
{
    // Quad A on z = 0 (normal +z); quad B hinged on A's edge x = 1, either flat beside A or folded back
    // over it (normal nearly -z, so the stitch would fold the surface over by about 174 degrees).
    const auto hinged = [](float c, float h, bool avoid) {
        Manifold3D m;
        AddQuad(m, {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)}, 0.95f);
        AddQuad(m, {Vec3(1, 1, 0), Vec3(1, 0, 0), Vec3(1 - c, 0, h), Vec3(1 - c, 1, h)}, 0.95f);
        m.updateNormals();
        StickyOptions options;
        options.avoidFoldsAndOverlaps = avoid;
        return StitchSpringls(m, options);
    };
    CHECK(hinged(-1.0f, 0.0f, true).stitchedPairs == 1);  // flat
    const StickySpringls folded = hinged(0.9f, 0.1f, true);
    CHECK(folded.stitchedPairs == 0);
    CHECK(folded.foldsAvoided > 0);
    // Unchecked, B (lying just above A) stitches along the hinge and more: the surface collapses onto itself.
    CHECK(hinged(0.9f, 0.1f, false).stitchedPairs >= 1);
}

TEST(StickySpringlsSeparateRegionsMayOverlap)
{
    // Quads A and B on z = 0 stitch along x = 10, which snaps A's edge from x = 9.75 out to x = 10, through quad C
    // (standing in the plane x = 9.9, too far from either edge to stitch). A and C intersect only once snapped,
    // but they are separate regions, so the stitch stands.
    Manifold3D m;
    AddQuad(m, {Vec3(0, 0, 0), Vec3(10, 0, 0), Vec3(10, 10, 0), Vec3(0, 10, 0)}, 0.95f);
    AddQuad(m, {Vec3(10, 0, 0), Vec3(20, 0, 0), Vec3(20, 10, 0), Vec3(10, 10, 0)}, 0.95f);
    AddQuad(m, {Vec3(9.9f, 2, -5), Vec3(9.9f, 8, -5), Vec3(9.9f, 8, 5), Vec3(9.9f, 2, 5)}, 1.0f);
    m.updateNormals();
    const StickySpringls s = StitchSpringls(m);
    CHECK(s.stitchedPairs == 1);
    CHECK(s.overlapsAvoided == 0);
    CHECK(s.springlRegion[0] == s.springlRegion[1]);
    CHECK(s.springlRegion[2] != s.springlRegion[0]);
    // The snapped mesh does pass A through C.
    TriangleSurface snapped;
    snapped.vertexes = s.vertexes;
    snapped.triangles = s.triangles;
    bool crosses = false;
    for (const auto &[t, u] : FindIntersectingPairs(snapped)) crosses |= (s.triangleSpringl[t] == 0 && s.triangleSpringl[u] == 2) || (s.triangleSpringl[t] == 2 && s.triangleSpringl[u] == 0);
    CHECK(crosses);
}

TEST(StickySpringlsDeduplicateVertexes)
{
    // Two quads touching only at the corner (1, 1, 0): no edge pair stitches. Unchecked, the coincident corners
    // become one vertex; checked, that vertex would pinch two separate pieces together, so they stay apart.
    Manifold3D m;
    AddQuad(m, {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)}, 1.0f);
    AddQuad(m, {Vec3(1, 1, 0), Vec3(2, 1, 0), Vec3(2, 2, 0), Vec3(1, 2, 0)}, 1.0f);
    m.updateNormals();
    StickyOptions unchecked;
    unchecked.avoidFoldsAndOverlaps = false;
    const StickySpringls merged = StitchSpringls(m, unchecked);
    CHECK(merged.stitchedPairs == 0);
    CHECK(merged.duplicatesMerged == 1);
    CHECK(merged.vertexes.size() == 7);
    CHECK(merged.cornerVertex[2] == merged.cornerVertex[4]);
    const StickySpringls checked = StitchSpringls(m);
    CHECK(checked.duplicatesMerged == 0);
    CHECK(checked.vertexes.size() == 8);
    CHECK(checked.topologyAvoided > 0);
}

TEST(StickySpringlsCubeWeldsWithoutBreaks)
{
    // The cube from slightly jittered springls: everything stitches, and the checks find nothing to undo.
    Manifold3D m = CubeSpringls(0.9f);
    for (size_t i = 0; i < m.springlVertexes.size(); i++) m.springlVertexes[i] += 0.01f * Vec3(std::sin(1.7f * i), std::cos(2.3f * i), std::sin(0.9f * i + 1.0f));
    m.updateNormals();
    const StickySpringls s = StitchSpringls(m);
    CHECK(s.stitchedPairs == 48);
    CHECK(s.rounds == 1);
    CHECK(s.foldsAvoided == 0);
    CHECK(s.overlapsAvoided == 0);
    CHECK(s.topologyAvoided == 0);
    CHECK(Watertight(s));
}

TEST(StickySpringlsReuseSpringlGrid)
{
    // Correspondences found through a caller's springl index (the simulation's) match the stitcher's own.
    Manifold3D m = CubeSpringls(0.9f);
    for (size_t i = 0; i < m.springlVertexes.size(); i++) m.springlVertexes[i] += 0.01f * Vec3(std::sin(1.7f * i), std::cos(2.3f * i), std::sin(0.9f * i + 1.0f));
    m.updateNormals();
    SpringlHashGrid3D grid;
    grid.update(m.springlParticles, m.springlVertexes, m.springlStart);
    const StickySpringls own = StitchSpringls(m), reused = StitchSpringls(m, {}, &grid);
    CHECK(!own.reusedGrid);
    CHECK(reused.reusedGrid);
    CHECK(reused.correspondences == own.correspondences);
    CHECK(reused.candidatePairs == own.candidatePairs);
    CHECK(reused.edgePartner == own.edgePartner);
    CHECK(reused.vertexes == own.vertexes);
    CHECK(reused.triangles == own.triangles);
}
