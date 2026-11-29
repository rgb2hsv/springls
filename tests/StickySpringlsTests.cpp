// Sticky springls: neighboring springls snap together into watertight mesh regions.
#include "Check.hpp"

#include <lod/MeshCheck3D.hpp>
#include <spatial/SpringlHashGrid3D.hpp>
#include <springl/StickySpringls3D.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <utility>
#include <vector>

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
    // A springl wound the wrong way meets its neighbors along parallel, not opposite, edges. The hole it leaves in the
    // welded cube is covered by that springl, so it gets an overlap patch: four open edges around the hole, four on
    // the springl, four on the patch.
    const StickySpringls s = StitchSpringls(CubeSpringls(0.9f, 5));
    CHECK(s.stitchedPairs == 44);
    CHECK(s.holesFound == 1 && s.holesFilledOverlap == 1);
    CHECK(s.openEdges.size() == 12);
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
        options.snapFirst = false;  // the welding threshold alone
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

TEST(StickySpringlsSnapClosesTJunctions)
{
    // A tall quad A (x in [0, 2]) beside two short quads B1 and B2 stacked along its right edge: a T-junction.
    // With A's welds held off, the open edges' vertexes snap onto each other's edges by projection, closing the
    // gap along x = 2 without merging anything.
    Manifold3D m;
    AddQuad(m, {Vec3(0, 0, 0), Vec3(2, 0, 0), Vec3(2, 2, 0), Vec3(0, 2, 0)}, 0.95f);
    AddQuad(m, {Vec3(2, 0, 0), Vec3(3, 0, 0), Vec3(3, 1, 0), Vec3(2, 1, 0)}, 0.95f);
    AddQuad(m, {Vec3(2, 1, 0), Vec3(3, 1, 0), Vec3(3, 2, 0), Vec3(2, 2, 0)}, 0.95f);
    m.updateNormals();
    StickyOptions options;
    options.snapFirst = false;   // step 7: snapping after welding
    options.zipperOpenEdges = false;
    options.minOverlap = 0.99f;  // A welds to neither (B1 and B2 still weld to each other along y = 1)
    const StickySpringls s = StitchSpringls(m, options);
    CHECK(s.stitchedPairs == 1);
    CHECK(s.regionClosed.size() == 2);
    CHECK(s.springlRegion[1] == s.springlRegion[2] && s.springlRegion[0] != s.springlRegion[1]);
    CHECK(s.snappedVertexes > 0);
    CHECK(s.snapsUndone == 0);
    // Every vertex near the seam lies on one line, x = const.
    float lo = 1e9f, hi = -1e9f;
    for (const Vec3 &p : s.vertexes) {
        if (p.x() > 1.8f && p.x() < 2.2f) {
            lo = std::min(lo, p.x());
            hi = std::max(hi, p.x());
        }
    }
    CHECK(hi - lo < 1e-4f);
    // Along the seam, the corners of A and of B1 / B2 (0.025 apart in y) gather into one point at each end.
    CHECK((s.vertexes[s.cornerVertex[1]] - s.vertexes[s.cornerVertex[4]]).norm() < 1e-4f);   // A (2, 0), B1 (2, 0)
    CHECK((s.vertexes[s.cornerVertex[2]] - s.vertexes[s.cornerVertex[11]]).norm() < 1e-4f);  // A (2, 2), B2 (2, 2)
    CHECK(s.clusteredVertexes >= 4);
    // Off, the gap stays: A ends at x = 1.95 and B1, B2 start at x = 2.025.
    options.snapOpenEdges = false;
    const StickySpringls apart = StitchSpringls(m, options);
    CHECK(apart.snappedVertexes == 0);
    lo = 1e9f;
    hi = -1e9f;
    for (const Vec3 &p : apart.vertexes) {
        if (p.x() > 1.8f && p.x() < 2.2f) {
            lo = std::min(lo, p.x());
            hi = std::max(hi, p.x());
        }
    }
    CHECK(hi - lo > 0.07f);
}

TEST(StickySpringlsSnapCornersMeet)
{
    // Three unit quads around the corner (1, 1), 0.05 apart and never welded: A at the origin, B to its right, D
    // above it. A's corner has two open edges, each paired with a neighbor's, and goes to where their average
    // lines (x = 1.025 and y = 1.025) cross; B's and D's corners there go to the same point.
    Manifold3D m;
    AddQuad(m, {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)}, 1.0f);
    AddQuad(m, {Vec3(1.05f, 0, 0), Vec3(2.05f, 0, 0), Vec3(2.05f, 1, 0), Vec3(1.05f, 1, 0)}, 1.0f);
    AddQuad(m, {Vec3(0, 1.05f, 0), Vec3(1, 1.05f, 0), Vec3(1, 2.05f, 0), Vec3(0, 2.05f, 0)}, 1.0f);
    m.updateNormals();
    StickyOptions options;
    options.snapFirst = false;   // step 7: snapping after welding
    options.minOverlap = 1.01f;  // no welds
    const StickySpringls s = StitchSpringls(m, options);
    CHECK(s.stitchedPairs == 0);
    CHECK(s.cornersSnapped >= 1);
    const Vec3 corner(1.025f, 1.025f, 0.0f);
    CHECK((s.vertexes[s.cornerVertex[2]] - corner).norm() < 1e-3f);   // A's (1, 1)
    CHECK((s.vertexes[s.cornerVertex[7]] - corner).norm() < 1e-3f);   // B's (1.05, 1)
    CHECK((s.vertexes[s.cornerVertex[9]] - corner).norm() < 1e-3f);   // D's (1, 1.05)
    CHECK(s.snapsUndone == 0);
}

TEST(StickySpringlsSnapSecondPassReachesFurther)
{
    // Two large quads 1.2 apart, past the reach (twice the capsule radius: 1) of welding and of the first snap: only
    // the second snap pass, reaching 1.5, closes the gap, on the line halfway between (x = 10.6).
    Manifold3D m;
    AddQuad(m, {Vec3(0, 0, 0), Vec3(10, 0, 0), Vec3(10, 10, 0), Vec3(0, 10, 0)}, 1.0f);
    AddQuad(m, {Vec3(11.2f, 0, 0), Vec3(21.2f, 0, 0), Vec3(21.2f, 10, 0), Vec3(11.2f, 10, 0)}, 1.0f);
    m.updateNormals();
    StickyOptions options;
    options.snapPasses = 1;
    const StickySpringls once = StitchSpringls(m, options);
    CHECK(once.stitchedPairs == 0);
    CHECK_NEAR(once.vertexes[once.cornerVertex[1]].x(), 10.0, 1e-4);
    options.snapPasses = 2;
    const StickySpringls twice = StitchSpringls(m, options);
    CHECK(twice.stitchedPairs == 0);
    for (uint32_t corner : {1u, 2u, 4u, 7u}) CHECK_NEAR(twice.vertexes[twice.cornerVertex[corner]].x(), 10.6, 1e-4);
}

TEST(StickySpringlsZipperClosesTJunctions)
{
    // The T-junction again, A held off welding: after snapping, A's long edge is split where B1 and B2 meet, and the
    // seam zips into shared edges, so the three springls become one region with no open edge along x = 2.
    Manifold3D m;
    AddQuad(m, {Vec3(0, 0, 0), Vec3(2, 0, 0), Vec3(2, 2, 0), Vec3(0, 2, 0)}, 0.95f);
    AddQuad(m, {Vec3(2, 0, 0), Vec3(3, 0, 0), Vec3(3, 1, 0), Vec3(2, 1, 0)}, 0.95f);
    AddQuad(m, {Vec3(2, 1, 0), Vec3(3, 1, 0), Vec3(3, 2, 0), Vec3(2, 2, 0)}, 0.95f);
    m.updateNormals();
    StickyOptions options;
    options.minOverlap = 0.99f;
    const StickySpringls s = StitchSpringls(m, options);
    CHECK(s.zipperSplits >= 1);
    CHECK(s.regionClosed.size() == 1);
    CHECK(s.springlRegion[0] == s.springlRegion[1] && s.springlRegion[1] == s.springlRegion[2]);
    for (const auto &e : s.openEdges) CHECK(!(std::abs(s.vertexes[e[0]].x() - 2.0f) < 0.1f && std::abs(s.vertexes[e[1]].x() - 2.0f) < 0.1f));
    // Still a manifold mesh: every directed edge once, every edge in at most two triangles.
    std::map<std::pair<uint32_t, uint32_t>, int> directed;
    for (const auto &t : s.triangles) {
        for (int k = 0; k < 3; k++) directed[{t[k], t[(k + 1) % 3]}]++;
    }
    for (const auto &[edge, count] : directed) CHECK(count == 1);
    for (size_t t = 0; t < s.triangles.size(); t++) {
        const auto &tri = s.triangles[t];
        const Vec3 n = (s.vertexes[tri[1]] - s.vertexes[tri[0]]).cross(s.vertexes[tri[2]] - s.vertexes[tri[0]]);
        CHECK(n.z() > 0.0f);
    }
}

// A grid of unit quads on z = 0 (normal +z), nx by ny, without the quads for which skip(i, j) holds.
template <class Skip>
Manifold3D QuadGrid(int nx, int ny, float shrink, Skip skip)
{
    Manifold3D m;
    m.elementType = ElementType::Quad;
    for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
            if (skip(i, j)) continue;
            const float x = static_cast<float>(i), y = static_cast<float>(j);
            AddQuad(m, {Vec3(x, y, 0), Vec3(x + 1, y, 0), Vec3(x + 1, y + 1, 0), Vec3(x, y + 1, 0)}, shrink);
        }
    }
    m.updateNormals();
    return m;
}

TEST(StickySpringlsFillPlanarHoles)
{
    // One missing quad in a 4 x 4 grid: a planar hole of four edges, filled by a Delaunay triangulation, so only the
    // grid's outer border (16 edges) stays open and the grid is one region.
    const StickySpringls one = StitchSpringls(QuadGrid(4, 4, 0.95f, [](int i, int j) { return i == 1 && j == 2; }));
    CHECK(one.holesFound == 1);
    CHECK(one.holesFilledDelaunay == 1);
    CHECK(one.openEdges.size() == 16);
    CHECK(one.regionClosed.size() == 1);
    // A missing 2 x 2 block in a 6 x 6 grid: large enough for interior points (relaxed toward a centroidal layout).
    const StickySpringls block = StitchSpringls(QuadGrid(6, 6, 0.95f, [](int i, int j) { return i >= 2 && i <= 3 && j >= 2 && j <= 3; }));
    CHECK(block.holesFilledDelaunay == 1);
    CHECK(block.openEdges.size() == 24);
    CHECK(block.holeTriangles > 6);  // more than the 6 of the boundary polygon alone: interior points
    for (const auto &t : block.triangles) {
        const Vec3 n = (block.vertexes[t[1]] - block.vertexes[t[0]]).cross(block.vertexes[t[2]] - block.vertexes[t[0]]);
        CHECK(n.z() > 0.0f);
    }
    // Off, the holes stay.
    StickyOptions off;
    off.fillHoles = false;
    CHECK(StitchSpringls(QuadGrid(4, 4, 0.95f, [](int i, int j) { return i == 1 && j == 2; }), off).openEdges.size() == 20);
}

TEST(StickySpringlsFillCurvedHoleByDilation)
{
    // The cube without the three quads around the corner (2, 2, 2): a six-edge zig-zag hole far from planar, closed
    // by dilating the surrounding region with an advancing front, so the cube is watertight again.
    Manifold3D cube = CubeSpringls(0.9f);
    Manifold3D m;
    m.elementType = ElementType::Quad;
    for (size_t n = 0; n < cube.springlCount(); n++) {
        bool atCorner = false;
        for (int k = 0; k < 4; k++) atCorner = atCorner || (cube.springl(n)[k] - Vec3(2, 2, 2)).norm() < 0.2f;
        if (atCorner) continue;
        AddQuad(m, {cube.springl(n)[0], cube.springl(n)[1], cube.springl(n)[2], cube.springl(n)[3]}, 1.0f);
        m.springlParticles.back() = cube.springlParticles[n];
    }
    m.updateNormals();
    CHECK(m.springlCount() == 21);
    const StickySpringls s = StitchSpringls(m);
    CHECK(s.holesFound == 1);
    CHECK(s.holesFilledFront == 1);
    CHECK(s.openEdges.empty());
    CHECK(Watertight(s));
    CHECK(s.regionClosed.size() == 1 && s.regionClosed[0]);
}

// Vertexes whose triangles form more than one fan (triangles joined through a shared edge at the vertex).
size_t PinchedVertexes(const StickySpringls &s)
{
    std::vector<std::vector<size_t>> around(s.vertexes.size());
    for (size_t t = 0; t < s.triangles.size(); t++) {
        for (uint32_t v : s.triangles[t]) around[v].push_back(t);
    }
    size_t pinched = 0;
    for (uint32_t v = 0; v < around.size(); v++) {
        if (around[v].empty()) continue;
        std::vector<size_t> reached = {around[v][0]};
        for (size_t i = 0; i < reached.size(); i++) {
            for (size_t t : around[v]) {
                if (std::find(reached.begin(), reached.end(), t) != reached.end()) continue;
                bool shares = false;
                for (uint32_t a : s.triangles[reached[i]]) {
                    for (uint32_t b : s.triangles[t]) shares = shares || (a == b && a != v);
                }
                if (shares) reached.push_back(t);
            }
        }
        pinched += reached.size() < around[v].size() ? 1 : 0;
    }
    return pinched;
}

TEST(StickySpringlsZipperLeavesNoPinch)
{
    // Quad B points a corner at the middle of quad A's right edge, its edges turning away: A's edge is split there but
    // nothing zips, so A and B would share only that vertex. Each gets its own copy, in the same place.
    Manifold3D m;
    AddQuad(m, {Vec3(0, 0, 0), Vec3(6, 0, 0), Vec3(6, 6, 0), Vec3(0, 6, 0)}, 1.0f);
    AddQuad(m, {Vec3(6.1f, 3, 0), Vec3(8, 1.5f, 0), Vec3(9.5f, 3, 0), Vec3(8, 4.5f, 0)}, 1.0f);
    m.updateNormals();
    StickyOptions options;
    options.snapOpenEdges = false;
    const StickySpringls s = StitchSpringls(m, options);
    CHECK(s.stitchedPairs == 0);
    CHECK(s.zipperSplits == 1);
    CHECK(PinchedVertexes(s) == 0);
    CHECK(s.vertexes.size() == 9);  // four corners each, and A's copy of B's
    CHECK(s.regionClosed.size() == 2);
    // Every springl corner still maps to a vertex of its own springl's triangles.
    for (uint32_t corner = 0; corner < 8; corner++) {
        bool own = false;
        for (size_t t = 0; t < s.triangles.size(); t++) {
            const auto &tri = s.triangles[t];
            own = own || (s.triangleSpringl[t] == corner / 4 && std::find(tri.begin(), tri.end(), s.cornerVertex[corner]) != tri.end());
        }
        CHECK(own);
    }
}

TEST(StickySpringlsUncleanHoleWhereverTracingStarts)
{
    // A ring of eight 6 x 6 quads around a hole, and in it a triangle springl hanging from the hole's lower edge by one
    // corner (a zipper split joins them there): the hole's loop passes that vertex twice. With the triangle first, its
    // corner is the lowest vertex, where tracing starts; with it last, tracing starts elsewhere. Both are one unclean
    // hole, covered by an overlap patch, and leave no pinch.
    for (const bool islandFirst : {true, false}) {
        Manifold3D m;
        const auto island = [&]() {
            const std::array<Vec3, 3> c = {Vec3(9, 6.1f, 0), Vec3(10, 8, 0), Vec3(8, 8, 0)};
            m.springlParticles.push_back((c[0] + c[1] + c[2]) / 3.0f);
            m.appendSpringlVertexes(c);
        };
        if (islandFirst) island();
        for (int j = 0; j < 3; j++) {
            for (int i = 0; i < 3; i++) {
                if (i == 1 && j == 1) continue;
                const float x = 6.0f * static_cast<float>(i), y = 6.0f * static_cast<float>(j);
                AddQuad(m, {Vec3(x, y, 0), Vec3(x + 6, y, 0), Vec3(x + 6, y + 6, 0), Vec3(x, y + 6, 0)}, 1.0f);
            }
        }
        if (!islandFirst) island();
        m.updateNormals();
        StickyOptions options;
        options.snapOpenEdges = false;
        const StickySpringls s = StitchSpringls(m, options);
        CHECK(s.stitchedPairs == 8);
        CHECK(s.zipperSplits == 1);
        CHECK(s.holesFound == 1);
        CHECK(s.holesUnclean == 1);
        CHECK(s.holesFilledOverlap == 1);
        CHECK(s.holesFilledDelaunay + s.holesFilledFront == 0);
        CHECK(PinchedVertexes(s) == 0);
    }
}

TEST(StickySpringlsSnapNeverFolds)
{
    // Thin quad C (x in [1.9, 1.95]) lies over quad A, its left edge facing A's right edge (x = 2.4). Their average
    // line is x = 2.15, past C's own right edge: snapped there in full, at a half (2.025) or at a quarter (1.9625),
    // C's left corners would turn it over, so both snaps are undone and C keeps facing +z.
    Manifold3D m;
    AddQuad(m, {Vec3(0.4f, -5, 0), Vec3(2.4f, -5, 0), Vec3(2.4f, 7, 0), Vec3(0.4f, 7, 0)}, 1.0f);
    AddQuad(m, {Vec3(1.9f, 0.5f, 0), Vec3(1.95f, 0.5f, 0), Vec3(1.95f, 1.5f, 0), Vec3(1.9f, 1.5f, 0)}, 1.0f);
    m.updateNormals();
    StickyOptions afterWelding;
    afterWelding.snapFirst = false;  // step 7: snapping after welding
    const StickySpringls s = StitchSpringls(m, afterWelding);
    CHECK(s.stitchedPairs == 0);
    CHECK(s.snapsUndone == 2);
    CHECK(s.snappedVertexes == 0);
    for (size_t t = 0; t < s.triangles.size(); t++) {
        const auto &tri = s.triangles[t];
        const Vec3 n = (s.vertexes[tri[1]] - s.vertexes[tri[0]]).cross(s.vertexes[tri[2]] - s.vertexes[tri[0]]);
        CHECK(n.z() > 0.0f);
    }
    // Wider, C (x in [1.6, 1.95]) would fold in full (the average line, x = 2.0, is past 1.95) but not at a half:
    // its left corners stop at x = 1.8.
    Manifold3D wide;
    AddQuad(wide, {Vec3(0.4f, -5, 0), Vec3(2.4f, -5, 0), Vec3(2.4f, 7, 0), Vec3(0.4f, 7, 0)}, 1.0f);
    AddQuad(wide, {Vec3(1.6f, 0.5f, 0), Vec3(1.95f, 0.5f, 0), Vec3(1.95f, 1.5f, 0), Vec3(1.6f, 1.5f, 0)}, 1.0f);
    wide.updateNormals();
    const StickySpringls w = StitchSpringls(wide, afterWelding);
    CHECK(w.snapsShortened == 2);
    CHECK(w.snapsUndone == 0);
    CHECK_NEAR(w.vertexes[w.cornerVertex[4]].x(), 1.8, 1e-4);
    CHECK_NEAR(w.vertexes[w.cornerVertex[7]].x(), 1.8, 1e-4);
}

TEST(StickySpringlsSnapFirstGathersCorners)
{
    // Four quads around (1, 1), each shrunk to 0.9 so their corners sit 0.1 apart: snapping first gathers the four
    // corners there at (1, 1), and welding then joins every shared edge into one vertex at the middle.
    Manifold3D m;
    AddQuad(m, {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(1, 1, 0), Vec3(0, 1, 0)}, 0.9f);
    AddQuad(m, {Vec3(1, 0, 0), Vec3(2, 0, 0), Vec3(2, 1, 0), Vec3(1, 1, 0)}, 0.9f);
    AddQuad(m, {Vec3(1, 1, 0), Vec3(2, 1, 0), Vec3(2, 2, 0), Vec3(1, 2, 0)}, 0.9f);
    AddQuad(m, {Vec3(0, 1, 0), Vec3(1, 1, 0), Vec3(1, 2, 0), Vec3(0, 2, 0)}, 0.9f);
    m.updateNormals();
    StickyOptions options;
    options.snapFirst = true;
    const StickySpringls s = StitchSpringls(m, options);
    CHECK(s.clusteredVertexes >= 4);
    CHECK(s.stitchedPairs == 4);
    CHECK(s.regionClosed.size() == 1);
    const uint32_t middle = s.cornerVertex[2];  // the first quad's (1, 1)
    CHECK(s.cornerVertex[7] == middle && s.cornerVertex[8] == middle && s.cornerVertex[13] == middle);
    CHECK((s.vertexes[middle] - Vec3(1, 1, 0)).norm() < 1e-4f);
}

TEST(StickySpringlsSnapFirstClosesTJunctions)
{
    // The T-junction of StickySpringlsSnapClosesTJunctions, snapped before welding (A welds to neither): A's corners
    // gather with B1's and B2's outer ones, and the corner B1 and B2 share projects onto A's edge, so every vertex
    // along the seam lies on one line.
    Manifold3D m;
    AddQuad(m, {Vec3(0, 0, 0), Vec3(2, 0, 0), Vec3(2, 2, 0), Vec3(0, 2, 0)}, 0.95f);
    AddQuad(m, {Vec3(2, 0, 0), Vec3(3, 0, 0), Vec3(3, 1, 0), Vec3(2, 1, 0)}, 0.95f);
    AddQuad(m, {Vec3(2, 1, 0), Vec3(3, 1, 0), Vec3(3, 2, 0), Vec3(2, 2, 0)}, 0.95f);
    m.updateNormals();
    StickyOptions options;
    options.snapFirst = true;
    options.snapFirstToEdges = true;
    options.snapOpenEdges = false;  // snapping first alone
    options.minOverlap = 0.99f;
    const StickySpringls s = StitchSpringls(m, options);
    CHECK(s.clusteredVertexes >= 4);
    CHECK(s.cornersOnEdges >= 1);
    CHECK(s.snapsUndone == 0);
    float lo = 1e9f, hi = -1e9f;
    for (const Vec3 &p : s.vertexes) {
        if (p.x() > 1.8f && p.x() < 2.2f) {
            lo = std::min(lo, p.x());
            hi = std::max(hi, p.x());
        }
    }
    CHECK(hi - lo < 1e-4f);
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
    StickyOptions options;
    options.snapFirst = false;  // snapping first moves the springls, so the index no longer matches them
    const StickySpringls own = StitchSpringls(m, options), reused = StitchSpringls(m, options, &grid);
    CHECK(!own.reusedGrid);
    CHECK(reused.reusedGrid);
    CHECK(reused.correspondences == own.correspondences);
    CHECK(reused.candidatePairs == own.candidatePairs);
    CHECK(reused.edgePartner == own.edgePartner);
    CHECK(reused.vertexes == own.vertexes);
    CHECK(reused.triangles == own.triangles);
}
