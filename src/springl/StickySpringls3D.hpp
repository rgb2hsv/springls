#pragma once
// Sticky springls: a post-process that snaps neighboring springls of a constellation together into
// (partly) watertight triangle mesh regions, without touching the springls themselves.
//
//  1. Correspondence (once): every springl vertex finds its closest edge on each neighboring springl
//     of the same constellation that comes within the tolerance, twice `capsuleRadius` (where two capsules
//     touch), and no farther than the vertex's longer edge (so finer, adaptive springls reach less far).
//  2. Candidate pairs: each of a vertex's corresponding edges pairs with both springl edges at that vertex.
//  3. Greedy pair selection, smallest to largest distance (vertex to edge; ties: smallest weld), on the
//     springls as they are: a pair (a, b) / (c, d) of oppositely wound edges qualifies when some vertex of
//     one lies within the reach (the smaller of the tolerance and the longer edge) of the other edge, the point it meets sliding freely
//     along that edge, and the projection of each edge onto the other covers more than `minOverlap` of
//     the longer edge. A chosen pair welds a with d and b with c.
//  4. Snapping, deferred until every pair is chosen: each weld moves to the mean of the springl
//     vertexes it gathers (the midpoint for a single pair).
//  5. Fold-overs, overlaps and topology (StickyOptions::avoidFoldsAndOverlaps): selection skips any pair
//     whose predicted snap turns a springl against its own normal; the snapped mesh is then checked, the
//     offending stitches (and de-duplications) are banned, and steps 3-6 run again until nothing is banned.
//     Only a region (springls joined by stitches) folding over or overlapping itself counts: springls that
//     overlap may fuse as long as their region stays free of both, and separate regions may cover each other.
//  6. De-duplication: welds that snap to the same point (and share no springl) become one vertex; the
//     mesh shares one vertex per weld throughout. (Runs before the step 5 check, which can undo it.)
//
// Each springl edge stitches at most once, no weld gathers two vertexes of one springl and no
// stitch collapses an edge, so every stitched mesh edge is shared by two springls.
#include <springl/Manifold3D.hpp>

#include <array>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace springls
{
class SpringlHashGrid3D;

// Which stitches a fold-over, overlap or topology break bans before the pairs are chosen again.
enum class StickyBan {
    Springls,  // every stitch of every springl with a triangle in it
    Weakest,   // only the weakest stitch (widest gap) that snapped a corner of its triangles; when none did, as Springls
};

struct StickyOptions {
    float capsuleRadius = 0.5f;  // springls weld within twice this (vertex to edge, voxels)
    float minOverlap = 0.3f;  // smallest overlap of a stitched edge pair, as a fraction of the longer edge
    // Only springls of this constellation (when the manifold tags constellations; -1: all, each
    // stitched within its own constellation).
    int constellation = -1;
    // No region folds over or overlaps itself, and welding breaks no topology: a stitch that would turn a springl
    // against its own normal is never chosen, and after snapping the mesh is checked for triangles turned against
    // their springl, edges within a region turning more than foldDegrees, edges with more than two triangles or
    // wound alike, vertexes whose triangles form more than one fan, and intersecting triangles of one region
    // (whether or not their springls intersected). Each bans stitches (see `ban`) and leaves the welds of its
    // springls out of de-duplication, and the pairs are chosen again, until a round finds nothing new to ban.
    // Triangles of separate regions may intersect.
    bool avoidFoldsAndOverlaps = true;
    float foldDegrees = 120.0f;
    StickyBan ban = StickyBan::Weakest;
};

struct StickySpringls {
    // The stitched mesh: welded vertexes (then the particles of fanned springls) and its triangles.
    Points3 vertexes;
    std::vector<std::array<uint32_t, 3>> triangles;
    std::vector<uint32_t> triangleSpringl;  // springl of each triangle
    // Per springl corner (index into Manifold3D::springlVertexes): its mesh vertex (~0u when skipped).
    std::vector<uint32_t> cornerVertex;
    // Per springl edge (indexed by its first corner): the springl edge it is stitched to, or -1.
    std::vector<int> edgePartner;
    // Per springl: its region (springls joined by stitches), or -1 when skipped.
    std::vector<int> springlRegion;
    // Per region: whether every edge of every springl in it is stitched (a closed, watertight piece).
    std::vector<bool> regionClosed;
    // Mesh edges (vertex pairs) left open: springl edges that found no partner.
    std::vector<std::array<uint32_t, 2>> openEdges;

    size_t edgeCount = 0;        // springl edges considered
    size_t correspondences = 0;  // vertex / edge correspondences (one per vertex and neighboring springl at most)
    size_t candidatePairs = 0;   // edge pairs evaluated
    size_t stitchedPairs = 0;    // edge pairs stitched
    size_t foldsAvoided = 0;     // stitches rejected or banned for folding over
    size_t overlapsAvoided = 0;  // intersecting triangle pairs within a region (their springls' stitches banned)
    size_t topologyAvoided = 0;  // non-manifold or misoriented edges and pinched vertexes found (likewise)
    int rounds = 0;              // selection rounds run
    size_t duplicatesMerged = 0; // welds merged because they snapped to the same point
    bool reusedGrid = false;       // correspondences found through the caller's springl index
    double correspondenceMs = 0.0; // time to index the springls (unless reused) and find the correspondences
    size_t closedRegions() const
    {
        size_t n = 0;
        for (bool closed : regionClosed) n += closed ? 1 : 0;
        return n;
    }
    // Fraction of the considered springl edges that are stitched.
    double stitchedFraction() const { return edgeCount > 0 ? 2.0 * static_cast<double>(stitchedPairs) / static_cast<double>(edgeCount) : 0.0; }
};

// Stitches the springls of `manifold` (unchanged) into a sticky mesh. `grid`, when given, is an index over exactly
// these springls (the simulation's own, SpringLevelSet3D::springlGrid()): the vertex / edge correspondences are
// found through it instead of indexing the springls again. Its springls may have moved slightly since it was built.
StickySpringls StitchSpringls(const Manifold3D &manifold, const StickyOptions &options = {}, const SpringlHashGrid3D *grid = nullptr);
// Writes the sticky mesh as binary PLY: vertex (x, y, z), face (vertex_indices, springl, region, closed:
// 1 in a watertight region) and open_edge (vertex1, vertex2), with the stitch statistics as comments.
bool WriteStickyPly(std::ostream &out, const StickySpringls &sticky, std::string &error);
}  // namespace springls
