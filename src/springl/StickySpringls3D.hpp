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
//  7. Snapping without welding (StickyOptions::snapOpenEdges): each open edge e at a mesh vertex pairs with the
//     nearest open edge f of another springl facing it (same constellation and normal side, running against e,
//     within the reach), giving their average line: the mean of their directions (f reversed) through the mean
//     of their midpoints. A vertex with one line moves perpendicularly onto it; a corner with two or more moves
//     to the point nearest all of them, where they cross (unless they run nearly parallel or cross out of reach).
//     f's ends move onto the same lines from their side, so gaps close in the middle. Open vertexes of different
//     springls still within half the shorter of their open edges then gather at their mean, never two corners of
//     one springl together. No overlap is needed, so T-junctions, short overlaps and corners close too, but
//     nothing is merged: regions and open edges stay as they are. Overlaps are allowed; a move that folds a
//     triangle against its springl, or folds an edge within a region past foldDegrees, is halved, then
//     quartered, then undone, until nothing folds. It runs snapPasses times, each pass reaching further.
//  8. Zippering (StickyOptions::zipperOpenEdges), on the finished mesh: a boundary edge is split where a boundary
//     vertex of another springl facing it lies on it (inside the edge, within the reach), and the far ends of two
//     boundary edges leaving one vertex alongside each other are merged, so seams that line up become shared edges
//     and T-junctions close for real. Each split and merge is checked first (no edge with three triangles or two
//     running the same way, no triangle turned over or degenerate, no fold past foldDegrees; no merge pinches a
//     vertex). A split pinches its vertex until the seam zips shut; after step 9, a vertex still in more than one fan
//     of triangles gets one copy per fan, in the same place (unless avoidFoldsAndOverlaps is off).
//     Regions, open edges and watertightness are then recomputed from the mesh; edgePartner keeps the welds only.
//  9. Filling holes (StickyOptions::fillHoles), on the finished mesh: a closed loop of open edges that winds against
//     the surface around it and that no other triangle covers (the iso-surface shows through it) is filled. Planar
//     holes get a constrained Delaunay triangulation, with interior points relaxed toward a centroidal Voronoi layout
//     when the hole is large, joined to the largest neighboring region; other holes are closed by dilating the
//     neighboring regions with an advancing front, the largest region first. Every filler triangle must face the
//     surface, be nondegenerate and add no edge the mesh has. Holes touching at a vertex are traced as separate loops; a
//     hole covered by another region, a loop that still passes a vertex twice, or a hole neither fill could close is
//     covered by an overlap patch: its own copies of the boundary pushed a little outward, sharing no vertex.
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
    // Step 7: close the gaps left at open edges after welding by snapping their vertexes onto the average line with a
    // neighboring open edge (no welds).
    bool snapOpenEdges = true;
    // Step 7 runs this many passes, each reaching snapReachGrowth times further than the last, and moving only
    // vertexes no earlier pass moved. On enright-3d-springls (t = 0.75 and 1.5) a second pass at 1.5 times the reach
    // cut the visible holes by about a quarter to a third; a third pass or a wider reach added nothing measurable.
    int snapPasses = 1;
    float snapReachGrowth = 1.5f;
    // Snap first, then weld: before any welding, corners of different springls that welding would join and that lie
    // within snapFirstCornerFraction of their shorter edge of each other gather at their mean (vertex to vertex);
    // with snapFirstToEdges, clusters then project onto the inside of a neighboring edge running against them (vertex
    // to edge); no springl may turn over. The welding (steps 1-6) then runs on the snapped springls, and step 7 after
    // it when snapOpenEdges is set. On enright-3d-springls (quad springls, grid 128, t = 0.75 and 1.5) neither order
    // beat welding first: snapping first alone left more holes, and with step 7 it was about even, so it is off.
    // Step 8: zipper the seams that line up into shared edges (splitting an edge where another springl's vertex lies
    // on it, merging the far ends of edges running alongside each other), then recompute regions from the mesh.
    bool zipperOpenEdges = true;
    // Step 9: fill the holes through which the iso-surface shows (Delaunay where planar, else by dilating the
    // neighboring regions, larger first), then recompute regions from the mesh.
    bool fillHoles = true;
    bool snapFirst = false;
    float snapFirstCornerFraction = 0.2f;  // wider gathers more corners but distorts the springls, which then fold
    bool snapFirstToEdges = false;         // vertex to edge moved most corners and cost welds in every setting tried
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
    size_t snappedVertexes = 0;  // vertexes on open edges snapped onto an average line in full (step 7)
    size_t snapsShortened = 0;   // snaps cut to a half or a quarter so as not to fold over
    size_t snapsUndone = 0;      // snaps undone for folding over even at a quarter
    size_t cornersSnapped = 0;   // vertexes placed where two or more average lines cross (before the fold check)
    size_t clusteredVertexes = 0;  // vertexes (snapFirst: springl corners) gathered at the mean of a cluster (before the fold check)
    size_t cornersOnEdges = 0;     // snapFirst: springl corners projected onto a neighboring edge (before the fold check)
    double snapFirstMs = 0.0;      // snapFirst: the whole time, snapping and welding
    size_t zipperSplits = 0;       // step 8: edges split at a vertex lying on them
    size_t zipperMerges = 0;       // step 8: vertex pairs merged to zip two edges into one
    size_t holesFound = 0;           // step 9: closed loops of open edges
    size_t holesFilledDelaunay = 0;  // step 9: planar holes filled by a Delaunay triangulation
    size_t holesFilledFront = 0;     // step 9: holes filled by dilating their neighboring regions
    size_t holesFilledOverlap = 0;   // step 9: holes covered by an overlap patch (covered, unclean, or no sound fill)
    size_t holesUnclean = 0;         // step 9: holes whose loop passes a vertex twice
    size_t holesLeftOpen = 0;        // step 9: loops left open (an outline, covered by another region, or no sound fill)
    size_t holeTriangles = 0;        // step 9: triangles added
    size_t pinchesSeparated = 0;     // vertexes left in more than one fan of triangles, given one copy per fan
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
