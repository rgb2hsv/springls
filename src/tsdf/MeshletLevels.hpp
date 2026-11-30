#pragma once
// meshlet-optimizer's levels of detail for an open triangle mesh, and which regions have to change level together.
// Only src/tsdf/mopt/MeshletLevels.cpp sees meshlet-optimizer.
#include <tsdf/MeshRepair.hpp>

#include <vector>

namespace springls::tsdf
{
constexpr int kNoGroup = -1;

struct MeshletRegion {
    int level = 0;
    int madeBy = kNoGroup;      // the group this region is part of the replacement for; none at level 0
    int replacedBy = kNoGroup;  // the group that replaces this region; none at the top
    std::vector<uint32_t> triangles;  // in meshes[level]
};

// Replaces the regions in `from` with those in `to` at the next level: one region, or both halves if it was split.
struct MeshletGroup {
    std::vector<int> from, to;
};

struct MeshletLevels {
    std::vector<TriMesh> meshes;  // without vertexScales; level 0 is the input, apart from a few fixed flat triangles
    std::vector<MeshletRegion> regions;
    std::vector<MeshletGroup> groups;  // lower levels first
};

// Fills in the groups, and each region's madeBy and replacedBy. Level k's regions start at firstRegion[k], which has
// one extra entry for the end. parent[k][node] is the unit that replaces a node at level k. splitFrom[k][node] is
// the unit that a node at level k is part of: itself, unless it's the second half of a split.
void linkMeshletRegions(const std::vector<int> &firstRegion, const std::vector<std::vector<int>> &parent,
                        const std::vector<std::vector<int>> &splitFrom, MeshletLevels &levels);

// Builds up to `levels` levels above the mesh, which needs to have been through repairMesh(). Open edges stay exactly
// as they are, and levels meet without cracks. Throws std::runtime_error if either isn't true, or if it fails.
MeshletLevels buildMeshletLevels(const TriMesh &mesh, int levels);
}  // namespace springls::tsdf
