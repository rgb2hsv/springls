// The only file in src/tsdf that includes meshlet-optimizer (see CMakeLists.txt, springls_tsdf_mopt).
#include <tsdf/MeshletLevels.hpp>

#include <hierarchy/LevelCracks.hpp>
#include <hierarchy/MeshletBuilder.hpp>
#include <mesh/MeshProjector.hpp>

#include <stdexcept>
#include <string>

namespace springls::tsdf
{
MeshletLevels buildMeshletLevels(const TriMesh &mesh, int levels)
{
    if (mesh.triangles.empty()) throw std::runtime_error("Can't build meshlets, because the mesh has no triangles");
    mopt::Mesh input;
    input.vertexLocations.assign(mesh.vertexes.begin(), mesh.vertexes.end());
    for (const auto &t : mesh.triangles) input.triIndexes.emplace_back(t[0], t[1], t[2]);
    input.updateVertexNormals();
    // Without UVs, the builder makes atlases, which are slow and aren't needed here. With the same UV everywhere,
    // it skips them, and there are no seams.
    input.texcoords.assign(3 * input.triIndexes.size(), mopt::Vector2f::Zero());

    mopt::MeshletParams params;
    params.maxDepth = levels;
    params.isometricUvs = false;
    params.relaxBorders = false;  // it can move vertices on open edges
    mopt::MeshletBuilder builder(params);
    const mopt::MeshProjector surface(input);
    builder.projectToSurface = [&surface](const mopt::Vector3f &p) { return surface.closestPoint(p); };
    try {
        builder.build(input);
    } catch (const std::exception &e) {
        throw std::runtime_error(std::string("meshlet-optimizer failed: ") + e.what());
    }
    if (builder.levels.empty()) throw std::runtime_error("meshlet-optimizer didn't make any levels");

    MeshletLevels result;
    std::vector<int> firstRegion{0};
    const mopt::RegionHierarchy &tree = builder.regionHierarchy;
    const std::vector<EdgePosition> edges = openEdges(mesh);
    for (size_t k = 0; k < builder.levels.size(); k++) {
        const mopt::LodLevel &from = builder.levels[k];
        TriMesh level;
        level.vertexes.assign(from.simplified.vertexLocations.begin(), from.simplified.vertexLocations.end());
        std::vector<MeshletRegion> regions(static_cast<size_t>(tree.nodeCount(static_cast<int>(k))));
        for (MeshletRegion &region : regions) region.level = static_cast<int>(k);
        for (size_t f = 0; f < from.simplified.triIndexes.size(); f++) {
            const mopt::Vector3u &t = from.simplified.triIndexes[f];
            level.triangles.push_back({t.x(), t.y(), t.z()});
            regions.at(static_cast<size_t>(from.simplifiedFaceRegion[f])).triangles.push_back(static_cast<uint32_t>(f));
        }
        if (openEdges(level) != edges) throw std::runtime_error("meshlet-optimizer changed the mesh's open edges at level " + std::to_string(k));
        if (k == 0 && level.vertexes.size() == mesh.vertexScales.size()) level.vertexScales = mesh.vertexScales;
        result.meshes.push_back(std::move(level));
        result.regions.insert(result.regions.end(), std::make_move_iterator(regions.begin()), std::make_move_iterator(regions.end()));
        firstRegion.push_back(static_cast<int>(result.regions.size()));
    }
    const mopt::LevelCrackReport cracks = mopt::MeasureLevelCracks(builder.levels, tree);
    for (const mopt::LevelPairCracks &pair : cracks.pairs) {
        if (pair.fineOff > 0 || pair.coarseMissing > 0) {
            throw std::runtime_error("meshlet-optimizer left cracks between levels " + std::to_string(pair.fine) + " and " + std::to_string(pair.coarse) +
                                     ": " + std::to_string(pair.fineOff) + " vertices off the border and " + std::to_string(pair.coarseMissing) + " missing");
        }
    }
    linkMeshletRegions(firstRegion, tree.parent, tree.splitFrom, result);
    return result;
}
}  // namespace springls::tsdf
