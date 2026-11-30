#pragma once
// Gets a TSDF mesh ready for meshlet-optimizer, which needs a manifold mesh where every vertex has its own position.
#include <core/Common3D.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace springls::tsdf
{
struct TriMesh {
    Points3 vertexes;
    std::vector<std::array<uint32_t, 3>> triangles;
    std::vector<float> vertexScales;  // each vertex's cell width, h
};

struct RepairReport {
    size_t piecesRemoved = 0, trianglesRemoved = 0;
    size_t verticesCopied = 0;  // extra copies made
    size_t verticesMoved = 0;   // others that were in the same place as another vertex
    size_t edgesSplit = 0;      // given a vertex in the middle, as copies weren't enough to separate them
};

// Removes pieces (connected by edges) with fewer than minPieceTriangles triangles. Then copies vertices so that
// every edge has at most two faces and every vertex has one fan of them. If two surfaces share an edge and are also
// connected around both its ends, one of them gets a vertex in the middle of its edge instead. Copies, new
// vertices, and any others in the same place as another one, move slightly towards their own faces, without flipping
// any. Afterwards, every vertex has its own position. Throws std::runtime_error if float positions are too far apart for that.
RepairReport repairMesh(TriMesh &mesh, int minPieceTriangles);

// The positions of open edges, each with its smaller end first. Sorted, so meshes can be compared. An edge is open
// if its faces don't use it equally often in each direction. Just counting them would be wrong when a coarser level has
// another, closed edge between the same two vertices.
using EdgePosition = std::array<std::array<float, 3>, 2>;
std::vector<EdgePosition> openEdges(const TriMesh &mesh);
}  // namespace springls::tsdf
