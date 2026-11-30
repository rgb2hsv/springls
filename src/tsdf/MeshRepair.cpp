#include <tsdf/MeshRepair.hpp>

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace springls::tsdf
{
namespace
{
using Position = std::array<float, 3>;
Position positionOf(const Vec3 &p) { return {p.x(), p.y(), p.z()}; }

// One face's use of an edge.
struct EdgeUse {
    uint32_t a, b;  // a < b
    uint32_t face;
    bool forward;  // the face goes from a to b
};

// Sorted, so each edge's faces are together and in order.
std::vector<EdgeUse> edgeUses(const TriMesh &mesh)
{
    std::vector<EdgeUse> uses;
    uses.reserve(3 * mesh.triangles.size());
    for (size_t f = 0; f < mesh.triangles.size(); f++) {
        for (int k = 0; k < 3; k++) {
            const uint32_t a = mesh.triangles[f][k], b = mesh.triangles[f][(k + 1) % 3];
            uses.push_back({std::min(a, b), std::max(a, b), static_cast<uint32_t>(f), a < b});
        }
    }
    std::sort(uses.begin(), uses.end(), [](const EdgeUse &p, const EdgeUse &q) { return std::tie(p.a, p.b, p.face) < std::tie(q.a, q.b, q.face); });
    return uses;
}

// Calls visit(first, last) for each edge's range of uses.
template <class Visit>
void forEachEdge(const std::vector<EdgeUse> &uses, Visit &&visit)
{
    for (size_t first = 0; first < uses.size();) {
        size_t last = first + 1;
        while (last < uses.size() && uses[last].a == uses[first].a && uses[last].b == uses[first].b) last++;
        visit(first, last);
        first = last;
    }
}

struct DisjointSets {
    std::vector<uint32_t> parent;
    explicit DisjointSets(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0u); }
    uint32_t find(uint32_t i)
    {
        while (parent[i] != i) i = parent[i] = parent[parent[i]];
        return i;
    }
    // The smaller index becomes the root, so the result doesn't depend on the order.
    void join(uint32_t i, uint32_t j)
    {
        i = find(i);
        j = find(j);
        parent[std::max(i, j)] = std::min(i, j);
    }
};

Vec3d normalOf(const TriMesh &mesh, uint32_t face)
{
    const auto &t = mesh.triangles[face];
    const Vec3d a = mesh.vertexes[t[0]].cast<double>(), b = mesh.vertexes[t[1]].cast<double>(), c = mesh.vertexes[t[2]].cast<double>();
    return (b - a).cross(c - a);
}

void removeSmallPieces(TriMesh &mesh, int minPieceTriangles, RepairReport &report)
{
    const size_t faceCount = mesh.triangles.size();
    const std::vector<EdgeUse> uses = edgeUses(mesh);
    DisjointSets pieces(faceCount);
    forEachEdge(uses, [&](size_t first, size_t last) {
        for (size_t i = first + 1; i < last; i++) pieces.join(uses[first].face, uses[i].face);
    });
    std::vector<size_t> size(faceCount, 0);
    for (uint32_t f = 0; f < faceCount; f++) size[pieces.find(f)]++;
    for (size_t n : size) report.piecesRemoved += n > 0 && n < static_cast<size_t>(std::max(0, minPieceTriangles));
    if (report.piecesRemoved == 0) return;

    std::vector<std::array<uint32_t, 3>> kept;
    for (uint32_t f = 0; f < faceCount; f++) {
        if (size[pieces.find(f)] >= static_cast<size_t>(minPieceTriangles)) kept.push_back(mesh.triangles[f]);
    }
    report.trianglesRemoved = faceCount - kept.size();
    mesh.triangles = std::move(kept);

    // Remove vertices that nothing uses any more.
    std::vector<uint32_t> to(mesh.vertexes.size(), 0);
    for (const auto &t : mesh.triangles) {
        for (uint32_t v : t) to[v] = 1;
    }
    uint32_t next = 0;
    for (uint32_t v = 0; v < to.size(); v++) {
        if (to[v] == 0) continue;
        mesh.vertexes[next] = mesh.vertexes[v];
        mesh.vertexScales[next] = mesh.vertexScales[v];
        to[v] = next++;
    }
    mesh.vertexes.resize(next);
    mesh.vertexScales.resize(next);
    for (auto &t : mesh.triangles) {
        for (uint32_t &v : t) v = to[v];
    }
}

// A face's corner (3 * face + k) at a vertex.
uint32_t cornerAt(const TriMesh &mesh, uint32_t face, uint32_t vertex)
{
    for (uint32_t k = 0; k < 3; k++) {
        if (mesh.triangles[face][k] == vertex) return 3 * face + k;
    }
    return 3 * face;  // not reached, as the face has the vertex
}

// One or two paired faces on an edge.
struct EdgeSide {
    uint32_t a, b;
    std::vector<uint32_t> faces;
};

// Pairs up the faces at each edge. Corners joined through paired faces are put in one set, as they'll share a vertex.
// Returns the sides that copying vertices can't separate, because another side of the same edge is in the same sets
// at both ends.
std::vector<EdgeSide> pairFaces(const TriMesh &mesh, DisjointSets &corners)
{
    struct Pair {
        double flatness;
        size_t i, j;
    };
    const std::vector<EdgeUse> uses = edgeUses(mesh);
    std::vector<Pair> pairs;
    std::vector<uint8_t> paired(uses.size(), 0);
    std::vector<std::vector<EdgeSide>> shared;  // the sides of each edge that has more than one
    forEachEdge(uses, [&](size_t first, size_t last) {
        if (last - first == 1) return;
        pairs.clear();
        for (size_t i = first; i < last; i++) {
            const Vec3d n = last - first > 2 ? normalOf(mesh, uses[i].face).normalized() : Vec3d::Zero();
            for (size_t j = i + 1; j < last; j++) {
                if (uses[i].forward == uses[j].forward) continue;
                pairs.push_back({last - first > 2 ? n.dot(normalOf(mesh, uses[j].face).normalized()) : 0.0, i, j});
            }
        }
        // Uses are in face order, so this breaks ties by face.
        std::sort(pairs.begin(), pairs.end(), [](const Pair &p, const Pair &q) {
            if (p.flatness != q.flatness) return p.flatness > q.flatness;
            return std::tie(p.i, p.j) < std::tie(q.i, q.j);
        });
        std::vector<EdgeSide> sides;
        for (const Pair &p : pairs) {
            if (paired[p.i] || paired[p.j]) continue;
            paired[p.i] = paired[p.j] = 1;
            const uint32_t f = uses[p.i].face, g = uses[p.j].face;
            for (const uint32_t v : {uses[first].a, uses[first].b}) corners.join(cornerAt(mesh, f, v), cornerAt(mesh, g, v));
            sides.push_back({uses[first].a, uses[first].b, {f, g}});
        }
        for (size_t i = first; i < last; i++) {
            if (!paired[i]) sides.push_back({uses[first].a, uses[first].b, {uses[i].face}});
        }
        if (sides.size() > 1) shared.push_back(std::move(sides));
    });

    std::vector<EdgeSide> stuck;
    for (const std::vector<EdgeSide> &sides : shared) {
        std::set<std::pair<uint32_t, uint32_t>> seen;
        for (const EdgeSide &side : sides) {
            const uint32_t atA = corners.find(cornerAt(mesh, side.faces[0], side.a)), atB = corners.find(cornerAt(mesh, side.faces[0], side.b));
            if (!seen.insert({atA, atB}).second) stuck.push_back(side);
        }
    }
    return stuck;
}

// Adds a vertex in the middle of a side's edge, which divides each of its faces in two.
void splitSide(TriMesh &mesh, const EdgeSide &side)
{
    const uint32_t middle = static_cast<uint32_t>(mesh.vertexes.size());
    const Vec3 position = (0.5 * (mesh.vertexes[side.a].cast<double>() + mesh.vertexes[side.b].cast<double>())).cast<float>();
    const float scale = std::min(mesh.vertexScales[side.a], mesh.vertexScales[side.b]);
    mesh.vertexes.push_back(position);
    mesh.vertexScales.push_back(scale);
    for (uint32_t f : side.faces) {
        std::array<uint32_t, 3> other = mesh.triangles[f];
        for (uint32_t &v : mesh.triangles[f]) {
            if (v == side.b) v = middle;
        }
        for (uint32_t &v : other) {
            if (v == side.a) v = middle;
        }
        mesh.triangles.push_back(other);
    }
}
}  // namespace

RepairReport repairMesh(TriMesh &mesh, int minPieceTriangles)
{
    RepairReport report;
    removeSmallPieces(mesh, minPieceTriangles, report);

    // Split the sides that copies can't separate. That changes their faces, so if two of them share a face, leave one
    // until the next time. Each side that's split leaves its edge, and its new edges are only its own.
    const size_t firstMiddle = mesh.vertexes.size();
    DisjointSets corners(0);
    while (true) {
        corners = DisjointSets(3 * mesh.triangles.size());
        const std::vector<EdgeSide> stuck = pairFaces(mesh, corners);
        if (stuck.empty()) break;
        std::vector<uint8_t> changed(mesh.triangles.size(), 0);
        for (const EdgeSide &side : stuck) {
            if (std::any_of(side.faces.begin(), side.faces.end(), [&](uint32_t f) { return changed[f] != 0; })) continue;
            for (uint32_t f : side.faces) changed[f] = 1;
            splitSide(mesh, side);
            report.edgesSplit++;
        }
    }

    // The corners at each vertex, in order.
    const size_t vertexCount = mesh.vertexes.size();  // including the new ones
    std::vector<uint32_t> start(vertexCount + 1, 0), cornersOf(3 * mesh.triangles.size());
    for (const auto &t : mesh.triangles) {
        for (uint32_t v : t) start[v + 1]++;
    }
    std::partial_sum(start.begin(), start.end(), start.begin());
    std::vector<uint32_t> fill(start.begin(), start.end() - 1);
    for (uint32_t c = 0; c < cornersOf.size(); c++) cornersOf[fill[mesh.triangles[c / 3][c % 3]]++] = c;

    // Copy the vertices with more than one group of corners. The first group keeps the old vertex.
    struct Copy {
        uint32_t vertex;
        std::vector<uint32_t> faces;
    };
    std::vector<std::vector<Copy>> split;
    // Vertices can be in the same place without being copies, where the surface goes through a grid corner.
    std::multiset<Position> positions;
    for (const Vec3 &p : mesh.vertexes) positions.insert(positionOf(p));
    for (uint32_t v = 0; v < vertexCount; v++) {
        std::vector<uint32_t> roots;
        std::vector<Copy> copies;
        for (uint32_t i = start[v]; i < start[v + 1]; i++) {
            const uint32_t root = corners.find(cornersOf[i]);
            const size_t group = static_cast<size_t>(std::find(roots.begin(), roots.end(), root) - roots.begin());
            if (group == roots.size()) {
                roots.push_back(root);
                copies.emplace_back();
            }
            copies[group].faces.push_back(cornersOf[i] / 3);
        }
        // New vertices start on the edge they split, so they have to move too.
        if (roots.empty()) continue;
        if (roots.size() == 1 && v < firstMiddle) {
            if (positions.count(positionOf(mesh.vertexes[v])) == 1) continue;
            report.verticesMoved++;
        }
        for (size_t g = 0; g < copies.size(); g++) {
            copies[g].vertex = g == 0 ? v : static_cast<uint32_t>(mesh.vertexes.size());
            if (g == 0) continue;
            const Vec3 position = mesh.vertexes[v];
            const float scale = mesh.vertexScales[v];
            mesh.vertexes.push_back(position);
            mesh.vertexScales.push_back(scale);
            report.verticesCopied++;
        }
        split.push_back(std::move(copies));
    }
    for (const std::vector<Copy> &copies : split) {
        for (size_t g = 1; g < copies.size(); g++) {
            for (uint32_t f : copies[g].faces) {
                for (uint32_t &v : mesh.triangles[f]) {
                    if (v == copies[0].vertex) v = copies[g].vertex;
                }
            }
        }
    }
    if (split.empty()) return report;

    // Move each copy towards its own faces, to a position that no other vertex has.
    std::multiset<Position> used;
    for (const Vec3 &p : mesh.vertexes) used.insert(positionOf(p));
    for (const std::vector<Copy> &copies : split) {
        for (const Copy &copy : copies) {
            const Vec3 old = mesh.vertexes[copy.vertex];
            Vec3d target = Vec3d::Zero();
            std::vector<Vec3d> normals;
            for (uint32_t f : copy.faces) {
                for (uint32_t v : mesh.triangles[f]) target += mesh.vertexes[v].cast<double>() / 3.0;
                normals.push_back(normalOf(mesh, f));
            }
            const Vec3d direction = (target / static_cast<double>(copy.faces.size()) - old.cast<double>()).normalized();
            used.erase(used.find(positionOf(old)));
            double step = 0.01 * mesh.vertexScales[copy.vertex];
            bool moved = false;
            for (int attempt = 0; attempt < 64 && !moved; attempt++, step /= 2) {
                Vec3 &p = mesh.vertexes[copy.vertex];
                p = (old.cast<double>() + step * direction).cast<float>();
                moved = !used.contains(positionOf(p));
                for (size_t i = 0; i < normals.size() && moved; i++) {
                    if (normals[i].squaredNorm() > 0) moved = normals[i].dot(normalOf(mesh, copy.faces[i])) > 0;
                }
            }
            if (!moved) {
                throw std::runtime_error("Can't separate the surfaces at a non-manifold vertex, because float positions near (" + std::to_string(old.x()) +
                                         ", " + std::to_string(old.y()) + ", " + std::to_string(old.z()) + ") are too far apart");
            }
            used.insert(positionOf(mesh.vertexes[copy.vertex]));
        }
    }
    return report;
}

std::vector<EdgePosition> openEdges(const TriMesh &mesh)
{
    const std::vector<EdgeUse> uses = edgeUses(mesh);
    std::vector<EdgePosition> edges;
    forEachEdge(uses, [&](size_t first, size_t last) {
        // Faces that use it in opposite directions close it. Any that are left over are open.
        int open = 0;
        for (size_t i = first; i < last; i++) open += uses[i].forward ? 1 : -1;
        const Position a = positionOf(mesh.vertexes[uses[first].a]), b = positionOf(mesh.vertexes[uses[first].b]);
        edges.insert(edges.end(), static_cast<size_t>(std::abs(open)), EdgePosition{std::min(a, b), std::max(a, b)});
    });
    std::sort(edges.begin(), edges.end());
    return edges;
}
}  // namespace springls::tsdf
