#include <tsdf/MeshRepair.hpp>

#include <algorithm>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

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

// Joins the corners (3 * face + k) of two faces at both ends of the edge they share.
void joinCorners(const TriMesh &mesh, const EdgeUse &p, const EdgeUse &q, DisjointSets &corners)
{
    for (const uint32_t v : {p.a, p.b}) {
        uint32_t found[2] = {0, 0};
        const uint32_t faces[2] = {p.face, q.face};
        for (int side = 0; side < 2; side++) {
            for (uint32_t k = 0; k < 3; k++) {
                if (mesh.triangles[faces[side]][k] == v) found[side] = 3 * faces[side] + k;
            }
        }
        corners.join(found[0], found[1]);
    }
}
}  // namespace

RepairReport repairMesh(TriMesh &mesh, int minPieceTriangles)
{
    RepairReport report;
    removeSmallPieces(mesh, minPieceTriangles, report);

    // Pair up the faces at each edge. Corners joined through paired faces share a vertex.
    const std::vector<EdgeUse> uses = edgeUses(mesh);
    DisjointSets corners(3 * mesh.triangles.size());
    struct Pair {
        double flatness;
        size_t i, j;
    };
    std::vector<Pair> pairs;
    std::vector<uint8_t> paired(uses.size(), 0);
    forEachEdge(uses, [&](size_t first, size_t last) {
        if (last - first == 2) {
            if (uses[first].forward != uses[first + 1].forward) joinCorners(mesh, uses[first], uses[first + 1], corners);
            return;
        }
        pairs.clear();
        for (size_t i = first; i < last; i++) {
            const Vec3d n = normalOf(mesh, uses[i].face).normalized();
            for (size_t j = i + 1; j < last; j++) {
                if (uses[i].forward != uses[j].forward) pairs.push_back({n.dot(normalOf(mesh, uses[j].face).normalized()), i, j});
            }
        }
        // Uses are in face order, so this breaks ties by face.
        std::sort(pairs.begin(), pairs.end(), [](const Pair &p, const Pair &q) {
            if (p.flatness != q.flatness) return p.flatness > q.flatness;
            return std::tie(p.i, p.j) < std::tie(q.i, q.j);
        });
        for (const Pair &p : pairs) {
            if (paired[p.i] || paired[p.j]) continue;
            paired[p.i] = paired[p.j] = 1;
            joinCorners(mesh, uses[p.i], uses[p.j], corners);
        }
    });

    // The corners at each vertex, in order.
    const size_t vertexCount = mesh.vertexes.size();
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
        if (roots.size() < 2) continue;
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
        if (last - first != 1) return;
        const Position a = positionOf(mesh.vertexes[uses[first].a]), b = positionOf(mesh.vertexes[uses[first].b]);
        edges.push_back({std::min(a, b), std::max(a, b)});
    });
    std::sort(edges.begin(), edges.end());
    return edges;
}
}  // namespace springls::tsdf
