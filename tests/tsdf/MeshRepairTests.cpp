#include "../Check.hpp"
#include "TestMeshes.hpp"

#include <set>
#include <stdexcept>

using namespace springls;
using namespace springls::tsdf;
using namespace tsdf_test;

namespace
{
std::array<float, 3> key(const Vec3 &p) { return {p.x(), p.y(), p.z()}; }

bool allPositionsDiffer(const TriMesh &mesh)
{
    std::set<std::array<float, 3>> seen;
    for (const Vec3 &p : mesh.vertexes) {
        if (!seen.insert(key(p)).second) return false;
    }
    return true;
}

// A strip of `count` triangles along x.
TriMesh strip(int count, const Vec3 &origin)
{
    TriMesh mesh;
    for (int i = 0; i < count + 2; i++) mesh.vertexes.push_back(origin + Vec3(0.5f * static_cast<float>(i), static_cast<float>(i % 2), 0));
    for (uint32_t i = 0; i < static_cast<uint32_t>(count); i++) {
        if (i % 2 == 0) mesh.triangles.push_back({i, i + 2, i + 1});
        else mesh.triangles.push_back({i, i + 1, i + 2});
    }
    mesh.vertexScales.assign(mesh.vertexes.size(), 1.0f);
    return mesh;
}

// Two triangles that only share vertex 0.
TriMesh bowTie(float size, float h, const Vec3 &origin = Vec3::Zero())
{
    TriMesh mesh;
    mesh.vertexes = {origin, origin + size * Vec3(1, 0, 0), origin + size * Vec3(1, 1, 0), origin - size * Vec3(1, 0, 0), origin - size * Vec3(1, 1, 0)};
    mesh.triangles = {{0, 1, 2}, {0, 3, 4}};
    mesh.vertexScales.assign(5, h);
    return mesh;
}
}  // namespace

TEST(repair_removes_small_pieces)
{
    TriMesh mesh = strip(49, Vec3(0, 0, 0));
    append(mesh, strip(50, Vec3(0, 10, 0)));
    RepairReport report = repairMesh(mesh, 50);
    CHECK(report.piecesRemoved == 1 && report.trianglesRemoved == 49);
    CHECK(mesh.triangles.size() == 50 && mesh.vertexes.size() == 52 && mesh.vertexScales.size() == 52);
    for (const Vec3 &p : mesh.vertexes) CHECK(p.y() >= 10);

    // Two strips of 30 that only share a vertex are two pieces, not one of 60.
    TriMesh touching = strip(30, Vec3(0, 0, 0));
    TriMesh second = strip(30, Vec3(0, 0, 0));
    for (Vec3 &p : second.vertexes) p = -p;
    append(touching, second);
    for (auto &t : touching.triangles) {
        for (uint32_t &v : t) {
            if (v == 32) v = 0;  // the second strip's first vertex
        }
    }
    report = repairMesh(touching, 50);
    CHECK(report.piecesRemoved == 2 && touching.triangles.empty() && touching.vertexes.empty());
}

TEST(repair_splits_bow_tie)
{
    TriMesh mesh = bowTie(1, 1);
    const RepairReport report = repairMesh(mesh, 0);
    CHECK(report.verticesCopied == 1 && report.trianglesRemoved == 0);
    CHECK(mesh.triangles.size() == 2 && mesh.vertexes.size() == 6);
    CHECK(hasSingleFans(mesh) && allPositionsDiffer(mesh));
    if (mesh.triangles.size() == 2 && mesh.vertexes.size() == 6) {
        // Both copies move 0.01 h from the old position, each towards its own triangle.
        const Vec3 a = mesh.vertexes[mesh.triangles[0][0]], b = mesh.vertexes[mesh.triangles[1][0]];
        CHECK_NEAR(a.norm(), 0.01f, 1e-6f);
        CHECK_NEAR(b.norm(), 0.01f, 1e-6f);
        CHECK(a.x() > 0 && b.x() < 0);
    }
    CHECK(openEdges(mesh).size() == 6);
}

TEST(repair_pairs_flattest_faces)
{
    // Four faces on the edge from (0, 0, 0) to (0, 0, 1). Their outer corners are at these angles. Faces at 0 and 170
    // degrees are almost flat together, and so are those at 80 and 260.
    for (const bool reverseOrder : {false, true}) {
        TriMesh mesh;
        mesh.vertexes = {Vec3(0, 0, 0), Vec3(0, 0, 1)};
        const float angles[4] = {0, 170, 80, 260};
        std::vector<std::array<uint32_t, 3>> faces;
        for (int k = 0; k < 4; k++) {
            const float a = angles[k] * kPi / 180.0f;
            mesh.vertexes.push_back(Vec3(std::cos(a), std::sin(a), 0.5f));
            const uint32_t v = static_cast<uint32_t>(2 + k);
            // Each pair crosses the edge in opposite directions.
            if (k % 2 == 0) faces.push_back({0, 1, v});
            else faces.push_back({1, 0, v});
        }
        if (reverseOrder) std::reverse(faces.begin(), faces.end());
        mesh.triangles = faces;
        mesh.vertexScales.assign(mesh.vertexes.size(), 1.0f);
        const RepairReport report = repairMesh(mesh, 0);
        CHECK(mesh.triangles.size() == 4 && report.verticesCopied == 2);
        CHECK(countEdges(mesh, [](int n) { return n > 2; }) == 0);
        CHECK(countEdges(mesh, [](int n) { return n == 2; }) == 2);
        CHECK(hasSingleFans(mesh) && allPositionsDiffer(mesh));
        // Outer corners keep their index, so find which of them share copies.
        std::map<uint32_t, std::set<uint32_t>> inner;
        for (const auto &t : mesh.triangles) {
            uint32_t outer = 0;
            std::set<uint32_t> others;
            for (uint32_t v : t) {
                bool isOuter = false;
                for (int k = 0; k < 4; k++) {
                    const float a = angles[k] * kPi / 180.0f;
                    if ((mesh.vertexes[v] - Vec3(std::cos(a), std::sin(a), 0.5f)).norm() < 1e-6f) {
                        outer = static_cast<uint32_t>(k);
                        isOuter = true;
                    }
                }
                if (!isOuter) others.insert(v);
            }
            inner[outer] = others;
        }
        CHECK(inner[0] == inner[1] && inner[2] == inner[3] && inner[0] != inner[2]);
    }
    // Faces that cross the edge in the same direction can't be paired.
    TriMesh mesh;
    mesh.vertexes = {Vec3(0, 0, 0), Vec3(0, 0, 1), Vec3(1, 0, 0.5f), Vec3(-1, 0, 0.5f), Vec3(0, 1, 0.5f)};
    mesh.triangles = {{0, 1, 2}, {0, 1, 3}, {0, 1, 4}};
    mesh.vertexScales.assign(5, 1.0f);
    repairMesh(mesh, 0);
    CHECK(mesh.triangles.size() == 3 && countEdges(mesh, [](int n) { return n != 1; }) == 0);
    CHECK(allPositionsDiffer(mesh));
}

TEST(repair_never_flips_triangles)
{
    // 0.01 h is 10 times the triangles' size, so the move has to be halved several times.
    for (const float size : {1.0f, 0.001f}) {
        TriMesh mesh = bowTie(size, 1);
        std::vector<Vec3> before;
        for (size_t f = 0; f < mesh.triangles.size(); f++) before.push_back(faceNormal(mesh, f));
        const RepairReport report = repairMesh(mesh, 0);
        CHECK(report.verticesCopied == 1 && mesh.triangles.size() == 2);
        CHECK(allPositionsDiffer(mesh));
        for (size_t f = 0; f < mesh.triangles.size(); f++) CHECK(before[f].dot(faceNormal(mesh, f)) > 0);
    }
    // Triangles with no area are kept, and don't stop their neighbours being repaired.
    TriMesh flat = bowTie(1, 1);
    flat.vertexes[4] = flat.vertexes[3];
    CHECK(repairMesh(flat, 0).verticesCopied == 1 && flat.triangles.size() == 2);

    // Near 1e6, floats are 0.0625 apart, so copies can't be 0.01 from where they started.
    bool threw = false;
    TriMesh far = bowTie(1, 1, Vec3(1e6f, 1e6f, 1e6f));
    try {
        repairMesh(far, 0);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);
}

TEST(repair_leaves_clean_mesh_unchanged)
{
    TriMesh mesh = grid(8, 6, 0.5f, [](float x, float y) { return 0.1f * x * y; });
    const TriMesh before = mesh;
    const auto edges = openEdges(mesh);
    const RepairReport report = repairMesh(mesh, 50);
    CHECK(report.piecesRemoved == 0 && report.verticesCopied == 0);
    CHECK(mesh.vertexes == before.vertexes && mesh.triangles == before.triangles && mesh.vertexScales == before.vertexScales);
    CHECK(openEdges(mesh) == edges);
}

TEST(repair_finds_open_edges)
{
    // Three cells by two, with 10 edges around the outside.
    const TriMesh mesh = grid(3, 2, 1.0f);
    const auto edges = openEdges(mesh);
    CHECK(edges.size() == 10 && std::is_sorted(edges.begin(), edges.end()));
    for (const EdgePosition &e : edges) CHECK(e[0] < e[1]);
    const EdgePosition corner{{{0, 0, 0}, {1, 0, 0}}};
    CHECK(std::binary_search(edges.begin(), edges.end(), corner));
}
