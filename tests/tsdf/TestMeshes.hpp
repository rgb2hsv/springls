#pragma once
// Meshes for the TSDF tests, and checks that don't use the code being tested.
#include <tsdf/MeshRepair.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <utility>
#include <vector>

namespace tsdf_test
{
using springls::Vec3;
using springls::tsdf::TriMesh;

// Faces on each edge, by vertex index.
inline std::map<std::pair<uint32_t, uint32_t>, int> edgeFaces(const TriMesh &mesh)
{
    std::map<std::pair<uint32_t, uint32_t>, int> count;
    for (const auto &t : mesh.triangles) {
        for (int k = 0; k < 3; k++) count[std::minmax(t[k], t[(k + 1) % 3])]++;
    }
    return count;
}
inline size_t countEdges(const TriMesh &mesh, const std::function<bool(int faces)> &wanted)
{
    size_t n = 0;
    for (const auto &[edge, faces] : edgeFaces(mesh)) n += wanted(faces);
    return n;
}

// Whether every vertex's faces form one fan (connected by the edges that touch the vertex).
inline bool hasSingleFans(const TriMesh &mesh)
{
    std::vector<std::vector<size_t>> facesOf(mesh.vertexes.size());
    for (size_t f = 0; f < mesh.triangles.size(); f++) {
        for (uint32_t v : mesh.triangles[f]) facesOf[v].push_back(f);
    }
    for (uint32_t v = 0; v < facesOf.size(); v++) {
        if (facesOf[v].empty()) continue;
        std::vector<size_t> reached{facesOf[v][0]};
        for (size_t i = 0; i < reached.size(); i++) {
            for (size_t g : facesOf[v]) {
                if (std::find(reached.begin(), reached.end(), g) != reached.end()) continue;
                int shared = 0;
                for (uint32_t a : mesh.triangles[reached[i]]) {
                    for (uint32_t b : mesh.triangles[g]) shared += a == b;
                }
                if (shared >= 2) reached.push_back(g);
            }
        }
        if (reached.size() != facesOf[v].size()) return false;
    }
    return true;
}

inline Vec3 faceNormal(const TriMesh &mesh, size_t f)
{
    const auto &t = mesh.triangles[f];
    return (mesh.vertexes[t[1]] - mesh.vertexes[t[0]]).cross(mesh.vertexes[t[2]] - mesh.vertexes[t[0]]);
}

// A grid of n x m cells of the given size, in two triangles each, without the cells that `keep` leaves out.
inline TriMesh grid(int n, int m, float size, const std::function<float(float, float)> &height = {},
                    const std::function<bool(int, int)> &keep = {}, const Vec3 &origin = Vec3::Zero())
{
    TriMesh all;
    for (int y = 0; y <= m; y++) {
        for (int x = 0; x <= n; x++) {
            const float px = size * static_cast<float>(x), py = size * static_cast<float>(y);
            all.vertexes.push_back(origin + Vec3(px, py, height ? height(px, py) : 0.0f));
        }
    }
    for (int y = 0; y < m; y++) {
        for (int x = 0; x < n; x++) {
            if (keep && !keep(x, y)) continue;
            const uint32_t a = static_cast<uint32_t>(y * (n + 1) + x), b = a + 1, c = a + static_cast<uint32_t>(n) + 1, d = c + 1;
            all.triangles.push_back({a, b, d});
            all.triangles.push_back({a, d, c});
        }
    }
    // Only keep the vertices that are used.
    TriMesh mesh;
    std::vector<uint32_t> to(all.vertexes.size(), ~0u);
    for (auto t : all.triangles) {
        for (uint32_t &v : t) {
            if (to[v] == ~0u) {
                to[v] = static_cast<uint32_t>(mesh.vertexes.size());
                mesh.vertexes.push_back(all.vertexes[v]);
            }
            v = to[v];
        }
        mesh.triangles.push_back(t);
    }
    mesh.vertexScales.assign(mesh.vertexes.size(), size);
    return mesh;
}

inline void append(TriMesh &mesh, const TriMesh &other)
{
    const uint32_t base = static_cast<uint32_t>(mesh.vertexes.size());
    mesh.vertexes.insert(mesh.vertexes.end(), other.vertexes.begin(), other.vertexes.end());
    mesh.vertexScales.insert(mesh.vertexScales.end(), other.vertexScales.begin(), other.vertexScales.end());
    for (const auto &t : other.triangles) mesh.triangles.push_back({t[0] + base, t[1] + base, t[2] + base});
}
}  // namespace tsdf_test

namespace tsdf_test
{
inline float bumps(float x, float y) { return 1.5f * std::sin(0.15f * x) * std::cos(0.11f * y) + 0.3f * std::sin(0.7f * x + 0.4f * y); }

// An n x n bumpy grid of unit cells with bad spots like the ones surface nets can make, spread evenly. `bowTies` are
// two cells that only touch at a corner, beside two missing cells. `fins` are flaps of two faces, standing on an
// edge that already has two, so it has four.
inline TriMesh damagedGrid(int n, int bowTies, int fins, const std::function<bool(int, int)> &keep = {})
{
    const int spots = bowTies + fins;
    const int across = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(spots))));
    const int step = n / (across + 1);
    const auto spot = [&](int i) { return std::pair<int, int>(step / 2 + step * (i % across) + 2, step / 2 + step * (i / across) + 2); };
    std::map<std::pair<int, int>, bool> missing;
    for (int i = 0; i < bowTies; i++) {
        const auto [x, y] = spot(i);
        missing[{x, y}] = missing[{x + 1, y + 1}] = true;
    }
    TriMesh mesh = grid(n, n, 1.0f, bumps, [&](int x, int y) { return (!keep || keep(x, y)) && !missing.count({x, y}); });
    std::map<std::pair<float, float>, uint32_t> at;
    for (uint32_t v = 0; v < mesh.vertexes.size(); v++) at[{mesh.vertexes[v].x(), mesh.vertexes[v].y()}] = v;
    for (int i = bowTies; i < spots; i++) {
        const auto [x, y] = spot(i);
        const uint32_t a = at.at({static_cast<float>(x), static_cast<float>(y)}), b = at.at({static_cast<float>(x + 1), static_cast<float>(y)});
        const Vec3 middle = 0.5f * (mesh.vertexes[a] + mesh.vertexes[b]);
        const uint32_t c = static_cast<uint32_t>(mesh.vertexes.size());
        mesh.vertexes.push_back(middle + Vec3(0, 0.3f, 1));
        mesh.vertexes.push_back(middle + Vec3(0, -0.3f, 1));
        mesh.vertexScales.insert(mesh.vertexScales.end(), {1.0f, 1.0f});
        mesh.triangles.push_back({a, b, c});
        mesh.triangles.push_back({b, a, c + 1});
    }
    return mesh;
}
}  // namespace tsdf_test
