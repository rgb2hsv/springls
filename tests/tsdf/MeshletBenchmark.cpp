// tsdf-meshlet-benchmark TRIANGLES: times repairMesh() and buildMeshletLevels() on a bumpy open mesh with about that
// many triangles. It has three pieces: one with 50 bow ties and 20 edges with four faces, one with 20 holes, and one
// with neither.
#include "TestMeshes.hpp"

#include <tsdf/MeshletLevels.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>

int main(int argc, char **argv)
{
    using namespace tsdf_test;
    const double wanted = argc == 2 ? std::atof(argv[1]) : 0;
    if (!(wanted >= 30000)) {
        std::fprintf(stderr, "usage: tsdf-meshlet-benchmark TRIANGLES (at least 30000)\n");
        return 2;
    }
    auto seconds = [start = std::chrono::steady_clock::now()]() mutable {
        const auto now = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(now - start).count();
        start = now;
        return s;
    };
    const int n = static_cast<int>(std::lround(std::sqrt(wanted / 6)));
    TriMesh mesh = damagedGrid(n, 50, 20);
    const int step = n / 5;
    const auto outsideHoles = [&](int x, int y) {
        const float dx = static_cast<float>(x % step - step / 2), dy = static_cast<float>(y % (n / 4) - n / 8);
        return x >= 5 * step || y >= 4 * (n / 4) || dx * dx + dy * dy > 0.04f * static_cast<float>(step * step);
    };
    append(mesh, grid(n, n, 1.0f, bumps, outsideHoles, springls::Vec3(static_cast<float>(n + 10), 0, 0)));
    append(mesh, grid(n, n, 1.0f, bumps, {}, springls::Vec3(0, static_cast<float>(n + 10), 0)));
    std::printf("made %zu triangles in %.1f s\n", mesh.triangles.size(), seconds());
    try {
        const auto report = springls::tsdf::repairMesh(mesh, 50);
        std::printf("repaired in %.1f s: copied %zu vertices, removed %zu triangles\n", seconds(), report.verticesCopied, report.trianglesRemoved);
        const auto levels = springls::tsdf::buildMeshletLevels(mesh, 4);
        std::printf("built levels in %.1f s\n", seconds());
        for (size_t k = 0; k < levels.meshes.size(); k++) {
            std::printf("level %zu: %zu triangles, %zu open edges\n", k, levels.meshes[k].triangles.size(), springls::tsdf::openEdges(levels.meshes[k]).size());
        }
    } catch (const std::exception &e) {
        std::printf("failed after %.1f s: %s\n", seconds(), e.what());
        return 1;
    }
    return 0;
}
