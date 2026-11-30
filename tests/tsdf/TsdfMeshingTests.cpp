#include "../Check.hpp"
#include "TestMeshes.hpp"
#include "TestViews.hpp"

#include <tsdf/TsdfGrid3D.hpp>

#include <random>

#ifdef SPRINGLS_OPENMP
#include <omp.h>
#endif

using namespace springls;
using namespace springls::tsdf;
using namespace tsdf_test;
using Key = TsdfGrid3D::Key;

namespace
{
constexpr double kPiD = 3.14159265358979323846;

Vec3d nodePosition(const TsdfGrid3D::Block &block, int n) { return block.origin() + block.h * Vec3d(n % 9, n / 9 % 9, n / 81); }

// Blocks of one level that fill a box.
void addBlocks(std::vector<Key> &keys, int exponent, const Vec3i &lo, const Vec3i &hi)
{
    const int size = 8 << exponent;
    for (int z = lo.z(); z < hi.z(); z += size) {
        for (int y = lo.y(); y < hi.y(); y += size) {
            for (int x = lo.x(); x < hi.x(); x += size) keys.push_back({exponent, {x / size - (x % size < 0), y / size - (y % size < 0), z / size - (z % size < 0)}});
        }
    }
}

// Gives every corner its exact distance, with a weight of 1 inside its own block's band and 0 outside.
void fill(TsdfGrid3D &grid, const std::function<double(const Vec3d &)> &distance)
{
    for (size_t b = 0; b < grid.blocks().size(); b++) {
        TsdfGrid3D::Block &block = grid.blockForTest(b);
        block.distance.resize(729);
        block.weight.resize(729);
        for (int n = 0; n < 729; n++) {
            const double d = distance(nodePosition(block, n));
            block.distance[n] = static_cast<float>(d);
            block.weight[n] = d > -3 * block.h && d < 4 * block.h ? 1.0f : 0.0f;
        }
    }
}

TsdfGrid3D fuse(const std::vector<DepthMap> &views)
{
    TsdfGrid3D grid(2);
    for (const DepthMap &view : views) grid.mark(view);
    grid.finishLayout();
    for (const DepthMap &view : views) grid.integrate(view);
    return grid;
}

Vec3d fibonacci(int i, int n)
{
    const double z = 1 - (2 * i + 1.0) / n, a = kPiD * (1 + std::sqrt(5.0)) * i, r = std::sqrt(1 - z * z);
    return Vec3d(r * std::cos(a), r * std::sin(a), z);
}

// How many triangles a line crosses, and whether they all face along it.
int crossings(const TriMesh &mesh, const Vec3d &origin, const Vec3d &direction, bool bothWays)
{
    int n = 0;
    for (const auto &t : mesh.triangles) {
        const Vec3d a = mesh.vertexes[t[0]].cast<double>(), e1 = mesh.vertexes[t[1]].cast<double>() - a, e2 = mesh.vertexes[t[2]].cast<double>() - a;
        const Vec3d p = direction.cross(e2);
        const double det = e1.dot(p);
        if (std::abs(det) < 1e-14) continue;
        const Vec3d s = origin - a, q = s.cross(e1);
        const double u = s.dot(p) / det, v = direction.dot(q) / det, distance = e2.dot(q) / det;
        n += u >= 0 && v >= 0 && u + v <= 1 && (bothWays || distance > 0);
    }
    return n;
}

size_t facingAway(const TriMesh &mesh, const std::function<Vec3d(const Vec3d &)> &outward)
{
    size_t n = 0;
    for (size_t f = 0; f < mesh.triangles.size(); f++) {
        const auto &t = mesh.triangles[f];
        const Vec3d normal = faceNormal(mesh, f).cast<double>();
        if (normal.norm() < 1e-9) continue;
        n += normal.dot(outward((mesh.vertexes[t[0]] + mesh.vertexes[t[1]] + mesh.vertexes[t[2]]).cast<double>() / 3)) <= 0;
    }
    return n;
}
}  // namespace

TEST(tsdf_sync_uses_finest_valid_copy)
{
    // 8 fine blocks (h = 1) fill a 16^3 box in the corner of a 32^3 one, and 7 coarse ones (h = 2) fill the rest. So
    // the two levels share faces, edges and a corner.
    std::vector<Key> keys;
    addBlocks(keys, 0, Vec3i(0, 0, 0), Vec3i(16, 16, 16));
    for (int i = 1; i < 8; i++) keys.push_back({1, {i & 1, i >> 1 & 1, i >> 2 & 1}});
    TsdfGrid3D grid(2);
    grid.setBlocksForTest(keys);
    size_t fine = 0;
    for (const auto &block : grid.blocks()) fine += block.h == 1;
    CHECK(fine == 8 && grid.blocks().size() == 15);

    // Corners shared by the two levels: in the middle of a face, on an edge and at a corner of the fine box.
    for (const Vec3d &at : {Vec3d(16, 6, 10), Vec3d(16, 16, 6), Vec3d(16, 16, 16)}) {
        struct Case {
            float fineDistance, fineWeight, coarseDistance, coarseWeight, distance, weight;
        };
        for (const Case &c : {Case{-3.5f, 1, -3.4f, 2, -3.4f, 2},      // the fine value is outside its own band
                              Case{-2.0f, 0.05f, -2.1f, 0.6f, -2.1f, 0.6f},  // the fine value has too little weight
                              Case{1.0f, 0.5f, 1.5f, 9, 1.0f, 0.5f},   // both are valid
                              Case{1.0f, 0.5f, 8.0f, 9, 1.0f, 0.5f},   // only the fine one is valid
                              Case{4.0f, 1, 8.0f, 1, 0, 0}, Case{-3.0f, 1, -6.0f, 1, 0, 0}}) {
            TsdfGrid3D copy = grid;
            const auto visit = [&](const std::function<void(TsdfGrid3D::Block &, int)> &use) {
                for (size_t b = 0; b < copy.blocks().size(); b++) {
                    TsdfGrid3D::Block &block = copy.blockForTest(b);
                    block.distance.resize(729, 0.0f);
                    block.weight.resize(729, 0.0f);
                    for (int n = 0; n < 729; n++) {
                        if ((nodePosition(block, n) - at).norm() < 1e-9) use(block, n);
                    }
                }
            };
            int copies = 0;
            visit([&](TsdfGrid3D::Block &block, int n) {
                block.distance[n] = block.h == 1 ? c.fineDistance : c.coarseDistance;
                block.weight[n] = block.h == 1 ? c.fineWeight : c.coarseWeight;
                copies++;
            });
            CHECK(copies >= 2);
            copy.synchronize();
            visit([&](TsdfGrid3D::Block &block, int n) {
                CHECK(block.weight[n] == c.weight);
                if (c.weight > 0) CHECK(block.distance[n] == c.distance);
            });
        }
    }

    // Corners that only the fine blocks have: one in the middle of a coarse face, and one in the middle of an edge.
    for (const Vec3d &at : {Vec3d(16, 5, 7), Vec3d(16, 5, 6), Vec3d(16, 16, 5)}) {
        for (const bool missing : {false, true}) {
            TsdfGrid3D copy = grid;
            fill(copy, [](const Vec3d &p) { return 0.1 * p.x() - 0.05 * p.y() + 0.02 * p.z(); });
            const double exact = 1.6 - 0.05 * at.y() + 0.02 * at.z();
            const Vec3d removed(16, at.y() == 16 ? 16 : 4, at.y() == 16 ? 4 : 6);  // one of the coarse corners around it
            for (size_t b = 0; b < copy.blocks().size(); b++) {
                TsdfGrid3D::Block &block = copy.blockForTest(b);
                for (int n = 0; n < 729; n++) {
                    if ((nodePosition(block, n) - at).norm() < 1e-9) block.distance[n] = 2.5f;  // replaced below
                    if (missing && (nodePosition(block, n) - removed).norm() < 1e-9) block.weight[n] = 0;
                }
            }
            copy.synchronize();
            int copies = 0;
            for (const auto &block : copy.blocks()) {
                for (int n = 0; n < 729; n++) {
                    if ((nodePosition(block, n) - at).norm() > 1e-9) continue;
                    copies++;
                    CHECK(block.h == 1 && (block.weight[n] >= 0.1f) == !missing);
                    if (!missing) CHECK_NEAR(block.distance[n], exact, 1e-5);
                }
            }
            CHECK(copies >= 1);
        }
    }
}

TEST(tsdf_level_change_has_no_holes)
{
    // Fine blocks fill the x < 0 half of a 64^3 box, and coarse ones fill the other.
    std::vector<Key> keys;
    addBlocks(keys, 0, Vec3i(-32, -32, -32), Vec3i(0, 32, 32));
    addBlocks(keys, 1, Vec3i(0, -32, -32), Vec3i(32, 32, 32));
    TsdfGrid3D empty(2);
    empty.setBlocksForTest(keys);
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> random(-1, 1);
    int failures = 0, failuresWithFinest = 0, crossed = 0;
    for (int i = 0; i <= 100; i++) {
        Vec3d normal(1, 1, 1);
        while (i > 0) {
            normal = Vec3d(random(rng), random(rng), random(rng));
            if (normal.norm() > 0.1 && normal.norm() < 1) break;
        }
        normal.normalize();
        const double offset = random(rng);
        for (const bool finest : {false, true}) {
            TsdfGrid3D grid = empty;
            fill(grid, [&](const Vec3d &p) { return normal.dot(p) - offset; });
            if (finest) grid.synchronizeWithFinestForTest();
            else grid.synchronize();
            const TriMesh mesh = grid.extractSurface();
            // Away from the outside, by at least 2 coarse cells.
            size_t open = 0, onBothSides = 0;
            for (const EdgePosition &e : openEdges(mesh)) {
                const Vec3d middle(0.5 * (e[0][0] + e[1][0]), 0.5 * (e[0][1] + e[1][1]), 0.5 * (e[0][2] + e[1][2]));
                open += middle.cwiseAbs().maxCoeff() < 28;
            }
            for (const auto &t : mesh.triangles) {
                const float lo = std::min({mesh.vertexes[t[0]].x(), mesh.vertexes[t[1]].x(), mesh.vertexes[t[2]].x()});
                const float hi = std::max({mesh.vertexes[t[0]].x(), mesh.vertexes[t[1]].x(), mesh.vertexes[t[2]].x()});
                onBothSides += lo < 0 && hi > 0;
            }
            if (finest) {
                failuresWithFinest += open > 0;
            } else {
                failures += open > 0 || mesh.triangles.empty();
                crossed += onBothSides > 10;
            }
        }
    }
    CHECK(failures == 0);
    CHECK(crossed >= 95);            // nearly all of them cross the level change
    CHECK(failuresWithFinest >= 20);  // and this test finds the problem it's for
}

TEST(tsdf_mesh_has_no_cracks_across_levels)
{
    std::vector<Key> keys;
    addBlocks(keys, 0, Vec3i(-64, -64, -64), Vec3i(-16, 64, 64));
    addBlocks(keys, 1, Vec3i(-16, -64, -64), Vec3i(32, 64, 64));
    addBlocks(keys, 2, Vec3i(32, -64, -64), Vec3i(64, 64, 64));
    TsdfGrid3D grid(2);
    grid.setBlocksForTest(keys);
    const Vec3d centre(0.3, -0.2, 0.1);
    fill(grid, [&](const Vec3d &p) { return (p - centre).norm() - 50; });
    grid.synchronize();
    const TriMesh mesh = grid.extractSurface();
    CHECK(mesh.triangles.size() > 10000 && openEdges(mesh).empty());
    CHECK(facingAway(mesh, [&](const Vec3d &p) { return Vec3d(p - centre); }) == 0);
    CHECK(mesh.vertexScales.size() == mesh.vertexes.size());
    size_t perLevel[3] = {0, 0, 0}, wrongScale = 0;
    for (size_t v = 0; v < mesh.vertexScales.size(); v++) {
        const float scale = mesh.vertexScales[v], x = mesh.vertexes[v].x();
        perLevel[scale == 1 ? 0 : scale == 2 ? 1 : 2]++;
        wrongScale += scale != (x < -16 ? 1 : x < 32 ? 2 : 4) && std::abs(x + 16) > 1e-3 && std::abs(x - 32) > 1e-3;
    }
    CHECK(wrongScale == 0 && perLevel[0] > 100 && perLevel[1] > 100 && perLevel[2] > 100);
}

TEST(tsdf_mask_stops_false_surfaces)
{
    // A flat plane with a round hole, 2 units across, seen from several places.
    const Surface plane = planeSurface(Vec3d(0, 0, 0.07), Vec3d(0, 0, 1));
    const Surface holed = [&](const Vec3d &origin, const Vec3d &ray) -> std::optional<double> {
        const auto depth = plane(origin, ray);
        if (!depth) return std::nullopt;
        const Vec3d p = origin + *depth * ray;
        if (std::hypot(p.x(), p.y()) < 1) return std::nullopt;
        return depth;
    };
    std::vector<DepthMap> views;
    for (int i = 0; i < 9; i++) {
        const Vec3d at(1.3 * (i % 3 - 1), 1.3 * (i / 3 - 1), 10);
        views.push_back(renderMap(lookAt(at, Vec3d(at.x(), at.y(), 0), 100, 100, 100), holed));
    }
    const TsdfGrid3D fused = fuse(views);
    const auto measure = [&](bool useMask) {
        TsdfGrid3D grid = fused;
        if (useMask) grid.synchronize();
        const TriMesh mesh = grid.extractSurface(useMask);
        size_t offPlane = 0, inHole = 0;
        for (const auto &t : mesh.triangles) {
            const Vec3 centre = (mesh.vertexes[t[0]] + mesh.vertexes[t[1]] + mesh.vertexes[t[2]]) / 3;
            offPlane += std::abs(centre.z() - 0.07f) > 0.25f;
            inHole += std::hypot(centre.x(), centre.y()) < 1 - 0.25f;
        }
        return std::array<size_t, 3>{mesh.triangles.size(), offPlane, inHole};
    };
    const auto masked = measure(true), unmasked = measure(false);
    CHECK(masked[0] > 1000 && masked[1] == 0 && masked[2] == 0);
    CHECK(unmasked[1] > 100);

    // Just enough weight, and just too little.
    for (const float weight : {0.0999f, 0.1f}) {
        TsdfGrid3D grid(2);
        grid.setBlocksForTest({{0, {0, 0, 0}}});
        fill(grid, [](const Vec3d &p) { return p.z() - 3.5; });
        for (float &w : grid.blockForTest(0).weight) w = std::min(w, weight);
        grid.synchronize();
        CHECK(grid.extractSurface().triangles.size() == (weight < 0.1f ? 0 : 7 * 7 * 2));
    }
    // Two blocks with a missing one, or one without data, between them.
    for (const bool missing : {true, false}) {
        TsdfGrid3D grid(2);
        if (missing) grid.setBlocksForTest({{0, {0, 0, 0}}, {0, {2, 0, 0}}});
        else grid.setBlocksForTest({{0, {0, 0, 0}}, {0, {1, 0, 0}}, {0, {2, 0, 0}}});
        fill(grid, [](const Vec3d &p) { return p.z() - 3.5; });
        if (!missing) {
            grid.blockForTest(1).distance.clear();
            grid.blockForTest(1).weight.clear();
        }
        grid.synchronize();
        const TriMesh mesh = grid.extractSurface();
        CHECK(mesh.triangles.size() == 2 * 7 * 7 * 2);
        for (const Vec3 &p : mesh.vertexes) CHECK(p.x() < 8 || p.x() > 16);
    }
}

TEST(tsdf_near_views_fill_coarse_blocks)
{
    // A far view makes the voxels 2 wide, but only sees a small part of the plane. A near one, with pixels 0.1 wide,
    // sees the rest. Coarse blocks reach past the far view's part, and mustn't have holes there.
    // At the top of those cells, 2 units up, the near view only reaches 16 units out. So only check up to 12.
    const Surface plane = planeSurface(Vec3d(0, 0, 0.07), Vec3d(0, 0, 1));
    const std::vector<DepthMap> views{renderMap(lookAt(Vec3d(0, 0, 10), Vec3d(0, 0, 0), 400, 400, 100), plane),
                                      renderMap(lookAt(Vec3d(0, 0, 100), Vec3d(0, 0, 0), 6, 6, 100), plane)};
    TsdfGrid3D grid = fuse(views);
    CHECK(grid.cellWidth(Vec3d(0, 0, 0)) == 2.0 && grid.cellWidth(Vec3d(11.9, 0, 0)) == 2.0);
    grid.synchronize();
    const TriMesh mesh = grid.extractSurface();
    size_t open = 0;
    for (const EdgePosition &e : openEdges(mesh)) open += std::max({std::abs(e[0][0]), std::abs(e[0][1]), std::abs(e[1][0]), std::abs(e[1][1])}) < 12;
    CHECK(open == 0);
    for (double x = -11.5; x < 11.5; x += 1.7) {
        for (double y = -11.5; y < 11.5; y += 1.9) CHECK(crossings(mesh, Vec3d(x + 0.013, y + 0.0071, 50), Vec3d(0, 0, -1), true) == 1);
    }
}

TEST(tsdf_surface_stops_at_open_edges)
{
    // Half a plane, where x < 0.1, seen at up to 70 degrees. From an angle, rays to points past its edge can still
    // hit it. The surface isn't measured there, so it mustn't reach past the edge, but it should nearly get to it.
    // A far view makes the voxels 1 wide, with the plane through their middles. Most views' pixels are much smaller,
    // so their rays reach well past the edge, and the lower weights beside missing pixels don't hide it.
    const Surface plane = planeSurface(Vec3d(0, 0, 0.5), Vec3d(0, 0, 1));
    const Surface half = [&](const Vec3d &origin, const Vec3d &ray) -> std::optional<double> {
        const auto depth = plane(origin, ray);
        if (!depth || (origin + *depth * ray).x() > 0.1) return std::nullopt;
        return depth;
    };
    std::vector<DepthMap> views{renderMap(lookAt(Vec3d(0, 0, 40), Vec3d(0, 0, 0), 100, 100, 100), half)};
    for (const double degrees : {-70.0, -50.0, -25.0, 0.0, 25.0, 50.0, 70.0}) {
        for (const double y : {-0.6, 0.0, 0.6}) {
            const double a = degrees * kPiD / 180;
            views.push_back(renderMap(lookAt(Vec3d(20 * std::sin(a), y, 20 * std::cos(a)), Vec3d(-1, y, 0.5), 400, 400, 400), half));
        }
    }
    TsdfGrid3D grid = fuse(views);
    grid.synchronize();
    const TriMesh mesh = grid.extractSurface();
    size_t past = 0, offPlane = 0;
    for (size_t v = 0; v < mesh.vertexes.size(); v++) {
        past += mesh.vertexes[v].x() > 0.1f;
        offPlane += std::abs(mesh.vertexes[v].z() - 0.5f) > 0.25f * mesh.vertexScales[v];
    }
    const double h = *grid.cellWidth(Vec3d(0, 0, 0.5));
    CHECK(h == 1 && mesh.triangles.size() > 100 && past == 0 && offPlane == 0);
    for (double y = -1; y <= 1; y += 0.19) CHECK(crossings(mesh, Vec3d(0.1 - 2.5 * h, y + 0.0071, 50), Vec3d(0, 0, -1), true) == 1);
}

TEST(tsdf_slanted_views_have_no_holes)
{
    for (const double degrees : {0.0, 45.0, 75.0, 81.0}) {
        const double a = degrees * kPiD / 180;
        const Vec3d normal(std::sin(a), 0, std::cos(a)), along(std::cos(a), 0, -std::sin(a));
        // Almost parallel rays. Pixels are 0.1 wide, and cells are 0.25.
        const DepthCamera camera = lookAt(Vec3d(0, 0, 1000), Vec3d(0, 0, 0), 200, 200, 10000);
        const DepthMap view = renderMap(camera, planeSurface(Vec3d(0, 0, 0.03), normal));
        TsdfGrid3D grid(2);
        grid.mark(view);
        bool empty = false;
        try {
            grid.finishLayout();
        } catch (const std::runtime_error &) {
            empty = true;
        }
        CHECK(empty == (degrees > 80));
        if (empty) continue;
        grid.integrate(view);
        grid.synchronize();
        const TriMesh mesh = grid.extractSurface();
        // Cells use corners up to sqrt(3) h from the surface, so all of them have to be seen, and at least 4 pixels
        // from the edge of the view. Anywhere 2 cells further in than that mustn't have holes.
        const double h = 0.25, margin = std::sqrt(3.0) * h * std::sin(a) + 4 * 0.1 + 2 * h * std::cos(a);
        const double half = 9.95;
        size_t open = 0, inside = 0;
        for (const EdgePosition &e : openEdges(mesh)) {
            const double x = 0.5 * (e[0][0] + e[1][0]), y = 0.5 * (e[0][1] + e[1][1]);
            open += std::abs(x) < half - margin && std::abs(y) < half - 4 * 0.1 - 2 * h;
        }
        for (const Vec3 &p : mesh.vertexes) inside += std::abs(p.x()) < half - margin;
        CHECK(open == 0 && inside > 1000);
        // It reaches across the whole part that has to be covered.
        for (const double x : {-(half - margin), 0.0, half - margin}) {
            CHECK(crossings(mesh, Vec3d(x, 0.013, 1000), Vec3d(0, 0, -1), true) == 1);
        }
    }
}

TEST(tsdf_reconstructs_shapes)
{
    // Planes, from 32 views above them.
    for (const Vec3d &n : {Vec3d(0, 0, 1), Vec3d(0.5, 0.2, 1)}) {
        const Vec3d normal = n.normalized(), point(0, 0, 0.03);
        std::vector<DepthMap> views;
        for (int i = 0; i < 32; i++) {
            const Vec3d eye = Vec3d(4 * std::cos(i * 0.7), 4 * std::sin(i * 0.7), 10 + 0.1 * i);
            views.push_back(renderMap(lookAt(eye, Vec3d(0, 0, 0), 120, 120, 150), planeSurface(point, normal)));
        }
        TsdfGrid3D grid = fuse(views);
        grid.synchronize();
        const TriMesh mesh = grid.extractSurface();
        size_t near = 0;
        for (size_t v = 0; v < mesh.vertexes.size(); v++) near += std::abs(normal.dot(mesh.vertexes[v].cast<double>() - point)) <= 0.1 * mesh.vertexScales[v];
        CHECK(mesh.vertexes.size() > 1000 && near >= 0.95 * mesh.vertexes.size());
        for (int i = 0; i < 50; i++) {
            // Not on the grid, where a line can run along an edge and count both its triangles.
            const Vec3d p(1.5 * std::cos(i) + 0.0137, 1.5 * std::sin(1.7 * i) + 0.0071, 0);
            CHECK(crossings(mesh, p + 20 * normal, -normal, true) == 1);
        }
        CHECK(facingAway(mesh, [&](const Vec3d &) { return normal; }) == 0);
    }
    // A sphere, from all around it.
    const Vec3d centre(0.1, -0.2, 0.3);
    std::vector<DepthMap> views;
    for (int i = 0; i < 32; i++) views.push_back(renderMap(lookAt(centre + 15 * fibonacci(i, 32), centre, 240, 240, 300), sphereSurface(centre, 5)));
    TsdfGrid3D grid = fuse(views);
    grid.synchronize();
    const TriMesh mesh = grid.extractSurface();
    size_t near = 0;
    for (size_t v = 0; v < mesh.vertexes.size(); v++) near += std::abs((mesh.vertexes[v].cast<double>() - centre).norm() - 5) <= 0.1 * mesh.vertexScales[v];
    CHECK(mesh.vertexes.size() > 1000 && near >= 0.95 * mesh.vertexes.size());
    CHECK(openEdges(mesh).empty() && facingAway(mesh, [&](const Vec3d &p) { return Vec3d(p - centre); }) == 0);
    for (int i = 0; i < 100; i++) CHECK(crossings(mesh, centre, fibonacci(i, 100), false) == 1);
}

TEST(tsdf_disagreeing_views_have_no_inside_out_layer)
{
    // One view's surface is several voxels behind the others'. Between them, the front surface's negative distances
    // meet the back one's positive ones, which looks like a third surface that faces away from every view.
    const double h = 0.25;
    for (const int agree : {1, 3}) {
        for (const double offset : {3.5, 4.0, 4.5, 5.5, 6.5, 8.0}) {
            std::mt19937 rng(17);
            std::normal_distribution<double> normal(0, 0.3);
            std::vector<DepthMap> views;
            for (int i = 0; i <= agree; i++) {
                const Vec3d eye(0.2 * i, 0.1 * i, 10);
                const Surface plane = planeSurface(Vec3d(0, 0, i == agree ? -offset * h : 0.07), Vec3d(0.05, 0.03, 1).normalized());
                views.push_back(renderMap(lookAt(eye, Vec3d(eye.x(), eye.y(), 0), 100, 100, 100), plane, [&](int, int, double d) { return normal(rng) * d / 100; }));
            }
            TsdfGrid3D grid = fuse(views);
            grid.synchronize();
            const TriMesh mesh = grid.extractSurface();
            double away = 0, area = 0;
            for (size_t f = 0; f < mesh.triangles.size(); f++) {
                const Vec3 n = faceNormal(mesh, f);
                area += n.norm();
                away += n.z() < -0.5f * n.norm() ? n.norm() : 0;
            }
            CHECK(area > 10);
            // Single faces can still fold over where the layers meet, as they can in noise. But none of them form a
            // layer. Find the largest patch of connected faces that point away.
            std::map<std::pair<uint32_t, uint32_t>, std::vector<size_t>> facesOf;
            std::vector<uint8_t> isAway(mesh.triangles.size(), 0);
            for (size_t f = 0; f < mesh.triangles.size(); f++) {
                const Vec3 n = faceNormal(mesh, f);
                isAway[f] = n.z() < -0.5f * n.norm();
                for (int k = 0; isAway[f] && k < 3; k++) facesOf[std::minmax(mesh.triangles[f][k], mesh.triangles[f][(k + 1) % 3])].push_back(f);
            }
            size_t largest = 0;
            for (size_t start = 0; start < isAway.size(); start++) {
                if (!isAway[start]) continue;
                std::vector<size_t> patch{start};
                isAway[start] = 0;
                for (size_t i = 0; i < patch.size(); i++) {
                    for (int k = 0; k < 3; k++) {
                        for (size_t g : facesOf[std::minmax(mesh.triangles[patch[i]][k], mesh.triangles[patch[i]][(k + 1) % 3])]) {
                            if (isAway[g]) patch.push_back(g);
                            isAway[g] = 0;
                        }
                    }
                }
                largest = std::max(largest, patch.size());
            }
            std::printf("  %d views agree, offset %g: %.2f%% faces away, the largest patch has %zu of %zu faces\n", agree, offset, 100 * away / area, largest, mesh.triangles.size());
            CHECK(largest <= 10 && away <= 0.01 * area);
            // Both real surfaces are still there when they're far enough apart.
            if (offset == 8) CHECK(crossings(mesh, Vec3d(0.513, 0.307, 50), Vec3d(0, 0, -1), true) == 2);
        }
    }
}

TEST(tsdf_direction_check_keeps_real_surfaces)
{
    // On a clean surface, the check mustn't leave out anything, even small faces that fold over.
    for (const double radius : {1.3, 2.0, 5.0}) {
        const Surface wavy = [&](const Vec3d &origin, const Vec3d &ray) -> std::optional<double> {
            const auto outside = [&](double t) {
                const Vec3d p = origin + t * ray, d = p.normalized();
                return p.norm() - radius * (1 + 0.08 * std::sin(4 * d.x()) * std::cos(3 * d.y()) + 0.05 * std::sin(5 * d.z()));
            };
            const double length = ray.norm(), first = (origin.norm() - 1.2 * radius) / length, last = (origin.norm() + 1.2 * radius) / length, step = 0.01 * radius / length;
            for (double t = first; t < last; t += step) {
                if (outside(t) > 0) continue;
                double lo = t - step, hi = t;
                for (int i = 0; i < 40; i++) (outside(0.5 * (lo + hi)) > 0 ? lo : hi) = 0.5 * (lo + hi);
                return hi;
            }
            return std::nullopt;
        };
        std::vector<DepthMap> views;
        for (int i = 0; i < 24; i++) {
            const Vec3d direction = fibonacci(i, 24);
            views.push_back(renderMap(lookAt((16 + 4 * direction.x()) * direction, Vec3d(0, 0, 0), 200, 200, 250), wavy));
        }
        TsdfGrid3D grid = fuse(views);
        grid.synchronize();
        const TriMesh with = grid.extractSurface();
        for (size_t b = 0; b < grid.blocks().size(); b++) grid.blockForTest(b).facing.clear();
        const TriMesh without = grid.extractSurface();
        CHECK(with.triangles.size() > 200 && with.triangles == without.triangles && with.vertexes == without.vertexes);
        CHECK(openEdges(with).empty());
    }
}

TEST(tsdf_thin_slabs_keep_both_sides)
{
    // Views from both sides of a slab. They see surfaces that face opposite ways, so neither is inside out.
    for (const double thickness : {4.0, 5.0, 6.0, 8.0}) {
        const double half = 0.5 * thickness * 0.25;
        std::vector<DepthMap> views;
        for (const double side : {1.0, -1.0}) {
            for (int i = 0; i < 3; i++) {
                const Vec3d eye(0.3 * i, 0.2 * i, side * 10);
                views.push_back(renderMap(lookAt(eye, Vec3d(eye.x(), eye.y(), 0), 100, 100, 100), planeSurface(Vec3d(0, 0, side * half + 0.03), Vec3d(0, 0, side))));
            }
        }
        TsdfGrid3D grid = fuse(views);
        grid.synchronize();
        const TriMesh mesh = grid.extractSurface();
        CHECK(facingAway(mesh, [](const Vec3d &p) { return Vec3d(0, 0, p.z() > 0.03 ? 1 : -1); }) == 0);
        size_t open = 0;
        for (const EdgePosition &e : openEdges(mesh)) open += std::max(std::abs(e[0][0]), std::abs(e[0][1])) < 2.5;
        CHECK(open == 0);
        for (int i = 0; i < 20; i++) CHECK(crossings(mesh, Vec3d(1.3 * std::cos(i) + 0.013, 1.3 * std::sin(2 * i) + 0.007, 50), Vec3d(0, 0, -1), true) == 2);
    }
}

TEST(tsdf_mesh_ignores_thread_count)
{
#ifdef SPRINGLS_OPENMP
    const int before = omp_get_max_threads();
    std::vector<TriMesh> meshes;
    for (const int threads : {1, 8}) {
        omp_set_num_threads(threads);
        std::vector<DepthMap> views;
        for (int i = 0; i < 12; i++) {
            views.push_back(renderMap(lookAt((12 + 2 * i) * fibonacci(i, 12), Vec3d(0, 0, 0), 240, 240, 300), sphereSurface(Vec3d(0, 0, 0), 5)));
        }
        TsdfGrid3D grid = fuse(views);
        grid.synchronize();
        meshes.push_back(grid.extractSurface());
    }
    omp_set_num_threads(before);
    CHECK(meshes[0].triangles.size() > 1000);
    CHECK(meshes[0].vertexes == meshes[1].vertexes && meshes[0].triangles == meshes[1].triangles && meshes[0].vertexScales == meshes[1].vertexScales);
#endif
}
