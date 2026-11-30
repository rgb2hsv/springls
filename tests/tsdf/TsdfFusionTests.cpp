#include "../Check.hpp"
#include "TestViews.hpp"

#include <tsdf/TsdfGrid3D.hpp>

#include <random>

#ifdef SPRINGLS_OPENMP
#include <omp.h>
#endif

using namespace springls;
using namespace springls::tsdf;
using namespace tsdf_test;

namespace
{
constexpr double kDegree = 3.14159265358979323846 / 180;

// Almost parallel rays, straight down. The footprint at z = 0 is height / 10000.
DepthCamera telephoto(double height, int size = 60) { return lookAt(Vec3d(0, 0, height), Vec3d(0, 0, 0), size, size, 10000); }

struct Value {
    double distance = 0, weight = 0;
    bool found = false;
};
// The stored values at a corner's position.
Value valueAt(const TsdfGrid3D &grid, const Vec3d &p)
{
    for (const auto &block : grid.blocks()) {
        if (block.weight.empty()) continue;
        const Vec3d u = (p - block.origin()) / block.h;
        const Vec3d r(std::round(u.x()), std::round(u.y()), std::round(u.z()));
        if ((u - r).norm() > 1e-9 || r.minCoeff() < 0 || r.maxCoeff() > 8) continue;
        const size_t n = static_cast<size_t>((r.z() * 9 + r.y()) * 9 + r.x());
        return {block.distance[n], block.weight[n], true};
    }
    return {};
}

TsdfGrid3D fuse(const std::vector<DepthMap> &views)
{
    TsdfGrid3D grid(2);
    for (const DepthMap &view : views) grid.mark(view);
    grid.finishLayout();
    for (const DepthMap &view : views) grid.integrate(view);
    return grid;
}

Vec3d tilted(double degrees) { return Vec3d(std::sin(degrees * kDegree), 0, std::cos(degrees * kDegree)); }
}  // namespace

TEST(depth_map_interpolates_planes)
{
    const std::vector<std::pair<CellJoin, std::vector<std::pair<double, double>>>> inside{
        {CellJoin::Quad, {{0.1, 0.2}, {0.5, 0.5}, {0.9, 0.3}, {0.25, 0.95}}},
        {CellJoin::Diagonal02, {{0.7, 0.2}, {0.2, 0.7}}},
        {CellJoin::Diagonal13, {{0.2, 0.3}, {0.8, 0.7}}},
        {CellJoin::Without0, {{0.8, 0.7}}},
        {CellJoin::Without1, {{0.2, 0.7}}},
        {CellJoin::Without2, {{0.2, 0.3}}},
        {CellJoin::Without3, {{0.7, 0.2}}},
    };
    for (const Vec3d &n : {Vec3d(0, 0, 1), Vec3d(0.6, -0.3, 1), Vec3d(-1.5, 0.5, 1)}) {
        const Vec3d normal = n.normalized();
        DepthCamera camera = lookAt(Vec3d(3, -2, 20), Vec3d(1, 1, 0), 12, 10, 60);
        camera.fy = 70;
        const Surface plane = planeSurface(Vec3d(1, 1, 0), normal);
        for (const auto &[join, points] : inside) {
            DepthImage image = renderDepth(camera, plane);
            std::fill(image.cells.begin(), image.cells.end(), join);
            const DepthMap map(camera, image);
            for (const auto &[s, t] : points) {
                const double u = 4 + s, v = 5 + t;
                const std::optional<DepthSample> sample = map.sample(u, v);
                CHECK(sample.has_value());
                if (!sample) continue;
                const Vec3d ray = rayOf(camera, u, v);
                const double depth = *plane(centreOf(camera), ray);
                CHECK_NEAR(sample->depth / depth, 1, 1e-6);
                CHECK_NEAR(sample->footprint, depth / 65, 1e-5);
                CHECK_NEAR(sample->cosine, -normal.dot(ray.normalized()), 1e-4);
                CHECK((sample->normal - normal).norm() < 1e-4);
            }
        }
    }
}

TEST(depth_map_never_blends_gaps)
{
    const DepthCamera camera = telephoto(1000, 4);
    // A step from 1000 to 900 between columns 1 and 2, whose cells aren't joined.
    DepthImage step = renderDepth(camera, planeSurface(Vec3d(0, 0, 0), Vec3d(0, 0, 1)));
    for (int y = 0; y < 4; y++) step.depth[4 * y + 2] = step.depth[4 * y + 3] = 900;
    for (int y = 0; y < 3; y++) step.cells[3 * y + 1] = CellJoin::None;
    const DepthMap map(camera, step);
    for (double u = 0; u <= 3; u += 0.125) {
        for (double v = 0; v <= 3; v += 0.25) {
            const auto sample = map.sample(u, v);
            if (u < 1 || u >= 2) {
                CHECK(sample.has_value());
                if (sample) CHECK_NEAR(sample->depth, u < 1 ? 1000 : 900, 1e-3);
            } else {
                CHECK(!sample);
            }
        }
    }
    CHECK(!map.sample(-0.001, 1) && !map.sample(3.001, 1) && !map.sample(1, -0.001) && !map.sample(1, 3.001));
    CHECK(!map.sample(std::nan(""), 1));

    // One cell, with a different depth at each corner, or without a corner.
    const DepthCamera one = telephoto(1000, 2);
    const auto sampleOne = [&](CellJoin join, std::vector<float> depth, double u, double v) { return DepthMap(one, {std::move(depth), {join}}).sample(u, v); };
    // In reading order, so corners 3 and 2 are the last two.
    const std::vector<float> no0{0, 1000, 1000, 1000}, no1{1000, 0, 1000, 1000}, no2{1000, 1000, 1000, 0}, no3{1000, 1000, 0, 1000};
    CHECK(!sampleOne(CellJoin::Without0, no0, 0.3, 0.3) && sampleOne(CellJoin::Without0, no0, 0.7, 0.7));
    CHECK(!sampleOne(CellJoin::Without1, no1, 0.7, 0.3) && sampleOne(CellJoin::Without1, no1, 0.3, 0.7));
    CHECK(!sampleOne(CellJoin::Without2, no2, 0.7, 0.7) && sampleOne(CellJoin::Without2, no2, 0.3, 0.3));
    CHECK(!sampleOne(CellJoin::Without3, no3, 0.3, 0.7) && sampleOne(CellJoin::Without3, no3, 0.7, 0.3));
    CHECK(!sampleOne(CellJoin::Quad, no2, 0.1, 0.1) && !sampleOne(CellJoin::None, {1000, 1000, 1000, 1000}, 0.5, 0.5));
    // Corner 1 is nearer. The triangle without it doesn't use it.
    const std::vector<float> bump{1000, 999.9f, 1000, 1000};
    auto far = sampleOne(CellJoin::Diagonal02, bump, 0.2, 0.6), near = sampleOne(CellJoin::Diagonal02, bump, 0.6, 0.2);
    CHECK(far && near);
    if (far && near) {
        CHECK_NEAR(far->depth, 1000, 1e-4);
        CHECK_NEAR(near->depth, 1000 - 0.4 * 0.1, 1e-3);  // corner 1's share is u - v
    }
    // Corner 0 is nearer. The triangle without it doesn't use it.
    const std::vector<float> bump0{999.9f, 1000, 1000, 1000};
    far = sampleOne(CellJoin::Diagonal13, bump0, 0.8, 0.6);
    near = sampleOne(CellJoin::Diagonal13, bump0, 0.2, 0.3);
    CHECK(far && near);
    if (far && near) {
        CHECK_NEAR(far->depth, 1000, 1e-4);
        CHECK_NEAR(near->depth, 1000 - 0.5 * 0.1, 1e-3);  // corner 0's share is 1 - u - v
    }
}

TEST(depth_map_normals_average_noise)
{
    // Errors of half a footprint tilt single cells a lot. That makes their cosines, and so fused distances, too small.
    for (const double degrees : {0.0, 45.0}) {
        std::mt19937 rng(11);
        std::normal_distribution<double> normal(0, 0.5);
        const Vec3d exact = tilted(degrees);
        const DepthMap map = renderMap(telephoto(1000, 100), planeSurface(Vec3d(0, 0, 0), exact), [&](int, int, double depth) { return normal(rng) * depth / 10000; });
        double cosine = 0;
        Vec3d sum = Vec3d::Zero();
        int n = 0;
        for (int y = 10; y < 90; y++) {
            for (int x = 10; x < 90; x++) {
                const auto sample = map.sample(x + 0.5, y + 0.25);
                CHECK(sample.has_value());
                if (!sample) return;
                cosine += sample->cosine;
                sum += sample->normal;
                n++;
            }
        }
        CHECK_NEAR(cosine / n / std::cos(degrees * kDegree), 1, 0.03);
        CHECK((sum.normalized() - exact).norm() < 0.02);
    }
}

TEST(depth_map_normals_stay_on_one_surface)
{
    // Two planes with different slopes and a depth edge between columns 9 and 10. Their normals are exact right up to
    // it, so neither used the other's pixels.
    const DepthCamera camera = telephoto(1000, 20);
    const Vec3d leftNormal = tilted(30), rightNormal = tilted(-40);
    DepthImage image = renderDepth(camera, planeSurface(Vec3d(0, 0, 0), leftNormal));
    const DepthImage right = renderDepth(camera, planeSurface(Vec3d(0, 0, 50), rightNormal));
    for (int y = 0; y < 20; y++) {
        for (int x = 10; x < 20; x++) image.depth[y * 20 + x] = right.depth[y * 20 + x];
    }
    for (int y = 0; y < 19; y++) image.cells[y * 19 + 9] = CellJoin::None;
    const DepthMap map(camera, image);
    for (const double v : {0.0, 5.3, 10.0, 19.0}) {
        for (const double u : {0.0, 7.5, 8.0, 8.9}) {
            const auto sample = map.sample(u, v);
            CHECK(sample && (sample->normal - leftNormal).norm() < 5e-3);
        }
        for (const double u : {10.0, 10.5, 12.0, 19.0}) {
            const auto sample = map.sample(u, v);
            CHECK(sample && (sample->normal - rightNormal).norm() < 5e-3);
        }
    }
    // Neighbouring pixels that no joined cell connects aren't used either, even if they're close in depth.
    DepthImage crease = renderDepth(camera, planeSurface(Vec3d(0, 0, 0), leftNormal));
    for (int y = 0; y < 20; y++) {
        for (int x = 10; x < 20; x++) crease.depth[y * 20 + x] = static_cast<float>(*planeSurface(Vec3d(0, 0, 0), rightNormal)(centreOf(camera), rayOf(camera, x, y)));
    }
    for (int y = 0; y < 19; y++) crease.cells[y * 19 + 9] = CellJoin::None;
    const DepthMap creased(camera, crease);
    const auto a = creased.sample(8.5, 10.5), b = creased.sample(10.5, 10.5);
    CHECK(a && b && (a->normal - leftNormal).norm() < 5e-3 && (b->normal - rightNormal).norm() < 5e-3);
}

TEST(depth_map_edge_factor)
{
    const DepthCamera camera = telephoto(1000, 40);
    DepthImage image = renderDepth(camera, planeSurface(Vec3d(0, 0, 0), Vec3d(0, 0, 1)));
    image.depth[20 * 40 + 20] = 0;
    for (int y : {19, 20}) {
        for (int x : {19, 20}) image.cells[y * 39 + x] = CellJoin::None;
    }
    const DepthMap map(camera, image);
    CHECK(!map.sample(20, 20));
    const std::vector<std::pair<int, double>> expected{{1, 0.25}, {2, 0.5}, {3, 0.75}, {4, 1}, {6, 1}};
    for (const auto &[pixels, edge] : expected) {
        // From the missing pixel. Each sample's cell goes away from it, and isn't one of those without joins.
        const auto sample = map.sample(20 + pixels, 21);
        const double distance = std::min(4.0, std::hypot(pixels, 1));
        CHECK(sample.has_value());
        if (sample) CHECK_NEAR(sample->edge, distance / 4, 1e-6);
        // From the pixels outside the image, which start one pixel past the last.
        const auto side = map.sample(pixels - 1, 10);
        CHECK(side.has_value());
        if (side) CHECK_NEAR(side->edge, edge, 1e-6);
    }
}

TEST(tsdf_fuses_noisy_layers)
{
    std::mt19937 rng(5);
    const auto rms = [&](int count) {
        std::vector<DepthMap> views;
        for (int i = 0; i < count; i++) {
            std::normal_distribution<double> normal(0, 0.5);
            const DepthCamera camera = lookAt(Vec3d(0.37 * (i % 4), 0.41 * (i / 4), 10), Vec3d(0.37 * (i % 4), 0.41 * (i / 4), 0), 80, 80, 100);
            views.push_back(renderMap(camera, planeSurface(Vec3d(0, 0, 0.03), Vec3d(0, 0, 1)), [&](int, int, double depth) { return normal(rng) * depth / 100; }));
        }
        const TsdfGrid3D grid = fuse(views);
        double sum = 0;
        size_t n = 0;
        for (const auto &block : grid.blocks()) {
            for (size_t i = 0; i < block.weight.size(); i++) {
                const Vec3d p = block.origin() + block.h * Vec3d(static_cast<double>(i % 9), static_cast<double>(i / 9 % 9), static_cast<double>(i / 81));
                const double exact = p.z() - 0.03;
                if (std::abs(exact) > block.h || std::abs(p.x()) > 2 || std::abs(p.y()) > 2 || !(block.weight[i] > 0)) continue;
                sum += (block.distance[i] - exact) * (block.distance[i] - exact);
                n++;
            }
        }
        CHECK(n > 500);
        return std::sqrt(sum / static_cast<double>(std::max<size_t>(1, n)));
    };
    const double one = rms(1), many = rms(16);
    CHECK(one > 0.01 && many < 0.5 * one);
}

TEST(tsdf_uses_band_and_weights)
{
    // Cells are 0.25 wide, and the footprint is 0.1. The view faces the surface, so its weight is 1.
    const auto at = [](double z, double plane) {
        const TsdfGrid3D grid = fuse({renderMap(telephoto(1000), planeSurface(Vec3d(0, 0, plane), Vec3d(0, 0, 1)))});
        for (const auto &block : grid.blocks()) CHECK(block.h == 0.25);
        return valueAt(grid, Vec3d(0, 0, z));
    };
    struct Case {
        double z, plane, weight;
    };
    // Distances are z - plane: just inside and outside 4 h, then in front, behind, and either side of -2 h and -3 h.
    for (const Case &c : {Case{1, 0.01, 1}, Case{1, -0.01, 0}, Case{0.5, 0.1, 1}, Case{-0.25, 0.1, 1}, Case{-0.5, -0.01, 1},
                          Case{-0.5, 0.05, 0.8}, Case{-0.5, 0.125, 0.5}, Case{-0.75, -0.025, 0.1}, Case{-0.75, 0.01, 0}}) {
        const Value value = at(c.z, c.plane);
        CHECK_NEAR(value.weight, c.weight, 1e-3);
        if (c.weight > 0) {
            CHECK(value.found);
            CHECK_NEAR(value.distance, c.z - c.plane, 1e-3);
        }
    }

    // On a slanted surface, the distance is perpendicular, and the weight includes the cosine.
    for (const double degrees : {30.0, 60.0, 75.0}) {
        const Vec3d normal = tilted(degrees);
        const TsdfGrid3D grid = fuse({renderMap(telephoto(1000, 120), planeSurface(Vec3d(0, 0, 0.05), normal))});
        size_t checked = 0;
        for (double x = -0.5; x <= 0.5; x += 0.25) {
            for (double z = -0.5; z <= 0.5; z += 0.25) {
                const double d = normal.dot(Vec3d(x, 0, z - 0.05));
                if (d < -0.49 || d > 0.9) continue;
                const Value value = valueAt(grid, Vec3d(x, 0, z));
                CHECK(value.found);
                CHECK_NEAR(value.distance, d, 2e-3);
                CHECK_NEAR(value.weight, std::cos(degrees * kDegree), 0.01);
                checked++;
            }
        }
        CHECK(checked >= 10);
    }
    CHECK(fuse({renderMap(telephoto(1000, 120), planeSurface(Vec3d(0, 0, 0), tilted(79)))}).updatedBlocks() > 0);

    // Two views. The nearer one has pixels half as wide, which doesn't change its weight. One view's surface is 60
    // degrees from facing it, so its weight is 0.5.
    const TsdfGrid3D both = fuse({renderMap(telephoto(1000), planeSurface(Vec3d(0, 0, 0), Vec3d(0, 0, 1))),
                                  renderMap(telephoto(500, 120), planeSurface(Vec3d(0, 0, 0.1), tilted(60)))});
    for (const double z : {-0.25, 0.0, 0.25, 0.5}) {
        const Value value = valueAt(both, Vec3d(0, 0, z));
        CHECK_NEAR(value.weight, 1.5, 2e-3);
        CHECK_NEAR(value.distance, (z + 0.5 * 0.5 * (z - 0.1)) / 1.5, 2e-3);
    }
    // Nothing is stored in blocks that no view updates.
    size_t withData = 0;
    for (const auto &block : both.blocks()) {
        CHECK(block.weight.size() == block.distance.size() && (block.weight.empty() || block.weight.size() == 729));
        bool any = false;
        for (float w : block.weight) any |= w > 0;
        CHECK(any != block.weight.empty());
        withData += any;
    }
    CHECK(withData > 0 && withData == both.updatedBlocks());
}

TEST(tsdf_fusion_ignores_thread_count)
{
#ifdef SPRINGLS_OPENMP
    const int before = omp_get_max_threads();
    std::vector<TsdfGrid3D> grids;
    for (const int threads : {1, 8}) {
        omp_set_num_threads(threads);
        std::vector<DepthMap> views;
        for (int i = 0; i < 8; i++) {
            const double a = 45 * i * kDegree;
            views.push_back(renderMap(lookAt(Vec3d((15 + i) * std::cos(a), (15 + i) * std::sin(a), 4), Vec3d(0, 0, 0), 360, 270, 300), sphereSurface(Vec3d(0, 0, 0), 5)));
        }
        grids.push_back(fuse(views));
    }
    omp_set_num_threads(before);
    CHECK(grids[0].blocks().size() == grids[1].blocks().size() && grids[0].updatedBlocks() > 100);
    for (size_t i = 0; i < std::min(grids[0].blocks().size(), grids[1].blocks().size()); i++) {
        const auto &a = grids[0].blocks()[i], &b = grids[1].blocks()[i];
        CHECK(a.key == b.key && a.distance == b.distance && a.weight == b.weight && a.facing == b.facing);
    }
#endif
}
