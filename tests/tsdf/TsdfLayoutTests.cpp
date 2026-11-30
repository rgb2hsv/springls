#include "../Check.hpp"
#include "TestViews.hpp"

#include <tsdf/TsdfGrid3D.hpp>

#include <limits>
#include <stdexcept>

using namespace springls;
using namespace springls::tsdf;
using namespace tsdf_test;

namespace
{
const Surface kGround = planeSurface(Vec3d(0, 0, 0), Vec3d(0, 0, 1));

// A view straight down, from above (x, y). Its footprint is height / 100.
DepthMap down(double x, double y, double height, int width, int rows)
{
    return renderMap(lookAt(Vec3d(x, y, height), Vec3d(x, y, 0), width, rows, 100), kGround);
}

struct Box {
    Vec3d lo, hi;
};
Box boxOf(const TsdfGrid3D::Block &block) { return {block.origin(), block.origin() + Vec3d::Constant(8 * block.h)}; }
bool touch(const Box &a, const Box &b) { return (a.lo.array() <= b.hi.array()).all() && (b.lo.array() <= a.hi.array()).all(); }
bool overlap(const Box &a, const Box &b) { return (a.lo.array() < b.hi.array()).all() && (b.lo.array() < a.hi.array()).all(); }

// The smallest power of two that's at least twice the footprint.
double widthFor(double footprint)
{
    double h = std::ldexp(1.0, -40);
    while (h < 2 * footprint) h *= 2;
    return h;
}

// Checks every pair of blocks, and each patch against every block.
void checkLayout(const TsdfGrid3D &grid, const std::vector<DepthMap> &views)
{
    const auto &blocks = grid.blocks();
    CHECK(!blocks.empty());
    size_t overlaps = 0, bigSteps = 0, narrow = 0, gaps = 0, outOfOrder = 0;
    for (size_t i = 0; i < blocks.size(); i++) {
        if (i > 0) outOfOrder += !(blocks[i - 1].key < blocks[i].key);
        const Box a = boxOf(blocks[i]);
        for (size_t j = i + 1; j < blocks.size(); j++) {
            const Box b = boxOf(blocks[j]);
            if (!touch(a, b)) continue;
            overlaps += overlap(a, b);
            bigSteps += std::abs(blocks[i].key.exponent - blocks[j].key.exponent) > 1;
        }
    }
    size_t patches = 0;
    for (const DepthMap &view : views) {
        view.forEachPatch([&](const DepthPatch &patch) {
            if (patches++ % 23 != 0) return;
            // The band, using the width that this patch asked for.
            const double h = widthFor(patch.footprint);
            Box box{patch.world[0], patch.world[0]};
            for (int k = 1; k < patch.corners; k++) {
                box.lo = box.lo.cwiseMin(patch.world[k]);
                box.hi = box.hi.cwiseMax(patch.world[k]);
            }
            box.lo -= Vec3d::Constant(4 * h);
            box.hi += Vec3d::Constant(4 * h);
            for (const auto &block : blocks) narrow += touch(box, boxOf(block)) && block.h < 2 * patch.footprint;
            for (int sx = 0; sx <= 4; sx++) {
                for (int sy = 0; sy <= 4; sy++) {
                    for (int sz = 0; sz <= 4; sz++) {
                        const Vec3d t(0.25 * sx, 0.25 * sy, 0.25 * sz);
                        const Vec3d p = box.lo + t.cwiseProduct(box.hi - box.lo);
                        gaps += !grid.cellWidth(p);
                    }
                }
            }
        });
    }
    CHECK(patches > 0 && overlaps == 0 && bigSteps == 0 && narrow == 0 && gaps == 0 && outOfOrder == 0);
}

TsdfGrid3D layout(const std::vector<DepthMap> &views)
{
    TsdfGrid3D grid(2);
    for (const DepthMap &view : views) grid.mark(view);
    grid.finishLayout();
    return grid;
}
}  // namespace

TEST(tsdf_layout_uses_farthest_view)
{
    // Footprints are 0.1 and 0.4, so cells are 0.25 and 1 wide.
    const std::vector<DepthMap> nearOnly{down(0, 0, 10, 100, 100)};
    TsdfGrid3D grid = layout(nearOnly);
    checkLayout(grid, nearOnly);
    for (const auto &block : grid.blocks()) CHECK(block.h == 0.25);
    CHECK(grid.cellWidth(Vec3d(0.1, 0.1, 0)) == 0.25 && !grid.cellWidth(Vec3d(0, 0, 50)));

    for (const bool farFirst : {false, true}) {
        std::vector<DepthMap> both;
        both.push_back(farFirst ? down(0, 0, 40, 100, 100) : down(0, 0, 10, 100, 100));
        both.push_back(farFirst ? down(0, 0, 10, 100, 100) : down(0, 0, 40, 100, 100));
        grid = layout(both);
        checkLayout(grid, both);
        for (const auto &block : grid.blocks()) CHECK(block.h == 1);
        CHECK(grid.replacedBlocks() > 0);
    }
}

TEST(tsdf_layout_keeps_minimum_after_replacement)
{
    // Near views cover 70 x 70. A far view and a very far one each cover a small part of it.
    std::vector<DepthMap> views;
    for (int i = -3; i <= 3; i++) {
        for (int j = -3; j <= 3; j++) views.push_back(down(10 * i, 10 * j, 10, 105, 105));
    }
    views.push_back(down(-20, -20, 40, 20, 20));
    views.push_back(down(25, 25, 160, 5, 5));
    const TsdfGrid3D grid = layout(views);
    checkLayout(grid, views);
    CHECK(grid.replacedBlocks() > 0);
    CHECK(grid.cellWidth(Vec3d(25, 25, 0)) == 4 && grid.cellWidth(Vec3d(-20, -20, 0)) == 1);
}

TEST(tsdf_layout_keeps_fine_areas)
{
    // One small patch, seen from far away, mustn't make a whole connected surface coarse. The near views cover
    // a 110 x 10 strip, so there's fine surface well away from it.
    std::vector<DepthMap> views;
    for (int i = -5; i <= 5; i++) views.push_back(down(10 * i, 0, 10, 105, 105));
    views.push_back(down(-45, 0, 40, 5, 5));
    const TsdfGrid3D grid = layout(views);
    checkLayout(grid, views);
    CHECK(grid.cellWidth(Vec3d(-45, 0, 0)) == 1);
    for (double x = -20; x <= 54; x += 2) CHECK(grid.cellWidth(Vec3d(x, 0.1, 0)) == 0.25);
}

TEST(tsdf_layout_limits_depth)
{
    // Footprints of 0.001 and 40, so cells would be 2^-8 and 128 wide, 15 levels apart.
    const Surface tiny = planeSurface(Vec3d(0, 0, 0), Vec3d(0, 0, 1));
    const DepthMap close = renderMap(lookAt(Vec3d(10000, 0, 0.1), Vec3d(10000, 0, 0), 10, 10, 100), tiny);
    const DepthMap distant = renderMap(lookAt(Vec3d(0, 0, 4000), Vec3d(0, 0, 0), 10, 10, 100), tiny);
    TsdfGrid3D grid(2);
    grid.mark(close);
    grid.mark(distant);
    grid.finishLayout();
    CHECK(grid.raisedPatches() == 81);
    CHECK(grid.cellWidth(Vec3d(0, 0, 0)) == 128 && grid.cellWidth(Vec3d(10000, 0, 0)) == 0.125);
}

TEST(tsdf_layout_is_sparse)
{
    const std::vector<DepthMap> views{down(-500, -500, 10, 20, 20), down(500, 500, 10, 20, 20)};
    const TsdfGrid3D grid = layout(views);
    checkLayout(grid, views);
    CHECK(grid.blocks().size() < 500);
    CHECK(grid.cellWidth(Vec3d(-500, -500, 0)) == 0.25 && grid.cellWidth(Vec3d(500, 500, 0)) == 0.25 && !grid.cellWidth(Vec3d(0, 0, 0)));

    TsdfGrid3D empty(2);
    bool threw = false;
    try {
        empty.finishLayout();
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);
}

TEST(depth_map_patches_match_joins)
{
    // Two cells, and a camera at the origin that looks along z. Corners 0 to 3 of the last cell have these positions.
    DepthCamera camera;
    camera.width = 3;
    camera.height = 2;
    camera.fx = 10;
    camera.fy = 20;
    camera.cx = camera.cy = 0;
    camera.cameraToWorld = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    camera.centre = {5, 6, 7};
    const auto corner = [](int k) {
        const double u = k == 0 || k == 3 ? 1 : 2, v = k < 2 ? 0 : 1;
        return Vec3d(5 + 30 * u / 10, 6 + 30 * v / 20, 37);
    };
    using Corners = std::vector<int>;
    const std::vector<std::pair<CellJoin, std::vector<Corners>>> cases{
        {CellJoin::None, {}},
        {CellJoin::Quad, {{0, 1, 2, 3}}},
        {CellJoin::Diagonal02, {{0, 1, 2}, {0, 2, 3}}},
        {CellJoin::Diagonal13, {{0, 1, 3}, {1, 2, 3}}},
        {CellJoin::Without0, {{1, 2, 3}}},
        {CellJoin::Without1, {{0, 2, 3}}},
        {CellJoin::Without2, {{0, 1, 3}}},
        {CellJoin::Without3, {{0, 1, 2}}},
    };
    for (const auto &[join, expected] : cases) {
        const DepthMap map(camera, {std::vector<float>(6, 30.0f), {CellJoin::None, join}});
        std::vector<DepthPatch> patches;
        map.forEachPatch([&](const DepthPatch &p) { patches.push_back(p); });
        CHECK(patches.size() == expected.size());
        for (size_t i = 0; i < std::min(patches.size(), expected.size()); i++) {
            CHECK(patches[i].corners == static_cast<int>(expected[i].size()));
            CHECK_NEAR(patches[i].footprint, 30.0 / 15.0, 1e-9);
            double cosine = 1;
            for (size_t k = 0; k < expected[i].size(); k++) {
                const Vec3d p = corner(expected[i][k]);
                bool found = false;
                for (int c = 0; c < patches[i].corners; c++) found |= (patches[i].world[c] - p).norm() < 1e-9;
                CHECK(found);
                cosine = std::min(cosine, 30.0 / (p - Vec3d(5, 6, 7)).norm());
            }
            CHECK_NEAR(patches[i].cosine, cosine, 1e-9);
        }
    }
    // A corner without depth. Only the triangle without it can be used.
    std::vector<float> missing(6, 30.0f);
    missing[2] = 0;  // corner 1
    const auto count = [&](CellJoin join) {
        int n = 0;
        DepthMap(camera, {missing, {CellJoin::None, join}}).forEachPatch([&](const DepthPatch &) { n++; });
        return n;
    };
    CHECK(count(CellJoin::Quad) == 0 && count(CellJoin::Without1) == 1 && count(CellJoin::Diagonal02) == 1 && count(CellJoin::Diagonal13) == 0);

    // Steep surfaces, with rays almost along the camera's axis.
    for (const double degrees : {0.0, 79.0, 81.0}) {
        const double a = degrees * 3.14159265358979323846 / 180;
        const DepthMap map = renderMap(lookAt(Vec3d(0, 0, 0), Vec3d(0, 0, 10), 4, 4, 1e5), planeSurface(Vec3d(0, 0, 10), Vec3d(std::sin(a), 0, -std::cos(a))));
        int n = 0;
        double cosine = 0;
        map.forEachPatch([&](const DepthPatch &p) {
            n++;
            cosine = p.cosine;
        });
        CHECK(n == (degrees > 80 ? 0 : 9));
        if (n > 0) CHECK_NEAR(cosine, std::cos(a), 0.02);
    }

    const auto rejects = [&](DepthCamera c, std::vector<float> depth, size_t cells) {
        try {
            DepthMap map(c, {std::move(depth), std::vector<CellJoin>(cells, CellJoin::Quad)});
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };
    const std::vector<float> good(6, 30.0f);
    CHECK(!rejects(camera, good, 2) && rejects(camera, good, 3) && rejects(camera, std::vector<float>(5, 30.0f), 2));
    for (const float bad : {-1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        std::vector<float> depth = good;
        depth[4] = bad;
        CHECK(rejects(camera, depth, 2));
    }
    DepthCamera noFocal = camera;
    noFocal.fx = 0;
    CHECK(rejects(noFocal, good, 2));
}
