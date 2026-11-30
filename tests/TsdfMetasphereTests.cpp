// The tsdf-metasphere example's depth maps and measurements. tests/tsdf has the TSDF's own tests.
#include "Check.hpp"

#include <mesh/Icosphere.hpp>
#include <tsdf-metasphere/Evaluate.hpp>
#ifdef SPRINGLS_TSDF_GPU
#include <tsdf-metasphere/GpuDepth.hpp>
#endif

#include <algorithm>
#include <cstdlib>
#include <random>
#include <set>
#include <stdexcept>
#include <string>

using namespace springls;
using namespace springls::tsdf_example;
using tsdf::CellJoin;

namespace
{
struct Ball {
    Points3 vertices;
    Triangles triangles;
};
Ball ball(int levels, double radius, const Vec3d &centre)
{
    const LoopMesh mesh = MakeIcosphere(levels, radius, centre);
    Ball result;
    for (const auto &p : mesh.vertices) result.vertices.push_back(Vec3(static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z())));
    for (const auto &t : mesh.triangles) result.triangles.push_back({static_cast<uint32_t>(t[0]), static_cast<uint32_t>(t[1]), static_cast<uint32_t>(t[2])});
    return result;
}

const Vec3d kCentre(10, 20, 30);
constexpr double kDegree = 3.14159265358979323846 / 180;

// The nearest hit, by testing every triangle.
double rayDepth(const Ball &mesh, const Vec3d &origin, const Vec3d &ray)
{
    double best = 0;
    for (const auto &t : mesh.triangles) {
        const Vec3d a = mesh.vertices[t[0]].cast<double>(), e1 = mesh.vertices[t[1]].cast<double>() - a, e2 = mesh.vertices[t[2]].cast<double>() - a;
        const Vec3d p = ray.cross(e2);
        const double det = e1.dot(p);
        if (std::abs(det) < 1e-15) continue;
        const Vec3d s = origin - a, q = s.cross(e1);
        const double u = s.dot(p) / det, v = ray.dot(q) / det, depth = e2.dot(q) / det;
        if (u < 0 || v < 0 || u + v > 1 || depth <= 0) continue;
        if (best == 0 || depth < best) best = depth;
    }
    return best;
}

SyntheticOptions smallOptions()
{
    SyntheticOptions options;
    options.views = 12;
    options.width = 80;
    options.height = 60;
    options.noise = 0;
    options.holeDegrees = 0;  // a closed surface
    return options;
}

// A result that matches the mesh exactly. Its triangles have the widths the scene needs.
tsdf::Result perfectResult(const Ball &mesh, float h)
{
    tsdf::Result result;
    for (size_t i = 0; i < mesh.triangles.size(); i++) {
        tsdf::Triangle t;
        for (int k = 0; k < 3; k++) {
            const Vec3 &p = mesh.vertices[mesh.triangles[i][k]];
            t.v[k] = {p.x(), p.y(), p.z()};
        }
        t.h = h;
        t.seen = true;
        result.triangles.push_back(t);
    }
    result.tsdfTriangles = result.triangles;
    result.report.blocksByWidth = {{h, 10}, {2 * h, 10}};
    return result;
}

size_t failures(const std::vector<Limit> &limits) { return static_cast<size_t>(std::count_if(limits.begin(), limits.end(), [](const Limit &l) { return !l.passed; })); }
bool fails(const std::vector<Limit> &limits, const std::string &name)
{
    for (const Limit &l : limits) {
        if (l.name.find(name) != std::string::npos && !l.passed) return true;
    }
    return false;
}
}  // namespace

TEST(metasphere_depth_matches_rays)
{
    const Ball mesh = ball(2, 5, kCentre);
    const SyntheticScene scene = makeScene(mesh.vertices, mesh.triangles, smallOptions());
    CHECK(scene.images.size() == 12 && scene.exactDepths.size() == 12);
    if (scene.images.size() != 12) return;
    std::mt19937 rng(1);
    size_t hits = 0, misses = 0, wrong = 0;
    for (int i = 0; i < 500; i++) {
        const size_t view = rng() % 12;
        // Near the middle, as the ball is small in the farther views.
        const int x = 20 + static_cast<int>(rng() % 40), y = 10 + static_cast<int>(rng() % 40);
        const tsdf::DepthCamera &camera = scene.cameras[view];
        const Raster raster = rasterize(camera, mesh.vertices, mesh.triangles);
        const double exact = rayDepth(mesh, centreOf(camera), rayOf(camera, x, y)), q = raster.inverseDepth[y * 80 + x];
        if (exact > 0) wrong += !(q > 0) || std::abs(1 / q / exact - 1) > 1e-5;
        else wrong += q != 0 || raster.triangle[y * 80 + x] != -1;
        (exact > 0 ? hits : misses)++;
        // Good pixels have the same depth. Others are 0, if they miss or are beside a depth edge.
        const float depth = scene.images[view].depth[y * 80 + x];
        if (depth > 0) wrong += std::abs(depth / exact - 1) > 1e-5;
        else if (exact > 0) wrong += rayOf(camera, x, y).normalized().dot((kCentre - centreOf(camera)).normalized()) > std::cos(std::asin(0.7 * 5 / (kCentre - centreOf(camera)).norm()));
    }
    CHECK(wrong == 0 && hits > 100 && misses > 100);

    // Cells are only joined between good pixels, and nothing joins the background.
    size_t joined = 0, bad = 0;
    for (size_t view = 0; view < 12; view++) {
        const auto &image = scene.images[view];
        for (int y = 0; y < 59; y++) {
            for (int x = 0; x < 79; x++) {
                const CellJoin join = image.cells[y * 79 + x];
                const bool good[4] = {image.depth[y * 80 + x] > 0, image.depth[y * 80 + x + 1] > 0, image.depth[(y + 1) * 80 + x + 1] > 0, image.depth[(y + 1) * 80 + x] > 0};
                const int without = static_cast<int>(join) - static_cast<int>(CellJoin::Without0);
                for (int k = 0; k < 4; k++) bad += join != CellJoin::None && without != k && !good[k];
                joined += join != CellJoin::None;
            }
        }
    }
    CHECK(bad == 0 && joined > 1000);

    // A ball in front of another. Cells across its outline aren't joined, and pixels on either side aren't good.
    Ball two = ball(3, 1, Vec3d(0, 0, 0));
    const Ball back = ball(3, 2, Vec3d(-6, 0, 0));
    const uint32_t base = static_cast<uint32_t>(two.vertices.size());
    two.vertices.insert(two.vertices.end(), back.vertices.begin(), back.vertices.end());
    for (const auto &t : back.triangles) two.triangles.push_back({t[0] + base, t[1] + base, t[2] + base});
    SyntheticOptions options = smallOptions();
    options.views = 30;
    options.width = options.height = 100;
    const SyntheticScene both = makeScene(two.vertices, two.triangles, options);
    size_t crossing = 0, joinedAcross = 0, goodAcross = 0;
    for (size_t view = 0; view < both.images.size(); view++) {
        const Raster raster = rasterize(both.cameras[view], two.vertices, two.triangles);
        const auto isFront = [&](int x, int y) { return raster.triangle[y * 100 + x] >= 0 && raster.triangle[y * 100 + x] < static_cast<int>(two.triangles.size() - back.triangles.size()); };
        const auto isBack = [&](int x, int y) { return raster.triangle[y * 100 + x] >= 0 && !isFront(x, y); };
        for (int y = 0; y < 99; y++) {
            for (int x = 0; x < 99; x++) {
                if (!((isFront(x, y) && isBack(x + 1, y)) || (isBack(x, y) && isFront(x + 1, y)))) continue;
                crossing++;
                joinedAcross += both.images[view].cells[y * 99 + x] != CellJoin::None;
                goodAcross += both.images[view].depth[y * 100 + x] > 0 || both.images[view].depth[y * 100 + x + 1] > 0;
            }
        }
    }
    CHECK(crossing > 20 && joinedAcross == 0 && goodAcross == 0);
}

TEST(metasphere_cameras_change_distance)
{
    const Ball mesh = ball(3, 5, kCentre);
    SyntheticOptions options = smallOptions();
    options.views = 200;
    const SyntheticScene scene = makeScene(mesh.vertices, mesh.triangles, options);
    CHECK(scene.cameras.size() == 200 && (scene.centre - kCentre).norm() < 1e-4);
    CHECK_NEAR(scene.radius, 5, 1e-4);
    if (scene.cameras.size() != 200) return;
    Vec3d sum = Vec3d::Zero();
    double nearest = 100, farthest = 0, closestPair = 10;
    std::vector<Vec3d> directions;
    for (const auto &camera : scene.cameras) {
        const Vec3d offset = centreOf(camera) - kCentre, direction = offset.normalized();
        // It changes slowly on the near side, and quickly towards the far one. So far views don't see the near side.
        const double t = (1 - direction.x()) / 2;
        CHECK_NEAR(offset.norm(), 5 * 1.5 * std::pow(4.0, t * t * t * t), 1e-3);
        nearest = std::min(nearest, offset.norm() / 5);
        farthest = std::max(farthest, offset.norm() / 5);
        sum += direction;
        for (const Vec3d &other : directions) closestPair = std::min(closestPair, (direction - other).norm());
        directions.push_back(direction);
        // It faces the centre, and its axes are right, down and forward.
        const Vec3d middle = project(camera, kCentre);
        CHECK_NEAR(middle.x(), 39.5, 1e-3);
        CHECK_NEAR(middle.y(), 29.5, 1e-3);
        CHECK_NEAR(middle.z(), offset.norm(), 1e-3);
        const auto &R = camera.cameraToWorld;
        const Vec3d right(R[0], R[3], R[6]), down(R[1], R[4], R[7]), forward(R[2], R[5], R[8]);
        CHECK((right.cross(down) - forward).norm() < 1e-9 && (forward + direction).norm() < 1e-6);
        if (std::abs(direction.z()) < 0.8) CHECK(down.z() < 0);  // +z is up in the world
        CHECK(camera.fx == scene.cameras[0].fx && camera.fy == camera.fx);
        const Vec3d p = centreOf(camera) + 7 * rayOf(camera, 12, 34);
        CHECK((project(camera, p) - Vec3d(12, 34, 7)).norm() < 1e-9);
    }
    CHECK(nearest < 1.501 && farthest > 5.8);
    CHECK(sum.norm() / 200 < 0.01 && closestPair > 0.1);
    // The whole ball is in view, even from the nearest camera.
    for (size_t view = 0; view < scene.images.size(); view++) {
        const Raster raster = rasterize(scene.cameras[view], mesh.vertices, mesh.triangles);
        for (int x = 0; x < 80; x++) CHECK(raster.triangle[x] < 0 && raster.triangle[59 * 80 + x] < 0);
    }
    const auto rejects = [](const std::function<void(SyntheticOptions &)> &change) {
        SyntheticOptions o;
        change(o);
        try {
            checkOptions(o);
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };
    CHECK(!rejects([](SyntheticOptions &) {}));
    CHECK(rejects([](SyntheticOptions &o) { o.views = 0; }) && rejects([](SyntheticOptions &o) { o.width = 1; }) && rejects([](SyntheticOptions &o) { o.height = 1; }));
    CHECK(rejects([](SyntheticOptions &o) { o.near = 1; }) && rejects([](SyntheticOptions &o) { o.far = 1.4; }) && rejects([](SyntheticOptions &o) { o.noise = -1; }));
    CHECK(rejects([](SyntheticOptions &o) { o.holeDegrees = -1; }) && rejects([](SyntheticOptions &o) { o.holeDegrees = 180; }));
}

TEST(metasphere_noise_is_repeatable)
{
    const Ball mesh = ball(3, 5, kCentre);
    SyntheticOptions options = smallOptions();
    options.noise = 0.5;
    const SyntheticScene a = makeScene(mesh.vertices, mesh.triangles, options), b = makeScene(mesh.vertices, mesh.triangles, options);
    options.seed = 43;
    const SyntheticScene c = makeScene(mesh.vertices, mesh.triangles, options);
    options.noise = 0;
    const SyntheticScene clean = makeScene(mesh.vertices, mesh.triangles, options);
    CHECK(a.images.size() == 12 && b.images.size() == 12 && c.images.size() == 12 && clean.images.size() == 12);
    if (a.images.size() != 12 || clean.images.size() != 12) return;
    double sum = 0, squares = 0;
    size_t n = 0, differentSeed = 0;
    for (size_t view = 0; view < 12; view++) {
        CHECK(a.images[view].depth == b.images[view].depth && a.images[view].cells == clean.images[view].cells);
        CHECK(a.exactDepths[view] == clean.images[view].depth);
        differentSeed += a.images[view].depth != c.images[view].depth;
        for (size_t i = 0; i < a.images[view].depth.size(); i++) {
            const double exact = clean.images[view].depth[i];
            CHECK((exact > 0) == (a.images[view].depth[i] > 0));
            if (!(exact > 0)) continue;
            const double error = (a.images[view].depth[i] - exact) / (exact / a.cameras[view].fx);
            sum += error;
            squares += error * error;
            n++;
        }
    }
    CHECK(differentSeed == 12 && n > 5000);
    const double mean = sum / static_cast<double>(n);
    CHECK_NEAR(mean, 0, 0.02);
    CHECK_NEAR(std::sqrt(squares / static_cast<double>(n) - mean * mean), 0.5, 0.02);

    options.holeDegrees = 30;
    const SyntheticScene hole = makeScene(mesh.vertices, mesh.triangles, options);
    size_t removed = 0, wrong = 0;
    for (size_t view = 0; view < 12; view++) {
        for (int y = 0; y < 60; y++) {
            for (int x = 0; x < 80; x++) {
                const float before = clean.images[view].depth[y * 80 + x], after = hole.images[view].depth[y * 80 + x];
                if (!(before > 0)) continue;
                const Vec3d p = centreOf(hole.cameras[view]) + before * rayOf(hole.cameras[view], x, y) - kCentre;
                const double angle = std::acos(p.normalized().z()) / kDegree;
                if (angle < 29.99) wrong += after != 0;
                else if (angle > 30.01) wrong += after != before;
                removed += after == 0;
            }
        }
    }
    CHECK(removed > 50 && wrong == 0);
}

TEST(metasphere_evaluation_finds_errors)
{
    const Ball mesh = ball(5, 5, kCentre);
    SyntheticOptions options = smallOptions();
    options.views = 40;
    options.width = 160;
    options.height = 120;
    const SyntheticScene scene = makeScene(mesh.vertices, mesh.triangles, options);
    CHECK(scene.images.size() == 40);
    if (scene.images.size() != 40) return;
    // The farthest views' pixels are about 0.5 wide at the surface. The triangles are too, so some are under 1 pixel
    // from there. Use a coarser mesh for the result, so they aren't.
    const Ball coarse = ball(3, 5, kCentre);
    const float h = 2.0f;
    const tsdf::Result perfect = perfectResult(coarse, h);
    const std::vector<Limit> limits = evaluate(mesh.vertices, mesh.triangles, scene, perfect, options);
    CHECK(limits.size() >= 9 && failures(limits) == 0);
    for (const Limit &l : limits) {
        if (!l.passed) std::printf("%s: %g, limit %g\n", l.name.c_str(), l.value, l.limit);
    }
    const auto check = [&](const std::string &name, const std::function<void(tsdf::Result &)> &change, const SyntheticOptions &with) {
        tsdf::Result result = perfect;
        change(result);
        const bool found = fails(evaluate(mesh.vertices, mesh.triangles, scene, result, with), name);
        if (!found) std::printf("not found: %s\n", name.c_str());
        CHECK(found);
    };
    const auto both = [](tsdf::Result &r, const std::function<void(std::vector<tsdf::Triangle> &)> &change) {
        change(r.triangles);
        change(r.tsdfTriangles);
    };
    check("facing inward", [](tsdf::Result &r) {
        for (size_t i = 0; i < r.triangles.size(); i += 100) std::swap(r.triangles[i].v[0], r.triangles[i].v[1]);
    }, options);
    const auto removePatch = [](std::vector<tsdf::Triangle> &list) {
        std::erase_if(list, [](const tsdf::Triangle &t) { return t.v[0][0] > 10 + 4.0f; });
    };
    check("of the visible vertices are near the meshlet mesh", [&](tsdf::Result &r) { removePatch(r.triangles); for (auto &t : r.triangles) t.h = 0.5f; }, options);
    check("of the visible vertices are near the TSDF mesh", [&](tsdf::Result &r) { removePatch(r.tsdfTriangles); for (auto &t : r.tsdfTriangles) t.h = 0.5f; }, options);
    const auto moveOut = [](std::vector<tsdf::Triangle> &list) {
        for (auto &t : list) {
            for (auto &p : t.v) {
                const Vec3d q = Vec3d(p[0], p[1], p[2]) - kCentre, moved = kCentre + q * (1 + 2 * t.h / q.norm());
                for (int k = 0; k < 3; k++) p[k] = static_cast<float>(moved[k]);
            }
        }
    };
    check("of the TSDF mesh is", [&](tsdf::Result &r) { moveOut(r.tsdfTriangles); }, options);
    check("of the meshlet mesh is", [&](tsdf::Result &r) { moveOut(r.triangles); }, options);
    check("under 1 pixel", [&](tsdf::Result &r) { r.triangles = perfectResult(ball(6, 5, kCentre), h).triangles; }, options);
    check("under 2 pixels", [&](tsdf::Result &r) { both(r, [](auto &list) { for (auto &t : list) t.h = 0.1f; }); }, options);
    check("under 2 pixels", [](tsdf::Result &r) { r.report.patchesUnderMinimum = 1; }, options);
    check("voxel sizes", [](tsdf::Result &r) { r.report.blocksByWidth.pop_back(); }, options);
    check("cracks", [](tsdf::Result &r) { r.triangles.erase(r.triangles.begin() + 5); }, options);

    SyntheticOptions withHole = options;
    withHole.holeDegrees = 40;
    check("inside the hole", [&](tsdf::Result &r) { both(r, [](auto &list) { for (auto &t : list) t.h = 0.5f; }); }, withHole);
    check("open edges", [](tsdf::Result &) {}, withHole);
    const auto cutHole = [](std::vector<tsdf::Triangle> &list) {
        std::erase_if(list, [](const tsdf::Triangle &t) {
            const Vec3d p = (Vec3d(t.v[0][0], t.v[0][1], t.v[0][2]) + Vec3d(t.v[1][0], t.v[1][1], t.v[1][2]) + Vec3d(t.v[2][0], t.v[2][1], t.v[2][2])) / 3 - kCentre;
            return p.normalized().z() > std::cos(40 * kDegree);
        });
    };
    tsdf::Result open = perfect;
    both(open, cutHole);
    const SyntheticScene holed = makeScene(mesh.vertices, mesh.triangles, withHole);
    const std::vector<Limit> holeLimits = evaluate(mesh.vertices, mesh.triangles, holed, open, withHole);
    CHECK(holeLimits.size() > limits.size() && failures(holeLimits) == 0);
    for (const Limit &l : holeLimits) {
        if (!l.passed) std::printf("with a hole: %s: %g, limit %g\n", l.name.c_str(), l.value, l.limit);
    }
    const auto checkOpen = [&](const std::string &name, const std::function<void(tsdf::Result &)> &change) {
        tsdf::Result result = open;
        change(result);
        const bool found = fails(evaluate(mesh.vertices, mesh.triangles, holed, result, withHole), name);
        if (!found) std::printf("not found: %s\n", name.c_str());
        CHECK(found);
    };
    // A hole on the far side from the cut, of one triangle.
    const auto removeOne = [](std::vector<tsdf::Triangle> &list) {
        const auto lowest = std::min_element(list.begin(), list.end(), [](const tsdf::Triangle &a, const tsdf::Triangle &b) { return a.v[0][2] < b.v[0][2]; });
        list.erase(lowest);
    };
    checkOpen("TSDF mesh's open edges more than 3 voxels", [&](tsdf::Result &r) { both(r, removeOne); });
    checkOpen("cracks", [&](tsdf::Result &r) { removeOne(r.triangles); });
    checkOpen("open edges missing from the meshlet mesh", [&](tsdf::Result &r) { removeOne(r.tsdfTriangles); });
    checkOpen("open edges missing from the meshlet mesh", [&](tsdf::Result &r) { r.triangles = perfect.triangles; });
    checkOpen("open edges", [&](tsdf::Result &r) { r = perfect; });

    // Vertices within a voxel of the cut don't count, but others do. Use 1-wide voxels, and remove everything closer
    // to the cut than this. Vertices up to a voxel closer than that aren't covered.
    const auto trim = [&](double distance) {
        tsdf::Result result = perfectResult(ball(5, 5, kCentre), 1.0f);
        both(result, [&](std::vector<tsdf::Triangle> &list) {
            std::erase_if(list, [&](const tsdf::Triangle &t) {
                const Vec3d p = (Vec3d(t.v[0][0], t.v[0][1], t.v[0][2]) + Vec3d(t.v[1][0], t.v[1][1], t.v[1][2]) + Vec3d(t.v[2][0], t.v[2][1], t.v[2][2])) / 3;
                return insideHole(p, kCentre, 40) > -distance;
            });
        });
        const auto trimmed = evaluate(mesh.vertices, mesh.triangles, holed, result, withHole);
        return fails(trimmed, "near the TSDF mesh") || fails(trimmed, "near the meshlet mesh");
    };
    CHECK(!trim(0) && !trim(1.7));
    CHECK(trim(3));
}

TEST(metasphere_defaults_to_half)
{
    const Ball mesh = ball(3, 5, kCentre);
    SyntheticOptions options;
    options.views = 12;
    options.width = 80;
    options.height = 60;
    options.noise = 0;
    const SyntheticScene scene = makeScene(mesh.vertices, mesh.triangles, options);
    CHECK(scene.images.size() == 12);
    size_t kept = 0, inRemovedHalf = 0;
    for (size_t view = 0; view < scene.images.size(); view++) {
        for (int y = 0; y < 60; y++) {
            for (int x = 0; x < 80; x++) {
                const float depth = scene.images[view].depth[y * 80 + x];
                if (!(depth > 0)) continue;
                kept++;
                inRemovedHalf += (centreOf(scene.cameras[view]) + depth * rayOf(scene.cameras[view], x, y)).z() > kCentre.z() + 1e-3;
            }
        }
    }
    CHECK(kept > 1000 && inRemovedHalf == 0);
}

TEST(metasphere_half_ball_reconstructs)
{
    // The whole process on an open surface, checked by the example's own code. The limits about triangle sizes and
    // coverage depend on the scene, so they're left out.
    const Ball mesh = ball(5, 5, kCentre);
    SyntheticOptions options;
    options.views = 40;
    const SyntheticScene scene = makeScene(mesh.vertices, mesh.triangles, options);
    const tsdf::Result result = tsdf::buildTsdfMesh(scene.cameras, [&](size_t view) { return scene.images[view]; }, {}, tsdf::Settings(), true);
    const std::vector<Limit> limits = evaluate(mesh.vertices, mesh.triangles, scene, result, options);
    size_t checked = 0;
    for (const char *name : {"cracks", "open edges", "inside the hole", "voxels under 2 pixels", "facing inward", "mesh is within"}) {
        for (const Limit &l : limits) {
            if (l.name.find(name) == std::string::npos) continue;
            if (!l.passed) std::printf("%s: %g, limit %g\n", l.name.c_str(), l.value, l.limit);
            CHECK(l.passed);
            checked++;
        }
    }
    CHECK(checked >= 9);
    std::set<int> levels;
    for (const tsdf::Triangle &t : result.triangles) levels.insert(t.level);
    CHECK(levels.size() >= 2);  // so it has borders between levels
}

#ifdef SPRINGLS_TSDF_GPU
TEST(metasphere_gpu_depth_matches_cpu)
{
    // A ball in front of another one, so there are hidden surfaces and depth edges.
    Ball mesh = ball(4, 1, Vec3(100, 50, -20).cast<double>());
    const Ball back = ball(5, 2, Vec3d(94, 50.5, -19));
    const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
    mesh.vertices.insert(mesh.vertices.end(), back.vertices.begin(), back.vertices.end());
    for (const auto &t : back.triangles) mesh.triangles.push_back({t[0] + base, t[1] + base, t[2] + base});

    std::string error;
    const std::unique_ptr<GpuRasterizer> gpu = GpuRasterizer::create(mesh.vertices, mesh.triangles, error);
    if (!gpu) {
#if defined(__linux__)
        // Only computers without a display can skip this.
        if (!std::getenv("DISPLAY") && !std::getenv("WAYLAND_DISPLAY")) {
            std::printf("  skipped: %s\n", error.c_str());
            return;
        }
#endif
        std::printf("  %s\n", error.c_str());
        CHECK(false);
        return;
    }
    std::printf("  %s\n", gpu->name().c_str());
    const Vec3d middle(97, 50.2, -19.6);
    size_t hits = 0, mixed = 0, otherTriangle = 0, wrongDepth = 0, wrongSize = 0, front = 0, behind = 0;
    for (int i = 0; i < 8; i++) {
        // Different shapes, sizes and focal lengths, and off centre, so it can't be flipped or moved by half a pixel.
        const Vec3d eye = middle + Vec3d(9 + 2 * i, 3 - i, 2 + 0.5 * i);
        tsdf::DepthCamera camera = cameraAt(eye, middle, 301 + 16 * i, 222 - 7 * i, 400 + 30 * i);
        camera.fy *= 1.1;
        camera.cx += 11.3;
        camera.cy -= 6.7;
        const Raster expected = rasterize(camera, mesh.vertices, mesh.triangles), drawn = gpu->render(camera);
        const size_t pixels = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
        wrongSize += drawn.triangle.size() != pixels || drawn.inverseDepth.size() != pixels;
        if (wrongSize > 0) break;
        for (size_t p = 0; p < pixels; p++) {
            const bool hit = expected.triangle[p] >= 0;
            CHECK((drawn.triangle[p] >= 0) == (drawn.inverseDepth[p] > 0));
            mixed += hit != (drawn.triangle[p] >= 0);
            hits += hit;
            if (!hit || drawn.triangle[p] < 0) continue;
            (expected.triangle[p] < static_cast<int>(mesh.triangles.size() - back.triangles.size()) ? front : behind)++;
            if (expected.triangle[p] != drawn.triangle[p]) otherTriangle++;
            // Within 0.02 of a pixel's width at that depth, except where surfaces are steep.
            else wrongDepth += std::abs(expected.inverseDepth[p] / drawn.inverseDepth[p] - 1) > 0.02 / camera.fx;
        }
    }
    CHECK(wrongSize == 0 && front > 10000 && behind > 10000);
    // The graphics card rounds corners to a fraction of a pixel, so pixels on edges can be different.
    std::printf("  %zu pixels: %zu only drawn by one, %zu from another triangle, %zu with another depth\n", hits, mixed, otherTriangle, wrongDepth);
    CHECK(mixed * 200 <= hits && otherTriangle * 20 <= hits && wrongDepth * 200 <= hits);
}
#endif

TEST(metasphere_scene_uses_renderer)
{
    // Drawing with the CPU's code gives exactly the same scene, however many views it draws at once.
    const Ball mesh = ball(4, 5, kCentre);
    SyntheticOptions options = smallOptions();
    options.views = 37;
    options.noise = 0.5;
    size_t calls = 0;
    const SyntheticScene normal = makeScene(mesh.vertices, mesh.triangles, options);
    const SyntheticScene drawn = makeScene(mesh.vertices, mesh.triangles, options, [&](const tsdf::DepthCamera &camera) {
        calls++;
        return rasterize(camera, mesh.vertices, mesh.triangles);
    });
    CHECK(calls == 37 && drawn.images.size() == 37 && normal.images.size() == 37);
    for (size_t i = 0; i < std::min(drawn.images.size(), normal.images.size()); i++) {
        CHECK(drawn.images[i].depth == normal.images[i].depth && drawn.images[i].cells == normal.images[i].cells && drawn.exactDepths[i] == normal.exactDepths[i]);
    }
}
