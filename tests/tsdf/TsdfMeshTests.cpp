#include "../Check.hpp"
#include "TestMeshes.hpp"
#include "TestViews.hpp"

#include <tsdf/ViewSizes.hpp>

#include <algorithm>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>

using namespace springls;
using namespace springls::tsdf;
using namespace tsdf_test;

namespace
{
// A bumpy sphere, about 5 across, and 24 cameras around it at different distances.
double bumpyRadius(const Vec3d &d) { return 5 + 0.3 * std::sin(4 * d.x()) * std::cos(3 * d.y()) + 0.2 * std::sin(5 * d.z()); }

std::optional<double> bumpySphere(const Vec3d &origin, const Vec3d &ray)
{
    // Step along the ray until it's inside, then halve the last step.
    const double length = ray.norm(), step = 0.05 / length;
    double t = std::max(0.0, (origin.norm() - 6) / length);
    const double end = (origin.norm() + 6) / length;
    const auto outside = [&](double at) {
        const Vec3d p = origin + at * ray;
        return p.norm() - bumpyRadius(p.normalized());
    };
    for (; t < end; t += step) {
        if (outside(t) > 0) continue;
        double lo = t - step, hi = t;
        for (int i = 0; i < 40; i++) (outside(0.5 * (lo + hi)) > 0 ? lo : hi) = 0.5 * (lo + hi);
        return hi;
    }
    return std::nullopt;
}

struct Scene {
    std::vector<DepthCamera> cameras;
    std::vector<DepthImage> images;
    LoadDepth load() const
    {
        return [this](size_t view) { return images.at(view); };
    }
};

const Scene &bumpyScene()
{
    static const Scene scene = [] {
        Scene s;
        for (int i = 0; i < 24; i++) {
            const double z = 1 - (2 * i + 1.0) / 24, a = 2.399963 * i, r = std::sqrt(1 - z * z);
            const Vec3d direction(r * std::cos(a), r * std::sin(a), z);
            s.cameras.push_back(lookAt((16 + 4 * direction.x()) * direction, Vec3d(0, 0, 0), 240, 240, 300));
            s.images.push_back(renderDepth(s.cameras.back(), bumpySphere));
        }
        return s;
    }();
    return scene;
}

Vec3d vec(const std::array<float, 3> &p) { return Vec3d(p[0], p[1], p[2]); }
double areaOf(const Corners &t) { return 0.5 * (vec(t[1]) - vec(t[0])).cross(vec(t[2]) - vec(t[0])).norm(); }

// Joins equal positions, for checking edges. Levels can only be joined like this if they're all the same.
TriMesh weld(const std::vector<Triangle> &triangles)
{
    TriMesh mesh;
    std::map<std::array<float, 3>, uint32_t> at;
    for (const Triangle &t : triangles) {
        std::array<uint32_t, 3> face{};
        for (int k = 0; k < 3; k++) {
            const auto [it, added] = at.emplace(t.v[k], static_cast<uint32_t>(mesh.vertexes.size()));
            if (added) mesh.vertexes.push_back(vec(t.v[k]).cast<float>());
            face[k] = it->second;
        }
        mesh.triangles.push_back(face);
    }
    return mesh;
}

template <class Run>
std::string errorFrom(Run &&run)
{
    try {
        run();
    } catch (const std::exception &e) {
        return e.what();
    }
    return "";
}

const Surface kGround = planeSurface(Vec3d(0, 0, 0), Vec3d(0, 0, 1));
DepthCamera above(double height, double x = 0) { return lookAt(Vec3d(x, 0, height), Vec3d(x, 0, 0), 101, 101, 100); }

// A triangle that faces up, with its centre at (x, y, z).
Corners flat(double x, double y, double z, double size = 0.3, bool up = true)
{
    const auto p = [&](double dx, double dy) { return std::array<float, 3>{static_cast<float>(x + size * dx), static_cast<float>(y + size * dy), static_cast<float>(z)}; };
    if (up) return {p(1, 0), p(-0.5, 0.8), p(-0.5, -0.8)};
    return {p(1, 0), p(-0.5, -0.8), p(-0.5, 0.8)};
}
}  // namespace

TEST(tsdf_mesh_whole_process)
{
    const Scene &scene = bumpyScene();
    for (const bool keep : {false, true}) {
        const Result result = buildTsdfMesh(scene.cameras, scene.load(), {}, Settings(), keep);
        const Report &report = result.report;
        CHECK(result.triangles.size() > 500);
        if (result.triangles.empty() || report.viewMedianAreas.empty() || report.trianglesByLevel.empty()) return;
        CHECK(result.tsdfTriangles.empty() != keep);
        if (keep) {
            CHECK(result.tsdfTriangles.size() == report.tsdfTriangles && openEdges(weld(result.tsdfTriangles)).empty());
            for (const Triangle &t : result.tsdfTriangles) CHECK(t.h > 0);
        }
        CHECK(report.patchesUnderMinimum == 0 && report.raisedPatches == 0);
        CHECK(!report.trianglesByLevel.empty() && report.trianglesByLevel[0] > result.triangles.size());
        CHECK(report.blocksByWidth.size() >= 2 && report.viewMedianAreas.size() == scene.cameras.size() && !report.seconds.empty());
        size_t inward = 0, bad = 0, farOff = 0, under = 0;
        double smallest = 1e9;
        std::set<int> levels;
        for (const Triangle &t : result.triangles) {
            const Vec3d a = vec(t.v[0]), b = vec(t.v[1]), c = vec(t.v[2]), centre = (a + b + c) / 3;
            const double area = areaOf(t.v), perimeter = (b - a).norm() + (c - b).norm() + (a - c).norm();
            inward += (b - a).cross(c - a).dot(centre) <= 0;
            bad += !(2 * area / perimeter > 1e-7 * std::max({(b - a).norm(), (c - b).norm(), (a - c).norm()}));
            bad += !(t.h > 0) || t.level < 0 || t.level >= static_cast<int>(report.trianglesByLevel.size());
            bad += !t.seen || !(t.smallestArea > 0) || t.smallestArea > t.typicalArea || t.rgb != std::array<float, 3>{0.5f, 0.5f, 0.5f};
            farOff += std::abs(centre.norm() - bumpyRadius(centre.normalized())) > t.h;
            under += t.smallestArea < 1;
            smallest = std::min<double>(smallest, t.smallestArea);
            levels.insert(t.level);
        }
        CHECK(inward == 0 && bad == 0 && farOff == 0 && under <= result.triangles.size() / 100);
        CHECK(under == report.smallTrianglesKept);
        CHECK_NEAR(smallest, report.smallestArea, 1e-6);
        CHECK(!levels.empty());
        // There are no holes. Levels can meet with one longer edge beside shorter ones, so check with lines.
        for (int i = 0; i < 60; i++) {
            const double z = 1 - (2 * i + 1.0) / 60, angle = 2.399963 * i + 0.1, r = std::sqrt(1 - z * z);
            const Vec3d direction(r * std::cos(angle), r * std::sin(angle), z);
            int hits = 0;
            for (const Triangle &t : result.triangles) {
                const Vec3d a = vec(t.v[0]), e1 = vec(t.v[1]) - a, e2 = vec(t.v[2]) - a, p = direction.cross(e2);
                const double det = e1.dot(p);
                if (std::abs(det) < 1e-14) continue;
                const Vec3d q = (-a).cross(e1);
                const double u = (-a).dot(p) / det, v = direction.dot(q) / det;
                hits += u >= 0 && v >= 0 && u + v <= 1 && e2.dot(q) / det > 0;
            }
            CHECK(hits == 1);
        }
        std::vector<double> medians = report.viewMedianAreas;
        for (double m : medians) CHECK(m > 0);
        std::sort(medians.begin(), medians.end());
        CHECK_NEAR(medians[(medians.size() - 1) / 2], report.chosenSize, 0.05 * report.chosenSize);
    }
}

TEST(tsdf_mesh_sizes_use_seeing_views)
{
    // Footprints at the ground are 0.1, 0.2, 0.4 and 0.3. The last view can't see the ground, as something's in front.
    const std::vector<double> heights{10, 20, 40, 30};
    const LoadMap load = [&](size_t view) {
        return renderMap(above(heights[view]), view == 3 ? planeSurface(Vec3d(0, 0, 5), Vec3d(0, 0, 1)) : kGround);
    };
    // The second point is only in the two farther views, and the third and fourth are in none. With h = 0.5, a view
    // sees points that are within 1 of its depth.
    const std::vector<Vec3d> points{Vec3d(0.1, 0.2, 0), Vec3d(7, 0.2, 0), Vec3d(60, 0, 0), Vec3d(0.1, 0.2, -3), Vec3d(0.1, 0.2, 0.99), Vec3d(0.1, 0.2, 1.01)};
    const std::vector<double> h(points.size(), 0.5);
    const std::vector<Sightings> sightings = findSightings(points, h, 4, load);
    CHECK(sightings.size() == 4);
    if (sightings.size() != 4) return;
    CHECK(sightings[0].points == (std::vector<uint32_t>{0, 4}));
    CHECK(sightings[1].points == (std::vector<uint32_t>{0, 1, 4}) && sightings[2].points == (std::vector<uint32_t>{0, 1, 4}));
    CHECK(sightings[3].points.empty());
    CHECK_NEAR(sightings[1].footprints[0], 0.2, 1e-6);
    CHECK_NEAR(sightings[0].footprints[1], 0.0901, 1e-6);  // at the point's own depth

    const Footprints footprints = findFootprints(points, sightings);
    CHECK(footprints.seen == (std::vector<uint8_t>{1, 1, 0, 0, 1, 0}));
    if (footprints.typical.size() != points.size() || footprints.farthest.size() != points.size()) return;
    const auto check = [&](size_t i, double typical, double farthest) {
        CHECK_NEAR(footprints.typical.at(i), typical, 1e-5);
        CHECK_NEAR(footprints.farthest.at(i), farthest, 1e-5);
    };
    check(0, 0.2, 0.4);
    check(1, 0.2, 0.4);  // the lower of two
    check(2, 0.2, 0.4);  // from point 1
    check(3, 0.2, 0.4);  // from point 0
    check(5, 0.1901, 0.3901);  // from point 4
    CHECK(!errorFrom([&] { findFootprints(points, std::vector<Sightings>(4)); }).empty());

    std::vector<double> values{5, 1, 4, 2};
    CHECK(lowerMedian(values) == 2);
    values = {3, 1, 2};
    CHECK(lowerMedian(values) == 2);
    values.clear();
    CHECK(std::isnan(lowerMedian(values)));

    // The nearest point matches a direct search.
    std::mt19937 rng(2);
    std::uniform_real_distribution<double> random(-1, 1);
    const auto randomPoint = [&] { return Vec3d(random(rng), random(rng), 0.1 * random(rng)); };
    std::vector<Vec3d> cloud;
    for (int i = 0; i < 500; i++) cloud.push_back(randomPoint());
    cloud.push_back(cloud[7]);
    const NearestPoint nearest(cloud);
    for (int i = 0; i < 300; i++) {
        const Vec3d p = i == 0 ? cloud[7] : 1.5 * randomPoint();
        int best = 0;
        for (int k = 1; k < static_cast<int>(cloud.size()); k++) {
            if ((cloud[k] - p).squaredNorm() < (cloud[best] - p).squaredNorm()) best = k;
        }
        CHECK(nearest.find(p) == best);
    }
    CHECK(NearestPoint({}).find(Vec3d(0, 0, 0)) == -1);
}

TEST(tsdf_mesh_changes_size)
{
    const Scene &scene = bumpyScene();
    const auto build = [&](double area, size_t most) {
        Settings settings;
        settings.triangleArea = area;
        settings.maxTriangles = most;
        return buildTsdfMesh(scene.cameras, scene.load(), {}, settings);
    };
    const Result normal = build(12, 0), large = build(24, 0);
    CHECK(large.report.chosenSize > normal.report.chosenSize && large.triangles.size() <= normal.triangles.size());
    CHECK(normal.report.wantedSize == normal.report.chosenSize);
    const size_t half = normal.triangles.size() / 2;
    CHECK(half > 0);
    if (half == 0) return;
    const Result limited = build(12, half);
    CHECK(limited.triangles.size() <= half && limited.triangles.size() > 0);
    CHECK_NEAR(limited.report.wantedSize, normal.report.wantedSize, 0.05 * normal.report.wantedSize);
    CHECK(limited.report.chosenSize > limited.report.wantedSize);
}

TEST(tsdf_mesh_keeps_connected_small_triangles)
{
    // Two triangles that share an edge, one that's only connected to them at a point, and a pair further away.
    const auto triangle = [](double ax, double ay, double bx, double by, double cx, double cy) {
        const auto p = [](double x, double y) { return std::array<float, 3>{static_cast<float>(x), static_cast<float>(y), 0}; };
        return Corners{p(ax, ay), p(bx, by), p(cx, cy)};
    };
    const std::vector<Corners> mesh{triangle(0, 0, 1, 0, 0, 1), triangle(1, 0, 1, 1, 0, 1), triangle(1, 1, 2, 1, 2, 2),
                                    triangle(5, 0, 6, 0, 5, 1), triangle(6, 0, 6, 1, 5, 1)};
    size_t removed = 0;
    CHECK(keepLargePieces(mesh, {1, 0, 1, 1, 1}, removed) == (std::vector<uint8_t>{1, 1, 0, 0, 0}) && removed == 2);
    removed = 0;
    CHECK(keepLargePieces(mesh, {0, 0, 0, 0, 1}, removed) == (std::vector<uint8_t>{1, 1, 1, 1, 1}) && removed == 0);

    // Where levels meet: one long edge, from (0, 0) to (3, 0), beside three short ones. They're all connected to it.
    const std::vector<Corners> levels{triangle(0, 0, 3, 0, 1, 2), triangle(1, 0, 0, 0, 0.5, -1), triangle(2, 0, 1, 0, 1.5, -1), triangle(3, 0, 2, 0, 2.5, -1),
                                      // On the same line but past its end, on a parallel line, and across it.
                                      triangle(4, 0, 3, 0, 3.5, -1), triangle(2, 0.01, 1, 0.01, 1.5, -1), triangle(1.5, -0.5, 1.6, 0.5, 2, 0.1)};
    removed = 0;
    CHECK(keepLargePieces(levels, {0, 1, 1, 1, 1, 1, 1}, removed) == (std::vector<uint8_t>{1, 1, 1, 1, 0, 0, 0}) && removed == 3);
    // Small pieces can connect to a large one through each other.
    removed = 0;
    const std::vector<Corners> chain{triangle(0, 0, 3, 0, 1, 2), triangle(1, 0, 0, 0, 0.5, -1), triangle(0, 0, 0.25, -0.5, -1, -1)};
    CHECK(keepLargePieces(chain, {0, 1, 1}, removed) == (std::vector<uint8_t>{1, 1, 1}) && removed == 0);
    CHECK(keepLargePieces({}, {}, removed).empty());
}

TEST(tsdf_mesh_colours)
{
    // Two views straight down, at different heights. The first is red, and the second's blue. The weights are the
    // same, so they're averaged equally, except near the first view's edge.
    const std::vector<DepthCamera> cameras{above(10), above(20)};
    const LoadMap load = [&](size_t view) { return renderMap(cameras[view], kGround); };
    const LoadColour redBlue = [](size_t view) -> SampleColour {
        return [view](double, double) { return view == 0 ? std::array<double, 3>{1, 0, 0} : std::array<double, 3>{0, 0, 1}; };
    };
    const auto near = [](const std::array<float, 3> &rgb, double r, double g, double b, double tolerance) {
        return std::abs(rgb[0] - r) <= tolerance && std::abs(rgb[1] - g) <= tolerance && std::abs(rgb[2] - b) <= tolerance;
    };
    std::vector<Corners> triangles{flat(0, 0, 0), flat(8, 0, 0), flat(0, 0, 0, 0.3, false), flat(8.1, 0, -5)};
    auto colours = findColours(triangles, std::vector<double>(4, 0.25), 2, load, redBlue);
    CHECK(colours.size() == 4);
    if (colours.size() != 4) return;
    CHECK(near(colours[0], 0.5, 0, 0.5, 1e-3));
    CHECK(near(colours[1], 0, 0, 1, 1e-6));  // only the second view sees it
    CHECK(near(colours[2], 0.5, 0, 0.5, 1e-3));  // it faces away from both, so it's the nearest one's colour
    CHECK(near(colours[3], 0, 0, 1, 1e-6));  // neither sees it
    // At column 2.5 or 97.5 of the first view, the nearest pixel it uses is 3 from those outside. So its edge factor is
    // 3/4, compared with 1 for the other view. The angles to the views change the weights a little too.
    const double x = 4.75;
    colours = findColours({flat(x, 0, 0, 0.02)}, {0.25}, 2, load, redBlue);
    const double first = 0.75 * 10 / std::hypot(10, x), second = 20 / std::hypot(20, x);
    CHECK(colours.size() == 1 && near(colours[0], first / (first + second), 0, second / (first + second), 1e-3));
    // It uses the triangle's own normal, not the surface's.
    Corners leaning = flat(0.5, 0, 0, 0.02);
    for (auto &p : leaning) p[2] = static_cast<float>(p[2] - 2 * (p[0] - 0.5));
    colours = findColours({leaning}, {0.25}, 2, load, [](size_t view) -> SampleColour {
        return [view](double, double) { return std::array<double, 3>{view == 0 ? 1.0 : 0.0, 0, 0}; };
    });
    const Vec3d normal = Vec3d(2, 0, 1).normalized();
    const double w0 = normal.dot(Vec3d(-0.5, 0, 10).normalized()), w1 = normal.dot(Vec3d(-0.5, 0, 20).normalized());
    CHECK(colours.size() == 1 && std::abs(colours[0][0] - w0 / (w0 + w1)) < 1e-3);

    // The colour is the average of the centre and the points halfway from it to each corner.
    const double centreX = 0.2, size = 2;
    colours = findColours({flat(centreX, 0, 0, size)}, {0.25}, 1, load, [](size_t) -> SampleColour {
        return [](double u, double) { return std::array<double, 3>{u > 60 ? 1.0 : 0.0, 0, 0}; };  // to the right of x = 1
    });
    CHECK(colours.size() == 1);
    // lookAt() can mirror x, so one or none of the four points is past it: at 0.2 + 1 = 1.2, or at 0.2 - 0.5.
    const double expected = cameras[0].cameraToWorld[0] > 0 ? 0.25 : 0.0;
    if (colours.size() == 1) CHECK(near(colours[0], expected, 0, 0, 1e-6));
    // Points outside the image are left out, instead of changing the average.
    colours = findColours({flat(4.0, 0, 0, 4)}, {0.25}, 1, load, [](size_t) -> SampleColour {
        return [](double u, double v) {
            CHECK(u >= 0 && v >= 0 && u <= 100 && v <= 100);
            return std::array<double, 3>{0.75, 0.5, 0.25};
        };
    });
    CHECK(colours.size() == 1 && near(colours[0], 0.75, 0.5, 0.25, 1e-6));
    // Nothing is coloured.
    colours = findColours({flat(0, 0, -5)}, {0.25}, 2, load, redBlue);
    CHECK(colours.size() == 1 && near(colours[0], 0.5, 0.5, 0.5, 0));

    // The whole process, with colours that change smoothly across the surface.
    const Scene &scene = bumpyScene();
    const auto exact = [](const Vec3d &p) { return std::array<double, 3>{0.5 + 0.07 * p.x(), 0.5 + 0.07 * p.y(), 0.5 + 0.07 * p.z()}; };
    const Result result = buildTsdfMesh(scene.cameras, scene.load(), [&](size_t view) -> SampleColour {
        const DepthMap map(scene.cameras[view], scene.images[view]);
        return [&scene, view, map, exact](double u, double v) {
            const auto sample = map.sample(u, v);
            const DepthCamera &c = scene.cameras[view];
            const double depth = sample ? sample->depth : *bumpySphere(centreOf(c), rayOf(c, u, v));
            return exact(centreOf(c) + depth * rayOf(c, u, v));
        };
    }, Settings());
    size_t wrong = 0;
    for (const Triangle &t : result.triangles) {
        const auto e = exact((vec(t.v[0]) + vec(t.v[1]) + vec(t.v[2])) / 3);
        wrong += !near(t.rgb, e[0], e[1], e[2], 0.03);
    }
    CHECK(!result.triangles.empty() && wrong == 0);
}

TEST(tsdf_mesh_reports_empty_input)
{
    std::set<std::string> errors;
    const auto check = [&](const std::string &error) { CHECK(!error.empty() && errors.insert(error).second); };
    check(errorFrom([] { buildTsdfMesh({}, {}, {}, Settings()); }));
    const std::vector<DepthCamera> camera{above(10)};
    check(errorFrom([&] {
        buildTsdfMesh(camera, [](size_t) { return DepthImage{std::vector<float>(101 * 101, 0.0f), std::vector<CellJoin>(100 * 100, CellJoin::None)}; }, {}, Settings());
    }));
    // Only 3 x 3 pixels are good, so every weight is too small.
    check(errorFrom([&] {
        buildTsdfMesh(camera, [&](size_t) {
            return renderDepth(camera[0], [&](const Vec3d &origin, const Vec3d &ray) -> std::optional<double> {
                return std::max(std::abs(ray.x()), std::abs(ray.y())) < 0.015 ? kGround(origin, ray) : std::nullopt;
            });
        }, {}, Settings());
    }));
    Settings large;
    large.minPieceTriangles = 1000000;
    check(errorFrom([&] { buildTsdfMesh(camera, [&](size_t) { return renderDepth(camera[0], kGround); }, {}, large); }));
    CHECK(errorFrom([&] { buildTsdfMesh(camera, [](size_t) -> DepthImage { throw std::runtime_error("can't read it"); }, {}, Settings()); }) == "can't read it");
    Settings bad;
    bad.voxelPixels = 1;
    check(errorFrom([&] { buildTsdfMesh(camera, [&](size_t) { return renderDepth(camera[0], kGround); }, {}, bad); }));
}

TEST(tsdf_mesh_survives_noise_and_disagreement)
{
    // Depth errors of 1.5 pixels, or one view that's a few voxels behind the others. Both make meshes with lots of
    // joined surfaces and tunnels. Errors alone always have to work. Where views disagree, meshlet-optimizer can still
    // leave a crack. That has to be reported, instead of returning a mesh with one, and nothing else can go wrong.
    size_t copied = 0, split = 0;
    for (uint32_t seed = 0; seed < 6; seed++) {
        const bool disagree = seed % 2 == 1;
        std::mt19937 rng(seed);
        std::normal_distribution<double> normal(0, disagree ? 0.3 : 1.5);
        std::vector<DepthCamera> cameras;
        std::vector<DepthImage> images;
        for (int i = 0; i < 4; i++) {
            const Vec3d eye(0.2 * i, 0.1 * i, 10);
            cameras.push_back(lookAt(eye, Vec3d(eye.x(), eye.y(), 0), 160, 120, 100));
            const Surface plane = planeSurface(Vec3d(0, 0, disagree && i == 3 ? -1.0 : 0.07), Vec3d(0.2, 0.1, 1).normalized());
            images.push_back(renderDepth(cameras.back(), plane, [&](int, int, double depth) { return normal(rng) * depth / 100; }));
        }
        const std::string error = errorFrom([&] {
            const Result result = buildTsdfMesh(cameras, [&](size_t view) { return images[view]; }, {}, Settings());
            CHECK(result.triangles.size() > 100);
            copied += result.report.verticesCopied;
            split += result.report.edgesSplit;
        });
        if (!error.empty()) std::printf("seed %u: %s\n", seed, error.c_str());
        CHECK(error.empty() || (disagree && error.find("left cracks between levels") != std::string::npos));
    }
    CHECK(copied > 100 && split > 0);  // they have the problems this is for
}
