#include <tsdf-metasphere/SyntheticDepth.hpp>

#include <algorithm>
#include <cmath>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

namespace springls::tsdf_example
{
using tsdf::CellJoin;
using tsdf::DepthCamera;

namespace
{
constexpr double kPiD = 3.14159265358979323846;
constexpr double kDepthEdge = 3;  // the largest step between joined pixels, in footprints, as with OpenSplat's --depth-edge

// The same values with any standard library, unlike std::normal_distribution.
double normalNoise(std::mt19937_64 &rng)
{
    const auto uniform = [&] { return (static_cast<double>(rng() >> 11) + 0.5) / 9007199254740992.0; };
    const double r = std::sqrt(-2 * std::log(uniform()));
    return r * std::cos(2 * kPiD * uniform());
}
}  // namespace

void checkOptions(const SyntheticOptions &o)
{
    const auto require = [](bool ok, const char *problem) {
        if (!ok) throw std::invalid_argument(problem);
    };
    require(o.views > 0, "--views has to be above 0");
    require(o.width >= 2 && o.height >= 2, "--width and --height have to be at least 2");
    require(std::isfinite(o.near) && o.near > 1, "--near has to be above 1, so cameras are outside the mesh");
    require(std::isfinite(o.far) && o.far >= o.near, "--far has to be at least --near");
    require(std::isfinite(o.noise) && o.noise >= 0, "--noise can't be negative");
    require(o.holeDegrees >= 0 && o.holeDegrees < 180, "--hole has to be at least 0 and below 180");
}

DepthCamera cameraAt(const Vec3d &eye, const Vec3d &target, int width, int height, double focal)
{
    const Vec3d forward = (target - eye).normalized();
    const Vec3d up = std::abs(forward.z()) < 0.9 ? Vec3d(0, 0, 1) : Vec3d(0, 1, 0);
    const Vec3d right = forward.cross(up).normalized();
    const Vec3d down = forward.cross(right);
    DepthCamera camera;
    camera.width = width;
    camera.height = height;
    camera.fx = camera.fy = focal;
    camera.cx = 0.5 * (width - 1);
    camera.cy = 0.5 * (height - 1);
    for (int r = 0; r < 3; r++) {
        camera.cameraToWorld[3 * r] = right[r];
        camera.cameraToWorld[3 * r + 1] = down[r];
        camera.cameraToWorld[3 * r + 2] = forward[r];
        camera.centre[r] = eye[r];
    }
    return camera;
}

Vec3d centreOf(const DepthCamera &c) { return Vec3d(c.centre[0], c.centre[1], c.centre[2]); }

Vec3d rayOf(const DepthCamera &c, double u, double v)
{
    const double x = (u - c.cx) / c.fx, y = (v - c.cy) / c.fy;
    const auto &R = c.cameraToWorld;
    return Vec3d(R[0] * x + R[1] * y + R[2], R[3] * x + R[4] * y + R[5], R[6] * x + R[7] * y + R[8]);
}

Vec3d project(const DepthCamera &c, const Vec3d &p)
{
    const Vec3d d = p - centreOf(c);
    const auto &R = c.cameraToWorld;
    const double x = R[0] * d.x() + R[3] * d.y() + R[6] * d.z(), y = R[1] * d.x() + R[4] * d.y() + R[7] * d.z();
    const double z = R[2] * d.x() + R[5] * d.y() + R[8] * d.z();
    return Vec3d(x / z * c.fx + c.cx, y / z * c.fy + c.cy, z);
}

Raster rasterize(const DepthCamera &camera, const Points3 &vertices, const Triangles &triangles)
{
    const int w = camera.width, h = camera.height;
    Raster raster;
    raster.triangle.assign(static_cast<size_t>(w) * static_cast<size_t>(h), -1);
    raster.inverseDepth.assign(raster.triangle.size(), 0.0);
    std::vector<Vec3d> projected;
    projected.reserve(vertices.size());
    for (const Vec3 &p : vertices) projected.push_back(project(camera, p.cast<double>()));
    for (size_t t = 0; t < triangles.size(); t++) {
        const Vec3d &a = projected[triangles[t][0]], &b = projected[triangles[t][1]], &c = projected[triangles[t][2]];
        if (!(a.z() > 0 && b.z() > 0 && c.z() > 0)) continue;  // cameras are outside the mesh, so none are cut off
        const double area = (b.x() - a.x()) * (c.y() - a.y()) - (b.y() - a.y()) * (c.x() - a.x());
        if (area == 0) continue;
        const int x0 = std::max(0, static_cast<int>(std::ceil(std::min({a.x(), b.x(), c.x()}))));
        const int x1 = std::min(w - 1, static_cast<int>(std::floor(std::max({a.x(), b.x(), c.x()}))));
        const int y0 = std::max(0, static_cast<int>(std::ceil(std::min({a.y(), b.y(), c.y()}))));
        const int y1 = std::min(h - 1, static_cast<int>(std::floor(std::max({a.y(), b.y(), c.y()}))));
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                // How much of each corner to use. 1 / depth changes evenly across the image.
                const double wb = ((x - a.x()) * (c.y() - a.y()) - (y - a.y()) * (c.x() - a.x())) / area;
                const double wc = ((b.x() - a.x()) * (y - a.y()) - (b.y() - a.y()) * (x - a.x())) / area;
                const double wa = 1 - wb - wc;
                if (wa < 0 || wb < 0 || wc < 0) continue;
                const double inverse = wa / a.z() + wb / b.z() + wc / c.z();
                const size_t pixel = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                if (inverse > raster.inverseDepth[pixel]) {
                    raster.inverseDepth[pixel] = inverse;
                    raster.triangle[pixel] = static_cast<int>(t);
                }
            }
        }
    }
    return raster;
}

double insideHole(const Vec3d &p, const Vec3d &centre, double degrees)
{
    const Vec3d offset = p - centre;
    const double distance = offset.norm();
    if (!(distance > 0)) return 0;
    return (degrees * kPiD / 180 - std::acos(std::clamp(offset.z() / distance, -1.0, 1.0))) * distance;
}

SyntheticScene makeScene(const Points3 &vertices, const Triangles &triangles, const SyntheticOptions &options, const DrawView &draw)
{
    checkOptions(options);
    if (vertices.empty() || triangles.empty()) throw std::invalid_argument("The mesh is empty");
    SyntheticScene scene;
    Vec3d lo = vertices[0].cast<double>(), hi = lo;
    for (const Vec3 &p : vertices) {
        lo = lo.cwiseMin(p.cast<double>());
        hi = hi.cwiseMax(p.cast<double>());
    }
    scene.centre = 0.5 * (lo + hi);
    for (const Vec3 &p : vertices) scene.radius = std::max(scene.radius, (p.cast<double>() - scene.centre).norm());

    // The whole mesh fits in every view, even the nearest. They share a focal length, so farther views' pixels are
    // wider at the surface.
    const double halfAngle = std::asin(1 / options.near);
    const double focal = 0.5 * (std::min(options.width, options.height) - 1) / (1.05 * std::tan(halfAngle));
    for (int i = 0; i < options.views; i++) {
        // Spread evenly, around a Fibonacci sphere.
        const double z = 1 - (2 * i + 1.0) / options.views, angle = kPiD * (3 - std::sqrt(5.0)) * i, r = std::sqrt(1 - z * z);
        const Vec3d direction(r * std::cos(angle), r * std::sin(angle), z);
        const double t = (1 - direction.x()) / 2;
        const double distance = scene.radius * options.near * std::pow(options.far / options.near, t * t * t * t);
        scene.cameras.push_back(cameraAt(scene.centre + distance * direction, scene.centre, options.width, options.height, focal));
    }

    std::vector<Vec3d> normals;
    for (const auto &t : triangles) {
        const Vec3d a = vertices[t[0]].cast<double>(), b = vertices[t[1]].cast<double>(), c = vertices[t[2]].cast<double>();
        normals.push_back((b - a).cross(c - a));
    }
    scene.images.resize(scene.cameras.size());
    scene.exactDepths.resize(scene.cameras.size());
    const int w = options.width, h = options.height;
    const double holeCosine = std::cos(options.holeDegrees * kPiD / 180);
    const auto makeView = [&](int view, const Raster &raster) {
        const DepthCamera &camera = scene.cameras[view];
        const auto indexOf = [&](int x, int y) { return static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x); };
        std::vector<float> depth(raster.triangle.size(), 0.0f);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                const size_t i = indexOf(x, y);
                if (raster.triangle[i] < 0) continue;
                const double d = 1 / raster.inverseDepth[i];
                const Vec3d direction = (centreOf(camera) + d * rayOf(camera, x, y) - scene.centre).normalized();
                if (options.holeDegrees > 0 && direction.z() > holeCosine) continue;
                depth[i] = static_cast<float>(d);
            }
        }
        // Two pixels are on one surface if each one's exact plane predicts the other's depth.
        const auto predicts = [&](int ax, int ay, int bx, int by) {
            const int t = raster.triangle[indexOf(ax, ay)];
            const double da = 1 / raster.inverseDepth[indexOf(ax, ay)], db = 1 / raster.inverseDepth[indexOf(bx, by)];
            const Vec3d p = vertices[triangles[t][0]].cast<double>() - centreOf(camera);
            const double predicted = normals[t].dot(p) / normals[t].dot(rayOf(camera, bx, by));
            return predicted > 0 && std::abs(predicted - db) <= kDepthEdge * std::min(da, db) / camera.fx;
        };
        const auto joined = [&](int ax, int ay, int bx, int by) { return predicts(ax, ay, bx, by) && predicts(bx, by, ax, ay); };
        // As in OpenSplat, pixels on either side of a depth edge aren't good.
        std::vector<uint8_t> onEdge(depth.size(), 0);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int side = 0; side < 2; side++) {
                    const int bx = x + (side == 0), by = y + (side == 1);
                    if (bx >= w || by >= h || !(depth[indexOf(x, y)] > 0) || !(depth[indexOf(bx, by)] > 0) || joined(x, y, bx, by)) continue;
                    onEdge[indexOf(x, y)] = onEdge[indexOf(bx, by)] = 1;
                }
            }
        }
        for (size_t i = 0; i < depth.size(); i++) {
            if (onEdge[i]) depth[i] = 0;
        }

        tsdf::DepthImage &image = scene.images[view];
        image.cells.assign(static_cast<size_t>(w - 1) * static_cast<size_t>(h - 1), CellJoin::None);
        for (int y = 0; y + 1 < h; y++) {
            for (int x = 0; x + 1 < w; x++) {
                const std::array<std::array<int, 2>, 4> corner{{{x, y}, {x + 1, y}, {x + 1, y + 1}, {x, y + 1}}};
                int good = 0, missing = -1;
                for (int k = 0; k < 4; k++) {
                    if (depth[indexOf(corner[k][0], corner[k][1])] > 0) good++;
                    else missing = k;
                }
                const auto join = [&](int a, int b) { return joined(corner[a][0], corner[a][1], corner[b][0], corner[b][1]); };
                CellJoin &cell = image.cells[static_cast<size_t>(y) * static_cast<size_t>(w - 1) + static_cast<size_t>(x)];
                if (good == 4 && join(0, 1) && join(1, 2) && join(2, 3) && join(3, 0)) {
                    const bool first = join(0, 2), second = join(1, 3);
                    if (first && second) cell = CellJoin::Quad;
                    else if (first) cell = CellJoin::Diagonal02;
                    else if (second) cell = CellJoin::Diagonal13;
                } else if (good == 3) {
                    const int a = (missing + 1) % 4, b = (missing + 2) % 4, c = (missing + 3) % 4;
                    if (join(a, b) && join(b, c) && join(a, c)) cell = static_cast<CellJoin>(static_cast<int>(CellJoin::Without0) + missing);
                }
            }
        }
        scene.exactDepths[view] = depth;
        std::mt19937_64 rng(options.seed * 1000003 + static_cast<uint64_t>(view));
        for (float &d : depth) {
            if (!(d > 0) || options.noise == 0) continue;
            d = std::max(0.0f, static_cast<float>(d + options.noise * d / camera.fx * normalNoise(rng)));
        }
        image.depth = std::move(depth);
    };
    if (!draw) {
        SPRINGLS_OMP(omp parallel for schedule(dynamic, 1))
        for (int view = 0; view < options.views; view++) makeView(view, rasterize(scene.cameras[view], vertices, triangles));
        return scene;
    }
    // Draw a few views on this thread, then do the rest of their work in parallel. Only a few are in memory at once.
    constexpr int kBatch = 16;
    for (int first = 0; first < options.views; first += kBatch) {
        const int count = std::min(kBatch, options.views - first);
        std::vector<Raster> rasters;
        for (int i = 0; i < count; i++) rasters.push_back(draw(scene.cameras[first + i]));
        SPRINGLS_OMP(omp parallel for schedule(dynamic, 1))
        for (int i = 0; i < count; i++) makeView(first + i, rasters[i]);
    }
    return scene;
}
}  // namespace springls::tsdf_example
