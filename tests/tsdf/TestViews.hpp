#pragma once
// Cameras and exact depth maps for the TSDF tests.
#include <tsdf/DepthMap.hpp>

#include <cmath>
#include <functional>
#include <optional>

namespace tsdf_test
{
using springls::Vec3d;
using springls::tsdf::CellJoin;
using springls::tsdf::DepthCamera;
using springls::tsdf::DepthImage;

// A camera at `eye`, looking at `target`.
inline DepthCamera lookAt(const Vec3d &eye, const Vec3d &target, int width, int height, double focal)
{
    const Vec3d z = (target - eye).normalized();
    const Vec3d helper = std::abs(z.y()) < 0.9 ? Vec3d(0, 1, 0) : Vec3d(1, 0, 0);
    const Vec3d x = helper.cross(z).normalized();
    const Vec3d y = z.cross(x);
    DepthCamera camera;
    camera.width = width;
    camera.height = height;
    camera.fx = camera.fy = focal;
    camera.cx = 0.5 * (width - 1);
    camera.cy = 0.5 * (height - 1);
    for (int r = 0; r < 3; r++) {
        camera.cameraToWorld[3 * r] = x[r];
        camera.cameraToWorld[3 * r + 1] = y[r];
        camera.cameraToWorld[3 * r + 2] = z[r];
        camera.centre[r] = eye[r];
    }
    return camera;
}

// A pixel's ray in the world, with a length of 1 along the camera's axis. So points are centre + depth * ray.
inline Vec3d rayOf(const DepthCamera &c, double u, double v)
{
    const double x = (u - c.cx) / c.fx, y = (v - c.cy) / c.fy;
    return Vec3d(c.cameraToWorld[0] * x + c.cameraToWorld[1] * y + c.cameraToWorld[2], c.cameraToWorld[3] * x + c.cameraToWorld[4] * y + c.cameraToWorld[5],
                 c.cameraToWorld[6] * x + c.cameraToWorld[7] * y + c.cameraToWorld[8]);
}
inline Vec3d centreOf(const DepthCamera &c) { return Vec3d(c.centre[0], c.centre[1], c.centre[2]); }

// The depth where a ray hits a surface, or nothing.
using Surface = std::function<std::optional<double>(const Vec3d &origin, const Vec3d &ray)>;

inline Surface planeSurface(const Vec3d &point, const Vec3d &normal)
{
    return [=](const Vec3d &origin, const Vec3d &ray) -> std::optional<double> {
        const double t = (point - origin).dot(normal) / ray.dot(normal);
        if (!(t > 0) || !std::isfinite(t)) return std::nullopt;
        return t;
    };
}
inline Surface sphereSurface(const Vec3d &centre, double radius)
{
    return [=](const Vec3d &origin, const Vec3d &ray) -> std::optional<double> {
        const Vec3d o = origin - centre;
        const double a = ray.squaredNorm(), b = o.dot(ray), c = o.squaredNorm() - radius * radius;
        const double d = b * b - a * c;
        if (d < 0) return std::nullopt;
        const double t = (-b - std::sqrt(d)) / a;
        if (!(t > 0)) return std::nullopt;
        return t;
    };
}

// Every pixel's depth, with noise(x, y, depth) added if there is any. Cells are joined where all four corners are.
inline DepthImage renderDepth(const DepthCamera &camera, const Surface &surface, const std::function<double(int, int, double)> &noise = {})
{
    DepthImage image;
    const int w = camera.width, h = camera.height;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            const std::optional<double> depth = surface(centreOf(camera), rayOf(camera, x, y));
            image.depth.push_back(depth ? static_cast<float>(*depth + (noise ? noise(x, y, *depth) : 0.0)) : 0.0f);
        }
    }
    for (int y = 0; y + 1 < h; y++) {
        for (int x = 0; x + 1 < w; x++) {
            const size_t a = static_cast<size_t>(y * w + x), c = a + static_cast<size_t>(w);
            const bool all = image.depth[a] > 0 && image.depth[a + 1] > 0 && image.depth[c] > 0 && image.depth[c + 1] > 0;
            image.cells.push_back(all ? CellJoin::Quad : CellJoin::None);
        }
    }
    return image;
}
inline springls::tsdf::DepthMap renderMap(const DepthCamera &camera, const Surface &surface, const std::function<double(int, int, double)> &noise = {})
{
    return springls::tsdf::DepthMap(camera, renderDepth(camera, surface, noise));
}
}  // namespace tsdf_test
