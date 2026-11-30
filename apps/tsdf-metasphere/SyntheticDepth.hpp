#pragma once
// Makes depth maps of a closed mesh, or half of it by default, seen from cameras all around it.
#include <core/Common3D.hpp>
#include <tsdf/TsdfMesh.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace springls::tsdf_example
{
using Triangles = std::vector<std::array<uint32_t, 3>>;

struct SyntheticOptions {
    int views = 96, width = 320, height = 240;
    double near = 2.2, far = 6;  // distances on the +x and -x sides, compared with the mesh's radius
    double noise = 0.5;          // standard deviation of the depth errors, in footprints
    // Removes depth this far around +z, as seen from the centre. 90 removes the +z half, so the surface is open. 0
    // keeps it all.
    double holeDegrees = 90;
    uint64_t seed = 42;
};
// Throws std::invalid_argument if an option is out of range.
void checkOptions(const SyntheticOptions &options);

struct SyntheticScene {
    Vec3d centre = Vec3d::Zero();  // of the mesh's bounding box
    double radius = 0;             // to the farthest vertex
    std::vector<tsdf::DepthCamera> cameras;
    std::vector<tsdf::DepthImage> images;
    // Without noise. These are 0 wherever the images were, before the noise was added.
    std::vector<std::vector<float>> exactDepths;
};
// How far inside the removed part a point is, along the surface. It's negative outside it.
double insideHole(const Vec3d &p, const Vec3d &centre, double degrees);
SyntheticScene makeScene(const Points3 &vertices, const Triangles &triangles, const SyntheticOptions &options);

// A camera that looks from `eye` to `target`.
tsdf::DepthCamera cameraAt(const Vec3d &eye, const Vec3d &target, int width, int height, double focal);
Vec3d centreOf(const tsdf::DepthCamera &camera);
// A pixel's ray, with a length of 1 along the camera's axis.
Vec3d rayOf(const tsdf::DepthCamera &camera, double u, double v);
// A point's position in pixels, then its depth along the camera's axis.
Vec3d project(const tsdf::DepthCamera &camera, const Vec3d &p);

// The nearest triangle at each pixel's centre, or -1, and its 1 / depth.
struct Raster {
    std::vector<int> triangle;
    std::vector<double> inverseDepth;
};
Raster rasterize(const tsdf::DepthCamera &camera, const Points3 &vertices, const Triangles &triangles);
}  // namespace springls::tsdf_example
