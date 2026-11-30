#pragma once
// The example's images and meshes. These functions throw std::runtime_error if they can't write a file.
#include <tsdf-metasphere/SyntheticDepth.hpp>

#include <filesystem>

namespace springls::tsdf_example
{
using Colour = std::array<uint8_t, 3>;

// A colour for each voxel width or meshlet level.
Colour widthColour(double h);
Colour levelColour(int level);

// Nearer is brighter. Pixels without depth are black.
void writeDepthPng(const std::filesystem::path &file, const tsdf::DepthCamera &camera, const std::vector<float> &depth);
void writeColouredPly(const std::filesystem::path &file, const std::vector<tsdf::Triangle> &triangles, const std::vector<Colour> &colours);
// The input, the TSDF mesh coloured by voxel width, and the meshlet mesh coloured by level, with their edges. The
// first two rows are from the nearest and farthest cameras' positions. If part of the surface was removed, a third looks
// into the opening, and the input doesn't have that part either. Each row fills its panels. Triangles that face away
// are red, so the inside is too, where the opening shows it.
void writeComparisonPng(const std::filesystem::path &file, const Points3 &vertices, const Triangles &triangles, const SyntheticScene &scene,
                        const tsdf::Result &result, double holeDegrees, int panelSize = 900);
}  // namespace springls::tsdf_example
