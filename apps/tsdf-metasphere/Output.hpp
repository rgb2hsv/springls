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
// top row is from the nearest camera's position, and the bottom row is from the farthest's. Each fills its panel.
void writeComparisonPng(const std::filesystem::path &file, const Points3 &vertices, const Triangles &triangles, const SyntheticScene &scene,
                        const tsdf::Result &result, int panelSize = 900);
}  // namespace springls::tsdf_example
