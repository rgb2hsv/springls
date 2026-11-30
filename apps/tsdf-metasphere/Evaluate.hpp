#pragma once
// Compares a reconstruction with the mesh its depth maps came from. It measures everything itself, from the scene's
// exact depths and the two meshes, instead of using the TSDF code.
#include <tsdf-metasphere/SyntheticDepth.hpp>

#include <string>
#include <vector>

namespace springls::tsdf_example
{
struct Limit {
    std::string name;
    double value = 0, limit = 0;
    bool atLeast = false;  // otherwise it's at most
    bool passed = false;
};

// `result` needs its tsdfTriangles.
std::vector<Limit> evaluate(const Points3 &vertices, const Triangles &triangles, const SyntheticScene &scene, const tsdf::Result &result,
                            const SyntheticOptions &options);

// Other measurements for the report, by name.
std::vector<std::pair<std::string, double>> measureDetails(const Points3 &vertices, const Triangles &triangles, const tsdf::Result &result);
}  // namespace springls::tsdf_example
