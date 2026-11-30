#pragma once
// Chooses which meshlet regions to use, by triangle size. Each group has a value that never gets smaller at coarser
// levels. At a threshold T, a region is used if the group that made it has a value of at most T, and the one that
// would replace it has a larger one. That covers the surface exactly once, without cracks.
#include <tsdf/MeshletLevels.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace springls::tsdf
{
struct CutValues {
    std::vector<double> group;
    size_t lowered = 0;  // groups lowered so that failing regions aren't used
};

// groupSize is the median size of the triangles in each group's replacement, or 0 without any. A region that fails
// has too many triangles that are too small. It's never used if there's a level above it.
CutValues cutValues(const MeshletLevels &levels, const std::vector<double> &groupSize, const std::vector<uint8_t> &regionFails);

// The regions used at a threshold, in order.
std::vector<int> regionsAt(const MeshletLevels &levels, const CutValues &values, double threshold);

struct CutChoice {
    double threshold = 0;
    double size = 0;        // overall size of the chosen regions
    double wantedSize = 0;  // before raising the threshold to fit the limit
    std::vector<int> regions;
    size_t triangles = 0;
};

// Finds the threshold whose overall size is closest to the target, from up to 65. Then raises it if there are more
// than maxTriangles (0 = no limit). overallSize returns NaN if the regions don't have a size. Throws
// std::runtime_error if nothing has a size, or nothing fits.
CutChoice chooseCut(const MeshletLevels &levels, const CutValues &values, double target, size_t maxTriangles,
                    const std::function<double(const std::vector<int> &regions)> &overallSize);
}  // namespace springls::tsdf
