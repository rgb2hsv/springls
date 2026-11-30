#include <tsdf/MeshletCut.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace springls::tsdf
{
CutValues cutValues(const MeshletLevels &levels, const std::vector<double> &groupSize, const std::vector<uint8_t> &regionFails)
{
    CutValues values;
    values.group = groupSize;
    const auto madeByValue = [&](int region) {
        const int g = levels.regions[region].madeBy;
        return g == kNoGroup ? 0.0 : values.group[g];
    };
    // Lower levels come first, so the values below each group are already final.
    for (size_t g = 0; g < levels.groups.size(); g++) {
        for (int r : levels.groups[g].from) values.group[g] = std::max(values.group[g], madeByValue(r));
    }

    // If a region fails, lower the group that replaces it to the value of the group that made it. No threshold can
    // then use the region. Lowering a group also lowers the groups below it, which can affect more failing regions.
    const std::vector<double> before = values.group;
    std::vector<int> queue;
    const auto lower = [&](int g, double most) {
        if (values.group[g] <= most) return;
        values.group[g] = most;
        queue.push_back(g);
    };
    const auto checkRegion = [&](int r) {
        if (regionFails[r] && levels.regions[r].replacedBy != kNoGroup) lower(levels.regions[r].replacedBy, madeByValue(r));
    };
    for (size_t r = 0; r < levels.regions.size(); r++) checkRegion(static_cast<int>(r));
    while (!queue.empty()) {
        const int g = queue.back();
        queue.pop_back();
        for (int r : levels.groups[g].from) {
            if (levels.regions[r].madeBy != kNoGroup) lower(levels.regions[r].madeBy, values.group[g]);
        }
        for (int r : levels.groups[g].to) checkRegion(r);
    }
    for (size_t g = 0; g < before.size(); g++) values.lowered += values.group[g] < before[g];
    return values;
}

std::vector<int> regionsAt(const MeshletLevels &levels, const CutValues &values, double threshold)
{
    std::vector<int> regions;
    for (size_t r = 0; r < levels.regions.size(); r++) {
        const MeshletRegion &region = levels.regions[r];
        const double madeBy = region.madeBy == kNoGroup ? 0.0 : values.group[region.madeBy];
        const double replacedBy = region.replacedBy == kNoGroup ? std::numeric_limits<double>::infinity() : values.group[region.replacedBy];
        if (madeBy <= threshold && threshold < replacedBy) regions.push_back(static_cast<int>(r));
    }
    return regions;
}

CutChoice chooseCut(const MeshletLevels &levels, const CutValues &values, double target, size_t maxTriangles,
                    const std::function<double(const std::vector<int> &regions)> &overallSize)
{
    std::vector<double> sorted = values.group;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    constexpr size_t kMost = 64;
    std::vector<double> thresholds{0.0};
    const size_t count = std::min(sorted.size(), kMost);
    for (size_t i = 0; i < count; i++) thresholds.push_back(sorted[count == 1 ? 0 : i * (sorted.size() - 1) / (count - 1)]);
    std::sort(thresholds.begin(), thresholds.end());
    thresholds.erase(std::unique(thresholds.begin(), thresholds.end()), thresholds.end());

    const auto cutAt = [&](double threshold) {
        CutChoice cut;
        cut.threshold = threshold;
        cut.regions = regionsAt(levels, values, threshold);
        for (int r : cut.regions) cut.triangles += levels.regions[r].triangles.size();
        return cut;
    };
    CutChoice best;
    size_t bestIndex = thresholds.size();
    for (size_t i = 0; i < thresholds.size(); i++) {
        CutChoice cut = cutAt(thresholds[i]);
        cut.size = overallSize(cut.regions);
        if (std::isnan(cut.size)) continue;
        // The overall size doesn't always go up with the threshold, so try them all. Ties keep the lowest.
        if (bestIndex == thresholds.size() || std::abs(cut.size - target) < std::abs(best.size - target)) {
            best = std::move(cut);
            bestIndex = i;
        }
    }
    if (bestIndex == thresholds.size()) throw std::runtime_error("No view sees any triangles, so their sizes can't be chosen");
    const double wantedSize = best.size;
    if (maxTriangles > 0) {
        for (size_t i = bestIndex + 1; best.triangles > maxTriangles && i < thresholds.size(); i++) best = cutAt(thresholds[i]);
        if (best.triangles > maxTriangles) {
            throw std::runtime_error("Even the coarsest meshlets have " + std::to_string(best.triangles) + " triangles, over the limit of " +
                                     std::to_string(maxTriangles) + ". Use a larger voxel width in pixels.");
        }
        if (best.threshold != thresholds[bestIndex]) best.size = overallSize(best.regions);
    }
    best.wantedSize = wantedSize;
    return best;
}

CutChoice chooseCutWithMinimum(const MeshletLevels &levels, const std::vector<double> &groupSize, const std::vector<size_t> &regionSmall,
                               double maxSmallShare, double target, size_t maxTriangles,
                               const std::function<double(const std::vector<int> &regions)> &overallSize, size_t &lowered)
{
    std::vector<uint8_t> fails(levels.regions.size(), 0);
    double sizeWithoutMinimum = 0;
    for (size_t pass = 0;; pass++) {
        const CutValues values = cutValues(levels, groupSize, fails);
        lowered = values.lowered;
        CutChoice cut = chooseCut(levels, values, target, maxTriangles, overallSize);
        if (pass == 0) sizeWithoutMinimum = cut.wantedSize;
        cut.sizeWithoutMinimum = sizeWithoutMinimum;
        cut.minimumPasses = pass;

        // How many more small triangles there are than allowed, in the mesh and in each region.
        const auto excessOf = [&](size_t small, size_t triangles) { return static_cast<double>(small) - maxSmallShare * static_cast<double>(triangles); };
        size_t small = 0;
        std::vector<std::pair<double, int>> worst;
        for (int r : cut.regions) {
            small += regionSmall[r];
            const double excess = excessOf(regionSmall[r], levels.regions[r].triangles.size());
            if (excess > 0 && levels.regions[r].replacedBy != kNoGroup) worst.emplace_back(-excess, r);
        }
        double total = excessOf(small, cut.triangles);
        // Nothing's over the limit, or only regions at the top are. The tolerance is for rounding.
        if (total <= 1e-9 * static_cast<double>(cut.triangles) || worst.empty()) return cut;
        // Make enough of the worst regions coarser to make up the difference. Their replacements and neighbours
        // change too, so check again. Each time, at least one more region can't be used, so this finishes.
        std::sort(worst.begin(), worst.end());
        for (size_t i = 0; i < worst.size() && total > 0; i++) {
            total += worst[i].first;
            fails[worst[i].second] = 1;
        }
    }
}
}  // namespace springls::tsdf
