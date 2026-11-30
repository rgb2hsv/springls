#include <tsdf/MeshletLevels.hpp>

#include <map>

namespace springls::tsdf
{
void linkMeshletRegions(const std::vector<int> &firstRegion, const std::vector<std::vector<int>> &parent,
                        const std::vector<std::vector<int>> &splitFrom, MeshletLevels &levels)
{
    levels.groups.clear();
    const int levelCount = static_cast<int>(firstRegion.size()) - 1;
    for (int k = 0; k + 1 < levelCount; k++) {
        std::map<int, MeshletGroup> byUnit;
        for (int node = 0; node < firstRegion[k + 1] - firstRegion[k]; node++) byUnit[parent[k][node]].from.push_back(firstRegion[k] + node);
        for (int node = 0; node < firstRegion[k + 2] - firstRegion[k + 1]; node++) {
            byUnit[splitFrom[k + 1][node]].to.push_back(firstRegion[k + 1] + node);
        }
        for (auto &[unit, group] : byUnit) {
            const int g = static_cast<int>(levels.groups.size());
            for (int r : group.from) levels.regions[r].replacedBy = g;
            for (int r : group.to) levels.regions[r].madeBy = g;
            levels.groups.push_back(std::move(group));
        }
    }
}
}  // namespace springls::tsdf
