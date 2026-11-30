#include "../Check.hpp"

#include <tsdf/MeshletCut.hpp>

#include <algorithm>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>

using namespace springls::tsdf;

namespace
{
// Regions with the given number of triangles each, at the given levels.
MeshletLevels regionsOf(const std::vector<std::pair<int, int>> &levelAndTriangles)
{
    MeshletLevels levels;
    for (const auto &[level, triangles] : levelAndTriangles) {
        MeshletRegion region;
        region.level = level;
        region.triangles.resize(static_cast<size_t>(triangles));
        levels.regions.push_back(region);
    }
    return levels;
}

void addGroup(MeshletLevels &levels, std::vector<int> from, std::vector<int> to)
{
    const int g = static_cast<int>(levels.groups.size());
    for (int r : from) levels.regions[r].replacedBy = g;
    for (int r : to) levels.regions[r].madeBy = g;
    levels.groups.push_back({std::move(from), std::move(to)});
}

// One region at each level, with halving triangle counts. Group k replaces region k.
MeshletLevels chain(int levelCount, int triangles)
{
    std::vector<std::pair<int, int>> regions;
    for (int k = 0; k < levelCount; k++) regions.push_back({k, triangles >> k});
    MeshletLevels levels = regionsOf(regions);
    for (int k = 0; k + 1 < levelCount; k++) addGroup(levels, {k}, {k + 1});
    return levels;
}

// Regions 0 and 1 are replaced by A (2), and regions 3 and 4 by B (5). A and B are replaced by 6.
MeshletLevels neighbours()
{
    MeshletLevels levels = regionsOf({{0, 10}, {0, 10}, {1, 8}, {0, 10}, {0, 10}, {1, 8}, {2, 6}});
    addGroup(levels, {0, 1}, {2});
    addGroup(levels, {3, 4}, {5});
    addGroup(levels, {2, 5}, {6});
    return levels;
}

std::vector<double> thresholds(const CutValues &values)
{
    std::vector<double> all{0};
    for (double v : values.group) {
        all.push_back(v);
        all.push_back(v + 0.25);
        all.push_back(std::max(0.0, v - 0.25));
    }
    return all;
}

bool contains(const std::vector<int> &list, int r) { return std::find(list.begin(), list.end(), r) != list.end(); }
}  // namespace

TEST(cut_values_never_get_smaller)
{
    const CutValues values = cutValues(chain(3, 100), {9, 4}, {0, 0, 0});
    CHECK(values.group == (std::vector<double>{9, 9}) && values.lowered == 0);
    CHECK(cutValues(chain(3, 100), {4, 9}, {0, 0, 0}).group == (std::vector<double>{4, 9}));
    const MeshletLevels levels = chain(3, 100);
    const CutValues rising = cutValues(levels, {4, 9}, {0, 0, 0});
    CHECK(regionsAt(levels, rising, 0) == std::vector<int>{0});
    CHECK(regionsAt(levels, rising, 4) == std::vector<int>{1});
    CHECK(regionsAt(levels, rising, 8.9) == std::vector<int>{1});
    CHECK(regionsAt(levels, rising, 9) == std::vector<int>{2});
}

TEST(cut_covers_every_base_region_once)
{
    size_t differentParents = 0, mixed = 0, badPaths = 0, badGroups = 0, usedFailures = 0, emptyCuts = 0;
    for (uint32_t seed = 0; seed < 200; seed++) {
        std::mt19937 rng(seed);
        const auto random = [&](int n) { return static_cast<int>(rng() % static_cast<uint32_t>(n)); };
        // Each level's units are made from 1 to 4 regions of the level below, and some are split in two.
        MeshletLevels levels;
        std::vector<int> below;
        for (int i = 0; i < 40; i++) {
            below.push_back(static_cast<int>(levels.regions.size()));
            levels.regions.emplace_back();
        }
        for (int k = 1; k <= 4; k++) {
            // Halves can end up in different groups.
            std::shuffle(below.begin(), below.end(), rng);
            std::vector<int> next;
            for (size_t i = 0; i < below.size();) {
                const size_t count = std::min<size_t>(below.size() - i, static_cast<size_t>(1 + random(4)));
                std::vector<int> from(below.begin() + static_cast<std::ptrdiff_t>(i), below.begin() + static_cast<std::ptrdiff_t>(i + count)), to;
                i += count;
                for (int half = 0; half < (random(3) == 0 ? 2 : 1); half++) {
                    to.push_back(static_cast<int>(levels.regions.size()));
                    next.push_back(to.back());
                    MeshletRegion region;
                    region.level = k;
                    levels.regions.push_back(region);
                }
                addGroup(levels, from, to);
            }
            below = next;
        }
        for (const MeshletGroup &g : levels.groups) {
            differentParents += g.to.size() == 2 && levels.regions[g.to[0]].replacedBy != levels.regions[g.to[1]].replacedBy;
        }
        std::vector<double> sizes;
        for (size_t g = 0; g < levels.groups.size(); g++) sizes.push_back(random(20));
        std::vector<uint8_t> fails;
        for (size_t r = 0; r < levels.regions.size(); r++) fails.push_back(random(5) == 0);

        const CutValues values = cutValues(levels, sizes, fails);
        CHECK(values.group.size() == levels.groups.size());
        if (values.group.size() != levels.groups.size()) return;
        for (double T : thresholds(values)) {
            const std::vector<int> cut = regionsAt(levels, values, T);
            emptyCuts += cut.empty();
            CHECK(std::is_sorted(cut.begin(), cut.end()));
            std::set<int> depths;
            for (int r : cut) {
                depths.insert(levels.regions[r].level);
                usedFailures += fails[r] && levels.regions[r].replacedBy != kNoGroup;
            }
            mixed += depths.size() > 1;
            // Every path from a base region to the top crosses the cut exactly once.
            const std::function<void(int, int)> walk = [&](int r, int crossed) {
                crossed += contains(cut, r);
                const int g = levels.regions[r].replacedBy;
                if (g == kNoGroup) {
                    badPaths += crossed != 1;
                    return;
                }
                for (int up : levels.groups[g].to) walk(up, crossed);
            };
            for (int r = 0; r < 40; r++) walk(r, 0);
            // A group's regions change level together. If one region in `to` is used, none in `from` is.
            for (size_t g = 0; g < levels.groups.size(); g++) {
                const bool replaced = values.group[g] <= T;
                for (int r : levels.groups[g].from) badGroups += replaced && contains(cut, r);
                for (int r : levels.groups[g].to) badGroups += !replaced && contains(cut, r);
            }
        }
    }
    CHECK(badPaths == 0 && badGroups == 0 && usedFailures == 0 && emptyCuts == 0);
    CHECK(differentParents > 100 && mixed > 100);  // the cases this is meant to test
}

TEST(cut_minimum_beats_larger_neighbour)
{
    const MeshletLevels levels = neighbours();
    const std::vector<double> sizes{5, 9, 12};
    CHECK(cutValues(levels, sizes, std::vector<uint8_t>(7, 0)).group == sizes);
    std::vector<uint8_t> fails(7, 0);
    fails[2] = 1;
    const CutValues values = cutValues(levels, sizes, fails);
    CHECK(values.group == (std::vector<double>{5, 5, 5}) && values.lowered == 2);
    for (double T : thresholds(values)) CHECK(!contains(regionsAt(levels, values, T), 2));
    CHECK(regionsAt(levels, values, 4.9) == (std::vector<int>{0, 1, 3, 4}));
    CHECK(regionsAt(levels, values, 5) == std::vector<int>{6});
}

TEST(cut_minimum_handles_failed_base_and_top)
{
    const MeshletLevels levels = neighbours();
    std::vector<uint8_t> fails(7, 0);
    fails[0] = fails[6] = 1;
    const CutValues values = cutValues(levels, {5, 9, 12}, fails);
    CHECK(values.group == (std::vector<double>{0, 9, 12}) && values.lowered == 1);
    CHECK(regionsAt(levels, values, 0) == (std::vector<int>{2, 3, 4}));
    CHECK(regionsAt(levels, values, 100) == std::vector<int>{6});
}

TEST(cut_minimum_is_order_independent)
{
    // Failing at region 5 lowers A's group to 4, which then affects region 2 as it fails too.
    const MeshletLevels levels = neighbours();
    std::vector<uint8_t> fails(7, 0);
    fails[2] = fails[5] = 1;
    CHECK(cutValues(levels, {9, 4, 12}, fails).group == (std::vector<double>{4, 4, 4}));
    CHECK(cutValues(levels, {4, 9, 12}, fails).group == (std::vector<double>{4, 4, 4}));

    // The same hierarchy with everything numbered backwards within each level gives the same values.
    MeshletLevels reversed = regionsOf({{0, 10}, {0, 10}, {1, 8}, {0, 10}, {0, 10}, {1, 8}, {2, 6}});
    addGroup(reversed, {4, 3}, {5});
    addGroup(reversed, {1, 0}, {2});
    addGroup(reversed, {5, 2}, {6});
    for (const std::vector<int> &failing : {std::vector<int>{2}, {5}, {0, 5}, {2, 4}, {0, 2, 5}}) {
        std::vector<uint8_t> f(7, 0);
        for (int r : failing) f[r] = 1;
        const CutValues a = cutValues(levels, {7, 3, 12}, f), b = cutValues(reversed, {3, 7, 12}, f);
        CHECK(a.group.size() == 3 && b.group.size() == 3);
        if (a.group.size() != 3 || b.group.size() != 3) return;
        CHECK(a.group[0] == b.group[1] && a.group[1] == b.group[0] && a.group[2] == b.group[2] && a.lowered == b.lowered);
    }
}

TEST(cut_choice_allows_sizes_to_go_down)
{
    const MeshletLevels levels = chain(4, 800);
    const CutValues values = cutValues(levels, {1, 2, 3}, {0, 0, 0, 0});
    const auto sizes = [](std::vector<double> size) { return [size](const std::vector<int> &r) { return r.empty() ? -1.0 : size[static_cast<size_t>(r[0])]; }; };
    CutChoice choice = chooseCut(levels, values, 12, 0, sizes({4, 13, 8, 12}));
    CHECK(choice.regions == std::vector<int>{3} && choice.size == 12 && choice.wantedSize == 12 && choice.triangles == 100);
    choice = chooseCut(levels, values, 12, 0, sizes({4, 13, 8, 11}));  // a tie
    CHECK(choice.regions == std::vector<int>{1} && choice.threshold == 1 && choice.size == 13);
    choice = chooseCut(levels, values, 12, 0, sizes({std::numeric_limits<double>::quiet_NaN(), 30, 20, 25}));
    CHECK(choice.regions == std::vector<int>{2});

    // With more than 64 values, it tries 64 of them, including the first and last, and T = 0.
    const int count = 200;
    std::vector<std::pair<int, int>> regions;
    for (int k = 0; k < count; k++) regions.push_back({k, 1});
    MeshletLevels longChain = regionsOf(regions);
    std::vector<double> groupSizes;
    for (int k = 0; k + 1 < count; k++) {
        addGroup(longChain, {k}, {k + 1});
        groupSizes.push_back(k + 1);
    }
    std::set<int> tried;
    chooseCut(longChain, cutValues(longChain, groupSizes, std::vector<uint8_t>(count, 0)), 5, 0, [&](const std::vector<int> &r) {
        tried.insert(r.empty() ? -1 : r[0]);
        return 5.0;
    });
    CHECK(tried.size() == 65 && tried.count(0) && tried.count(1) && tried.count(count - 1));
}

TEST(cut_choice_fits_limit)
{
    const MeshletLevels levels = chain(4, 800);  // 800, 400, 200 and 100 triangles
    const CutValues values = cutValues(levels, {1, 2, 3}, {0, 0, 0, 0});
    const auto size = [](const std::vector<int> &r) { return r.empty() ? -1.0 : 10.0 * (r[0] + 1); };
    CutChoice choice = chooseCut(levels, values, 20, 400, size);
    CHECK(choice.triangles == 400 && choice.size == 20 && choice.wantedSize == 20);
    choice = chooseCut(levels, values, 20, 399, size);
    CHECK(choice.triangles == 200 && choice.size == 30 && choice.wantedSize == 20 && choice.regions == std::vector<int>{2});

    std::string message;
    try {
        chooseCut(levels, values, 20, 99, size);
    } catch (const std::runtime_error &e) {
        message = e.what();
    }
    CHECK(message.find("voxel") != std::string::npos);
    bool threw = false;
    try {
        chooseCut(levels, values, 20, 0, [](const std::vector<int> &) { return std::numeric_limits<double>::quiet_NaN(); });
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);
}

TEST(cut_minimum_applies_to_whole_mesh)
{
    // Two separate pairs of 1,000-triangle regions, A (0, 1) and B (3, 4). Each pair is replaced by one region of 400
    // (2 and 5), then they're both replaced by region 6. Sizes go up by level, and the target is for the base.
    MeshletLevels levels = regionsOf({{0, 1000}, {0, 1000}, {1, 400}, {0, 1000}, {0, 1000}, {1, 400}, {2, 200}});
    addGroup(levels, {0, 1}, {2});
    addGroup(levels, {3, 4}, {5});
    addGroup(levels, {2, 5}, {6});
    const std::vector<double> sizes{5, 6, 12};
    const auto size = [&](const std::vector<int> &regions) {
        double triangles = 0;
        for (int r : regions) triangles += static_cast<double>(levels.regions[r].triangles.size());
        return 12000 / triangles;  // 3 for the whole base
    };
    size_t lowered = 99;
    // 30 of region 0's are small. That's 3% of it, but only 0.75% of the mesh, so nothing changes.
    CutChoice cut = chooseCutWithMinimum(levels, sizes, {30, 0, 0, 0, 0, 0, 0}, 0.01, 3, 0, size, lowered);
    CHECK(cut.regions == (std::vector<int>{0, 1, 3, 4}) && lowered == 0);
    CHECK(cut.minimumPasses == 0 && cut.sizeWithoutMinimum == 3 && cut.size == 3);
    // Exactly 1% is allowed.
    cut = chooseCutWithMinimum(levels, sizes, {30, 0, 0, 10, 0, 0, 0}, 0.01, 3, 0, size, lowered);
    CHECK(cut.regions == (std::vector<int>{0, 1, 3, 4}) && lowered == 0);
    // Over it, only the worst region's group changes. B has some small ones too, but keeps its level.
    cut = chooseCutWithMinimum(levels, sizes, {60, 0, 0, 15, 0, 0, 0}, 0.01, 3, 0, size, lowered);
    CHECK(cut.regions == (std::vector<int>{2, 3, 4}) && lowered == 1);
    CHECK(cut.minimumPasses == 1 && cut.sizeWithoutMinimum == 3 && cut.size == 5);
    // If that still isn't enough, more change.
    cut = chooseCutWithMinimum(levels, sizes, {60, 0, 0, 50, 0, 0, 0}, 0.01, 3, 0, size, lowered);
    CHECK(cut.regions == (std::vector<int>{2, 5}) && lowered == 2);
    cut = chooseCutWithMinimum(levels, sizes, {60, 0, 30, 0, 0, 0, 0}, 0.01, 3, 0, size, lowered);
    CHECK(cut.regions == std::vector<int>{6});
    CHECK(cut.minimumPasses == 2 && cut.sizeWithoutMinimum == 3 && cut.size == 60 && cut.wantedSize == 60);
    // It stops if the top level has too many as well.
    cut = chooseCutWithMinimum(levels, sizes, {60, 0, 30, 0, 0, 0, 50}, 0.01, 3, 0, size, lowered);
    CHECK(cut.regions == std::vector<int>{6});
    // The triangle limit still applies.
    cut = chooseCutWithMinimum(levels, sizes, std::vector<size_t>(7, 0), 0.01, 3, 1000, size, lowered);
    CHECK(cut.triangles <= 1000 && cut.wantedSize == 3);
}
