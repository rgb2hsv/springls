#include "../Check.hpp"
#include "TestMeshes.hpp"

#include <tsdf/MeshletLevels.hpp>

#include <set>
#include <stdexcept>
#include <string>

using namespace springls;
using namespace springls::tsdf;
using namespace tsdf_test;

namespace
{
// Runs the builder. A failure fails the test, with the reason.
MeshletLevels build(const TriMesh &mesh, int levels = 4)
{
    try {
        return buildMeshletLevels(mesh, levels);
    } catch (const std::exception &e) {
        std::printf("buildMeshletLevels: %s\n", e.what());
        CHECK(false);
        return {};
    }
}

void checkOpenEdges(const TriMesh &input, const MeshletLevels &levels)
{
    const auto edges = openEdges(input);
    CHECK(!edges.empty());
    CHECK(levels.meshes.size() >= 3);
    for (size_t k = 0; k < levels.meshes.size(); k++) {
        CHECK(openEdges(levels.meshes[k]) == edges);
        if (k > 0) CHECK(levels.meshes[k].triangles.size() < levels.meshes[k - 1].triangles.size());
    }
}

void checkGroups(const MeshletLevels &levels)
{
    const int top = static_cast<int>(levels.meshes.size()) - 1;
    std::vector<std::vector<int>> used;
    for (const TriMesh &mesh : levels.meshes) used.emplace_back(mesh.triangles.size(), 0);
    for (size_t r = 0; r < levels.regions.size(); r++) {
        const MeshletRegion &region = levels.regions[r];
        for (uint32_t t : region.triangles) used[region.level][t]++;
        CHECK((region.madeBy == kNoGroup) == (region.level == 0));
        CHECK((region.replacedBy == kNoGroup) == (region.level == top));
        const auto contains = [&](const std::vector<int> &list) { return std::count(list.begin(), list.end(), static_cast<int>(r)) == 1; };
        if (region.madeBy != kNoGroup) CHECK(contains(levels.groups[region.madeBy].to));
        if (region.replacedBy != kNoGroup) CHECK(contains(levels.groups[region.replacedBy].from));
    }
    for (const auto &level : used) CHECK(std::all_of(level.begin(), level.end(), [](int n) { return n == 1; }));
    int last = 0;
    for (size_t g = 0; g < levels.groups.size(); g++) {
        const MeshletGroup &group = levels.groups[g];
        CHECK(!group.from.empty() && (group.to.size() == 1 || group.to.size() == 2));
        if (group.from.empty() || group.to.empty()) continue;
        const int level = levels.regions[group.from[0]].level;
        CHECK(level >= last);
        last = level;
        for (int r : group.from) CHECK(levels.regions[r].level == level && levels.regions[r].replacedBy == static_cast<int>(g));
        for (int r : group.to) CHECK(levels.regions[r].level == level + 1 && levels.regions[r].madeBy == static_cast<int>(g));
    }
}
}  // namespace

TEST(open_meshlets_keep_open_edges)
{
    // With a hole.
    const TriMesh hole = grid(100, 100, 1.0f, bumps, [](int x, int y) { return (x - 50) * (x - 50) + (y - 45) * (y - 45) > 150; });
    checkOpenEdges(hole, build(hole));
    // In three pieces.
    TriMesh pieces = grid(58, 58, 1.0f, bumps);
    append(pieces, grid(58, 58, 1.0f, bumps, {}, Vec3(80, 0, 0)));
    append(pieces, grid(58, 58, 1.0f, bumps, {}, Vec3(0, 0, 40)));
    checkOpenEdges(pieces, build(pieces));
}

TEST(open_meshlets_groups_are_complete)
{
    const MeshletLevels levels = build(grid(100, 100, 1.0f, bumps));
    CHECK(levels.meshes.size() >= 3 && !levels.regions.empty() && !levels.groups.empty());
    checkGroups(levels);

    // By hand: level 1's unit 0 was split into nodes 0 and 2, which have different parents.
    MeshletLevels linked;
    linked.meshes.resize(3);
    const std::vector<int> first{0, 3, 6, 8};
    for (int r = 0; r < 8; r++) {
        MeshletRegion region;
        region.level = r < 3 ? 0 : r < 6 ? 1 : 2;
        linked.regions.push_back(region);
    }
    linkMeshletRegions(first, {{0, 0, 1}, {0, 1, 1}}, {{0, 1, 2}, {0, 1, 0}, {0, 1}}, linked);
    checkGroups(linked);
    CHECK(linked.groups.size() == 4);
    if (linked.groups.size() == 4) {
        CHECK(linked.groups[0].from == (std::vector<int>{0, 1}) && linked.groups[0].to == (std::vector<int>{3, 5}));
        CHECK(linked.groups[1].from == (std::vector<int>{2}) && linked.groups[1].to == (std::vector<int>{4}));
        CHECK(linked.groups[2].from == (std::vector<int>{3}) && linked.groups[2].to == (std::vector<int>{6}));
        CHECK(linked.groups[3].from == (std::vector<int>{4, 5}) && linked.groups[3].to == (std::vector<int>{7}));
        CHECK(linked.regions[3].madeBy == linked.regions[5].madeBy && linked.regions[3].replacedBy != linked.regions[5].replacedBy);
    }
}

TEST(open_meshlets_keep_repaired_copies_apart)
{
    TriMesh mesh = damagedGrid(256, 200, 50);
    CHECK(mesh.triangles.size() > 129000);
    CHECK(countEdges(mesh, [](int n) { return n == 4; }) == 50);
    CHECK(!hasSingleFans(mesh));
    const size_t originals = mesh.vertexes.size();
    const std::vector<Vec3> before = mesh.vertexes;
    const RepairReport report = repairMesh(mesh, 0);
    CHECK(report.verticesCopied >= 250 && hasSingleFans(mesh));
    CHECK(mesh.vertexes.size() == originals + report.verticesCopied);

    // buildMeshletLevels() checks for cracks between every pair of levels.
    const MeshletLevels levels = build(mesh);
    checkOpenEdges(mesh, levels);
    if (!levels.meshes.empty()) checkGroups(levels);
    // Some copies are on borders between regions, where the builder finds vertices by their positions.
    std::set<std::array<float, 3>> moved, onBorder;
    for (size_t v = 0; v < mesh.vertexes.size(); v++) {
        const Vec3 &p = mesh.vertexes[v];
        if (v >= originals || p != before[v]) moved.insert({p.x(), p.y(), p.z()});
    }
    if (!levels.meshes.empty()) {
        std::vector<int> regionOf(levels.meshes[0].vertexes.size(), -1);
        for (size_t r = 0; r < levels.regions.size() && levels.regions[r].level == 0; r++) {
            for (uint32_t t : levels.regions[r].triangles) {
                for (uint32_t v : levels.meshes[0].triangles[t]) {
                    const Vec3 &p = levels.meshes[0].vertexes[v];
                    if (regionOf[v] >= 0 && regionOf[v] != static_cast<int>(r) && moved.count({p.x(), p.y(), p.z()})) onBorder.insert({p.x(), p.y(), p.z()});
                    regionOf[v] = static_cast<int>(r);
                }
            }
        }
    }
    CHECK(moved.size() >= 450 && onBorder.size() >= 20);
    for (const TriMesh &level : levels.meshes) {
        std::set<std::array<float, 3>> positions;
        size_t repeated = 0;
        std::vector<uint8_t> used(level.vertexes.size(), 0);
        for (const auto &t : level.triangles) {
            for (uint32_t v : t) used[v] = 1;
        }
        for (size_t v = 0; v < level.vertexes.size(); v++) {
            const Vec3 &p = level.vertexes[v];
            if (used[v]) repeated += !positions.insert({p.x(), p.y(), p.z()}).second;
        }
        CHECK(repeated == 0);
    }
}

TEST(open_meshlets_report_failure)
{
    std::string message;
    try {
        buildMeshletLevels(TriMesh(), 4);
    } catch (const std::runtime_error &e) {
        message = e.what();
    }
    CHECK(message.find("no triangles") != std::string::npos);
}
