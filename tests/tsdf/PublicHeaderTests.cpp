#include "../Check.hpp"

#include <tsdf/TsdfMesh.hpp>

#include <limits>
#include <stdexcept>

using springls::tsdf::checkSettings;
using springls::tsdf::Settings;

namespace
{
template <class Change>
bool rejects(Change &&change)
{
    Settings settings;
    change(settings);
    try {
        checkSettings(settings);
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}
}  // namespace

TEST(tsdf_settings_are_checked)
{
    CHECK(!rejects([](Settings &) {}));
    CHECK(!rejects([](Settings &s) { s.triangleArea = s.minTriangleArea = 3; }));
    CHECK(rejects([](Settings &s) { s.voxelPixels = 1.99; }));
    for (const double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        CHECK(rejects([&](Settings &s) { s.voxelPixels = bad; }));
        CHECK(rejects([&](Settings &s) { s.triangleArea = bad; }));
        CHECK(rejects([&](Settings &s) { s.minTriangleArea = bad; }));
    }
    CHECK(rejects([](Settings &s) { s.minTriangleArea = 0; }));
    CHECK(rejects([](Settings &s) { s.triangleArea = 0.5; }));
    CHECK(rejects([](Settings &s) { s.meshletLevels = 0; }));
    CHECK(rejects([](Settings &s) { s.minPieceTriangles = -1; }));
}
