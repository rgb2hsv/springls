// Iso-surface coverage: which parts of an iso-surface a mesh leaves exposed.
#include "Check.hpp"

#include <springl/IsoCoverage3D.hpp>

#include <cmath>

using namespace springls;

namespace
{
// A flat iso-surface of nx by ny unit quads on z = 0, facing +z.
SurfaceMesh3D FlatIso(int nx, int ny)
{
    SurfaceMesh3D iso;
    iso.type = ElementType::Quad;
    for (int j = 0; j <= ny; j++) {
        for (int i = 0; i <= nx; i++) iso.vertexes.push_back(Vec3(static_cast<float>(i), static_cast<float>(j), 0));
    }
    const auto at = [&](int i, int j) { return static_cast<uint32_t>(j * (nx + 1) + i); };
    for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
            for (uint32_t v : {at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)}) iso.indexes.push_back(v);
        }
    }
    iso.updateVertexNormals();
    return iso;
}
const auto kEvery = [](uint32_t) { return true; };
}  // namespace

TEST(IsoCoverageMeasuresExposedArea)
{
    const IsoCoverage3D coverage(FlatIso(4, 4), 0.25f, 1.0f);
    CHECK_NEAR(coverage.area(), 16.0, 1e-4);
    CHECK_NEAR(coverage.fraction(coverage.all()), 1.0, 1e-5);
    CHECK(coverage.exposed({}, {}, kEvery, coverage.all()).size() == coverage.samples().size());
    // The surface covers itself, along its edges too.
    const SurfaceMesh3D iso = FlatIso(4, 4);
    CHECK(coverage.exposed(iso.vertexes, coverage.triangles(), kEvery, coverage.all()).empty());
    // Without two quads that do not touch, two spots of two triangles each are exposed: 2 / 16 of the area.
    const auto without = [](uint32_t t) { return t / 2 != 0 && t / 2 != 10; };
    const std::vector<uint32_t> exposed = coverage.exposed(iso.vertexes, coverage.triangles(), without, coverage.all());
    CHECK_NEAR(coverage.fraction(exposed), 0.125, 1e-5);
    const auto spots = coverage.spots(exposed);
    CHECK(spots.size() == 2 && spots[0].size() == 2 && spots[1].size() == 2);
}

TEST(IsoCoverageRefinesNearEdges)
{
    // Two halves of the surface with a slit 0.04 wide between them at x = 2.5: it falls between samples 0.25 apart, and
    // is found once the triangles near the slit's edges are sampled more closely. Far from it the samples stay.
    IsoCoverage3D coverage(FlatIso(5, 4), 0.25f, 1.0f);
    const Points3 X = {Vec3(0, 0, 0),     Vec3(2.48f, 0, 0), Vec3(2.48f, 4, 0), Vec3(0, 4, 0),
                       Vec3(2.52f, 0, 0), Vec3(5, 0, 0),     Vec3(5, 4, 0),     Vec3(2.52f, 4, 0)};
    const std::vector<std::array<uint32_t, 3>> T = {{0, 1, 2}, {0, 2, 3}, {4, 5, 6}, {4, 6, 7}};
    CHECK(coverage.exposed(X, T, kEvery, coverage.all()).empty());
    const size_t before = coverage.samplesOf({0}).size();
    const std::vector<uint32_t> close = coverage.near(X, {{1, 2}, {7, 4}}, 0.25f);
    CHECK(close.size() == 8);  // the four quads of the column 2 <= x <= 3
    coverage.refine(close, 0.02f);
    CHECK(coverage.samplesOf({0}).size() == before);
    CHECK_NEAR(coverage.area(), 20.0, 1e-4);
    CHECK_NEAR(coverage.fraction(coverage.exposed(X, T, kEvery, coverage.all())), 0.04 / 5.0, 2e-3);
}

TEST(IsoCoverageNeedsANearbyTriangleFacingTheSameWay)
{
    const IsoCoverage3D coverage(FlatIso(1, 1), 0.25f, 1.0f);
    const auto exposedUnder = [&](float z, bool flipped) {
        const Points3 X = {Vec3(-5, -5, z), Vec3(5, -5, z), Vec3(0, 10, z)};
        const std::vector<std::array<uint32_t, 3>> T = {flipped ? std::array<uint32_t, 3>{0, 2, 1} : std::array<uint32_t, 3>{0, 1, 2}};
        return coverage.fraction(coverage.exposed(X, T, kEvery, coverage.all()));
    };
    for (float z : {-0.9f, 0.0f, 0.9f}) CHECK_NEAR(exposedUnder(z, false), 0.0, 1e-6);  // above or below
    for (float z : {-1.1f, 1.1f}) CHECK_NEAR(exposedUnder(z, false), 1.0, 1e-6);        // out of reach
    CHECK_NEAR(exposedUnder(0.3f, true), 1.0, 1e-6);                                     // the other side of a thin sheet
}
