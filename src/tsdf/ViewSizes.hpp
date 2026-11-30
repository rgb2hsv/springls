#pragma once
// Which views see each triangle, and what depends on that: sizes, small pieces and colours. buildTsdfMesh() uses
// these, and they're separate so they can be tested.
#include <tsdf/DepthMap.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace springls::tsdf
{
// Finds the nearest of a fixed set of points. Ties go to the lowest index.
class NearestPoint
{
public:
    explicit NearestPoint(std::vector<Vec3d> points);
    // -1 if there are no points.
    int find(const Vec3d &p) const;

private:
    std::vector<Vec3d> mPoints;
    std::vector<int> mOrder;     // a balanced tree: the middle of each range is its node
    std::vector<uint8_t> mAxis;  // the axis each node divides its range along
    void build(int first, int last);
    void search(int first, int last, const Vec3d &p, int &best, double &bestDistance) const;
};

using LoadMap = std::function<DepthMap(size_t view)>;

// The points that one view sees, in order, with a pixel's width at each one.
struct Sightings {
    std::vector<uint32_t> points;
    std::vector<float> footprints;
};

// Whether a view sees a point: it's between good pixels, in front of the camera, and within 2 h of the interpolated
// depth. If it does, this also gives the point's position in pixels, and its depth and sample.
struct Sight {
    double u = 0, v = 0, depth = 0;
    DepthSample sample;
};
bool sees(const DepthMap &map, const Vec3d &point, double h, Sight &sight);

std::vector<Sightings> findSightings(const std::vector<Vec3d> &points, const std::vector<double> &h, size_t views, const LoadMap &load);

// Each point's median footprint (the lower one if there's an even number) and its largest.
struct Footprints {
    std::vector<float> typical, farthest;
    std::vector<uint8_t> seen;
};
// Points that no view sees use the nearest one that a view does. Throws std::runtime_error if none are seen.
Footprints findFootprints(const std::vector<Vec3d> &points, const std::vector<Sightings> &sightings);

// The lower median, or NaN if there aren't any values. This reorders them.
double lowerMedian(std::vector<double> &values);

using Corners = std::array<std::array<float, 3>, 3>;

// Which triangles to keep: those in pieces that have at least one triangle that isn't small. Pieces are connected by
// edges, including where one longer edge lies along several shorter ones, as meshlet levels can meet like that.
std::vector<uint8_t> keepLargePieces(const std::vector<Corners> &triangles, const std::vector<uint8_t> &small, size_t &piecesRemoved);

// Each triangle's colour, from the views that see its centre and that it faces. Triangles that aren't in any use the
// nearest one that is, or grey.
std::vector<std::array<float, 3>> findColours(const std::vector<Corners> &triangles, const std::vector<double> &h, size_t views, const LoadMap &load,
                                              const LoadColour &colour);
}  // namespace springls::tsdf
