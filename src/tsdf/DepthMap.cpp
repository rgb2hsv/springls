#include <tsdf/DepthMap.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace springls::tsdf
{
namespace
{
// The pieces of a cell that are on one surface, as corners.
struct Piece {
    int count = 0;
    std::array<int, 4> corners{};
};
int piecesOf(CellJoin join, std::array<Piece, 2> &pieces)
{
    switch (join) {
        case CellJoin::None: return 0;
        case CellJoin::Quad: pieces[0] = {4, {0, 1, 2, 3}}; return 1;
        case CellJoin::Diagonal02:
            pieces[0] = {3, {0, 1, 2}};
            pieces[1] = {3, {0, 2, 3}};
            return 2;
        case CellJoin::Diagonal13:
            pieces[0] = {3, {0, 1, 3}};
            pieces[1] = {3, {1, 2, 3}};
            return 2;
        case CellJoin::Without0: pieces[0] = {3, {1, 2, 3}}; return 1;
        case CellJoin::Without1: pieces[0] = {3, {0, 2, 3}}; return 1;
        case CellJoin::Without2: pieces[0] = {3, {0, 1, 3}}; return 1;
        case CellJoin::Without3: pieces[0] = {3, {0, 1, 2}}; return 1;
    }
    return 0;
}

// Each corner's position in its cell.
constexpr int kCornerX[4] = {0, 1, 1, 0}, kCornerY[4] = {0, 0, 1, 1};

// How 1 / depth changes across a piece, per pixel. It's the closest plane to a quad's corners.
Vec2d slopeOf(const Piece &piece, const std::array<double, 4> &inverse)
{
    if (piece.count == 4) return 0.5 * Vec2d(inverse[1] - inverse[0] + inverse[2] - inverse[3], inverse[3] - inverse[0] + inverse[2] - inverse[1]);
    const auto &c = piece.corners;
    const double x1 = kCornerX[c[1]] - kCornerX[c[0]], y1 = kCornerY[c[1]] - kCornerY[c[0]], q1 = inverse[c[1]] - inverse[c[0]];
    const double x2 = kCornerX[c[2]] - kCornerX[c[0]], y2 = kCornerY[c[2]] - kCornerY[c[0]], q2 = inverse[c[2]] - inverse[c[0]];
    const double det = x1 * y2 - x2 * y1;
    return Vec2d((q1 * y2 - q2 * y1) / det, (x1 * q2 - x2 * q1) / det);
}
}  // namespace

DepthMap::DepthMap(const DepthCamera &camera, DepthImage image) : mCamera(camera), mImage(std::move(image))
{
    const auto require = [](bool ok, const std::string &problem) {
        if (!ok) throw std::invalid_argument("Bad depth map: " + problem);
    };
    require(camera.width > 0 && camera.height > 0, "its size has to be above 0");
    require(camera.fx > 0 && camera.fy > 0 && std::isfinite(camera.fx) && std::isfinite(camera.fy), "its focal lengths have to be above 0");
    const size_t w = static_cast<size_t>(camera.width), h = static_cast<size_t>(camera.height);
    require(mImage.depth.size() == w * h, "it has " + std::to_string(mImage.depth.size()) + " depths instead of " + std::to_string(w * h));
    require(mImage.cells.size() == (w - 1) * (h - 1), "it has " + std::to_string(mImage.cells.size()) + " cells instead of " + std::to_string((w - 1) * (h - 1)));
    for (float d : mImage.depth) require(std::isfinite(d) && d >= 0, "its depths have to be finite and at least 0");
    for (double v : {camera.cx, camera.cy, camera.centre[0], camera.centre[1], camera.centre[2]}) require(std::isfinite(v), "its camera isn't finite");
    for (double v : camera.cameraToWorld) require(std::isfinite(v), "its camera isn't finite");
    mFocal = 0.5 * (camera.fx + camera.fy);
}

void DepthMap::forEachPatch(const std::function<void(const DepthPatch &)> &visit) const
{
    for (int y = 0; y + 1 < mCamera.height; y++) forEachPatchInRow(y, visit);
}

void DepthMap::forEachPatchInRow(int y, const std::function<void(const DepthPatch &)> &visit) const
{
    const DepthCamera &c = mCamera;
    const auto &R = c.cameraToWorld;
    const Vec3d centre(c.centre[0], c.centre[1], c.centre[2]);
    const size_t w = static_cast<size_t>(c.width);
    std::array<Piece, 2> pieces;
    for (int x = 0; x + 1 < c.width; x++) {
        const int count = piecesOf(mImage.cells[static_cast<size_t>(y) * (w - 1) + static_cast<size_t>(x)], pieces);
        if (count == 0) continue;
        std::array<double, 4> depth, inverse;
        for (int k = 0; k < 4; k++) {
            depth[k] = mImage.depth[static_cast<size_t>(y + kCornerY[k]) * w + static_cast<size_t>(x + kCornerX[k])];
            inverse[k] = depth[k] > 0 ? 1 / depth[k] : 0;
        }
        for (int i = 0; i < count; i++) {
            const Piece &piece = pieces[i];
            DepthPatch patch;
            patch.corners = piece.count;
            patch.cosine = 1;
            const Vec2d slope = slopeOf(piece, inverse);
            for (int k = 0; k < piece.count; k++) {
                const int corner = piece.corners[k];
                if (!(depth[corner] > 0)) {
                    patch.cosine = 0;
                    break;
                }
                const double rx = (x + kCornerX[corner] - c.cx) / c.fx, ry = (y + kCornerY[corner] - c.cy) / c.fy;
                const Vec3d p = Vec3d(rx, ry, 1) * depth[corner];
                patch.world[k] = centre + Vec3d(R[0] * p.x() + R[1] * p.y() + R[2] * p.z(), R[3] * p.x() + R[4] * p.y() + R[5] * p.z(),
                                                R[6] * p.x() + R[7] * p.y() + R[8] * p.z());
                // If 1 / depth is a x + b y + c along each ray (x, y, 1), the surface is the plane with normal (a, b, c).
                const double a = slope.x() * c.fx, b = slope.y() * c.fy;
                const Vec3d normal(a, b, inverse[corner] - a * rx - b * ry);
                patch.cosine = std::min(patch.cosine, inverse[corner] / (normal.norm() * Vec3d(rx, ry, 1).norm()));
                patch.footprint = std::max(patch.footprint, depth[corner] / mFocal);
            }
            if (patch.cosine >= kMinCosine) visit(patch);
        }
    }
}
}  // namespace springls::tsdf
