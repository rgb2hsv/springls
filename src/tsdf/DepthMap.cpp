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
constexpr int kEdgePixels = 4;
constexpr int kSlopePixels = 2;  // each way, so 5 x 5 pixels

constexpr int kCornerX[4] = {0, 1, 1, 0}, kCornerY[4] = {0, 0, 1, 1};

// How much of each corner to use at a position in a piece, in the piece's order. These add up to 1.
std::array<double, 4> sharesOf(const Piece &piece, double s, double t)
{
    if (piece.count == 4) return {(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t};
    const auto &c = piece.corners;
    const double x1 = kCornerX[c[1]] - kCornerX[c[0]], y1 = kCornerY[c[1]] - kCornerY[c[0]];
    const double x2 = kCornerX[c[2]] - kCornerX[c[0]], y2 = kCornerY[c[2]] - kCornerY[c[0]];
    const double x = s - kCornerX[c[0]], y = t - kCornerY[c[0]], det = x1 * y2 - x2 * y1;
    const double second = (x * y2 - x2 * y) / det, third = (x1 * y - x * y1) / det;
    return {1 - second - third, second, third, 0};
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

    for (float d : mImage.depth) {
        if (!(d > 0)) continue;
        mMinDepth = mMaxDepth > 0 ? std::min<double>(mMinDepth, d) : d;
        mMaxDepth = std::max<double>(mMaxDepth, d);
    }
    findEdges();
    findSlopes();
}

void DepthMap::findEdges()
{
    const DepthCamera &camera = mCamera;
    const size_t w = static_cast<size_t>(camera.width), h = static_cast<size_t>(camera.height);
    // Each pixel's distance to the nearest one without depth. Pixels outside the image don't have any.
    struct Offset {
        int x, y;
        float edge;
    };
    std::vector<Offset> offsets;  // nearest first
    for (int y = -kEdgePixels; y <= kEdgePixels; y++) {
        for (int x = -kEdgePixels; x <= kEdgePixels; x++) {
            const float distance = std::sqrt(static_cast<float>(x * x + y * y));
            if (distance < kEdgePixels) offsets.push_back({x, y, distance / kEdgePixels});
        }
    }
    std::stable_sort(offsets.begin(), offsets.end(), [](const Offset &a, const Offset &b) { return a.edge < b.edge; });
    mEdge.assign(w * h, 1.0f);
    SPRINGLS_OMP(omp parallel for schedule(static))
    for (int y = 0; y < camera.height; y++) {
        for (int x = 0; x < camera.width; x++) {
            for (const Offset &o : offsets) {
                const int px = x + o.x, py = y + o.y;
                const bool inside = px >= 0 && py >= 0 && px < camera.width && py < camera.height;
                if (inside && mImage.depth[static_cast<size_t>(py) * w + static_cast<size_t>(px)] > 0) continue;
                mEdge[static_cast<size_t>(y) * w + static_cast<size_t>(x)] = o.edge;
                break;
            }
        }
    }
}

void DepthMap::findSlopes()
{
    const int w = mCamera.width, h = mCamera.height;
    mSlope.assign(mImage.depth.size(), Vec2::Zero());
    // Which of its 8 neighbours each pixel shares a piece with. Bit (dy + 1) * 3 + dx + 1 is for (dx, dy).
    std::vector<uint16_t> joined(mImage.depth.size(), 0);
    std::array<Piece, 2> pieces;
    for (int y = 0; y + 1 < h; y++) {
        for (int x = 0; x + 1 < w; x++) {
            const int count = piecesOf(mImage.cells[static_cast<size_t>(y) * static_cast<size_t>(w - 1) + static_cast<size_t>(x)], pieces);
            for (int i = 0; i < count; i++) {
                const auto pixelOf = [&](int k) {
                    return static_cast<size_t>(y + kCornerY[pieces[i].corners[k]]) * static_cast<size_t>(w) + static_cast<size_t>(x + kCornerX[pieces[i].corners[k]]);
                };
                bool usable = true;
                for (int k = 0; k < pieces[i].count; k++) usable &= mImage.depth[pixelOf(k)] > 0;
                for (int k = 0; usable && k < pieces[i].count; k++) {
                    for (int l = 0; l < pieces[i].count; l++) {
                        const int a = pieces[i].corners[k], b = pieces[i].corners[l];
                        joined[pixelOf(k)] |= static_cast<uint16_t>(1 << ((kCornerY[b] - kCornerY[a] + 1) * 3 + kCornerX[b] - kCornerX[a] + 1));
                    }
                }
            }
        }
    }

    constexpr int kWide = 2 * kSlopePixels + 1;
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 8))
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            const size_t pixel = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
            if (joined[pixel] == 0) continue;
            // Every pixel in the window that joined pieces connect to this one.
            std::array<uint8_t, kWide * kWide> reached{}, queue{};
            size_t found = 1;
            queue[0] = kSlopePixels * kWide + kSlopePixels;
            reached[queue[0]] = 1;
            double sx = 0, sy = 0, sq = 0, sxx = 0, sxy = 0, syy = 0, sxq = 0, syq = 0;
            for (size_t i = 0; i < found; i++) {
                const int dx = queue[i] % kWide - kSlopePixels, dy = queue[i] / kWide - kSlopePixels;
                const size_t at = static_cast<size_t>(y + dy) * static_cast<size_t>(w) + static_cast<size_t>(x + dx);
                const double q = 1.0 / mImage.depth[at];
                sx += dx;
                sy += dy;
                sq += q;
                sxx += dx * dx;
                sxy += dx * dy;
                syy += dy * dy;
                sxq += dx * q;
                syq += dy * q;
                for (int bit = 0; bit < 9; bit++) {
                    if (!(joined[at] >> bit & 1)) continue;
                    const int nx = dx + bit % 3 - 1, ny = dy + bit / 3 - 1;
                    if (std::abs(nx) > kSlopePixels || std::abs(ny) > kSlopePixels) continue;
                    const uint8_t next = static_cast<uint8_t>((ny + kSlopePixels) * kWide + nx + kSlopePixels);
                    if (reached[next]) continue;
                    reached[next] = 1;
                    queue[found++] = next;
                }
            }
            // The closest plane to 1 / depth. Every piece has at least 3 pixels that aren't in a line.
            const double n = static_cast<double>(found);
            const double xx = sxx - sx * sx / n, xy = sxy - sx * sy / n, yy = syy - sy * sy / n, xq = sxq - sx * sq / n, yq = syq - sy * sq / n;
            const double det = xx * yy - xy * xy;
            mSlope[pixel] = Vec2d((xq * yy - yq * xy) / det, (yq * xx - xq * xy) / det).cast<float>();
        }
    }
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
                const Vec2d slope = mSlope[static_cast<size_t>(y + kCornerY[corner]) * w + static_cast<size_t>(x + kCornerX[corner])].cast<double>();
                const double a = slope.x() * c.fx, b = slope.y() * c.fy;
                const Vec3d normal(a, b, inverse[corner] - a * rx - b * ry);
                patch.cosine = std::min(patch.cosine, inverse[corner] / (normal.norm() * Vec3d(rx, ry, 1).norm()));
                patch.footprint = std::max(patch.footprint, depth[corner] / mFocal);
            }
            if (patch.cosine >= kMinCosine) visit(patch);
        }
    }
}

std::optional<DepthSample> DepthMap::sample(double u, double v) const
{
    const DepthCamera &c = mCamera;
    if (c.width < 2 || c.height < 2 || !(u >= 0 && v >= 0 && u <= c.width - 1 && v <= c.height - 1)) return std::nullopt;
    const int x = std::min(static_cast<int>(u), c.width - 2), y = std::min(static_cast<int>(v), c.height - 2);
    const double s = u - x, t = v - y;
    const size_t w = static_cast<size_t>(c.width);

    // The piece of the cell that the position is in.
    Piece piece;
    switch (mImage.cells[static_cast<size_t>(y) * (w - 1) + static_cast<size_t>(x)]) {
        case CellJoin::None: return std::nullopt;
        case CellJoin::Quad: piece = {4, {0, 1, 2, 3}}; break;
        case CellJoin::Diagonal02: piece = s >= t ? Piece{3, {0, 1, 2}} : Piece{3, {0, 2, 3}}; break;
        case CellJoin::Diagonal13: piece = s + t <= 1 ? Piece{3, {0, 1, 3}} : Piece{3, {1, 2, 3}}; break;
        case CellJoin::Without0:
            if (s + t >= 1) piece = {3, {1, 2, 3}};
            break;
        case CellJoin::Without1:
            if (s <= t) piece = {3, {0, 2, 3}};
            break;
        case CellJoin::Without2:
            if (s + t <= 1) piece = {3, {0, 1, 3}};
            break;
        case CellJoin::Without3:
            if (s >= t) piece = {3, {0, 1, 2}};
            break;
    }
    if (piece.count == 0) return std::nullopt;
    DepthSample sample;
    sample.edge = 1;
    const std::array<double, 4> shares = sharesOf(piece, s, t);
    double inverse = 0;  // 1 / depth, which changes evenly across a plane
    Vec2d slope = Vec2d::Zero();
    for (int k = 0; k < piece.count; k++) {
        const int corner = piece.corners[k];
        const size_t pixel = static_cast<size_t>(y + kCornerY[corner]) * w + static_cast<size_t>(x + kCornerX[corner]);
        if (!(mImage.depth[pixel] > 0)) return std::nullopt;
        inverse += shares[k] / mImage.depth[pixel];
        slope += shares[k] * mSlope[pixel].cast<double>();
        sample.edge = std::min<double>(sample.edge, mEdge[pixel]);
    }
    const double rx = (u - c.cx) / c.fx, ry = (v - c.cy) / c.fy;
    // As in forEachPatchInRow(), this points away from the camera.
    const double a = slope.x() * c.fx, b = slope.y() * c.fy;
    const Vec3d away = Vec3d(a, b, inverse - a * rx - b * ry);
    const double length = away.norm();
    sample.depth = 1 / inverse;
    sample.footprint = sample.depth / mFocal;
    sample.cosine = inverse / (length * Vec3d(rx, ry, 1).norm());
    if (!(sample.cosine >= kMinCosine)) return std::nullopt;
    const auto &R = c.cameraToWorld;
    const Vec3d n = -away / length;
    sample.normal =
        Vec3d(R[0] * n.x() + R[1] * n.y() + R[2] * n.z(), R[3] * n.x() + R[4] * n.y() + R[5] * n.z(), R[6] * n.x() + R[7] * n.y() + R[8] * n.z());
    return sample;
}
}  // namespace springls::tsdf
