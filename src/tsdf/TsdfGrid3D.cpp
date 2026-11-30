#include <tsdf/TsdfGrid3D.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace springls::tsdf
{
namespace
{
bool isInside(float distance) { return distance < 0.0f; }
int nodeIndex(int i, int j, int k) { return (k * TsdfGrid3D::kBlockNodes + j) * TsdfGrid3D::kBlockNodes + i; }
}  // namespace

size_t TsdfGrid3D::KeyHash::operator()(const Key &key) const
{
    uint64_t hash = static_cast<uint64_t>(key.exponent) * 0x9E3779B97F4A7C15ull;
    for (int64_t i : key.index) {
        hash ^= static_cast<uint64_t>(i) + 0x9E3779B97F4A7C15ull + (hash << 6) + (hash >> 2);
        hash *= 0xBF58476D1CE4E5B9ull;
        hash ^= hash >> 31;
    }
    return static_cast<size_t>(hash);
}

TsdfGrid3D::Key TsdfGrid3D::ancestor(const Key &key, int exponent)
{
    Key result{exponent, key.index};
    for (int64_t &i : result.index) i >>= exponent - key.exponent;  // rounds down, including below 0
    return result;
}

TsdfGrid3D::TsdfGrid3D(double voxelPixels) : mVoxelPixels(voxelPixels) {}

void TsdfGrid3D::mark(const DepthMap &map)
{
    const int rows = map.camera().height - 1;
    SPRINGLS_OMP(omp parallel)
    {
        KeySet marks;
        std::map<int, size_t> patches;
        SPRINGLS_OMP(omp for schedule(dynamic, 8))
        for (int y = 0; y < rows; y++) {
            map.forEachPatchInRow(y, [&](const DepthPatch &patch) {
                const double least = mVoxelPixels * patch.footprint;
                int exponent = static_cast<int>(std::ceil(std::log2(least)));
                while (std::ldexp(1.0, exponent) < least) exponent++;  // in case of rounding
                patches[exponent]++;

                const double h = std::ldexp(1.0, exponent);
                Vec3d lo = patch.world[0], hi = patch.world[0];
                for (int k = 1; k < patch.corners; k++) {
                    lo = lo.cwiseMin(patch.world[k]);
                    hi = hi.cwiseMax(patch.world[k]);
                }
                // Every block that touches the box.
                std::array<int64_t, 3> first, last;
                for (int a = 0; a < 3; a++) {
                    first[a] = static_cast<int64_t>(std::ceil((lo[a] - kFront * h) / (kBlockCells * h))) - 1;
                    last[a] = static_cast<int64_t>(std::floor((hi[a] + kFront * h) / (kBlockCells * h)));
                }
                for (int64_t k = first[2]; k <= last[2]; k++) {
                    for (int64_t j = first[1]; j <= last[1]; j++) {
                        for (int64_t i = first[0]; i <= last[0]; i++) marks.insert(Key{exponent, {i, j, k}});
                    }
                }
            });
        }
        SPRINGLS_OMP(omp critical)
        {
            mMarks.insert(marks.begin(), marks.end());
            for (const auto &[exponent, count] : patches) mPatchesByExponent[exponent] += count;
        }
    }
}

void TsdfGrid3D::finishLayout()
{
    if (mMarks.empty()) throw std::runtime_error("None of the depth maps have any surface that can be used");
    mCoarsest = mPatchesByExponent.rbegin()->first;
    mFinest = std::max(mPatchesByExponent.begin()->first, mCoarsest - kMaxDepth);
    for (const auto &[exponent, count] : mPatchesByExponent) mRaised += exponent < mFinest ? count : 0;

    KeySet leaves;
    for (const Key &key : mMarks) leaves.insert(key.exponent < mFinest ? ancestor(key, mFinest) : key);
    mMarks = KeySet();

    std::vector<Key> sorted;
    // Removes blocks that are inside coarser ones.
    const auto removeCovered = [&] {
        sorted.assign(leaves.begin(), leaves.end());
        std::vector<uint8_t> covered(sorted.size(), 0);
        const int64_t count = static_cast<int64_t>(sorted.size());
        SPRINGLS_OMP(omp parallel for if (count >= kParallelMinLightItems))
        for (int64_t n = 0; n < count; n++) {
            for (int e = sorted[n].exponent + 1; e <= mCoarsest && !covered[n]; e++) covered[n] = leaves.contains(ancestor(sorted[n], e));
        }
        for (int64_t n = 0; n < count; n++) {
            if (!covered[n]) continue;
            leaves.erase(sorted[n]);
            mReplaced++;
        }
        sorted.assign(leaves.begin(), leaves.end());
    };
    removeCovered();

    // The finer marks already cover at least 4 of their own cells around the surface, so coarser blocks that replace
    // them do too. That's every block with a cell that touches the surface, which is all the mesher needs. Adding
    // neighbours around replaced blocks to widen the band would make those replace finer blocks too, and spread
    // coarse blocks over the whole connected surface.
    //
    // If a block touches one more than a level coarser, replace it with its ancestor one level finer than that one.
    // This can affect other blocks, so repeat it. Blocks only get coarser, so the result doesn't depend on the order.
    while (true) {
        const int64_t count = static_cast<int64_t>(sorted.size());
        std::vector<int> wanted(sorted.size());
        SPRINGLS_OMP(omp parallel for schedule(static) if (count >= kParallelMinHeavyItems))
        for (int64_t n = 0; n < count; n++) {
            const Key &key = sorted[n];
            wanted[n] = key.exponent;
            for (int d = 0; d < 27; d++) {
                const Key next{key.exponent, {key.index[0] + d % 3 - 1, key.index[1] + d / 3 % 3 - 1, key.index[2] + d / 9 - 1}};
                for (int e = mCoarsest; e > wanted[n] + 1; e--) {
                    if (!leaves.contains(ancestor(next, e))) continue;
                    wanted[n] = e - 1;
                    break;
                }
            }
        }
        bool changed = false;
        for (int64_t n = 0; n < count; n++) {
            if (wanted[n] == sorted[n].exponent) continue;
            leaves.insert(ancestor(sorted[n], wanted[n]));
            changed = true;
        }
        if (!changed) break;
        removeCovered();
    }

    std::sort(sorted.begin(), sorted.end());
    setBlocks(std::move(sorted));
}

void TsdfGrid3D::setBlocks(std::vector<Key> sortedKeys)
{
    mBlocks.clear();
    mIndex.clear();
    for (const Key &key : sortedKeys) {
        mIndex.emplace(key, static_cast<uint32_t>(mBlocks.size()));
        Block block;
        block.key = key;
        block.h = std::ldexp(1.0, key.exponent);
        mBlocks.push_back(std::move(block));
    }
    mFinest = sortedKeys.front().exponent;
    mCoarsest = sortedKeys.back().exponent;
}

void TsdfGrid3D::integrate(const DepthMap &map)
{
    if (!(map.maxDepth() > 0)) return;
    const DepthCamera &c = map.camera();
    const auto &R = c.cameraToWorld;
    const Vec3d centre(c.centre[0], c.centre[1], c.centre[2]);
    const Vec3d right(R[0], R[3], R[6]), down(R[1], R[4], R[7]), forward(R[2], R[5], R[8]);
    // The sides of the view, facing inwards.
    const double left = -c.cx / c.fx, rightmost = (c.width - 1 - c.cx) / c.fx, top = -c.cy / c.fy, bottom = (c.height - 1 - c.cy) / c.fy;
    const std::array<Vec3d, 4> sides{Vec3d(1, 0, -left).normalized(), Vec3d(-1, 0, rightmost).normalized(), Vec3d(0, 1, -top).normalized(),
                                     Vec3d(0, -1, bottom).normalized()};
    const int64_t count = static_cast<int64_t>(mBlocks.size());
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 16))
    for (int64_t n = 0; n < count; n++) {
        Block &block = mBlocks[n];
        const double h = block.h, radius = 0.5 * std::sqrt(3.0) * kBlockCells * h;
        const Vec3d offset = block.origin() + Vec3d::Constant(0.5 * kBlockCells * h) - centre;
        const Vec3d middle(right.dot(offset), down.dot(offset), forward.dot(offset));
        // Skip blocks that are outside the view, or whose corners are all outside the band. The band can be longer
        // along the rays, as they can be at up to 80 degrees to the surface.
        if (middle.z() + radius <= 0 || middle.z() + radius < map.minDepth() - kFront * h / kMinCosine ||
            middle.z() - radius > map.maxDepth() + kBack * h / kMinCosine)
            continue;
        bool outside = false;
        for (const Vec3d &side : sides) outside |= side.dot(middle) < -radius;
        if (outside) continue;

        for (int k = 0; k < kBlockNodes; k++) {
            for (int j = 0; j < kBlockNodes; j++) {
                for (int i = 0; i < kBlockNodes; i++) {
                    const Vec3d p = block.origin() + h * Vec3d(i, j, k) - centre;
                    const double z = forward.dot(p);
                    if (!(z > 0)) continue;
                    const double x = right.dot(p) / z, y = down.dot(p) / z;
                    const std::optional<DepthSample> sample = map.sample(x * c.fx + c.cx, y * c.fy + c.cy);
                    if (!sample) continue;
                    // The distance along the ray, then perpendicular to the surface.
                    const double distance = (sample->depth - z) * Vec3d(x, y, 1).norm() * sample->cosine;
                    if (distance > kFront * h || distance < -kBack * h) continue;
                    // The distance is to the closest point on the surface, so that has to be measured too. From an
                    // angle, the ray to a corner past the surface's edge can still hit the surface, which would
                    // add false surface there.
                    const Vec3d closest = p - distance * sample->normal;
                    const double closestZ = forward.dot(closest);
                    if (!(closestZ > 0) || !map.sample(right.dot(closest) / closestZ * c.fx + c.cx, down.dot(closest) / closestZ * c.fy + c.cy)) continue;
                    const double rear = std::min(1.0, kBack + distance / h);  // from 1 at -2 h to 0 at -3 h
                    // Don't reduce this for views with small pixels compared with h. They're the most accurate, and
                    // in coarse blocks that only they see, the total would be too small and leave holes.
                    const double weight = sample->cosine * sample->edge * rear;
                    if (!(static_cast<float>(weight) > 0)) continue;

                    if (block.weight.empty()) {
                        block.distance.assign(kNodeCount, 0.0f);
                        block.weight.assign(kNodeCount, 0.0f);
                        block.facing.assign(kNodeCount, Vec3::Zero());
                    }
                    const size_t node = static_cast<size_t>((k * kBlockNodes + j) * kBlockNodes + i);
                    const double before = block.weight[node];
                    block.distance[node] = static_cast<float>((before * block.distance[node] + weight * distance) / (before + weight));
                    block.weight[node] = static_cast<float>(before + weight);
                    // On thin objects, the nearer side's normals count more, so both sides are kept.
                    block.facing[node] += (weight * (1 - std::abs(distance) / (kFront * h)) * sample->normal).cast<float>();
                }
            }
        }
    }
}

size_t TsdfGrid3D::updatedBlocks() const
{
    size_t count = 0;
    for (const Block &block : mBlocks) count += !block.weight.empty();
    return count;
}

int TsdfGrid3D::blockAt(const Position &cell, int first, int last) const
{
    for (int e = std::max(first, mFinest); e <= std::min(last, mCoarsest); e++) {
        Key key{e, {}};
        for (int a = 0; a < 3; a++) key.index[a] = cell[a] >> (e - mFinest + 3);  // blocks are 2^3 cells wide
        const auto found = mIndex.find(key);
        if (found != mIndex.end()) return static_cast<int>(found->second);
    }
    return -1;
}

TsdfGrid3D::Position TsdfGrid3D::positionOf(const Block &block, int i, int j, int k) const
{
    const int64_t size = int64_t{1} << (block.key.exponent - mFinest);
    return {(block.key.index[0] * kBlockCells + i) * size, (block.key.index[1] * kBlockCells + j) * size, (block.key.index[2] * kBlockCells + k) * size};
}

int TsdfGrid3D::nodeAt(const Block &block, const Position &position) const
{
    const int64_t size = int64_t{1} << (block.key.exponent - mFinest);
    const Position origin = positionOf(block, 0, 0, 0);
    int node[3];
    for (int a = 0; a < 3; a++) {
        const int64_t offset = position[a] - origin[a];
        if (offset < 0 || offset > kBlockCells * size || offset % size != 0) return -1;
        node[a] = static_cast<int>(offset / size);
    }
    return nodeIndex(node[0], node[1], node[2]);
}

void TsdfGrid3D::synchronize(bool alwaysUseFinest)
{
    const int64_t count = static_cast<int64_t>(mBlocks.size());
    const auto isValid = [](const Block &block, int n) {
        return block.weight[n] >= kMinWeight && block.distance[n] > -kBack * block.h && block.distance[n] < kFront * block.h;
    };
    // Each block's values for the corners on its sides, in this order.
    std::vector<std::array<int, 3>> border;
    for (int k = 0; k < kBlockNodes; k++) {
        for (int j = 0; j < kBlockNodes; j++) {
            for (int i = 0; i < kBlockNodes; i++) {
                if (i % kBlockCells == 0 || j % kBlockCells == 0 || k % kBlockCells == 0) border.push_back({i, j, k});
            }
        }
    }
    // The blocks around a corner, other than finer ones that don't have one there, with no repeats.
    const auto forEachAround = [&](const Position &position, int first, int last, const auto &visit) {
        std::array<int, 8> seen{};
        int seenCount = 0;
        for (int octant = 0; octant < 8; octant++) {
            const Position cell{position[0] - (octant & 1), position[1] - (octant >> 1 & 1), position[2] - (octant >> 2 & 1)};
            const int b = blockAt(cell, first, last);
            if (b < 0 || mBlocks[b].weight.empty() || std::find(seen.begin(), seen.begin() + seenCount, b) != seen.begin() + seenCount) continue;
            seen[seenCount++] = b;
            visit(b);
        }
    };

    // 1. Choose each shared corner's finest valid value. Blocks are in order, from finest to coarsest, so on the same
    // level it's the first block's. Only read the values here, so the order of the blocks doesn't matter.
    struct Value {
        float distance, weight;
        Vec3 facing;
    };
    const auto facingAt = [](const Block &block, int node) { return block.facing.empty() ? Vec3(Vec3::Zero()) : block.facing[node]; };
    std::vector<std::vector<Value>> shared(mBlocks.size());
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 16))
    for (int64_t b = 0; b < count; b++) {
        const Block &block = mBlocks[b];
        if (block.weight.empty()) continue;
        shared[b].resize(border.size());
        for (size_t n = 0; n < border.size(); n++) {
            const Position position = positionOf(block, border[n][0], border[n][1], border[n][2]);
            int best = std::numeric_limits<int>::max(), bestNode = -1;
            forEachAround(position, block.key.exponent - 1, block.key.exponent + 1, [&](int other) {
                const int node = nodeAt(mBlocks[other], position);
                if (node < 0 || other > best || (!alwaysUseFinest && !isValid(mBlocks[other], node))) return;
                best = other;
                bestNode = node;
            });
            shared[b][n] = {0, 0, Vec3::Zero()};
            if (bestNode >= 0 && isValid(mBlocks[best], bestNode)) {
                shared[b][n] = {mBlocks[best].distance[bestNode], mBlocks[best].weight[bestNode], facingAt(mBlocks[best], bestNode)};
            }
        }
    }
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 16))
    for (int64_t b = 0; b < count; b++) {
        Block &block = mBlocks[b];
        if (block.weight.empty()) continue;
        for (int n = 0; n < kNodeCount; n++) {
            if (!isValid(block, n)) block.weight[n] = 0;
        }
        for (size_t n = 0; n < border.size(); n++) {
            const int node = nodeIndex(border[n][0], border[n][1], border[n][2]);
            block.distance[node] = shared[b][n].distance;
            block.weight[node] = shared[b][n].weight;
            if (!block.facing.empty()) block.facing[node] = shared[b][n].facing;
        }
    }
    shared.clear();

    // 2. Interpolate the corners that only the finer blocks have, where they meet coarser ones. Go from coarse to fine,
    // as those can use corners that were interpolated themselves.
    for (int64_t last = count; last > 0;) {
        int64_t first = last;
        while (first > 0 && mBlocks[first - 1].key.exponent == mBlocks[last - 1].key.exponent) first--;
        const int exponent = mBlocks[first].key.exponent;
        SPRINGLS_OMP(omp parallel for schedule(dynamic, 16))
        for (int64_t b = first; b < last; b++) {
            Block &block = mBlocks[b];
            if (block.weight.empty()) continue;
            const int64_t size = int64_t{1} << (exponent - mFinest);
            for (const auto &[i, j, k] : border) {
                const Position position = positionOf(block, i, j, k);
                int coarser = -1;
                bool isExtra = false;
                for (int octant = 0; octant < 8; octant++) {
                    const int other = blockAt({position[0] - (octant & 1), position[1] - (octant >> 1 & 1), position[2] - (octant >> 2 & 1)}, exponent + 1, exponent + 1);
                    if (other < 0 || nodeAt(mBlocks[other], position) >= 0) continue;
                    isExtra = true;
                    if (!mBlocks[other].weight.empty() && (coarser < 0 || other < coarser)) coarser = other;
                }
                if (!isExtra) continue;
                // The 2 or 4 coarser corners around it.
                double distance = 0, weight = 0;
                Vec3 facing = Vec3::Zero();
                int found = 0, wanted = 1;
                for (int a = 0; a < 3; a++) wanted *= position[a] % (2 * size) != 0 ? 2 : 1;
                for (int n = 0; n < 8 && coarser >= 0; n++) {
                    Position at = position;
                    bool used = true;
                    for (int a = 0; a < 3; a++) {
                        if (position[a] % (2 * size) != 0) at[a] += (n >> a & 1) ? size : -size;
                        else used &= !(n >> a & 1);
                    }
                    if (!used) continue;
                    const int node = nodeAt(mBlocks[coarser], at);
                    if (node < 0 || mBlocks[coarser].weight[node] < kMinWeight) continue;
                    distance += mBlocks[coarser].distance[node];
                    weight += mBlocks[coarser].weight[node];
                    facing += facingAt(mBlocks[coarser], node);
                    found++;
                }
                const int node = nodeIndex(i, j, k);
                block.distance[node] = found == wanted ? static_cast<float>(distance / wanted) : 0.0f;
                block.weight[node] = found == wanted ? static_cast<float>(weight / wanted) : 0.0f;
                if (!block.facing.empty()) block.facing[node] = facing;
            }
        }
        last = first;
    }
}

TriMesh TsdfGrid3D::extractSurface(bool useMask) const
{
    // 1. In each block, find the crossed edges it owns, each with the four cells around it. Leave out edges that a
    // finer cell divides, as its own block has those.
    struct Cell {
        int block = -1;
        std::array<int, 3> index{};
    };
    struct Edge {
        std::array<Cell, 4> cells;
        bool startsInside;
    };
    const auto isValidCell = [&](const Cell &cell) {
        const Block &block = mBlocks[cell.block];
        if (block.weight.empty()) return false;
        for (int n = 0; n < 8 && useMask; n++) {
            const int node = nodeIndex(cell.index[0] + (n & 1), cell.index[1] + (n >> 1 & 1), cell.index[2] + (n >> 2 & 1));
            if (block.weight[node] < kMinWeight) return false;
        }
        return true;
    };
    // How the distance changes across a cell.
    const auto gradientOf = [&](const Cell &cell) {
        const Block &block = mBlocks[cell.block];
        Vec3d gradient = Vec3d::Zero();
        for (int n = 0; n < 8; n++) {
            const double distance = block.distance[nodeIndex(cell.index[0] + (n & 1), cell.index[1] + (n >> 1 & 1), cell.index[2] + (n >> 2 & 1))];
            gradient += distance * Vec3d(n & 1 ? 1 : -1, n >> 1 & 1 ? 1 : -1, n >> 2 & 1 ? 1 : -1);
        }
        return Vec3d(gradient / (4 * block.h));
    };
    const int64_t count = static_cast<int64_t>(mBlocks.size());
    std::vector<std::vector<Edge>> blockEdges(mBlocks.size());
    SPRINGLS_OMP(omp parallel for schedule(dynamic, 16))
    for (int64_t b = 0; b < count; b++) {
        const Block &block = mBlocks[b];
        if (block.weight.empty()) continue;
        const int exponent = block.key.exponent;
        const int64_t size = int64_t{1} << (exponent - mFinest);
        for (int a = 0; a < 3; a++) {
            const int ua = (a + 1) % 3, va = (a + 2) % 3;
            for (int k = 0; k < kBlockNodes; k++) {
                for (int j = 0; j < kBlockNodes; j++) {
                    for (int i = 0; i < kBlockNodes; i++) {
                        const std::array<int, 3> start{i, j, k};
                        if (start[a] >= kBlockCells) continue;
                        std::array<int, 3> end = start;
                        end[a]++;
                        const int n0 = nodeIndex(start[0], start[1], start[2]), n1 = nodeIndex(end[0], end[1], end[2]);
                        if (useMask && (block.weight[n0] < kMinWeight || block.weight[n1] < kMinWeight)) continue;
                        Edge edge;
                        edge.startsInside = isInside(block.distance[n0]);
                        if (edge.startsInside == isInside(block.distance[n1])) continue;

                        int owner = static_cast<int>(b);
                        bool valid = true;
                        for (int c = 0; c < 4 && valid; c++) {
                            std::array<int, 3> index = start;
                            index[ua] -= (c & 2) ? 1 : 0;
                            index[va] -= (c & 1) ? 1 : 0;
                            Cell &cell = edge.cells[c];
                            const bool here = index[ua] >= 0 && index[ua] < kBlockCells && index[va] >= 0 && index[va] < kBlockCells;
                            if (here) {
                                cell = {static_cast<int>(b), index};
                            } else {
                                const Position position = positionOf(block, index[0], index[1], index[2]);
                                cell.block = blockAt(position, exponent - 1, exponent + 1);
                                if (cell.block < 0 || mBlocks[cell.block].key.exponent < exponent) {
                                    valid = false;
                                    break;
                                }
                                const Block &other = mBlocks[cell.block];
                                const Position origin = positionOf(other, 0, 0, 0);
                                const int64_t otherSize = other.key.exponent > exponent ? 2 * size : size;
                                for (int d = 0; d < 3; d++) cell.index[d] = static_cast<int>((position[d] - origin[d]) / otherSize);
                                if (other.key.exponent == exponent) owner = std::min(owner, cell.block);
                            }
                            valid = isValidCell(cell);
                        }
                        // The first block of this size around the edge adds it.
                        if (!valid || owner != b) continue;
                        if (useMask && !block.facing.empty()) {
                            // Distances should go up in the direction the measured surfaces face. In false layers, they
                            // go down. Faces' own normals can't show this, as small ones can fold over on real
                            // surfaces.
                            Vec3d gradient = Vec3d::Zero();
                            for (const Cell &cell : edge.cells) gradient += gradientOf(cell);
                            if (gradient.dot((block.facing[n0] + block.facing[n1]).cast<double>()) < 0) continue;
                        }
                        blockEdges[b].push_back(edge);
                    }
                }
            }
        }
    }

    // 2. In block order, number the cells' vertices as they're first used, and make the faces around each edge.
    std::unordered_map<uint64_t, uint32_t> cellVertex;
    std::vector<Cell> vertexCells;
    const auto vertexOf = [&](const Cell &cell) {
        const uint64_t key = static_cast<uint64_t>(cell.block) << 9 | static_cast<uint64_t>((cell.index[2] * kBlockCells + cell.index[1]) * kBlockCells + cell.index[0]);
        const auto [it, added] = cellVertex.try_emplace(key, static_cast<uint32_t>(vertexCells.size()));
        if (added) vertexCells.push_back(cell);
        return it->second;
    };
    std::vector<std::array<uint32_t, 4>> faces;  // triangles repeat their first vertex at the end
    for (const std::vector<Edge> &edges : blockEdges) {
        for (const Edge &edge : edges) {
            std::array<uint32_t, 4> v;
            for (int c = 0; c < 4; c++) v[c] = vertexOf(edge.cells[c]);
            // (v0, v2, v3, v1) goes around the edge counter-clockwise, as seen from its end. Faces point from the
            // inside to the outside.
            const std::array<uint32_t, 4> cycle =
                edge.startsInside ? std::array<uint32_t, 4>{v[0], v[2], v[3], v[1]} : std::array<uint32_t, 4>{v[0], v[1], v[3], v[2]};
            std::array<uint32_t, 4> unique{};
            int n = 0;
            for (int c = 0; c < 4; c++) {
                if (cycle[c] != cycle[(c + 3) % 4]) unique[n++] = cycle[c];
            }
            if (n == 4) faces.push_back(unique);
            else if (n == 3) faces.push_back({unique[0], unique[1], unique[2], unique[0]});
        }
    }
    blockEdges.clear();

    // 3. Each vertex is the average of where the surface crosses its cell's edges.
    TriMesh mesh;
    mesh.vertexes.resize(vertexCells.size());
    mesh.vertexScales.resize(vertexCells.size());
    const int64_t vertexCount = static_cast<int64_t>(vertexCells.size());
    SPRINGLS_OMP(omp parallel for if (vertexCount >= kParallelMinHeavyItems))
    for (int64_t id = 0; id < vertexCount; id++) {
        const Cell &cell = vertexCells[id];
        const Block &block = mBlocks[cell.block];
        Vec3d sum = Vec3d::Zero();
        int crossed = 0;
        for (int a = 0; a < 3; a++) {
            for (int n = 0; n < 4; n++) {
                std::array<int, 3> start = cell.index;
                start[(a + 1) % 3] += n & 1;
                start[(a + 2) % 3] += n >> 1;
                std::array<int, 3> end = start;
                end[a]++;
                const double d0 = block.distance[nodeIndex(start[0], start[1], start[2])], d1 = block.distance[nodeIndex(end[0], end[1], end[2])];
                if ((d0 < 0) == (d1 < 0)) continue;
                Vec3d p(start[0], start[1], start[2]);
                p[a] += std::clamp(d0 / (d0 - d1), 0.0, 1.0);
                sum += p;
                crossed++;
            }
        }
        mesh.vertexes[id] = (block.origin() + block.h * sum / std::max(1, crossed)).cast<float>();
        mesh.vertexScales[id] = static_cast<float>(block.h);
    }

    // 4. Split four-sided faces along their shorter diagonal.
    const Points3 &p = mesh.vertexes;
    for (const auto &f : faces) {
        if (f[3] == f[0]) {
            mesh.triangles.push_back({f[0], f[1], f[2]});
        } else if (distanceSqr(p[f[0]], p[f[2]]) <= distanceSqr(p[f[1]], p[f[3]])) {
            mesh.triangles.push_back({f[0], f[1], f[2]});
            mesh.triangles.push_back({f[0], f[2], f[3]});
        } else {
            mesh.triangles.push_back({f[0], f[1], f[3]});
            mesh.triangles.push_back({f[1], f[2], f[3]});
        }
    }
    return mesh;
}

void TsdfGrid3D::setBlocksForTest(std::vector<Key> keys)
{
    std::sort(keys.begin(), keys.end());
    setBlocks(std::move(keys));
}

void TsdfGrid3D::freeValues()
{
    for (Block &block : mBlocks) {
        std::vector<float>().swap(block.distance);
        std::vector<float>().swap(block.weight);
        std::vector<Vec3>().swap(block.facing);
    }
}

std::optional<double> TsdfGrid3D::cellWidth(const Vec3d &p) const
{
    if (mBlocks.empty()) return std::nullopt;
    for (int e = mFinest; e <= mCoarsest; e++) {
        const double size = std::ldexp(static_cast<double>(kBlockCells), e);
        Key key{e, {}};
        for (int a = 0; a < 3; a++) key.index[a] = static_cast<int64_t>(std::floor(p[a] / size));
        if (mIndex.contains(key)) return std::ldexp(1.0, e);
    }
    return std::nullopt;
}
}  // namespace springls::tsdf
