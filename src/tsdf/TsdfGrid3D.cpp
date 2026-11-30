#include <tsdf/TsdfGrid3D.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace springls::tsdf
{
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
    mBlocks.clear();
    mIndex.clear();
    for (const Key &key : sorted) {
        mIndex.emplace(key, static_cast<uint32_t>(mBlocks.size()));
        Block block;
        block.key = key;
        block.h = std::ldexp(1.0, key.exponent);
        mBlocks.push_back(std::move(block));
    }
    mFinest = sorted.front().exponent;
    mCoarsest = sorted.back().exponent;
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
                    const double size = std::min(1.0, 2 * sample->footprint / h);
                    const double rear = std::min(1.0, kBack + distance / h);  // from 1 at -2 h to 0 at -3 h
                    const double weight = sample->cosine * sample->edge * size * size * rear;
                    if (!(static_cast<float>(weight) > 0)) continue;

                    if (block.weight.empty()) {
                        block.distance.assign(kNodeCount, 0.0f);
                        block.weight.assign(kNodeCount, 0.0f);
                    }
                    const size_t node = static_cast<size_t>((k * kBlockNodes + j) * kBlockNodes + i);
                    const double before = block.weight[node];
                    block.distance[node] = static_cast<float>((before * block.distance[node] + weight * distance) / (before + weight));
                    block.weight[node] = static_cast<float>(before + weight);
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
