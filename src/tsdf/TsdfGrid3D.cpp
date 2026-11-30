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
