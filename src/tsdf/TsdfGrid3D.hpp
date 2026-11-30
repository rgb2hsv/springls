#pragma once
// A variant of AdaptiveGrid3D that stores signed distances and weights, for fusing depth maps. It has the same
// blocks of 8^3 cells, with values at 9^3 corners. Unlike AdaptiveGrid3D, it only has blocks near the surface, so
// blocks don't cover the whole scene.
//
// Each cell is at least a set number of pixels wide in every view that sees the surface there, so the farthest view
// sets its size. Blocks are only ever replaced by coarser ones, never split. Touching blocks differ by at most one
// level.
#include <tsdf/DepthMap.hpp>

#include <cstdint>
#include <map>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace springls::tsdf
{
class TsdfGrid3D
{
public:
    static constexpr int kBlockCells = 8, kBlockNodes = kBlockCells + 1, kNodeCount = kBlockNodes * kBlockNodes * kBlockNodes;
    static constexpr int kMaxDepth = 10;          // levels below the coarsest
    static constexpr double kFront = 4, kBack = 3;  // the band is from -kBack h to kFront h

    struct Key {
        int exponent = 0;                // cells are 2^exponent wide
        std::array<int64_t, 3> index{};  // in blocks
        bool operator==(const Key &o) const { return exponent == o.exponent && index == o.index; }
        bool operator<(const Key &o) const
        {
            if (exponent != o.exponent) return exponent < o.exponent;
            if (index[2] != o.index[2]) return index[2] < o.index[2];
            if (index[1] != o.index[1]) return index[1] < o.index[1];
            return index[0] < o.index[0];
        }
    };
    struct KeyHash {
        size_t operator()(const Key &key) const;
    };
    struct Block {
        Key key;
        double h = 0;                         // cell width
        std::vector<float> distance, weight;  // kNodeCount values each, or empty if no view has updated the block
        Vec3d origin() const
        {
            return Vec3d(static_cast<double>(key.index[0]), static_cast<double>(key.index[1]), static_cast<double>(key.index[2])) * (h * kBlockCells);
        }
    };

    explicit TsdfGrid3D(double voxelPixels);

    // First, marks the blocks each view needs. finishLayout() then chooses the final blocks, and throws
    // std::runtime_error if nothing was marked.
    void mark(const DepthMap &map);
    void finishLayout();

    // Adds a view's distances to the blocks near its surface. Add the views in the same order to get exactly the same
    // result, with any number of threads.
    void integrate(const DepthMap &map);
    size_t updatedBlocks() const;  // blocks with any data

    const std::vector<Block> &blocks() const { return mBlocks; }  // in key order
    // The width of the cell that holds a point, if it's in a block.
    std::optional<double> cellWidth(const Vec3d &p) const;
    size_t replacedBlocks() const { return mReplaced; }  // by coarser ones
    size_t raisedPatches() const { return mRaised; }     // patches whose cells are wider, to limit the levels

private:
    using KeySet = std::unordered_set<Key, KeyHash>;

    double mVoxelPixels;
    KeySet mMarks;
    std::map<int, size_t> mPatchesByExponent;
    std::vector<Block> mBlocks;
    std::unordered_map<Key, uint32_t, KeyHash> mIndex;
    int mFinest = 0, mCoarsest = 0;
    size_t mReplaced = 0, mRaised = 0;

    static Key ancestor(const Key &key, int exponent);
};
}  // namespace springls::tsdf
