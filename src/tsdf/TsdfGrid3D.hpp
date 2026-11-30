#pragma once
// A variant of AdaptiveGrid3D that stores signed distances and weights, for fusing depth maps. It has the same
// blocks of 8^3 cells, with values at 9^3 corners. Unlike AdaptiveGrid3D, it only has blocks near the surface, so
// blocks don't cover the whole scene.
//
// Each cell is at least a set number of pixels wide in every view that sees the surface there, so the farthest view
// sets its size. Blocks are only ever replaced by coarser ones, never split. Touching blocks differ by at most one
// level.
#include <tsdf/DepthMap.hpp>
#include <tsdf/MeshRepair.hpp>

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
    static constexpr float kMinWeight = 0.1f;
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
        // The normals of the surfaces measured there, added together. Nearer ones count more. Tests can leave it empty.
        std::vector<Vec3> facing;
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

    // Call this once, after the last view. It removes values that aren't valid: those with too little weight, or
    // outside their own block's band. Then blocks that share a corner all use its finest valid value. Corners that
    // only a finer block has, where it meets a coarser one, are interpolated from the coarser one's corners.
    // Afterwards, a corner is valid if it has enough weight.
    void synchronize() { synchronize(false); }

    // Meshes the surface with surface nets, as AdaptiveGrid3D::extractSurface() does. The weights are the mask:
    // there's only a face around an edge if all four cells there exist, and all their corners are valid. So there
    // aren't any where the distances aren't. Faces are counter-clockwise as seen from the cameras. There aren't
    // any where distances go up the opposite way to the surfaces measured there. They'd be in false layers, between surfaces that different
    // views put a few voxels apart: the front one's negative distances meet the back one's positive ones.
    TriMesh extractSurface(bool useMask = true) const;  // only tests turn the mask off

    // Only for tests: use these blocks instead, change a block's values, or always use a corner's finest value.
    void setBlocksForTest(std::vector<Key> keys);
    Block &blockForTest(size_t index) { return mBlocks[index]; }
    void synchronizeWithFinestForTest() { synchronize(true); }

    const std::vector<Block> &blocks() const { return mBlocks; }  // in key order
    // The width of the cell that holds a point, if it's in a block.
    std::optional<double> cellWidth(const Vec3d &p) const;
    void freeValues();  // frees the distances and weights, but keeps the layout for cellWidth()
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

    using Position = std::array<int64_t, 3>;  // in the finest cells

    static Key ancestor(const Key &key, int exponent);
    void setBlocks(std::vector<Key> sortedKeys);
    // The block that holds the finest-sized cell at a position, looking from `first` to `last`, or -1.
    int blockAt(const Position &cell, int first, int last) const;
    // A corner's position, and a block's corner at a position, or -1 if it doesn't have one there.
    Position positionOf(const Block &block, int i, int j, int k) const;
    int nodeAt(const Block &block, const Position &position) const;
    void synchronize(bool alwaysUseFinest);
};
}  // namespace springls::tsdf
