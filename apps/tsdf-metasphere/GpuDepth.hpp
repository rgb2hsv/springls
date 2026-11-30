#pragma once
// Draws depth maps with OpenGL, in a hidden window, and reads back the depth buffer. This is only in GUI builds.
#include <tsdf-metasphere/SyntheticDepth.hpp>

#include <memory>
#include <string>

namespace springls::tsdf_example
{
class GpuRasterizer
{
public:
    // Returns nothing, and says why in `error`, if there's no display or OpenGL 3.3. Only use this and the object it
    // makes on the main thread, and have one at a time.
    static std::unique_ptr<GpuRasterizer> create(const Points3 &vertices, const Triangles &triangles, std::string &error);
    ~GpuRasterizer();
    GpuRasterizer(const GpuRasterizer &) = delete;
    GpuRasterizer &operator=(const GpuRasterizer &) = delete;

    // The same as rasterize(), but from the depth buffer. Throws std::runtime_error if it can't draw it.
    Raster render(const tsdf::DepthCamera &camera);
    // What draws it, as OpenGL describes it. It can be software.
    const std::string &name() const { return mName; }

private:
    struct State;
    std::unique_ptr<State> mState;
    std::string mName;
    GpuRasterizer();
};
}  // namespace springls::tsdf_example
