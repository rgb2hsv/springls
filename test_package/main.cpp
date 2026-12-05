// Consumer smoke test: a level-set circle translated 4 pixels in +x (from tests/LevelSetMethodTests.cpp), plus
// the toybox registry and the mesh distance header (kdtree-cpp's BoxTree) resolving from the package.
#include <levelset/LevelSet2D.hpp>
#include <mesh/MeshDistance3D.hpp>

#include <cmath>
#include <cstdio>

using namespace springls;

namespace
{
float CrossingAlongRow(const ImageF& phi, int j, int i0, int step)
{
    for (int i = i0; i >= 0 && i + step >= 0 && i + step < phi.width(); i += step) {
        const float a = phi(i, j), b = phi(i + step, j);
        if ((a < 0.0f) != (b < 0.0f)) return static_cast<float>(i) + step * a / (a - b);
    }
    return -1.0f;
}
}  // namespace

int main()
{
    ImageF phi;
    phi.resize(64, 64);
    for (int j = 0; j < 64; j++)
        for (int i = 0; i < 64; i++) phi(i, j) = std::hypot(i - 24.0f, j - 32.0f) - 8.0f;
    LevelSet2D levelSet;
    levelSet.initialize(phi);
    for (int n = 0; n < 16; n++) levelSet.evolve([](int, int) { return Vec2(0.25f, 0.0f); }, 0.0f, 1.0f);
    const float right = CrossingAlongRow(levelSet.phi(), 32, 28, 1);
    if (std::fabs(right - 36.0f) > 0.3f) {
        std::printf("circle crossing at %f, expected 36\n", right);
        return 1;
    }
    std::puts("springls test_package OK");
    return 0;
}
