#include <tsdf-metasphere/Output.hpp>

#include <io/Ply.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"  // STB_IMAGE_WRITE_STATIC: only PNG writing is used
#endif
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#include <stb_image_write.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace springls::tsdf_example
{
namespace
{
constexpr Colour kPalette[] = {{86, 180, 233}, {230, 159, 0}, {0, 158, 115}, {204, 121, 167}, {240, 228, 66}, {0, 114, 178}, {213, 94, 0}};
constexpr int kPaletteSize = static_cast<int>(std::size(kPalette));

void writePng(const std::filesystem::path &file, int width, int height, const std::vector<uint8_t> &rgb)
{
    if (!stbi_write_png(file.string().c_str(), width, height, 3, rgb.data(), 3 * width)) throw std::runtime_error("Can't write " + file.string());
}

// Draws a mesh into a panel of the image, lit from the camera, with darker edges.
void drawPanel(std::vector<uint8_t> &rgb, int imageWidth, int left, int top, const tsdf::DepthCamera &camera, const Points3 &vertices,
               const Triangles &triangles, const std::vector<Colour> &colours)
{
    const Raster raster = rasterize(camera, vertices, triangles);
    for (int y = 0; y < camera.height; y++) {
        for (int x = 0; x < camera.width; x++) {
            const int t = raster.triangle[static_cast<size_t>(y) * static_cast<size_t>(camera.width) + static_cast<size_t>(x)];
            uint8_t *pixel = rgb.data() + 3 * (static_cast<size_t>(top + y) * static_cast<size_t>(imageWidth) + static_cast<size_t>(left + x));
            if (t < 0) continue;
            const auto &f = triangles[t];
            const Vec3d a = vertices[f[0]].cast<double>(), b = vertices[f[1]].cast<double>(), c = vertices[f[2]].cast<double>();
            const double cosine = -(b - a).cross(c - a).normalized().dot(rayOf(camera, x, y).normalized());
            // Triangles that face away are red, so it's easy to see any.
            const Colour colour = cosine < 0 ? Colour{255, 0, 0} : colours[t];
            double shade = 0.25 + 0.75 * std::abs(cosine);
            const Vec3d p[3] = {project(camera, a), project(camera, b), project(camera, c)};
            for (int k = 0; k < 3; k++) {
                const double ex = p[(k + 1) % 3].x() - p[k].x(), ey = p[(k + 1) % 3].y() - p[k].y();
                const double length = std::hypot(ex, ey);
                if (length > 0 && std::abs(ex * (y - p[k].y()) - ey * (x - p[k].x())) / length < 0.5) {
                    shade *= 0.55;
                    break;
                }
            }
            for (int k = 0; k < 3; k++) pixel[k] = static_cast<uint8_t>(std::clamp(shade * colour[k], 0.0, 255.0));
        }
    }
}
}  // namespace

Colour widthColour(double h)
{
    const int exponent = static_cast<int>(std::lround(std::log2(h)));
    return kPalette[((exponent % kPaletteSize) + kPaletteSize) % kPaletteSize];
}
Colour levelColour(int level) { return kPalette[level % kPaletteSize]; }

void writeDepthPng(const std::filesystem::path &file, const tsdf::DepthCamera &camera, const std::vector<float> &depth)
{
    float lo = 0, hi = 0;
    for (float d : depth) {
        if (!(d > 0)) continue;
        lo = hi > 0 ? std::min(lo, d) : d;
        hi = std::max(hi, d);
    }
    std::vector<uint8_t> rgb;
    for (float d : depth) {
        const float bright = d > 0 ? 255 - 200 * (d - lo) / std::max(hi - lo, 1e-6f) : 0.0f;
        rgb.insert(rgb.end(), 3, static_cast<uint8_t>(bright));
    }
    writePng(file, camera.width, camera.height, rgb);
}

void writeColouredPly(const std::filesystem::path &file, const std::vector<tsdf::Triangle> &triangles, const std::vector<Colour> &colours)
{
    // Each triangle has its own vertices, so its colour doesn't blend into its neighbours'.
    PlyTable table;
    PlyElement vertex{"vertex", 3 * triangles.size(), {}}, face{"face", triangles.size(), {}};
    for (const char *name : {"x", "y", "z"}) vertex.properties.push_back({name, PlyType::Float32, false, {}, {0}});
    for (const char *name : {"red", "green", "blue"}) vertex.properties.push_back({name, PlyType::UInt8, false, {}, {0}});
    PlyProperty indices{"vertex_indices", PlyType::Int32, true, {}, {0}};
    for (size_t t = 0; t < triangles.size(); t++) {
        for (int k = 0; k < 3; k++) {
            for (int a = 0; a < 3; a++) {
                vertex.properties[a].values.push_back(triangles[t].v[k][a]);
                vertex.properties[3 + a].values.push_back(colours[t][a]);
            }
            indices.values.push_back(static_cast<double>(3 * t + k));
        }
        indices.listStart.push_back(static_cast<uint32_t>(indices.values.size()));
    }
    face.properties.push_back(std::move(indices));
    table.elements = {std::move(vertex), std::move(face)};
    std::ofstream out(file, std::ios::binary);
    std::string error;
    if (!out || !WritePly(out, table, error) || !out.flush()) throw std::runtime_error("Can't write " + file.string() + (error.empty() ? "" : ": " + error));
}

void writeComparisonPng(const std::filesystem::path &file, const Points3 &vertices, const Triangles &triangles, const SyntheticScene &scene,
                        const tsdf::Result &result, double holeDegrees, int panelSize)
{
    const int rows = holeDegrees > 0 ? 3 : 2;
    const int width = 3 * panelSize, height = rows * panelSize;
    std::vector<uint8_t> rgb(3 * static_cast<size_t>(width) * static_cast<size_t>(height), 24);
    const auto byDistance = [&](const tsdf::DepthCamera &a, const tsdf::DepthCamera &b) { return (centreOf(a) - scene.centre).norm() < (centreOf(b) - scene.centre).norm(); };
    const auto [nearest, farthest] = std::minmax_element(scene.cameras.begin(), scene.cameras.end(), byDistance);
    for (int column = 0; column < 3; column++) {
        Points3 points = vertices;
        Triangles faces = triangles;
        if (holeDegrees > 0) {
            std::erase_if(faces, [&](const std::array<uint32_t, 3> &t) {
                return insideHole((vertices[t[0]] + vertices[t[1]] + vertices[t[2]]).cast<double>() / 3, scene.centre, holeDegrees) > 0;
            });
        }
        std::vector<Colour> colours(faces.size(), Colour{200, 200, 200});
        if (column > 0) {
            points.clear();
            faces.clear();
            colours.clear();
            for (const tsdf::Triangle &t : column == 1 ? result.tsdfTriangles : result.triangles) {
                const uint32_t first = static_cast<uint32_t>(points.size());
                for (const auto &p : t.v) points.emplace_back(p[0], p[1], p[2]);
                faces.push_back({first, first + 1, first + 2});
                colours.push_back(column == 1 ? widthColour(t.h) : levelColour(t.level));
            }
        }
        for (int row = 0; row < rows; row++) {
            const Vec3d above = scene.centre + 3 * scene.radius * Vec3d(0.5, 0.3, 1).normalized();
            const Vec3d eye = row == 2 ? above : centreOf(row == 0 ? *nearest : *farthest);
            const double halfAngle = std::asin(scene.radius / (eye - scene.centre).norm());
            const tsdf::DepthCamera camera = cameraAt(eye, scene.centre, panelSize, panelSize, 0.5 * (panelSize - 1) / (1.05 * std::tan(halfAngle)));
            drawPanel(rgb, width, column * panelSize, row * panelSize, camera, points, faces, colours);
        }
    }
    writePng(file, width, height, rgb);
}
}  // namespace springls::tsdf_example
