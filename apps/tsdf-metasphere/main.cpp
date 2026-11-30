// tsdf-metasphere: makes depth maps of half the metasphere, then reconstructs that open surface with the adaptive
// TSDF and meshlets. It doesn't open a window. See README.md.
#include <io/Ply.hpp>
#include <tsdf-metasphere/Evaluate.hpp>
#ifdef SPRINGLS_TSDF_GPU
#include <tsdf-metasphere/GpuDepth.hpp>
#endif
#include <tsdf-metasphere/Output.hpp>

#include <argparse/argparse.hpp>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace
{
using namespace springls;
using namespace springls::tsdf_example;

struct Arguments {
    SyntheticOptions scene;
    tsdf::Settings settings;
    std::string input, output, renderer;
    bool check = false, help = false;
    std::string helpText;
};

Arguments parse(int argc, char **argv)
{
    argparse::ArgumentParser p("tsdf-metasphere", "1.0", argparse::default_arguments::none);
    p.add_description("Makes depth maps of half a closed mesh, then reconstructs that open surface with an adaptive TSDF and meshlets.");
    const SyntheticOptions scene;
    const tsdf::Settings settings;
    p.add_argument("-h", "--help").flag().help("shows this help");
    p.add_argument("--input").default_value(std::string(SPRINGLS_ASSET_DIR) + "/model/metasphere.ply").help("closed triangle mesh (PLY)");
    p.add_argument("--output").default_value(std::string("tsdf-metasphere-out")).help("folder for the images, meshes and report");
    p.add_argument("--renderer").default_value(std::string("auto")).help("draws the depth maps: gpu (OpenGL), cpu, or auto (gpu if it works)");
    p.add_argument("--views").scan<'i', int>().default_value(scene.views).help("number of depth maps");
    p.add_argument("--width").scan<'i', int>().default_value(scene.width).help("their width in pixels");
    p.add_argument("--height").scan<'i', int>().default_value(scene.height).help("their height in pixels");
    p.add_argument("--near").scan<'g', double>().default_value(scene.near).help("camera distance on the +x side, compared with the mesh's radius");
    p.add_argument("--far").scan<'g', double>().default_value(scene.far).help("camera distance on the -x side");
    p.add_argument("--noise").scan<'g', double>().default_value(scene.noise).help("standard deviation of the depth errors, in pixel widths at that depth");
    p.add_argument("--seed").scan<'i', int>().default_value(static_cast<int>(scene.seed)).help("random seed for the errors");
    p.add_argument("--hole").scan<'g', double>().default_value(scene.holeDegrees).help("removes depth this many degrees around +z (90: half the mesh, 0: none)");
    p.add_argument("--voxel-pixels").scan<'g', double>().default_value(settings.voxelPixels).help("smallest voxel width in any view (at least 2)");
    p.add_argument("--triangle-area").scan<'g', double>().default_value(settings.triangleArea).help("target median triangle area in pixels");
    p.add_argument("--min-triangle-area").scan<'g', double>().default_value(settings.minTriangleArea).help("smallest triangle area in pixels");
    p.add_argument("--max-triangles").scan<'i', int>().default_value(0).help("most triangles (0: no limit)");
    p.add_argument("--check").flag().help("fails if the result misses any of the limits in the report");
    p.parse_args(argc, argv);

    Arguments a;
    a.help = p.get<bool>("--help");
    if (a.help) {
        std::ostringstream text;
        text << p;
        a.helpText = text.str();
        return a;
    }
    a.input = p.get<std::string>("--input");
    a.output = p.get<std::string>("--output");
    a.check = p.get<bool>("--check");
    a.renderer = p.get<std::string>("--renderer");
    if (a.renderer != "auto" && a.renderer != "gpu" && a.renderer != "cpu") throw std::invalid_argument("--renderer has to be auto, gpu or cpu");
    a.scene.views = p.get<int>("--views");
    a.scene.width = p.get<int>("--width");
    a.scene.height = p.get<int>("--height");
    a.scene.near = p.get<double>("--near");
    a.scene.far = p.get<double>("--far");
    a.scene.noise = p.get<double>("--noise");
    a.scene.seed = static_cast<uint64_t>(p.get<int>("--seed"));
    a.scene.holeDegrees = p.get<double>("--hole");
    a.settings.voxelPixels = p.get<double>("--voxel-pixels");
    a.settings.triangleArea = p.get<double>("--triangle-area");
    a.settings.minTriangleArea = p.get<double>("--min-triangle-area");
    if (p.get<int>("--max-triangles") < 0) throw std::invalid_argument("--max-triangles can't be negative");
    a.settings.maxTriangles = static_cast<size_t>(p.get<int>("--max-triangles"));
    checkOptions(a.scene);
    tsdf::checkSettings(a.settings);
    return a;
}

double peakGigabytes()
{
#if defined(__APPLE__)
    rusage usage{};
    return getrusage(RUSAGE_SELF, &usage) == 0 ? static_cast<double>(usage.ru_maxrss) / 1e9 : 0;
#elif defined(__unix__)
    rusage usage{};
    return getrusage(RUSAGE_SELF, &usage) == 0 ? static_cast<double>(usage.ru_maxrss) * 1024 / 1e9 : 0;
#else
    return 0;  // not measured
#endif
}

// Everything for report.txt. Returns whether every limit passed.
bool writeReport(std::ostream &out, const Arguments &a, const tsdf::Result &result, const std::vector<Limit> &limits,
                 const std::vector<std::pair<std::string, double>> &details, const std::string &drawnBy, double sceneSeconds)
{
    const tsdf::Report &r = result.report;
    out << a.scene.views << " depth maps, " << a.scene.width << " x " << a.scene.height << ", noise " << a.scene.noise << " pixels, hole " << a.scene.holeDegrees
        << " degrees\nDrawn by: " << drawnBy << "\n\nBlocks with data, by voxel width:\n";
    for (const auto &[h, count] : r.blocksByWidth) out << "  " << h << ": " << count << "\n";
    out << "Blocks replaced by coarser ones: " << r.replacedBlocks << "\nPatches with wider voxels, to limit the levels: " << r.raisedPatches << "\n\n";
    out << "TSDF triangles: " << r.tsdfTriangles << " (removed " << r.piecesRemoved << " small pieces with " << r.trianglesRemoved << " triangles, and copied "
        << r.verticesCopied << " vertices, moved " << r.verticesMoved << " others and split " << r.edgesSplit << " edges)\nWhole meshlet levels:";
    for (size_t n : r.trianglesByLevel) out << " " << n;
    std::vector<size_t> used(r.trianglesByLevel.size(), 0);
    for (const tsdf::Triangle &t : result.triangles) used[static_cast<size_t>(t.level)]++;
    out << "\nFinal triangles: " << result.triangles.size() << ", from levels:";
    for (size_t n : used) out << " " << n;
    out << "\nGroups lowered by the minimum area: " << r.groupsLowered << "\nSmall pieces removed: " << r.smallPiecesRemoved
        << ", small triangles kept: " << r.smallTrianglesKept << ", triangles left out as too thin: " << r.degenerateLeftOut << "\n\n";
    std::vector<double> medians;
    for (double m : r.viewMedianAreas) {
        if (m > 0) medians.push_back(m);
    }
    std::sort(medians.begin(), medians.end());
    out << "Median triangle area in pixels: " << r.chosenSize << " (target " << a.settings.triangleArea << ", closest " << r.sizeWithoutMinimum
        << " without the minimum area, " << r.wantedSize << " with it after " << r.minimumPasses << " more passes)\n";
    if (!medians.empty()) {
        const auto at = [&](double share) { return medians[static_cast<size_t>(share * static_cast<double>(medians.size() - 1))]; };
        out << "Each view's median: 10% " << at(0.1) << ", 50% " << at(0.5) << ", 90% " << at(0.9) << " (90% / 10% = " << at(0.9) / at(0.1) << ")\n";
    }
    out << "Smallest triangle area in its farthest view: " << r.smallestArea << "\n\n";
    for (const auto &[name, value] : details) out << name << ": " << value << "\n";
    out << "\nSeconds: depth maps " << sceneSeconds;
    for (const auto &[step, seconds] : r.seconds) out << ", " << step << " " << seconds;
    out << "\nPeak memory: " << peakGigabytes() << " GB\n\nLimits:\n";
    bool passed = true;
    for (const Limit &l : limits) {
        out << (l.passed ? "  passed  " : "  FAILED  ") << l.name << ": " << l.value << " (at " << (l.atLeast ? "least " : "most ") << l.limit << ")\n";
        passed &= l.passed;
    }
    return passed;
}

int run(const Arguments &a)
{
    PolygonMesh mesh;
    std::string error;
    if (!LoadPly(a.input, mesh, error)) throw std::runtime_error("Can't read " + a.input + ": " + error);
    const Triangles triangles = Triangulate(mesh);
    const std::filesystem::path folder = a.output;
    std::filesystem::create_directories(folder);

    const auto start = std::chrono::steady_clock::now();
    std::string drawnBy = "CPU";
    DrawView draw;
    if (a.renderer != "cpu") {
        std::string problem = "this build doesn't have a GUI";
#ifdef SPRINGLS_TSDF_GPU
        std::shared_ptr<GpuRasterizer> gpu = GpuRasterizer::create(mesh.positions, triangles, problem);
        if (gpu) {
            drawnBy = gpu->name();
            draw = [gpu](const tsdf::DepthCamera &camera) { return gpu->render(camera); };
        }
#endif
        if (!draw && a.renderer == "gpu") throw std::runtime_error("Can't draw depth maps with OpenGL: " + problem);
        if (!draw) std::cout << "Drawing depth maps on the CPU, as OpenGL isn't available: " << problem << std::endl;
    }
    const SyntheticScene scene = makeScene(mesh.positions, triangles, a.scene, draw);
    draw = {};  // closes its window
    const double sceneSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    for (size_t view = 0; view < scene.cameras.size(); view++) {
        char name[32];
        std::snprintf(name, sizeof name, "depth_%03zu.png", view);
        writeDepthPng(folder / name, scene.cameras[view], scene.images[view].depth);
    }
    std::cout << "Made " << scene.cameras.size() << " depth maps of " << triangles.size() << " triangles (" << drawnBy << ")" << std::endl;

    std::ofstream reportFile(folder / "report.txt");
    tsdf::Result result;
    try {
        result = tsdf::buildTsdfMesh(scene.cameras, [&](size_t view) { return scene.images[view]; }, {}, a.settings, true);
    } catch (const std::exception &e) {
        // This includes cracks between levels, and changes to open edges.
        reportFile << "FAILED: " << e.what() << "\n";
        throw;
    }
    std::vector<Colour> byWidth, byLevel;
    for (const tsdf::Triangle &t : result.tsdfTriangles) byWidth.push_back(widthColour(t.h));
    for (const tsdf::Triangle &t : result.triangles) byLevel.push_back(levelColour(t.level));
    writeColouredPly(folder / "tsdf.ply", result.tsdfTriangles, byWidth);
    writeColouredPly(folder / "meshlets.ply", result.triangles, byLevel);
    writeComparisonPng(folder / "comparison.png", mesh.positions, triangles, scene, result, a.scene.holeDegrees);

    const std::vector<Limit> limits = evaluate(mesh.positions, triangles, scene, result, a.scene);
    std::ostringstream report;
    const bool passed = writeReport(report, a, result, limits, measureDetails(mesh.positions, triangles, result), drawnBy, sceneSeconds);
    std::cout << report.str() << "Wrote " << folder.string() << std::endl;
    reportFile << report.str();
    if (!reportFile.flush()) throw std::runtime_error("Can't write " + (folder / "report.txt").string());
    return a.check && !passed ? 1 : 0;
}
}  // namespace

int main(int argc, char **argv)
{
    Arguments arguments;
    try {
        arguments = parse(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << "tsdf-metasphere: " << e.what() << std::endl;
        return 2;
    }
    if (arguments.help) {
        std::cout << arguments.helpText;
        return 0;
    }
    try {
        return run(arguments);
    } catch (const std::exception &e) {
        std::cerr << "tsdf-metasphere: " << e.what() << std::endl;
        return 1;
    }
}
