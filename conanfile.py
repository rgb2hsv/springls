from conan import ConanFile
from conan.tools.build import check_min_cppstd
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout


class SpringlsConan(ConanFile):
    name = "springls"
    version = "0.1.0"
    description = "Spring level sets, DoubleWeave and their adaptive and LOD variants"
    license = "MIT"
    url = "https://github.com/rgb2hsv/springls"
    package_type = "static-library"
    settings = "os", "arch", "compiler", "build_type"
    options = {"fPIC": [True, False], "openmp": [True, False]}
    default_options = {"fPIC": True, "openmp": True}
    # tinyvdb is built from its submodule and ships in this package. The toybox library's default font and asset
    # paths point into this exported source tree.
    exports_sources = (
        "CMakeLists.txt", "src/*", "apps/*", "assets/*", "tests/*", "README.md", "LICENSE",
        "external/tinyvdb/*", "external/nanovg/example/Roboto-Regular.ttf",
    )

    def config_options(self):
        if self.settings.os == "Windows":
            del self.options.fPIC
        if self.settings.os == "Macos":
            # Apple clang ships no OpenMP runtime.
            self.options.openmp = False

    def configure(self):
        self.options["meshlet-optimizer"].openmp = self.options.openmp

    def validate(self):
        check_min_cppstd(self, 20)

    def requirements(self):
        self.requires("eigen/5.0.1", transitive_headers=True)
        self.requires("kdtree-cpp/0.1.0", transitive_headers=True)
        self.requires("meshlet-optimizer/0.1.0", transitive_libs=True)
        self.requires("cereal/1.3.2", visible=False)
        self.requires("happly/cci.20200822", visible=False)
        self.requires("argparse/3.2", visible=False)
        self.requires("stb/cci.20240531", visible=False)

    def layout(self):
        cmake_layout(self)

    def generate(self):
        tc = CMakeToolchain(self)
        tc.cache_variables["SPRINGLS_USE_CONAN"] = True
        tc.cache_variables["SPRINGLS_USE_OPENMP"] = bool(self.options.openmp)
        tc.cache_variables["SPRINGLS_BUILD_TESTS"] = not self._skip_tests
        tc.cache_variables["SPRINGLS_BUILD_EXAMPLES"] = False
        tc.cache_variables["SPRINGLS_BUILD_GUI"] = False
        tc.generate()
        CMakeDeps(self).generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()
        if not self._skip_tests:
            cmake.ctest(cli_args=["--output-on-failure"])

    @property
    def _skip_tests(self):
        return self.conf.get("tools.build:skip_test", default=True, check_type=bool)

    def package(self):
        CMake(self).install()

    def package_info(self):
        self.cpp_info.set_property("cmake_file_name", "springls")
        # Header-only and private to the compiled libraries.
        self.cpp_info.ignored_requires = ["cereal", "happly", "argparse", "stb"]
        omp = []
        if self.options.openmp:
            omp = ["/openmp:llvm"] if self.settings.compiler == "msvc" else ["-fopenmp"]

        tinyvdb = self.cpp_info.components["tinyvdb"]
        tinyvdb.set_property("cmake_target_name", "springls::tinyvdb")
        tinyvdb.libs = ["tinyvdb_mesh_ops", "tinyvdb"]
        tinyvdb.includedirs = []
        tinyvdb.defines = ["TINYVDB_THREAD_NONE=1"]
        if self.settings.os in ("Linux", "FreeBSD"):
            tinyvdb.system_libs = ["m"]

        lod = self.cpp_info.components["springls_lod"]
        lod.set_property("cmake_target_name", "springls::springls_lod")
        lod.libs = ["springls_lod"]
        lod.includedirs = []
        lod.requires = ["meshlet-optimizer::mopt_core", "eigen::eigen"]

        core = self.cpp_info.components["springls"]
        core.set_property("cmake_target_name", "springls::springls")
        core.libs = ["springls"]
        core.includedirs = ["include/springls"]
        # cereal, happly, argparse and stb are header-only and private to the compiled libraries.
        core.requires = ["springls_lod", "tinyvdb", "eigen::eigen", "kdtree-cpp::kdtree-cpp"]
        if self.options.openmp:
            core.defines = ["SPRINGLS_OPENMP"]
            core.cxxflags = list(omp)
            if self.settings.compiler != "msvc":
                core.sharedlinkflags = list(omp)
                core.exelinkflags = list(omp)
        if self.settings.compiler == "msvc":
            core.defines += ["_USE_MATH_DEFINES", "NOMINMAX"]

        intrinsic = self.cpp_info.components["springls_intrinsic"]
        intrinsic.set_property("cmake_target_name", "springls::springls_intrinsic")
        intrinsic.libs = ["springls_intrinsic"]
        intrinsic.includedirs = ["include/springls/apps"]
        intrinsic.requires = ["springls"]

        toybox = self.cpp_info.components["springls_toybox"]
        toybox.set_property("cmake_target_name", "springls::springls_toybox")
        toybox.libs = ["springls_toybox"]
        toybox.includedirs = ["include/springls/apps"]
        toybox.requires = ["springls", "springls_intrinsic"]
