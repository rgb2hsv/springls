#include <tsdf-metasphere/GpuDepth.hpp>

#include <GL.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace springls::tsdf_example
{
namespace
{
// Vertices are relative to the mesh's centre, so that floats are accurate enough.
constexpr const char *kVertexShader = R"(#version 330 core
layout(location = 0) in vec3 position;
uniform mat4 toClip;
void main() { gl_Position = toClip * vec4(position, 1.0); }
)";
constexpr const char *kFragmentShader = R"(#version 330 core
layout(location = 0) out uint triangle;
void main() { triangle = uint(gl_PrimitiveID) + 1u; }
)";

GLuint compile(GLenum type, const char *source, std::string &error)
{
    const GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024] = "";
        glGetShaderInfoLog(shader, sizeof log, nullptr, log);
        error = std::string("Can't compile a shader: ") + log;
    }
    return shader;
}
}  // namespace

struct GpuRasterizer::State {
    bool initialized = false;
    GLFWwindow *window = nullptr;
    GLuint program = 0, vertexArray = 0, buffers[2] = {0, 0}, framebuffer = 0, renderbuffers[2] = {0, 0};
    GLint toClip = -1, largest = 0;
    GLsizei indexCount = 0;
    int width = 0, height = 0;  // of the renderbuffers
    Vec3d centre = Vec3d::Zero();
    double radius = 0;

    ~State()
    {
        if (window) {
            glfwMakeContextCurrent(window);
            if (framebuffer) glDeleteFramebuffers(1, &framebuffer);
            if (renderbuffers[0]) glDeleteRenderbuffers(2, renderbuffers);
            if (buffers[0]) glDeleteBuffers(2, buffers);
            if (vertexArray) glDeleteVertexArrays(1, &vertexArray);
            if (program) glDeleteProgram(program);
            glfwDestroyWindow(window);
        }
        if (initialized) glfwTerminate();
    }
};

GpuRasterizer::GpuRasterizer() : mState(std::make_unique<State>()) {}
GpuRasterizer::~GpuRasterizer() = default;

std::unique_ptr<GpuRasterizer> GpuRasterizer::create(const Points3 &vertices, const Triangles &triangles, std::string &error)
{
    const auto glfwProblem = [&](const char *what) {
        const char *detail = nullptr;
        glfwGetError(&detail);
        error = std::string(what) + (detail ? std::string(": ") + detail : std::string());
        return nullptr;
    };
    if (vertices.empty() || triangles.empty()) {
        error = "The mesh is empty";
        return nullptr;
    }
    std::unique_ptr<GpuRasterizer> result(new GpuRasterizer());
    State &s = *result->mState;
    if (!glfwInit()) return glfwProblem("Can't start GLFW");
    s.initialized = true;
    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    s.window = glfwCreateWindow(64, 64, "tsdf-metasphere", nullptr, nullptr);
    if (!s.window) return glfwProblem("Can't make an OpenGL 3.3 window");
    glfwMakeContextCurrent(s.window);
    if (!toybox::LoadGL()) {
        error = "Can't load OpenGL";
        return nullptr;
    }
    if (const GLubyte *name = glGetString(GL_RENDERER)) result->mName = reinterpret_cast<const char *>(name);
    glGetIntegerv(GL_MAX_RENDERBUFFER_SIZE, &s.largest);

    std::string problem;
    const GLuint vertex = compile(GL_VERTEX_SHADER, kVertexShader, problem), fragment = compile(GL_FRAGMENT_SHADER, kFragmentShader, problem);
    s.program = glCreateProgram();
    glAttachShader(s.program, vertex);
    glAttachShader(s.program, fragment);
    glLinkProgram(s.program);
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    GLint linked = 0;
    glGetProgramiv(s.program, GL_LINK_STATUS, &linked);
    if (!problem.empty() || !linked) {
        error = problem.empty() ? "Can't link the shaders" : problem;
        return nullptr;
    }
    s.toClip = glGetUniformLocation(s.program, "toClip");

    Vec3d lo = vertices[0].cast<double>(), hi = lo;
    for (const Vec3 &p : vertices) {
        lo = lo.cwiseMin(p.cast<double>());
        hi = hi.cwiseMax(p.cast<double>());
    }
    s.centre = 0.5 * (lo + hi);
    std::vector<float> positions;
    positions.reserve(3 * vertices.size());
    for (const Vec3 &p : vertices) {
        const Vec3d q = p.cast<double>() - s.centre;
        s.radius = std::max(s.radius, q.norm());
        for (int a = 0; a < 3; a++) positions.push_back(static_cast<float>(q[a]));
    }
    s.indexCount = static_cast<GLsizei>(3 * triangles.size());
    glGenVertexArrays(1, &s.vertexArray);
    glBindVertexArray(s.vertexArray);
    glGenBuffers(2, s.buffers);
    glBindBuffer(GL_ARRAY_BUFFER, s.buffers[0]);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(positions.size() * sizeof(float)), positions.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s.buffers[1]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(triangles.size() * sizeof(triangles[0])), triangles.data(), GL_STATIC_DRAW);
    glGenFramebuffers(1, &s.framebuffer);
    glGenRenderbuffers(2, s.renderbuffers);
    if (glGetError() != GL_NO_ERROR) {
        error = "Can't copy the mesh to the graphics card";
        return nullptr;
    }
    return result;
}

Raster GpuRasterizer::render(const tsdf::DepthCamera &c)
{
    State &s = *mState;
    const int w = c.width, h = c.height;
    if (w > s.largest || h > s.largest) throw std::runtime_error("Depth maps can't be over " + std::to_string(s.largest) + " pixels wide or high on this graphics card");
    glfwMakeContextCurrent(s.window);
    while (glGetError() != GL_NO_ERROR) {
    }
    glBindFramebuffer(GL_FRAMEBUFFER, s.framebuffer);
    if (w != s.width || h != s.height) {
        glBindRenderbuffer(GL_RENDERBUFFER, s.renderbuffers[0]);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_R32UI, w, h);
        glBindRenderbuffer(GL_RENDERBUFFER, s.renderbuffers[1]);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT32F, w, h);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, s.renderbuffers[0]);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, s.renderbuffers[1]);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) throw std::runtime_error("The graphics card can't draw to a 32-bit depth buffer");
        s.width = w;
        s.height = h;
    }

    // Planes just around the mesh, as that makes the depth buffer more accurate. Cameras are outside it.
    const auto &R = c.cameraToWorld;
    const Vec3d right(R[0], R[3], R[6]), down(R[1], R[4], R[7]), forward(R[2], R[5], R[8]);
    const Vec3d offset = s.centre - centreOf(c);
    const double middle = forward.dot(offset);
    const double farthest = middle + 1.001 * s.radius, nearest = std::max(middle - 1.001 * s.radius, 1e-4 * s.radius);
    if (!(farthest > nearest)) {
        // It's all behind the camera.
        Raster empty;
        empty.triangle.assign(static_cast<size_t>(w) * static_cast<size_t>(h), -1);
        empty.inverseDepth.assign(empty.triangle.size(), 0.0);
        return empty;
    }
    // The window's depth is (1 + a + b / depth) / 2. Pixel centres are whole numbers for the camera, but halfway
    // between them for OpenGL. Its rows go up, but reading them back starts from the first. So row 0 is the top of the
    // image if y isn't flipped.
    const double a = (farthest + nearest) / (farthest - nearest), b = -2 * farthest * nearest / (farthest - nearest);
    Eigen::Matrix4d projection = Eigen::Matrix4d::Zero();
    projection(0, 0) = 2 * c.fx / w;
    projection(0, 2) = (2 * c.cx + 1) / w - 1;
    projection(1, 1) = 2 * c.fy / h;
    projection(1, 2) = (2 * c.cy + 1) / h - 1;
    projection(2, 2) = a;
    projection(2, 3) = b;
    projection(3, 2) = 1;
    Eigen::Matrix4d view = Eigen::Matrix4d::Identity();
    view.block<1, 3>(0, 0) = right.transpose();
    view.block<1, 3>(1, 0) = down.transpose();
    view.block<1, 3>(2, 0) = forward.transpose();
    view(0, 3) = right.dot(offset);
    view(1, 3) = down.dot(offset);
    view(2, 3) = middle;
    const Eigen::Matrix4f toClip = (projection * view).cast<float>();

    glViewport(0, 0, w, h);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    glDisable(GL_DITHER);
    glDisable(GL_MULTISAMPLE);
    glDisable(GL_SCISSOR_TEST);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
    const GLuint none[4] = {0, 0, 0, 0};
    const GLfloat far1 = 1.0f;
    glClearBufferuiv(GL_COLOR, 0, none);
    glClearBufferfv(GL_DEPTH, 0, &far1);
    glUseProgram(s.program);
    glUniformMatrix4fv(s.toClip, 1, GL_FALSE, toClip.data());
    glBindVertexArray(s.vertexArray);
    glDrawElements(GL_TRIANGLES, s.indexCount, GL_UNSIGNED_INT, nullptr);

    const size_t pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
    std::vector<GLuint> ids(pixels);
    std::vector<float> depths(pixels);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glReadPixels(0, 0, w, h, GL_RED_INTEGER, GL_UNSIGNED_INT, ids.data());
    glReadPixels(0, 0, w, h, GL_DEPTH_COMPONENT, GL_FLOAT, depths.data());
    if (glGetError() != GL_NO_ERROR) throw std::runtime_error("The graphics card couldn't draw a depth map");

    Raster raster;
    raster.triangle.resize(pixels);
    raster.inverseDepth.resize(pixels);
    for (size_t i = 0; i < pixels; i++) {
        raster.triangle[i] = static_cast<int>(ids[i]) - 1;
        raster.inverseDepth[i] = ids[i] == 0 ? 0.0 : (2.0 * depths[i] - 1 - a) / b;
    }
    return raster;
}
}  // namespace springls::tsdf_example
