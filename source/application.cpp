#include "application.hpp"

#include <imgui.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numbers>
#include <vector>

namespace application {
namespace {

using graphics::internal::context;
constexpr int segments = 50;
constexpr float radians = std::numbers::pi_v<float> / 180.f;
constexpr float cameraDistance = 5.f;

struct Controls {
    bool perspective = true;
    float position[3]{};
    float rotation[3]{20.f, 0.f, -12.f};
    float scale[3]{1.f, 1.f, 1.f};
} controls;

// Column-major storage matches the default GLSL mat4 layout.
struct Mat4 {
    float col[4][4]{};
};
static_assert(sizeof(Mat4) == 64);

Mat4 identity() {
    Mat4 m{};
    for (int i = 0; i < 4; ++i) m.col[i][i] = 1.f;
    return m;
}

Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 result{};
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            for (int k = 0; k < 4; ++k)
                result.col[c][r] += a.col[k][r] * b.col[c][k];
    return result;
}

Mat4 translation(float x, float y, float z) {
    Mat4 m = identity();
    m.col[3][0] = x;
    m.col[3][1] = y;
    m.col[3][2] = z;
    return m;
}

Mat4 rotation(int axis, float degrees) {
    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
    const float s = std::sin(degrees * radians), c = std::cos(degrees * radians);
    Mat4 m = identity();
    m.col[u][u] = m.col[v][v] = c;
    m.col[u][v] = s;
    m.col[v][u] = -s;
    return m;
}

Mat4 projection(float aspect) {
    constexpr float nearPlane = 0.1f, farPlane = 50.f;
    const float focal = 1.f / std::tan(45.f * radians / 2.f);
    Mat4 m{};
    // Camera looks along -Z. Vulkan depth is [0,1] and framebuffer Y points down.
    if (controls.perspective) {
        m.col[0][0] = focal / aspect;
        m.col[1][1] = -focal;
        m.col[2][2] = farPlane / (nearPlane - farPlane);
        m.col[2][3] = -1.f;
        m.col[3][2] = nearPlane * m.col[2][2];
    } else {
        m.col[0][0] = focal / (cameraDistance * aspect);
        m.col[1][1] = -focal / cameraDistance;
        m.col[2][2] = 1.f / (nearPlane - farPlane);
        m.col[3][2] = nearPlane * m.col[2][2];
        m.col[3][3] = 1.f;
    }
    return m;
}

Mat4 sceneMatrix(VkExtent2D extent) {
    Mat4 scale = identity();
    for (int i = 0; i < 3; ++i) scale.col[i][i] = controls.scale[i];
    const auto& p = controls.position;
    const auto& r = controls.rotation;
    const Mat4 model = translation(p[0], p[1], p[2]) * rotation(2, r[2])
                     * rotation(1, r[1]) * rotation(0, r[0]) * scale;
    return projection(float(extent.width) / float(extent.height))
         * translation(0.f, 0.f, -cameraDistance) * model;
}

struct Vertex {
    std::array<float, 3> position, color;
};

constexpr int vertexCount = segments * 12; // Four triangles per sector.
VkBuffer vertexBuffer{};
VmaAllocation vertexAllocation{};
VkPipelineLayout layout{};
VkPipeline pipeline{};

bool createCylinder() {
    constexpr float halfHeight = 1.1f;
    std::array<Vertex, segments> upper{}, lower{};
    for (int i = 0; i < segments; ++i) {
        const float angle = 2.f * std::numbers::pi_v<float> * i / segments;
        const float x = std::cos(angle), z = std::sin(angle);
        // A fixed color gradient and distinct caps make the curved surface legible.
        const float shade = 0.70f + 0.25f * z - 0.15f * x;
        upper[i] = {{x, halfHeight, z}, {0.14f * shade, 0.65f * shade, 0.79f * shade}};
        lower[i] = upper[i];
        lower[i].position[1] = -halfHeight;
    }
    const Vertex topCenter{{0.f, halfHeight, 0.f}, {0.44f, 0.83f, 0.88f}};
    const Vertex baseCenter{{0.f, -halfHeight, 0.f}, {0.19f, 0.48f, 0.59f}};
    std::vector<Vertex> vertices;
    vertices.reserve(vertexCount);
    for (int i = 0; i < segments; ++i) {
        const int j = (i + 1) % segments;
        vertices.insert(vertices.end(), {
            upper[i], upper[j], lower[i], lower[i], upper[j], lower[j],
            topCenter, {upper[j].position, topCenter.color}, {upper[i].position, topCenter.color},
            baseCenter, {lower[i].position, baseCenter.color}, {lower[j].position, baseCenter.color}
        });
    }
    const VkDeviceSize size = vertices.size() * sizeof(Vertex);
    const VkBufferCreateInfo bufferInfo{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    const VmaAllocationCreateInfo allocInfo{
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO
    };
    VmaAllocationInfo memory{};
    if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocInfo, &vertexBuffer,
                        &vertexAllocation, &memory) != VK_SUCCESS) return false;
    std::memcpy(memory.pMappedData, vertices.data(), size);
    return vmaFlushAllocation(context.allocator, vertexAllocation, 0, size) == VK_SUCCESS;
}

VkShaderModule readShader(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = file.tellg();
    if (bytes <= 0 || bytes % 4 != 0) {
        std::cerr << "Cannot load " << path << ". Run from the Lab1 directory.\n";
        return VK_NULL_HANDLE;
    }
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(words.data()), bytes)) return VK_NULL_HANDLE;
    const VkShaderModuleCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = static_cast<size_t>(bytes), .pCode = words.data()
    };
    VkShaderModule module{};
    if (vkCreateShaderModule(context.device, &info, nullptr, &module) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return module;
}

bool createPipeline(VkShaderModule vert, VkShaderModule frag) {
    const VkPushConstantRange constants{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4)};
    const VkPipelineLayoutCreateInfo layoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &constants
    };
    if (vkCreatePipelineLayout(context.device, &layoutInfo, nullptr, &layout) != VK_SUCCESS)
        return false;
    const VkPipelineShaderStageCreateInfo stages[]{
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main"}
    };
    const VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription attributes[]{
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, color)}
    };
    const VkPipelineVertexInputStateCreateInfo input{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
        .vertexAttributeDescriptionCount = 2, .pVertexAttributeDescriptions = attributes
    };
    const VkPipelineInputAssemblyStateCreateInfo assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
    };
    const VkPipelineViewportStateCreateInfo viewport{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .scissorCount = 1
    };
    const VkPipelineRasterizationStateCreateInfo raster{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.f
    };
    const VkPipelineMultisampleStateCreateInfo samples{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT
    };
    const VkPipelineDepthStencilStateCreateInfo depth{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS
    };
    const VkPipelineColorBlendAttachmentState color{.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT};
    const VkPipelineColorBlendStateCreateInfo blend{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &color
    };
    const VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dynamic{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2, .pDynamicStates = states
    };
    const VkGraphicsPipelineCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages, .pVertexInputState = &input,
        .pInputAssemblyState = &assembly, .pViewportState = &viewport,
        .pRasterizationState = &raster, .pMultisampleState = &samples,
        .pDepthStencilState = &depth, .pColorBlendState = &blend, .pDynamicState = &dynamic,
        .layout = layout, .renderPass = context.render_pass
    };
    return vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &info,
                                     nullptr, &pipeline) == VK_SUCCESS;
}

void checkRecording(VkResult result) {
    if (result != VK_SUCCESS) {
        std::cerr << "Command buffer recording failed (" << result << ")\n";
        std::abort();
    }
}

} // namespace

bool initialize() {
    const auto vert = readShader("shaders/cylinder.vert.spv");
    const auto frag = readShader("shaders/cylinder.frag.spv");
    const bool ready = vert && frag && createCylinder() && createPipeline(vert, frag);
    vkDestroyShaderModule(context.device, frag, nullptr);
    vkDestroyShaderModule(context.device, vert, nullptr);
    if (!ready) shutdown();
    return ready;
}

void shutdown() {
    vkQueueWaitIdle(context.graphics_queue);
    vkDestroyPipeline(context.device, pipeline, nullptr);
    vkDestroyPipelineLayout(context.device, layout, nullptr);
    if (vertexBuffer) vmaDestroyBuffer(context.allocator, vertexBuffer, vertexAllocation);
}

void update(double) {
    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Lab 1 | Cylinder")) {
        if (ImGui::RadioButton("Perspective", controls.perspective)) controls.perspective = true;
        ImGui::SameLine();
        if (ImGui::RadioButton("Orthographic", !controls.perspective)) controls.perspective = false;
        ImGui::SliderFloat3("Position", controls.position, -2.f, 2.f, "%.2f");
        ImGui::SliderFloat3("Rotation (deg)", controls.rotation, -180.f, 180.f, "%.0f");
        ImGui::SliderFloat3("Scale", controls.scale, 0.2f, 2.f, "%.2f");
        if (ImGui::Button("Reset")) controls = Controls{};
    }
    ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
    const auto cmd = fd.command_buffer;
    const auto extent = context.swapchain_extent;
    if (!cmd || !fd.framebuffer) {
        std::cerr << "Frame acquisition failed\n";
        std::abort();
    }
    checkRecording(vkResetCommandBuffer(cmd, 0));
    const VkCommandBufferBeginInfo begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    checkRecording(vkBeginCommandBuffer(cmd, &begin));
    const VkClearValue clear[]{
        {.color = {.float32 = {0.03f, 0.045f, 0.07f, 1.f}}},
        {.depthStencil = {1.f, 0}}
    };
    const VkRect2D area{{0, 0}, extent};
    const VkRenderPassBeginInfo pass{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = context.render_pass, .framebuffer = fd.framebuffer,
        .renderArea = area, .clearValueCount = 2, .pClearValues = clear
    };
    vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport viewport{0.f, 0.f, float(extent.width), float(extent.height), 0.f, 1.f};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &area);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertexBuffer, &offset);
    const auto mvp = sceneMatrix(extent);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(mvp), &mvp);
    vkCmdDraw(cmd, vertexCount, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    checkRecording(vkEndCommandBuffer(cmd));
}

} // namespace application
