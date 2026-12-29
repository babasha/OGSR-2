// xrRenderVulkan — FSR 1 (EASU + RCAS). See vk_fsr1.h.
#include "stdafx.h"
#include "vk_fsr1.h"
#include "vk_dlss.h"           // Dlss::Enabled — the upscaler that wins
#include "vk_fsr.h"            // Fsr::Enabled / the shared quality scale
#include "vk_barriers.h"       // ImageBarrier
#include "vk_descriptors.h"    // MakeDescriptorSets, DescriptorWriter
#include "vk_fullscreen.h"     // Fullscreen::CreatePipeline / DrawSimple
#include "vk_image.h"          // CreateImage2D, ImageBuf
#include "vk_profiler.h"       // VK::Prof zones
#include "vk_shaders.h"        // g_ShaderManager
#include "vk_swapchain.h"      // Swapchain.m_Format
#include "HW_Vulkan.h"

extern int   ps_r_fsr1;
extern int   ps_r_fsr_quality;
extern float ps_r_fsr1_sharp;
extern int   ps_r_fsr1_avail;

namespace VK { namespace Fsr1 {

namespace {

struct EasuPush { float con0[4], con1[4], con2[4], con3[4]; };
struct RcasPush { float p0[4]; };

bool                  s_failed    = false;
VkDescriptorSetLayout s_setLayout = VK_NULL_HANDLE;
VkDescriptorPool      s_pool      = VK_NULL_HANDLE;
VkDescriptorSet       s_set[2]    = {};            // 0 = EASU reads the input, 1 = RCAS reads its source
VkPipelineLayout      s_layout    = VK_NULL_HANDLE;
VkPipeline            s_easu      = VK_NULL_HANDLE;
VkPipeline            s_rcas      = VK_NULL_HANDLE;
VkSampler             s_sampler   = VK_NULL_HANDLE;

ImageBuf   s_input;    // render res: the composite writes it
ImageBuf   s_upscaled; // display res: EASU writes it (absent at 1.0x)
VkExtent2D s_render  = { 0, 0 };
VkExtent2D s_display = { 0, 0 };

bool InitPipelines()
{
    if (s_easu) return true;
    if (s_failed) return false;
    s_failed = true;   // cleared at the end; a half-built pass must not retry every frame
    ps_r_fsr1_avail = 0;

    if (!g_ShaderManager) g_ShaderManager = xr_new<VK::CVulkanSPIRVLoader>();
    const VkShaderModule vs   = g_ShaderManager->Load("tonemap.vert.spv");
    const VkShaderModule easu = g_ShaderManager->Load("fsr1_easu.frag.spv");
    const VkShaderModule rcas = g_ShaderManager->Load("fsr1_rcas.frag.spv");
    if (!vs || !easu || !rcas) { Msg("![VK FSR1] shader load failed"); return false; }

    constexpr auto kTex = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    if (!VK::MakeDescriptorSets({ kTex }, 2, s_setLayout, s_pool, s_set, VK_SHADER_STAGE_FRAGMENT_BIT, "FSR1"))
        return false;

    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = VK_FILTER_LINEAR; si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(VulkanHW.m_Device, &si, nullptr, &s_sampler) != VK_SUCCESS) return false;

    VkPushConstantRange pcr{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(EasuPush) };
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1; plci.pSetLayouts = &s_setLayout;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(VulkanHW.m_Device, &plci, nullptr, &s_layout) != VK_SUCCESS) return false;

    s_easu = Fullscreen::CreatePipeline(vs, easu, Swapchain.m_Format, s_layout, Fullscreen::OpaqueAttachment(), "FSR1.EASU");
    s_rcas = Fullscreen::CreatePipeline(vs, rcas, Swapchain.m_Format, s_layout, Fullscreen::OpaqueAttachment(), "FSR1.RCAS");
    if (!s_easu || !s_rcas) return false;

    s_failed = false;
    ps_r_fsr1_avail = 1;
    return true;
}

bool MakeTarget(ImageBuf& t, VkExtent2D ext, const char* name)
{
    if (!VK::CreateImage2D(Swapchain.m_Format, ext,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, t.img, t.alloc, name))
        return false;
    t.view = VK::CreateImageView(t.img, Swapchain.m_Format);
    return t.view != VK_NULL_HANDLE;
}

bool EnsureTargets(VkExtent2D render, VkExtent2D display)
{
    if (s_input.view && render.width == s_render.width && render.height == s_render.height &&
        display.width == s_display.width && display.height == s_display.height)
        return true;

    // Frames in flight may still read the old targets and sets.
    VK_DeviceWaitIdleLocked();
    DestroyImageBuf(s_input);
    DestroyImageBuf(s_upscaled);
    const bool scaled = render.width != display.width || render.height != display.height;
    if (!MakeTarget(s_input, render, "FSR1.Input") || (scaled && !MakeTarget(s_upscaled, display, "FSR1.Upscaled"))) {
        DestroyImageBuf(s_input);
        DestroyImageBuf(s_upscaled);
        return false;
    }
    s_render = render; s_display = display;
    VK::DescriptorWriter(s_set[0]).ImageSampler(0, s_input.view, s_sampler).Flush();
    VK::DescriptorWriter(s_set[1]).ImageSampler(0, scaled ? s_upscaled.view : s_input.view, s_sampler).Flush();
    Msg("[VK FSR1] render %ux%u -> display %ux%u%s", render.width, render.height, display.width, display.height,
        scaled ? "" : " (1.0x: sharpen only)");
    return true;
}

// The targets are single images shared by the frames in flight, so each hand-over
// names the stages: the previous frame's read before this frame's write.
void ToAttachment(VkCommandBuffer cmd, VkImage img)
{
    ImageBarrier(cmd, img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
}

void ToSampled(VkCommandBuffer cmd, VkImage img)
{
    ImageBarrier(cmd, img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

} // namespace

bool Enabled() { return (ps_r_fsr1 != 0 || VK::Fsr::Holding() == VK::Fsr::Held::Fsr1) && !s_failed && !VK::Dlss::Enabled() && !VK::Fsr::Enabled(); }

void GetRenderExtent(u32 displayW, u32 displayH, u32& outW, u32& outH)
{
    outW = displayW; outH = displayH;
    static const float kScale[5] = { 1.0f, 1.5f, 1.7f, 2.0f, 3.0f };
    const float s = kScale[ps_r_fsr_quality < 0 ? 0 : (ps_r_fsr_quality > 4 ? 4 : ps_r_fsr_quality)];
    if (!Enabled() || s == 1.0f) return;
    // Even dimensions: the half-res scene passes halve this extent.
    outW = _max(64u, u32(float(displayW) / s + 0.5f)) & ~1u;
    outH = _max(64u, u32(float(displayH) / s + 0.5f)) & ~1u;
}

bool Upscaling() { return Enabled() && ps_r_fsr_quality > 0; }

VkImageView BeginInput(VkCommandBuffer cmd, VkExtent2D render, VkExtent2D display)
{
    if (!Enabled() || !InitPipelines() || !EnsureTargets(render, display)) return VK_NULL_HANDLE;
    ToAttachment(cmd, s_input.img);
    return s_input.view;
}

void Execute(VkCommandBuffer cmd, VkImageView dst, float dither)
{
    ToSampled(cmd, s_input.img);

    if (s_upscaled.view) {
        const int z = VK::Prof::ZoneBegin(cmd, "FSR1/EASU");
        const float iw = float(s_render.width), ih = float(s_render.height);
        const float sx = iw / float(s_display.width), sy = ih / float(s_display.height);
        const EasuPush push{
            { sx, sy, 0.5f * sx - 0.5f, 0.5f * sy - 0.5f },
            { 1.f / iw, 1.f / ih, 1.f / iw, -1.f / ih },
            { -1.f / iw, 2.f / ih, 1.f / iw, 2.f / ih },
            { 0.f, 4.f / ih, 0.f, 0.f } };
        ToAttachment(cmd, s_upscaled.img);
        Fullscreen::DrawSimple(cmd, s_upscaled.view, s_display, s_easu, s_layout, s_set[0], &push, sizeof(push));
        ToSampled(cmd, s_upscaled.img);
        VK::Prof::ZoneEnd(cmd, z);
    }

    const int z = VK::Prof::ZoneBegin(cmd, "FSR1/RCAS");
    // r_fsr1_sharp 1 = RCAS at full strength, 0 = off; in between it is AMD's
    // "stops" scale, two stops over the slider.
    const float sharp = _max(0.f, _min(1.f, ps_r_fsr1_sharp));
    const RcasPush push{ { sharp > 0.001f ? powf(2.f, -2.f * (1.f - sharp)) : 0.f, dither, 0.f, 0.f } };
    Fullscreen::DrawSimple(cmd, dst, s_display, s_rcas, s_layout, s_set[1], &push, sizeof(push));
    VK::Prof::ZoneEnd(cmd, z);
}

void Destroy()
{
    if (VulkanHW.m_Device == VK_NULL_HANDLE) return;
    DestroyImageBuf(s_input);
    DestroyImageBuf(s_upscaled);
    if (s_easu)      { vkDestroyPipeline(VulkanHW.m_Device, s_easu, nullptr); s_easu = VK_NULL_HANDLE; }
    if (s_rcas)      { vkDestroyPipeline(VulkanHW.m_Device, s_rcas, nullptr); s_rcas = VK_NULL_HANDLE; }
    if (s_layout)    { vkDestroyPipelineLayout(VulkanHW.m_Device, s_layout, nullptr); s_layout = VK_NULL_HANDLE; }
    if (s_sampler)   { vkDestroySampler(VulkanHW.m_Device, s_sampler, nullptr); s_sampler = VK_NULL_HANDLE; }
    if (s_pool)      { vkDestroyDescriptorPool(VulkanHW.m_Device, s_pool, nullptr); s_pool = VK_NULL_HANDLE; }
    if (s_setLayout) { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_setLayout, nullptr); s_setLayout = VK_NULL_HANDLE; }
    s_render = s_display = { 0, 0 };
    s_failed = false;
}

}} // namespace VK::Fsr1
