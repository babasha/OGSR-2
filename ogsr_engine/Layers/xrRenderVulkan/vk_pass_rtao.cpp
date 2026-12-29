// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

// xrRenderVulkan — RTAO overlay pass. See vk_pass_rtao.h.
#include "stdafx.h"
#include "vk_render_view.h"
#include "vk_pass_rtao.h"
#include <cmath>
#include "vk_rt_dyn.h"             // RTDyn::TLAS — static instances + this frame's skeletons
#include "vk_rt_scene.h"
#include "vk_rt_world.h"
#include "CRender_Vulkan.h"
#include "vk_TreeManager.h"     // how far the wind moves the drawn leaves
#include "vk_DetailManager.h"
#include "vk_buffer.h"
#include "vk_descriptors.h"     // VK::MakeDescriptorSets
#include "vk_shaders.h"         // g_ShaderManager
#include "vk_fullscreen.h"      // shared fullscreen pipeline skeleton
#include "vk_rendering.h"       // VK::RenderingBuilder (this draw LOADs, unlike Fullscreen::DrawMRT)
#include "vk_command_buffer.h"  // CommandManager.GetCurrentFrame()
#include "vk_profiler.h"
#include "HW_Vulkan.h"
#include "../../xr_3da/device.h"   // RV().vCameraPosition — the ray origins are world-space

extern int ps_r_grass, ps_r_rtao_multiscale;
extern float ps_r_rtao_grass;
extern int   ps_r_rtao;
extern int   ps_r_rtao_contact;
extern int   ps_r_rtao_rays;
extern float ps_r_rtao_radius;
extern float ps_r_rtao_dist;
extern float ps_r_rtao_bias;
extern float ps_r_rtao_power;
extern float ps_r_rtao_temporal;
extern int   ps_r_rtao_adaptive;
extern int   ps_r_rtao_alpha;
extern float ps_r_rtao_falloff;    // (1 - t/R)^k hit weight; 0 = binary
extern int   ps_r_rtao_backface;   // skip opaque render back faces during traversal
extern float ps_r_ssao_strength;   // the consumer's exponent the shader pre-compensates for

namespace VK { namespace RTAOPass {

namespace {

constexpr u32 kFramesInFlight = CVulkanCommandManager::FRAMES_IN_FLIGHT;

// MUST match SSAOPass's raw targets — this pass draws into them.
constexpr VkFormat kAOFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kILFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

bool s_inited = false;
bool s_failed = false;

VkDescriptorSetLayout s_setLayout = VK_NULL_HANDLE;
VkDescriptorPool      s_pool      = VK_NULL_HANDLE;
VkDescriptorSet       s_sets[kFramesInFlight] = {};
VkPipelineLayout      s_layout    = VK_NULL_HANDLE;
VkPipeline            s_pipeMin   = VK_NULL_HANDLE;   // hybrid mode
VkPipeline            s_pipeOver  = VK_NULL_HANDLE;   // standalone mode

VkPipelineLayout s_contactLayout = VK_NULL_HANDLE;
VkPipeline s_contactPipe = VK_NULL_HANDLE;

float MaxReach()
{
    return ps_r_rtao_multiscale ? _max(ps_r_rtao_radius, _min(5.f, 2.f * ps_r_rtao_radius)) : ps_r_rtao_radius;
}

float SafeCutoff()
{
    const float drift = RV().vCameraPosition.distance_to(RTScene::Anchor());
    return _min(ps_r_rtao_dist, RTScene::Coverage() * 0.85f - drift - MaxReach());
}

struct RTAOPush {
    float camDir[4];     // xyz = forward, w = ray length (m)
    float camRightT[4];
    float camTopT[4];
    float zp[4];         // x = proj _33, y = proj _43, z = rays, w = normal-offset bias
    float res[4];
    float camPos[4];     // xyz = camera world position, w = cutoff distance
    float params[4];     // x = jitter phase, y = AO power, z = detail width, w = feature bits
    float shape[4];      // x = falloff exponent, y = 1 / consumer strength, z = grass weight, w = detail height
};
static_assert(sizeof(RTAOPush) == 128, "must match rtao.frag's PC block (128 = the guaranteed push-constant minimum)");

}   // anon namespace

bool Init(VkDescriptorSetLayout resolveLayout, VkFormat fullFormat)
{
    if (s_inited) return !s_failed;
    s_inited = true;

    if (!RTScene::Init()) { s_failed = true; return false; }   // no ray query on this device
    if (!g_ShaderManager) { s_failed = true; return false; }

    VkShaderModule vs = g_ShaderManager->Load("tonemap.vert.spv");   // shared fullscreen triangle
    VkShaderModule fs = g_ShaderManager->Load("rtao.frag.spv");
    if (vs == VK_NULL_HANDLE || fs == VK_NULL_HANDLE) {
        Msg("![VK RTAO] rtao.frag.spv missing — RTAO disabled");
        s_failed = true; return false;
    }

    // 0 = scene depth, 1 = normal G-buffer, 2 = TLAS.
    if (!VK::MakeDescriptorSets({ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // packed detail slots
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER }, // ground height
                                kFramesInFlight, s_setLayout, s_pool, s_sets,
                                VK_SHADER_STAGE_FRAGMENT_BIT, "RTAO")) {
        s_failed = true; return false;
    }

    VkPushConstantRange pcr{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, (u32)sizeof(RTAOPush) };
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    const VkDescriptorSetLayout layouts[] = {s_setLayout, RTWorld::TexSetLayout()};
    if (!layouts[1]) { s_failed = true; return false; }
    plci.setLayoutCount = 2; plci.pSetLayouts = layouts;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(VulkanHW.m_Device, &plci, nullptr, &s_layout) != VK_SUCCESS) {
        s_failed = true; return false;
    }

    // Target 0: MIN blend — the darker of (GTAO already in the attachment, RTAO
    // from this draw) survives, which is the compose rule stated in the header
    // and costs nothing (fixed-function). Target 1 (SSIL): alpha only, the
    // visibility past moving objects. The colour belongs to the GTAO pipeline.
    VkPipelineColorBlendAttachmentState minBlend{};
    minBlend.colorWriteMask      = Fullscreen::OpaqueAttachment().colorWriteMask;
    minBlend.blendEnable         = VK_TRUE;
    minBlend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    minBlend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    minBlend.colorBlendOp        = VK_BLEND_OP_MIN;
    minBlend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    minBlend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    minBlend.alphaBlendOp        = VK_BLEND_OP_MIN;

    const VkFormat fmts[2] = { kAOFormat, kILFormat };
    {
        const VkPipelineColorBlendAttachmentState blends[2] = { minBlend, Fullscreen::OpaqueAttachment(VK_COLOR_COMPONENT_A_BIT) };
        s_pipeMin = Fullscreen::CreatePipelineMRT(vs, fs, fmts, 2, s_layout, blends, "RTAO");
    }
    {
        const VkPipelineColorBlendAttachmentState blends[2] = {
            Fullscreen::OpaqueAttachment(), Fullscreen::OpaqueAttachment(VK_COLOR_COMPONENT_A_BIT) };
        s_pipeOver = Fullscreen::CreatePipelineMRT(vs, fs, fmts, 2, s_layout, blends, "RTAOdbg");
    }
    if (s_pipeMin == VK_NULL_HANDLE || s_pipeOver == VK_NULL_HANDLE) { s_failed = true; return false; }

    // Reuse the resolve inputs, the exact TLAS from Overlay and its cutout
    // texture array. No extra images, descriptor updates or fullscreen pass.
    if (VkShaderModule contact = g_ShaderManager->Load("ao_contact.frag.spv")) {
        const VkDescriptorSetLayout sets[] = {resolveLayout, s_setLayout, RTWorld::TexSetLayout()};
        plci.setLayoutCount = 3;
        plci.pSetLayouts = sets;
        if (vkCreatePipelineLayout(VulkanHW.m_Device, &plci, nullptr, &s_contactLayout) == VK_SUCCESS)
            s_contactPipe = Fullscreen::CreatePipeline(vs, contact, fullFormat, s_contactLayout,
                                                        Fullscreen::OpaqueAttachment(), "AO contacts");
    }
    if (!s_contactPipe) Msg("![VK RTAO] contact pipeline unavailable, using bilateral resolve");

    Msg("[VK RTAO] init OK (ray query, standalone/hybrid, alpha-tested cutouts)");
    return true;
}

void Destroy()
{
    if (VulkanHW.m_Device == VK_NULL_HANDLE) return;
    RTDyn::Destroy();   // its structures reference RTScene's, which SSAOPass frees right after this
    if (s_contactPipe) { vkDestroyPipeline(VulkanHW.m_Device, s_contactPipe, nullptr); s_contactPipe = VK_NULL_HANDLE; }
    if (s_contactLayout) { vkDestroyPipelineLayout(VulkanHW.m_Device, s_contactLayout, nullptr); s_contactLayout = VK_NULL_HANDLE; }
    if (s_pipeMin)   { vkDestroyPipeline(VulkanHW.m_Device, s_pipeMin, nullptr);   s_pipeMin = VK_NULL_HANDLE; }
    if (s_pipeOver)  { vkDestroyPipeline(VulkanHW.m_Device, s_pipeOver, nullptr);  s_pipeOver = VK_NULL_HANDLE; }
    if (s_layout)    { vkDestroyPipelineLayout(VulkanHW.m_Device, s_layout, nullptr); s_layout = VK_NULL_HANDLE; }
    if (s_pool)      { vkDestroyDescriptorPool(VulkanHW.m_Device, s_pool, nullptr); s_pool = VK_NULL_HANDLE; }
    if (s_setLayout) { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_setLayout, nullptr); s_setLayout = VK_NULL_HANDLE; }
    for (u32 i = 0; i < kFramesInFlight; ++i) {
        s_sets[i] = VK_NULL_HANDLE;
    }
    s_inited = false; s_failed = false;
}

bool Enabled()
{
    return ps_r_rtao != 0 && s_inited && !s_failed && RTScene::Ready() && RTScene::TLAS() &&
           SafeCutoff() > 1.f && RTScene::VertexBuffer() && RTScene::MaterialBuffer() &&
           RTScene::AlbedoBuffer() && RTWorld::TexSet();
}

void Overlay(VkCommandBuffer cmd, VkImageView aoView, VkImageView ilView, VkExtent2D extent,
             VkImageView depthView, VkImageView normalView, VkSampler sampNear,
             const ProjTerms& pt, float jitterPhase, bool hybrid, bool hasIL)
{
    // The dynamic module's TLAS carries the static instances too, so it is a
    // strict superset whenever it exists this frame (r_rt_dyn, skeletons on screen).
    const bool dyn = RTDyn::Ready();
    const VkAccelerationStructureKHR tlas = dyn ? RTDyn::TLAS() : RTScene::TLAS();
    if (tlas == VK_NULL_HANDLE) return;

    const u32 slot = CommandManager.GetCurrentFrame() % kFramesInFlight;

    const auto* dm = RImplementation.Details;
    const bool grass = ps_r_grass && ps_r_rtao_grass > 0.f && dm && dm->GrassCoverage() &&
        dm->GrassCoverage()->IsValid() && dm->GroundView() && dm->GroundSampler() &&
        dm->dtH.size_x && dm->dtH.size_z;
    // The static material buffers can rotate while a frame slot keeps its
    // dynamic TLAS. Refresh the complete set after that slot's fence.
    {
        VkDescriptorImageInfo depthI{ sampNear, depthView,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorImageInfo normI { sampNear, normalView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

        VkWriteDescriptorSetAccelerationStructureKHR asInfo{};
        asInfo.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
        asInfo.accelerationStructureCount = 1;
        asInfo.pAccelerationStructures    = &tlas;

        VkWriteDescriptorSet w[8]{};
        for (u32 i = 0; i < 8; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = s_sets[slot];
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
        }
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[0].pImageInfo = &depthI;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[1].pImageInfo = &normI;
        w[2].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR; w[2].pNext = &asInfo;
        VkDescriptorBufferInfo info[] = {
            {RTScene::VertexBuffer(), 0, VK_WHOLE_SIZE},
            {RTScene::MaterialBuffer(), 0, VK_WHOLE_SIZE},
            {RTScene::AlbedoBuffer(), 0, VK_WHOLE_SIZE},
            {grass ? dm->GrassCoverage()->GetHandle() : RTScene::MaterialBuffer(), 0, VK_WHOLE_SIZE},
        };
        for (u32 i = 0; i < 4; ++i) {
            w[i + 3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i + 3].pBufferInfo = &info[i];
        }
        const VkDescriptorImageInfo height = grass
            ? VkDescriptorImageInfo{dm->GroundSampler(), dm->GroundView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
            : depthI;
        w[7].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[7].pImageInfo = &height;
        vkUpdateDescriptorSets(VulkanHW.m_Device, 8, w, 0, nullptr);
    }

    RTAOPush push{};
    push.camDir[0] = pt.dir.x; push.camDir[1] = pt.dir.y; push.camDir[2] = pt.dir.z;
    push.camDir[3] = _max(0.05f, ps_r_rtao_radius);
    push.camRightT[0] = pt.right.x * pt.tanX; push.camRightT[1] = pt.right.y * pt.tanX;
    push.camRightT[2] = pt.right.z * pt.tanX; push.camRightT[3] = grass ? float(dm->dtH.offs_x) : 0.f;
    push.camTopT[0]   = pt.top.x * pt.tanY;   push.camTopT[1]   = pt.top.y * pt.tanY;
    push.camTopT[2]   = pt.top.z * pt.tanY;   push.camTopT[3]   = grass ? float(dm->dtH.offs_z) : 0.f;
    push.zp[0] = pt.p33;
    push.zp[1] = pt.p43;
    push.zp[2] = float(_max(1, _min(16, ps_r_rtao_rays)));
    push.zp[3] = ps_r_rtao_bias;
    // Independent additive rotations for elevation and range. Keep spatial mode fixed.
    const double frame = ps_r_rtao_temporal > 0.f ? double(RV().frameIndex) : 0.0;
    push.res[0] = float(std::fmod(frame * std::sqrt(2.0), 1.0));
    push.res[1] = float(std::fmod(frame * std::sqrt(3.0), 1.0));
    push.res[2] = 1.f / float(extent.width);
    push.res[3] = 1.f / float(extent.height);
    push.camPos[0] = RV().vCameraPosition.x;
    push.camPos[1] = RV().vCameraPosition.y;
    push.camPos[2] = RV().vCameraPosition.z;
    push.camPos[3] = SafeCutoff();
    push.params[0] = jitterPhase;
    push.params[1] = ps_r_rtao_power;
    const bool render = RTScene::UsingRenderGeometry();
    push.params[2] = grass ? float(dm->dtH.size_x) : 0.f;
    push.params[3] = float((render && ps_r_rtao_alpha ? 1 : 0) | (ps_r_rtao_adaptive ? 2 : 0) |
        (render ? 4 : 0) | (dyn ? 8 : 0) | (render && ps_r_rtao_backface ? 16 : 0) |
        (ps_r_rtao_multiscale ? 32 : 0));
    // How far the wind may hold a drawn leaf from its place in the ray world, cm.
    if (RImplementation.Trees)
        push.params[3] += 64.f * float(_min(iCeil(RImplementation.Trees->WindReach() * 100.f), 0xFFFF));
    push.shape[0]  = _max(0.f, ps_r_rtao_falloff);
    // The consumer applies pow(ao, SSAOPass::Strength() * r_ssao_strength) — the
    // shader writes pow(ao, 1/that) so the traced term arrives linear. Strength 0
    // means AO is off downstream; nothing to compensate.
    const float strength = SSAOPass::Strength() * ps_r_ssao_strength;
    push.shape[1]  = (strength > 0.01f) ? 1.f / strength : 1.f;
    push.shape[2] = grass ? ps_r_rtao_grass : 0.f;
    push.shape[3] = grass ? float(dm->dtH.size_z) : 0.f;
    static int lastGrass = -1;
    if (lastGrass != int(grass)) {
        lastGrass = int(grass);
        Msg("[VK RTAO] grass slots %.0fx%.0f, strength %.2f", push.params[2], push.shape[3], push.shape[2]);
    }

    const int zone = VK::Prof::ZoneBegin(cmd, "World/RTAO");
    RenderingBuilder rb(extent);
    rb.Color(aoView, hybrid ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE);
    rb.Color(ilView, hasIL ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR);
    rb.BeginPlain(cmd);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      hybrid ? s_pipeMin : s_pipeOver);
    const VkDescriptorSet sets[] = {s_sets[slot], RTWorld::TexSet()};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_layout, 0, 2, sets, 0, nullptr);
    vkCmdPushConstants(cmd, s_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);
    VK::Prof::ZoneEnd(cmd, zone);
}

bool UpsampleContacts(VkCommandBuffer cmd, VkImageView dst, VkExtent2D extent,
                      VkDescriptorSet resolveSet, SSAOPass::SSAOPush push)
{
    // Collision geometry can be centimetres away from the visible receiver.
    if (!ps_r_rtao_contact || !s_contactPipe || !RTScene::UsingRenderGeometry()) return false;
    const float strength = SSAOPass::Strength() * ps_r_ssao_strength;
    if (strength <= 0.01f) return false;
    const u32 slot = CommandManager.GetCurrentFrame() % kFramesInFlight;
    const VkDescriptorSet sets[] = {resolveSet, s_sets[slot], RTWorld::TexSet()};
    // These fields belong to the previous draws and are free at resolve time.
    push.filter[0] = _min(16.f, SafeCutoff());
    push.filter[1] = _min(0.30f, ps_r_rtao_radius);
    push.filter[2] = ps_r_rtao_power / strength;
    push.filter[3] = float(1 | (ps_r_rtao_alpha ? 2 : 0) | (RTDyn::Ready() ? 4 : 0));
    push.zp[2] = ps_r_rtao_backface ? 1.f : 0.f;
    push.zp[3] = _min(0.008f, ps_r_rtao_bias);

    RenderingBuilder rb(extent);
    rb.Color(dst, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
    rb.BeginPlain(cmd);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_contactPipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_contactLayout, 0, 3, sets, 0, nullptr);
    vkCmdPushConstants(cmd, s_contactLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);
    return true;
}

}}  // namespace VK::RTAOPass
