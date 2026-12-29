// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

#include "stdafx.h"
extern float ps_r_vol_smoke_inject;   // r_vol_smoke_inject (vk_console_min.cpp, global scope)
extern int ps_r_ptcl_mt, ps_r_core1_prio; // r_ptcl_mt, r_core1_prio (vk_console_min.cpp): billboards filled by a core-1 worker during the other prepares
#include "vk_render_view.h"
#include "vk_descriptors.h"     // VK::DescriptorWriter
#include "vk_rendering.h"     // VK::RenderingBuilder
#include "vk_profiler.h"   // TEMP VUID-hunt: VK::Prof::NameImage
#include "vk_pass_particles.h"
#include "CRender_Vulkan.h"        // RImplementation.ViewBase
#include "vk_color_space.h"   // ColorSpace::LinearizeRGB — smoke media albedo
#include "vk_image.h"      // VK::CreateImage2D / CreateImageView
#include "vk_Particles.h"
#include "vk_pass_shadow.h"       // SpotShadow_TileOfLight
#include "vk_pass_world.h"        // DynamicVisuals() / DynVisual
#include "vk_Visual.h"            // vkFVisual mesh access (glass pane re-draw)
#include "vk_world_material.h"    // WorldMaterial::isEmisAdd — glow halos skip refraction
#include "vk_shaders.h"
#include "vk_env_light.h"
#include "vk_compute_util.h"      // MakeDescriptorSets
#include "vk_lamp_rays.h"
#include "vk_pipeline_cache.h"   // RequestBuild
#include "vk_rt_dyn.h"
#include "vk_rt_scene.h"
#include "vk_texture.h"
#include "vk_buffer.h"
#include "vk_swapchain.h"
#include "vk_scene_color.h"       // HDR scene target format
#include "vk_command_buffer.h"    // CommandManager.GetCurrentFrame() / FRAMES_IN_FLIGHT
#include "../../xrCore/pinned_worker.h"   // sprite textures read off the frame (GetTextureSetAsync)
#include <unordered_set>
#include "vk_gfx_pipeline.h"      // VK::GfxPipelineBuilder
#include "vk_barriers.h"          // ImageBarrier — distort RT layout flips
#include "vk_framegraph.h"        // SceneDepthToReadOnly
#include "HW_Vulkan.h"
#include "vk_glass_frame.h"   // GlassFrame::Decode

#include "vk_light.h"              // Lights::CollectFrame — which lamps are torches
#include "vk_volumetrics.h"        // VK::Vol — froxel in-scatter probe (Stage-0 smoke lighting) + ProjTerms
#include "../xrRender/FVF.h"
#include "../../xrParticles/psystem.h"  // PAPI::Particle / ParticleManager — Stage-1 smoke media collect
#include "../../xr_3da/fmesh.h"   // MT_PARTICLE_EFFECT / MT_PARTICLE_GROUP
#include "../../xr_3da/device.h"  // RV().mFullTransform_hud2 — HUD-FOV projection

#include <optional>
#include <unordered_map>
#include <string>

// Stage-0 volumetric lighting knobs for smoke billboards (global scope — matches
// the C-linkage console symbols the other r_vol_* knobs use). strength 0 = off /
// old look; clamp bounds the per-froxel radiance added so smoke can't blow to white.
extern float ps_r_vol_smoke;
extern float ps_r_vol_smoke_clamp;
// Stage-1 VMS: near-range cutoff for injected smoke media (tied to the terrain detail
// bubble — capped at r__detail_radius so smoke media lives within the grass/terrain
// zone where the froxel grid is fine; far smoke stays billboard-only).
extern float ps_r_vol_smoke_dist;
extern float ps_r_vol_smoke_dist_full;   // inner full-quality radius (volumetric LOD)
extern int   ps_r__detail_radius;

namespace VK {

namespace {
    constexpr u32 kFramesInFlight = CVulkanCommandManager::FRAMES_IN_FLIGHT;

    // Particle vertex = FVF::LIT (24 bytes): vec3 pos, D3DCOLOR, vec2 uv.
    constexpr u32 kVtxStride = sizeof(float) * 3 + sizeof(u32) + sizeof(float) * 2;  // 24

    // Push block shared by the particle VS+FS (and, harmlessly, by the rain/wallmark
    // passes that reuse this layout — they only push the first 64 bytes). Must match
    // the PushConstants block in particle.vert/frag.glsl.
    struct ParticlePush {
        Fmatrix viewProj;        // 64  VS
        float   camPosNear[4];   // 16  VS — xyz cam pos, w = froxel near Z
        float   camDirLogFN[4];  // 16  VS — xyz cam forward, w = log2(far/near)
        float   volParams[4];    // 16  FS — x = probe strength, yz = 1/extent
        u32     torches[4];      // 16  VS of particle_lamps, FS — x = which of the first 32 lamps are torches
    };
    static_assert(sizeof(ParticlePush) == 128, "ParticlePush must match the shader push block");

    // Per-frame dynamic vertex ring (host-visible). 4 MB ≈ 174k verts ≈ 29k
    // particles per frame — far above any realistic on-screen count.
    constexpr VkDeviceSize kRingBytes = 4 * 1024 * 1024;
    constexpr u32          kRingVerts = (u32)(kRingBytes / kVtxStride);

    VkShaderModule   s_VS = VK_NULL_HANDLE;
    VkShaderModule   s_FS = VK_NULL_HANDLE;
    VkPipelineLayout s_Layout = VK_NULL_HANDLE;
    VkPipeline       s_Pipelines[PBM_COUNT] = {};   // lazy per blend mode
    VkShaderModule   s_SoftFS = VK_NULL_HANDLE;
    VkShaderModule   s_PuffFS = VK_NULL_HANDLE;     // the same without lit sheets
    VkPipeline       s_PuffPipe = VK_NULL_HANDLE;
    VkPipeline       s_SoftPipe = VK_NULL_HANDLE;   // smoke that thins out before a wall (vkCParticleEffect::Soft)
    // Scene depth in binding 1 of the volume sets, by Swapchain.m_DepthGeneration (0 = none): a depth
    // recreated for a new render size may get the same VkImageView value back.
    u32              s_VolBoundDepth[VK::Vol::kScatterBanks]{};
    VkDescriptorSetLayout s_SetLayout = VK_NULL_HANDLE;
    VkDescriptorPool s_Pool   = VK_NULL_HANDLE;
    VkSampler        s_Sampler = VK_NULL_HANDLE;

    // Set 1 — the froxel in-scatter volume (Stage-0 smoke lighting). One persistent
    // descriptor per scatter bank, selected by Vol::ScatterIndex() and rebound
    // if Vol ever regenerates. Bound for every particle draw because particle.frag
    // statically references it (the sample itself is gated on volParams.x).
    // Sentinel "no Vol generation bound yet" — != any real Vol::Generation() so the
    // first EnsureVolSet() always writes the descriptor.
    constexpr u32 kVolGenUnbound = 0xFFFFFFFFu;

    VkDescriptorSetLayout s_VolSetLayout = VK_NULL_HANDLE;
    // Lit smoke under lamp rays (PARTICLE_LAMPS): set 3 = the ray scene.
    VkDescriptorSetLayout s_SceneSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool      s_ScenePool = VK_NULL_HANDLE;
    VkDescriptorSet       s_SceneSet[kFramesInFlight]{};
    VkPipelineLayout      s_LampLayout = VK_NULL_HANDLE;
    VkPipeline            s_LampPipe = VK_NULL_HANDLE;
    bool                  s_LampFailed = false;
    std::atomic<bool>     s_LampBuilding{false};   // the background job owns s_LampPipe and s_LampFailed
    VkDescriptorSet       s_VolSet[VK::Vol::kScatterBanks]{}; // one immutable binding per scatter image
    u32                   s_VolBoundGen[VK::Vol::kScatterBanks] = { kVolGenUnbound, kVolGenUnbound, kVolGenUnbound, kVolGenUnbound };
    static_assert(VK::Vol::kScatterBanks == 4, "one unbound generation per bank above");
    VkDescriptorSet       s_LitSet = VK_NULL_HANDLE;   // Vol::SmokeLitView in the place of the scatter image
    u32                   s_LitBoundDepth = 0;   // depth generation, like s_VolBoundDepth
    u32                   s_LitBoundGen = kVolGenUnbound;
    // How much of the smoke the depth test let through: an occlusion query per frame slot, read
    // when the slot comes round again.
    struct SmokeSeen { u32 frame = 0, draws = 0, pixels = 0; };
    SmokeSeen   s_Seen[kFramesInFlight];
    VkQueryPool s_SeenPool = VK_NULL_HANDLE;
    u32         s_SmokeSeen = 0;   // the last frame with an answer "seen"

    CVulkanBuffer    s_Ring[kFramesInFlight];

    bool             s_Init = false;

    // Heat-haze distortion target (PBM_DISTORT): full-res RGBA8, neutral
    // (0.5, 0.5). Produced and consumed inside the same command buffer every
    // frame, so a single image is safe across frames-in-flight (same argument
    // as the bloom ping-pong). Created lazily on first distort sighting.
    VkImage          s_DistortImg   = VK_NULL_HANDLE;
    VmaAllocation    s_DistortAlloc = VK_NULL_HANDLE;
    VkImageView      s_DistortView  = VK_NULL_HANDLE;
    VkExtent2D       s_DistortExtent{};
    u32              s_DistortGen   = 0;
    bool             s_DistortFirst = true;        // image still UNDEFINED
    u32              s_DistortFrame = ~0u;
    VkPipeline       s_DistortPipe  = VK_NULL_HANDLE;
    // Wallmark variants: generic decals = MODULATE2X + wallmark.frag (R4
    // effects_wallmark.s parity); blood decals = alpha blend + the SSS
    // effects_wallmark_blood port (readable red on dark clothing).
    VkShaderModule   s_WallmarkFS   = VK_NULL_HANDLE;
    VkPipeline       s_WallmarkPipe = VK_NULL_HANDLE;
    VkShaderModule   s_BloodFS      = VK_NULL_HANDLE;
    VkPipeline       s_BloodPipe    = VK_NULL_HANDLE;
    VkPipeline       s_BloodFilmPipe = VK_NULL_HANDLE;
    bool             s_BloodFilmFailed = false;
    // Rain variants: splashes = shape from tex ALPHA (fx_rain rgb is a
    // refraction normal map); drop streaks = fully PROCEDURAL shape (the
    // fx_rain alpha reads ~0 through our loader) — see rain*.frag.glsl.
    VkShaderModule   s_RainFS       = VK_NULL_HANDLE;
    VkPipeline       s_RainPipe     = VK_NULL_HANDLE;
    VkShaderModule   s_RainDropFS   = VK_NULL_HANDLE;
    VkPipeline       s_RainDropPipe = VK_NULL_HANDLE;
    constexpr VkFormat kDistortFormat = VK_FORMAT_R8G8B8A8_UNORM;

    void DestroyDistortRT()
    {
        if (VulkanHW.m_Device == VK_NULL_HANDLE) return;
        if (s_DistortView) { vkDestroyImageView(VulkanHW.m_Device, s_DistortView, nullptr); s_DistortView = VK_NULL_HANDLE; }
        if (s_DistortImg) {
            VK::Vram::DestroyImage(VulkanHW.m_Allocator, s_DistortImg, s_DistortAlloc);
            s_DistortImg = VK_NULL_HANDLE;
            s_DistortAlloc = VK_NULL_HANDLE;
            ++s_DistortGen;
        }
        s_DistortExtent = {};
        s_DistortFirst  = true;
    }

    bool EnsureDistortRT(VkExtent2D extent)
    {
        if (s_DistortImg && extent.width == s_DistortExtent.width && extent.height == s_DistortExtent.height)
            return true;
        if (s_DistortImg) VK_DeviceWaitIdleLocked();   // resize can be deferred until the next effect
        DestroyDistortRT();
        if (!VK::CreateImage2D(kDistortFormat, extent,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                s_DistortImg, s_DistortAlloc, "Particle.Distort"))
            return false;
        s_DistortView = VK::CreateImageView(s_DistortImg, kDistortFormat);
        if (s_DistortView == VK_NULL_HANDLE) {
            DestroyDistortRT();
            return false;
        }
        s_DistortExtent = extent;
        s_DistortFirst  = true;
        ++s_DistortGen;
        Msg("[VK Particles] distort RT ready (%ux%u, gen %u)", extent.width, extent.height, s_DistortGen);
        return true;
    }

    // Sprite texture descriptor cache, keyed by texture name. Many effects share
    // a handful of textures (fire/smoke/sparks), so this bounds the pool.
    struct PTex { CVulkanTexture* tex = nullptr; VkDescriptorSet set = VK_NULL_HANDLE; };
    std::unordered_map<std::string, PTex> s_TexCache;

    void BlendFactors(EParticleBlendMode mode, VkBlendFactor& src, VkBlendFactor& dst)
    {
        switch (mode) {
        case PBM_SET:       src = VK_BLEND_FACTOR_ONE;       dst = VK_BLEND_FACTOR_ZERO;                break;
        case PBM_ADD:       src = VK_BLEND_FACTOR_ONE;       dst = VK_BLEND_FACTOR_ONE;                 break;
        case PBM_MUL:       src = VK_BLEND_FACTOR_DST_COLOR; dst = VK_BLEND_FACTOR_ZERO;                break;
        case PBM_MUL_2X:    src = VK_BLEND_FACTOR_DST_COLOR; dst = VK_BLEND_FACTOR_SRC_COLOR;           break;
        case PBM_ALPHA_ADD: src = VK_BLEND_FACTOR_SRC_ALPHA; dst = VK_BLEND_FACTOR_ONE;                 break;
        case PBM_BLEND:
        default:            src = VK_BLEND_FACTOR_SRC_ALPHA; dst = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA; break;
        }
    }

    // `distortTarget` builds the PBM_DISTORT variant: renders into the RGBA8
    // distortion buffer with standard alpha blending (sprite rg = UV offset
    // around neutral 0.5, alpha = haze mask) instead of the HDR scene target.
    // `fsOverride` swaps the fragment shader (wallmark.frag for decals).
    VkPipeline BuildPipeline(EParticleBlendMode mode, bool distortTarget = false,
                             VkShaderModule fsOverride = VK_NULL_HANDLE, VkShaderModule vsOverride = VK_NULL_HANDLE,
                             VkPipelineLayout layoutOverride = VK_NULL_HANDLE, bool film = false)
    {
        VkBlendFactor src, dst;
        if (distortTarget) { src = VK_BLEND_FACTOR_SRC_ALPHA; dst = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA; }
        else               BlendFactors(mode, src, dst);
        VkPipelineColorBlendAttachmentState ba{};
        ba.blendEnable         = VK_TRUE;
        ba.srcColorBlendFactor = src;
        ba.dstColorBlendFactor = dst;
        ba.colorBlendOp        = VK_BLEND_OP_ADD;
        ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        ba.alphaBlendOp        = VK_BLEND_OP_ADD;
        if (film) { ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE; ba.dstColorBlendFactor = VK_BLEND_FACTOR_SRC1_COLOR; }   // own light + what gets through
        ba.colorWriteMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                 VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

        // Billboards are double-sided (cull NONE, the builder default), occluded by
        // world geometry but transparent, so they test depth and never write it.
        return VK::GfxPipelineBuilder(layoutOverride ? layoutOverride : s_Layout)
            .Vert(vsOverride ? vsOverride : s_VS).Frag(fsOverride ? fsOverride : s_FS)
            .Binding(0, kVtxStride)
            .Attr(0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0)    // pos
            .Attr(1, 0, VK_FORMAT_B8G8R8A8_UNORM,   12)   // D3DCOLOR → logical RGBA
            .Attr(2, 0, VK_FORMAT_R32G32_SFLOAT,    16)   // uv
            .Depth(true, false)
            .ColorBlend(distortTarget ? kDistortFormat : VK::SceneColor::Format(), ba)
            .DepthTarget(Swapchain.m_DepthFormat)
            .Build("Particles blend=%d distort=%d", (int)mode, (int)distortTarget);
    }

    // (Re)point set 1 at Vol's scatter volume. Vol::Init runs before ParticlePass_Init
    // and creates the volume eagerly, so the view is valid here; this also rebinds if
    // Vol ever regenerates (Generation() bumps). No-op once bound for the current gen.
    void EnsureVolSet()
    {
        const u32 bank = VK::Vol::ScatterIndex();
        if (s_VolSet[bank] && Swapchain.m_DepthView && s_VolBoundDepth[bank] != Swapchain.m_DepthGeneration) {
            VK::DescriptorWriter(s_VolSet[bank]).ImageSampler(1, Swapchain.m_DepthView, s_Sampler, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL).Flush();
            s_VolBoundDepth[bank] = Swapchain.m_DepthGeneration;
        }
        if (!Vol::Ready()) return;
        const u32 gen = Vol::Generation();
        if (const VkImageView lit = Vol::SmokeLitView(); lit && s_LitSet) {
            if (s_LitBoundGen != gen) VK::DescriptorWriter(s_LitSet).ImageSampler(0, lit, Vol::GetSampler(), VK_IMAGE_LAYOUT_GENERAL).Flush();
            if (Swapchain.m_DepthView && s_LitBoundDepth != Swapchain.m_DepthGeneration)
                VK::DescriptorWriter(s_LitSet).ImageSampler(1, Swapchain.m_DepthView, s_Sampler, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL).Flush();
            s_LitBoundDepth = Swapchain.m_DepthGeneration;
            s_LitBoundGen = gen;
        }
        if (s_VolBoundGen[VK::Vol::ScatterIndex()] == gen) return;
        VkImageView view = Vol::GetScatterView();
        VkSampler   samp = Vol::GetSampler();
        if (!view || !samp || s_VolSet[VK::Vol::ScatterIndex()] == VK_NULL_HANDLE) return;
        VK::DescriptorWriter(s_VolSet[VK::Vol::ScatterIndex()]).ImageSampler(0, view, samp).Flush();
        s_VolBoundGen[VK::Vol::ScatterIndex()] = gen;
    }
}

bool ParticlePass_Init()
{
    if (s_Init) return true;

    if (!g_ShaderManager) g_ShaderManager = xr_new<VK::CVulkanSPIRVLoader>();
    s_VS = g_ShaderManager->Load("particle.vert.spv");
    s_FS = g_ShaderManager->Load("particle.frag.spv");
    if (s_VS == VK_NULL_HANDLE || s_FS == VK_NULL_HANDLE) {
        Msg("![VK Particles] failed to load particle shaders");
        return false;
    }
    s_SoftFS = g_ShaderManager->Load("particle_soft.frag.spv");
    s_PuffFS = g_ShaderManager->Load("particle_puff.frag.spv");

    // Set 0: binding 0 = sprite (combined image sampler, FS).
    {
        s_SetLayout = VK::MakeSetLayout({ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER },
                                        VK_SHADER_STAGE_FRAGMENT_BIT, "Particles.Sprite");
        if (s_SetLayout == VK_NULL_HANDLE) return false;
    }

    // Set 1: binding 0 = froxel scatter volume (combined image sampler, FS) — the
    // Stage-0 light probe; binding 1 = the scene depth. Always part of the layout; bound for every particle draw.
    {
        s_VolSetLayout = VK::MakeSetLayout({ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER },
                                           VK_SHADER_STAGE_FRAGMENT_BIT, "Particles.Vol");
        if (s_VolSetLayout == VK_NULL_HANDLE) return false;
    }

    // Pool — one set per unique sprite texture (~256 generous) + the scatter banks.
    {
        constexpr u32 kVolSets = VK::Vol::kScatterBanks + 1;   // and SmokeLitView
        constexpr u32 kMaxSets = 256 + kVolSets;
        VkDescriptorPoolSize ps{};
        ps.type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        ps.descriptorCount = kMaxSets + kVolSets;   // the scatter sets carry the scene depth too
        VkDescriptorPoolCreateInfo pci{};
        pci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pci.maxSets       = kMaxSets;
        pci.poolSizeCount = 1;
        pci.pPoolSizes    = &ps;
        if (vkCreateDescriptorPool(VulkanHW.m_Device, &pci, nullptr, &s_Pool) != VK_SUCCESS) {
            Msg("![VK Particles] CreateDescriptorPool failed");
            return false;
        }
    }

    {
        VkSamplerCreateInfo si{};
        si.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter    = VK_FILTER_LINEAR;
        si.minFilter    = VK_FILTER_LINEAR;
        si.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.minLod       = 0.0f;
        si.maxLod       = VK_LOD_CLAMP_NONE;
        if (vkCreateSampler(VulkanHW.m_Device, &si, nullptr, &s_Sampler) != VK_SUCCESS) {
            Msg("![VK Particles] CreateSampler failed");
            return false;
        }
    }

    // Set 2 supplies lighting. Rain and decals using the normal sprite
    // shader also need both extra sets and a zero probe strength.
    {
        VkDescriptorSetLayout sets[3] = { s_SetLayout, s_VolSetLayout, EnvLight::GetSetLayout() };
        VkPushConstantRange pc{};
        pc.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        pc.offset     = 0;
        pc.size       = sizeof(ParticlePush);
        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 3;
        plci.pSetLayouts            = sets;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pc;
        if (vkCreatePipelineLayout(VulkanHW.m_Device, &plci, nullptr, &s_Layout) != VK_SUCCESS) {
            Msg("![VK Particles] CreatePipelineLayout failed");
            return false;
        }
    }

    VkQueryPoolCreateInfo seen{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    seen.queryType  = VK_QUERY_TYPE_OCCLUSION;
    seen.queryCount = kFramesInFlight;
    if (vkCreateQueryPool(VulkanHW.m_Device, &seen, nullptr, &s_SeenPool) != VK_SUCCESS) s_SeenPool = VK_NULL_HANDLE;   // then smoke always counts as seen

    // Allocate the persistent descriptors. EnsureVolSet fills each on first use.
    {
        if (!VK::AllocSets(s_Pool, s_VolSetLayout, VK::Vol::kScatterBanks, s_VolSet, "Particles.Vol") ||
            !VK::AllocSets(s_Pool, s_VolSetLayout, 1, &s_LitSet, "Particles.SmokeLit")) {
            Msg("![VK Particles] vol set alloc failed");
            return false;
        }
        EnsureVolSet();
    }

    for (u32 i = 0; i < kFramesInFlight; ++i)
        s_Ring[i].Create(kRingBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST);

    s_Init = true;
    Msg("[VK Particles] Init OK (ring=%u verts/frame x%u, per-blend pipelines lazy)", kRingVerts, kFramesInFlight);
    return true;
}

namespace ParticlePass { static void FreeReadyTextures(); }

void ParticlePass_Destroy()
{
    if (VulkanHW.m_Device == VK_NULL_HANDLE) return;
    if (s_LampBuilding.load()) PipelineCache::StopBuilds();

    ParticlePass::FreeReadyTextures();
    for (auto& kv : s_TexCache) {
        if (kv.second.tex) { kv.second.tex->Destroy(); xr_delete(kv.second.tex); }
    }
    s_TexCache.clear();

    for (u32 i = 0; i < kFramesInFlight; ++i) s_Ring[i].Destroy();

    for (u32 i = 0; i < PBM_COUNT; ++i) {
        if (s_Pipelines[i]) { vkDestroyPipeline(VulkanHW.m_Device, s_Pipelines[i], nullptr); s_Pipelines[i] = VK_NULL_HANDLE; }
    }
    if (s_PuffPipe)     { vkDestroyPipeline(VulkanHW.m_Device, s_PuffPipe, nullptr); s_PuffPipe = VK_NULL_HANDLE; }
    if (s_SoftPipe)     { vkDestroyPipeline(VulkanHW.m_Device, s_SoftPipe, nullptr); s_SoftPipe = VK_NULL_HANDLE; }
    if (s_DistortPipe)  { vkDestroyPipeline(VulkanHW.m_Device, s_DistortPipe, nullptr); s_DistortPipe = VK_NULL_HANDLE; }
    if (s_WallmarkPipe) { vkDestroyPipeline(VulkanHW.m_Device, s_WallmarkPipe, nullptr); s_WallmarkPipe = VK_NULL_HANDLE; }
    if (s_BloodPipe)    { vkDestroyPipeline(VulkanHW.m_Device, s_BloodPipe, nullptr); s_BloodPipe = VK_NULL_HANDLE; }
    if (s_BloodFilmPipe) { vkDestroyPipeline(VulkanHW.m_Device, s_BloodFilmPipe, nullptr); s_BloodFilmPipe = VK_NULL_HANDLE; }
    s_BloodFilmFailed = false;
    if (s_RainPipe)     { vkDestroyPipeline(VulkanHW.m_Device, s_RainPipe, nullptr); s_RainPipe = VK_NULL_HANDLE; }
    if (s_RainDropPipe) { vkDestroyPipeline(VulkanHW.m_Device, s_RainDropPipe, nullptr); s_RainDropPipe = VK_NULL_HANDLE; }
    s_WallmarkFS = VK_NULL_HANDLE;
    s_BloodFS    = VK_NULL_HANDLE;
    s_RainFS     = VK_NULL_HANDLE;
    s_RainDropFS = VK_NULL_HANDLE;
    DestroyDistortRT();
    if (s_Layout)    { vkDestroyPipelineLayout(VulkanHW.m_Device, s_Layout, nullptr); s_Layout = VK_NULL_HANDLE; }
    if (s_Pool)      { vkDestroyDescriptorPool(VulkanHW.m_Device, s_Pool, nullptr); s_Pool = VK_NULL_HANDLE; }  // frees both volume sets
    std::fill(std::begin(s_VolSet), std::end(s_VolSet), VkDescriptorSet(VK_NULL_HANDLE));
    std::fill(std::begin(s_VolBoundGen), std::end(s_VolBoundGen), kVolGenUnbound);
    s_LitSet = VK_NULL_HANDLE; s_LitBoundDepth = 0; s_LitBoundGen = kVolGenUnbound;
    std::fill(std::begin(s_Seen), std::end(s_Seen), SmokeSeen{});
    s_SmokeSeen = 0;
    if (s_SeenPool) { vkDestroyQueryPool(VulkanHW.m_Device, s_SeenPool, nullptr); s_SeenPool = VK_NULL_HANDLE; }
    std::fill(std::begin(s_VolBoundDepth), std::end(s_VolBoundDepth), 0u);
    if (s_Sampler)   { vkDestroySampler(VulkanHW.m_Device, s_Sampler, nullptr); s_Sampler = VK_NULL_HANDLE; }
    if (s_SetLayout) { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_SetLayout, nullptr); s_SetLayout = VK_NULL_HANDLE; }
    if (s_LampPipe) { vkDestroyPipeline(VulkanHW.m_Device, s_LampPipe, nullptr); s_LampPipe = VK_NULL_HANDLE; }
    if (s_LampLayout) { vkDestroyPipelineLayout(VulkanHW.m_Device, s_LampLayout, nullptr); s_LampLayout = VK_NULL_HANDLE; }
    if (s_ScenePool) { vkDestroyDescriptorPool(VulkanHW.m_Device, s_ScenePool, nullptr); s_ScenePool = VK_NULL_HANDLE; }
    if (s_SceneSetLayout) { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_SceneSetLayout, nullptr); s_SceneSetLayout = VK_NULL_HANDLE; }
    s_LampFailed = false;
    if (s_VolSetLayout) { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_VolSetLayout, nullptr); s_VolSetLayout = VK_NULL_HANDLE; }
    s_VS = s_FS = s_SoftFS = s_PuffFS = VK_NULL_HANDLE;
    s_Init = false;
}

namespace ParticlePass {

bool             Ready()      { return s_Init; }
VkPipelineLayout GetLayout()  { return s_Layout; }

VkPipeline GetPipeline(EParticleBlendMode mode)
{
    if (!s_Init || mode < 0 || mode >= PBM_COUNT) return VK_NULL_HANDLE;
    if (mode == PBM_DISTORT) return VK_NULL_HANDLE;       // own pass — see Pass_Particles phase 3
    if (s_Pipelines[mode] == VK_NULL_HANDLE)
        s_Pipelines[mode] = BuildPipeline(mode);
    return s_Pipelines[mode];
}

// Unlit overlays can also use the particle shader (lightning or a missing decal shader).
bool BindOverlayInputs(VkCommandBuffer cmd, VkPipeline pipe, const Fmatrix& vp)
{
    if (!pipe) return false;
    if (pipe != s_Pipelines[PBM_ADD] && pipe != s_Pipelines[PBM_BLEND]) return true;
    const VkDescriptorSet lighting = EnvLight::GetCurrentSet();
    if (!lighting || !Vol::Ready()) return false;
    EnsureVolSet();
    const u32 bank = Vol::ScatterIndex();
    if (s_VolBoundGen[bank] != Vol::Generation()) return false;
    const VkDescriptorSet sets[] = { s_VolSet[bank], lighting };
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_Layout, 1, 2, sets, 0, nullptr);
    ParticlePush push{};
    push.viewProj = vp;
    vkCmdPushConstants(cmd, s_Layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0, sizeof(push), &push);
    return true;
}

bool HasSoft() { return s_SoftFS != VK_NULL_HANDLE; }

static VkPipeline GetSoftPipeline(bool sheet)
{
    if (!sheet && s_PuffFS) {
        if (!s_PuffPipe) s_PuffPipe = BuildPipeline(PBM_BLEND, false, s_PuffFS);
        return s_PuffPipe;
    }
    if (!s_SoftPipe && s_SoftFS) s_SoftPipe = BuildPipeline(PBM_BLEND, false, s_SoftFS);
    return s_SoftPipe;
}

// Alpha-blended smoke under lamp rays: lit sheets, and puffs that a torch may reach. Null: no rays this frame. Binds set 3.
VkPipeline GetLampPipeline(VkCommandBuffer cmd)
{
    // Built alongside the lamp rays, to be ready about when they are.
    if (!s_Init || s_LampBuilding.load() || s_LampFailed || !(LampRays::Active() || LampRays::Building())) return VK_NULL_HANDLE;
    const auto scene = RTDyn::Ready() ? RTDyn::TLAS() : RTScene::TLAS();
    if (!scene) return VK_NULL_HANDLE;
    if (!s_LampLayout) {
        s_LampFailed = true;
        constexpr auto kScene = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        if (!VK::MakeDescriptorSets({ kScene, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER }, kFramesInFlight, s_SceneSetLayout, s_ScenePool, s_SceneSet,
                                    VK_SHADER_STAGE_VERTEX_BIT, "Particles.Scene")) return VK_NULL_HANDLE;
        const VkDescriptorSetLayout sets[] = { s_SetLayout, s_VolSetLayout, EnvLight::GetSetLayout(), s_SceneSetLayout };
        VkPushConstantRange pc{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ParticlePush) };
        VkPipelineLayoutCreateInfo ci{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        ci.setLayoutCount = 4; ci.pSetLayouts = sets;
        ci.pushConstantRangeCount = 1; ci.pPushConstantRanges = &pc;
        if (vkCreatePipelineLayout(VulkanHW.m_Device, &ci, nullptr, &s_LampLayout) != VK_SUCCESS) return VK_NULL_HANDLE;
        s_LampFailed = false;
    }
    if (!s_LampPipe) {
        PipelineCache::RequestBuild(s_LampBuilding, [] {
            const VkShaderModule vs = g_ShaderManager->Load("particle_lamps.vert.spv"), fs = g_ShaderManager->Load("particle_lamps.frag.spv");
            if (vs && fs) s_LampPipe = BuildPipeline(PBM_BLEND, false, fs, vs, s_LampLayout);
            s_LampFailed = !s_LampPipe;
        });
        if (s_LampBuilding.load() || s_LampFailed) return VK_NULL_HANDLE;
    }
    if (!LampRays::Active()) return VK_NULL_HANDLE;
    const VkDescriptorSet set = s_SceneSet[CommandManager.GetCurrentFrame() % kFramesInFlight];
    VkWriteDescriptorSetAccelerationStructureKHR as{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR };
    as.accelerationStructureCount = 1; as.pAccelerationStructures = &scene;
    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &as };
    write.dstSet = set; write.descriptorCount = 1; write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    // The vertices themselves: a corner finds the centre of its puff there.
    const VkDescriptorBufferInfo quads{ s_Ring[CommandManager.GetCurrentFrame()].GetHandle(), 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet writes[2] = { write, { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET } };
    writes[1].dstSet = set; writes[1].dstBinding = 1; writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[1].pBufferInfo = &quads;
    vkUpdateDescriptorSets(VulkanHW.m_Device, 2, writes, 0, nullptr);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_LampLayout, 3, 1, &set, 0, nullptr);
    return s_LampPipe;
}

VkImageView GetDistortView()      { return s_DistortView; }
bool DistortActive() { return s_DistortView && !s_DistortFirst && s_DistortFrame == RV().frameIndex; }
u32         DistortGeneration()   { return s_DistortGen; }

VkPipeline GetWallmarkPipeline()
{
    if (!s_Init) return VK_NULL_HANDLE;
    if (s_WallmarkPipe == VK_NULL_HANDLE) {
        if (s_WallmarkFS == VK_NULL_HANDLE && g_ShaderManager)
            s_WallmarkFS = g_ShaderManager->Load("wallmark.frag.spv");
        if (s_WallmarkFS == VK_NULL_HANDLE)
            return GetPipeline(PBM_BLEND);      // shader missing — plain blend fallback
        // MODULATE2X like R4's effects_wallmark.s — wm_* textures are authored
        // for multiply blending (neutral-grey backgrounds, junk alpha).
        s_WallmarkPipe = BuildPipeline(PBM_MUL_2X, /*distortTarget*/ false, s_WallmarkFS);
    }
    return s_WallmarkPipe;
}

VkPipeline GetRainPipeline()
{
    if (!s_Init) return VK_NULL_HANDLE;
    if (s_RainPipe == VK_NULL_HANDLE) {
        if (s_RainFS == VK_NULL_HANDLE && g_ShaderManager)
            s_RainFS = g_ShaderManager->Load("rain.frag.spv");
        if (s_RainFS == VK_NULL_HANDLE)
            return GetPipeline(PBM_BLEND);      // shader missing — plain blend fallback
        // Alpha blend; shape from tex.a only — the fx_rain rgb is a refraction
        // normal map, not a colour sprite (see rain.frag.glsl).
        s_RainPipe = BuildPipeline(PBM_BLEND, /*distortTarget*/ false, s_RainFS);
    }
    return s_RainPipe;
}

VkPipeline GetRainDropPipeline()
{
    if (!s_Init) return VK_NULL_HANDLE;
    if (s_RainDropPipe == VK_NULL_HANDLE) {
        if (s_RainDropFS == VK_NULL_HANDLE && g_ShaderManager)
            s_RainDropFS = g_ShaderManager->Load("rain_drop.frag.spv");
        if (s_RainDropFS == VK_NULL_HANDLE)
            return GetRainPipeline();           // shader missing — tex-alpha fallback
        // ALPHA_ADD: the SSFX drop is refracted-background + hemi lift — its
        // net effect over the backdrop is a faint ADDITIVE glint, not a
        // painted-over streak (alpha blend read as "ливень"/tracers).
        s_RainDropPipe = BuildPipeline(PBM_ALPHA_ADD, /*distortTarget*/ false, s_RainDropFS);
    }
    return s_RainDropPipe;
}

VkPipeline GetBloodWallmarkPipeline()
{
    if (!s_Init) return VK_NULL_HANDLE;
    if (s_BloodPipe == VK_NULL_HANDLE) {
        if (s_BloodFS == VK_NULL_HANDLE && g_ShaderManager)
            s_BloodFS = g_ShaderManager->Load("wallmark_blood.frag.spv");
        if (s_BloodFS == VK_NULL_HANDLE)
            return GetWallmarkPipeline();       // shader missing — generic decal fallback
        s_BloodPipe = BuildPipeline(PBM_BLEND, /*distortTarget*/ false, s_BloodFS);
    }
    return s_BloodPipe;
}

VkPipeline GetBloodFilmPipeline()
{
    if (!s_Init || s_BloodFilmFailed || !VulkanHW.m_bDualSourceBlend) return VK_NULL_HANDLE;
    if (!s_BloodFilmPipe) {
        const VkShaderModule fs = g_ShaderManager ? g_ShaderManager->Load("blood_film.frag.spv") : VK_NULL_HANDLE;
        if (fs) s_BloodFilmPipe = BuildPipeline(PBM_BLEND, false, fs, VK_NULL_HANDLE, VK_NULL_HANDLE, true);
        s_BloodFilmFailed = !s_BloodFilmPipe;
    }
    return s_BloodFilmPipe;
}

// Two-slot pipeline: the cache is reached from the main thread (extract: particle texture resolve) AND the render thread
// (rain, wallmarks, GPU particles) at the same time; a miss loads a DDS and allocates a descriptor set.
static std::recursive_mutex s_TexMx;

// Normalize legacy particle texture names (matches the DX texture loader):
// defs may carry a comma-separated list (base texture = the FIRST entry)
// and a .tga/.bmp source extension — the cooked asset on disk is .dds
// ('pfx\pfx_flame_01.tga' → 'pfx\pfx_flame_01.dds'). False = no such file.
static bool ResolveSpritePath(const char* texture_name, string_path& full)
{
    string_path nm;
    xr_strcpy(nm, texture_name);
    if (char* comma = strchr(nm, ','))
        *comma = 0;
    if (char* dot = strrchr(nm, '.')) {
        const char* sep1 = strrchr(nm, '\\');
        const char* sep2 = strrchr(nm, '/');
        const char* sep  = (sep1 > sep2) ? sep1 : sep2;
        if (!sep || dot > sep)   // only strip a real extension, not a dotted folder
            *dot = 0;
    }

    // Resolve "$game_textures$\<name>.dds".
    string_path leaf;
    xr_sprintf(leaf, "%s.dds", nm);
    FS.update_path(full, "$game_textures$", leaf);
    return !!FS.exist(full);
}

// The top mip of a sprite picture, or the first whose frame (a part frameU x frameV of it) is no wider than 64 texels.
// Returns 1-3 for BC1-BC3, 4 for BGRA8, 0 when it cannot be read.
static int ReadSprite(const char* full, GlassFrame::Picture& pic, bool colour, float frameU = 0.f, float frameV = 0.f)
{
    IReader* F = FS.r_open(full);
    if (!F) return 0;
    const u8* d = static_cast<const u8*>(F->pointer());
    const u8* end = d + F->length();
    int kind = 0;
    if (F->length() >= 132 && !memcmp(d, "DDS ", 4)) {
        u32 h, w, mips, cc, bits, dx;
        memcpy(&h, d + 12, 4); memcpy(&w, d + 16, 4); memcpy(&mips, d + 28, 4);
        memcpy(&cc, d + 84, 4); memcpy(&bits, d + 88, 4); memcpy(&dx, d + 128, 4);
        kind = cc == 0x31545844u ? 1 : cc == 0x33545844u ? 2 : cc == 0x35545844u ? 3 : !cc && bits == 32 ? 4 : 0;
        const bool dx10 = cc == 0x30315844u;
        if (dx10) kind = end - d < 148 ? 0 : dx == 71 || dx == 72 ? 1 : dx == 74 || dx == 75 ? 2 : dx == 77 || dx == 78 ? 3 : 0;
        d += dx10 ? 148 : 128;
        w = _max(1u, w); h = _max(1u, h);
        auto bytes = [&] { return kind == 4 ? size_t(w) * h * 4 : size_t((w + 3) / 4) * ((h + 3) / 4) * (kind == 1 ? 8 : 16); };
        for (; mips > 1 && _min(w * frameU, h * frameV) > 64.f && bytes() < size_t(end - d); --mips) {
            d += bytes();
            w = _max(1u, w / 2); h = _max(1u, h / 2);
        }
        if (bytes() > size_t(end - d)) kind = 0;
        if (kind == 4) {
            pic.w = w; pic.h = h; pic.a.resize(size_t(w) * h); pic.c.resize(colour ? pic.a.size() : 0);
            for (size_t i = 0; i < pic.a.size(); ++i, d += 4) {
                pic.a[i] = d[3];
                if (colour) pic.c[i].set(d[2] / 255.f, d[1] / 255.f, d[0] / 255.f);
            }
        } else if (kind) GlassFrame::Decode(d, kind == 1 ? 8 : 16, kind == 3, w, h, pic, colour);
    }
    FS.r_close(F);
    return kind;
}

// Where the light of an additive sprite is inside its square, averaged over the frames
// of the picture: a flame fills a part of it, the rest is black. BC1-BC3; anything else
// counts as evenly bright.
static SpriteShape ReadSpriteShape(const char* texture_name, float frameU, float frameV, bool alpha)
{
    SpriteShape out;
    string_path full;
    GlassFrame::Picture pic;
    const int kind = ResolveSpritePath(texture_name, full) ? ReadSprite(full, pic, true, frameU, frameV) : 0;
    if (!kind || kind == 4) return out;
    double sum = 0, mean[2] = {}, square[2] = {};
    for (u32 y = 0; y < pic.h; ++y) for (u32 x = 0; x < pic.w; ++x) {
        const size_t i = size_t(y) * pic.w + x;
        float c[3] = { pic.c[i].x, pic.c[i].y, pic.c[i].z };
        ColorSpace::LinearizeRGB(c);
        const double v = (0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]) * (alpha && kind != 1 ? pic.fine[i] / 255.f : 1.f);
        const double at[2] = { fmod((x + 0.5) / (pic.w * frameU), 1.0) - 0.5, 0.5 - fmod((y + 0.5) / (pic.h * frameV), 1.0) };
        sum += v;
        for (int k = 0; k < 2; ++k) { mean[k] += v * at[k]; square[k] += v * at[k] * at[k]; }
    }
    if (sum <= 0) return out;
    out.light = float(sum / (double(pic.w) * pic.h));
    for (int k = 0; k < 2; ++k) {
        out.mean[k] = float(mean[k] / sum);
        out.var[k] = float(_max(0.0, square[k] / sum - mean[k] * mean[k] / (sum * sum)));
    }
    return out;
}

// Reads the pictures of particles, one after another, off the frame.
static PinnedWorker& TexWorker()
{
    static PinnedWorker* worker = new PinnedWorker(2, 0x3B);
    return *worker;
}

bool GetSpriteShape(const char* texture_name, float frameU, float frameV, bool alpha, SpriteShape& out)
{
    static std::mutex mx;
    static std::unordered_map<std::string, std::optional<SpriteShape>> cache;   // empty: being read
    string512 key;
    xr_sprintf(key, "%s|%.4f|%.4f|%d", texture_name, frameU, frameV, int(alpha));
    std::lock_guard<std::mutex> lock(mx);
    const auto [it, asked] = cache.try_emplace(key);
    if (asked)
        TexWorker().Run([&shape = it->second, name = std::string(texture_name), frameU, frameV, alpha] {
            const SpriteShape read = ReadSpriteShape(name.c_str(), frameU, frameV, alpha);
            std::lock_guard<std::mutex> lock(mx);
            shape = read;
        });
    if (it->second) out = *it->second;
    return it->second.has_value();
}

// Of the pictures the game draws with blending, 74-100 % of a solid thing is opaque and at most 51 % of smoke, dust
// and fire. A picture without a clear texel is a strip of light or a wire. BC2, BC3 and BGRA8, the top mip: smaller ones blur.
// Fire: warm and bright over 5 % and more of what is seen; smoke and dust have no such texel.
bool SolidSprite(const char* texture_name, bool* burns)
{
    struct Kind { bool solid, burns; };
    static std::mutex mx;
    static std::unordered_map<std::string, Kind> cache;
    auto tell = [&](const Kind& k) { if (burns) *burns = k.burns; return k.solid; };
    {
        std::lock_guard<std::mutex> lock(mx);
        if (const auto it = cache.find(texture_name); it != cache.end()) return tell(it->second);
    }

    string_path full;
    GlassFrame::Picture pic;
    size_t seen = 0, opaque = 0, warm = 0;
    const int format = ResolveSpritePath(texture_name, full) ? ReadSprite(full, pic, true) : 0;
    if (format)
        for (size_t i = 0; i < pic.a.size(); ++i) {
            if (pic.a[i] <= 8) continue;
            ++seen; opaque += pic.a[i] >= 230;
            warm += pic.c[i].x > 0.6f && pic.c[i].x > pic.c[i].z + 0.25f;
        }
    const Kind kind{ format > 1 && seen && seen * 50 < pic.a.size() * 49 && opaque * 10 >= seen * 7, warm * 20 >= seen && warm };
    std::lock_guard<std::mutex> lock(mx);
    return tell(cache[texture_name] = kind);
}

// A blood mark as a layer, made once while its picture loads: r = how high the blood stands (0 at the rim, 1 a
// few fingers inside, so small drops stay thin), g = how dark it was painted, a = the shape. The pictures are
// black and white in alpha and half of them have no mips, so the chain is made here too.
// Null: a format this does not read, the caller keeps the plain picture.
constexpr char kFilmKey[] = "film:";
static std::mutex s_DenseMx;
static std::unordered_map<std::string, xr_vector<Fvector2>> s_Dense;   // by file: where the blood stands deepest, uv
static CVulkanTexture* BuildBloodFilm(const char* full)
{
    CVulkanTexture* tex = nullptr;
    do {
        GlassFrame::Picture pic;
        if (ReadSprite(full, pic, true) < 3) break;
        const u32 w = pic.w, h = pic.h;
        if (w < 8 || h < 8 || w > 2048 || h > 2048) break;
        // Distance to the rim in pixels: two sweeps over the neighbours already done.
        const int W = int(w), H = int(h);
        xr_vector<float> rim(size_t(w) * h);
        for (size_t i = 0; i < rim.size(); ++i) rim[i] = pic.a[i] > 127 ? 1e6f : 0.f;
        auto at = [&](int x, int y) { return x < 0 || y < 0 || x >= W || y >= H ? 0.f : rim[size_t(y) * w + x]; };
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x)
            rim[size_t(y) * w + x] = _min(at(x, y), _min(_min(at(x - 1, y), at(x, y - 1)) + 1.f, _min(at(x - 1, y - 1), at(x + 1, y - 1)) + 1.4142f));
        for (int y = H - 1; y >= 0; --y) for (int x = W - 1; x >= 0; --x)
            rim[size_t(y) * w + x] = _min(at(x, y), _min(_min(at(x + 1, y), at(x, y + 1)) + 1.f, _min(at(x + 1, y + 1), at(x - 1, y + 1)) + 1.4142f));

        xr_vector<float> now(size_t(w) * h * 3), half;   // height, paint, shape
        const float full_ = 0.05f * float(_min(w, h));
        for (size_t i = 0; i < rim.size(); ++i) {
            float c[3] = { pic.c[i].x, pic.c[i].y, pic.c[i].z };
            ColorSpace::LinearizeRGB(c);
            const float lum = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
            const float t = _min(rim[i] / full_, 1.f);
            now[i * 3] = t * t * (3.f - 2.f * t);
            now[i * 3 + 1] = 1.f - clampr(log2f(_max(lum, 1e-5f) / 0.003f) * 0.25f, 0.f, 1.f);   // 0.003 .. 0.05
            now[i * 3 + 2] = pic.a[i] / 255.f;
        }
        // Where a run would start: the deepest point of every cell of an 8x8 grid that is deep enough.
        xr_vector<Fvector2> dense;
        for (u32 cy = 0; cy < 8; ++cy) for (u32 cx = 0; cx < 8; ++cx) {
            float best = 0.75f; Fvector2 uv{};
            for (u32 y = cy * h / 8; y < (cy + 1) * h / 8; ++y) for (u32 x = cx * w / 8; x < (cx + 1) * w / 8; ++x) {
                const float v = now[(size_t(y) * w + x) * 3] * (0.7f + 0.3f * now[(size_t(y) * w + x) * 3 + 1]);
                if (v > best) { best = v; uv.set((float(x) + .5f) / float(w), (float(y) + .5f) / float(h)); }
            }
            if (best > 0.75f) dense.push_back(uv);
        }
        { std::lock_guard<std::mutex> lk(s_DenseMx); s_Dense[full] = std::move(dense); }

        xr_vector<u8> data;
        u32 made = 0;
        for (u32 mw = w, mh = h;;) {
            for (size_t i = 0; i < now.size(); i += 3)
                for (const float v : { now[i], now[i + 1], 0.f, now[i + 2] }) data.push_back(u8(v * 255.f + .5f));
            ++made;
            if (mw == 1 && mh == 1) break;
            const u32 hw = _max(1u, mw / 2), hh = _max(1u, mh / 2);
            half.assign(size_t(hw) * hh * 3, 0.f);
            for (u32 y = 0; y < hh; ++y) for (u32 x = 0; x < hw; ++x) for (u32 k = 0; k < 12; ++k)
                half[(size_t(y) * hw + x) * 3 + k % 3] += .25f * now[(size_t(_min(2 * y + k / 6, mh - 1)) * mw + _min(2 * x + k / 3 % 2, mw - 1)) * 3 + k % 3];
            now.swap(half); mw = hw; mh = hh;
        }
        tex = xr_new<CVulkanTexture>();
        tex->CreateFromData(data.data(), w, h, VK_FORMAT_R8G8B8A8_UNORM, data.size(), made);
        if (!tex->IsValid()) xr_delete(tex);
    } while (false);
    if (!tex) Msg("! [VK Wallmarks] '%s': cannot be read as a blood layer, drawn the old way", full);
    return tex;
}

// Sprite albedo — Colour. Covers both the alpha-blended and the additive (PBM_ADD) effects; additive sprites are
// radiance too, so they must be linear before they are summed into the HDR scene colour. Null = failed.
static CVulkanTexture* LoadSprite(const char* full)
{
    auto* tex = xr_new<CVulkanTexture>();
    if (!tex->LoadDDS(full, /*applyBCSwizzle*/ false, TexStreamClass::UI, TexColorSpace::Color))
        xr_delete(tex);
    return tex;
}

static VkDescriptorSet FinishTextureSet(std::string key, const char* texture_name, CVulkanTexture* tex);

// ⭐First use off the frame. 📏08-10-2026 Switch v237-v245 [rt prof]/[tex late]: the first bullet mark on
// a new material, the first blood, the first sparks/debris of a hit read their .dds from the SD INSIDE the
// render thread's record (Wallmarks + tex.read 4-21 ms, up to five at once). GetTextureSetAsync hands the read
// to a background thread (core 2) and says "pending"; the caller draws nothing of it this frame and asks
// again. The loaded textures get their descriptor sets here, under s_TexMx, on the next call.
static std::unordered_set<std::string> s_TexPending;          // under s_TexMx
static std::mutex s_TexReadyMx;
static xr_vector<std::pair<std::string, CVulkanTexture*>> s_TexReady;   // under s_TexReadyMx

void FinishTextureUploads()
{
    std::lock_guard<std::recursive_mutex> lock(s_TexMx);
    TexWorker().Wait();
    CommandManager.FlushUploads();
}

// Called after the device has finished the last uploads.
static void FreeReadyTextures()
{
    std::lock_guard<std::recursive_mutex> lock(s_TexMx);
    std::lock_guard<std::mutex> readyLock(s_TexReadyMx);
    for (auto& r : s_TexReady) {
        if (r.second) { r.second->Destroy(); xr_delete(r.second); }
    }
    s_TexReady.clear();
    s_TexPending.clear();
}

static void DrainReadyTexturesLocked()   // s_TexMx held
{
    xr_vector<std::pair<std::string, CVulkanTexture*>> ready;
    {
        std::lock_guard<std::mutex> lk(s_TexReadyMx);
        if (s_TexReady.empty()) return;
        ready.swap(s_TexReady);
    }
    for (auto& r : ready) {
        s_TexPending.erase(r.first);
        if (s_TexCache.find(r.first) == s_TexCache.end())
            FinishTextureSet(r.first, r.first.c_str(), r.second);
        else if (r.second) { r.second->Destroy(); xr_delete(r.second); }   // a sync load beat it
    }
}

bool GetBloodDense(const char* texture_name, xr_vector<Fvector2>& out)
{
    string_path full;
    if (!ResolveSpritePath(texture_name, full)) return false;
    std::lock_guard<std::mutex> lk(s_DenseMx);
    const auto it = s_Dense.find(full);
    if (it == s_Dense.end()) return false;
    out = it->second;
    return true;
}

VkDescriptorSet GetTextureSetAsync(const char* texture_name, bool* pending)
{
    if (pending) *pending = false;
    if (!s_Init || !texture_name || !texture_name[0]) return VK_NULL_HANDLE;
    std::lock_guard<std::recursive_mutex> texLock(s_TexMx);
    DrainReadyTexturesLocked();

    std::string key(texture_name);
    auto it = s_TexCache.find(key);
    if (it != s_TexCache.end()) return it->second.set;
    if (pending) *pending = true;
    if (s_TexPending.count(key)) return VK_NULL_HANDLE;

    string_path full;
    const bool film = !strncmp(texture_name, kFilmKey, sizeof(kFilmKey) - 1);
    if (!ResolveSpritePath(texture_name + (film ? sizeof(kFilmKey) - 1 : 0), full)) {
        if (pending) *pending = false;
        return FinishTextureSet(std::move(key), texture_name, nullptr);   // negative cache, as the sync path
    }
    s_TexPending.insert(key);
    TexWorker().Run([key, film, path = std::string(full)] {
        CVulkanTexture* tex = film ? BuildBloodFilm(path.c_str()) : LoadSprite(path.c_str());
        if (!film) SolidSprite(key.c_str());   // read here, so the frame finds the answer
        std::lock_guard<std::mutex> lk(s_TexReadyMx);
        s_TexReady.emplace_back(key, tex);
    });
    return VK_NULL_HANDLE;
}

VkDescriptorSet GetTextureSet(const char* texture_name)
{
    if (!s_Init || !texture_name || !texture_name[0]) return VK_NULL_HANDLE;
    std::lock_guard<std::recursive_mutex> texLock(s_TexMx);
    DrainReadyTexturesLocked();

    std::string key(texture_name);
    auto it = s_TexCache.find(key);
    if (it != s_TexCache.end()) return it->second.set;

    string_path full;
    CVulkanTexture* tex = ResolveSpritePath(texture_name, full) ? LoadSprite(full) : nullptr;
    return FinishTextureSet(std::move(key), texture_name, tex);
}

// Files the texture (or its absence) in the cache with a descriptor set. s_TexMx held.
static VkDescriptorSet FinishTextureSet(std::string key, const char* texture_name, CVulkanTexture* tex)
{
    PTex entry;
    entry.tex = tex;
    if (!entry.tex) {
        Msg("![VK Particles] sprite texture not found: '%s'", texture_name);
        s_TexCache.emplace(std::move(key), entry);   // negative cache (set = null)
        return VK_NULL_HANDLE;
    }

    VkDescriptorSetAllocateInfo ai{};
    ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool     = s_Pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts        = &s_SetLayout;
    if (vkAllocateDescriptorSets(VulkanHW.m_Device, &ai, &entry.set) != VK_SUCCESS) {
        Msg("![VK Particles] descriptor pool exhausted for '%s'", texture_name);
        entry.tex->Destroy(); xr_delete(entry.tex);
        entry.tex = nullptr; entry.set = VK_NULL_HANDLE;
        s_TexCache.emplace(std::move(key), entry);
        return VK_NULL_HANDLE;
    }

    VK::DescriptorWriter(entry.set).ImageSampler(0, entry.tex->GetView(), s_Sampler).Flush();

    VkDescriptorSet set = entry.set;
    s_TexCache.emplace(std::move(key), entry);
    return set;
}

VkImageView GetTextureView(const char* texture_name)
{
    if (!s_Init || !texture_name || !texture_name[0]) return VK_NULL_HANDLE;
    std::lock_guard<std::recursive_mutex> texLock(s_TexMx);
    GetTextureSet(texture_name);                      // ensure loaded + cached
    auto it = s_TexCache.find(std::string(texture_name));
    if (it != s_TexCache.end() && it->second.tex)
        return it->second.tex->GetView();
    return VK_NULL_HANDLE;
}

}  // namespace ParticlePass


void CollectSmokeParticles(xr_vector<VK::Vol::SmokeParticle>& out)
{
    // World-phase alpha smoke (PBM_BLEND) only — additive fire/sparks/muzzle are
    // self-emissive (not media), HUD smoke uses a different projection. Same flatten
    // as Pass_Particles. Each live PAPI particle → a media splat sample.
    //
    // Two-zone LOD: the exp-Z froxel grid is fine near the camera but coarse far away
    // (distant smoke = blobby muddy clouds + wasted splat). FULL volumetric quality only
    // inside dist_full (~12 m); from there density fades linearly to 0 by smoke_dist
    // (capped at the terrain detail bubble r__detail_radius); beyond that the billboard
    // alone represents it (still lit by the Stage-0 probe). So the pretty volumetric smoke
    // is the near body, the muddy far blobs never form, and the expensive full-footprint
    // splats concentrate near the camera (far footprints shrink with cell size anyway).
    const Fvector& eye    = RV().vCameraPosition;
    const Fvector& camDir = RV().vCameraDirection;   // forward — drop the behind-camera hemisphere
    const float maxD      = _min(ps_r_vol_smoke_dist, float(_max(ps_r__detail_radius, 1)));
    const float maxDSqr   = maxD * maxD;
    const float distFull  = _min(ps_r_vol_smoke_dist_full, maxD);   // full-quality inner radius
    const float fadeRange = _max(maxD - distFull, 0.001f);

    static xr_vector<vkCParticleEffect*> collect;
    for (const DynVisual& d : DynamicVisuals()) {
        if (!d.vis) continue;
        const u32 t = d.vis->Type;
        if (t != MT_PARTICLE_EFFECT && t != MT_PARTICLE_GROUP) continue;
        collect.clear();
        static_cast<vkParticleVisual*>(d.vis)->CollectEffects(collect);
        for (vkCParticleEffect* e : collect) {
            if (!e || e->GetBlendMode() != PBM_BLEND || e->GetHudMode() || e->Blood()) continue;

            PAPI::Particle* particles = nullptr;
            u32 p_cnt = 0;
            PAPI::ParticleManager()->GetParticles(e->GetHandleEffect(), particles, p_cnt);
            if (!particles || !p_cnt) continue;

            const bool xform = e->m_RT_Flags.is(vkCParticleEffect::flRT_XFORM);
            for (u32 i = 0; i < p_cnt; ++i) {
                const PAPI::Particle& m = particles[i];
                if (m.colorA <= 0.003f) continue;            // invisible → contributes no media

                Fvector wp;
                if (xform) e->m_XFORM.transform_tiny(wp, m.pos);
                else       wp.set(m.pos.x, m.pos.y, m.pos.z);

                // Behind the camera → can never land in a view-frustum froxel (the splat
                // would reject it anyway); cull here so it's not uploaded/splatted at all.
                Fvector rel; rel.sub(wp, eye);
                if (rel.dotproduct(camDir) <= 0.0f) continue;
                const float d2 = eye.distance_to_sqr(wp);
                if (d2 > maxDSqr) continue;                  // outside the detail bubble → billboard only
                float dens = m.colorA;
                const float dd = _sqrt(d2);
                if (dd > distFull) dens *= _max(1.0f - (dd - distFull) / fadeRange, 0.0f);   // LOD fade → billboard
                if (dens <= 0.003f) continue;

                VK::Vol::SmokeParticle sp;
                sp.pos[0] = wp.x; sp.pos[1] = wp.y; sp.pos[2] = wp.z;
                sp.radius = (m.size.x + m.size.y) * 0.25f;   // avg billboard half-extent
                // Same decode as the sprite path (vk_ParticleEffect): this colour becomes
                // participating-media albedo in the froxel volume, so it has to be in the
                // same space as the sun/ambient radiance it scatters. [3] is density.
                sp.color[0] = m.colorR; sp.color[1] = m.colorG; sp.color[2] = m.colorB; sp.color[3] = dens;
                ColorSpace::LinearizeRGB(sp.color);
                out.push_back(sp);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// RENDER_THREAD_PLAN step 7 -- EXTRACT HALF OF THE PARTICLE PASS.
// Everything that touches the live PAPI arrays / effect objects (collect, texture resolve, BuildVertices)
// runs here, from the PREPARE phase on the main thread, and fills the frame's ring slot. Pass_Particles
// below only binds and draws what this left in PF(). PF().frame tags the frame: a record that finds a
// different tag (prepares not registered yet, or skipped) draws nothing, as a frame without particles.
// ---------------------------------------------------------------------------
namespace {
// blend = e->GetBlendMode() taken at extract: the record side must not touch the live effect object (the game may free or
// rewrite it while the frame is still being recorded).
struct PDraw { bool blood; VkDescriptorSet set; u32 vtxStart, vcount; u32 blend; bool lit, fog, soft, puff, inView; u32 own; };
struct ParticleFrame {
    xr_vector<PDraw> world, hud, distort;
    u32  vtxUsed = 0;
    u32  frame   = u32(-1);
    bool valid   = false;
    bool air     = false;   // SmokeNeedsAir
};
// Two-slot pipeline: one set per frame slot (extract of frame N+1 fills its own while record of frame N draws its).
struct ParticleSlot {
    ParticleFrame pf;
    xr_vector<VK::Vol::SmokeParticle> smoke;
    u32 smokeTag = u32(-1);
};
RT::PerSlot<ParticleSlot> s_partSlots;
inline ParticleFrame& PF() { return s_partSlots.cur().pf; }
inline xr_vector<VK::Vol::SmokeParticle>& SmokeFrame() { return s_partSlots.cur().smoke; }
inline u32& SmokeTag() { return s_partSlots.cur().smokeTag; }
}  // namespace

const xr_vector<VK::Vol::SmokeParticle>& SmokeParticlesFrame()
{
    static const xr_vector<VK::Vol::SmokeParticle> s_none;
    return (SmokeTag() == RV().frameIndex) ? SmokeFrame() : s_none;
}

static bool TakesAir(const PDraw& d) { return d.puff && d.blend == PBM_BLEND && !d.lit; }
static bool WantsAir(const PDraw& d) { return d.inView && TakesAir(d); }

// Smoke and steam, not leaves, flies or grit: those are solid, and under 10 cm, as in BuildVertices.
static bool Cloud(vkCParticleEffect* e)
{
    if (ps_r_vol_smoke <= 0.0f || e->GetBlendMode() != PBM_BLEND || e->LitBillboard()) return false;
    PAPI::Particle* p = nullptr;
    u32 n = 0;
    PAPI::ParticleManager()->GetParticles(e->GetHandleEffect(), p, n);
    return p && std::any_of(p, p + n, [](const PAPI::Particle& m) { return _min(_abs(m.size.x), _abs(m.size.y)) >= 0.2f; });
}
// With r_vol every blended sprite takes the light of the air.
static bool Puff(vkCParticleEffect* e) { return VK::Vol::Wanted() || Cloud(e); }
static u32 OwnColour(vkCParticleEffect* e) { return !Cloud(e) ? 0 : e->m_Burns ? 2 : 1; }   // particle.frag, torches.y

// The game draws particles behind the camera too.
static bool InView(vkCParticleEffect* e)
{
    Fsphere s = e->getVisData().sphere;
    if (e->m_RT_Flags.is(vkCParticleEffect::flRT_XFORM)) e->m_XFORM.transform_tiny(s.P);
    return RImplementation.ViewBase.testSphere_dirty(s.P, s.R + 0.5f);
}

bool SmokeNeedsAir() { return PF().valid && PF().air && PF().frame == RV().frameIndex; }

// Smoke behind a wall, or a speck of it far away (under 1/10000 of the picture), is not worth a grid.
// Until the first answers come, and when more smoke is in view than they were about, it counts as seen.
// What was seen holds on for some frames, or smoke at the very limit would switch the grid all the time.
static bool SmokeSeenLately(u32 draws)
{
    const u32 slot = RV().ringSlot;
    const SmokeSeen& seen = s_Seen[slot];
    if (!s_SeenPool || seen.draws < draws || RV().frameIndex - seen.frame > 2 * kFramesInFlight) return true;
    u64 samples = 0;
    if (vkGetQueryPoolResults(VulkanHW.m_Device, s_SeenPool, slot, 1, sizeof(samples), &samples, sizeof(samples), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return true;
    if (VulkanHW.m_bOcclusionQueryPrecise ? samples * 10000 >= seen.pixels : samples != 0) s_SmokeSeen = RV().frameIndex;
    return s_SmokeSeen && RV().frameIndex - s_SmokeSeen < 30;
}

static void CloseFrame(u32 vtxUsed)
{
    PF().vtxUsed = vtxUsed;
    PF().frame   = RV().frameIndex;
    PF().valid   = true;
    PF().air     = false;
    if (VK::Vol::Wanted() || ps_r_vol_smoke <= 0.0f) return;
    const u32 draws = (u32)std::count_if(PF().world.begin(), PF().world.end(), WantsAir);
    PF().air = draws && SmokeSeenLately(draws);
    if (PF().air && ps_r_vol_smoke_inject > 0.0f) CollectSmokeParticles(SmokeFrame());
}

// r_ptcl_mt: the billboards of one frame, planned by Particles_Extract and filled by a core-1 worker + the main thread
struct PtclJob { vkCParticleEffect* e; u32 first, cap; xr_vector<PDraw>* out; u32 idx; };
struct PtclFill
{
    xr_vector<PtclJob> jobs;
    std::atomic<u32> next{0};
    u8* base = nullptr;
    CVulkanBuffer* ring = nullptr;
    u32 vtxUsed = 0;
    bool pending = false, worker = false;
};
static PtclFill s_fill;
static PinnedWorker* s_ptclWorker = nullptr;

static void PtclDrain()
{
    PtclFill& f = s_fill;
    const u32 n = (u32)f.jobs.size();
    for (u32 i = f.next.fetch_add(1, std::memory_order_relaxed); i < n; i = f.next.fetch_add(1, std::memory_order_relaxed))
    {
        PtclJob& j = f.jobs[i];
        const u32 got = j.e->BuildVertices((FVF::LIT*)(f.base + (size_t)j.first * kVtxStride), j.cap);
        (*j.out)[j.idx].vcount = got;   // <= cap; vkCmdDraw of 0 vertices draws nothing
    }
}

void Particles_ExtractFinish();

void Particles_Extract()
{
    RT_ASSERT_MAIN();
    if (s_fill.pending)   // a frame whose finish never ran: close its ring before this one plans
        Particles_ExtractFinish();
    // Stage-1 VMS smoke media: same gate the World pass used (the froxel grid's own Wanted/Ready are record-side).
    SmokeFrame().clear();
    SmokeTag() = RV().frameIndex;
    // 11-10-2026: and only while the froxel volume is on at all (its only reader, vk_pass_world, is behind
    // Vol::Wanted too). The Switch preset has r_vol 0 with the inject at its default 1: every smoke particle
    // was gathered and colour-converted (3 powf) on the main thread for nothing -- ~15 % of Particles_Extract.
    if (ps_r_vol_smoke_inject > 0.0f && VK::Vol::Wanted())
        CollectSmokeParticles(SmokeFrame());

    PF().valid = false;
    PF().world.clear(); PF().hud.clear(); PF().distort.clear(); PF().vtxUsed = 0;
    if (!s_Init) return;
    if (DynamicVisuals().empty() && HudVisuals().empty()) return;

    static xr_vector<vkCParticleEffect*> s_world, s_hud, s_distort, s_collect;
    s_world.clear(); s_hud.clear(); s_distort.clear();
    auto collectList = [&](const xr_vector<DynVisual>& list) {
        for (const DynVisual& d : list) {
            if (!d.vis) continue;
            const u32 t = d.vis->Type;
            if (t != MT_PARTICLE_EFFECT && t != MT_PARTICLE_GROUP) continue;
            s_collect.clear();
            static_cast<vkParticleVisual*>(d.vis)->CollectEffects(s_collect);
            for (vkCParticleEffect* e : s_collect) {
                if (!e) continue;
                // GPU-particle off-screen emission gate: "the game submitted
                // this effect to render" — hidden 1st-person attachments never
                // land here and must not emit on the GPU path either.
                e->m_GpuLastSubmitT = RV().fTimeGlobal;
                if (e->GetBlendMode() == PBM_DISTORT) s_distort.push_back(e);
                else if (e->GetHudMode())             s_hud.push_back(e);
                else                                  s_world.push_back(e);
            }
        }
    };
    collectList(DynamicVisuals());
    collectList(HudVisuals());
    if (s_world.empty() && s_hud.empty() && s_distort.empty()) return;

    const u32 slot = RV().ringSlot;
    CVulkanBuffer& ring = s_Ring[slot];
    if (!ring.IsValid()) return;
    u8* base = (u8*)ring.Map();
    if (!base) return;

    u32 vtxUsed = 0;
    if (ps_r_ptcl_mt > 0)
    {
        // 📏12-10-2026 Switch, a 12-bandit fight: the billboards were ~0.8 ms of the main thread (4.7 %) while core 1's
        // render thread sat waiting for it. The main thread only plans here -- every effect gets its slice of the ring
        // in the same order as before (= draw order), sized by PlannedVerts -- and hands the filling to a worker on
        // core 1, then goes on with the other prepares (bones, pre-skin, rain...). Particles_ExtractFinish (the last
        // prepare) takes over whatever the worker has not started, waits for it and closes the ring. BuildVertices only
        // reads the effect and writes its own slice; RV() on the worker is the extract slot, as on the main thread.
        PtclFill& f = s_fill;
        f.jobs.clear();
        auto plan = [&](xr_vector<vkCParticleEffect*>& list, xr_vector<PDraw>& out) {
            for (vkCParticleEffect* e : list) {
                VkDescriptorSet set = e->ResolveTextureSet();
                if (set == VK_NULL_HANDLE) continue;           // missing texture
                if (vtxUsed + 6 > kRingVerts) break;           // ring full
                const u32 want = e->PlannedVerts();
                if (want == 0) continue;
                const u32 cap = std::min(want, (kRingVerts - vtxUsed) / 6 * 6);
                if (cap == 0) break;
                f.jobs.push_back({ e, vtxUsed, cap, &out, (u32)out.size() });
                out.push_back({ e->Blood(), set, vtxUsed, cap, (u32)e->GetBlendMode(), e->LitBillboard(), e->Fog(), e->Soft(), Puff(e), InView(e), OwnColour(e) });
                vtxUsed += cap;
            }
        };
        plan(s_world, PF().world);        // ring order = draw order of the three phases, as before
        plan(s_hud, PF().hud);
        plan(s_distort, PF().distort);

        f.base = base;
        f.ring = &ring;
        f.vtxUsed = vtxUsed;
        f.next.store(0, std::memory_order_relaxed);
        f.pending = true;
        f.worker = !f.jobs.empty();
        if (f.worker)
        {
            if (!s_ptclWorker)
                s_ptclWorker = new PinnedWorker(1); // core 1, 0x2E: below the render thread (0x2D) it shares the core with
            s_ptclWorker->SetPrio(ps_r_core1_prio);    // the main thread waits for it: not below the render thread on core 1
            s_ptclWorker->Run([] { PtclDrain(); });
        }
        return;   // Particles_ExtractFinish
    }
    auto build = [&](xr_vector<vkCParticleEffect*>& list, xr_vector<PDraw>& out) {
        for (vkCParticleEffect* e : list) {
            VkDescriptorSet set = e->ResolveTextureSet();
            if (set == VK_NULL_HANDLE) continue;           // missing texture
            if (vtxUsed >= kRingVerts) break;              // ring full
            const u32 avail = kRingVerts - vtxUsed;
            FVF::LIT* dst = (FVF::LIT*)(base + (size_t)vtxUsed * kVtxStride);
            const u32 vcount = e->BuildVertices(dst, avail);
            if (vcount == 0) continue;
            out.push_back({ e->Blood(), set, vtxUsed, vcount, (u32)e->GetBlendMode(), e->LitBillboard(), e->Fog(), e->Soft(), Puff(e), InView(e), OwnColour(e) });
            vtxUsed += vcount;
        }
    };
    build(s_world, PF().world);        // ring order = draw order of the three phases, as before
    build(s_hud, PF().hud);
    build(s_distort, PF().distort);
    ring.Flush();
    ring.Unmap();
    CloseFrame(vtxUsed);
}

// The last prepare (CRender_Vulkan.cpp RegisterPrepare): r_ptcl_mt's filling, finished.
void Particles_ExtractFinish()
{
    RT_ASSERT_MAIN();
    PtclFill& f = s_fill;
    if (!f.pending)
        return;
    f.pending = false;
    PtclDrain();                 // whatever the worker has not started yet
    if (f.worker)
        s_ptclWorker->Wait();
    f.ring->Flush();
    f.ring->Unmap();
    CloseFrame(f.vtxUsed);
}

void Pass_Particles(FrameContext& ctx)
{
    if (!s_Init)                   return;
    if (ctx.cmd == VK_NULL_HANDLE) return;
    // Built by Particles_Extract() (PREPARE phase) for THIS frame, or nothing to draw.
    if (!PF().valid || PF().frame != RV().frameIndex) return;
    // Tonemap samples the image only if this frame produced distortion.
    const bool runDistort = !PF().distort.empty() && ctx.viewProj;
    if (PF().world.empty() && PF().hud.empty() && !runDistort) return;

    VkCommandBuffer cmd = ctx.cmd;
    const u32 slot = CommandManager.GetCurrentFrame();
    CVulkanBuffer& ring = s_Ring[slot];
    if (!ring.IsValid()) return;

    VkPipeline      lastPipe = VK_NULL_HANDLE;
    VkDescriptorSet lastSet  = VK_NULL_HANDLE;
    const u32 vtxUsed = PF().vtxUsed;
    u32 nDraw = 0, nHud = 0, nDistort = 0;

    // ---- Stage-0 volumetric smoke lighting setup -----------------------------
    // Build the froxel camera basis the VS uses to map each vertex to its froxel.
    // The probe (drawList's per-effect volParams.x) is enabled only for the WORLD
    // phase, only when r_vol actually ran this frame (scatter is valid + SHADER_READ),
    // and only on alpha-blended smoke — see drawList. The basis is built from the
    // scene camera even for the HUD phase (which pushes strength 0, so it's unused).
    EnsureVolSet();
    const float smokeStrength = (Vol::Ready() && (Vol::Wanted() || SmokeNeedsAir()) && Vol::ProbeAvailableToGraphics())
                              ? ps_r_vol_smoke : 0.0f;

    const bool lit = smokeStrength > 0.f && Vol::SmokeLitView() && s_LitSet;   // the puffs find the torches in the volume
    ParticlePush push{};
    {
        const Vol::GridZParams gz = Vol::GetGridZ();
        const Fvector& eye = RV().vCameraPosition;
        Fvector dir; dir.set(0.f, 0.f, 1.f);
        if (ctx.viewProj) dir = DeriveProjTerms(*ctx.viewProj).dir;
        push.camPosNear[0]  = eye.x; push.camPosNear[1]  = eye.y; push.camPosNear[2]  = eye.z; push.camPosNear[3]  = gz.nearZ;
        push.camDirLogFN[0] = dir.x; push.camDirLogFN[1] = dir.y; push.camDirLogFN[2] = dir.z; push.camDirLogFN[3] = gz.logFarNear;
        push.volParams[1]   = ctx.extent.width  ? 1.0f / float(ctx.extent.width)  : 0.0f;
        push.volParams[2]   = ctx.extent.height ? 1.0f / float(ctx.extent.height) : 0.0f;
        push.volParams[3]   = ps_r_vol_smoke_clamp;
        const auto& lamps = Lights::CollectFrame(eye);
        for (u32 i = 0; i < 32 && i < lamps.count; ++i)
            if (lamps.flashFlag[i] && !(lit && Vol::TorchInSmokeLit(lamps.src[i]))
                && (LampRays::Active() || SpotShadow_TileOfLight(lamps.src[i]) >= 0))   // the shader skips a torch without a map
                push.torches[0] |= 1u << i;
    }

    // Shared draw loop: builds billboards into the ring at the running offset and
    // issues one draw per effect. `vpMat` is the phase's view-projection; `probe`
    // is the Stage-0 light-probe strength, applied ONLY to alpha-blended smoke
    // (PBM_BLEND) — additive fire/sparks/muzzle are self-emissive and would
    // over-glow, so everything else pushes strength 0. The push carries viewProj,
    // so it's re-issued whenever the strength changes (and always on the first
    // drawable effect). `forcedPipe` overrides the per-blend pipeline (the distort
    // phase renders every effect with one pipeline).
    // Shared draw loop over the extract-built draws. `vpMat` is the phase's view-projection; `probe`
    // is the Stage-0 light-probe strength, applied ONLY to alpha-blended smoke (PBM_BLEND) -- additive
    // fire/sparks/muzzle are self-emissive and would over-glow, so everything else pushes strength 0.
    // The push carries viewProj, so it's re-issued whenever the strength changes (and always on the
    // first drawable effect). `forcedPipe` overrides the per-blend pipeline (the distort phase renders
    // every effect with one pipeline).
    // One query from the first smoke to the last; what is drawn between them counts too.
    u32 seenDraws = 0;
    if (s_SeenPool && !Vol::Wanted() && ps_r_vol_smoke > 0.0f && ctx.viewProj)
        seenDraws = (u32)std::count_if(PF().world.begin(), PF().world.end(), TakesAir);
    if (seenDraws) {
        vkCmdResetQueryPool(cmd, s_SeenPool, slot, 1);
        s_Seen[slot] = { RV().frameIndex, (u32)std::count_if(PF().world.begin(), PF().world.end(), WantsAir), ctx.extent.width * ctx.extent.height };
    }
    VkPipeline lampPipe = VK_NULL_HANDLE;   // lit smoke under lamp rays
    auto drawList = [&](const xr_vector<PDraw>& list, VkPipeline forcedPipe,
                        u32& counter, const Fmatrix& vpMat, float probe) {
        push.viewProj = vpMat;
        u32 asks = &list == &PF().world ? seenDraws : 0;   // smoke still to come
        bool asking = false;
        float lastStrength = -1.0f;   // != any real strength -> push on first drawable effect
        bool  lastFog = false;
        const VkDescriptorSet airSet = s_VolSet[VK::Vol::ScatterIndex()];
        VkDescriptorSet lastAir = airSet;
        for (const PDraw& pd : list) {
            const bool sheet = pd.lit && &list == &PF().world;
            const bool smoke = !sheet && !pd.fog && probe > 0.f && push.torches[0];   // a torch lights it (torchesReach)
            VkPipeline pipe = forcedPipe ? forcedPipe : pd.soft ? ParticlePass::GetSoftPipeline(sheet) : ParticlePass::GetPipeline((EParticleBlendMode)pd.blend);
            if ((sheet || smoke) && lampPipe && !forcedPipe && pd.blend == PBM_BLEND) pipe = lampPipe;
            if (pipe == VK_NULL_HANDLE) continue;          // build failure

            const float strength = sheet ? (pd.blood ? -3.f : -2.f) :
                                   (pd.puff && pd.blend == PBM_BLEND ? probe : 0.f);
            const u32 own = &list == &PF().world ? pd.own : 0;
            if (strength != lastStrength || pd.fog != lastFog || own != push.torches[1]) {
                push.torches[1] = own;
                push.volParams[0] = strength;
                // Negative clamp: no torch light. Fog puffs stay as dark as the froxel fog around them.
                push.volParams[3] = pd.fog ? -ps_r_vol_smoke_clamp : ps_r_vol_smoke_clamp;
                vkCmdPushConstants(cmd, s_Layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0, sizeof(ParticlePush), &push);
                lastStrength = strength;
                lastFog = pd.fog;
            }

            if (pipe != lastPipe) { vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe); lastPipe = pipe; }
            if (pd.set != lastSet) { vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_Layout, 0, 1, &pd.set, 0, nullptr); lastSet = pd.set; }

            const VkDescriptorSet air = lit && strength > 0.f && !pd.fog ? s_LitSet : airSet;
            if (air != lastAir) { vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_Layout, 1, 1, &air, 0, nullptr); lastAir = air; }

            const bool asked = asks && TakesAir(pd);
            if (asked && !asking) {
                vkCmdBeginQuery(cmd, s_SeenPool, slot, VulkanHW.m_bOcclusionQueryPrecise ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
                asking = true;
            }
            vkCmdDraw(cmd, pd.vcount, 1, pd.vtxStart, 0);
            if (asked && --asks == 0) { vkCmdEndQuery(cmd, s_SeenPool, slot); asking = false; }
            ++counter;
        }
        if (asking) vkCmdEndQuery(cmd, s_SeenPool, slot);   // a draw was skipped
        if (lastAir != airSet) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_Layout, 1, 1, &airSet, 0, nullptr);
    };

    VkBuffer vbuf = ring.GetHandle();
    VkDeviceSize voff = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf, &voff);
    const auto lighting = EnvLight::GetCurrentSet();
    if (!lighting) return;
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_Layout, 2, 1, &lighting, 0, nullptr);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_Layout, 1, 1, &s_VolSet[VK::Vol::ScatterIndex()], 0, nullptr);
    for (const PDraw& pd : PF().world)
        if (pd.lit || (push.torches[0] && smokeStrength > 0.f && pd.blend == PBM_BLEND && !pd.fog)) { lampPipe = ParticlePass::GetLampPipeline(cmd); break; }

    VkRect2D sc{ {}, ctx.extent };

    // ---- Phases 1+2: scene colour + world depth, no depth write -------------
    if (!PF().world.empty() || !PF().hud.empty()) {
        SceneDepthToReadOnly(cmd);   // smoke reads what it is in front of
        VK::RenderingBuilder(ctx.extent)
            .Color(ctx.colorView)
            .DepthReadOnly(ctx.depthView)
            .Begin(cmd);

        // Kept explicit (not BeginFlipped): the HUD pass below re-submits this
        // same viewport with a compressed depth range.
        VkViewport vp{};
        vp.x = 0.0f; vp.y = (float)ctx.extent.height;
        vp.width = (float)ctx.extent.width; vp.height = -(float)ctx.extent.height;
        vp.minDepth = 0.0f; vp.maxDepth = 1.0f;
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);

        if (!PF().world.empty() && ctx.viewProj) {
            drawList(PF().world, VK_NULL_HANDLE, nDraw, *ctx.viewProj, smokeStrength);   // alpha smoke catches the froxel light
        }

        if (!PF().hud.empty()) {
            // R4 HUD-mode particles: positions stay world-space, but the
            // projection switches to the HUD FOV (mFullTransform_hud2 = real
            // view × HUD-FOV proj) and the depth range compresses to
            // [0, 0.02] (rmNear) — in front of the world, depth-tested only
            // against the HUD weapon itself.
            vp.minDepth = 0.0f; vp.maxDepth = 0.02f;
            vkCmdSetViewport(cmd, 0, 1, &vp);
            // HUD smoke: no froxel probe (different projection/depth) → strength 0.
            drawList(PF().hud, VK_NULL_HANDLE, nHud, RV().mFullTransform_hud2, 0.0f);
        }

        vkCmdEndRendering(cmd);
        SceneDepthToAttachment(cmd);
    }

    // ---- Phase 3: distortion buffer (heat haze) ------------------------------
    if (runDistort && EnsureDistortRT(ctx.extent)) {
        if (s_DistortPipe == VK_NULL_HANDLE)
            s_DistortPipe = BuildPipeline(PBM_BLEND, /*distortTarget*/ true);
        if (!s_DistortPipe) return;

        // UNDEFINED on the first use; SHADER_READ (tonemap sampled it) after.
        ImageBarrier(cmd, s_DistortImg,
                     s_DistortFirst ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        s_DistortFirst = false;

        // CLEAR to neutral (= no offset); world depth LOADed for the test only,
        // so haze behind walls does not bleed through.
        VK::RenderingBuilder(ctx.extent)
            .ColorClear(s_DistortView, VkClearColorValue{ { 0.5f, 0.5f, 0.5f, 0.0f } })
            .Depth(ctx.depthView, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE)
            .BeginFlipped(cmd);

        drawList(PF().distort, s_DistortPipe, nDistort, *ctx.viewProj, 0.0f);
        s_DistortFrame = RV().frameIndex;

        vkCmdEndRendering(cmd);
        ImageBarrier(cmd, s_DistortImg,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    static bool s_diag = false;
    if (!s_diag && (nDraw + nHud + nDistort)) {
        Msg("[VK Particles] first frame drawn: world=%u hud=%u distort=%u verts=%u", nDraw, nHud, nDistort, vtxUsed);
        s_diag = true;
    }
    static bool s_diagHud = false;
    if (!s_diagHud && nHud) { Msg("[VK Particles] first HUD effect drawn (hud draws=%u)", nHud); s_diagHud = true; }
    static bool s_diagDist = false;
    if (!s_diagDist && nDistort) { Msg("[VK Particles] first DISTORT effect drawn (draws=%u)", nDistort); s_diagDist = true; }
}

}  // namespace VK
