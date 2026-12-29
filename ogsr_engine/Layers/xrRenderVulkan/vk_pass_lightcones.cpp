// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

// xrRenderVulkan — legacy fixture registration and emitting apertures. See vk_pass_lightcones.h.
#include "stdafx.h"
#include "vk_render_view.h"
#include "vk_descriptors.h"     // VK::DescriptorWriter
#include "vk_rendering.h"     // VK::RenderingBuilder
#include "vk_pass_lightcones.h"
#include "vk_swapchain.h"               // Swapchain.m_DepthView (the sampled descriptor)
#include "vk_framegraph.h"              // SceneDepthToSampled/ToAttachment — tracked scene-depth invariant
#include "vk_scene_color.h"             // HDR scene target format
#include "vk_shaders.h"                 // g_ShaderManager (SPIRV loader)
#include "vk_shadow.h"                  // ShadowMap::GetSampler / GetSpotTileVP (pool tiles)
#include "vk_pass_shadow.h"             // SpotShadow_TileOfLight — per-cone shadow tile
#include "vk_pass_ssao.h"               // DeriveProjTerms (RV().mProject is identity on this path)
#include "vk_command_buffer.h"          // CommandManager.GetCurrentFrame()
#include "vk_fullscreen.h"              // VK::Fullscreen — shared fullscreen pipeline
#include "vk_light.h"                   // Lights::CollectFrame — this frame's light set
#include "vk_Visual.h"                  // vkSynthBeam (lightplanes-derived cones)
#include "CRender_Vulkan.h"             // RImplementation.b_loaded
#include "HW_Vulkan.h"
#include "../../xr_3da/device.h"        // Device camera basis + mFullTransform
#include <algorithm>                    // std::clamp
#include <cmath>                        // std::sqrt
#include <map>                // SynthCones::s_lights (beam-backing spot lights)
#include <cstring>                      // std::memcpy (spotVP push)

extern int   ps_r_light_cone_synth;     // beams synthesized from lightplanes geometry
extern float ps_r_light_cone_lift;      // vertical apex lift for synthesized beams (m)
extern float ps_r_light_cone_reach;     // beam/light reach = fan length × this
extern float ps_r_light_cone_power;     // synthesized-light surface intensity (0 = beam only)

namespace VK {

// ── SynthCones: this frame's lightplanes carriers (see vk_pass_lightcones.h) ──
namespace SynthCones {
namespace {
    struct Entry { const vkRender_Visual* vis; Fmatrix xform; };
    xr_vector<Entry> s_entries;
    u32              s_frameTag = u32(-1);

    // PERSISTENT beam store, keyed per (visual, beam index). Each record backs
    // the visible cone AND a REAL spot light (surfaces lit, spot-shadow budget,
    // fog glow). Persistence is the point: submission comes from the carrier's
    // DRAW, which is view-frustum-culled — turning away from the car culled the
    // wreck, the sweep killed the light, and the fence it lit went dark while
    // in plain view. So records live until an EXPLICIT signal: Revoke (torch
    // bone hidden while the carrier IS drawn) or level unload. A carrier that
    // is merely off-screen keeps shining at its last transform.
    struct LightRec {
        vkLight* L = nullptr;
        const vkRender_Visual* owner = nullptr;  // identity only
        bool     shown = false;   // beam alive (carrier existed, bone visible)
        Fvector  apex{}, dir{}, face{};
        bool selfLit = false;
        float    len = 0.f, tanH = 0.f, apexR = 0.f;
        Fvector  rgb{};
    };
    std::map<std::pair<const vkRender_Visual*, int>, LightRec> s_lights;
    // Depart can run on the game thread. Retire on the render thread,
    // before processing this frame's submissions (pool addresses can be reused).
    std::mutex retireMutex;
    xr_vector<const vkRender_Visual*> retired;

    const vkRender_Visual* LightOwner(const vkRender_Visual* vis)
    {
        while (vis->lightParent) vis = vis->lightParent;
        return vis;
    }

    void RefreshEmitters()
    {
        xr_vector<const vkRender_Visual*> stale;
        {
            std::lock_guard<std::mutex> guard(retireMutex);
            stale.swap(retired);
        }
        for (auto it=s_lights.begin(); it!=s_lights.end();) {
            if (it->second.shown &&
                std::find(stale.begin(), stale.end(), it->first.first)==stale.end() &&
                std::find(stale.begin(), stale.end(), it->second.owner)==stale.end()) {
                ++it;
                continue;
            }
            xr_delete(it->second.L);
            it=s_lights.erase(it);
        }
        if (s_frameTag != RV().frameIndex) return;
        // A late packet must not relight a retired owner (including its beams).
        s_entries.erase(std::remove_if(s_entries.begin(), s_entries.end(), [](const Entry& e) {
            return e.vis->lightsRetired.load() || LightOwner(e.vis)->lightsRetired.load();
        }), s_entries.end());
        for (const auto& e : s_entries) {
            if (!e.vis->emitters) continue;
            const auto& sources = *e.vis->emitters;
            for (size_t i=0; i<sources.size(); ++i) {
                // Negative indices are emissive islands, non-negative are fans.
                auto& rec = s_lights[{e.vis, -1-int(i)}];
                rec.owner = LightOwner(e.vis);
                if (!rec.L) rec.L = xr_new<vkLight>();
                rec.shown = true;
                auto* light = rec.L;
                std::lock_guard<std::mutex> lock(Lights::RegistryMutex());
                light->SetEmitter(sources[i], e.xform);
            }
        }
    }

}
void Submit(const vkRender_Visual* vis, const Fmatrix& xform)
{
    if (!vis || (!vis->emitters && !vis->m_SynthBeams.count)) return;
    if (s_frameTag != RV().frameIndex) { s_frameTag = RV().frameIndex; s_entries.clear(); }
    // No cap on the list: a drawn carrier left out of it keeps an old record, and its
    // beam goes on shining where the lamp pointed then. CollectFrame ranks the lamps.
    for (const Entry& e : s_entries)
        if (e.vis == vis) return;   // hierarchy double-submit (~3.7×) — one per visual
    s_entries.push_back({ vis, xform });
}

// The carrier IS drawn but the beam's bone is hidden (torch switched off):
// kill its beams immediately — this is the explicit "off" signal persistence
// relies on (a merely view-culled carrier sends nothing and keeps shining).
void Revoke(const vkRender_Visual* vis)
{
    for (auto& kv : s_lights)
        if (kv.first.first == vis) {
            kv.second.shown = false;
            if (kv.second.L) { std::lock_guard<std::mutex> g(Lights::RegistryMutex()); kv.second.L->active = false; }
        }
}

void Clear()
{
    for (auto& kv : s_lights)
        xr_delete(kv.second.L);
    s_lights.clear();
    s_entries.clear();
    s_frameTag = u32(-1);
    std::lock_guard<std::mutex> guard(retireMutex);
    retired.clear();
}

void Retire(const vkRender_Visual* vis)
{
    std::lock_guard<std::mutex> guard(retireMutex);
    retired.push_back(vis);
}
}  // namespace SynthCones

namespace {
    constexpr u32 kFramesInFlight = CVulkanCommandManager::FRAMES_IN_FLIGHT;

    bool                  s_inited    = false;
    u32                   s_depthFrame = u32(-1);   // frame whose set already holds the scene depth
    bool                  s_failed    = false;
    VkDescriptorSetLayout s_setLayout = VK_NULL_HANDLE;   // set 0: binding 0 = scene depth
    VkDescriptorPool      s_pool      = VK_NULL_HANDLE;
    VkDescriptorSet       s_set[kFramesInFlight] = {};
    VkPipelineLayout      s_layout    = VK_NULL_HANDLE;
    VkPipeline            s_pipeline  = VK_NULL_HANDLE;

    struct ConePush {
        float camPos[4], camDir[4], camRightT[4], camTopT[4];
        Lights::GpuLight source;
    };
    static_assert(sizeof(ConePush) == 112);

    bool Init()
    {
        if (s_inited) return !s_failed;
        s_inited = true;

        if (!g_ShaderManager) { s_failed = true; return false; }
        VkShaderModule vs = g_ShaderManager->Load("sunshafts.vert.spv");   // shared fullscreen triangle
        VkShaderModule fs = g_ShaderManager->Load("light_cone.frag.spv");
        if (vs == VK_NULL_HANDLE || fs == VK_NULL_HANDLE) {
            Msg("![VK Cones] light_cone.frag.spv missing — lamp faces disabled");
            s_failed = true; return false;
        }

        constexpr auto kTex = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        if (!VK::MakeDescriptorSets({ kTex }, kFramesInFlight,
                                    s_setLayout, s_pool, s_set,
                                    VK_SHADER_STAGE_FRAGMENT_BIT, "LightCones")) {
            s_failed = true; return false;
        }

        VkPushConstantRange pcr{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ConePush) };
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1; plci.pSetLayouts = &s_setLayout;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(VulkanHW.m_Device, &plci, nullptr, &s_layout) != VK_SUCCESS) {
            s_failed = true; return false;
        }

        // Add HDR emission. Lamp faces output unit transmittance.
        VkPipelineColorBlendAttachmentState blend{};
        blend.blendEnable         = VK_TRUE;
        blend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        blend.colorBlendOp        = VK_BLEND_OP_ADD;
        blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.alphaBlendOp        = VK_BLEND_OP_ADD;
        blend.colorWriteMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                    VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        s_pipeline = Fullscreen::CreatePipeline(vs, fs, VK::SceneColor::Format(), s_layout,
                                                blend, "Cones", VkExtent2D{ 1, 1 });
        if (s_pipeline == VK_NULL_HANDLE) { s_failed = true; return false; }

        return true;
    }
    ConePush CameraPush(const Fvector& eye, const ProjTerms& pt)
    {
        ConePush push{};
        push.camPos[0] = eye.x; push.camPos[1] = eye.y; push.camPos[2] = eye.z; push.camPos[3] = pt.p33;
        push.camDir[0] = pt.dir.x; push.camDir[1] = pt.dir.y; push.camDir[2] = pt.dir.z; push.camDir[3] = pt.p43;
        push.camRightT[0] = pt.right.x * pt.tanX; push.camRightT[1] = pt.right.y * pt.tanX; push.camRightT[2] = pt.right.z * pt.tanX;
        push.camTopT[0] = pt.top.x * pt.tanY; push.camTopT[1] = pt.top.y * pt.tanY; push.camTopT[2] = pt.top.z * pt.tanY;
        return push;
    }

    // Screen box of a sphere; false when it is behind the eye or off screen.
    bool SphereBox(const ProjTerms& pt, const Fvector& v, float radius, VkExtent2D extent, VkRect2D& box)
    {
        const float z = pt.dir.dotproduct(v);
        if (z <= radius) return false;
        const auto bounds = [&](float xy, float tanHalf, u32 pixels, int& origin, u32& size) {
            const float q = xy / z;
            const float centre = 0.5f * pixels * (1.f + q / tanHalf);
            const float pad = 1.f + 0.5f * pixels * radius * (1.f + fabsf(q)) / ((z-radius)*tanHalf);
            origin = int(std::clamp(floorf(centre-pad), 0.f, float(pixels)));
            size = u32(std::clamp(ceilf(centre+pad), float(origin), float(pixels))) - origin;
        };
        bounds(pt.right.dotproduct(v), pt.tanX, extent.width, box.offset.x, box.extent.width);
        bounds(-pt.top.dotproduct(v), pt.tanY, extent.height, box.offset.y, box.extent.height);
        return box.extent.width && box.extent.height;
    }

    // Scene depth to sampled, open the colour scope, bind. One descriptor write per frame:
    // the second pass of a frame may not update a set the first one has already recorded.
    void BeginSources(FrameContext& ctx)
    {
        VkCommandBuffer cmd = ctx.cmd;
        SceneDepthToSampled(cmd);   // lamp faces sample it in the fragment shader
        const u32 slot = CommandManager.GetCurrentFrame() % kFramesInFlight;
        if (s_depthFrame != RV().frameIndex) {
            s_depthFrame = RV().frameIndex;
            VK::DescriptorWriter(s_set[slot])
                .ImageSampler(0, Swapchain.m_DepthView, ShadowMap::GetSampler())
                .Flush();
        }
        VK::RenderingBuilder(ctx.extent).Color(ctx.colorView).BeginPlain(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_layout, 0, 1, &s_set[slot], 0, nullptr);
    }

    void EndSources(FrameContext& ctx)
    {
        const VkRect2D full{{0,0},ctx.extent};
        vkCmdSetScissor(ctx.cmd, 0, 1, &full);
        vkCmdEndRendering(ctx.cmd);
        // Deferred: the next pass's declared use decides the layout, and ExecutePasses
        // closes the window if nothing does. Under r_fg_barriers 0 this restores here,
        // because that path changes no layouts. See vk_framegraph.h.
        SceneDepthEndSample(ctx.cmd);
    }
}  // anon namespace

void Pass_LampTubes(FrameContext& ctx)
{
    if (ctx.cmd == VK_NULL_HANDLE || !RImplementation.b_loaded) return;
    const Fvector eye = RV().vCameraPosition;
    const auto& FL = Lights::CollectFrame(eye);
    bool any = false;
    for (u32 i = 0; i < FL.count && !any; ++i) any = FL.tube[i] != 0;
    if (!any || !Init()) return;

    const ProjTerms pt = DeriveProjTerms(RV().mFullTransform);
    BeginSources(ctx);
    ConePush push = CameraPush(eye, pt);
    for (u32 i = 0; i < FL.count; ++i) {
        if (!FL.tube[i]) continue;
        const Lights::Tube& tube = Lights::GetTube(FL.tube[i] - 1u);
        Fvector v; v.sub(tube.centre, eye);
        VkRect2D box{};
        if (!SphereBox(pt, v, tube.half + tube.radius, ctx.extent, box)) {
            if (v.magnitude() > tube.half + tube.radius + 0.5f) continue;
            box = {{0,0},ctx.extent};   // the eye is beside it
        }
        vkCmdSetScissor(ctx.cmd, 0, 1, &box);
        push.source = FL.gpu[i];
        // The lamp's intensity over the burning tube's side area 2r*l.
        const float area = 4.f * tube.radius * tube.half;
        // A reflector's colour is its beam: the tube itself shows the bare intensity.
        const float w = FL.gpu[i].color[3];
        const float bare = Lights::TubeBare(w);
        for (int c = 0; c < 3; ++c) push.source.color[c] = FL.gpu[i].color[c] * bare / area;
        push.source.color[3] = Lights::TubeReach(w);   // the shader's tube branch
        push.source.pos[0] = tube.centre.x; push.source.pos[1] = tube.centre.y; push.source.pos[2] = tube.centre.z;
        push.source.dir[0] = tube.axis.x * tube.half; push.source.dir[1] = tube.axis.y * tube.half;
        push.source.dir[2] = tube.axis.z * tube.half; push.source.dir[3] = tube.radius;
        vkCmdPushConstants(ctx.cmd, s_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
        vkCmdDraw(ctx.cmd, 3, 1, 0, 0);
    }
    EndSources(ctx);
}

void Pass_LightCones(FrameContext& ctx)
{
    if (ctx.cmd == VK_NULL_HANDLE)  return;
    if (!RImplementation.b_loaded)
    {
        SynthCones::Clear();
        return;
    }
    SynthCones::RefreshEmitters();
    const Fvector eye = RV().vCameraPosition;
    const auto& FL = Lights::CollectFrame(eye);
    if (ps_r_light_cone_synth) {
        // 1) Refresh the persistent store from this frame's carrier submissions
        // (only carriers actually DRAWN submit — off-screen ones keep their
        // last record; see the LightRec comment).
        if (SynthCones::s_frameTag == RV().frameIndex)
        for (size_t ei = 0; ei < SynthCones::s_entries.size(); ++ei) {
            const auto& e = SynthCones::s_entries[ei];
            const vkSynthBeams& S = e.vis->m_SynthBeams;
            for (u32 bi = 0; bi < S.count; ++bi) {
                const vkSynthBeam& sb = S.b[bi];
                Fvector apex; e.xform.transform_tiny(apex, sb.apex);
                apex.y += ps_r_light_cone_lift;   // fan quads hang just below the lamp
                Fvector dir;  e.xform.transform_dir(dir, sb.dir);
                if (dir.magnitude() < 1e-5f) continue;
                dir.normalize();

                // Headlights/searchlights shine tens of metres, not the short
                // fan the artist modelled — reach drives both the light range
                // and the visible beam (per-pixel depth cuts it at geometry).
                const float reach = std::clamp(sb.len * ps_r_light_cone_reach, 0.5f, 100.f);

                auto& rec  = SynthCones::s_lights[{e.vis, int(bi)}];
                rec.owner = SynthCones::LightOwner(e.vis);
                rec.shown  = true;
                rec.apex   = apex;
                rec.dir    = dir;
                rec.len    = reach;
                rec.tanH   = sb.tanH;
                rec.apexR  = sb.apexR;
                e.xform.transform_tiny(rec.face, sb.aperture);
                rec.selfLit = sb.selfLit;
                rec.rgb    = S.rgb;
                // Back the beam with a REAL spot light: surfaces lit, spot
                // shadow-map competition (shadow=true — the flashlight still
                // wins while ON: it sits at the eye = always nearest), fog glow.
                if (ps_r_light_cone_power > 0.f) {
                    if (!rec.L) { rec.L = xr_new<vkLight>(); rec.L->type = IRender_Light::SPOT; }
                    vkLight* L = rec.L;
                    std::lock_guard<std::mutex> lightLock(Lights::RegistryMutex());   // CollectFrame (main) reads these fields
                    L->active     = true;
                    L->shadow     = true;
                    L->volumetric = true;
                    L->synthBeam  = true;
                    L->pos        = apex;
                    L->dir        = dir;
                    L->freshAim   = true;
                    L->range      = reach;
                    L->cone       = 2.f * atanf(std::max(sb.tanH, 0.05f));
                    L->color.set(rec.rgb.x * ps_r_light_cone_power,
                                 rec.rgb.y * ps_r_light_cone_power,
                                 rec.rgb.z * ps_r_light_cone_power, 1.f);
                } else if (rec.L) { std::lock_guard<std::mutex> g(Lights::RegistryMutex()); rec.L->active = false; }
            }
        }

    }
    const ProjTerms pt = DeriveProjTerms(RV().mFullTransform);
    if (!Init())     return;

    VkCommandBuffer cmd = ctx.cmd;
    BeginSources(ctx);
    ConePush push = CameraPush(eye, pt);
    // A spot with a visible fixture needs an emitting aperture even in
    // clear air. No halo texture. Bloom operates on this HDR surface.
    for (u32 i = 0; i < FL.count; ++i) {
        const auto& l = FL.gpu[i];
        if (l.color[3] < 0.5f || !(FL.flashFlag[i] || FL.volFlag[i] || FL.synthFlag[i])) continue;
        Fvector face{l.pos[0], l.pos[1], l.pos[2]};
        float radius = 0.025f;
        if (FL.synthFlag[i]) {
            const auto& pool = SynthCones::s_lights;
            auto it = std::find_if(pool.begin(), pool.end(), [&](const auto& pair) {
                return Lights::KeyOf(pair.second.L) == FL.src[i];
            });
            if (it == pool.end() || it->second.selfLit) continue;
            face = it->second.face;
            if (it->second.apexR > 0.f) radius = it->second.apexR;
        }
        push.camRightT[3] = radius;
        Fvector v; v.sub(face, eye);
        VkRect2D box{};
        if (-FL.srcDir[i].dotproduct(v) <= 0.f || !SphereBox(pt, v, radius, ctx.extent, box)) continue;
        vkCmdSetScissor(cmd, 0, 1, &box);
        push.source = l;
        for (int c = 0; c < 3; ++c) push.source.color[c] = FL.sourceColor[i][c];
        push.source.pos[0] = face.x;
        push.source.pos[1] = face.y;
        push.source.pos[2] = face.z;
        vkCmdPushConstants(cmd, s_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
        vkCmdDraw(cmd, 3, 1, 0, 0);
    }
    EndSources(ctx);
}

void LightCones_Destroy()
{
    SynthCones::Clear();
    if (VulkanHW.m_Device == VK_NULL_HANDLE) return;
    if (s_pipeline)  { vkDestroyPipeline(VulkanHW.m_Device, s_pipeline, nullptr); s_pipeline = VK_NULL_HANDLE; }
    if (s_layout)    { vkDestroyPipelineLayout(VulkanHW.m_Device, s_layout, nullptr); s_layout = VK_NULL_HANDLE; }
    if (s_pool)      { vkDestroyDescriptorPool(VulkanHW.m_Device, s_pool, nullptr); s_pool = VK_NULL_HANDLE; }
    if (s_setLayout) { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_setLayout, nullptr); s_setLayout = VK_NULL_HANDLE; }
    for (u32 i = 0; i < kFramesInFlight; ++i) s_set[i] = VK_NULL_HANDLE;
    s_inited = false; s_failed = false;
}

}  // namespace VK
