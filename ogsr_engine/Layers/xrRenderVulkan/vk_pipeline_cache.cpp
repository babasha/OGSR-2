// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

#include "stdafx.h"
#include "vk_pipeline_cache.h"
#include "vk_rr_guides.h"        // VK::RRGuide — guide attachments on the opaque scope pipelines
#include "vk_gfx_pipeline.h"    // GfxPipelineBuilder
#include "vk_swapchain.h"
#include "vk_scene_color.h"   // HDR scene target format (passes render to it, not the swapchain)
#include "vk_shaders.h"
#include "vk_world_material.h"  // descriptor set 0 layout
#include "vk_env_light.h"       // descriptor set 1 layout (per-frame sun/hemi/ambient)
#include "vk_pass_ssao.h"      // GTAO normal RT format (statics normal G-buffer target)
#include "vk_motionvec.h"      // MV target format — the depth prepass carries it as a colour attachment (r_mv_prepass)
#include "vk_render_view.h"    // RV().frameIndex
#include "HW_Vulkan.h"

#include "../../xr_3da/device.h"   // load_screen_renderer

#include <unordered_map>
#include <unordered_set>
#include <thread>          // variant builds run off the render thread
#include <mutex>
#include <condition_variable>
#include <deque>
#include <functional>
#include <atomic>
#include <memory>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
#include <utility>

// Terrain POM depth offset (SSFX port): the getters pick the zoff pipeline
// variants (FS depth export) when both are on, so call sites stay unchanged.
extern int   ps_r_pom_terrain;   // r_pom_terrain (vk_console_min.cpp)
extern int   ps_r_two_sided;    // r_two_sided — 1 = draw the back faces of solid statics too
extern int   ps_r_world_flat;    // r_world_flat — R1-class statics probe
extern int   ps_r_pipe_stats;    // r_pipe_stats — terrain pipelines report registers/SLM (PipeStats::Dump)
extern float ps_r_pom_zoff;      // r_pom_zoff — depth-offset strength (0 = off)

// r_prewarm_async -- see vk_console_min.cpp. Global scope on purpose: a
// namespace-scope extern mangles differently and silently fails to bind.
extern int ps_r_prewarm_async;

namespace VK { namespace PipelineCache {

namespace {
    VkPipelineLayout                       s_Layout      = VK_NULL_HANDLE;
    VkPipelineCache                        s_CacheObject = VK_NULL_HANDLE;  // shared, disk-backed
    VkShaderModule                         s_WorldLmapVS = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldLmapFS = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldVlitVS = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldVlitFS = VK_NULL_HANDLE;
    // Cluster-LOD crossfade variants (r_cluster_fade): same shaders + a flat
    // fade varying decoded from gl_InstanceIndex and a Bayer screen-door discard.
    // Used ONLY by the GPU-driven world path — the shared modules above must not
    // change (their interface is also consumed by the tess/wmark pipelines).
    VkShaderModule                         s_WorldLmapInstVS = VK_NULL_HANDLE;   // instanced host scene
    VkShaderModule                         s_WorldVlitInstVS = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldLmapFadeVS = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldLmapFadeFS = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldVlitFadeVS = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldVlitFadeFS = VK_NULL_HANDLE;
    // EARLY_ZTEST twins of the world FS modules (see Init + EarlyTwin).
    VkShaderModule                         s_WorldLmapEarlyFS     = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldVlitEarlyFS     = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldLmapFadeEarlyFS = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldVlitFadeEarlyFS = VK_NULL_HANDLE;
    // r_world_flat twins: [0..3] = lmap, vlit, lmap_fade, vlit_fade; [4..7] = same with the EARLY_ZTEST forced depth test.
    VkShaderModule                         s_WorldFlatFS[8] = {};
    // r_world_bindless (10-09): base world module -> its *_bl twin (world_bindless.glsl), the bindless material set
    // layout, and the world layout built on it. Ready only when every loaded base module has its twin.
    xr_map<VkShaderModule, VkShaderModule> s_BindlessTwin;
    VkDescriptorSetLayout                  s_BindlessSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout                       s_LayoutBindless    = VK_NULL_HANDLE;
    u32                                    s_BindlessMaxTex    = 0;
    bool                                   s_BindlessReady     = false;
    std::unordered_map<Key, VkPipeline>    s_Pipelines;
    std::unordered_map<u32, VkPipeline> s_relief;
    VkShaderModule reliefTES{}, reliefNormalFS{}, reliefMesh{};
    VkPipelineLayout meshLayout{};
    // Frame-global world variant bits (WS_FRAME subset), stamped once per frame by
    // Pass_World via SetFrameSpecMask(). Default = full path until first stamp.
    u8                                     s_FrameSpecMask = WorldSpec::WS_FRAME;

    // World heightmap tessellation (R4 TESS_HM): TCS/TES pair per sub-layout.
    // All four must load (and the device feature be enabled) for tess keys.
    VkShaderModule                         s_WorldLmapTCS = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldLmapTES = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldVlitTCS = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldVlitTES = VK_NULL_HANDLE;
    VkShaderModule                         s_WorldTerrainTCS = VK_NULL_HANDLE;  // snow footprint tessellation
    VkShaderModule                         s_WorldTerrainTES = VK_NULL_HANDLE;

    // Terrain splatting: own layout + single lazily-built pipeline + shaders.
    VkShaderModule                         s_TerrainVS       = VK_NULL_HANDLE;
    VkShaderModule                         s_TerrainFS       = VK_NULL_HANDLE;
    VkShaderModule                         s_TerrainFlatFS   = VK_NULL_HANDLE;   // r_world_flat: R1-class terrain (TERRAIN_FLAT)
    VkPipelineLayout                       s_TerrainLayout   = VK_NULL_HANDLE;
    // Terrain COLOR pipelines keyed by (zoff<<8 | world-variant mask) — the uber-FS
    // spec variants (Inc 1) apply to terrain too. Depth-prepass variants stay single.
    std::unordered_map<u32, VkPipeline>    s_TerrainColorPipelines;
    VkPipeline                             s_TerrainDepthPipeline = VK_NULL_HANDLE;   // snow-displaced depth-prepass variant
    // Terrain POM DEPTH OFFSET variants (r_pom_zoff, SSFX port): color FS that
    // exports the displaced gl_FragDepth + a prepass FS writing the same depth
    // (so GTAO / VSM resolve see the carved surface). Getters switch on the cvar.
    VkShaderModule                         s_TerrainFSZoff        = VK_NULL_HANDLE;
    VkShaderModule                         s_TerrainDepthFS       = VK_NULL_HANDLE;
    VkPipeline                             s_TerrainDepthPipelineZoff = VK_NULL_HANDLE;
    // MV-carrying twins (r_mv_prepass): identical state, plus the prepass scope's
    // RG16F motion attachment declared with colorWriteMask 0. Terrain never moves
    // under its own power — the resolve reconstructs it from depth.
    VkPipeline                             s_TerrainDepthPipelineMV     = VK_NULL_HANDLE;
    VkPipeline                             s_TerrainDepthPipelineZoffMV = VK_NULL_HANDLE;

    // Sun shadow caster: depth-only VS (no FS), own layout (push: mat4 lightMVP),
    // per-stride lazily-built pipelines into the shadow map's D32 format.
    VkShaderModule                         s_DepthVS         = VK_NULL_HANDLE;
    VkPipelineLayout                       s_DepthLayout     = VK_NULL_HANDLE;
    std::unordered_map<u32, VkPipeline>    s_DepthPipelines;

    // Depth-prepass dither variant for the cluster-LOD crossfade (vk_world_gpu
    // DrawDepth when r_cluster_fade > 0). Same layout as the solid depth path.
    VkShaderModule                         s_DepthFadeVS     = VK_NULL_HANDLE;
    VkShaderModule                         s_DepthFadeFS     = VK_NULL_HANDLE;
    std::unordered_map<u32, VkPipeline>    s_DepthFadePipelines;

    // Alpha-tested caster variant (foliage silhouettes): VS+FS, material set 0,
    // pipelines keyed by (stride << 8) | tcOffset.
    VkShaderModule                         s_DepthATVS       = VK_NULL_HANDLE;
    VkShaderModule                         s_DepthATFS       = VK_NULL_HANDLE;
    VkPipelineLayout                       s_DepthATLayout   = VK_NULL_HANDLE;
    std::unordered_map<u32, VkPipeline>    s_DepthATPipelines;

    // STATICS normal G-buffer for GTAO (world_normal.{vert,frag}): solid + the
    // alpha-tested twin. Own layouts — the push block is 112 B (mvp + model rows
    // + uvScale/alphaRef), wider than either depth layout's range.
    VkShaderModule                         s_NormalVS        = VK_NULL_HANDLE;
    VkShaderModule                         s_NormalFS        = VK_NULL_HANDLE;
    VkPipelineLayout                       s_NormalLayout    = VK_NULL_HANDLE;
    std::unordered_map<u32, VkPipeline>    s_NormalPipelines;
    VkShaderModule                         s_NormalBlVS      = VK_NULL_HANDLE;
    VkShaderModule                         s_NormalBlFS      = VK_NULL_HANDLE;
    VkPipelineLayout                       s_NormalBlLayout  = VK_NULL_HANDLE;
    VkShaderModule                         s_NormalATVS      = VK_NULL_HANDLE;
    VkShaderModule                         s_NormalATFS      = VK_NULL_HANDLE;
    VkPipelineLayout                       s_NormalATLayout  = VK_NULL_HANDLE;
    std::unordered_map<u32, VkPipeline>    s_NormalATPipelines;

    constexpr const char* kCacheFile = "vk_pipeline_cache.bin";  // under $app_data_root$

#ifdef __SWITCH__
    void StartAutoSave(const char* path, size_t seeded);
    void StopAutoSave();
#endif

    // Create the shared VkPipelineCache, seeding it from last run's on-disk blob.
    // The blob has a vendor/device/driver-UUID header. A driver may ignore a stale or
    // damaged blob, or reject it: then start empty, never without a cache object.
    void CreateCacheObject()
    {
        if (s_CacheObject != VK_NULL_HANDLE) return;

        xr_vector<u8> initial;
        string_path fn;
        FS.update_path(fn, "$app_data_root$", kCacheFile);
        if (IReader* r = FS.r_open(fn)) {
            const size_t n = (size_t)r->length();
            if (n) { initial.resize(n); memcpy(initial.data(), r->pointer(), n); }
            FS.r_close(r);
        }

        VkPipelineCacheCreateInfo ci{};
        ci.sType           = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        ci.initialDataSize = initial.size();
        ci.pInitialData    = initial.empty() ? nullptr : initial.data();

        VkResult res = vkCreatePipelineCache(VulkanHW.m_Device, &ci, nullptr, &s_CacheObject);
        if (res != VK_SUCCESS && ci.initialDataSize) {
            Msg("![VK PipelineCache] disk cache rejected (%d), retrying empty", res);
            ci.initialDataSize = 0;
            ci.pInitialData = nullptr;
            res = vkCreatePipelineCache(VulkanHW.m_Device, &ci, nullptr, &s_CacheObject);
        }
        if (res != VK_SUCCESS) {
            Msg("![VK PipelineCache] vkCreatePipelineCache failed (%d); pipelines will build uncached", res);
            s_CacheObject = VK_NULL_HANDLE;
            return;
        }
        Msg("[VK PipelineCache] cache object ready (%zu bytes seeded from disk)", ci.initialDataSize);
#ifdef __SWITCH__
        StartAutoSave(fn, ci.initialDataSize);
#endif
    }

#ifdef __SWITCH__
    // The blob is only written in Destroy(), and a Switch game is closed with HOME, which never gets there: every run
    // started cold. A background thread saves it once a minute while it grows (written to .tmp, then swapped in, so
    // a run killed mid-write keeps the previous file). VkPipelineCache is internally synchronized (no
    // EXTERNALLY_SYNCHRONIZED flag), so reading it here races nothing; the path is resolved once on this thread so the
    // worker never touches the FS locator.
    std::atomic<bool> s_autoSaveRun{false};
    std::mutex s_autoSaveMx;   // held while the worker reads the cache; Destroy takes it before vkDestroyPipelineCache
    void StopAutoSave()
    {
        s_autoSaveRun.store(false);
        std::lock_guard<std::mutex> lk(s_autoSaveMx);   // waits out a save in progress
    }
    void StartAutoSave(const char* path, size_t seeded)
    {
        if (s_autoSaveRun.exchange(true))
            return;
        // ⚠FS.update_path gives a '\'-separated path; a bare fopen on Horizon cannot open it (the v97 cache trap). nfs2:
        // the first two runs of nfs1 never saved once -- every fopen below failed and `continue`d without a word.
        std::string p(XR_OSPATH(path));
        Msg("[VK PipelineCache] auto-save armed: %s (every 60 s while it grows)", p.c_str());
        std::thread([p, seeded] {
            bool warned = false;
            size_t last = seeded;
            for (int tick = 0; s_autoSaveRun.load(); ++tick)
            {
                for (int i = 0; i < 60 && s_autoSaveRun.load(); ++i)
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                std::lock_guard<std::mutex> lk(s_autoSaveMx);
                const VkPipelineCache cache = s_CacheObject;
                if (!s_autoSaveRun.load() || cache == VK_NULL_HANDLE)
                    break;
                size_t sz = 0;
                if (vkGetPipelineCacheData(VulkanHW.m_Device, cache, &sz, nullptr) != VK_SUCCESS || sz <= last)
                    continue;
                std::vector<u8> data(sz);
                if (vkGetPipelineCacheData(VulkanHW.m_Device, cache, &sz, data.data()) != VK_SUCCESS)
                    continue;
                const std::string tmp = p + ".tmp";
                FILE* f = fopen(tmp.c_str(), "wb");
                if (!f)
                {
                    if (!warned)
                        Msg("! [VK PipelineCache] auto-save: cannot open '%s' for writing (errno %d)", tmp.c_str(), errno);
                    warned = true;
                    continue;
                }
                const bool ok = fwrite(data.data(), 1, sz, f) == sz;
                fclose(f);
                if (ok)
                {
                    remove(p.c_str()); // fsdev's rename does not replace an existing file
                    if (rename(tmp.c_str(), p.c_str()) == 0)
                    {
                        Msg("[VK PipelineCache] auto-save %zu -> %zu bytes", last, sz);
                        last = sz;
                    }
                }
            }
        }).detach();
    }
#endif

    // Serialize the cache blob back to disk so the next run warm-starts.
    void SaveCacheObject()
    {
        if (s_CacheObject == VK_NULL_HANDLE) return;

        size_t sz = 0;
        if (vkGetPipelineCacheData(VulkanHW.m_Device, s_CacheObject, &sz, nullptr) != VK_SUCCESS || sz == 0)
            return;

        xr_vector<u8> data(sz);
        if (vkGetPipelineCacheData(VulkanHW.m_Device, s_CacheObject, &sz, data.data()) != VK_SUCCESS)
            return;

        string_path fn;
        FS.update_path(fn, "$app_data_root$", kCacheFile);
#ifdef _WIN32
        const std::string tmp = std::string(fn) + ".tmp";
        FILE* file = fopen(tmp.c_str(), "wb");
        if (!file) {
            Msg("![VK PipelineCache] cannot open %s", tmp.c_str());
            return;
        }
        const bool complete = fwrite(data.data(), 1, sz, file) == sz;
        const bool closed = fclose(file) == 0;
        if (!complete || !closed ||
            !MoveFileExA(tmp.c_str(), fn, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            remove(tmp.c_str());
            Msg("![VK PipelineCache] failed to save %s", fn);
            return;
        }
        Msg("[VK PipelineCache] saved %zu bytes -> %s", sz, fn);
#else
        if (IWriter* w = FS.w_open(fn)) {
            w->w(data.data(), (u32)sz);
            FS.w_close(w);
            Msg("[VK PipelineCache] saved %zu bytes -> %s", sz, fn);
        } else {
            Msg("![VK PipelineCache] could not open %s for write", fn);
        }
#endif
    }

    // Push range, shared by VS+FS(+TCS/TES) — matches the PushConstants block
    // in world_{lmap,vlit}.{vert,frag,tesc,tese}.glsl:
    //   mat4  mvp         — offset 0,  64 bytes
    //   vec2  uvScale     — offset 64,  8 bytes
    //   float alphaRef    — offset 72   (<0 disables aref discard)
    //   float detailScale — offset 76
    //   float dynHemi     — offset 80
    //   float tessMax     — offset 84   (0 = tessellation off)
    //   float tessNear    — offset 88   (full-factor distance, m)
    //   float tessFar     — offset 92   (factor-1 / flat distance, m)
    //   vec4  eyeHeight   — offset 96   (xyz camera pos, w displacement amplitude)
    //   float pnScale     — offset 112  (PN-triangle curvature; TCS/TES only)
    // FS material IDs occupy 116 and 120. Rigid dynamics reuse only the
    // tessellation block (84..115) for i, j and c.xy, then c.z at 124.
    constexpr u32 kPushSize = 128;
}

// Defined below; GetTerrainPipeline() (right after Init) needs it forward.
static void BuildVertexInputForStride(u32 stride, u32 tcOffset,
                                      VkVertexInputBindingDescription&  binding,
                                      VkVertexInputAttributeDescription attrs[6]);

// Fill a VkSpecializationInfo (+ its backing storage) for the world uber-FS variant
// bits. The caller owns vals/entries/info so they outlive vkCreateGraphicsPipelines.
// Order MUST match the SpecId decorations in shaders/world_variants.glsl (POM=0 ..
// DEBUG=4, FEEDBACK=5, DDGI=6, RRGUIDE=7, LAMPSH=8). Passed to the FRAGMENT stage only
// (VS/TCS/TES declare no spec constants).
static void BuildWorldSpecInfo(u8 mask, bool rrGuides, VkBool32 vals[kWorldSpecCount],
                               VkSpecializationMapEntry entries[kWorldSpecCount], VkSpecializationInfo& info)
{
    const u8 bits[7] = { WS_POM, WS_SNOW, WS_WET, WS_IBL, WS_DEBUG, WS_FEEDBACK, WS_DDGI };
    for (u32 i = 0; i < 7; ++i) {
        vals[i]    = (mask & bits[i]) ? VK_TRUE : VK_FALSE;
        entries[i] = { i, i * (u32)sizeof(VkBool32), sizeof(VkBool32) };
    }
    // SpecId 7 — RR guide writes. Deliberately NOT a WorldSpec mask bit: it must
    // track the pipeline's ATTACHMENT LIST (Key::rrGuides), not the frame-global
    // weather/debug mask, and folding it into the mask would let r_uber_variants 0
    // (which forces WS_ALL) switch the guides on with RR off.
    vals[7]    = rrGuides ? VK_TRUE : VK_FALSE;
    entries[7] = { 7u, 7u * (u32)sizeof(VkBool32), sizeof(VkBool32) };
    // SpecId 8 -- lamp shadow lookups (WS_LAMPSH, the mask's top bit).
    vals[8]    = (mask & WS_LAMPSH) ? VK_TRUE : VK_FALSE;
    entries[8] = { 8u, 8u * (u32)sizeof(VkBool32), sizeof(VkBool32) };
    info = {};
    info.mapEntryCount = kWorldSpecCount;
    info.pMapEntries   = entries;
    info.dataSize      = kWorldSpecCount * sizeof(VkBool32);   // covers every entry (was 7 words for 8 entries)
    info.pData         = vals;
}

void SetFrameSpecMask(u8 mask) { s_FrameSpecMask = mask & WS_FRAME; }
void FillWorldSpecInfo(u8 mask, bool rrGuides, VkBool32* vals, VkSpecializationMapEntry* entries,
                       VkSpecializationInfo& info)
{
    BuildWorldSpecInfo(mask, rrGuides, vals, entries, info);
}
u8   GetFrameSpecMask()        { return s_FrameSpecMask; }

VkPipelineLayout GetLayout()      { return s_Layout; }
VkPipelineLayout      GetLayoutBindless()         { return s_BindlessReady ? s_LayoutBindless : VK_NULL_HANDLE; }
VkDescriptorSetLayout GetWorldBindlessSetLayout() { return s_BindlessSetLayout; }
u32                   WorldBindlessMaxTextures()  { return s_BindlessMaxTex; }
bool                  WorldBindlessReady()        { return s_BindlessReady; }
VkPipelineCache  GetCacheObject() { return s_CacheObject; }
VkShaderModule   WorldLmapVS() { return s_WorldLmapVS; }
VkShaderModule   WorldLmapFS() { return s_WorldLmapFS; }
VkShaderModule   WorldVlitVS() { return s_WorldVlitVS; }
VkShaderModule   WorldVlitFS() { return s_WorldVlitFS; }
VkShaderModule   WorldLmapInstVS() { return s_WorldLmapInstVS; }
static VkShaderModule hdEarlyFS, hdFlatFS, hdFlatEarlyFS;
static VkShaderModule s_WorldLmapGlassFS, s_WorldVlitGlassFS;   // Key::glass
static VkShaderModule hdVS, hdFS, hdNormalVS, hdDepthVS;
VkShaderModule HDVS() { return hdVS; }
VkShaderModule HDFS() { return hdFS; }
VkShaderModule   WorldVlitInstVS() { return s_WorldVlitInstVS; }
VkShaderModule   WorldLmapFadeVS() { return s_WorldLmapFadeVS; }
VkShaderModule   WorldLmapFadeFS() { return s_WorldLmapFadeFS; }
VkShaderModule   WorldVlitFadeVS() { return s_WorldVlitFadeVS; }
VkShaderModule   WorldVlitFadeFS() { return s_WorldVlitFadeFS; }

bool TessAvailable()
{
    return VulkanHW.m_bTessellationSupported
        && s_WorldLmapTCS != VK_NULL_HANDLE && s_WorldLmapTES != VK_NULL_HANDLE
        && s_WorldVlitTCS != VK_NULL_HANDLE && s_WorldVlitTES != VK_NULL_HANDLE;
}

VkShaderStageFlags GetPushStages()
{
    VkShaderStageFlags f = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    if (VulkanHW.m_bTessellationSupported)
        f |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    return f;
}

bool Init()
{
    if (s_Layout) return true;  // idempotent

    // Bring the shared, disk-backed cache up first so every pipeline produced
    // this run (here + Pass_Sky + Pass_Skinned) feeds and warm-starts from it.
    CreateCacheObject();

    if (!g_ShaderManager) {
        g_ShaderManager = xr_new<VK::CVulkanSPIRVLoader>();
        Msg("[VK PipelineCache] Created g_ShaderManager (lazy init)");
    }

    // Switch v98: the console shipped these as world_*_nx2.vert.spv; the canonical names hold the same source.
    s_WorldLmapVS = g_ShaderManager->Load("world_lmap.vert.spv");
    s_WorldLmapFS = g_ShaderManager->Load("world_lmap.frag.spv");
    s_WorldVlitVS = g_ShaderManager->Load("world_vlit.vert.spv");
    s_WorldVlitFS = g_ShaderManager->Load("world_vlit.frag.spv");
    s_WorldLmapFadeVS = g_ShaderManager->Load("world_lmap_fade.vert.spv");
    s_WorldLmapFadeFS = g_ShaderManager->Load("world_lmap_fade.frag.spv");
    s_WorldVlitFadeVS = g_ShaderManager->Load("world_vlit_fade.vert.spv");
    s_WorldVlitFadeFS = g_ShaderManager->Load("world_vlit_fade.frag.spv");
    if (!s_WorldLmapFadeVS || !s_WorldLmapFadeFS || !s_WorldVlitFadeVS || !s_WorldVlitFadeFS)
        Msg("![VK PipelineCache] world *_fade shaders missing — cluster crossfade (r_cluster_fade) disabled");
    // EARLY_ZTEST twins (same sources, glslc -DEARLY_ZTEST): forced early depth
    // test so the streaming-feedback atomic (an FS side effect that forbids
    // automatic early-Z) never executes for occluded fragments. Bound ONLY to
    // no-z-write statics pipelines — see EarlyTwin() in CreatePipeline.
    // Optional: missing modules fall back to the normal FS (correct, just slow).
    s_WorldLmapEarlyFS     = g_ShaderManager->Load("world_lmap_earlyz.frag.spv");
    s_WorldVlitEarlyFS     = g_ShaderManager->Load("world_vlit_earlyz.frag.spv");
    s_WorldLmapFadeEarlyFS = g_ShaderManager->Load("world_lmap_fade_earlyz.frag.spv");
    s_WorldVlitFadeEarlyFS = g_ShaderManager->Load("world_vlit_fade_earlyz.frag.spv");
    {
        // r_world_flat: the WORLD_FLAT twins (compile_all.bat :onedef) -- R1 statics with the live sun shadow
        // (nx_sun_shadow.glsl, nfs43-47). The Switch shipped them as world_*_r8[_earlyz].frag.spv.
        static const char* const kFlat[8] = { "world_lmap_flat.frag.spv", "world_vlit_flat.frag.spv", "world_lmap_fade_flat.frag.spv", "world_vlit_fade_flat.frag.spv",
                                              "world_lmap_flat_earlyz.frag.spv", "world_vlit_flat_earlyz.frag.spv", "world_lmap_fade_flat_earlyz.frag.spv", "world_vlit_fade_flat_earlyz.frag.spv" };
        if (ps_r_world_flat)
            for (int i = 0; i < 8; ++i)
                s_WorldFlatFS[i] = g_ShaderManager->Load(kFlat[i]);
    }
    s_WorldLmapGlassFS = g_ShaderManager->Load("world_lmap_glass.frag.spv");
    s_WorldVlitGlassFS = g_ShaderManager->Load("world_vlit_glass.frag.spv");
    if (!s_WorldLmapGlassFS || !s_WorldVlitGlassFS)
        Msg("![VK PipelineCache] world_*_glass shaders missing — windows draw as plain blended textures");
    if (!s_WorldLmapEarlyFS || !s_WorldVlitEarlyFS)
        Msg("![VK PipelineCache] world *_earlyz shaders missing — statics keep the late-Z uber-FS (slow)");

    // Instanced world VS variants (vk_instance_gpu, host/editor scenes). Optional:
    // missing modules just keep the host scene on the CPU RenderQueue.
    s_WorldLmapInstVS = g_ShaderManager->Load("world_lmap_inst.vert.spv");
    hdVS = g_ShaderManager->Load("world_hd.vert.spv");
    hdFS = g_ShaderManager->Load("world_hd.frag.spv");
    hdEarlyFS = g_ShaderManager->Load("world_hd_earlyz.frag.spv");
    hdFlatFS = ps_r_world_flat ? g_ShaderManager->Load("world_hd_flat.frag.spv") : VK_NULL_HANDLE;
    hdFlatEarlyFS = ps_r_world_flat ? g_ShaderManager->Load("world_hd_flat_earlyz.frag.spv") : VK_NULL_HANDLE;
    hdDepthVS = g_ShaderManager->Load("hd_depth.vert.spv");
    hdNormalVS = g_ShaderManager->Load("hd_normal.vert.spv");
    s_WorldVlitInstVS = g_ShaderManager->Load("world_vlit_inst.vert.spv");
    if (!s_WorldLmapInstVS || !s_WorldVlitInstVS)
        Msg("![VK PipelineCache] world *_inst shaders missing — instanced host scenes stay on the CPU path");
    if (s_WorldLmapVS == VK_NULL_HANDLE || s_WorldLmapFS == VK_NULL_HANDLE ||
        s_WorldVlitVS == VK_NULL_HANDLE || s_WorldVlitFS == VK_NULL_HANDLE) {
        Msg("![VK PipelineCache] Failed to load world shaders (lmap/vlit, .vert.spv/.frag.spv)");
        return false;
    }

    // Terrain splat shaders — optional; absence just disables the terrain path.
    s_TerrainVS = g_ShaderManager->Load("world_terrain.vert.spv");
    s_TerrainFS = g_ShaderManager->Load("world_terrain.frag.spv");
    // r_world_flat: the TERRAIN_FLAT twin (compile_all.bat :onedef; the Switch shipped it as world_terrain_r4/r5/r6).
    // Optional: missing -> the full terrain FS.
    if (ps_r_world_flat) {
        s_TerrainFlatFS = g_ShaderManager->Load("world_terrain_flat.frag.spv");
    }
    if (s_TerrainVS == VK_NULL_HANDLE || s_TerrainFS == VK_NULL_HANDLE)
        Msg("![VK PipelineCache] terrain splat shaders missing — terrain falls back to single-detail path");
    // POM depth-offset variants (r_pom_zoff) — optional; absence keeps flat depth.
    s_TerrainFSZoff  = g_ShaderManager->Load("world_terrain_zoff.frag.spv");
    s_TerrainDepthFS = g_ShaderManager->Load("world_terrain_depth.frag.spv");
    if (s_TerrainFSZoff == VK_NULL_HANDLE || s_TerrainDepthFS == VK_NULL_HANDLE)
        Msg("![VK PipelineCache] terrain zoff shaders missing (world_terrain_zoff/_depth.frag.spv) — r_pom_zoff disabled");

    // World tessellation TCS/TES — optional; absence keeps the flat pipelines.
    if (VulkanHW.m_bTessellationSupported) {
        s_WorldLmapTCS = g_ShaderManager->Load("world_lmap.tesc.spv");
        s_WorldLmapTES = g_ShaderManager->Load("world_lmap.tese.spv");
        s_WorldVlitTCS = g_ShaderManager->Load("world_vlit.tesc.spv");
        s_WorldVlitTES = g_ShaderManager->Load("world_vlit.tese.spv");
        s_WorldTerrainTCS = g_ShaderManager->Load("world_terrain.tesc.spv");   // snow footprint tess
        s_WorldTerrainTES = g_ShaderManager->Load("world_terrain.tese.spv");
        if (!TessAvailable())
            Msg("![VK PipelineCache] world tess shaders missing (world_*.tesc/.tese.spv) — tessellation disabled");
    }

    // Sun shadow caster VS — optional; absence disables shadow casting.
    s_DepthVS = g_ShaderManager->Load("shadow_depth.vert.spv");
    if (s_DepthVS == VK_NULL_HANDLE)
        Msg("![VK PipelineCache] shadow_depth.vert.spv missing — sun shadow casting disabled");

    s_DepthFadeVS = g_ShaderManager->Load("world_depth_fade.vert.spv");
    s_DepthFadeFS = g_ShaderManager->Load("world_depth_fade.frag.spv");
    if (s_DepthFadeVS == VK_NULL_HANDLE || s_DepthFadeFS == VK_NULL_HANDLE)
        Msg("![VK PipelineCache] world_depth_fade.{vert,frag}.spv missing — cluster crossfade prepass disabled");
    // Alpha-tested caster pair — optional; absence keeps solid-quad shadows.
    s_DepthATVS = g_ShaderManager->Load("shadow_depth_at.vert.spv");
    s_DepthATFS = g_ShaderManager->Load("shadow_depth_at.frag.spv");
    if (s_DepthATVS == VK_NULL_HANDLE || s_DepthATFS == VK_NULL_HANDLE)
        Msg("![VK PipelineCache] shadow_depth_at.{vert,frag}.spv missing — alpha-tested casters disabled");

    // STATICS normal G-buffer pair (GTAO real normals) — optional; absence just
    // keeps GTAO on the depth-derivative normal it used before.
    s_NormalVS   = g_ShaderManager->Load("world_normal.vert.spv");
    s_NormalFS   = g_ShaderManager->Load("world_normal.frag.spv");
    s_NormalATVS = g_ShaderManager->Load("world_normal_at.vert.spv");
    s_NormalATFS = g_ShaderManager->Load("world_normal_at.frag.spv");
    if (s_NormalVS == VK_NULL_HANDLE || s_NormalFS == VK_NULL_HANDLE)
        Msg("![VK PipelineCache] world_normal.{vert,frag}.spv missing — GTAO statics normals disabled");
    if (s_NormalATVS == VK_NULL_HANDLE || s_NormalATFS == VK_NULL_HANDLE)
        Msg("![VK PipelineCache] world_normal_at.{vert,frag}.spv missing — GTAO alpha-tested statics fall back to depth recon");

    VkPushConstantRange pc{};
    pc.stageFlags = GetPushStages();   // VS|FS (+TCS|TES when tess is supported)
    pc.offset     = 0;
    pc.size       = kPushSize;

    // set 0 = material textures; set 1 = per-frame env lighting (sun/hemi/ambient).
    VkDescriptorSetLayout envLayout = EnvLight::GetSetLayout();
    if (envLayout == VK_NULL_HANDLE) {
        Msg("![VK PipelineCache] EnvLight layout not initialised — call EnvLight::Init() first");
        return false;
    }
    VkDescriptorSetLayout setLayouts[2] = { WorldMaterialCache::GetSetLayout(), envLayout };
    if (setLayouts[0] == VK_NULL_HANDLE) {
        Msg("![VK PipelineCache] WorldMaterialCache layout not initialised — call WorldMaterialCache::Init() first");
        return false;
    }

    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = 2;
    plci.pSetLayouts            = setLayouts;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &pc;
    if (reliefMeshEnabled) {
        pc.stageFlags=VK_SHADER_STAGE_MESH_BIT_EXT|VK_SHADER_STAGE_FRAGMENT_BIT;
        if (vkCreatePipelineLayout(VulkanHW.m_Device,&plci,nullptr,&meshLayout)!=VK_SUCCESS) return false;
        pc.stageFlags=GetPushStages();
    }
    if (vkCreatePipelineLayout(VulkanHW.m_Device, &plci, nullptr, &s_Layout) != VK_SUCCESS) {
        Msg("![VK PipelineCache] vkCreatePipelineLayout failed");
        return false;
    }

    // r_world_bindless (10-09): set 0 = { binding 0: sampler2D uWorldTex[] (5 slots per material, partially bound),
    // binding 1: the material records (VS|FS), binding 2: entry -> material (VS) }, set 1 = EnvLight, same push range.
    // The capacity leaves room for the other sets' samplers under the per-stage limit.
    if (VulkanHW.m_bBindlessSupported) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(VulkanHW.m_PhysicalDevice, &props);
        const VkPhysicalDeviceLimits& lim = props.limits;
        u32 cap = _min(_min(lim.maxPerStageDescriptorSampledImages, lim.maxPerStageDescriptorSamplers),
                       _min(lim.maxDescriptorSetSampledImages, lim.maxDescriptorSetSamplers));
        cap = (cap > 128u) ? _min(cap - 128u, 8192u) : 0u;
        if (cap >= 1024u) {
            VkDescriptorSetLayoutBinding bb[4]{};
            bb[0] = { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, cap, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
            bb[1] = { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
            bb[2] = { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr };
            bb[3] = { 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
            const VkDescriptorBindingFlags bf[4] = { VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, 0, 0, 0 };
            VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO };
            bfci.bindingCount = 4; bfci.pBindingFlags = bf;
            VkDescriptorSetLayoutCreateInfo slci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
            slci.pNext = &bfci; slci.bindingCount = 4; slci.pBindings = bb;
            if (vkCreateDescriptorSetLayout(VulkanHW.m_Device, &slci, nullptr, &s_BindlessSetLayout) == VK_SUCCESS) {
                VkDescriptorSetLayout bl[2] = { s_BindlessSetLayout, envLayout };
                VkPipelineLayoutCreateInfo bplci = plci;
                bplci.pSetLayouts = bl;
                if (vkCreatePipelineLayout(VulkanHW.m_Device, &bplci, nullptr, &s_LayoutBindless) != VK_SUCCESS)
                    s_LayoutBindless = VK_NULL_HANDLE;
                s_BindlessMaxTex = cap;
            }
        }
        if (s_LayoutBindless == VK_NULL_HANDLE)
            Msg("![VK PipelineCache] r_world_bindless: no layout (sampler limit %u) -- the world keeps one group per material", cap);
    }
    if (s_LayoutBindless != VK_NULL_HANDLE) {
        // Every world module the GPU world can bind, paired with its twin (compile_all.bat: the same name + "_bl").
        const struct { VkShaderModule base; const char* twin; } kTwins[] = {
            { hdEarlyFS, "world_hd_earlyz_bl.frag.spv" },
            { hdFlatFS, "world_hd_flat_bl.frag.spv" },
            { hdFlatEarlyFS, "world_hd_flat_earlyz_bl.frag.spv" },
            { hdVS, "world_hd_bl.vert.spv" }, { hdFS, "world_hd_bl.frag.spv" },
            { s_WorldLmapVS, "world_lmap_bl.vert.spv" },           { s_WorldVlitVS, "world_vlit_bl.vert.spv" },
            { s_WorldLmapFadeVS, "world_lmap_fade_bl.vert.spv" },  { s_WorldVlitFadeVS, "world_vlit_fade_bl.vert.spv" },
            { s_WorldLmapFS, "world_lmap_bl.frag.spv" },           { s_WorldVlitFS, "world_vlit_bl.frag.spv" },
            { s_WorldLmapFadeFS, "world_lmap_fade_bl.frag.spv" },  { s_WorldVlitFadeFS, "world_vlit_fade_bl.frag.spv" },
            { s_WorldLmapEarlyFS, "world_lmap_earlyz_bl.frag.spv" },          { s_WorldVlitEarlyFS, "world_vlit_earlyz_bl.frag.spv" },
            { s_WorldLmapFadeEarlyFS, "world_lmap_fade_earlyz_bl.frag.spv" }, { s_WorldVlitFadeEarlyFS, "world_vlit_fade_earlyz_bl.frag.spv" },
            { s_WorldFlatFS[0], "world_lmap_flat_bl.frag.spv" },           { s_WorldFlatFS[1], "world_vlit_flat_bl.frag.spv" },
            { s_WorldFlatFS[2], "world_lmap_fade_flat_bl.frag.spv" },      { s_WorldFlatFS[3], "world_vlit_fade_flat_bl.frag.spv" },
            { s_WorldFlatFS[4], "world_lmap_flat_earlyz_bl.frag.spv" },    { s_WorldFlatFS[5], "world_vlit_flat_earlyz_bl.frag.spv" },
            { s_WorldFlatFS[6], "world_lmap_fade_flat_earlyz_bl.frag.spv" }, { s_WorldFlatFS[7], "world_vlit_fade_flat_earlyz_bl.frag.spv" },
        };
        u32 missing = 0;
        for (const auto& t : kTwins) {
            if (t.base == VK_NULL_HANDLE) continue;   // the base is not in use (e.g. no flat twins without r_world_flat)
            if (VkShaderModule m = g_ShaderManager->Load(t.twin)) s_BindlessTwin[t.base] = m;
            else { ++missing; Msg("![VK PipelineCache] r_world_bindless: %s missing", t.twin); }
        }
        s_BindlessReady = (missing == 0) && s_WorldLmapVS && s_WorldVlitVS && s_WorldLmapFS && s_WorldVlitFS;
        Msg("[VK PipelineCache] r_world_bindless: %s (%u twins, %u texture slots = %u materials)",
            s_BindlessReady ? "ready" : "OFF", (u32)s_BindlessTwin.size(), s_BindlessMaxTex, s_BindlessMaxTex / 5u);
    }

    // Terrain pipeline layout: set 0 = the 7-binding terrain set, set 1 = env lighting; same push range.
    if (s_TerrainVS != VK_NULL_HANDLE && s_TerrainFS != VK_NULL_HANDLE) {
        VkDescriptorSetLayout tset = WorldMaterialCache::GetTerrainSetLayout();
        if (tset != VK_NULL_HANDLE) {
            VkDescriptorSetLayout tsetLayouts[2] = { tset, envLayout };
            VkPipelineLayoutCreateInfo tplci{};
            tplci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            tplci.setLayoutCount         = 2;
            tplci.pSetLayouts            = tsetLayouts;
            tplci.pushConstantRangeCount = 1;
            tplci.pPushConstantRanges    = &pc;
            if (vkCreatePipelineLayout(VulkanHW.m_Device, &tplci, nullptr, &s_TerrainLayout) != VK_SUCCESS) {
                Msg("![VK PipelineCache] terrain pipeline layout failed — terrain path disabled");
                s_TerrainLayout = VK_NULL_HANDLE;
            }
        }
    }

    // Shadow caster pipeline layout: single push { mat4 lightMVP } (VERTEX), no sets.
    if (s_DepthVS != VK_NULL_HANDLE) {
        VkPushConstantRange dpc{ VK_SHADER_STAGE_VERTEX_BIT, 0, (u32)sizeof(Fmatrix) };
        VkPipelineLayoutCreateInfo dplci{};
        dplci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        dplci.setLayoutCount         = 0;
        dplci.pushConstantRangeCount = 1;
        dplci.pPushConstantRanges    = &dpc;
        if (vkCreatePipelineLayout(VulkanHW.m_Device, &dplci, nullptr, &s_DepthLayout) != VK_SUCCESS) {
            Msg("![VK PipelineCache] shadow depth layout failed — casting disabled");
            s_DepthLayout = VK_NULL_HANDLE;
        }
    }

    // Alpha-tested caster layout: set 0 = material textures (diffuse sampled in
    // FS), push { mat4; vec2 uvScale; float aref; pad } (VERTEX|FRAGMENT).
    if (s_DepthATVS != VK_NULL_HANDLE && s_DepthATFS != VK_NULL_HANDLE) {
        VkPushConstantRange apc{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                 (u32)(sizeof(Fmatrix) + 4 * sizeof(float)) };
        VkDescriptorSetLayout matLayout = WorldMaterialCache::GetSetLayout();
        VkPipelineLayoutCreateInfo aplci{};
        aplci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        aplci.setLayoutCount         = 1;
        aplci.pSetLayouts            = &matLayout;
        aplci.pushConstantRangeCount = 1;
        aplci.pPushConstantRanges    = &apc;
        if (vkCreatePipelineLayout(VulkanHW.m_Device, &aplci, nullptr, &s_DepthATLayout) != VK_SUCCESS) {
            Msg("![VK PipelineCache] AT shadow depth layout failed");
            s_DepthATLayout = VK_NULL_HANDLE;
        }
    }

    // STATICS normal G-buffer layouts. Solid: push only (VERTEX). AT: the same
    // 112-byte push exposed to VERTEX|FRAGMENT (the FS reads misc.x = alphaRef)
    // plus set 0 = the material textures, exactly like the AT depth caster.
    if (s_NormalVS != VK_NULL_HANDLE && s_NormalFS != VK_NULL_HANDLE) {
        VkPushConstantRange npc{ VK_SHADER_STAGE_VERTEX_BIT, 0, (u32)sizeof(NormalPush) };
        VkPipelineLayoutCreateInfo nplci{};
        nplci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        nplci.setLayoutCount         = 0;
        nplci.pushConstantRangeCount = 1;
        nplci.pPushConstantRanges    = &npc;
        if (vkCreatePipelineLayout(VulkanHW.m_Device, &nplci, nullptr, &s_NormalLayout) != VK_SUCCESS) {
            Msg("![VK PipelineCache] statics normal layout failed — GTAO statics normals disabled");
            s_NormalLayout = VK_NULL_HANDLE;
        }
    }
    if (s_NormalATVS != VK_NULL_HANDLE && s_NormalATFS != VK_NULL_HANDLE) {
        VkPushConstantRange napc{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                  (u32)sizeof(NormalPush) };
        VkDescriptorSetLayout matLayout = WorldMaterialCache::GetSetLayout();
        VkPipelineLayoutCreateInfo naplci{};
        naplci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        naplci.setLayoutCount         = 1;
        naplci.pSetLayouts            = &matLayout;
        naplci.pushConstantRangeCount = 1;
        naplci.pPushConstantRanges    = &napc;
        if (vkCreatePipelineLayout(VulkanHW.m_Device, &naplci, nullptr, &s_NormalATLayout) != VK_SUCCESS) {
            Msg("![VK PipelineCache] statics normal AT layout failed");
            s_NormalATLayout = VK_NULL_HANDLE;
        }
        // Opaque bindless groups span multiple lightmaps. Resolve the
        // material per indirect draw, using the colour pass's entry table.
        if (s_BindlessReady) {
            s_NormalBlVS = g_ShaderManager->Load("world_normal_bl.vert.spv");
            s_NormalBlFS = g_ShaderManager->Load("world_normal_bl.frag.spv");
            naplci.pSetLayouts = &s_BindlessSetLayout;
            if (!s_NormalBlVS || !s_NormalBlFS ||
                vkCreatePipelineLayout(VulkanHW.m_Device, &naplci, nullptr, &s_NormalBlLayout) != VK_SUCCESS) {
                s_NormalBlLayout = VK_NULL_HANDLE;
                Msg("![VK PipelineCache] bindless normal lightmaps unavailable, using vertex hemi");
            }
        }
    }

    Msg("[VK PipelineCache] Init OK (layout, push=%u bytes, terrain=%s, shadow=%s)",
        kPushSize, s_TerrainLayout != VK_NULL_HANDLE ? "on" : "off",
        s_DepthLayout != VK_NULL_HANDLE ? "on" : "off");
    return true;
}

VkPipelineLayout GetDepthLayout() { return s_DepthLayout; }

// ---------------------------------------------------------------------------
// MV-CARRYING TWINS of the depth casters (r_mv_prepass).
//
// The camera depth prepass now opens its scope with an RG16F motion attachment,
// and dynamic rendering requires a pipeline's colour-attachment list to match the
// scope's — so the same shader/state pair needs a second variant there. Statics
// have nothing to say about their own motion (the fullscreen resolve reconstructs
// it from depth), so the twin differs ONLY in declaring the attachment with
// colorWriteMask 0: the sentinel the scope cleared survives under everything they
// draw, which is exactly what tells the resolve "reconstruct this texel".
//
// It is a variant and not a null-view trick because these very pipelines are also
// the SUN SHADOW casters, and those scopes have no colour attachment at all. The
// `mv` flag is folded into the existing map key (bit 31 — strides and tcOffsets
// are small) rather than duplicating the maps and their teardown.
constexpr u32 kMvKeyBit = 0x80000000u;
constexpr u32 kOneSidedKeyBit = 0x40000000u;
// The HD models share the depth and normal maps with the statics, at the same stride. Their pipelines read an
// instance buffer, so a static that gets one by mistake reads past it and the GPU is lost: they need a bit of their own.
constexpr u32 kHDKeyBit       = 0x20000000u;
constexpr u32 kHDCutoutKeyBit = 0x02000000u;

bool StaticOneSided(const WorldMaterial* mat)
{
    if (ps_r_two_sided) return false;
    return !mat || (mat->alphaRef < 0.f && !mat->isWmark && !mat->isEmisAdd && !mat->isTerrain
                    && !mat->isGlass && !mat->isWater && !mat->isLitBlend && !mat->instanceCaster);
}

// The world viewport is flipped, so the level's Direct3D winding stays clockwise.
static void Faces(VK::GfxPipelineBuilder& b, bool oneSided)
{
    b.Cull(oneSided ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE, VK_FRONT_FACE_CLOCKWISE);
}

static void ApplyMvAttachment(VK::GfxPipelineBuilder& b, bool mv)
{
    if (mv) b.Color(VK::MotionVec::Format(), 0);   // declared, never written
}
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// ⭐КЭШ КОНВЕЙЕРОВ СТАЛ ОБЩИМ ДЛЯ НЕСКОЛЬКИХ ПОТОКОВ ЗАПИСИ (19-09-2026).
//
// До сих пор в карты писал РОВНО ОДИН поток: ленивый Get() с кадра и
// PrewarmDrain(), который забирает у прогревочного воркера готовые конвейеры
// через очередь (сам воркер в карту НЕ пишет -- это было сделано намеренно).
// Вынос записи командных буферов на воркеры (r_mt_record 2) это свойство
// ломает: тела пассов зовут Get* со СВОИХ потоков.
//
// Поэтому один мьютекс на все карты. Цена -- незанятый lock/unlock на выборку;
// при ~1300 выборках за кадр это десятки микросекунд, то есть проценты от той
// записи, которую мы распараллеливаем. Отдельные мьютексы на карту дали бы
// меньше конкуренции и больше шансов на ошибку: карты создаются и чистятся
// пачкой в Init/Destroy.
// ⚠Мьютекс держится И НА ВРЕМЯ СБОРКИ конвейера (Build): компиляция редкая
// (первые кадры и прогрев), а отпускать блокировку между find и emplace -- это
// гонка «оба собрали, один потерялся» с утечкой VkPipeline.
// Готовые варианты рабочие потоки кладут в карты под этим же мьютексом.
// ---------------------------------------------------------------------------
static std::mutex s_cacheMx;

// ---------------------------------------------------------------------------
// VARIANT BUILDS OFF THE RENDER THREAD.
//
// A cold uber-FS compile takes 0.5-2 s. The frame mask (snow, wet, sky, probe
// field, lamp shadows) changes in play, and every change used to rebuild the
// whole set of materials on the render thread, one after another.
//
// Every one of those branches also tests the frame's own constants (keep it so),
// hence the FULL variant, with all of them compiled in, draws the same picture,
// only slower. The order on a miss (BuiltOrQueue):
//   1. the full variant draws now, the exact one is queued;
//   2. behind the load screen nothing is seen yet: queue the full variant, skip
//      the draw, and WaitLoadBuilds() ends the frame when the set is ready;
//   3. otherwise build the full variant here. That is a material the level has
//      not shown before, and it must not be missing from the frame.
// DEBUG and FEEDBACK are never added: they are off/on by a setting, not by play.
// ---------------------------------------------------------------------------
namespace {
    constexpr u8 WS_GATED = WS_SNOW | WS_WET | WS_IBL | WS_DDGI | WS_LAMPSH;

    std::mutex                        s_jobMx;
    std::condition_variable           s_jobCv, s_idleCv;
    std::deque<std::function<void()>> s_jobs;
    std::vector<std::thread>          s_workers;
    u32                               s_running = 0;
    bool                              s_quit = false;
    std::unordered_set<Key>           s_queuedWorld;     // under s_cacheMx
    std::unordered_set<u32>           s_queuedTerrain;   // under s_cacheMx
    constexpr u32                     kTerrainGuides = 1u << 9;
    constexpr u32                     kTerrainZoff   = 1u << 8;
    constexpr u32                     kTerrainDepth  = 1u << 12;   // s_queuedTerrain only: the depth prepass variant
    constexpr u32                     kTerrainMv     = 1u << 13;   // with kTerrainDepth
    std::unordered_set<u32>           s_queuedRelief;    // under s_cacheMx

    u32 WorkerCount() { return std::max(2u, std::thread::hardware_concurrency()) - 1u; }
    // In play the game, the sound and the driver keep most of the cores.
    u32 BuildLimit()  { return LoadScreen() ? WorkerCount() : std::max(1u, WorkerCount() / 3u); }

    void WorkerLoop()
    {
        set_current_thread_name("VK Pipelines");
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
        std::unique_lock<std::mutex> lk(s_jobMx);
        for (;;) {
            s_jobCv.wait(lk, [] { return s_quit || (!s_jobs.empty() && s_running < BuildLimit()); });
            if (s_quit) return;
            auto job = std::move(s_jobs.front());
            s_jobs.pop_front();
            ++s_running;
            lk.unlock();
            job();
            job = nullptr;
            lk.lock();
            --s_running;
            s_jobCv.notify_one();
            if (s_jobs.empty() && !s_running) s_idleCv.notify_all();
        }
    }

}

VkPipeline BuiltOrQueue(u8 mask, u8 gated, const std::function<VkPipeline(u8)>& find,
                        const std::function<void(u8)>& queue, const std::function<VkPipeline(u8)>& build)
{
    if (!ps_r_prewarm_async) return build(mask);
    const u8   full = u8(mask | gated);
    VkPipeline p    = find(full);
    // The mask still changes while the level loads (the probe field goes live, the
    // sky fades in): the exact variant is worth building once play starts.
    if (!p) {
        if (LoadScreen()) { queue(full); return VK_NULL_HANDLE; }
        p = build(full);
    }
    if (full != mask && !LoadScreen()) queue(mask);
    return p;
}

bool LoadScreen() { return Device.dwPrecacheFrame != 0 && load_screen_renderer.b_registered; }

void QueueBuild(std::function<void()> job)
{
    std::lock_guard<std::mutex> lk(s_jobMx);
    if (s_workers.empty()) {
        s_quit = false;
        for (u32 i = 0, n = WorkerCount(); i < n; ++i) s_workers.emplace_back(WorkerLoop);
    }
    s_jobs.push_back(std::move(job));
    s_jobCv.notify_one();
}

void RequestBuild(std::atomic<bool>& busy, std::function<void()> job)
{
    busy.store(true);
    // The last copy of the job lowers the flag: after the run, or when StopBuilds() drops it from the queue.
    std::shared_ptr<std::atomic<bool>> token(&busy, [](std::atomic<bool>* b) { b->store(false); });
    auto run = [token = std::move(token), job = std::move(job)] { job(); };
    if (ps_r_prewarm_async) QueueBuild(std::move(run));
    else run();
}

void WaitLoadBuilds()
{
    if (!LoadScreen()) return;
    std::unique_lock<std::mutex> lk(s_jobMx);
    if (s_jobs.empty() && !s_running) return;
    const size_t left = s_jobs.size() + s_running;
    CTimer t; t.Start();
    s_idleCv.wait(lk, [] { return s_jobs.empty() && !s_running; });
    Msg("[VK PipelineCache] load screen waited %.0f ms for %u pipelines", t.GetElapsed_sec() * 1000.f, (u32)left);
}

static std::atomic<u32> s_buildStops{0};
u32 BuildStops() { return s_buildStops; }

void StopBuilds()
{
    {
        std::lock_guard<std::mutex> lk(s_jobMx);
        s_quit = true;
        s_jobs.clear();
    }
    s_jobCv.notify_all();
    for (auto& t : s_workers) t.join();
    s_workers.clear();
    ++s_buildStops;
    std::lock_guard<std::mutex> lk(s_cacheMx);   // a dropped key may be queued again
    s_queuedWorld.clear();
    s_queuedTerrain.clear();
    s_queuedRelief.clear();
}

// Depth-only caster pipeline for a given vertex stride. One vertex attribute
// (position FLOAT3 @ 0) + the stride-sized binding; depth write on, no color
// attachment, front-face depth bias to fight self-shadow acne.
static void HDAffine(VK::GfxPipelineBuilder& b)
{
    b.Binding(1,64,VK_VERTEX_INPUT_RATE_INSTANCE);
    for(u32 i=0; i<4; ++i)
        b.Attr(i+6,1,VK_FORMAT_R32G32B32A32_UINT,i*16);
}

VkPipeline HDCutout(bool normal, bool mv, bool bindless)
{
    std::lock_guard<std::mutex> lk(s_cacheMx);
    auto layout=bindless ? s_NormalBlLayout : s_NormalATLayout;
    if (!layout) return VK_NULL_HANDLE;
    auto& cache=normal ? s_NormalPipelines : s_DepthPipelines;
    const u32 key=kHDKeyBit|kHDCutoutKeyBit|32u|(mv?kMvKeyBit:0u)|(bindless?0x00100000u:0u);
    auto it=cache.find(key);
    if (it!=cache.end()) return it->second;
    auto vs=g_ShaderManager->Load("hd_cutout.vert.spv");
    auto fs=g_ShaderManager->Load(normal ?
        (bindless ? "hd_cutout_normal_bl.frag.spv" : "hd_cutout_normal.frag.spv") :
        (bindless ? "hd_cutout_bl.frag.spv" : "hd_cutout.frag.spv"));
    if(!vs || !fs) return VK_NULL_HANDLE;
    VK::GfxPipelineBuilder b(layout);
    b.Vert(vs).Frag(fs).Binding(0,32).Attr(0,0,VK_FORMAT_R32G32B32_SFLOAT,0)
        .Attr(1,0,VK_FORMAT_R16G16_SSCALED,28)
        .Attr(2,0,VK_FORMAT_R8G8B8A8_UNORM,16)
        .Attr(3,0,VK_FORMAT_R8G8B8A8_UNORM,20)
        .Attr(4,0,VK_FORMAT_R8G8B8A8_UNORM,12).Cull(VK_CULL_MODE_NONE);
    HDAffine(b);
    if(normal) b.Depth(true,false).Color(SSAOPass::GetNormalFormat()).DepthTarget(Swapchain.m_DepthFormat);
    else {
        b.DynamicDepthBias().Depth(true,true).DepthTarget(VK_FORMAT_D32_SFLOAT);
        ApplyMvAttachment(b,mv);
    }
    return cache[key]=b.Build("InstanceGPU HD cutout");
}

VkPipeline HDDepth(bool mv)
{
    std::lock_guard<std::mutex> lk(s_cacheMx);
    if (!hdDepthVS || !s_DepthLayout) return VK_NULL_HANDLE;
    const u32 key = kHDKeyBit | 32u | (mv ? kMvKeyBit : 0u);
    auto it = s_DepthPipelines.find(key);
    if (it != s_DepthPipelines.end()) return it->second;
    VK::GfxPipelineBuilder b(s_DepthLayout);
    b.Vert(hdDepthVS).Binding(0,32).Attr(0,0,VK_FORMAT_R32G32B32_SFLOAT,0)
        .Cull(VK_CULL_MODE_NONE).DynamicDepthBias().Depth(true,true).DepthTarget(VK_FORMAT_D32_SFLOAT);
    HDAffine(b);
    ApplyMvAttachment(b,mv);
    return s_DepthPipelines[key] = b.Build("InstanceGPU HD depth");
}

VkPipeline HDNormal()
{
    std::lock_guard<std::mutex> lk(s_cacheMx);
    if (!hdNormalVS || !s_NormalLayout) return VK_NULL_HANDLE;
    const u32 key = kHDKeyBit | 32u;
    auto it = s_NormalPipelines.find(key);
    if (it != s_NormalPipelines.end()) return it->second;
    VK::GfxPipelineBuilder b(s_NormalLayout);
    b.Vert(hdNormalVS).Frag(s_NormalFS).Binding(0,32).Attr(0,0,VK_FORMAT_R32G32B32_SFLOAT,0)
        .Attr(1,0,VK_FORMAT_R8G8B8A8_UNORM,12).Cull(VK_CULL_MODE_NONE)
        .Depth(true,false).Color(SSAOPass::GetNormalFormat()).DepthTarget(Swapchain.m_DepthFormat);
    HDAffine(b);
    return s_NormalPipelines[key] = b.Build("InstanceGPU HD normal");
}

VkPipeline GetDepthPipeline(u32 stride, bool mv, bool oneSided)
{
    std::lock_guard<std::mutex> lk(s_cacheMx);   // см. заметку у s_cacheMx
    if (s_DepthLayout == VK_NULL_HANDLE || s_DepthVS == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    const u32 key = stride | (mv ? kMvKeyBit : 0u) | (oneSided ? kOneSidedKeyBit : 0u);
    auto it = s_DepthPipelines.find(key);
    if (it != s_DepthPipelines.end()) return it->second;

    // VERTEX only, no color attachments — depth-only pass.
    VK::GfxPipelineBuilder b(s_DepthLayout);
    b.Vert(s_DepthVS)
     .Binding(0, stride)
     .Attr(0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0)
     .DynamicDepthBias()                  // constant + slope bias vs acne (dynamic)
     .Depth(true, true)
     .DepthTarget(VK_FORMAT_D32_SFLOAT);  // matches the shadow map AND the scene prepass
    Faces(b, oneSided);
    ApplyMvAttachment(b, mv);
    VkPipeline h = b.Build("PipelineCache shadow depth stride=%u mv=%d", stride, mv ? 1 : 0);
    if (h != VK_NULL_HANDLE) Msg("[VK PipelineCache] shadow depth pipeline stride=%u mv=%d", stride, mv ? 1 : 0);
    s_DepthPipelines.emplace(key, h);
    return h;
}

// Solid depth pipeline + the crossfade dither FS (cluster-LOD transitions).
// Identical state to GetDepthPipeline — same layout, same D32 target — so
// vk_world_gpu::DrawDepth can swap them per frame based on r_cluster_fade.
VkPipeline GetDepthFadePipeline(u32 stride, bool mv, bool oneSided)
{
    std::lock_guard<std::mutex> lk(s_cacheMx);   // см. заметку у s_cacheMx
    if (s_DepthLayout == VK_NULL_HANDLE || s_DepthFadeVS == VK_NULL_HANDLE || s_DepthFadeFS == VK_NULL_HANDLE)
        return VK_NULL_HANDLE;
    const u32 key = stride | (mv ? kMvKeyBit : 0u) | (oneSided ? kOneSidedKeyBit : 0u);
    auto it = s_DepthFadePipelines.find(key);
    if (it != s_DepthFadePipelines.end()) return it->second;

    VK::GfxPipelineBuilder b(s_DepthLayout);
    b.Vert(s_DepthFadeVS).Frag(s_DepthFadeFS)
     .Binding(0, stride)
     .Attr(0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0)
     .DynamicDepthBias()
     .Depth(true, true)
     .DepthTarget(VK_FORMAT_D32_SFLOAT);
    Faces(b, oneSided);
    ApplyMvAttachment(b, mv);
    VkPipeline h = b.Build("PipelineCache depth fade stride=%u mv=%d", stride, mv ? 1 : 0);
    s_DepthFadePipelines.emplace(key, h);
    return h;
}

VkPipelineLayout GetDepthATLayout() { return s_DepthATLayout; }

// Alpha-tested caster pipeline: position + UV attributes, VS+FS (FS discards
// transparent texels), otherwise identical to the solid depth pipeline.
VkPipeline GetDepthATPipeline(u32 stride, u32 tcOffset, bool mv)
{
    std::lock_guard<std::mutex> lk(s_cacheMx);   // см. заметку у s_cacheMx
    if (s_DepthATLayout == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    const u32 key = (stride << 8) | tcOffset | (mv ? kMvKeyBit : 0u);
    auto it = s_DepthATPipelines.find(key);
    if (it != s_DepthATPipelines.end()) return it->second;

    VK::GfxPipelineBuilder b(s_DepthATLayout);   // no color attachments (mv: one, masked off)
    b.Vert(s_DepthATVS).Frag(s_DepthATFS)
     .Binding(0, stride)
     .Attr(0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0)
     .Attr(1, 0, VK_FORMAT_R16G16_SSCALED,   tcOffset)
     .Cull(VK_CULL_MODE_NONE)
     .DynamicDepthBias()
     .Depth(true, true)
     .DepthTarget(VK_FORMAT_D32_SFLOAT);
    ApplyMvAttachment(b, mv);
    VkPipeline h = b.Build("PipelineCache AT shadow stride=%u tcOff=%u mv=%d", stride, tcOffset, mv ? 1 : 0);
    if (h != VK_NULL_HANDLE) Msg("[VK PipelineCache] AT shadow pipeline stride=%u tcOff=%u mv=%d", stride, tcOffset, mv ? 1 : 0);
    s_DepthATPipelines.emplace(key, h);
    return h;
}

VkPipelineLayout GetTerrainLayout() { return s_TerrainLayout; }

VkPipelineLayout GetNormalLayout()   { return s_NormalLayout; }
VkPipelineLayout GetNormalATLayout() { return s_NormalATLayout; }

// STATICS normal G-buffer pipeline (solid). Two attributes at FIXED offsets —
// position @0 and the packed vertex normal @12 — cover BOTH level sub-layouts
// (lmap and vert-lit), so this keys on stride alone like the depth caster.
//
// Depth: TEST ONLY against the prepass depth (LEQUAL, write off), so the pass
// stamps normals on exactly the surfaces the prepass declared visible. Colour:
// the SSAO normal RT. The culling mirrors the depth prepass — a pipeline that
// culled differently would leave holes where the prepass laid depth.
VkPipeline GetNormalPipeline(u32 stride, bool oneSided)
{
    std::lock_guard<std::mutex> lk(s_cacheMx);   // см. заметку у s_cacheMx
    if (s_NormalLayout == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    const u32 key = stride | (oneSided ? kOneSidedKeyBit : 0u);
    auto it = s_NormalPipelines.find(key);
    if (it != s_NormalPipelines.end()) return it->second;

    VK::GfxPipelineBuilder b(s_NormalLayout);
    b.Vert(s_NormalVS).Frag(s_NormalFS)
        .Binding(0, stride)
        .Attr(0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0)
        .Attr(1, 0, VK_FORMAT_R8G8B8A8_UNORM,   12)   // packed vertex normal (D3DCOLOR)
        .Depth(true, false)                           // the prepass owns the depth
        .Color(SSAOPass::GetNormalFormat())
        .DepthTarget(Swapchain.m_DepthFormat);
    Faces(b, oneSided);
    VkPipeline h = b.Build("PipelineCache statics normal stride=%u", stride);
    if (h != VK_NULL_HANDLE) Msg("[VK PipelineCache] statics normal pipeline stride=%u", stride);
    s_NormalPipelines.emplace(key, h);
    return h;
}

// The level lmap layout stores two SHORT2 pairs at 24 and 28. Keep
// vertex hemi when the material only has the white placeholder texture.
static bool HasLightmapUV(u32 stride, u32 tcOffset)
{
    return tcOffset == 24 && stride >= 32;
}

bool HasNormalLightmap(const WorldMaterial* mat, u32 stride, u32 tcOffset)
{
    if (!HasLightmapUV(stride, tcOffset) || !mat || !mat->set || !mat->view_lmap || !s_NormalATLayout)
        return false;
    const WorldMaterial* fallback = WorldMaterialCache::GetDefault();
    return fallback && mat->view_lmap != fallback->view_lmap;
}

// Both cutouts and lightmaps use the material layout. Vert-lit cutouts
// only have the first pair, so never fetch past the end of their vertex.
VkPipelineLayout GetNormalBindlessLayout() { return s_NormalBlLayout; }

VkPipeline GetNormalATPipeline(u32 stride, u32 tcOffset, bool bindless, bool oneSided)
{
    std::lock_guard<std::mutex> lk(s_cacheMx);   // см. заметку у s_cacheMx
    const VkPipelineLayout layout = bindless ? s_NormalBlLayout : s_NormalATLayout;
    if (!layout) return VK_NULL_HANDLE;
    const u32 key = (stride << 8) | tcOffset | (bindless ? 0x80000000u : 0u) | (oneSided ? kOneSidedKeyBit : 0u);
    auto it = s_NormalATPipelines.find(key);
    if (it != s_NormalATPipelines.end()) return it->second;

    VK::GfxPipelineBuilder b(layout);
    b.Vert(bindless ? s_NormalBlVS : s_NormalATVS).Frag(bindless ? s_NormalBlFS : s_NormalATFS)
        .Binding(0, stride)
        .Attr(0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0)
        .Attr(1, 0, VK_FORMAT_R8G8B8A8_UNORM,   12)
        .Attr(2, 0, HasLightmapUV(stride, tcOffset) ? VK_FORMAT_R16G16B16A16_SSCALED : VK_FORMAT_R16G16_SSCALED, tcOffset)
        .Depth(true, false)
        .Color(SSAOPass::GetNormalFormat())
        .DepthTarget(Swapchain.m_DepthFormat);
    Faces(b, oneSided);
    VkPipeline h = b.Build("PipelineCache statics normal AT stride=%u tcOff=%u", stride, tcOffset);
    if (h != VK_NULL_HANDLE) Msg("[VK PipelineCache] statics normal AT pipeline stride=%u tcOff=%u", stride, tcOffset);
    s_NormalATPipelines.emplace(key, h);
    return h;
}

// The zoff COLOR pipeline must run at full
// shading rate: a VRS-coarsened gl_FragDepth would differ from the full-rate
// prepass depth and fail the LEQUAL equality -> holes. So the zoff variant is
// built WITHOUT the VRS dynamic state.
// pkey: bits 0..7 = world variant mask, 8 = zoff, 9 = RR guide attachments, 11 = r_world_flat FS.
static VkPipeline CreateTerrainPipeline(u32 pkey)
{
    const u8   mask   = u8(pkey);
    const bool zoff   = (pkey & (1u << 8)) != 0;
    const bool rrG    = (pkey & (1u << 9)) != 0;
    const bool flatFS = (pkey & (1u << 11)) != 0;

    // Terrain is always the lmap sub-layout: stride 32, tcOffset 24, depth on.
    VkVertexInputBindingDescription   binding{};
    VkVertexInputAttributeDescription attrs[6]{};
    BuildVertexInputForStride(32, 24, binding, attrs);

    // Snow footprint tessellation: VS -> TCS -> TES -> FS over patch lists when the
    // device supports it + the terrain TCS/TES loaded (the TCS gates tess to snow areas).
    const bool tess = VulkanHW.m_bTessellationSupported && s_WorldTerrainTCS != VK_NULL_HANDLE && s_WorldTerrainTES != VK_NULL_HANDLE;
    // Bake the world-variant spec constants into the terrain FS (storage lives to the create).
    VkBool32                 specVals[kWorldSpecCount];
    VkSpecializationMapEntry specEntries[kWorldSpecCount];
    VkSpecializationInfo     specInfo;
    BuildWorldSpecInfo(mask, rrG, specVals, specEntries, specInfo);

    VK::GfxPipelineBuilder b(s_TerrainLayout);
    b.Vert(s_TerrainVS);
    if (tess) b.Tess(s_WorldTerrainTCS, s_WorldTerrainTES);
    b.Frag(zoff ? s_TerrainFSZoff : flatFS ? s_TerrainFlatFS : s_TerrainFS, &specInfo)
     .Bindings(&binding, 1).Attrs(attrs, 6)
     .Cull(VK_CULL_MODE_NONE)
     .Depth(true, true)
     .Color(VK::SceneColor::Format(), VkColorComponentFlags(VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                                            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT));
    // Terrain WRITES the guides: it is most of the screen outdoors, and its shading
    // normal/albedo/roughness are already local variables in world_terrain.frag.
    VK::RRGuide::PipelineTargets(b, true, rrG);
    b.DepthTarget(Swapchain.m_DepthFormat);

    // VRS: STATIC {1x1, KEEP, REPLACE} like the world pipelines (see CreatePipeline —
    // a dynamic rate gets invalidated by unrelated binds). zoff variant: NO VRS
    // (full-rate gl_FragDepth must equal the prepass depth) → no FSR state at all
    // (implicit static 1x1, combiners KEEP/KEEP ignore the SRI).
    VkPipelineFragmentShadingRateStateCreateInfoKHR fsrState{ VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR };
    fsrState.fragmentSize   = { 1, 1 };
    fsrState.combinerOps[0] = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
    fsrState.combinerOps[1] = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR;   // SRI attachment wins
    if (VulkanHW.m_bVRSSupported && !zoff) b.RenderingNext(&fsrState);
    // Same SRI pass as the world pipelines above → same create flag. The zoff
    // variant keeps its static 1x1 rate (no FSR state) but still needs the
    // flag to be legally bound while the SRI is attached.
    if (VulkanHW.m_bVRSSupported)
        b.CreateFlags(VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR);

    VkPipeline h = b.Build("PipelineCache terrain (zoff=%d mask=0x%02x)", zoff ? 1 : 0, mask);
    if (h == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    Msg("[VK PipelineCache] Created terrain splat pipeline (zoff=%d mask=0x%02x%s)", zoff ? 1 : 0, mask,
        (mask & WS_LAMPSH) ? ", lamp shadows" : "");
    // Registers / SLM / instruction count of this exact terrain pipeline (only with r_pipe_stats 1 before the build).
    if (ps_r_pipe_stats > 0)
        PipeStats::Dump(h, "terrain pkey=0x%05x%s", pkey, flatFS ? " (R1 FS)" : " (full FS)");
    return h;
}

// Terrain DEPTH-prepass variant: the SAME world_terrain.vert (so the snow vertex
// displacement is IDENTICAL to the color pass -> the prepass depth matches, no
// z-fight / see-through). Vertex-only (depth-only, no FS), terrain layout (set 1 =
// EnvLight, for sf_params.w in the VS). Depth bias dynamic (the prepass sets 0).
// Used by FlushDepth / WorldGPU::DrawDepth for terrain in the depth prepass only.
static VkPipeline CreateTerrainDepthPipeline(bool zoff, bool mv)
{
    VkVertexInputBindingDescription   binding{};
    VkVertexInputAttributeDescription attrs[6]{};
    BuildVertexInputForStride(32, 24, binding, attrs);

    // Tessellated (snow footprints) when available - MUST match the color terrain
    // pipeline's displacement so the prepass depth lines up (no z-fight on prints).
    const bool tess = VulkanHW.m_bTessellationSupported && s_WorldTerrainTCS != VK_NULL_HANDLE && s_WorldTerrainTES != VK_NULL_HANDLE;

    VK::GfxPipelineBuilder b(s_TerrainLayout);   // no color attachments
    b.Vert(s_TerrainVS);
    if (tess) b.Tess(s_WorldTerrainTCS, s_WorldTerrainTES);
    if (zoff) b.Frag(s_TerrainDepthFS);   // prepass FS: same POM march as color -> displaced gl_FragDepth
    b.Bindings(&binding, 1).Attrs(attrs, 6)
     .Cull(VK_CULL_MODE_NONE)
     .DynamicDepthBias()                     // prepass sets 0 (match color)
     .Depth(true, true)
     .DepthTarget(Swapchain.m_DepthFormat);  // the scene prepass depth
    ApplyMvAttachment(b, mv);

    VkPipeline h = b.Build("PipelineCache terrain DEPTH (zoff=%d mv=%d)", zoff ? 1 : 0, mv ? 1 : 0);
    if (h != VK_NULL_HANDLE)
        Msg("[VK PipelineCache] Created terrain depth (snow-displaced) pipeline (zoff=%d mv=%d)", zoff ? 1 : 0, mv ? 1 : 0);
    return h;
}
static VkPipeline& TerrainDepthSlot(bool zoff, bool mv)
{
    return mv ? (zoff ? s_TerrainDepthPipelineZoffMV : s_TerrainDepthPipelineMV)
              : (zoff ? s_TerrainDepthPipelineZoff   : s_TerrainDepthPipeline);
}

// Under s_cacheMx.
static u8 TerrainMask(bool pom) { return u8((s_FrameSpecMask & WS_FRAME) | (pom ? (u8)WS_POM : 0u)); }
static u32 TerrainBase(bool zoff)
{
    // kTerrainGuides = the RR guide attachments (same live-toggle contract as Key::rrGuides).
    const bool flatFS = s_TerrainFlatFS != VK_NULL_HANDLE && !zoff;
    return ((flatFS ? 1u : 0u) << 11) | (VK::RRGuide::Ready() ? kTerrainGuides : 0u) | (zoff ? kTerrainZoff : 0u);
}
static void QueueTerrain(u32 key)
{
    if (!s_queuedTerrain.insert(key).second) return;
    QueueBuild([key] {
        VkPipeline p = CreateTerrainPipeline(key);
        std::lock_guard<std::mutex> done(s_cacheMx);
        if (!s_TerrainColorPipelines.emplace(key, p).second && p) vkDestroyPipeline(VulkanHW.m_Device, p, nullptr);
    });
}

static void QueueTerrainDepth(bool zoff, bool mv)
{
    if (!s_queuedTerrain.insert(kTerrainDepth | (zoff ? kTerrainZoff : 0u) | (mv ? kTerrainMv : 0u)).second) return;
    QueueBuild([zoff, mv] {
        VkPipeline p = CreateTerrainDepthPipeline(zoff, mv);
        std::lock_guard<std::mutex> done(s_cacheMx);
        VkPipeline& slot = TerrainDepthSlot(zoff, mv);
        if (slot == VK_NULL_HANDLE) slot = p;
        else if (p) vkDestroyPipeline(VulkanHW.m_Device, p, nullptr);
    });
}

// Relief of the ground as drawn. A preset flips it in play, and the other shaders are a second of
// compiling: the ground keeps the relief it has until the prepass and the full colour variant of
// the new one are built.
// One answer per frame, the prepass and the colour pass must sink the depth alike.
struct TerrainRelief { bool pom, zoff; };
static TerrainRelief s_reliefDrawn{};         // under s_cacheMx
static bool          s_terrainDepthMv = false; // the prepass variant in use, under s_cacheMx
static TerrainRelief TerrainReliefDrawn()
{
    static u32 s_frame = u32(-1);
    if (s_frame == RV().frameIndex) return s_reliefDrawn;
    s_frame = RV().frameIndex;
    const bool pom = ps_r_pom_terrain != 0;
    const TerrainRelief want{ pom, pom && ps_r_pom_zoff > 0.f && s_TerrainFSZoff != VK_NULL_HANDLE && s_TerrainDepthFS != VK_NULL_HANDLE };
    if (want.pom == s_reliefDrawn.pom && want.zoff == s_reliefDrawn.zoff) return want;
    if (ps_r_prewarm_async && !LoadScreen()) {
        const u32 full = TerrainBase(want.zoff) | TerrainMask(want.pom) | WS_GATED;
        const bool color = s_TerrainColorPipelines.count(full) != 0;
        const bool depth = TerrainDepthSlot(want.zoff, s_terrainDepthMv) != VK_NULL_HANDLE;
        if (!color) QueueTerrain(full);
        if (!depth) QueueTerrainDepth(want.zoff, s_terrainDepthMv);
        if (!color || !depth) return s_reliefDrawn;
    }
    return s_reliefDrawn = want;
}

VkPipeline GetTerrainPipeline()
{
    std::lock_guard<std::mutex> lk(s_cacheMx);   // см. заметку у s_cacheMx
    if (s_TerrainLayout == VK_NULL_HANDLE)   return VK_NULL_HANDLE;
    const TerrainRelief relief = TerrainReliefDrawn();
    // Terrain uber-FS variant mask (Inc 1): frame-global bits + terrain POM (r_pom_terrain).
    const u8  mask = TerrainMask(relief.pom);
    const u32 base = TerrainBase(relief.zoff);
    if (auto it = s_TerrainColorPipelines.find(base | mask); it != s_TerrainColorPipelines.end())
        return it->second;

    return BuiltOrQueue(mask, WS_GATED,
        [&](u8 m) {
            const auto it = s_TerrainColorPipelines.find(base | m);
            return it != s_TerrainColorPipelines.end() ? it->second : VkPipeline(VK_NULL_HANDLE);
        },
        [&](u8 m) { QueueTerrain(base | m); },
        [&](u8 m) { return s_TerrainColorPipelines.emplace(base | m, CreateTerrainPipeline(base | m)).first->second; });
}

VkPipeline GetTerrainDepthPipeline(bool mv)
{
    std::lock_guard<std::mutex> lk(s_cacheMx);   // см. заметку у s_cacheMx
    s_terrainDepthMv = mv;
    const bool  zoff = TerrainReliefDrawn().zoff;   // FS variant: sink depth into the POM cracks
    VkPipeline& slot = TerrainDepthSlot(zoff, mv);
    if (slot != VK_NULL_HANDLE) return slot;
    if (s_TerrainLayout == VK_NULL_HANDLE || s_TerrainVS == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    return slot = CreateTerrainDepthPipeline(zoff, mv);
}

void Destroy()
{
    if (VulkanHW.m_Device == VK_NULL_HANDLE) return;

    // The workers create pipelines against this device -- join before the teardown.
    StopBuilds();

    // Persist the warmed cache, then drop the object. Done first (while every
    // producer's pipelines are still around) so the blob captures this run's work.
#ifdef __SWITCH__
    StopAutoSave();   // its thread must not read the cache we are about to destroy
#endif
    SaveCacheObject();
    if (s_CacheObject) {
        vkDestroyPipelineCache(VulkanHW.m_Device, s_CacheObject, nullptr);
        s_CacheObject = VK_NULL_HANDLE;
    }

    for (auto& kv : s_Pipelines) {
        if (kv.second) vkDestroyPipeline(VulkanHW.m_Device, kv.second, nullptr);
    }
    s_Pipelines.clear();
    for (auto& pair : s_relief)
        if (pair.second) vkDestroyPipeline(VulkanHW.m_Device,pair.second,nullptr);
    s_relief.clear();
    reliefTES=reliefNormalFS=reliefMesh=VK_NULL_HANDLE;
    if (meshLayout) vkDestroyPipelineLayout(VulkanHW.m_Device,meshLayout,nullptr);
    meshLayout=VK_NULL_HANDLE;

    for (auto& kv : s_TerrainColorPipelines)
        if (kv.second) vkDestroyPipeline(VulkanHW.m_Device, kv.second, nullptr);
    s_TerrainColorPipelines.clear();
    if (s_TerrainDepthPipeline) {
        vkDestroyPipeline(VulkanHW.m_Device, s_TerrainDepthPipeline, nullptr);
        s_TerrainDepthPipeline = VK_NULL_HANDLE;
    }
    if (s_TerrainDepthPipelineZoff) {
        vkDestroyPipeline(VulkanHW.m_Device, s_TerrainDepthPipelineZoff, nullptr);
        s_TerrainDepthPipelineZoff = VK_NULL_HANDLE;
    }
    if (s_TerrainDepthPipelineMV) {
        vkDestroyPipeline(VulkanHW.m_Device, s_TerrainDepthPipelineMV, nullptr);
        s_TerrainDepthPipelineMV = VK_NULL_HANDLE;
    }
    if (s_TerrainDepthPipelineZoffMV) {
        vkDestroyPipeline(VulkanHW.m_Device, s_TerrainDepthPipelineZoffMV, nullptr);
        s_TerrainDepthPipelineZoffMV = VK_NULL_HANDLE;
    }
    if (s_TerrainLayout) {
        vkDestroyPipelineLayout(VulkanHW.m_Device, s_TerrainLayout, nullptr);
        s_TerrainLayout = VK_NULL_HANDLE;
    }
    for (auto& kv : s_DepthPipelines) if (kv.second) vkDestroyPipeline(VulkanHW.m_Device, kv.second, nullptr);
    s_DepthPipelines.clear();
    for (auto& kv : s_DepthFadePipelines) if (kv.second) vkDestroyPipeline(VulkanHW.m_Device, kv.second, nullptr);
    s_DepthFadePipelines.clear();
    if (s_DepthLayout) {
        vkDestroyPipelineLayout(VulkanHW.m_Device, s_DepthLayout, nullptr);
        s_DepthLayout = VK_NULL_HANDLE;
    }
    s_DepthVS = VK_NULL_HANDLE;   // owned by g_ShaderManager
    for (auto& kv : s_DepthATPipelines) if (kv.second) vkDestroyPipeline(VulkanHW.m_Device, kv.second, nullptr);
    s_DepthATPipelines.clear();
    if (s_DepthATLayout) {
        vkDestroyPipelineLayout(VulkanHW.m_Device, s_DepthATLayout, nullptr);
        s_DepthATLayout = VK_NULL_HANDLE;
    }
    s_DepthATVS = VK_NULL_HANDLE;
    s_DepthATFS = VK_NULL_HANDLE;
    for (auto& kv : s_NormalPipelines) if (kv.second) vkDestroyPipeline(VulkanHW.m_Device, kv.second, nullptr);
    s_NormalPipelines.clear();
    if (s_NormalLayout) {
        vkDestroyPipelineLayout(VulkanHW.m_Device, s_NormalLayout, nullptr);
        s_NormalLayout = VK_NULL_HANDLE;
    }
    for (auto& kv : s_NormalATPipelines) if (kv.second) vkDestroyPipeline(VulkanHW.m_Device, kv.second, nullptr);
    s_NormalATPipelines.clear();
    if (s_NormalATLayout) {
        vkDestroyPipelineLayout(VulkanHW.m_Device, s_NormalATLayout, nullptr);
        s_NormalATLayout = VK_NULL_HANDLE;
    }
    s_NormalVS = VK_NULL_HANDLE; s_NormalFS = VK_NULL_HANDLE;       // owned by g_ShaderManager
    if (s_NormalBlLayout) {
        vkDestroyPipelineLayout(VulkanHW.m_Device, s_NormalBlLayout, nullptr);
        s_NormalBlLayout = VK_NULL_HANDLE;
    }
    s_NormalBlVS = VK_NULL_HANDLE; s_NormalBlFS = VK_NULL_HANDLE;
    s_NormalATVS = VK_NULL_HANDLE; s_NormalATFS = VK_NULL_HANDLE;
    if (s_Layout) {
        vkDestroyPipelineLayout(VulkanHW.m_Device, s_Layout, nullptr);
        s_Layout = VK_NULL_HANDLE;
    }
    if (s_LayoutBindless) { vkDestroyPipelineLayout(VulkanHW.m_Device, s_LayoutBindless, nullptr); s_LayoutBindless = VK_NULL_HANDLE; }
    if (s_BindlessSetLayout) { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_BindlessSetLayout, nullptr); s_BindlessSetLayout = VK_NULL_HANDLE; }
    s_BindlessTwin.clear(); s_BindlessReady = false; s_BindlessMaxTex = 0;
    // Shader modules are owned by g_ShaderManager — leave them.
    s_TerrainVS = VK_NULL_HANDLE;
    s_TerrainFS = VK_NULL_HANDLE;
    s_TerrainFlatFS = VK_NULL_HANDLE;
    s_TerrainFSZoff  = VK_NULL_HANDLE;
    s_TerrainDepthFS = VK_NULL_HANDLE;
    s_WorldLmapVS = VK_NULL_HANDLE;
    s_WorldLmapFS = VK_NULL_HANDLE;
    s_WorldVlitVS = VK_NULL_HANDLE;
    s_WorldVlitFS = VK_NULL_HANDLE;
    s_WorldLmapTCS = VK_NULL_HANDLE;
    s_WorldLmapTES = VK_NULL_HANDLE;
    s_WorldVlitTCS = VK_NULL_HANDLE;
    s_WorldVlitTES = VK_NULL_HANDLE;
    s_WorldTerrainTCS = VK_NULL_HANDLE;
    s_WorldTerrainTES = VK_NULL_HANDLE;
}

// Build vertex input for X-Ray level static vertex layouts (stride 32).
//
// Common across both sub-layouts (locations 0-3):
//   loc 0 = POSITION   FLOAT3                @ 0
//   loc 1 = TC0        SHORT2 SSCALED        @ tcOffset (24 lmap | 28 vlit)
//   loc 2 = TANGENT    UBYTE4_UNORM (D3DCOLOR) @ 16  — only .a (du) is consumed
//   loc 3 = BINORMAL   UBYTE4_UNORM (D3DCOLOR) @ 20  — only .a (dv) is consumed
//
// Sub-layout-specific (location 4):
//   tcOffset==24 ("lmap"): TC1 = lightmap UV, SHORT2 SSCALED @ 28. Shader
//      treats it as a [-1,1] unit UV (raw * 1/32768 in VS).
//   tcOffset==28 ("vert-lit"): COLOR = D3DCOLOR pre-baked lighting @ 24.
//      .bgr = baked RGB (point lights + bounce); .a = sun mask.
//
// du/dv eliminate UV stripe artifacts at triangle edges (R4 unpack_tc_base
// equivalent). Sub-layout choice drives lit/lmap shader selection at the
// pipeline level — caller picks vs/fs accordingly.
//
// loc 5 = NORMAL, D3DCOLOR @ 12 (STEP 3 dynamic lights): packed (N*0.5+0.5)
// with D3DCOLOR byte order B,G,R,A → reading as R8G8B8A8 the shader decodes
// N = attr.zyx*2-1 (y is order-independent; if x/z look flipped in-game the
// swizzle here in the shaders is the knob).
static void BuildVertexInputForStride(u32 stride, u32 tcOffset,
                                      VkVertexInputBindingDescription&    binding,
                                      VkVertexInputAttributeDescription   attrs[6])
{
    binding  = { 0, stride, VK_VERTEX_INPUT_RATE_VERTEX };
    attrs[0] = { 0, 0, VK_FORMAT_R32G32B32_SFLOAT,  0  };
    attrs[1] = { 1, 0, VK_FORMAT_R16G16_SSCALED,    tcOffset };
    attrs[2] = { 2, 0, VK_FORMAT_R8G8B8A8_UNORM,    16 };
    attrs[3] = { 3, 0, VK_FORMAT_R8G8B8A8_UNORM,    20 };
    if (tcOffset == 24) {
        // lmap variant: TC1 lightmap UV
        attrs[4] = { 4, 0, VK_FORMAT_R16G16_SSCALED, 28 };
    } else {
        // vert-lit variant: pre-baked vertex color at offset 24
        attrs[4] = { 4, 0, VK_FORMAT_R8G8B8A8_UNORM, 24 };
    }
    attrs[5] = { 5, 0, VK_FORMAT_R8G8B8A8_UNORM, 12 };   // packed vertex normal
}

// EARLY_ZTEST twin of a world FS module, or the module itself when no twin is
// loaded. The twin forces the depth test BEFORE the shader, so the streaming-
// feedback atomic (an FS side effect — automatic early-Z is illegal with it)
// only ever runs for visible fragments. ONLY legal without depth writes (early
// tests write depth before the AT discard) — the callers below bind it exactly
// for the atEqual/noZWrite statics variants, which force depthWrite off.
static VkShaderModule EarlyTwin(VkShaderModule fs)
{
    if (fs == hdFS && hdEarlyFS) return hdEarlyFS;
    if (fs == s_WorldLmapFS     && s_WorldLmapEarlyFS)     return s_WorldLmapEarlyFS;
    if (fs == s_WorldVlitFS     && s_WorldVlitEarlyFS)     return s_WorldVlitEarlyFS;
    if (fs == s_WorldLmapFadeFS && s_WorldLmapFadeEarlyFS) return s_WorldLmapFadeEarlyFS;
    if (fs == s_WorldVlitFadeFS && s_WorldVlitFadeEarlyFS) return s_WorldVlitFadeEarlyFS;
    return fs;
}

// r_world_flat: swap a world FS for its flat twin (same pipeline state). Null = no twin loaded -> keep the original.
static VkShaderModule FlatTwin(VkShaderModule fs, bool early)
{
    if (fs == hdFS) return early ? hdFlatEarlyFS : hdFlatFS;
    int i = -1;
    if (fs == s_WorldLmapFS) i = 0; else if (fs == s_WorldVlitFS) i = 1;
    else if (fs == s_WorldLmapFadeFS) i = 2; else if (fs == s_WorldVlitFadeFS) i = 3;
    if (i < 0) return VK_NULL_HANDLE;
    return s_WorldFlatFS[i + (early ? 4 : 0)];
}

static VkPipeline CreatePipeline(const Key& k)
{
    VkVertexInputBindingDescription   binding{};
    VkVertexInputAttributeDescription attrs[6]{};
    BuildVertexInputForStride(k.stride, k.tcOffset, binding, attrs);

    // Instanced host scene (Key::instanced): a SECOND binding at INSTANCE rate
    // carries the model matrix as four vec4 rows on locations 6..9, matching the
    // INSTANCED block in world_{lmap,vlit}_vert_body.glsl. Stride is sizeof(Fmatrix);
    // the indirect draw's firstInstance selects the row, so one draw covers every
    // instance of a mesh. The arrays must outlive vkCreateGraphicsPipelines, hence
    // the full-size locals rather than a branch-local copy.
    VkVertexInputBindingDescription   bindings[2]{};
    VkVertexInputAttributeDescription attrsInst[10]{};
    if (k.instanced) {
        bindings[0] = binding;
        bindings[1] = { 1, (u32)sizeof(Fmatrix), VK_VERTEX_INPUT_RATE_INSTANCE };
        for (u32 i = 0; i < 6; ++i) attrsInst[i] = attrs[i];
        for (u32 r = 0; r < 4; ++r)
            attrsInst[6 + r] = { 6 + r, 1, k.vs == hdVS ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SFLOAT, r * 16u };
    }

    // Heightmap tessellation (R4 TESS_HM): the tess variant inserts the
    // TCS/TES pair (picked by sub-layout) and assembles patch lists. Guard
    // against keys built while the modules are unavailable.
    const bool tess = k.tess && TessAvailable();
    const VkShaderModule tcs = (k.tcOffset == 24) ? s_WorldLmapTCS : s_WorldVlitTCS;
    const VkShaderModule tes = (k.tcOffset == 24) ? s_WorldLmapTES : s_WorldVlitTES;

    // No-z-write statics (atEqual/noZWrite): swap in the EARLY_ZTEST twin —
    // matches the depth-state block below, which forces depthWrite off for
    // exactly this condition (early tests + z-write would break AT discard).
    const bool earlyZ = (k.atEqual || k.noZWrite) && !tess && !k.wmark && !k.emis;
    // World uber-FS variants (Inc 1): bake POM/SNOW/WET/IBL/DEBUG/FEEDBACK/DDGI spec constants
    // so the driver DCEs the unused features (and their VGPRs). Storage lives to the create call.
    VkBool32                 specVals[kWorldSpecCount];
    VkSpecializationMapEntry specEntries[kWorldSpecCount];
    VkSpecializationInfo     specInfo;
    BuildWorldSpecInfo(k.specMask, k.rrGuides, specVals, specEntries, specInfo);

    VkShaderModule fsUse = earlyZ ? EarlyTwin(k.fs) : k.fs;
    if (VkShaderModule flat = FlatTwin(k.fs, earlyZ && fsUse != k.fs)) fsUse = flat;
    if (VkShaderModule glass = k.fs == s_WorldLmapFS ? s_WorldLmapGlassFS : s_WorldVlitGlassFS; k.glass && glass) fsUse = glass;
    // r_world_bindless: the *_bl twins of the FINAL modules (after the early-Z / flat swaps), on the bindless layout.
    VkShaderModule   vsUse     = k.vs;
    VkPipelineLayout layoutUse = s_Layout;
    if (k.bindless) {
        const auto tv = s_BindlessTwin.find(vsUse), tf = s_BindlessTwin.find(fsUse);
        if (!s_BindlessReady || tess || (k.instanced && k.vs != hdVS) || tv == s_BindlessTwin.end() || tf == s_BindlessTwin.end()) {
            Msg("![VK PipelineCache] r_world_bindless: no twin for this world pipeline (vs %p fs %p)", (void*)vsUse, (void*)fsUse);
            return VK_NULL_HANDLE;
        }
        vsUse = tv->second; fsUse = tf->second; layoutUse = s_LayoutBindless;
    }
    VK::GfxPipelineBuilder b(layoutUse);
    b.Vert(vsUse).Frag(fsUse, &specInfo);
    if (tess) b.Tess(tcs, tes);
    b.Bindings(k.instanced ? bindings : &binding, k.instanced ? 2u : 1u)
     .Attrs(k.instanced ? attrsInst : attrs, k.instanced ? 10u : 6u);
    Faces(b, k.oneSided);
    if (k.wmark && !k.emis) {   // emissive billboards float free — no decal bias
        // Baked level decals (newspapers/dirt) lie exactly on the surface
        // beneath — pull them towards the camera (LESS_OR_EQUAL: smaller
        // depth = closer → bias NEGATIVE) so they pass the depth test
        // without z-fight flicker.
        b.DepthBias(-2.0f, -2.0f);
    } else if (tess) {
        // The depth prepass rasterizes these surfaces FLAT as plain triangles;
        // the tessellated color pass re-rasterizes the same planes as many
        // small triangles whose snapped vertices can land ±1 ulp off the
        // prepass depth. A ~1-gradient-step pull toward the camera makes the
        // un-displaced margins win those ties instead of sparkling.
        b.DepthBias(-2.0f, -1.0f);
    }

    bool        depthWrite = k.depthTest && !k.wmark;   // decals never write depth
    VkCompareOp depthOp    = VK_COMPARE_OP_LESS_OR_EQUAL;
    // AT statics (r_at_equal): the prepass depth IS this geometry's final depth,
    // so EQUAL + no-write lets early-Z kill occluded AT layers and the front
    // layer's transparent texels without invoking the FS. Depth equality holds
    // because both VS paths compute gl_Position = mvp * vec4(pos, 1) from the
    // same pushed matrix. Never combined with tess (re-rasterized with bias).
    // Prepass-covered statics (earlyZ = same condition that bound the
    // EARLY_ZTEST FS twin above — the twin is only legal WITHOUT depth writes):
    // the prepass already wrote these items' final depth, so drop the redundant
    // write. AT items additionally test EQUAL (r_at_equal) — the prepass depth
    // IS the front opaque texel, so early-Z also kills the transparent texels
    // and every occluded AT layer. Opaque keep LEQUAL (safe on prepass gaps).
    if (earlyZ) {
        depthWrite = false;
        if (k.atEqual) depthOp = VK_COMPARE_OP_EQUAL;
    }
    // Phase 4 wires up an actual depth attachment; right now no depth target
    // is bound at draw time so these flags only affect future passes.
    b.Depth(k.depthTest, depthWrite, depthOp);

    b.Color(VK::SceneColor::Format());
    if (k.emis) {
        // Emissive-additive (glow billboards / selflight parts): the texture ADDS
        // light over the scene — never darkens, alpha shapes the halo.
        b.BlendAdd();
    }
    else if (k.wmark) {
        // Alpha-blend the decal over the lit surface (the texture alpha masks
        // the sheet/stain shape).
        b.BlendAlpha();
    }
    // RR guides. ⚠Declared AFTER the blend calls on purpose — BlendAdd/BlendAlpha
    // patch the LAST attachment added, and a guide target must never blend.
    // ⚠⚠emis + wmark do NOT write them: a glow billboard and a decal composite ON TOP
    // of an already-shaded pixel, so their albedo is not the material RR must
    // demodulate. They still declare the formats (mask 0) because the scope has
    // four attachments and the pipeline's list has to match it.
    VK::RRGuide::PipelineTargets(b, !k.emis && !k.wmark, k.rrGuides);   // same snapshot as specialization
    if (k.depthTest) {
        b.DepthTarget(Swapchain.m_DepthFormat);
        // Stencil aspect lives in the same view for combined formats but the
        // pass doesn't read or write it; leave stencilAttachmentFormat = UNDEFINED.
    }

    // VRS: STATIC per-pipeline FSR state {1x1, KEEP, REPLACE} — the attachment
    // (SRI) replaces the rate when Pass_World attaches one; passes without an SRI
    // shade 1x1. Static, NOT the dynamic state: validation proved a dynamic rate
    // can't survive this renderer's command buffers — any vkCmdBindPipeline of a
    // pipeline WITHOUT the dynamic state (trees, VSM, shadow, debug...) legally
    // INVALIDATES the previously set rate, so every draw after it fell back to
    // 1x1 (VUID-...-pipelineFragmentShadingRate-09238, 18-07-2026).
    VkPipelineFragmentShadingRateStateCreateInfoKHR fsrState{ VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR };
    fsrState.fragmentSize   = { 1, 1 };
    fsrState.combinerOps[0] = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;   // ignore primitive rate
    fsrState.combinerOps[1] = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR;// SRI attachment wins
    // These pipelines draw inside a dynamic-rendering pass that attaches the
    // shading-rate image (Pass_World). Without the create flag the spec leaves the
    // SRI's effect undefined — NVIDIA silently ignores it (draws stay 1x1).
    if (VulkanHW.m_bVRSSupported)
        b.RenderingNext(&fsrState).CreateFlags(VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR);

    VkPipeline handle = b.Build("PipelineCache world stride=%u tcOff=%u depth=%d tess=%d",
                                k.stride, k.tcOffset, (int)k.depthTest, (int)tess);
    if (handle == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    Msg("[VK PipelineCache] Created pipeline stride=%u tcOff=%u depth=%d wmark=%d tess=%d",
        k.stride, k.tcOffset, (int)k.depthTest, (int)k.wmark, (int)tess);
    return handle;
}

// Test only. All four pipelines must exist before any pass can displace a
// draw. Depth-derived static motion uses the same masked MV target as World.
VkPipelineLayout ReliefLayout() { return meshLayout; }
// Pass 3 is the colour pass, one per spec mask and attachment list.
static u32 ReliefColorKey(u8 mask, bool guides) { return 3u | (u32(mask) << 8) | (u32(guides) << 24); }

static VkPipeline BuildRelief(u32 i, u8 mask, bool guides)
{
    VkVertexInputBindingDescription binding{};
    VkVertexInputAttributeDescription attrs[6]{};
    BuildVertexInputForStride(32,24,binding,attrs);
    VK::GfxPipelineBuilder builder(reliefMeshEnabled ? meshLayout : s_Layout);
    if (reliefMeshEnabled) builder.Mesh(reliefMesh);
    else builder.Vert(s_WorldLmapVS).Tess(s_WorldLmapTCS,reliefTES)
        .Bindings(&binding,1).Attrs(attrs,6);
    builder.Cull(VK_CULL_MODE_NONE)
        .Depth(true,i!=2,VK_COMPARE_OP_LESS_OR_EQUAL)
        .DepthTarget(i<2 ? VK_FORMAT_D32_SFLOAT : Swapchain.m_DepthFormat);
    VkBool32 values[kWorldSpecCount]; VkSpecializationMapEntry entries[kWorldSpecCount]; VkSpecializationInfo info{};
    if (i<2) ApplyMvAttachment(builder,i==1);
    else if (i==2) builder.Frag(reliefNormalFS).Color(SSAOPass::GetNormalFormat());
    else {
        BuildWorldSpecInfo(mask,guides,values,entries,info);
        builder.Frag(s_WorldLmapFS,&info).Color(VK::SceneColor::Format());
        VK::RRGuide::PipelineTargets(builder,true,guides);
    }
    auto pipe=builder.Build("HD relief pass %u",i);
    Msg("[HD relief] pipeline %u ready=%d",i,int(pipe!=VK_NULL_HANDLE));
    return pipe;
}

VkPipeline ReliefPipeline(u32 pass)
{
    if ((!reliefMeshEnabled && !TessAvailable()) || !s_Layout) return VK_NULL_HANDLE;
    std::lock_guard<std::mutex> lk(s_cacheMx);
    if (!reliefTES) reliefTES=g_ShaderManager->Load("hd_relief.tese.spv");
    if (!reliefNormalFS) reliefNormalFS=g_ShaderManager->Load("hd_relief_normal.frag.spv");
    if (reliefMeshEnabled && !reliefMesh) reliefMesh=g_ShaderManager->Load("hd_relief.mesh.spv");
    if (!(reliefMeshEnabled ? reliefMesh : reliefTES) || !reliefNormalFS) return VK_NULL_HANDLE;
    const bool guides=VK::RRGuide::Ready();
    VkPipeline selected{};
    for (u32 i=0;i<4;++i) {
        const u32 key=i==3 ? ReliefColorKey(s_FrameSpecMask,guides) : i;
        auto it=s_relief.find(key);
        if (it==s_relief.end()) it=s_relief.emplace(key,BuildRelief(i,s_FrameSpecMask,guides)).first;
        if (!it->second) return VK_NULL_HANDLE;
        if (i==pass) selected=it->second;
    }
    return selected;
}

// Under s_cacheMx.
static void QueueWorld(const Key& v)
{
    if (!s_queuedWorld.insert(v).second) return;
    QueueBuild([v] {
        VkPipeline p = CreatePipeline(v);
        std::lock_guard<std::mutex> done(s_cacheMx);
        if (!s_Pipelines.emplace(v, p).second && p) vkDestroyPipeline(VulkanHW.m_Device, p, nullptr);
    });
}

bool PrepareGuides(bool guides)
{
    if (!ps_r_prewarm_async || LoadScreen()) return true;   // built on demand / hidden by the load screen
    std::lock_guard<std::mutex> lk(s_cacheMx);
    bool ready = true;
    for (const auto& [key, pipe] : s_Pipelines) {
        if (key.rrGuides == guides) continue;
        Key v = key;
        v.rrGuides = guides;
        const u8 mask = u8((key.specMask & WS_POM) | s_FrameSpecMask);
        for (const u8 m : { mask, u8(mask | WS_GATED) }) {
            v.specMask = m;
            if (!s_Pipelines.count(v)) { QueueWorld(v); ready = false; }
        }
    }
    const u8 mask = TerrainMask(s_reliefDrawn.pom);
    for (const auto& [key, pipe] : s_TerrainColorPipelines) {
        if (((key & kTerrainGuides) != 0) == guides || ((key & kTerrainZoff) != 0) != s_reliefDrawn.zoff) continue;
        for (const u8 m : { mask, u8(mask | WS_GATED) }) {
            const u32 v = ((key ^ kTerrainGuides) & ~0xFFu) | m;
            if (!s_TerrainColorPipelines.count(v)) { QueueTerrain(v); ready = false; }
        }
    }
    for (const auto& [key, pipe] : s_relief) {
        const u32 v = ReliefColorKey(s_FrameSpecMask, guides);
        if ((key & 0xFFu) != 3u || s_relief.count(v)) continue;
        ready = false;
        if (s_queuedRelief.insert(v).second) QueueBuild([v, m = s_FrameSpecMask, guides] {
            VkPipeline p = BuildRelief(3, m, guides);
            std::lock_guard<std::mutex> done(s_cacheMx);
            if (!s_relief.emplace(v, p).second && p) vkDestroyPipeline(VulkanHW.m_Device, p, nullptr);
        });
    }
    return ready;
}

VkPipeline Get(const Key& key, bool allowGuides)
{
    std::lock_guard<std::mutex> lk(s_cacheMx);   // см. заметку у s_cacheMx
    if (!s_Layout) return VK_NULL_HANDLE;

    Key k = key;
    // Same live-toggle trick for the RR guide attachments: stamped from the module,
    // so r_dlss_rr lazily creates the 4-attachment variants instead of needing a
    // level reload — and never hands a 1-attachment pipeline to a guide scope.
    k.rrGuides = allowGuides && VK::RRGuide::Ready();
    // Stamp the frame-global bits (WS_FRAME) from the per-frame mask; the caller supplied
    // only the per-material POM bit. Flipping weather/debug mid-game switches to
    // (lazily created, disk-cached) variants — no level reload needed.
    k.specMask = (u8)((key.specMask & WS_POM) | s_FrameSpecMask);

    auto it = s_Pipelines.find(k);
    if (it != s_Pipelines.end()) return it->second;

    const auto with = [&](u8 mask) { Key v = k; v.specMask = mask; return v; };
    return BuiltOrQueue(k.specMask, WS_GATED,
        [&](u8 m) {
            const auto v = s_Pipelines.find(with(m));
            return v != s_Pipelines.end() ? v->second : VkPipeline(VK_NULL_HANDLE);
        },
        [&](u8 m) { QueueWorld(with(m)); },
        [&](u8 m) { const Key v = with(m); return s_Pipelines.emplace(v, CreatePipeline(v)).first->second; });
}

namespace {
    xr_vector<Key> s_prewarmWorld;       // pending world weather-variant keys
    xr_vector<u8>  s_prewarmTerrainMask; // pending terrain frame-masks (WS_FRAME bits)
    bool           s_prewarmBuilt = false;
}

bool PrewarmPending()
{
    // The precache countdown asks this. With the builds on workers there is nothing
    // to spread over those frames: WaitLoadBuilds() ends each one with its set ready.
    if (ps_r_prewarm_async) return false;
    return !s_prewarmBuilt || !s_prewarmWorld.empty() || !s_prewarmTerrainMask.empty();
}

bool PrewarmWeatherVariants(u32 budget)
{
    if (!s_Layout || ps_r_prewarm_async) return false;   // async: BuiltOrQueue covers the flips
    // First call: snapshot the work list — the WET/SNOW/WET|SNOW flips of every world
    // pipeline seen so far, plus the terrain weather masks. Nothing is created yet.
    if (!s_prewarmBuilt) {
        s_prewarmBuilt = true;
        const u8 flips[3] = { WS_WET, WS_SNOW, (u8)(WS_WET | WS_SNOW) };
        for (auto& kv : s_Pipelines) {
            for (u8 f : flips) {
                Key k = kv.first;
                k.specMask = (u8)(kv.first.specMask | f);
                if (k.specMask != kv.first.specMask) s_prewarmWorld.push_back(k);
            }
            // The flashlight going on (or off) flips the lamp-shadow bit: warm the
            // other side so the first click of the torch doesn't compile mid-game.
            Key k = kv.first;
            k.specMask = (u8)(kv.first.specMask ^ WS_LAMPSH);
            s_prewarmWorld.push_back(k);
        }
        for (u8 f : flips)
            s_prewarmTerrainMask.push_back((u8)((s_FrameSpecMask | f) & WS_FRAME));
        s_prewarmTerrainMask.push_back((u8)((s_FrameSpecMask ^ WS_LAMPSH) & WS_FRAME));
        Msg("[VK PipelineCache] prewarm queued %u world + %u terrain weather variants (%u/frame)",
            (u32)s_prewarmWorld.size(), (u32)s_prewarmTerrainMask.size(), budget);
    }
    // Create up to `budget` this call — spread across frames so cold uber-FS compiles
    // (~300ms each) don't freeze a whole frame.
    u32 done = 0;
    while (done < budget && !s_prewarmWorld.empty()) {
        Key k = s_prewarmWorld.back(); s_prewarmWorld.pop_back();
        std::lock_guard<std::mutex> lk(s_cacheMx);
        if (s_Pipelines.find(k) == s_Pipelines.end()) {
            s_Pipelines.emplace(k, CreatePipeline(k));
            ++done;
        }
    }
    while (done < budget && !s_prewarmTerrainMask.empty()) {
        const u8 m = s_prewarmTerrainMask.back(); s_prewarmTerrainMask.pop_back();
        const u8 saved = s_FrameSpecMask;   // GetTerrainPipeline reads the frame mask
        s_FrameSpecMask = m; GetTerrainPipeline(); s_FrameSpecMask = saved;
        ++done;
    }
    return !s_prewarmWorld.empty() || !s_prewarmTerrainMask.empty();
}

}}  // namespace VK::PipelineCache
