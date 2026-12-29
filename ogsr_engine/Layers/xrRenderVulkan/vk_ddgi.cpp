// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

// xrRenderVulkan — DDGI probe volume. See vk_ddgi.h.
#include "stdafx.h"
#include "vk_env_snapshot.h"
#include "vk_render_view.h"
#include "vk_ddgi.h"
#include "vk_ddgi_bricks.h"
#include "vk_ddgi_indoor.h"
#include "vk_pass_tonemap.h"
#include "vk_rt_dyn.h"
#include "vk_rt_scene.h"
#include "vk_rt_world.h"        // set 1 = the RT diffuse array (rt_shade.glsl samples it)
#include "vk_pass_gather.h"     // GatherPass::Wanted — the gather reads this field as its cache
#include "vk_lamp_rays.h"
#include "vk_pipeline_cache.h"
#include "vk_wrc.h"             // the world radiance cache: a probe ray asks it BEFORE it shades anything
#include "vk_buffer.h"
#include "vk_image.h"
#include "vk_texture.h"      // CVulkanTexture — the 1x1x6 sky-probe fallback
#include "vk_barriers.h"
#include "vk_descriptors.h"
#include "vk_compute_util.h"
#include "vk_command_buffer.h"
#include "vk_color_space.h"
#include "vk_env_light.h"
#include "vk_light.h"       // Lights::CollectFrame — the world-space list the probes shade with
#include "vk_ddgi_light_events.h"
#include "vk_ibl.h"          // the sky the probes integrate: SH9 irradiance + the prefiltered radiance probe
#include "vk_profiler.h"
#include "vk_gfx_pipeline.h"    // GfxPipelineBuilder — the two debug views draw geometry
#include "vk_pass_context.h"    // VK::BeginOverlayRendering — they draw ON TOP of the world
#include "vk_scene_color.h"     // SceneColor::Format — the HDR target they draw into
#include "vk_rendering.h"       // RenderingBuilder (the x-ray variant skips depth entirely)
#include "vk_shaders.h"         // g_ShaderManager — the debug views load their own SPIR-V
#include "vk_swapchain.h"       // Swapchain.m_DepthFormat for the depth-tested twins
#include "HW_Vulkan.h"

#include "../../xr_3da/device.h"
#include "../../xrCDB/xrCDB.h"
#include "../../xr_3da/IGame_Level.h"
#include "../../xr_3da/IGame_Persistent.h"
#include "../../xr_3da/Environment.h"

#include <cmath>

extern int ps_r_gi_balance;
extern int ps_r_gi_debug, ps_r_gi_patch;
extern int   ps_r_ddgi;
extern int   ps_r_ddgi_dim_xz;
extern int   ps_r_ddgi_dim_y;
extern int   ps_r_ddgi_rays, ps_r_ddgi_adaptive_rays, ps_r_ddgi_guiding;
extern float ps_r_ddgi_spacing;
extern float ps_r_ddgi_hysteresis;
extern float ps_r_ddgi_norm_bias;
extern float ps_r_ddgi_view_bias;
extern float ps_r_ddgi_depth_sharp;
extern float ps_r_ddgi_probe_dist;
extern float ps_r_ddgi_energy;
extern float ps_r_ddgi_clamp;
extern int   ps_r_ddgi_cascades;
extern int   ps_r_ddgi_adaptive, ps_r_ddgi_virtual, ps_r_ddgi_events;
extern int   ps_r_ddgi_dark_stability;
extern int   ps_r_ddgi_lights;
extern float ps_r_ddgi_bounce;
extern float ps_r_rt_albedo;   // r_rt_albedo — GI-only reflectance scale, shipped in casc.w x256
extern float ps_r_gi_indoor;      // r_gi_indoor - reflectance boost under a ceiling, at FULL DAYLIGHT
extern float ps_r_gi_indoor_night;// r_gi_indoor_night - the same boost when the sun is gone
extern float ps_r_gi_indoor_dist; // r_gi_indoor_dist - how far up the ceiling test looks (m)
extern float ps_r_ddgi_light;
extern int   ps_r_rtgi_debug;
// PROBE RELOCATION — see shaders/ddgi_relocate.comp.glsl for what each one means.
extern int   ps_r_ddgi_reloc;
extern float ps_r_ddgi_reloc_near;
extern float ps_r_ddgi_reloc_frac;
extern float ps_r_ddgi_reloc_step;
extern float ps_r_ddgi_reloc_max;
extern float ps_r_ddgi_reloc_back;
extern float ps_r_ddgi_reloc_decay;
extern int   ps_r_gi_probe;       // the GI pixel debugger holds the relocation audit window open
extern float ps_r_ddgi_edge_clamp; // cap on the coarse cascade in the cross-fade (0 = off)
extern int   ps_r_ddgi_crush_tri;   // trilinear weight after the crush (RTXGI order)
extern int   ps_r_ddgi_fixed_rays;  // unrotated relocation/classification rays per probe
extern int   ps_r_ddgi_budget, ps_r_ddgi_sched_stats;
extern int   ps_r_gi_sequence, ps_r_gi_reference, ps_r_sky_sh_debug;
extern int   ps_r_ddgi_sched;       // 0 = round-robin, 1 = cascade 0 every other frame
extern float ps_r_gather_clamp;    // the GATHER's own per-ray ceiling (0 = inherit ps_r_ddgi_clamp)
extern int   ps_r_gather_scache_blur; // 1 = prefilter the screen cache's hit (5 taps)
// DEBUG VIEWS — see DrawDebug below and shaders/ddgi_{probe,ray}_debug.*.
extern int   ps_r_ddgi_show_probes;
extern int   ps_r_ddgi_show_rays;
extern int   ps_r_ddgi_show_xray;
extern float ps_r_ddgi_show_dist;
extern float ps_r_ddgi_show_size;
extern float ps_r_ddgi_show_rays_scale;
extern float ps_r_ddgi_show_rays_dist;

namespace VK { namespace DDGI {

namespace {

constexpr u32 kFramesInFlight = CVulkanCommandManager::FRAMES_IN_FLIGHT;
constexpr int kIrrN  = 6;
constexpr int kDepN  = 14;
constexpr int kIrrT  = kIrrN + 2;
constexpr int kDepT  = kDepN + 2;

// ⚠ Mirrors DDGIConstsBlock in shaders/ddgi_common.glsl EXACTLY (std140; every
// member is a 16-byte vector, so the offsets are unambiguous — that is why the
// block is built out of ivec4/vec4 and nothing else).
constexpr u32 kMaxCascades = 6;   // must equal DDGI_MAX_CASCADES in ddgi_common.glsl

struct Consts {
    s32   base[kMaxCascades][4];      // per cascade: xyz = window low corner, in THAT cascade's absolute grid coords
    s32   prevBase[kMaxCascades][4];  // per cascade: the window as of that cascade's PREVIOUS UPDATE
    s32   dims[4];        // xyz = grid dims (same for every cascade), w = rays per probe
    s32   layout_[4];     // x = probes per atlas row, y = SH9 sky live, z = sky cube live, w = cascade updated this frame
    s32   casc[4];        // x = cascade count, y = probes per cascade
    float grid[4];        // x = cascade 0 spacing, y = hysteresis, z = normal bias, w = depth sharpness
    float rayRot[4];      // per-frame rotation quaternion
    float sunDir[4];      // xyz = to-sun, w = max ray distance
    float sunColor[4];    // rgb; w = sky irradiance scale (the receivers' L.sky_params.y)
    float skyColor[4];    // rgb (flat fallback while the SH projection has not landed), w = energy scale
    float params[4];      // x = probe max distance, y = view bias, z = radiance clamp, w = bounce feedback
    s32   reloc[4];       // x = first atlas row of the offset strip, y = its width in texels, z = relocation live
    // INDOOR REFLECTANCE COMPENSATION (r_gi_indoor / r_gi_indoor_dist). Appended at
    // the TAIL for the reason the block already documents: every offset above it
    // stays put, so a shader that was NOT recompiled still reads the right words.
    float indoor[4];      // x = boost (1 = off), y = up-ray reach (m), z/w reserved
    // EDGE-OF-WINDOW ENERGY CEILING (r_ddgi_edge_clamp) — x = k, cap on the coarse
    // cascade's luminance in the cross-fade (see ddgi_common.glsl). Tail append,
    // same contract as `indoor`: only recompiled consumers see it.
    float edge[4];        // x = k (0 = off), y = the gather's own per-ray clamp
                          // (r_gather_clamp, 0 = inherit params.z), z = prefilter the
                          // screen cache (r_gather_scache_blur), w = extra rays on
                          // curved depth (r_gather_rays_edge). ⚠ THIS VEC4 IS FULL.
    // x = r_gather_lazy — skip the probe-lattice walk where its blend weight is
    // already zero (a pure cost knob; see gather.comp). y/z/w reserved.
    float edge2[4];
    // RTXGI conformance switches — x = r_ddgi_hit_sky, y = r_ddgi_crush_tri,
    // z = fixed rays per probe (the first z of every probe's dims.w), w =
    // r_ddgi_skip_buried. Tail append, same contract as `indoor`.
    s32   fix[4];
    // PROBE CLASSIFICATION — x = on, y = refresh period (updates), z = this
    // cascade's update counter (staggers the refreshes), w = signed (budget + 1), 0 for direct.
    s32   classify[4];
    BrickPool::Tag bricks[kMaxCascades - 1][BrickPool::capacity];
    RTDyn::GILeaf rigid[RTDyn::MaxGILeaves];
    float lightStep[4]; // xyz centre, w radius, zero outside the response window
};
static_assert(sizeof(Consts) == 32 * kMaxCascades + 240 + 5 * 128 * 16 + 128 * 32 + 16, "must match DDGIConstsBlock");

bool s_inited = false;
bool s_failed = false;
std::atomic<bool> s_building{false};    // the background job owns the pipelines and s_failed

// ---- resources -------------------------------------------------------------
VkImage       s_irrImg = VK_NULL_HANDLE, s_depImg = VK_NULL_HANDLE;
VmaAllocation s_irrAll = nullptr,        s_depAll = nullptr;
VkImageView   s_irrView = VK_NULL_HANDLE, s_depView = VK_NULL_HANDLE;
VkSampler     s_sampler = VK_NULL_HANDLE;
CVulkanBuffer s_rays;
// Dispatch arguments | compact local probe IDs | one demand bit per global probe.
CVulkanBuffer s_work;
CVulkanBuffer s_queueStats[kFramesInFlight];
bool s_pendingStats[kFramesInFlight]{};
int s_rayHistoryMode = 0;
bool s_sampleGuiding[kFramesInFlight]{};
int s_sampleBudget[kFramesInFlight]{};
VK::ComputeProgram s_schedule, s_markDemand;
VkDescriptorSet s_workSets[kFramesInFlight]{}, s_demandSets[kFramesInFlight]{};
VkSampler s_depthPoint = VK_NULL_HANDLE;
u64 s_markFrame = ~0ull;
int s_markMode = 0;
constexpr u32 kArgsBytes = 3 * sizeof(VkDispatchIndirectCommand);
// One uint per ray of the cascade being updated: bit 0 = the ray stopped on SOLID
// geometry, bit 1 = it hit that geometry from behind. Its own channel rather than
// the sign of the distance (the DDGI convention) because this world has a THIRD
// kind of hit — a leaf card — and a probe inside a crown must not be relocated.
// See the write at the bottom of ddgi_trace.comp.glsl.
CVulkanBuffer s_relocHints;
CVulkanBuffer s_shDummy;   // zeroed stand-in for the sky SH9 SSBO until vk_ibl projects one
// The dynamic lights the probe rays shade with, world-space, refilled every frame.
// ⚠ Its own buffer rather than the env UBO: the probe trace is a COMPUTE pass with
// its own set, and pulling in light_ubo.glsl would drag the whole 5 KB Lighting
// block (and its ENV_SET indirection) into a shader that wants 48 bytes per light.
CVulkanBuffer s_lights[kFramesInFlight];
constexpr u32 kMaxRtLights = 256;
constexpr u32 kMaskWords = kMaxRtLights / 32;
struct LightBuffer {
    Lights::GpuLight lights[kMaxRtLights];
    u32 masks[kMaxCascades - 1][BrickPool::capacity][kMaskWords];
};
static_assert(sizeof(Lights::GpuLight) == 48 && Lights::kMaxClusterLights == kMaxRtLights);
// Neutral 1x1x6 stand-in for the prefiltered sky cube. vk_ibl's probe does not
// exist until the first prefilter lands, and a statically-used descriptor that was
// never written is undefined behaviour even for a shader that never samples it.
CVulkanTexture* s_skyFallback = nullptr;
VkSampler       s_cubeSampler = VK_NULL_HANDLE;
CVulkanBuffer s_consts[kFramesInFlight];

u32 s_dimXZ = 0, s_dimY = 0, s_rayCount = 0, s_probeCount = 0, s_ppr = 0;
// FIXED RAYS (r_ddgi_fixed_rays): an unrotated set traced IN FRONT of the rotated
// one in every probe's run of the ray buffer — [0, F) fixed, [F, F + rays) rotated.
// s_rayCount stays the rotated (blended) count; s_rayStride is the run length and
// what the shaders see as dims.w.
u32 s_fixedRays = 0, s_rayStride = 0;
// The distance atlas format: RG32F wherever the device can storage-write AND
// linearly filter it (every desktop GPU in practice, but linear filtering of
// 32-bit float formats is optional in Vulkan), RG16F with its own blend .spv
// otherwise — the shader's storage format qualifier has to match the view.
VkFormat s_depFormat = VK_FORMAT_R32G32_SFLOAT;
// PROBE RELOCATION (r_ddgi_reloc). The per-probe offset lives in a strip of extra
// rows at the BOTTOM of the irradiance atlas — one RGBA16F texel per probe, xyz =
// metres off the lattice, w = "this probe just moved". Living there rather than in
// a buffer of its own is what keeps the feature out of six other descriptor sets:
// every consumer of the field already has this atlas bound. See ddgi_common.glsl.
u32 s_offsRow0 = 0;   // first atlas ROW of the strip
u32 s_offsW    = 0;   // its width in texels (= the atlas width)
u32 s_offsRows = 0;
u32 s_cascades = 0;      // nested windows, each 2x the spacing and reach of the last
u32 s_perCascade = 0;    // probes in ONE cascade = the per-frame work unit
u32 s_gen = 0;
bool s_needClear = true;
bool s_extraLevel = false;
bool s_parentReady = false;
float s_firstSpacing = 0.f;
BrickPool s_bricks[kMaxCascades - 1];
int s_paged = 0;
LightEvents s_lightEvents;
bool s_trackLights = false;
IndoorLevel s_indoor;
bool s_localLevel = false;
IndoorLevel s_local;
struct Opening { Fvector center; float width; Fvector normal; float samples; };
struct Openings { Opening slots[4]; };
static_assert(sizeof(Openings) == 128);
xr_vector<u32> s_levelWords;
size_t s_levelCapacity = 0;
bool s_uploadOpenings = false;
struct SurfaceSample {
    Fvector point{};
    u32 frame = ~0u;
    bool valid = false, edge = false;
    Openings openings{};
    Fvector eye{}, direction{}, up{};
    const void* model = nullptr;
    u32 sampled = ~0u;
};
RT::PerSlot<SurfaceSample> s_surface;
Fvector s_anchor{}, s_candidate{};
float s_hold = 0.f;

// Per cascade, because they are measured at different times: base[c] is where that
// cascade's atlas content lives, and it only moves on the frame that cascade updates.
s32  s_base[kMaxCascades][3]     = {};
s32  s_prevBase[kMaxCascades][3] = {};
bool s_haveBase[kMaxCascades]    = {};
u32  s_cascThisFrame = 0;
u64  s_updateTick    = 0;
Fvector s_lastCam    = {};
bool s_lastCamValid  = false;
bool s_away          = false;   // cut to a place the ray world does not hold yet
u32  s_unmeasured    = 0;       // levels still standing at the place before the cut, one bit each
// Updates each cascade has had since the field was (re)built. Staggers the
// refreshes of classified-inactive probes (Consts::classify.z).
u32  s_cascUpdates[kMaxCascades] = {};
u64  s_frame       = ~0ull;
u32  s_slot        = 0;

// ---- pipelines -------------------------------------------------------------
VkDescriptorSetLayout s_traceLayout = VK_NULL_HANDLE;
VkDescriptorPool      s_tracePool   = VK_NULL_HANDLE;
VkDescriptorSet       s_traceSets[kFramesInFlight] = {};
VkPipelineLayout      s_tracePipeLayout = VK_NULL_HANDLE;
VkPipeline            s_tracePipe = VK_NULL_HANDLE;

// ---- probe relocation ------------------------------------------------------
VkDescriptorSetLayout s_relocLayout = VK_NULL_HANDLE;
VkDescriptorPool      s_relocPool   = VK_NULL_HANDLE;
VkDescriptorSet       s_relocSets[kFramesInFlight] = {};
VkPipelineLayout      s_relocPipeLayout = VK_NULL_HANDLE;
VkPipeline            s_relocPipe = VK_NULL_HANDLE;
// Self-audit counters, one buffer per frame slot because the CPU reads a slot's
// numbers while later frames are still writing theirs. HOST-visible: six atomics
// per probe update is nothing, and a readback path would be more machinery than
// the numbers are worth.
CVulkanBuffer s_relocStats[kFramesInFlight];
struct RelocPush { float nearK, frac, stepK, maxK, backFrac, decay; s32 audit;
                   float camX, camY, camZ, nearR; };
// Accumulated across dispatches so the log gets one line per second or so rather
// than one per frame — and only for a while after the feature is switched on,
// the same window vk_wrc uses.
u64  s_relocSeen = 0, s_relocBuried = 0, s_relocMoved = 0, s_relocOffMM = 0;
u64  s_relocBackHits = 0, s_relocHits = 0;
// The same backface question asked of DOWNWARD rays only — see the shader. This is
// the one that says whether the winding is worth believing.
u64  s_relocDownHits = 0, s_relocDownBack = 0;
// ⭐AND THE PROBES AROUND THE PLAYER, IN ABSOLUTE NUMBERS. A percentage over a
// whole cascade printed 0.0% for a room whose entire question was two or three
// probes — the instrument was too coarse to answer the only thing being asked.
u64  s_relocLocal = 0, s_relocLocalBuried = 0, s_relocLocalMoved = 0, s_relocLocalOffMM = 0;
u64  s_relocLocalHits = 0;   // solid hits of THOSE probes — "are the walls in the BVH at all"
// PROBE CENSUS (milli-luminance sums): the probes near the camera against the whole
// cascade. Their ratio is "do the probes inside this house shine like the street".
u64  s_relocLocalIrrM = 0, s_relocAllIrrM = 0;
u64  s_relocInactive = 0;   // classification: probes flagged inactive (r_ddgi_classify)
u32  s_relocSamples = 0;   // dispatches folded into the sums above
u32  s_relocSamplesForLocal = 0;   // same count, kept separate so the local means survive a reset
u32  s_relocPrints  = 0;   // audit windows already printed
int  s_relocWas     = -1;  // last seen r_ddgi_reloc, to catch the toggle
float s_indoorBoostNow = 1.f;   // the indoor boost as fed to the shaders this frame (IndoorBoost())

// ---- debug views (r_ddgi_show_probes / r_ddgi_show_rays) --------------------
// Two draws that generate their own vertices: six per probe for the dots, two per
// ray for the segments. No vertex buffer, because everything they need already
// lives on the GPU — and the offsets in particular the CPU has never seen.
VkDescriptorSetLayout s_dbgLayout = VK_NULL_HANDLE;
VkDescriptorPool      s_dbgPool   = VK_NULL_HANDLE;
VkDescriptorSet       s_dbgSets[kFramesInFlight] = {};
VkPipelineLayout      s_dbgPipeLayout = VK_NULL_HANDLE;
// Depth-tested and x-ray twins of each: a probe sealed inside a wall is exactly
// the one worth looking at, and depth testing is what hides it.
VkPipeline s_dbgProbePipe = VK_NULL_HANDLE, s_dbgProbePipeX = VK_NULL_HANDLE;
VkPipeline s_dbgRayPipe   = VK_NULL_HANDLE, s_dbgRayPipeX   = VK_NULL_HANDLE;
bool       s_dbgInited = false, s_dbgFailed = false;
struct DbgPush { Fmatrix viewProj; float cam[4]; float opts[4]; };
struct BoundDbg { VkBuffer consts, rays; VkImageView irr, dep; };
BoundDbg s_boundDbg[kFramesInFlight] = {};

VkDescriptorSetLayout s_blendLayout = VK_NULL_HANDLE;
VkDescriptorPool      s_blendPool   = VK_NULL_HANDLE;
VkDescriptorSet       s_blendSets[kFramesInFlight * 2] = {};   // [frame*2 + 0] irr, [frame*2 + 1] dep
VkPipelineLayout      s_blendPipeLayout = VK_NULL_HANDLE;
VkPipeline            s_blendIrrPipe = VK_NULL_HANDLE;
VkPipeline            s_blendDepPipe = VK_NULL_HANDLE;

// What the trace set currently points at — the bubble rebuild swaps all three
// geometry handles at once and a set an in-flight command buffer still uses must
// not be rewritten under it (same rule as the RTAO/RTGI passes).
struct BoundRT { VkAccelerationStructureKHR tlas; VkBuffer verts, mats, alb, consts, rays, sh;
                 VkImageView skyCube, irr, dep;
                 VkBuffer wrcConsts, wrcCells, wrcList, wrcCtrl, hints; };
BoundRT s_boundTrace[kFramesInFlight] = {};
struct BoundBlend { VkBuffer consts, rays; VkImageView img, offs; };
BoundBlend s_boundBlend[kFramesInFlight * 2] = {};
struct BoundReloc { VkBuffer consts, rays, stats, hints; VkImageView img; };
BoundReloc s_boundReloc[kFramesInFlight] = {};

u32 CeilSqrt(u32 v)
{
    u32 r = u32(std::ceil(std::sqrt(double(v))));
    return _max(1u, r);
}

void DestroyAtlases()
{
    if (s_irrView) { vkDestroyImageView(VulkanHW.m_Device, s_irrView, nullptr); s_irrView = VK_NULL_HANDLE; }
    if (s_depView) { vkDestroyImageView(VulkanHW.m_Device, s_depView, nullptr); s_depView = VK_NULL_HANDLE; }
    if (s_irrImg)  { VK::Vram::DestroyImage(VulkanHW.m_Allocator, s_irrImg, s_irrAll); s_irrImg = VK_NULL_HANDLE; s_irrAll = nullptr; }
    if (s_depImg)  { VK::Vram::DestroyImage(VulkanHW.m_Allocator, s_depImg, s_depAll); s_depImg = VK_NULL_HANDLE; s_depAll = nullptr; }
    for (auto& pending : s_pendingStats) pending = false;
    s_work.Destroy();
    s_markFrame = ~0ull;
    s_markMode = 0;
    s_rays.Destroy();
    s_relocHints.Destroy();
    s_probeCount = 0;
}

// (Re)create everything whose size depends on the grid shape. Returns false if
// the volume cannot be built, which disables it rather than half-running it.
bool EnsureResources()
{
    const u32 dimXZ = u32(_max(4, _min(64, ps_r_ddgi_dim_xz)));
    const u32 dimY  = u32(_max(2, _min(32, ps_r_ddgi_dim_y)));
    const u32 rays  = u32(_max(8, _min(64, ps_r_ddgi_rays)));
    const u32 ordinary = u32(_max(1, _min(int(kMaxCascades), ps_r_ddgi_cascades)));
    // The UBO holds six windows. Never steal the outermost level for refinement.
    const bool extra = ps_r_ddgi_adaptive != 0 && ordinary < kMaxCascades;
    static bool warned = false;
    const bool full = ps_r_ddgi_adaptive != 0 && !extra;
    if (full && !warned)
        Msg("[VK DDGI] adaptive skipped: all %u cascade slots occupied", ordinary);
    warned = full;
    const bool local = ps_r_ddgi_adaptive == 3 && ordinary + 2 <= kMaxCascades &&
                       dimXZ >= 8 && dimY >= 4;
    static bool limited = false;
    const bool fallback = ps_r_ddgi_adaptive == 3 && extra && !local;
    if (fallback && !limited)
        Msg("[VK DDGI] local detail needs two free levels and at least 8x4x8 probes; using indoor only");
    limited = fallback;
    const u32 casc = ordinary + (extra ? 1u : 0u) + (local ? 1u : 0u);
    const u32 fixedR = u32(_max(0, _min(32, ps_r_ddgi_fixed_rays)));

    if (s_levelCapacity >= s_levelWords.size() && s_probeCount != 0 && dimXZ == s_dimXZ && dimY == s_dimY && rays == s_rayCount &&
        casc == s_cascades && fixedR == s_fixedRays && extra == s_extraLevel && local == s_localLevel) return true;

    // The old atlases may still be referenced by frames in flight. This only runs
    // on a console change, so a full idle is the honest way to make it safe.
    VK_DeviceWaitIdleLocked();
    DestroyAtlases();

    s_extraLevel = extra;
    s_localLevel = local;
    s_dimXZ = dimXZ; s_dimY = dimY; s_rayCount = rays; s_cascades = casc;
    s_fixedRays = fixedR; s_rayStride = rays + fixedR;
    s_perCascade = dimXZ * dimY * dimXZ;
    // All cascades share ONE atlas, laid out as consecutive runs. The atlas is sized
    // for every cascade, but only one cascade's worth is traced and blended per frame.
    s_probeCount = s_perCascade * casc;
    s_ppr = CeilSqrt(s_probeCount);
    const u32 rows = (s_probeCount + s_ppr - 1) / s_ppr;

    // The relocation strip: one texel per probe, packed across the atlas's full
    // width, in rows appended below the last tile row. It is part of the same image
    // so that consumers need no second binding — and it sits BELOW every tile, so
    // no bilinear tap inside a tile can reach it (the one-texel tile border already
    // keeps taps in their own tile).
    s_offsW    = s_ppr * kIrrT;
    s_offsRows = (s_probeCount + s_offsW - 1) / s_offsW;
    s_offsRow0 = rows * kIrrT;

    const VkExtent2D irrExt{ s_ppr * kIrrT, rows * kIrrT + s_offsRows };
    const VkExtent2D depExt{ s_ppr * kDepT, rows * kDepT };

    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    // ⚠ DISTANCE MOMENTS ARE RG32F. The Chebyshev variance is E[d^2] - E[d]^2, a
    // difference of two large, close numbers; in fp16 the step of d^2 at the
    // coarse cascades' 32 m+ ceilings (1.0 at 1024) is as large as the variance
    // being measured, so the test those cascades ran was mostly quantisation.
    // Twice the memory of the distance atlas (~16 MB at the shipping grid).
    // s_depFormat falls back to RG16F on a device that cannot filter RG32F (Init).
    if (!CreateImage2D(VK_FORMAT_R16G16B16A16_SFLOAT, irrExt, usage, s_irrImg, s_irrAll, "DDGI/irradiance") ||
        !CreateImage2D(s_depFormat,                   depExt, usage, s_depImg, s_depAll, "DDGI/distance")) {
        Msg("![VK DDGI] atlas create failed (%ux%u probes, %ux%u / %ux%u texels) — volume off",
            dimXZ, dimY, irrExt.width, irrExt.height, depExt.width, depExt.height);
        DestroyAtlases();
        return false;
    }
    s_irrView = CreateImageView(s_irrImg, VK_FORMAT_R16G16B16A16_SFLOAT);
    s_depView = CreateImageView(s_depImg, s_depFormat);

    // Queue, last frame's visibility bits, then one persistent error score
    // per global probe. BeginMark clears only the visibility bits.
    s_rayHistoryMode = 0;
    s_levelCapacity = s_levelWords.size();
    s_uploadOpenings = true;
    s_work.Create(kArgsBytes + sizeof(u32) * (s_perCascade + (s_probeCount + 31) / 32 + s_probeCount + s_levelCapacity),
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                  VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
    if (!s_work.IsValid()) {
        DestroyAtlases();
        return false;
    }

    // Sized for ONE cascade: that is all a frame ever traces.
    s_rays.Create(VkDeviceSize(s_perCascade) * s_rayStride * sizeof(float) * 4,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
    // The relocation hints ride along with the rays: same count, same lifetime, and
    // written by the same dispatch. A uint each — one byte would do, but a byte
    // array costs an extension and this is 512 KB against the ray buffer's 2 MB.
    s_relocHints.Create(VkDeviceSize(s_perCascade) * s_rayStride * sizeof(u32),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);

    if (!s_irrView || !s_depView || !s_rays.IsValid() || !s_relocHints.IsValid()) {
        Msg("![VK DDGI] atlas view / ray buffer alloc failed — volume off");
        DestroyAtlases();
        return false;
    }

    s_needClear = true;
    for (auto& h : s_haveBase) h = false;
    s_updateTick = 0;
    for (auto& n : s_cascUpdates) n = 0;
    ++s_gen;
    for (auto& b : s_boundTrace) b = BoundRT{};
    for (auto& b : s_boundBlend) b = BoundBlend{};
    for (auto& b : s_boundReloc) b = BoundReloc{};
    s_relocPrints = 0; s_relocSamples = 0;

    const float first = ps_r_ddgi_spacing * (local ? 0.25f : extra ? 0.5f : 1.f);
    const float reachOuter = first * float(1u << (casc - 1)) * float(dimXZ);
    if (extra) Msg("[VK DDGI] reserved %u detail levels: finest %.2f m, %u ordinary levels unchanged", casc - ordinary, first, ordinary);
    Msg("[VK DDGI] %u cascades x %ux%ux%u = %u probes (%u per cascade, ONE updated per frame) | "
        "spacing %.2f..%.2f m, reach %.0f m, %u rays (+%u fixed) | irradiance %ux%u (+%u row%s of relocation "
        "offsets from y=%u), distance %ux%u, rays %.1f MB",
        casc, dimXZ, dimY, dimXZ, s_probeCount, s_perCascade,
        first, first * float(1u << (casc - 1)), reachOuter, rays, fixedR,
        irrExt.width, irrExt.height, s_offsRows, (s_offsRows == 1) ? "" : "s", s_offsRow0,
        depExt.width, depExt.height,
        float(s_rays.GetSize()) / (1024.f * 1024.f));
    return true;
}

// A uniformly distributed random rotation (Shoemake). Used to turn the fixed
// Fibonacci ray set into a different set every frame — without it the hysteresis
// would converge to whatever those exact directions happen to see.
void RandomQuat(float q[4])
{
    const float u1 = Random.randF(), u2 = Random.randF(), u3 = Random.randF();
    const float s1 = std::sqrt(1.f - u1), s2 = std::sqrt(u1);
    const float t1 = 2.f * PI * u2,       t2 = 2.f * PI * u3;
    q[0] = s1 * std::sin(t1);
    q[1] = s1 * std::cos(t1);
    q[2] = s2 * std::sin(t2);
    q[3] = s2 * std::cos(t2);
}

}   // anon namespace

void SunSky(Fvector& toSun, Fvector3& sunColor, Fvector3& skyColor)
{
    sunColor.set(1.f, 1.f, 1.f);
    skyColor.set(0.30f, 0.33f, 0.40f);
    if (g_pGamePersistent) {
        if (const auto* E = ES().CurrentEnv) {
            sunColor = E->sun_color;
            skyColor.set(E->hemi_color.x, E->hemi_color.y, E->hemi_color.z);
        }
    }
    ColorSpace::Linearize(skyColor);

    toSun = EnvLight::SunDirVisual();     // env sun_dir travels DOWNWARD
    toSun.mul(-1.f);
    sunColor = EnvLight::SunRadiance(toSun, sunColor);
    if (toSun.magnitude() > 1e-4f) toSun.normalize(); else toSun.set(0.f, 1.f, 0.f);
}

void SkyInputs(VkBuffer& shBuffer, VkImageView& skyCube, VkSampler& cubeSampler)
{
    // The same two liveness tests Update() writes into layout_.y / layout_.z, so a
    // consumer of ddgi_sky.glsl reads the coefficients through the flags that were
    // set for THIS frame's constants. Deriving them twice from IBL is safe because
    // both derivations happen inside one frame, before any submit.
    const bool shLive   = (IBL::GetSHBuffer() != VK_NULL_HANDLE) && IBL::SHReady();
    const bool cubeLive = (IBL::GetSpecView() != VK_NULL_HANDLE) && IBL::Ready();
    shBuffer    = shLive   ? IBL::GetSHBuffer() : s_shDummy.GetHandle();
    skyCube     = cubeLive ? IBL::GetSpecView() : (s_skyFallback ? s_skyFallback->GetView() : VK_NULL_HANDLE);
    cubeSampler = cubeLive ? IBL::GetSampler()  : s_cubeSampler;
}

static bool CreateResources()
{
    if (s_inited) return !s_failed;
    s_inited = true;

    if (!RTScene::Init()) { s_failed = true; return false; }

    // trace: 0 TLAS, 1 verts, 2 mats, 3 albedo, 4 consts, 5 ray output,
    //        6 sky SH9 (irradiance, for a HIT's sky term),
    //        7 prefiltered sky cube (radiance, for a MISS),
    //        8/9 the probe atlases THEMSELVES — the multi-bounce read of last
    //            frame's field at the hit point,
    //        10 the frame's dynamic lights, world-space. See ddgi_trace.comp.glsl.
    //        11..14 THE WORLD RADIANCE CACHE (vk_wrc): constants, cell table,
    //            shade queue, control block. A probe ray asks it before shading
    //            anything, and on a hit it shades NOTHING — which is the whole
    //            reason idTech 8's probe update costs 0.08 ms.
    if (!VK::MakeDescriptorSets({ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },   // 15: relocation hints
                                kFramesInFlight, s_traceLayout, s_tracePool, s_traceSets,
                                VK_SHADER_STAGE_COMPUTE_BIT, "DDGItrace")) {
        s_failed = true; return false;
    }
    // blend: 0 consts, 1 rays, 2 target atlas, 3 the IRRADIANCE atlas again.
    // 3 exists for the relocation strip alone: both blends have to know whether the
    // probe moved since the history they hold was measured, and the distance blend
    // cannot read that out of its own (RG16F) atlas. The irradiance blend has the
    // same image at 2 and reads the strip through that one.
    if (!VK::MakeDescriptorSets({ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },
                                kFramesInFlight * 2, s_blendLayout, s_blendPool, s_blendSets,
                                VK_SHADER_STAGE_COMPUTE_BIT, "DDGIblend")) {
        s_failed = true; return false;
    }
    // relocate: 0 consts, 1 rays (this update's), 2 the irradiance atlas (the offset
    // strip is written here), 3 the self-audit counters, 4 the per-ray hints.
    if (!VK::MakeDescriptorSets({ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                                kFramesInFlight, s_relocLayout, s_relocPool, s_relocSets,
                                VK_SHADER_STAGE_COMPUTE_BIT, "DDGIreloc")) {
        s_failed = true; return false;
    }

    // Set 1 = the world diffuse array, owned by vk_rt_world and shared with the
    // RT preview: one publication of the table, one place a slot can be wrong.
    const VkDescriptorSetLayout texLayout = RTWorld::TexSetLayout();
    if (texLayout == VK_NULL_HANDLE) {
        Msg("![VK DDGI] no RT diffuse array (descriptor indexing?) — probe volume disabled");
        s_failed = true; return false;
    }
    if (!s_schedule.Sets(
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
            kFramesInFlight, s_workSets, VK_SHADER_STAGE_COMPUTE_BIT, "DDGI.Schedule") || !s_schedule.Layout(sizeof(Openings)) ||
        !s_markDemand.Sets(
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER },
            kFramesInFlight, s_demandSets, VK_SHADER_STAGE_COMPUTE_BIT, "DDGI.Mark") || !s_markDemand.Layout(sizeof(Fmatrix))) {
        s_failed = true; return false;
    }
    s_tracePipeLayout = VK::MakePipelineLayout({ s_traceLayout, texLayout, s_schedule.setLayout });
    s_blendPipeLayout = VK::MakePipelineLayout({ s_blendLayout, s_schedule.setLayout });
    s_relocPipeLayout = VK::MakePipelineLayout({ s_relocLayout, s_schedule.setLayout }, sizeof(RelocPush));
    if (!s_tracePipeLayout || !s_blendPipeLayout || !s_relocPipeLayout) { s_failed = true; return false; }

    {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(VulkanHW.m_PhysicalDevice, VK_FORMAT_R32G32_SFLOAT, &fp);
        const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        const bool fp32 = (fp.optimalTilingFeatures & need) == need;
        s_depFormat = fp32 ? VK_FORMAT_R32G32_SFLOAT : VK_FORMAT_R16G16_SFLOAT;
        if (!fp32) Msg("~[VK DDGI] RG32F cannot be storage-written + linearly filtered here — distance moments fall back to RG16F");
    }

    for (u32 i = 0; i < kFramesInFlight; ++i) {
        s_consts[i].Create(sizeof(Consts), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                           VMA_MEMORY_USAGE_AUTO_PREFER_HOST, false);
        if (!s_consts[i].IsValid()) { Msg("![VK DDGI] consts UBO alloc failed"); s_failed = true; return false; }
        // Per slot, because it is rewritten every frame while earlier frames are
        // still reading theirs.
        s_lights[i].Create(sizeof(LightBuffer), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VMA_MEMORY_USAGE_AUTO_PREFER_HOST, false);
        if (!s_lights[i].IsValid()) { Msg("![VK DDGI] light SSBO alloc failed"); s_failed = true; return false; }
        s_queueStats[i].Create(12 * sizeof(u32), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               VMA_MEMORY_USAGE_AUTO_PREFER_HOST, false);
        if (!s_queueStats[i].IsValid()) { s_failed = true; return false; }
        // Six counters, zeroed by the CPU on the frame it reads them back.
        s_relocStats[i].Create(16 * sizeof(u32), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               VMA_MEMORY_USAGE_AUTO_PREFER_HOST, false);
        if (!s_relocStats[i].IsValid()) { Msg("![VK DDGI] relocation stats alloc failed"); s_failed = true; return false; }
        if (void* p = s_relocStats[i].Map()) { memset(p, 0, 16 * sizeof(u32)); s_relocStats[i].Flush(); s_relocStats[i].Unmap(); }
    }

    // Placeholder for the sky SH9 SSBO (trace binding 6) until vk_ibl has projected
    // one. Its OWN buffer rather than an alias of the ray buffer: aliasing a buffer
    // the same dispatch writes would be a read-after-write hazard against itself,
    // and sync validation would (rightly) say so.
    s_shDummy.Create(9 * 4 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VMA_MEMORY_USAGE_AUTO_PREFER_HOST, false);
    if (!s_shDummy.IsValid()) { Msg("![VK DDGI] SH placeholder alloc failed"); s_failed = true; return false; }
    if (void* p = s_shDummy.Map()) { memset(p, 0, 9 * 4 * sizeof(float)); s_shDummy.Flush(); s_shDummy.Unmap(); }

    // ...and the same for the prefiltered sky cube (trace binding 7): a neutral grey
    // 1x1x6 plus a trilinear clamp sampler, so the binding is defined from the first
    // dispatch. layout_.z gates the read, so this is never actually sampled.
    {
        VkSamplerCreateInfo sci{};
        sci.sType         = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter     = VK_FILTER_LINEAR; sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode    = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU  = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxAnisotropy = 1.0f; sci.minLod = 0.0f; sci.maxLod = VK_LOD_CLAMP_NONE;
        if (vkCreateSampler(VulkanHW.m_Device, &sci, nullptr, &s_cubeSampler) != VK_SUCCESS) {
            Msg("![VK DDGI] cube sampler create failed"); s_failed = true; return false;
        }
    }
    s_skyFallback = xr_new<CVulkanTexture>();
    s_skyFallback->m_bCubemap = true; s_skyFallback->m_ArrayLayers = 6;
    s_skyFallback->Create(1, 1, VK_FORMAT_R8G8B8A8_UNORM, 1);
    {
        u8 face[24];
        for (u32 i = 0; i < 6; ++i) { face[i*4+0] = 128; face[i*4+1] = 128; face[i*4+2] = 128; face[i*4+3] = 255; }
        s_skyFallback->UploadData(face, sizeof(face));
    }
    if (s_skyFallback->GetView() == VK_NULL_HANDLE) { Msg("![VK DDGI] sky fallback cube failed"); s_failed = true; return false; }

    // Linear + clamp. The one-texel border each probe tile carries is what makes a
    // plain clamp sampler behave like the octahedral wrap, so no address trickery
    // is needed here — and must not be added, or the border stops being the seam.
    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = si.minFilter = VK_FILTER_NEAREST;
    if (vkCreateSampler(VulkanHW.m_Device, &si, nullptr, &s_depthPoint) != VK_SUCCESS) {
        s_failed = true; return false;
    }
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = 0.f;
    if (vkCreateSampler(VulkanHW.m_Device, &si, nullptr, &s_sampler) != VK_SUCCESS) {
        s_failed = true; return false;
    }

    return true;
}

// The pipelines come from the background: a cold driver cache takes seconds over them.
bool Init()
{
    if (s_building.load() || !CreateResources()) return false;
    if (s_relocPipe) return true;       // the job's last one; missing after StopBuilds() dropped the job

    const char* blendDep = s_depFormat == VK_FORMAT_R32G32_SFLOAT ? "ddgi_blend_dep.comp.spv" : "ddgi_blend_dep_fp16.comp.spv";
    PipelineCache::RequestBuild(s_building, [blendDep] {
        const bool queue = s_schedule.Compute("ddgi_schedule.comp.spv", "DDGI.Schedule") &&
                           s_markDemand.Compute("ddgi_mark.comp.spv", "DDGI.Mark");
        s_tracePipe    = VK::CreateComputePipeline("ddgi_trace.comp.spv",     s_tracePipeLayout, "DDGItrace");
        s_blendIrrPipe = VK::CreateComputePipeline("ddgi_blend_irr.comp.spv", s_blendPipeLayout, "DDGIblendIrr");
        s_blendDepPipe = VK::CreateComputePipeline(blendDep,                  s_blendPipeLayout, "DDGIblendDep");
        s_relocPipe    = VK::CreateComputePipeline("ddgi_relocate.comp.spv",  s_relocPipeLayout, "DDGIreloc");
        s_failed = !queue || !s_tracePipe || !s_blendIrrPipe || !s_blendDepPipe || !s_relocPipe;
        Msg(s_failed ? "![VK DDGI] compute pipeline create failed — volume off" : "[VK DDGI] init OK");
    });
    return !s_building.load() && !s_failed;
}

bool Building() { return s_building.load(); }

void Destroy()
{
    if (VulkanHW.m_Device == VK_NULL_HANDLE) return;
    if (s_building.load()) PipelineCache::StopBuilds();
    DestroyAtlases();
    for (auto& c : s_consts) c.Destroy();
    for (auto& b : s_lights) b.Destroy();
    for (auto& b : s_queueStats) b.Destroy();
    for (auto& b : s_relocStats) b.Destroy();
    s_schedule.Destroy();
    s_markDemand.Destroy();
    if (s_depthPoint) vkDestroySampler(VulkanHW.m_Device, s_depthPoint, nullptr);
    s_depthPoint = VK_NULL_HANDLE;
    s_shDummy.Destroy();
    if (s_skyFallback)  { s_skyFallback->Destroy(); xr_delete(s_skyFallback); }
    if (s_cubeSampler)  { vkDestroySampler(VulkanHW.m_Device, s_cubeSampler, nullptr); s_cubeSampler = VK_NULL_HANDLE; }
    if (s_sampler)         { vkDestroySampler(VulkanHW.m_Device, s_sampler, nullptr); s_sampler = VK_NULL_HANDLE; }
    if (s_tracePipe)       { vkDestroyPipeline(VulkanHW.m_Device, s_tracePipe, nullptr); s_tracePipe = VK_NULL_HANDLE; }
    if (s_blendIrrPipe)    { vkDestroyPipeline(VulkanHW.m_Device, s_blendIrrPipe, nullptr); s_blendIrrPipe = VK_NULL_HANDLE; }
    if (s_blendDepPipe)    { vkDestroyPipeline(VulkanHW.m_Device, s_blendDepPipe, nullptr); s_blendDepPipe = VK_NULL_HANDLE; }
    if (s_relocPipe)       { vkDestroyPipeline(VulkanHW.m_Device, s_relocPipe, nullptr); s_relocPipe = VK_NULL_HANDLE; }
    if (s_dbgProbePipe)    { vkDestroyPipeline(VulkanHW.m_Device, s_dbgProbePipe, nullptr); s_dbgProbePipe = VK_NULL_HANDLE; }
    if (s_dbgProbePipeX)   { vkDestroyPipeline(VulkanHW.m_Device, s_dbgProbePipeX, nullptr); s_dbgProbePipeX = VK_NULL_HANDLE; }
    if (s_dbgRayPipe)      { vkDestroyPipeline(VulkanHW.m_Device, s_dbgRayPipe, nullptr); s_dbgRayPipe = VK_NULL_HANDLE; }
    if (s_dbgRayPipeX)     { vkDestroyPipeline(VulkanHW.m_Device, s_dbgRayPipeX, nullptr); s_dbgRayPipeX = VK_NULL_HANDLE; }
    if (s_dbgPipeLayout)   { vkDestroyPipelineLayout(VulkanHW.m_Device, s_dbgPipeLayout, nullptr); s_dbgPipeLayout = VK_NULL_HANDLE; }
    if (s_dbgPool)         { vkDestroyDescriptorPool(VulkanHW.m_Device, s_dbgPool, nullptr); s_dbgPool = VK_NULL_HANDLE; }
    if (s_dbgLayout)       { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_dbgLayout, nullptr); s_dbgLayout = VK_NULL_HANDLE; }
    for (auto& s : s_dbgSets)   s = VK_NULL_HANDLE;
    for (auto& b : s_boundDbg)  b = BoundDbg{};
    s_dbgInited = s_dbgFailed = false;
    if (s_tracePipeLayout) { vkDestroyPipelineLayout(VulkanHW.m_Device, s_tracePipeLayout, nullptr); s_tracePipeLayout = VK_NULL_HANDLE; }
    if (s_blendPipeLayout) { vkDestroyPipelineLayout(VulkanHW.m_Device, s_blendPipeLayout, nullptr); s_blendPipeLayout = VK_NULL_HANDLE; }
    if (s_relocPipeLayout) { vkDestroyPipelineLayout(VulkanHW.m_Device, s_relocPipeLayout, nullptr); s_relocPipeLayout = VK_NULL_HANDLE; }
    if (s_tracePool)       { vkDestroyDescriptorPool(VulkanHW.m_Device, s_tracePool, nullptr); s_tracePool = VK_NULL_HANDLE; }
    if (s_blendPool)       { vkDestroyDescriptorPool(VulkanHW.m_Device, s_blendPool, nullptr); s_blendPool = VK_NULL_HANDLE; }
    if (s_relocPool)       { vkDestroyDescriptorPool(VulkanHW.m_Device, s_relocPool, nullptr); s_relocPool = VK_NULL_HANDLE; }
    if (s_traceLayout)     { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_traceLayout, nullptr); s_traceLayout = VK_NULL_HANDLE; }
    if (s_blendLayout)     { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_blendLayout, nullptr); s_blendLayout = VK_NULL_HANDLE; }
    if (s_relocLayout)     { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_relocLayout, nullptr); s_relocLayout = VK_NULL_HANDLE; }
    for (auto& s : s_traceSets) s = VK_NULL_HANDLE;
    for (auto& s : s_blendSets) s = VK_NULL_HANDLE;
    for (auto& s : s_relocSets) s = VK_NULL_HANDLE;
    for (auto& b : s_boundTrace) b = BoundRT{};
    for (auto& b : s_boundBlend) b = BoundBlend{};
    for (auto& b : s_boundReloc) b = BoundReloc{};
    s_dimXZ = s_dimY = s_rayCount = 0;
    s_inited = false; s_failed = false;
}

// World-space cache. Only the level loader reads collision triangles. No
// camera, frustum or probe window is involved in building the index.
void BuildLevelOpenings()
{
    s_levelWords.clear();
    s_uploadOpenings = true;
    if (!g_pGameLevel) return;
    auto* model = g_pGameLevel->ObjectSpace.GetStaticModel();
    if (!model || !model->get_tris() || !model->get_verts()) return;
    CTimer timer;
    timer.Start();
    const auto* vertices = model->get_verts();
    const auto* triangles = model->get_tris();
    CDB::COLLIDER query;
    auto blocked = [&](const Fvector& p, const Fvector& n) {
        Fvector from;
        from.mad(p, n, -0.55f);
        query.r_clear();
        query.ray_query(CDB::OPT_ONLYFIRST, model, from, n, 1.1f);
        return query.r_count() != 0;
    };

    // For a vertical wall edge, out points away from the triangle along
    // the wall. Two facing edges at matching heights can bound an aperture.
    struct Edge { Fvector mid, out; float height; };
    std::unordered_multimap<u64, Edge> edges;
    const auto key = [](int x, int z) { return (u64(u32(x)) << 32) | u32(z); };
    xr_vector<Opening> openings;
    std::unordered_multimap<u64, u32> seen;
    for (size_t i = 0; i < model->get_tris_count(); ++i) {
        const auto& t = triangles[i];
        for (int k = 0; k < 3; ++k) {
            const auto& a = vertices[t.verts[k]];
            const auto& b = vertices[t.verts[(k+1)%3]];
            const float h = std::abs(a.y-b.y);
            if (h < 0.78f || h > 3.4f || std::abs(a.x-b.x) + std::abs(a.z-b.z) > 0.04f) continue;
            Edge e;
            e.mid.add(a,b).mul(0.5f);
            e.height = h;
            e.out.sub(e.mid, vertices[t.verts[(k+2)%3]]);
            e.out.y = 0.f;
            if (e.out.square_magnitude() < 0.0025f) continue;
            e.out.normalize_safe();
            const int x = int(std::floor(e.mid.x/3.f)), z = int(std::floor(e.mid.z/3.f));
            edges.emplace(key(x,z),e);
        }
    }
    // Match only after all edges have been indexed. Otherwise the first
    // plausible pair can span a pier between two different windows.
    // Equivalent keys are contiguous. The map stays immutable during pairing.
    decltype(edges.equal_range(u64{})) neighbours[9];
    bool haveCell = false;
    u64 cell = 0;
    for (const auto& item : edges) {
        const auto& e = item.second;
        const float h = e.height;
        if (!haveCell || cell != item.first) {
            cell = item.first;
            haveCell = true;
            const int x = int(std::floor(e.mid.x/3.f)), z = int(std::floor(e.mid.z/3.f));
            int n = 0;
            for (int dx=-1; dx<=1; ++dx) for (int dz=-1; dz<=1; ++dz)
                neighbours[n++] = edges.equal_range(key(x+dx,z+dz));
        }
        Edge other{};
        float width = 3.f;
        for (const auto& range : neighbours) {
            for (auto it=range.first; it!=range.second; ++it) {
                const auto& f = it->second;
                if (std::abs(e.mid.y-f.mid.y) > 0.12f || std::abs(h-f.height) > 0.2f ||
                    e.out.dotproduct(f.out) > -0.99f) continue;
                Fvector d;
                d.sub(f.mid,e.mid);
                float w = d.dotproduct(e.out);
                if (w < 0.48f || w >= width || std::abs(d.x*e.out.z - d.z*e.out.x) > 0.06f) continue;
                other = f;
                width = w;
            }
        }
        if (width >= 3.f) continue;
        Fvector center, normal;
        center.add(e.mid,other.mid).mul(0.5f);
        normal.set(e.out.z,0.f,-e.out.x);
        // Merge trim, duplicate triangles and both faces of a thin wall.
        const int cx = int(std::floor(center.x)), cz = int(std::floor(center.z));
        bool duplicate = false;
        for (int dx=-1; dx<=1; ++dx) for (int dz=-1; dz<=1; ++dz) {
            auto range = seen.equal_range(key(cx+dx,cz+dz));
            for (auto it=range.first; it!=range.second; ++it) {
                const auto& p = openings[it->second];
                if (std::abs(p.normal.dotproduct(normal)) > 0.97f &&
                    p.center.distance_to_sqr(center) < 0.55f*0.55f) duplicate = true;
            }
        }
        if (duplicate) continue;
        // Require material just outside both jambs and clearance on
        // several paths. An isolated central mullion must not seal a window.
        Fvector p;
        p.mad(center,e.out,width*0.5f + 0.09f);
        if (!blocked(p,normal)) continue;
        p.mad(center,e.out,-width*0.5f - 0.09f);
        if (!blocked(p,normal)) continue;
        int clear = 0;
        for (int u : {-1,1}) for (int v : {-1,0,1}) {
            p.mad(center,e.out,width*0.23f*u);
            p.y += 0.23f*h*v;
            if (!blocked(p,normal)) ++clear;
        }
        if (clear < 4) continue;
        seen.emplace(key(cx,cz),u32(openings.size()));
        // The scheduler only distinguishes <2 from reliable openings.
        // Tag measured heights above the old 4..6 clear-sample counts.
        openings.push_back({center,width,normal,8.f + 0.5f * (h + other.height)});
    }

    // Each opening is inserted in every 8 m XZ cell touched by its influence.
    // Hash collisions only add candidates; the shader checks actual distance.
    if (!openings.empty()) {
        xr_vector<xr_vector<u32>> bins(4096);
        for (u32 i=0; i<openings.size(); ++i) {
            const auto& p = openings[i].center;
            const int x = int(std::floor(p.x/8.f)), z = int(std::floor(p.z/8.f));
            for (int dx=-1; dx<=1; ++dx) for (int dz=-1; dz<=1; ++dz)
                bins[(u32(x+dx)*73856093u ^ u32(z+dz)*19349663u) & 4095u].push_back(i);
        }
        s_levelWords.resize(4097);
        const u32 start = 4097u + u32(openings.size()) * 9u;
        for (u32 i=0; i<4096; ++i) {
            s_levelWords[i] = u32(s_levelWords.size());
            for (u32 id : bins[i]) s_levelWords.push_back(start + 8u*id);
        }
        s_levelWords[4096] = start;
        s_levelWords.resize(start + 8u*openings.size());
        memcpy(s_levelWords.data()+start,openings.data(),sizeof(Opening)*openings.size());
    }
    Msg("[VK DDGI] level openings=%u edges=%u table=%u KB build=%u ms",
        u32(openings.size()),u32(edges.size()),u32(s_levelWords.size()/256),u32(timer.GetElapsed_ms_total()));
}

void OnLevelUnload()
{
    s_levelWords.clear();
    s_uploadOpenings = false;
    s_markFrame = ~0ull;
    s_markMode = 0;
    s_needClear = true;
    for (auto& h : s_haveBase) h = false;
    s_lastCamValid = s_away = false;
    s_unmeasured = 0;
}

// ⭐ONE KNOB IS ENOUGH. r_ddgi_light is the CONSUMER and r_ddgi the PRODUCER, and
// leaving that split visible is a trap this renderer has already walked into once
// (the RTWanted note in vk_rt_scene.cpp): turning up the consumer alone found no
// field, changed nothing, and read as a broken feature rather than as a knob whose
// partner was off. So asking for the field in the lighting IS asking for the volume.
// r_ddgi stays as the way to run the volume WITHOUT it lighting anything, which is
// what the r_rtgi_debug 5/6 previews want.
// ⭐r_gather raises the volume too, and that is not a convenience: the final
// gather READS this field as its radiance cache — every hit its rays make resolves
// to ddgiSampleIrradiance. Asking for the gather with the volume off would trace a
// million rays into a black field, which looks exactly like a broken shader; the
// same producer/consumer trap the r_ddgi / r_ddgi_light split already cost a
// session to, so it is closed here on the way in rather than diagnosed later.
// ...and the world radiance cache for the same reason from the other side: its
// cells take their multi-bounce term out of THIS field, and its shade pass reads
// the sun and the sky out of THIS module's constants. r_wrc alone therefore has
// to raise the volume, or it would fill a cache from an empty one.
static bool Wanted() { return ps_r_ddgi != 0 || ps_r_ddgi_light > 0.f || VK::GatherPass::Wanted()
                          || VK::WRC::Wanted(); }

bool Enabled()
{
    return Wanted() && s_inited && !s_building.load() && !s_failed && s_probeCount != 0 && RTScene::Ready();
}

VkBuffer    ReferenceLights() { return s_lights[s_slot].GetHandle(); }
VkBuffer    OpeningBuffer()  { return !s_uploadOpenings && !s_levelWords.empty() ? s_work.GetHandle() : VK_NULL_HANDLE; }
VkBuffer    ConstsBuffer()   { return s_consts[s_slot].GetHandle(); }
VkImageView IrradianceView() { return s_irrView; }
VkImageView DistanceView()   { return s_depView; }
VkSampler   GetSampler()     { return s_sampler; }
float       IndoorBoost()    { return s_indoorBoostNow; }
u32         Generation()     { return s_gen; }
// Probes across ALL cascades — the length of the atlas's flat run, and therefore
// the size of anything indexed by ddgiGlobalProbe(). 0 before the atlases exist.
u32         ProbeCount()     { return s_probeCount; }

namespace {

// Built on first use, like every other debug path here: a view nobody switched on
// should not cost two pipelines at startup.
bool EnsureDebugPipes()
{
    if (s_dbgInited) return !s_dbgFailed;
    s_dbgInited = true;

    // 0 consts, 1 irradiance atlas (the dots read their colour AND the relocation
    // strip out of it), 2 distance atlas (declared by DDGI_SAMPLE, unread here),
    // 3 the ray buffer. All in the VERTEX stage — these shaders compute geometry.
    if (!VK::MakeDescriptorSets({ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                                kFramesInFlight, s_dbgLayout, s_dbgPool, s_dbgSets,
                                VK_SHADER_STAGE_VERTEX_BIT, "DDGIdbg")) {
        s_dbgFailed = true; return false;
    }
    s_dbgPipeLayout = VK::MakePipelineLayout({ s_dbgLayout }, sizeof(DbgPush),
                                             VK_SHADER_STAGE_VERTEX_BIT);
    if (!s_dbgPipeLayout) { s_dbgFailed = true; return false; }

    VkShaderModule pv = g_ShaderManager->Load("ddgi_probe_debug.vert.spv");
    VkShaderModule pf = g_ShaderManager->Load("ddgi_probe_debug.frag.spv");
    VkShaderModule rv = g_ShaderManager->Load("ddgi_ray_debug.vert.spv");
    VkShaderModule rf = g_ShaderManager->Load("ddgi_ray_debug.frag.spv");
    if (!pv || !pf || !rv || !rf) {
        Msg("![VK DDGI] debug view shaders failed to load — r_ddgi_show_* disabled");
        s_dbgFailed = true; return false;
    }

    // Depth TESTED but not written: the views sit on top of the world without
    // disturbing anything that reads depth later.
    s_dbgProbePipe = VK::GfxPipelineBuilder(s_dbgPipeLayout).Vert(pv).Frag(pf)
        .Topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST).Depth(true, false)
        .Color(VK::SceneColor::Format()).DepthTarget(Swapchain.m_DepthFormat)
        .Build("DDGI probe dots");
    s_dbgRayPipe = VK::GfxPipelineBuilder(s_dbgPipeLayout).Vert(rv).Frag(rf)
        .Topology(VK_PRIMITIVE_TOPOLOGY_LINE_LIST).Depth(true, false)
        .Color(VK::SceneColor::Format()).DepthTarget(Swapchain.m_DepthFormat)
        .Build("DDGI ray lines");
    // ⭐THE X-RAY TWINS ARE THE POINT, not a convenience. The probe this feature
    // exists for is the one sealed inside a wall, and a depth test hides exactly
    // that one. No depth attachment at all, so nothing can reject a fragment.
    s_dbgProbePipeX = VK::GfxPipelineBuilder(s_dbgPipeLayout).Vert(pv).Frag(pf)
        .Topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST).Depth(false, false)
        .Color(VK::SceneColor::Format())
        .Build("DDGI probe dots (x-ray)");
    s_dbgRayPipeX = VK::GfxPipelineBuilder(s_dbgPipeLayout).Vert(rv).Frag(rf)
        .Topology(VK_PRIMITIVE_TOPOLOGY_LINE_LIST).Depth(false, false)
        .Color(VK::SceneColor::Format())
        .Build("DDGI ray lines (x-ray)");

    if (!s_dbgProbePipe || !s_dbgRayPipe || !s_dbgProbePipeX || !s_dbgRayPipeX) {
        Msg("![VK DDGI] debug view pipeline create failed — r_ddgi_show_* disabled");
        s_dbgFailed = true; return false;
    }
    Msg("[VK DDGI] debug views ready: r_ddgi_show_probes 1/2, r_ddgi_show_rays 1/2 "
        "(r_ddgi_show_xray 1 to see the ones inside walls)");
    return true;
}

}   // anon namespace

void DrawDebug(VK::FrameContext& ctx)
{
    if (ps_r_ddgi_show_probes <= 0 && ps_r_ddgi_show_rays <= 0) return;
    if (!Enabled() || s_probeCount == 0) return;
    if (!EnsureDebugPipes()) return;

    const VkBuffer constsBuf = s_consts[s_slot].GetHandle();
    const VkBuffer raysBuf   = s_rays.GetHandle();
    if (!constsBuf || !raysBuf || !s_irrView || !s_depView) return;

    BoundDbg want{ constsBuf, raysBuf, s_irrView, s_depView };
    if (memcmp(&s_boundDbg[s_slot], &want, sizeof(want)) != 0) {
        const VkDescriptorBufferInfo cb{ constsBuf, 0, sizeof(Consts) };
        const VkDescriptorBufferInfo rb{ raysBuf, 0, VK_WHOLE_SIZE };
        // The atlases live permanently in GENERAL (storage write + sampled read).
        const VkDescriptorImageInfo ii{ s_sampler, s_irrView, VK_IMAGE_LAYOUT_GENERAL };
        const VkDescriptorImageInfo di{ s_sampler, s_depView, VK_IMAGE_LAYOUT_GENERAL };
        VkWriteDescriptorSet w[4]{};
        for (u32 i = 0; i < 4; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = s_dbgSets[s_slot]; w[i].dstBinding = i; w[i].descriptorCount = 1;
        }
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;         w[0].pBufferInfo = &cb;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[1].pImageInfo  = &ii;
        w[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[2].pImageInfo  = &di;
        w[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;         w[3].pBufferInfo = &rb;
        vkUpdateDescriptorSets(VulkanHW.m_Device, 4, w, 0, nullptr);
        s_boundDbg[s_slot] = want;
    }

    const int zone = VK::Prof::ZoneBegin(ctx.cmd, "DDGIdbg");
    const bool xray = ps_r_ddgi_show_xray != 0;

    DbgPush push{};
    push.viewProj = ctx.viewProj ? *ctx.viewProj : Fidentity;
    const Fvector& cam = RV().vCameraPosition;
    push.cam[0] = cam.x; push.cam[1] = cam.y; push.cam[2] = cam.z;
    push.cam[3] = _max(1.f, ps_r_ddgi_show_dist);
    push.opts[1] = _max(0.001f, ps_r_ddgi_show_size);
    push.opts[2] = _max(0.f, ps_r_ddgi_show_rays_scale);
    push.opts[3] = _max(0.5f, ps_r_ddgi_show_rays_dist);

    // X-ray draws with no depth attachment, so it needs its own rendering scope.
    if (xray) RenderingBuilder(ctx.extent).Color(ctx.colorView).BeginFlipped(ctx.cmd);
    else      VK::BeginOverlayRendering(ctx.cmd, ctx, VK_ATTACHMENT_STORE_OP_NONE);

    vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_dbgPipeLayout, 0, 1,
                            &s_dbgSets[s_slot], 0, nullptr);

    // Rays first, dots on top: the dot marks the origin of its own bundle, and a
    // bundle drawn over its probe hides the state colour that explains it.
    if (ps_r_ddgi_show_rays > 0) {
        push.opts[0] = float(ps_r_ddgi_show_rays);
        vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, xray ? s_dbgRayPipeX : s_dbgRayPipe);
        vkCmdPushConstants(ctx.cmd, s_dbgPipeLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
        // One cascade's worth — that is all the ray buffer ever holds.
        vkCmdDraw(ctx.cmd, s_perCascade * s_rayStride * 2u, 1, 0, 0);
    }
    if (ps_r_ddgi_show_probes > 0) {
        push.opts[0] = float(ps_r_ddgi_show_probes);
        vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, xray ? s_dbgProbePipeX : s_dbgProbePipe);
        vkCmdPushConstants(ctx.cmd, s_dbgPipeLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
        vkCmdDraw(ctx.cmd, s_probeCount * 6u, 1, 0, 0);   // every cascade
    }

    vkCmdEndRendering(ctx.cmd);
    VK::Prof::ZoneEnd(ctx.cmd, zone);
}

// Estimate openings using static collision geometry. This is an importance
// proposal only. The actual visibility test is still the full RT scene.
static void FindOpenings(SurfaceSample& sample, CDB::MODEL* model)
{
    const auto& view = RV();
    const auto& eye = view.vCameraPosition;
    constexpr int columns = 41;
    constexpr float range = 12.f;
    struct Hit { Fvector point{}, normal{}; bool wall = false; };
    CDB::COLLIDER query;
    int count = 0;
    for (int row : {0, 1, -1, 2, -2, 3, -3, 4, -4}) {
        Hit hits[columns]{};
        for (int x = 0; x < columns; ++x) {
            Fvector dir = view.vCameraDirection;
            dir.mad(view.vCameraRight, (x - columns/2) * 0.048f);
            dir.mad(view.vCameraTop, row * 0.115f);
            dir.normalize_safe();
            query.r_clear();
            query.ray_query(CDB::OPT_ONLYNEAREST, model, eye, dir, range);
            auto& h = hits[x];
            h.point.mad(eye, dir, range);
            if (!query.r_count()) continue;
            const auto& hit = *query.r_begin();
            h.point.mad(eye, dir, hit.range);
            Fvector a, b;
            a.sub(hit.verts[1], hit.verts[0]);
            b.sub(hit.verts[2], hit.verts[0]);
            h.normal.crossproduct(a, b);
            h.normal.normalize_safe();
            if (h.normal.dotproduct(dir) > 0.f) h.normal.mul(-1.f);
            h.wall = hit.range > 0.35f && hit.range < 9.f &&
                std::abs(h.normal.y) < 0.25f && h.normal.dotproduct(dir) < -0.35f;
        }
        for (int x = 0; x + 2 < columns; ++x) {
            const auto& left = hits[x];
            if (!left.wall) continue;
            // Require a run of rays reaching behind the plane, then a
            // matching jamb. A single depth edge can just be a corner.
            const float plane = left.normal.dotproduct(left.point);
            // An oblique view can hit the reveal or trim between the wall
            // and the actual gap. Look past those samples on either side.
            const auto behind = [&](int j) {
                return plane - left.normal.dotproduct(hits[j].point) > 0.45f;
            };
            int first = x+1;
            while (first < columns && first-x <= 4 && !behind(first)) ++first;
            if (first >= columns || first-x > 4) continue;
            int end = first+1;
            while (end < columns && behind(end)) ++end;
            int right = end;
            while (right < columns && right-end <= 4) {
                const auto& h = hits[right];
                if (h.wall && left.normal.dotproduct(h.normal) > 0.94f &&
                    std::abs(plane - left.normal.dotproduct(h.point)) < 0.22f) break;
                ++right;
            }
            if (right >= columns || right-end > 4) continue;
            // Intersect the angular boundaries of the clear run with the
            // wall, so a thick jamb cannot pull the target into solid wood.
            const auto project = [&](float col) {
                Fvector d = view.vCameraDirection;
                d.mad(view.vCameraRight, (col - columns/2) * 0.048f);
                d.mad(view.vCameraTop, row * 0.115f);
                Fvector p;
                p.mad(eye, d, (plane - left.normal.dotproduct(eye)) /
                    _min(-0.01f, left.normal.dotproduct(d)));
                return p;
            };
            const auto a = project(first - 0.5f), b = project(end - 0.5f);
            const float width = a.distance_to(b);
            if (width < 0.26f || width > 3.6f) continue;
            Fvector center;
            center.add(a, b).mul(0.5f);
            x = end - 1;
            int i = 0;
            for (; i < count; ++i) {
                const auto& p = sample.openings.slots[i];
                Fvector delta;
                delta.sub(center, p.center);
                if (p.normal.dotproduct(left.normal) < 0.96f ||
                    std::abs(delta.dotproduct(p.normal)) > 0.16f) continue;
                delta.y = 0.f;
                if (delta.magnitude() < 0.45f * (p.width + width)) break;
            }
            if (i == 4) continue;
            auto& p = sample.openings.slots[i];
            if (i == count) {
                ++count;
                p = {center, width, left.normal, 1.f};
            } else {
                ++p.samples;
                p.center.lerp(p.center, center, 1.f / p.samples);
                p.width += (width - p.width) / p.samples;
            }
        }
    }
}

// Static geometry is accessed only in PREPARE. The recorder consumes the
// matching frame slot; no depth readback and no live CDB queries on workers.
void ExtractSurface()
{
    auto& sample = s_surface.cur();
    sample.frame = RV().frameIndex;
    sample.valid = false;
    const bool patch = ps_r_ddgi_adaptive == 3 && ps_r_ddgi_cascades <= 4;
    const bool portals = ps_r_ddgi_guiding == 2 && ps_r_ddgi_sched >= 2;
    if (!portals) sample.model = nullptr;
    if ((!patch && !portals) || !Wanted() || !g_pGameLevel) {
        sample.model = nullptr;
        return;
    }
    auto* model = g_pGameLevel->ObjectSpace.GetStaticModel();
    if (!model) { sample.model = nullptr; return; }
    if (portals && (sample.model != model || sample.frame - sample.sampled >= 30u ||
        sample.eye.distance_to_sqr(RV().vCameraPosition) > 0.01f ||
        sample.direction.distance_to_sqr(RV().vCameraDirection) > 0.0004f ||
        sample.up.distance_to_sqr(RV().vCameraTop) > 0.0004f)) {
        sample.eye = RV().vCameraPosition;
        sample.direction = RV().vCameraDirection;
        sample.up = RV().vCameraTop;
        sample.model = model;
        sample.sampled = sample.frame;
        sample.openings = {};
        FindOpenings(sample, model);
    }
    if (!patch) return;

    // A nearby upright face next to a depth break is a good window/door jamb
    // candidate. Prefer the near side of the break, never the distant exterior.
    constexpr int cols = 9, rows = 3;
    const float reach = _min(8.f, ps_r_ddgi_spacing * float(ps_r_ddgi_dim_xz) * 0.35f);
    struct Hit { Fvector dir; float depth; bool upright; };
    Hit hits[rows][cols]{};
    CDB::COLLIDER query;
    const Fvector& eye = RV().vCameraPosition;
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            auto& h = hits[y][x];
            h.dir.set(RV().vCameraDirection);
            h.dir.mad(RV().vCameraRight, (x - 4) * 0.21f);
            h.dir.mad(RV().vCameraTop, (y - 1) * 0.24f);
            h.dir.normalize_safe();
            h.depth = reach + 1.f;
            query.r_clear();
            query.ray_query(CDB::OPT_ONLYNEAREST, model, eye, h.dir, reach);
            if (!query.r_count()) continue;
            const auto& hit = *query.r_begin();
            h.depth = hit.range;
            Fvector a, b, normal;
            a.sub(hit.verts[1], hit.verts[0]);
            b.sub(hit.verts[2], hit.verts[0]);
            normal.crossproduct(a, b);
            const float len2 = normal.square_magnitude();
            h.upright = len2 > 1e-10f && normal.y * normal.y < 0.16f * len2;
        }
    }
    float best = -1e6f;
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const auto& h = hits[y][x];
            if (!h.upright || h.depth < 0.25f) continue;
            const float gap = _max(0.8f, 0.35f * h.depth);
            const bool edge = (x && hits[y][x-1].depth > h.depth + gap) ||
                (x+1 < cols && hits[y][x+1].depth > h.depth + gap) ||
                (y && hits[y-1][x].depth > h.depth + gap) ||
                (y+1 < rows && hits[y+1][x].depth > h.depth + gap);
            float score = (edge ? 2.f : 0.f) - h.depth * 0.22f -
                          float(abs(x-4)) * 0.24f - float(abs(y-1)) * 0.18f;
            if (score <= best) continue;
            best = score;
            sample.valid = true;
            sample.edge = edge;
            sample.point.mad(eye, h.dir, h.depth - 0.20f);
        }
    }
}

// World runs after Update. Consume only a consecutive frame's feedback.
bool NeedsMark()
{
    return s_markMode >= 2 && s_frame == RV().frameIndex && s_markFrame != s_frame;
}

VkDescriptorSetLayout SharedMarkLayout()
{
    return NeedsMark() && s_markMode == 3 ? s_schedule.setLayout : VK_NULL_HANDLE;
}

static void BeforeTransfer(VkCommandBuffer cmd)
{
    VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
        VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
}

static void AfterTransfer(VkCommandBuffer cmd)
{
    VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

VkDescriptorSet BeginMark(VkCommandBuffer cmd)
{
    BeforeTransfer(cmd);
    vkCmdFillBuffer(cmd, s_work.GetHandle(), kArgsBytes + sizeof(u32) * s_perCascade,
                    sizeof(u32) * ((s_probeCount + 31) / 32), 0);
    AfterTransfer(cmd);
    s_markFrame = s_frame;
    return s_workSets[s_slot];
}

void MarkDepth(VkCommandBuffer cmd, VkImageView depth, VkExtent2D size, const Fmatrix& viewProj)
{
    if (!NeedsMark() || !depth || !size.width || !size.height) return;
    const int zone = VK::Prof::ZoneBegin(cmd, "World/DDGImark");
    BeginMark(cmd);
    VK::DescriptorWriter(s_demandSets[s_slot])
        .UniformBuffer(0, s_consts[s_slot].GetHandle()).StorageBuffer(1, s_work.GetHandle())
        .ImageSampler(2, depth, s_depthPoint).Flush();
    Fmatrix inv;
    inv.invert_44(viewProj);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_markDemand.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_markDemand.layout, 0, 1,
                            &s_demandSets[s_slot], 0, nullptr);
    vkCmdPushConstants(cmd, s_markDemand.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(inv), &inv);
    vkCmdDispatch(cmd, (size.width + 31) / 32, (size.height + 31) / 32, 1);
    VK::Prof::ZoneEnd(cmd, zone);
}

bool TracksGeometry() { return s_paged && Wanted(); }

void GeometryChanged(const Fvector& center, float radius)
{
    if (TracksGeometry())
        for (auto& pool : s_bricks)
            pool.invalidate(center.x, center.y, center.z, radius);
}

namespace {
struct ProbeFrame
{
    float scale, spacing0;
    u32 detailCount;
    bool relocOn;
    bool compact;
    int budget;
    bool shLive, cubeLive, sampleQueue;
    VkDescriptorSet texSet;
    VkBuffer constsBuf;
};
}

static const Fvector& PlaceProbeCascades(float spacing0, u32 indoor, u32 detailCount)
{
    const int paged = s_cascades > detailCount + 1 &&
        !(s_dimXZ % 4) && !(s_dimY % 4) && s_perCascade <= BrickPool::capacity * 64 ? ps_r_ddgi_virtual : 0;
    if (paged != s_paged) {
        s_paged = paged;
        s_needClear = true;
    }
    if (s_needClear) {
        for (auto& pool : s_bricks) pool = {};
        s_lightEvents = {};
        s_trackLights = false;
        if (ps_r_ddgi_virtual)
            Msg("[VK DDGI] virtual %s: c=%u blocks=%u grid=%ux%ux%u",
                paged == 2 ? "multi" : paged ? "on" : "unsupported", detailCount, s_perCascade / 64, s_dimXZ, s_dimY, s_dimXZ);
        s_indoor = {};
        s_local = {};
        s_hold = 0.f;
        s_parentReady = false;
        s_updateTick = 0;
        for (auto& h : s_haveBase) h = false;
        if (s_unmeasured) s_unmeasured = (1u << s_cascades) - 1u;   // the number of levels may have changed
    }
    if (s_extraLevel) {
        const float roof = VK::Tonemap_EnclosureSample();
        const auto& hit = s_surface.cur();
        const bool found = s_localLevel && hit.frame == s_frame && hit.valid;
        if (s_localLevel) {
            // Keep the world anchor through small view changes. Large changes
            // have to persist before a new patch can displace a converged one.
            if (found) {
                if (!s_local.active()) {
                    s_anchor = hit.point;
                    s_candidate = hit.point;
                    s_hold = 0.f;
                } else if (hit.point.distance_to_sqr(s_anchor) > spacing0 * spacing0 * 9.f) {
                    if (hit.point.distance_to_sqr(s_candidate) > spacing0 * spacing0 * 4.f) {
                        s_candidate = hit.point;
                        s_hold = 0.f;
                    }
                    s_hold += _min(0.1f, RV().fTimeDeltaReal);
                    if (s_hold >= 0.18f) {
                        s_anchor = s_candidate;
                        s_hold = 0.f;
                    }
                } else s_hold = 0.f;
            } else s_hold = 0.f;
            const bool was = s_local.requested;
            s_local.advance(false, found ? 1.f : 0.f, RV().fTimeDeltaReal);
            if (!s_local.measured) s_haveBase[0] = false;
            if (was != s_local.requested && ps_r_ddgi_sched_stats)
                Msg("[VK DDGI] surface %s: edge=%d anchor=(%.2f %.2f %.2f) step=%.2f m",
                    s_local.requested ? "enter" : "leave", int(found && hit.edge),
                    s_anchor.x, s_anchor.y, s_anchor.z, spacing0);
        }
        const bool wasRequested = s_indoor.requested;
        s_indoor.advance(ps_r_ddgi_adaptive == 2 || s_local.active(), roof, RV().fTimeDeltaReal);
        if (!s_indoor.measured) s_haveBase[indoor] = false;
        if (wasRequested != s_indoor.requested && ps_r_ddgi_sched_stats)
            Msg("[VK DDGI] indoor detail %s: roof=%.2f spacing=%.2f m",
                s_indoor.requested ? "enter" : "leave", roof, spacing0 * float(1u << indoor));
    }

    // ---- which cascade updates this frame ---------------------------------
    // ONE per frame, round-robin. Tracing and blending every probe every frame is
    // what made this volume cost 0.65 ms where idTech 8 spends 0.08 for six
    // cascades; the fix there and here is the same — amortise.
    //
    // Ordinary levels (excluding detail): in near-first mode the nearest level
    // gets every other ordinary turn, the rest round-robin over the
    // turns between. The nearest level covers the player and most of what they
    // see; it also scrolls most often. With 4 cascades: 0 every 2 frames (was 4),
    // 1..3 every 6 (was 4). Two cascades or fewer: plain round-robin either way.
    {
        const u32 offset = detailCount;
        const u32 count = s_cascades - offset;
        // One in four visits for the patch; the other three keep the original
        // indoor/ordinary schedule. Never expose a child before its parent.
        s_unmeasured &= ~((1u << offset) - 1u);   // the detail levels follow their own surface
        if (s_away) {
            s_cascThisFrame = _min(s_cascThisFrame, s_cascades - 1u);
        } else if (s_unmeasured) {
            // Widest first: a level takes its bounce from the one around it.
            s_cascThisFrame = s_cascades - 1u;
            while (!(s_unmeasured >> s_cascThisFrame & 1u)) --s_cascThisFrame;
        } else if (s_localLevel && s_local.takeTurn(3, false, s_indoor.measured && s_indoor.weight >= 1.f)) {
            s_cascThisFrame = 0;
        } else if (s_extraLevel && s_indoor.takeTurn(count, ps_r_ddgi_sched != 0, s_parentReady)) {
            s_cascThisFrame = indoor;
        } else {
            const u64 t = s_updateTick++;
            const u32 level = ps_r_ddgi_sched != 0 && count > 2
                ? ((t & 1u) ? u32(1u + (t >> 1) % (count - 1)) : 0u)
                : u32(t % count);
            s_cascThisFrame = offset + level;
        }
    }

    // ---- window placement -------------------------------------------------
    // Snapped to whole cells in ABSOLUTE world grid coordinates: the volume must
    // move in lattice steps, or every probe would slide continuously and its
    // history would describe a place it is no longer at.
    //
    // ⚠ ONLY the cascade being updated moves. A cascade's base describes where its
    // ATLAS CONTENT is, not where the camera is; moving it on a frame that does not
    // re-measure it would re-point every one of its slots at a neighbour's position
    // — precisely the smear the toroidal addressing exists to prevent, just spread
    // over several frames instead of happening all at once.
    const Fvector& cam = RV().vCameraPosition;
    if (!s_away) {
        const u32   k  = s_cascThisFrame;
        const float sp = spacing0 * float(1u << k);
        s32 base[3];
        const float camera[3] = { cam.x, cam.y, cam.z };
        const float target[3] = { s_anchor.x, s_anchor.y, s_anchor.z };
        for (int axis = 0; axis < 3; ++axis) {
            const s32 dim = s32(axis == 1 ? s_dimY : s_dimXZ);
            float pos = camera[axis];
            if (s_localLevel && s_local.active() && k <= indoor) {
                // Centre the patch on the wall. Move its parent only partway so
                // the viewer remains covered. Clamp to the parent's real lattice.
                pos = k == 0 ? target[axis] : (pos + target[axis]) * 0.5f;
            }
            base[axis] = s32(std::floor(pos / sp)) - dim / 2;
            if (s_localLevel && k <= indoor && s_haveBase[k+1]) {
                const s32 parent = 2 * s_base[k+1][axis];
                const s32 margin = _min(2, (dim - 1) / 2);
                base[axis] = _max(parent + margin, _min(parent + dim - 1 - margin, base[axis]));
            }
        }
        if (!s_haveBase[k]) {
            // First update (or after a wipe): declare the whole window new so every
            // probe takes its measurement whole instead of blending into garbage.
            s_prevBase[k][0] = base[0] + s32(s_dimXZ) * 4;
            s_prevBase[k][1] = base[1] + s32(s_dimY)  * 4;
            s_prevBase[k][2] = base[2] + s32(s_dimXZ) * 4;
            s_haveBase[k] = true;
        } else {
            for (u32 i = 0; i < 3; ++i) s_prevBase[k][i] = s_base[k][i];
        }
        for (u32 i = 0; i < 3; ++i) s_base[k][i] = base[i];
    }
    // A cascade that has not been measured yet holds nothing but the clear value.
    // Park its window absurdly far away so the sampler's in-window test fails for
    // every real world position and it contributes nothing — a plausible-looking
    // base (0,0,0 say) is a REAL place near the world origin, and would let those
    // probes be read as if they meant something.
    constexpr s32 kNoWindow = 1 << 24;
    for (u32 k = 0; k < s_cascades; ++k)
        if (!s_haveBase[k])
            for (u32 i = 0; i < 3; ++i) { s_base[k][i] = kNoWindow; s_prevBase[k][i] = kNoWindow; }
    return cam;
}

static void UpdateProbeLights(Consts& c, ProbeFrame& frame, const Fvector& cam, u32 indoor,
    const Fvector3& sunC, const Fvector3& skyC)
{
    // Compare exactly the prefix used for shading, before place() consumes
    // pending changes. A zero cap must still retire last frame's lights.
    const u32 wantLights = u32(_max(0, _min(int(kMaxRtLights), ps_r_ddgi_lights)));
    const auto* frameLights = wantLights ? &Lights::CollectFrame(cam) : nullptr;
    const u32 lightCount = frameLights ? _min(frameLights->count, wantLights) : 0;
    const bool invalidate = s_paged && ps_r_ddgi_events;
    const bool track = invalidate || ps_r_ddgi_dark_stability;
    // Count visits separately: the scheduler interleaves levels and can pause one.
    constexpr u32 settleVisits = 96;
    // Enough to drop the old light; the shader then averages the new one.
    constexpr u32 stepVisits = 8;
    struct Window {
        u32 remaining[kMaxCascades]{};
        void open(u32 visits) { for (auto& n : remaining) n = visits; }
        bool visit(u32 level) {
            if (!remaining[level]) return false;
            --remaining[level];
            return true;
        }
    };
    // An emitter entering or leaving the list opens a fast-blend window in its
    // sphere, every time: a torch switched off inside the window of its own
    // switch-on needs a full window too. Motion alone never opens one.
    static float stepSphere[4]{};
    static Window stepUntil;
    const bool reset = track != s_trackLights || s_needClear;
    if (reset) {
        stepUntil = {};
        s_trackLights = track;
        s_lightEvents = {};
        for (auto& pool : s_bricks)
            for (auto& reason : pool.pending) reason &= 1;
    }
    if (track) {
        float nearest = FLT_MAX;
        s_lightEvents.update(frameLights, lightCount, [&](const Lights::GpuLight& light, bool edge) {
            if (invalidate)
                for (auto& pool : s_bricks)
                    pool.invalidateLight(light.pos, light.color, light.dir);
            if (!edge || reset || !ps_r_ddgi_dark_stability) return;
            const float* p = light.pos;
            const float x = p[0]-cam.x, y = p[1]-cam.y, z = p[2]-cam.z;
            const float d2 = x*x + y*y + z*z;
            if (d2 >= p[3]*p[3] || d2 >= nearest) return;
            nearest = d2;
            memcpy(stepSphere, p, sizeof(stepSphere));
            stepUntil.open(stepVisits);
        });
        if (stepUntil.visit(s_cascThisFrame) && ps_r_ddgi_dark_stability)
            memcpy(c.lightStep, stepSphere, sizeof(stepSphere));
    }
    // The outer dense cascade is the fallback for holes and volume fade.
    // Only move a pool on its own trace turn, just like a dense window. A page is new only once:
    // moved without being traced, it would pass the old place's light for its own.
    const u32 endPaged = s_paged == 2 ? s_cascades - 1 : frame.detailCount + (s_paged == 1);
    for (u32 k = frame.detailCount; k < endPaged; ++k) {
        auto& pool = s_bricks[k];
        if (s_cascThisFrame == k && !s_away) {
            const auto& dir = RV().vCameraDirection;
            pool.place(s_dimXZ, s_dimY, frame.spacing0 * float(1u << k),
                cam.x, cam.y, cam.z, dir.x, dir.z, ps_r_ddgi_events == 2);
            if (ps_r_ddgi_sched_stats && pool.visits % 60 == 0)
                Msg("[VK DDGI] bricks c%u visits=%u replaced=%u changes=%u refreshed=%u",
                    k, pool.visits, pool.replaced, pool.events, pool.refreshed);
            if (track && ps_r_ddgi_sched_stats && pool.visits % 60 == 0) {
                int quiet = 0;
                for (int i = 0; i < pool.count(); ++i)
                    if (pool.tags[i].flags & 256) ++quiet;
                Msg("[VK DDGI] events c%u added=%u changed=%u removed=%u lightRefresh=%u quiet=%d/%d",
                    k, s_lightEvents.added, s_lightEvents.changed, s_lightEvents.removed,
                    pool.lightRefresh, quiet, pool.count());
            }
        }
        if (pool.width) {
            c.prevBase[1][3] |= 1 << k;
            memcpy(c.bricks[k], pool.tags, sizeof(pool.tags));
        }
    }
    frame.compact = ps_r_ddgi_sched >= 2 && !s_needClear && s_markFrame != ~0ull &&
                         s_markFrame + 1 == s_frame && ps_r_ddgi_show_rays <= 0;
    frame.budget = _max(0, _min(int(s_perCascade), ps_r_ddgi_budget));
    for (u32 k = 0; k < kMaxCascades; ++k) {
        const u32 kk = _min(k, s_cascades - 1);   // unused slots mirror the last live one
        for (u32 i = 0; i < 3; ++i) {
            c.base[k][i]     = s_base[kk][i];
            c.prevBase[k][i] = s_prevBase[kk][i];
        }
    }
    // Suppress the child during its first trace (feedback still sees the parent).
    // Start fading it in only after both atlas blends have actually run.
    if (s_extraLevel)
        c.base[indoor][3] = 1024 - s32(s_indoor.weight * 1024.f + 0.5f);
    if (s_localLevel)
        c.base[0][3] = 1024 - s32(s_local.weight * 1024.f + 0.5f);
    // prevBase.xyz remains the old lattice origin. Only the irradiance blend
    // reads this padding word, so the constants layout stays unchanged.
    // A real daylight step invalidates the old sampling uncertainty. Keep
    // ordinary dark stabilization while budgeted probes catch up.
    static float previousSun = 0.f, previousSky = 0.f;
    static Window daylightStepUntil;
    const auto daylightStep = [](float now, float old) {
        return fabsf(now - old) > 0.25f * _max(0.001f, _max(now, old));
    };
    const float sunSum = sunC.x + sunC.y + sunC.z;
    const float skySum = skyC.x + skyC.y + skyC.z;
    if (s_needClear)
        daylightStepUntil = {};
    else if (daylightStep(sunSum, previousSun) || daylightStep(skySum, previousSky))
        daylightStepUntil.open(settleVisits);
    previousSun = sunSum;
    previousSky = skySum;
    c.prevBase[0][3] = ps_r_ddgi_dark_stability ? (daylightStepUntil.visit(s_cascThisFrame) ? 1 : 2) : 0;
    c.dims[0] = s32(s_dimXZ); c.dims[1] = s32(s_dimY); c.dims[2] = s32(s_dimXZ);
    c.dims[3] = s32(s_rayStride);   // the run length per probe: [fixed | rotated]
    c.layout_[0] = s32(s_ppr);
    c.layout_[3] = s32(s_cascThisFrame);
    c.casc[0]    = s32(s_cascades);
    c.casc[1]    = s32(s_perCascade);
    // w was the reserved slot; it now carries the GI albedo boost x256 (r_rt_albedo).
    // Integer because widening the block would move every field after it.
    c.casc[3]    = ps_r_gi_balance ? 256 : s32(_max(0.25f, _min(3.f, ps_r_rt_albedo)) * 256.f + 0.5f);

    // ---- dynamic lights for the RT world ----------------------------------
    // Until this existed the probes knew the sun and the sky and nothing else, so a
    // torch, a campfire or an anomaly lit nothing that could bounce.
    //
    // ⚠ NOT the cluster grid: that binning is tied to the view frustum and a probe
    // ray leaves it immediately. This is the same nearest-first world-space list the
    // raster's UBO fallback uses. Rebuild conservative masks for ALL resident
    // pages each frame: the light order can change even if no probe scrolls.
    //
    // ⭐CollectFrame is idempotent per RV().frameIndex. This pass runs before
    // Pass_SunShadow, so DDGI now happens to be the first caller — same result, and
    // it means the probes see THIS frame's lights, not last frame's.
    {
        const u32 want = wantLights;
        u32 n = 0, collected = 0;
        if (frameLights) {
            const auto& FL = *frameLights;
            collected = FL.count;
            if (collected) {
                if (auto* dst = static_cast<LightBuffer*>(s_lights[s_slot].Map())) {
                    n = lightCount;
                    memcpy(dst->lights, FL.gpu, size_t(n) * sizeof(Lights::GpuLight));
                    if (s_paged == 2 && c.prevBase[1][3]) {
                        c.prevBase[2][3] = 1;
                        for (u32 k = frame.detailCount; k < endPaged; ++k) {
                            const auto& pool = s_bricks[k];
                            u32 pairs = 0;
                            for (int i = 0; i < pool.count(); ++i) {
                                auto& mask = dst->masks[k][i];
                                memset(mask, 0, sizeof(mask));
                                for (u32 j = 0; j < n; ++j) {
                                    if (!pool.intersectsLight(i, FL.gpu[j].pos)) continue;
                                    mask[j / 32] |= 1u << (j % 32);
                                    ++pairs;
                                }
                            }
                            if (ps_r_ddgi_sched_stats && k == s_cascThisFrame && pool.visits % 60 == 0)
                                Msg("[VK DDGI] light bins c%u pairs=%u/%u lights=%u",
                                    k, pairs, n * pool.count(), n);
                        }
                    }
                    s_lights[s_slot].Flush();
                    s_lights[s_slot].Unmap();
                }
            }
        }
        c.casc[2] = s32(n);
        // Say it out loud when the number changes. Without this, "dynamic lights in
        // the GI" is unfalsifiable from a log: an outdoor daytime spawn collects
        // ZERO lights, so the feature working and the feature broken look identical.
        static u32 s_lastLit = ~0u;
        if (n != s_lastLit) {
            s_lastLit = n;
            Msg("[VK DDGI] dynamic lights in the RT world: %u shaded (of %u collected, cap %u)",
                n, collected, want);
        }
    }
}

static void FillProbeConstants(Consts& c, ProbeFrame& frame, const Fvector& cam, const bool& angular,
    const Fvector& toSun, const Fvector3& sunC, const Fvector3& skyC)
{
    // ⭐THE PROBES INTEGRATE THE SAME SKY THE SURFACES DO. When vk_ibl has projected
    // the SH9 coefficients, a missed ray comes home with shIrradianceC(dir) — the
    // exact function skyAmbient() calls in every forward receiver — scaled by the
    // same kAmbientScale those receivers apply as L.sky_params.y. That is what lets
    // the lighting REPLACE its sky fill with the field (r_ddgi_light) instead of
    // adding to it: two estimates of the same quantity, agreeing on magnitude, so
    // the blend measures GI and not exposure. Until the projection lands, the flat
    // env hemi colour below stands in.
    frame.shLive   = (IBL::GetSHBuffer() != VK_NULL_HANDLE) && IBL::SHReady();
    frame.cubeLive = (IBL::GetSpecView() != VK_NULL_HANDLE) && IBL::Ready();
    c.layout_[1] = frame.shLive   ? 1 : 0;
    c.layout_[2] = frame.cubeLive ? 1 : 0;
    c.grid[0] = frame.spacing0;   // cascade 0; cascade c is spacing0 << c

    // RTXGI-conformance switches and classification (see DDGIConstsBlock).
    c.fix[0] = 1;   // probe-ray hits take their sky from the field (RTXGI)
    c.fix[1] = ps_r_ddgi_crush_tri   != 0 ? 1 : 0;
    c.fix[2] = s32(s_fixedRays);
    c.fix[3] = 1;   // the lookup ignores probes still buried in geometry
    // Probe classification (skip probes with no geometry in their cell box) is parked off.
    c.classify[0] = 0;
    c.classify[1] = 8;
    c.classify[2] = s32(s_cascUpdates[s_cascThisFrame]++ & 0x3FFFFFFFu);
    frame.sampleQueue = frame.compact && ps_r_ddgi_sched_stats && c.classify[2] % 60 == 1;
    // Relocation without a fixed set consumes the full rotated strip. Keep
    // that path, direct dispatch and ray debug on their original layout.
    if (frame.compact && ps_r_ddgi_adaptive_rays && s_fixedRays && s_rayCount >= 16)
        c.prevBase[3][3] = s32(s_rayCount / 2);
    if (frame.compact && ps_r_ddgi_guiding && s_fixedRays && s_rayCount >= 16)
        c.prevBase[4][3] = ps_r_ddgi_guiding == 3 && s_levelWords.empty() ? 1 : ps_r_ddgi_guiding;
    c.classify[3] = frame.compact ? (frame.sampleQueue ? -1 : 1) * (frame.budget + 1) : 0;
    c.grid[1] = _max(0.f, _min(0.995f, ps_r_ddgi_hysteresis));
    // Receivers multiply both biases by 2^level. Compensate for the index shift.
    c.grid[2] = ps_r_ddgi_norm_bias * frame.scale;
    c.grid[3] = _max(1.f, ps_r_ddgi_depth_sharp);
    RandomQuat(c.rayRot);
    c.sunDir[0] = toSun.x; c.sunDir[1] = toSun.y; c.sunDir[2] = toSun.z;

    // A probe ray must not outlive the bubble, for the same reason the preview's
    // primary ray must not: past the boundary a miss means "nothing built", and
    // the probe would record open sky where a wall stands.
    const float drift = cam.distance_to(RTScene::Anchor());
    const float reach = _max(1.f, RTScene::Coverage() - drift);
    c.sunDir[3] = reach;

    // ---- THE LADDER AGAINST THE WORLD IT TRACES ----------------------------
    // ⚠⚠ A CASCADE PAST THE BLAS BUBBLE CANNOT MEASURE ANYTHING. Its probes trace an
    // EMPTY structure, every ray misses, and the whole shell comes home as unoccluded
    // sky — a full fifth of the DDGI budget spent computing a constant, and every
    // other cascade refreshed a round slower for it. This is not a hypothetical: the
    // shipping ladder (5 cascades, 1 m, 16 probes across) reaches 128 m from the
    // camera while r_rtao_range builds 64 m of world, so cascade 4 is consulted only
    // where nothing is built.
    //
    // ⭐ SAY IT, do not leave it to be deduced. "Cover a bigger area" is the obvious
    // next move on a probe volume and the probe cvars are the obvious lever, but the
    // reach that decides the answer belongs to the RT scene, and nothing in the log
    // connected the two. The shell each cascade OWNS starts at the previous cascade's
    // half-extent (ddgiSampleIrradiance always takes the finest cascade that covers
    // the point), so cascade c is useful exactly while that inner boundary is still
    // inside the traced world.
    {
        const float half0 = 0.5f * float(s_dimXZ) * frame.spacing0;   // cascade 0's half-extent
        const float world = RTScene::Coverage();                // bubble half-extent, drift aside
        // Where cascade k's OWN shell begins: the previous cascade's half-extent,
        // because ddgiSampleIrradiance always answers from the finest cascade that
        // covers the point. Cascade 0 starts at the camera.
        auto shellStart = [half0](u32 k) { return (k == 0) ? 0.f : half0 * float(1u << (k - 1)); };
        u32  useful = s_cascades;
        for (u32 k = 1; k < s_cascades; ++k)
            if (shellStart(k) >= world) { useful = k; break; }
        // ⚠ Silent until there IS a bubble. RTScene::Coverage() is 0 before the first
        // BLAS build lands, and a verdict computed against a 0 m world says every
        // cascade is wasted — printed once at init, where it is pure noise and
        // contradicts the line that follows seconds later.
        // ASCII only in the string itself: the log is written through a single-byte
        // codepage, and a glyph without a mapping comes out as noise.
        static u32   s_lastUseful = ~0u;
        static float s_lastWorld  = -1.f;
        if (world > 1.f && (useful != s_lastUseful || _abs(world - s_lastWorld) > 0.5f)) {
            s_lastUseful = useful; s_lastWorld = world;
            if (useful < s_cascades) {
                Msg("[VK DDGI] WASTED REACH: %u of %u cascades (index %u and up) are consulted only "
                    "past %.0f m, and the BLAS bubble ends at %.0f m (r_rtao_range) - out there "
                    "nothing is built, so they can only report unoccluded sky. Raise r_rtao_range, "
                    "or r_ddgi_cascades %u for a %.0f%% faster round-robin.",
                    s_cascades - useful, s_cascades, useful,
                    shellStart(useful), world,
                    // ...faster because every REMAINING cascade is re-measured every
                    // `useful` frames instead of every s_cascades.
                    (useful > frame.detailCount ? useful - frame.detailCount : 1u),
                    100.f * (float(s_cascades) / float(useful) - 1.f));
            } else {
                // Every shell STARTS inside the world, but the outermost one can still
                // stick out past it — so report the covered fraction rather than a
                // flat "all good", which would read as a clean bill of health while a
                // third of the outer cascade traced nothing.
                const float outer = half0 * float(1u << (s_cascades - 1));
                Msg("[VK DDGI] ladder vs the traced world: %.0f m of the ladder's %.0f m reach has "
                    "geometry (BLAS bubble %.0f m, r_rtao_range; the outermost of %u shells spans "
                    "%.0f-%.0f m)",
                    _min(outer, world), outer, world, s_cascades,
                    shellStart(s_cascades - 1), outer);
            }
        }
    }

    c.sunColor[0] = sunC.x; c.sunColor[1] = sunC.y; c.sunColor[2] = sunC.z;
    c.sunColor[3] = EnvLight::AmbientScale();
    c.skyColor[0] = skyC.x; c.skyColor[1] = skyC.y; c.skyColor[2] = skyC.z;
    c.skyColor[3] = ps_r_gi_balance ? 1.f : ps_r_ddgi_energy;
    // Match sequence stamps by renderer frame. Sample the inputs actually
    // submitted, including the last completed optional sky projection.
    static bool recording = false;
    const bool capture = ps_r_gi_sequence || ps_r_gi_reference;
    if (capture && (!recording || (s_frame & 31u) == 0)) {
        float sh[36]{};
        const bool mirror = ps_r_sky_sh_debug && IBL::ReadSHMirror(sh);
        const auto& env = ES();
        Msg("[VK GI Input] frame=%u sections=%s/%s mix=%.6f dir=%.6f,%.6f,%.6f sun=%.6f,%.6f,%.6f sky=%.6f,%.6f,%.6f ambient=%.6f sh=%d mirror=%d L0=%.6f,%.6f,%.6f",
            u32(s_frame), env.Current[0] ? env.Current[0]->m_identifier.c_str() : "-",
            env.Current[1] ? env.Current[1]->m_identifier.c_str() : "-",
            env.CurrentEnv ? env.CurrentEnv->weight : 0.f,
            toSun.x, toSun.y, toSun.z, sunC.x, sunC.y, sunC.z, skyC.x, skyC.y, skyC.z,
            c.sunColor[3], c.layout_[1], int(mirror), sh[0], sh[1], sh[2]);
    }
    recording = capture;
    // CASCADE 0's distance ceiling. The shaders scale it per cascade through
    // ddgiProbeDist() — a ceiling shorter than a cascade's own cell diagonal makes
    // the Chebyshev test reject the far corner of every cell that cascade owns, and
    // that is what capped how sparse the ladder could be made. 24 m is 24x cascade
    // 0's cell and unchanged for every cascade whose cell is under 6 m.
    c.params[0] = _min(ps_r_ddgi_probe_dist, reach);
    c.params[1] = ps_r_ddgi_view_bias * frame.scale;
    c.params[2] = ps_r_ddgi_clamp;
    c.params[3] = _max(0.f, _min(1.f, ps_r_ddgi_bounce));   // multi-bounce feedback (0 = single bounce)
    c.reloc[0]  = s32(s_offsRow0);
    c.reloc[1]  = s32(s_offsW);
    c.reloc[2]  = frame.relocOn ? 1 : 0;
    // The published slot owns the split. The worker may already be selecting the next one.
    // Collision geometry is all opaque. A cutout-only render cut has zero opaque triangles.
    c.reloc[3] = s32(RTScene::OpaqueTris());

    // ⭐WHERE the reflectance correction applies, which is the half r_rt_albedo was
    // missing. The diffuse maps of this game were authored for an engine with NO GI,
    // where a constant ambient was added on top, so they are deliberately dark. An
    // enclosure settles at inflow x 1/(1-albedo), so at ~0.25 the light that comes
    // through a window survives barely one bounce: the windowsill is lit and a metre
    // in there is nothing. r_rt_albedo corrects the number but GLOBALLY - raise it
    // enough for a room and the street blows out, which is why it has sat at 1.0.
    // The trace now measures whether a point has a CEILING within reach and applies
    // the boost only there, so open ground and forest (canopy far above the reach)
    // come out bit-identical.
    // ⭐⭐⭐HOW MUCH depends on the SUN, and that was the surprise. Measured on the
    // user two saves 24-08 with r_sky_sh_debug: the flat hemisphere ambient barely
    // moves between a clear afternoon and a dark night (0.0698 -> 0.0550, a factor
    // 1.27), while the sun goes 1.1519 -> 0.0000. So what a room loses after dark is
    // not "the sky got dimmer" - it is the ENTIRE sun contribution: the patch through
    // the window and everything the lit yard bounced back in. A boost calibrated by
    // eye at noon is therefore far too weak at night, which is exactly what the user
    // found: 1.6 reads right by day and 4 is wanted in the dark.
    // Proxy for outdoor illumination, linear: sun x sin(elevation) + sky.
    // ⚠CALIBRATED AGAINST THIS LINE OWN NUMBERS, NOT AGAINST r_sky_sh_debug. The two
    // are on different scales - that debug view prints the SH-projected ambient after
    // the sky scale, SunSky here hands over the raw linearised weather colours - and
    // the first cut of these constants was taken from the debug view, which put the
    // night mix at 0.60 instead of 1.00. Measured from the log this code prints:
    //   day   save (sun 58.8 deg): sun 0.843 x 0.86 + sky 0.378 = 1.10
    //   night save (sun  5.5 deg): sun 0.000 x 0.09 + sky 0.195 = 0.20   => 5.6x apart
    // ⚠⚠AND THESE ARE THE SETTLED READINGS. The first line this Msg prints after a
    // load is always "sun 1.000 x 1.00 + sky 1.000 = 2.00" - identical in BOTH saves,
    // because the weather has not been applied yet. Calibrating on it (which I did
    // once) puts the night mix at 0.25 instead of 1.00. Read the LAST line, not the
    // first. The transient itself is harmless: it lasts until the level environment
    // lands, which is before the player sees a frame.
    // Interpolated in LOG luminance because that range spans an order of magnitude
    // and a linear mix would sit at the night anchor for most of the evening.
    {
        const float sunLum = sunC.x * 0.2126f + sunC.y * 0.7152f + sunC.z * 0.0722f;
        const float skyLum = skyC.x * 0.2126f + skyC.y * 0.7152f + skyC.z * 0.0722f;
        const float lOut   = sunLum * _max(0.f, toSun.y) + skyLum;
        // The two calibration points above. Constants rather than cvars: they are a
        // property of this weather set, not a taste setting, and the two BOOSTS are
        // the knobs someone actually wants to turn.
        const float kDay = 1.10f, kNight = 0.195f;
        const float t = _max(0.f, _min(1.f, logf(kDay / _max(lOut, 1e-4f)) / logf(kDay / kNight)));
        const float bDay   = _max(0.25f, _min(6.f, ps_r_gi_indoor));
        const float bNight = _max(0.25f, _min(6.f, ps_r_gi_indoor_night));
        c.indoor[0] = ps_r_gi_balance ? 1.f : bDay + (bNight - bDay) * t;
        s_indoorBoostNow = c.indoor[0];   // the pixel debugger reads it per dump

        // ⭐SAY IT OUT LOUD WHEN IT MOVES. The boost is now driven by the weather, so
        // "why is this room brighter than it was an hour ago" has to be answerable
        // without a rebuild - the same rule the GI weights line already follows.
        static float s_lastB = -1.f;
        if (_abs(c.indoor[0] - s_lastB) > 0.05f) {
            s_lastB = c.indoor[0];
            Msg("[VK GI] indoor multiplier %.2f (outdoor illum %.3f = sun %.3f x %.2f + sky %.3f, night mix %.2f)",
                c.indoor[0], lOut, sunLum, _max(0.f, toSun.y), skyLum, t);
        }
    }
    c.indoor[1] = _max(0.f, _min(16.f, ps_r_gi_indoor_dist));
    // The confidence gate rides in the z of the same reserved tail slot: fade the
    // lookup to black when NO probe can see the point.
    c.indoor[2] = kDDGIConf;
    // Adaptive hysteresis floor under a big change — the last reserved slot. Clamped
    // under the running hysteresis so a "fast" floor can never SLOW a blend.
    c.indoor[3] = _max(0.f, _min(0.5f, c.grid[1]));
    // Edge-of-window energy ceiling (r_ddgi_edge_clamp) — see the struct comment.
    c.edge[0] = _max(0.f, ps_r_ddgi_edge_clamp);
    // The gather's own per-ray firefly ceiling (r_gather_clamp) rides in the next
    // reserved word of the same tail vec4 — no layout move, and a .spv that has not
    // been recompiled simply reads 0 and keeps inheriting params.z. ONE ray per
    // pixel cannot afford the ceiling a 64-ray probe is trimmed with; see the cvar.
    c.edge[1] = _max(0.f, ps_r_gather_clamp);
    // Screen-cache prefilter (r_gather_scache_blur) — the next reserved word. Same
    // contract again: an un-recompiled .spv reads 0 and keeps the single texel.
    c.edge[2] = (ps_r_gather_scache_blur != 0) ? 1.f : 0.f;
    // Extra rays on curved depth — the LAST word of the tail vec4, parked off. When
    // this one is spent the next feature appends a new vec4, same rule.
    // Negative = balanced transport. -2 opaque calibration, -3 leaf, -4 rectangular proposals.
    c.edge[3] = ColorSpace::Active() ? -float(ps_r_gi_balance) : (ps_r_gi_balance ? -1.f : 0.f);
    // Lazy lattice, world-cache query inside the gather, the second (indoor) trace
    // per pixel — a NEW tail vec4, so exe and .spv go in pairs. All three on.
    c.edge2[0] = 1.f;
    c.edge2[1] = 1.f;
    c.edge2[2] = 1.f;
    // Internal layer 29 uses the first-bounce split on white surfaces.
    // Layer 31 isolates reflected sun in the WRC diagnostic plane only.
    c.edge2[3] = angular ? 30.f :
        (ps_r_gi_debug == 3 && ps_r_gi_patch == 6) ? 31.f :
        (ps_r_gi_debug == 3 && (ps_r_gi_patch == 2 || ps_r_gi_patch == 4)) ? 29.f : float(ps_r_gi_debug);
}

static bool PrepareProbeDescriptors(VkCommandBuffer cmd, int zone, const Consts& c, ProbeFrame& frame,
    const Fvector& toSun, const Fvector3& sunC, const Fvector3& skyC)
{
    const VkAccelerationStructureKHR tlas = RTDyn::GITLAS();
    const VkBuffer vertsBuf = RTScene::VertexBuffer();
    const VkBuffer matsBuf  = RTScene::MaterialBuffer();
    const VkBuffer albBuf   = RTScene::AlbedoBuffer();
    // The trace shader samples the diffuse array unconditionally (the choice
    // between texture and constant is per material, in the table), so an
    // unpublished set means no trace this frame rather than a duller one.
    frame.texSet = RTWorld::TexSet();
    if (!tlas || !vertsBuf || !matsBuf || !albBuf || !frame.texSet) { VK::Prof::ZoneEnd(cmd, zone); return false; }

    // ---- descriptors ------------------------------------------------------
    frame.constsBuf = s_consts[s_slot].GetHandle();
    const VkBuffer raysBuf   = s_rays.GetHandle();
    const VkBuffer    shBuf   = frame.shLive ? IBL::GetSHBuffer() : s_shDummy.GetHandle();
    const VkImageView cubeView = frame.cubeLive ? IBL::GetSpecView() : s_skyFallback->GetView();
    const VkSampler   cubeSamp = frame.cubeLive ? IBL::GetSampler()  : s_cubeSampler;

    // ---- world radiance cache ---------------------------------------------
    // HERE, and not in a pass of its own, for two reasons that both matter:
    //  * its shade dispatch reads the sun, the sky and the bounce feedback out of
    //    the constants uploaded a few lines above, so it cannot run before them;
    //  * it must run BEFORE the probe trace below, because the trace is one of the
    //    two things that fill its queue — and the queue is reset in there, at the
    //    end. Shading after the producers would answer this frame's requests with
    //    next frame's dispatch and add a frame of lag for nothing.
    // It also ensures the four buffers the trace set binds below exist at all.
    {
        WRC::ShadeInputs wi;
        wi.levelGuiding = c.prevBase[4][3] == 3;
        wi.sunDir     = toSun;
        wi.sunRGB     = sunC;
        wi.skyRGB.set(skyC.x * c.sunColor[3], skyC.y * c.sunColor[3], skyC.z * c.sunColor[3]);
        wi.tlas       = tlas;
        wi.verts      = vertsBuf;
        wi.mats       = matsBuf;
        wi.albedo     = albBuf;
        wi.ddgiConsts = frame.constsBuf;
        wi.skySH      = shBuf;
        wi.skyCube    = cubeView;
        wi.skyCubeSmp = cubeSamp;
        wi.irr        = s_irrView;
        wi.dep        = s_depView;
        wi.ddgiSmp    = s_sampler;
        wi.lights     = s_lights[s_slot].GetHandle();
        wi.texSet     = frame.texSet;
        WRC::Update(cmd, wi);
    }
    const VkBuffer wrcConsts = WRC::ConstsBuffer();
    const VkBuffer wrcCells  = WRC::CellsBuffer();
    const VkBuffer wrcList   = WRC::ListBuffer();
    const VkBuffer wrcCtrl   = WRC::CtrlBuffer();
    // The trace shader declares all four unconditionally, so a null here is not a
    // duller frame, it is an invalid descriptor set. Skip the trace instead.
    if (!wrcConsts || !wrcCells || !wrcList || !wrcCtrl) { VK::Prof::ZoneEnd(cmd, zone); return false; }
    {
        const VkBuffer hintsBuf = s_relocHints.GetHandle();
        BoundRT want{ tlas, vertsBuf, matsBuf, albBuf, frame.constsBuf, raysBuf, shBuf,
                      cubeView, s_irrView, s_depView,
                      wrcConsts, wrcCells, wrcList, wrcCtrl, hintsBuf };
        if (memcmp(&s_boundTrace[s_slot], &want, sizeof(want)) != 0) {
            VkWriteDescriptorSetAccelerationStructureKHR asInfo{};
            asInfo.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
            asInfo.accelerationStructureCount = 1;
            asInfo.pAccelerationStructures    = &tlas;

            const VkDescriptorBufferInfo bufs[6] = {
                { vertsBuf, 0, VK_WHOLE_SIZE }, { matsBuf, 0, VK_WHOLE_SIZE }, { albBuf, 0, VK_WHOLE_SIZE },
                { frame.constsBuf, 0, sizeof(Consts) }, { raysBuf, 0, VK_WHOLE_SIZE }, { shBuf, 0, VK_WHOLE_SIZE } };
            const VkDescriptorType types[6] = {
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER };

            // The prefiltered probe is left in SHADER_READ_ONLY by vk_ibl, like every
            // other consumer of it (iblSpecular in the forward receivers).
            const VkDescriptorImageInfo cubeInfo{ cubeSamp, cubeView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            // The atlases stay in GENERAL forever (storage write + sampled read), so
            // that is what the multi-bounce read has to declare too.
            const VkDescriptorImageInfo atlas[2] = {
                { s_sampler, s_irrView, VK_IMAGE_LAYOUT_GENERAL },
                { s_sampler, s_depView, VK_IMAGE_LAYOUT_GENERAL } };

            // The light SSBO handle is per-slot and stable for the module's life, so
            // it rides along with the geometry rebind rather than needing its own.
            const VkDescriptorBufferInfo lightInfo{ s_lights[s_slot].GetHandle(), 0, VK_WHOLE_SIZE };

            // 11..14: the world radiance cache. Owned by vk_wrc; bound here because
            // the probe ray is one of its two readers.
            const VkDescriptorBufferInfo wrcInfo[4] = {
                { wrcConsts, 0, VK_WHOLE_SIZE }, { wrcCells, 0, VK_WHOLE_SIZE },
                { wrcList,   0, VK_WHOLE_SIZE }, { wrcCtrl,  0, VK_WHOLE_SIZE } };
            const VkDescriptorType wrcTypes[4] = {
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER };

            // 15: the per-ray relocation hints this dispatch also writes.
            const VkDescriptorBufferInfo hintInfo{ hintsBuf, 0, VK_WHOLE_SIZE };

            VkWriteDescriptorSet w[16]{};
            for (u32 i = 0; i < 16; ++i) {
                w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[i].dstSet = s_traceSets[s_slot];
                w[i].dstBinding = i;
                w[i].descriptorCount = 1;
            }
            w[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR; w[0].pNext = &asInfo;
            for (u32 i = 0; i < 6; ++i) { w[i + 1].descriptorType = types[i]; w[i + 1].pBufferInfo = &bufs[i]; }
            w[7].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[7].pImageInfo  = &cubeInfo;
            w[8].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[8].pImageInfo  = &atlas[0];
            w[9].descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[9].pImageInfo  = &atlas[1];
            w[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;         w[10].pBufferInfo = &lightInfo;
            for (u32 i = 0; i < 4; ++i) { w[i + 11].descriptorType = wrcTypes[i]; w[i + 11].pBufferInfo = &wrcInfo[i]; }
            w[15].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;         w[15].pBufferInfo = &hintInfo;
            vkUpdateDescriptorSets(VulkanHW.m_Device, 16, w, 0, nullptr);
            s_boundTrace[s_slot] = want;
        }
    }
    for (u32 k = 0; k < 2; ++k) {
        const u32 idx = s_slot * 2 + k;
        const VkImageView img = k ? s_depView : s_irrView;
        BoundBlend want{ frame.constsBuf, raysBuf, img, s_irrView };
        if (memcmp(&s_boundBlend[idx], &want, sizeof(want)) != 0) {
            const VkDescriptorBufferInfo cb{ frame.constsBuf, 0, sizeof(Consts) };
            const VkDescriptorBufferInfo rb{ raysBuf, 0, VK_WHOLE_SIZE };
            const VkDescriptorImageInfo  ii{ VK_NULL_HANDLE, img, VK_IMAGE_LAYOUT_GENERAL };
            // Binding 3 is always the IRRADIANCE atlas: the relocation strip lives
            // there, and both blends need it to see the "probe moved" flag. For the
            // irradiance blend that is the same image as binding 2 — declared twice
            // rather than special-cased, so one descriptor writer covers both.
            const VkDescriptorImageInfo  oi{ VK_NULL_HANDLE, s_irrView, VK_IMAGE_LAYOUT_GENERAL };
            VkWriteDescriptorSet w[4]{};
            for (u32 i = 0; i < 4; ++i) {
                w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[i].dstSet = s_blendSets[idx];
                w[i].dstBinding = i;
                w[i].descriptorCount = 1;
            }
            w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w[0].pBufferInfo = &cb;
            w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[1].pBufferInfo = &rb;
            w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  w[2].pImageInfo  = &ii;
            w[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  w[3].pImageInfo  = &oi;
            vkUpdateDescriptorSets(VulkanHW.m_Device, 4, w, 0, nullptr);
            s_boundBlend[idx] = want;
        }
    }
    {
        const VkBuffer statsBuf = s_relocStats[s_slot].GetHandle();
        const VkBuffer hintsBuf = s_relocHints.GetHandle();
        BoundReloc want{ frame.constsBuf, raysBuf, statsBuf, hintsBuf, s_irrView };
        if (memcmp(&s_boundReloc[s_slot], &want, sizeof(want)) != 0) {
            const VkDescriptorBufferInfo cb{ frame.constsBuf, 0, sizeof(Consts) };
            const VkDescriptorBufferInfo rb{ raysBuf, 0, VK_WHOLE_SIZE };
            const VkDescriptorImageInfo  ii{ VK_NULL_HANDLE, s_irrView, VK_IMAGE_LAYOUT_GENERAL };
            const VkDescriptorBufferInfo sb{ statsBuf, 0, VK_WHOLE_SIZE };
            const VkDescriptorBufferInfo hb{ hintsBuf, 0, VK_WHOLE_SIZE };
            VkWriteDescriptorSet w[5]{};
            for (u32 i = 0; i < 5; ++i) {
                w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[i].dstSet = s_relocSets[s_slot];
                w[i].dstBinding = i;
                w[i].descriptorCount = 1;
            }
            w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w[0].pBufferInfo = &cb;
            w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[1].pBufferInfo = &rb;
            w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;  w[2].pImageInfo  = &ii;
            w[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[3].pBufferInfo = &sb;
            w[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[4].pBufferInfo = &hb;
            vkUpdateDescriptorSets(VulkanHW.m_Device, 5, w, 0, nullptr);
            s_boundReloc[s_slot] = want;
        }
    }
    return true;
}

static void ScheduleProbes(VkCommandBuffer cmd, VkBuffer work, const Consts& c, const ProbeFrame& frame, const Fvector& cam)
{
    // Low byte of each history word stores the error score. Upper bits hold
    // the directional proposal. Invalidate both on mode changes or direct draws.
    if (c.prevBase[4][3] == 3 && s_uploadOpenings && !s_levelWords.empty()) {
        BeforeTransfer(cmd);
        const VkDeviceSize base = kArgsBytes + sizeof(u32) * (s_perCascade + (s_probeCount + 31)/32 + s_probeCount);
        for (size_t i=0; i<s_levelWords.size(); i+=16384) {
            const size_t n = _min(size_t(16384), s_levelWords.size()-i);
            vkCmdUpdateBuffer(cmd,work,base+i*sizeof(u32),n*sizeof(u32),s_levelWords.data()+i);
        }
        AfterTransfer(cmd);
        s_uploadOpenings = false;
    }
    const int historyMode = (c.prevBase[3][3] ? 1 : 0) | (c.prevBase[4][3] ? 2 : 0);
    if (historyMode && historyMode != s_rayHistoryMode) {
        BeforeTransfer(cmd);
        vkCmdFillBuffer(cmd, work, kArgsBytes + sizeof(u32) * (s_perCascade + (s_probeCount + 31) / 32),
                        sizeof(u32) * s_probeCount, 0);
        AfterTransfer(cmd);
    }
    s_rayHistoryMode = historyMode;
    // The frame slot fence has already completed. Never wait for a fresh GPU sample.
    auto& readback = s_queueStats[s_slot];
    if (s_pendingStats[s_slot] && ps_r_ddgi_sched_stats) {
        if (const auto* v = static_cast<const u32*>(readback.Map())) {
            readback.Invalidate();
            Msg("[VK DDGI] queue c%u budget=%d probes=%u/%u new=%u visible=%u/%u background=%u raySlots=%u/%u",
                v[0], s_sampleBudget[s_slot], v[2], v[1], v[4], v[6], v[5], v[7], v[2] * v[3], v[1] * v[3]);
            if (v[9])
                Msg("[VK DDGI] ray trades c%u pairs=%u eligible=%u delta=%u transferred=%u",
                    v[0], v[8], v[2] - v[4], v[9], v[8] * v[9]);
            if (s_sampleGuiding[s_slot])
                Msg("[VK DDGI] guiding c%u probes=%u/%u portal=%u", v[0], v[11], v[2], v[10]);
            readback.Unmap();
        }
    }
    s_sampleGuiding[s_slot] = c.prevBase[4][3] != 0;
    s_pendingStats[s_slot] = frame.sampleQueue;
    s_sampleBudget[s_slot] = frame.budget;
    VK::DescriptorWriter(s_workSets[s_slot]).UniformBuffer(0, frame.constsBuf).StorageBuffer(1, work)
        .StorageBuffer(2, readback.GetHandle()).Flush();
    s_markMode = ps_r_ddgi_sched;
    if (frame.compact) {
        const int z = VK::Prof::ZoneBegin(cmd, "DDGI/Schedule");
        // Read the last mark and reuse the previous queue only after indirect consumers finish.
        VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        const auto& sample = s_surface.cur();
        const Openings empty{};
        const auto& openings = c.prevBase[4][3] == 2 && sample.frame == s_frame && sample.model
            ? sample.openings : empty;
        vkCmdPushConstants(cmd, s_schedule.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Openings), &openings);
        if (frame.sampleQueue && c.prevBase[4][3] == 3 && s_cascThisFrame == frame.detailCount) {
            const u32 start = s_levelWords[4096];
            int close = 0;
            for (size_t i=start; i<s_levelWords.size(); i+=8) {
                Opening p;
                memcpy(&p, s_levelWords.data()+i, sizeof(p));
                if (p.center.distance_to_sqr(cam) > 36.f) continue;
                ++close;
                if (close <= 32)
                    Msg("[VK DDGI] level aperture (%.2f %.2f %.2f) width=%.2f clear=%.0f",
                        p.center.x,p.center.y,p.center.z,p.width,p.samples);
            }
            Msg("[VK DDGI] level nearby=%d",close);
        }
        if (frame.sampleQueue && c.prevBase[4][3] == 2 && s_cascThisFrame == frame.detailCount) {
            const auto& p = openings.slots[0];
            Msg("[VK DDGI] openings first=(%.2f %.2f %.2f) width=%.2f rows=%.0f second=%.2f",
                p.center.x, p.center.y, p.center.z, p.width, p.samples, openings.slots[1].width);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_schedule.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_schedule.layout, 0, 1,
                                &s_workSets[s_slot], 0, nullptr);
        vkCmdDispatch(cmd, 1, 1, 1);
        if (frame.sampleQueue)
            VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                              VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);
        VK::Prof::ZoneEnd(cmd, z);
    }
}

static void DispatchProbes(VkCommandBuffer cmd, VkBuffer work, const ProbeFrame& frame, const Fvector& cam)
{
    auto dispatch = [&](VkPipelineLayout layout, u32 set, u32 index, u32 groups) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, set, 1,
                                &s_workSets[s_slot], 0, nullptr);
        if (frame.compact) vkCmdDispatchIndirect(cmd, work, index * sizeof(VkDispatchIndirectCommand));
        else vkCmdDispatch(cmd, groups, 1, 1);
    };

    // ---- trace ------------------------------------------------------------
    {
        const int z = VK::Prof::ZoneBegin(cmd, "DDGI/Trace");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_tracePipe);
        const VkDescriptorSet sets[2] = { s_traceSets[s_slot], frame.texSet };
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_tracePipeLayout, 0, 2,
                                sets, 0, nullptr);
        const u32 total  = s_perCascade * s_rayStride;   // one cascade per frame, fixed rays included
        dispatch(s_tracePipeLayout, 2, 0, (total + 63) / 64);
        VK::Prof::ZoneEnd(cmd, z);
    }
    VK::ComputeBarrier(cmd);

    // ---- blend ------------------------------------------------------------
    // The two blends are independent (different atlases, same ray buffer read-only),
    // so they need no barrier between them — only one after, for the consumers.
    {
        const int z = VK::Prof::ZoneBegin(cmd, "DDGI/Blend");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_blendIrrPipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_blendPipeLayout, 0, 1,
                                &s_blendSets[s_slot * 2 + 0], 0, nullptr);
        dispatch(s_blendPipeLayout, 1, 1, s_perCascade);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_blendDepPipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_blendPipeLayout, 0, 1,
                                &s_blendSets[s_slot * 2 + 1], 0, nullptr);
        dispatch(s_blendPipeLayout, 1, 1, s_perCascade);
        VK::Prof::ZoneEnd(cmd, z);
    }

    // ---- probe relocation --------------------------------------------------
    // AFTER the blends, and the ordering IS the contract: the tiles they just wrote
    // were integrated from where each probe stands now, so a move decided here
    // belongs to the NEXT update of this cascade. What this pass leaves behind is
    // the offset the next trace departs from plus the flag telling the next blend
    // that its history describes the old place.
    if (frame.relocOn) {
        // The blends READ the strip this pass WRITES, and the irradiance blend also
        // writes the same image (different texels — but sync validation tracks the
        // subresource, not the rectangle).
        VK::ComputeBarrier(cmd);
        const int z = VK::Prof::ZoneBegin(cmd, "DDGI/Reloc");

        // ⭐THE PASS AUDITS ITSELF, and the window closes on its own. A feature whose
        // entire subject is geometry nobody can see is unfalsifiable from a log
        // otherwise: "relocation is on" and "relocation moves nothing" look the
        // same. The numbers ride a per-slot buffer whose frame has already retired,
        // which is why they can be mapped straight from the CPU here.
        // The window closes on its own after 15 prints — EXCEPT while the GI pixel
        // debugger is up: whoever is reading [VK GIprobe] blocks wants the probe
        // census flowing next to them, not a window that expired ten minutes ago.
        const bool auditing = (s_relocPrints < 15) || (ps_r_gi_probe != 0);
        if (auditing) {
            if (void* p = s_relocStats[s_slot].Map()) {
                const u32* st = static_cast<const u32*>(p);
                s_relocSeen     += st[0]; s_relocBuried   += st[1];
                s_relocMoved    += st[2]; s_relocOffMM    += st[3];
                s_relocBackHits += st[4]; s_relocHits     += st[5];
                s_relocDownHits += st[6]; s_relocDownBack += st[7];
                s_relocLocal    += st[8];  s_relocLocalBuried += st[9];
                s_relocLocalMoved += st[10]; s_relocLocalOffMM += st[11];
                s_relocLocalHits  += st[12];
                s_relocLocalIrrM  += st[13]; s_relocAllIrrM += st[14];
                s_relocInactive   += st[15];
                memset(p, 0, 16 * sizeof(u32));
                s_relocStats[s_slot].Flush();
                s_relocStats[s_slot].Unmap();
                ++s_relocSamples; ++s_relocSamplesForLocal;
            }
            if (s_relocSamples >= 60 && s_relocSeen > 0) {
                const double seen = double(s_relocSeen);
                Msg("[VK DDGI] relocation: %.1f%% of probes buried, %.2f%% moved | mean offset %.2f m "
                    "(cap %.2f at cascade 0) | backface %.1f%% of solid hits, %.1f%% of DOWNWARD ones "
                    "(down should be ~0%% with sane winding; ~50%% = the sign carries nothing)",
                    100.0 * double(s_relocBuried) / seen,
                    100.0 * double(s_relocMoved) / seen,
                    double(s_relocOffMM) / seen / 1000.0,
                    _max(0.f, _min(0.49f, ps_r_ddgi_reloc_max)) * frame.spacing0,
                    (s_relocHits > 0) ? 100.0 * double(s_relocBackHits) / double(s_relocHits) : 0.0,
                    (s_relocDownHits > 0) ? 100.0 * double(s_relocDownBack) / double(s_relocDownHits) : 0.0);
                // The local line is the one to read while standing somewhere: counts,
                // not shares, and averaged per dispatch so "3 probes" means three
                // probes near you rather than three summed over 60 frames.
                if (s_relocLocal > 0) {
                    const double n = double(_max(1u, s_relocSamplesForLocal));
                    // ⭐The census pair: local mean vs cascade mean. Near 1.0 while
                    // standing in a building = the interior probes shine like the
                    // street (leak or over-boost); a healthy interior sits well
                    // below its cascade.
                    const double localLum = double(s_relocLocalIrrM) / double(s_relocLocal) / 1000.0;
                    const double cascLum  = (s_relocSeen > 0) ? double(s_relocAllIrrM) / double(s_relocSeen) / 1000.0 : 0.0;
                    Msg("[VK DDGI]   within 12 m of the camera: %.0f probes, %.1f buried, %.2f moved "
                        "| mean offset %.2f m | mean probe lum %.3f vs cascade %.3f (ratio %.2f)",
                        double(s_relocLocal) / n, double(s_relocLocalBuried) / n,
                        double(s_relocLocalMoved) / n,
                        double(s_relocLocalOffMM) / double(s_relocLocal) / 1000.0,
                        localLum, cascLum, (cascLum > 1e-6) ? localLum / cascLum : 0.0);
                } else {
                    Msg("[VK DDGI]   within 12 m of the camera: NO probes of this cascade at all "
                        "(the spacing puts its lattice elsewhere)");
                }
                // ⭐⭐⭐ THE SHARE OF RAYS THAT HIT ANYTHING SOLID, AROUND THE PLAYER,
                // and it is the first number to read when a room looks evenly lit. A
                // probe standing in a wooden room must stop most of its rays within a
                // couple of metres; a few percent means the ROOM IS NOT IN THE BVH and
                // every probe is reading open sky through the walls — which looks
                // exactly like "GI does nothing indoors" while being no GI bug at all,
                // and which would also explain a 0% buried count (no geometry, nothing
                // to be buried in).
                // ⚠ LOCAL, not the cascade average: the cascade spans tens of metres
                // of outdoors around this room, and its average answers a question
                // nobody asked.
                if (s_relocLocal > 0) {
                    Msg("[VK DDGI]   ...and %.1f%% of THEIR rays stopped on solid geometry "
                        "(a room should be high; a few %% = the walls are missing from the RT world)",
                        100.0 * double(s_relocLocalHits)
                              / (double(s_relocLocal) * double(_max(1u, s_fixedRays ? s_fixedRays : s_rayCount))));
                }
                ++s_relocPrints;
                s_relocSamples = 0;
                s_relocSeen = s_relocBuried = s_relocMoved = s_relocOffMM = 0;
                s_relocBackHits = s_relocHits = 0;
                s_relocDownHits = s_relocDownBack = 0;
                s_relocLocal = s_relocLocalBuried = s_relocLocalMoved = s_relocLocalOffMM = 0;
                s_relocLocalHits = 0;
                s_relocLocalIrrM = s_relocAllIrrM = 0;
                s_relocInactive = 0;
                s_relocSamplesForLocal = 0;
            }
        }

        RelocPush push{};
        push.nearK    = _max(0.02f, _min(0.5f,  ps_r_ddgi_reloc_near));
        push.frac     = _max(0.05f, _min(1.f,   ps_r_ddgi_reloc_frac));
        push.stepK    = _max(0.01f, _min(0.45f, ps_r_ddgi_reloc_step));
        push.maxK     = _max(0.f,   _min(0.49f, ps_r_ddgi_reloc_max));
        push.backFrac = _max(0.f,   _min(1.f,   ps_r_ddgi_reloc_back));
        push.decay    = _max(0.f,   _min(1.f,   ps_r_ddgi_reloc_decay));
        push.audit    = auditing ? 1 : 0;
        // The probes AROUND THE PLAYER get counted separately. A share over 2048
        // probes cannot see one room, and a room is exactly where this feature is
        // supposed to matter — 0.0% was printed for a cascade in which two or three
        // probes were the entire question.
        push.camX     = cam.x; push.camY = cam.y; push.camZ = cam.z;
        push.nearR    = 12.f;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_relocPipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_relocPipeLayout, 0, 1,
                                &s_relocSets[s_slot], 0, nullptr);
        vkCmdPushConstants(cmd, s_relocPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        dispatch(s_relocPipeLayout, 1, 2, (s_perCascade + 63) / 64);
        VK::Prof::ZoneEnd(cmd, z);
    }
}

bool Settled() { return !s_away && !s_unmeasured; }

void Update(VkCommandBuffer cmd)
{
    // The probes trace the bubble, so it has to exist first. RTScene guards itself
    // against being stepped twice in a frame, so whoever calls first wins and the
    // SSAO/RTAO call later this frame becomes a no-op.
    RTScene::Update(cmd, RV().vCameraPosition);

    // The debug preview declares the atlases and the constants UBO in its shader,
    // so they must EXIST and hold sane values even with the volume itself off —
    // a statically-used descriptor that was never written is a validation error,
    // and a zeroed spacing would divide by zero inside the lookup. So resources
    // and constants are maintained for either gate; only the dispatches below are
    // the volume's own.
    if (!Wanted() && ps_r_rtgi_debug == 0) return;
    // The light changes over once, to the whole of it: the volume does not start before its cache
    // and the gather are built, and the frame is lit as without it until then. A volume that is
    // already running does not wait for a gather asked for later.
    const bool ready = Init();
    WRC::Init();
    if (GatherPass::Wanted()) GatherPass::Init();
    if (LampRays::Wanted()) LampRays::Init();
    if (!ready || (s_probeCount == 0 && (WRC::Building() || GatherPass::Building() || LampRays::Building()))) return;
    if (!EnsureResources()) { s_failed = true; return; }

    // One step per frame: this is called from its own pass, but a second caller
    // would otherwise double-blend and halve the effective hysteresis.
    if (RV().frameIndex == s_frame) return;
    s_markMode = 0;
    s_frame = RV().frameIndex;
    s_slot  = CommandManager.GetCurrentFrame() % kFramesInFlight;

    static int balance = -1;
    if (balance != ps_r_gi_balance) {
        balance = ps_r_gi_balance;
        s_needClear = true;
        Msg("[VK GI] balance=%d linear=%d", balance, int(ColorSpace::Active()));
    }
    // Isolated first-bounce probes must never leak into the live atlas.
    static bool angular = false;
    if (angular != (ps_r_gi_debug == 6 && ps_r_gi_patch == 3)) {
        angular = !angular;
        s_needClear = true;
    }
    static bool white = false;
    if (white != (ps_r_gi_debug == 8 || (ps_r_gi_debug == 3 && (ps_r_gi_patch == 2 || ps_r_gi_patch == 4)))) {
        white = !white;
        s_needClear = true; // diffuse reflectance changed throughout the scene
    }
    // The ray world is rebuilt around the camera over several frames. After a cut it is
    // still the old place, without the walls of the new one, and every ray finds the sky.
    // Nothing is measured until it arrives. The same 10 m as Gather and DLSS.
    {
        const Fvector& eye = RV().vCameraPosition;
        if (s_lastCamValid && eye.distance_to_sqr(s_lastCam) > 10.f * 10.f) {
            s_away = true;
            s_unmeasured = (1u << s_cascades) - 1u;
        }
        s_lastCam = eye;
        s_lastCamValid = true;
        if (s_away && RTScene::Covers(eye)) s_away = false;
    }

    const int zone = VK::Prof::ZoneBegin(cmd, "DDGI");

    // ---- probe relocation: the gate, and why toggling it wipes the field ----
    // ⚠⚠ THE ATLAS AND THE OFFSETS ARE ONE MEASUREMENT. Every tile was integrated
    // from wherever its probe stood, so switching relocation off does not restore
    // the old picture — it leaves the atlas describing displaced probes while every
    // reader places them back on the lattice, which is a state the renderer was
    // never in. The honest answer to a toggle is to wipe and re-measure: it costs
    // one cascade round (r_ddgi_cascades frames) and it makes an A/B mean something.
    // Same class of trap as "A/B by the gate" in the gather notes — closed on the
    // way in rather than diagnosed from a screenshot later.
    const bool relocOn = (ps_r_ddgi_reloc != 0) && s_offsRows > 0;
    if (s_relocWas != (relocOn ? 1 : 0)) {
        if (s_relocWas >= 0) {
            s_needClear = true;
            Msg("[VK DDGI] probe relocation %s - field wiped", relocOn ? "ON" : "off");
        }
        s_relocWas = relocOn ? 1 : 0;
        s_relocPrints = 0; s_relocSamples = 0;
        s_relocSeen = s_relocBuried = s_relocMoved = s_relocOffMM = 0;
        s_relocBackHits = s_relocHits = 0;
    }

    // Reserve detail levels once. Switching rooms changes only their participation,
    // never the ordinary world-space lattice or the atlas allocation.
    const float scale = s_localLevel ? 0.25f : s_extraLevel ? 0.5f : 1.f;
    const float spacing0 = _max(0.25f, ps_r_ddgi_spacing) * scale;
    if (s_firstSpacing != spacing0) {
        s_firstSpacing = spacing0;
        s_needClear = true;
    }
    const u32 indoor = s_localLevel ? 1u : 0u;
    const u32 detailCount = s_extraLevel ? indoor + 1u : 0u;
    const Fvector& cam = PlaceProbeCascades(spacing0, indoor, detailCount);


    // ---- constants --------------------------------------------------------
    Fvector  toSun; Fvector3 sunC, skyC;
    SunSky(toSun, sunC, skyC);

    Consts c{};
    ProbeFrame frame{ scale, spacing0, detailCount, relocOn };
    UpdateProbeLights(c, frame, cam, indoor, sunC, skyC);
    FillProbeConstants(c, frame, cam, angular, toSun, sunC, skyC);

    RTDyn::UpdateGI(cmd, c.rigid);
    if (void* dst = s_consts[s_slot].Map()) {
        memcpy(dst, &c, sizeof(c));
        s_consts[s_slot].Flush();
        s_consts[s_slot].Unmap();
    } else {
        VK::Prof::ZoneEnd(cmd, zone);
        return;
    }

    // ---- first use: the atlases hold undefined memory ----------------------
    if (s_needClear) {
        // ⚠EXPLICIT stages, not the layout-derived overload. A layout transition IS
        // a write, and the derived form answers "compute storage read|write" for
        // GENERAL — which does not cover the transfer clear that follows, so the
        // clear raced the transition (SYNC-HAZARD-WRITE-AFTER-WRITE, caught 21-08).
        // A settings change can discard the contents while earlier frames still use the images.
        VK::ImageBarrier(cmd, s_irrImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VK::ImageBarrier(cmd, s_depImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const VkClearColorValue zero{};
        VkImageSubresourceRange rng{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCmdClearColorImage(cmd, s_irrImg, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
        vkCmdClearColorImage(cmd, s_depImg, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
        VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                          VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        s_needClear = false;
    }

    // Everything above is upkeep the preview needs too. From here on it is the
    // volume proper, which only runs when the volume is on and has a bubble.
    if (!Wanted() || !RTScene::Ready() || s_away) { VK::Prof::ZoneEnd(cmd, zone); return; }

    if (!PrepareProbeDescriptors(cmd, zone, c, frame, toSun, sunC, skyC)) return;

    const VkBuffer work = s_work.GetHandle();
    ScheduleProbes(cmd, work, c, frame, cam);
    DispatchProbes(cmd, work, frame, cam);

    s_unmeasured &= ~(1u << s_cascThisFrame);
    if (s_extraLevel) {
        if (s_cascThisFrame == indoor + 1u) s_parentReady = true;
        if (s_cascThisFrame == indoor) s_indoor.measured = true;
        if (s_localLevel && s_cascThisFrame == 0) s_local.measured = true;
    }

    // Storage writes -> sampled reads, both in GENERAL. The layout does not change,
    // so the derivation-from-layout barrier would be wrong here; state it.
    //
    // ⚠ STORAGE_WRITE is in the DESTINATION mask too, and that is about the world
    // radiance cache rather than the atlases: the probe trace above and the final
    // gather later this frame BOTH write the same cell table. Without it the two
    // dispatches are a write-after-write on one buffer with nothing between them —
    // exactly the class of hazard sync validation was turned on to find.
    VK::MemoryBarrier(cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    VK::Prof::ZoneEnd(cmd, zone);
}

}}  // namespace VK::DDGI
