// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

// xrRenderVulkan — final gather (step 4 of the RT arc). See vk_pass_gather.h.
#include "stdafx.h"
#include "vk_clustered.h"
#include "vk_pass_shadow.h"
#include "vk_light.h"
#include "vk_dlss.h"
extern int ps_r_sample_lamps, ps_r_clustered, ps_r_clustered_debug;
#include <chrono>
#include "vk_render_view.h"
#include "vk_pass_gather.h"
#include "vk_dlss.h"              // VK::Dlss::RayReconEnabled — RR owns the denoise when it runs
#include "vk_rt_dyn.h"
#include "vk_TreeManager.h"      // how far the wind moves the drawn leaves
#include "CRender_Vulkan.h"
#include "vk_rt_scene.h"        // the camera-local BVH the rays walk
#include "vk_rt_world.h"        // set 1 = the RT diffuse array (per-texel albedo + cutout alpha)
#include "vk_light.h"
#include "vk_ddgi.h"            // the probe field = the LAST fallback in the chain
#include "vk_wrc.h"             // ...and the world radiance cache, the link in front of it
#include "vk_descriptors.h"
#include "vk_shaders.h"
#include "vk_compute_util.h"
#include "vk_image.h"
#include "vk_barriers.h"
#include "vk_fullscreen.h"      // debug view: shared fullscreen pipeline skeleton
#include "vk_rendering.h"       // RenderingBuilder (the debug draw LOADs the scene colour)
#include "vk_volumetrics.h"      // the air reference reads the froxel medium
#include "vk_scene_color.h"     // SceneColor::Format
#include "vk_swapchain.h"       // m_DepthGeneration
#include "vk_pipeline_cache.h"
#include "vk_motionvec.h"       // temporal reprojection of the gather history
#include "vk_texture.h"          // the blue-noise tile is a tiny CVulkanTexture
#include "vk_gather_bluenoise.h" // GENERATED (_tools/gen_bluenoise.js): 64x64 RG tile
#include "vk_command_buffer.h"
#include "vk_profiler.h"
#include "vk_pass_context.h"    // FrameContext (the debug view draws into the scene colour)
#include "HW_Vulkan.h"

#include "../../xr_3da/device.h"

#include "vk_color_space.h"
extern int ps_r_gi_reference, ps_r_gi_stages, ps_r_gi_sequence;
extern int ps_r_ddgi_lights;
extern int ps_r_gi_balance;
extern int ps_r_gi_debug, ps_r_gi_patch;
extern Fvector ps_r_gi_patch_min, ps_r_gi_patch_max;
extern int   ps_r_gather;
extern int   ps_r_gather_rays;
extern float ps_r_gather_len;
extern int ps_r_gather_portals;
extern float ps_r_gather_dist;
extern float ps_r_gather_bias;
extern int   ps_r_gather_scale;
extern float ps_r_gather_temporal;
extern int   ps_r_gather_radius;
extern float ps_r_gather_plane;     // plane-aware depth weight (0 = as shipped)
extern float ps_r_gather_ffreject;  // k of the resolve's spatial sigma clip (0 = off)
extern float ps_r_gather_nrmw;      // exponent of the resolve's normal weight (0 = off)
extern int   ps_r_dlss_rr_raw;   // r_dlss_rr_raw — hand RR the raw rays instead of our filtered ones
extern int   ps_r_gather_foliage;
extern int   ps_r_gather_atest;       // how the cutout alpha test is answered — 0 exact, 1 solid, 2 probability, 3 coarse-mip coverage
extern float ps_r_gather_atest_cov;   // mode 2's accept probability
extern float ps_r_gather_atest_lod;   // mip floor for the exact test / mode 3's coverage read
extern float ps_r_gather_atest_dist;  // hits nearer than this keep the exact test
extern int   ps_r_gather_sh;     // r_gather_sh — publish the 2-band SH alongside the radiance
extern float ps_r_gather_sh_temporal;   // its own, longer history: direction moves slower than brightness
extern float ps_r_gather_light;
extern int   ps_r_gather_debug;
extern float ps_r_gather_scache_tol;  // its depth test, RELATIVE to distance (0.04 = 4%)
extern int   ps_r_gather_scache;      // 0 = no screen cache (lamps lit in the raster then cannot reach the gather)
extern float ps_r_gather_field_clamp;   // world-cache ceiling on the probe fallback: k x the cell's own shaded radiance (0 = off)

namespace VK { namespace GatherPass {

namespace {

constexpr u32      kFramesInFlight = CVulkanCommandManager::FRAMES_IN_FLIGHT;
constexpr VkFormat kFormat         = VK_FORMAT_R16G16B16A16_SFLOAT;   // rgb = irradiance, a = mean hit distance
// Linear view Z of the gather's own pixels, kept for ONE frame so the next frame's
// hits can be tested for visibility against it. R32F and not R16F on purpose: the
// test is a RELATIVE comparison against distances that run to 60 m, and half-float
// steps of 0.06 m out there would start rejecting hits that are genuinely visible.
constexpr VkFormat kDepthFormat    = VK_FORMAT_R32_SFLOAT;
constexpr VkFormat kGuideFormat    = VK_FORMAT_R32G32B32A32_SFLOAT;
// The 2-band SH's L1: one deviation vector per colour channel, and the three of
// them stacked vertically inside ONE RGBA16F image. Three separate images would
// have cost nine extra bindings across the trace, resolve and receiver sets (and
// a placeholder for each while the feature is off); one tiled image costs three.
constexpr u32      kSHTiles        = 3;

bool s_inited = false;
bool s_failed = false;
std::atomic<bool> s_building{false};    // the background job owns the pipelines and s_failed

// ---- targets ---------------------------------------------------------------
// All three live permanently in GENERAL: written as storage images by the two
// dispatches, sampled by the resolve, the debug view and the forward receivers.
// A per-frame layout round trip would buy nothing (the DDGI atlases take the
// same deal for the same reason).
VkImage       s_rawImg = VK_NULL_HANDLE;   VmaAllocation s_rawAlloc = nullptr;   VkImageView s_rawView = VK_NULL_HANDLE;
VkImage       s_resImg[2] = {};            VmaAllocation s_resAlloc[2] = {};     VkImageView s_resView[2] = {};
// The cache's own history pair: [parity] is written this frame, [parity^1] holds
// the previous frame's Z and is what the lookup tests against.
VkImage       s_dpImg[2] = {};             VmaAllocation s_dpAlloc[2] = {};      VkImageView s_dpView[2] = {};
// The bright hit every pixel remembers for the next frame (gather_guide.glsl).
VkImage       s_guideImg[2] = {};          VmaAllocation s_guideAlloc[2] = {};   VkImageView s_guideView[2] = {};
// The SH pair, in lockstep with the radiance above (raw + the same ping-pong).
// ⚠ 1x1 while r_gather_sh is off: a descriptor that is statically used by the
// shader has to point at a real image either way, and sizing it down is cheaper
// in code than a second binding path — at the price of a rebuild when the cvar
// flips, which is the same deal r_gather_scale already takes.
VkImage       s_shRawImg = VK_NULL_HANDLE; VmaAllocation s_shRawAlloc = nullptr;  VkImageView s_shRawView = VK_NULL_HANDLE;
VkImage       s_shResImg[2] = {};          VmaAllocation s_shResAlloc[2] = {};    VkImageView s_shResView[2] = {};
// ACCUMULATED FRAME COUNT per gather texel, on the same ping-pong as the radiance
// it describes. This is what turns the resolve's fixed EMA alpha into a progressive
// mean for young pixels — see the header of gather_resolve.comp.glsl. R32F rather
// than a byte format because STORAGE_IMAGE support for R8 is optional in Vulkan
// while R32_SFLOAT is mandatory, and the pair costs 4 MB at 1080p half-res.
VkImage       s_ageImg[2] = {};            VmaAllocation s_ageAlloc[2] = {};      VkImageView s_ageView[2] = {};
bool          s_shOn     = false;     // what the targets were BUILT for, not what the cvar says now
VkSampler     s_sampler  = VK_NULL_HANDLE;   // linear/clamp — the resolve and the receivers upsample through it
VkSampler     s_sampNear = VK_NULL_HANDLE;   // nearest/clamp — depth and the normal G-buffer are POINT data
VkExtent2D    s_extent  = {};
VkExtent2D    s_srcExtent = {};   // the scene extent the targets were sized from
u32           s_scale   = 0;      // the r_gather_scale the targets were sized with
u32           s_gen     = 0;
bool          s_needClear  = true;
bool          s_hasResult  = false;   // a frame has actually written s_resImg[s_cur]
bool          s_histValid  = false;   // ...and the OTHER one holds a usable history
u32           s_cur        = 0;       // which resolved image THIS frame writes
u32           s_frame      = ~0u;
u32           s_mvWarm     = 0;       // motion vectors are one frame stale here; warm up like SSAO does

// ---- screen-space radiance cache ------------------------------------------
// The matrix that rendered the frame s_dpImg[parity^1] and the prev-colour buffer
// belong to, plus WHICH frame that was.
//
// ⚠ THE FRAME NUMBER IS NOT BOOKKEEPING, IT IS THE GUARD. The cache is only valid
// if the history is EXACTLY one frame old: after a pause, a level load, a console
// toggle or any frame this pass sat out, the buffers still hold a plausible-looking
// image belonging to a different camera — and reprojecting into it would read
// confident, wrong radiance instead of falling back to the probes.
Fmatrix       s_prevVP;
u32           s_prevVPframe = 0;
bool          s_prevVPvalid = false;
// The camera that rendered the RESOLVED history, kept for the resolve's
// reprojection test: forward advance tells it where a static surface stood last
// frame, and the turn angle is what the depth tolerance has to absorb so a flick
// of the mouse does not read as "every pixel is a stranger".
Fvector       s_prevCamPos = {};
Fvector       s_prevCamDir = {};

// ---- pipelines -------------------------------------------------------------
VkDescriptorSetLayout s_gatherSetLayout = VK_NULL_HANDLE;
VkDescriptorPool      s_gatherPool      = VK_NULL_HANDLE;
VkDescriptorSet       s_gatherSets[2*kFramesInFlight] = {};
VkPipelineLayout      s_gatherPipeLayout = VK_NULL_HANDLE;
VkPipeline            s_lampSamples = VK_NULL_HANDLE;
VkPipeline            s_gatherPipe = VK_NULL_HANDLE;

VkDescriptorSetLayout s_resolveSetLayout = VK_NULL_HANDLE;
VkDescriptorPool      s_resolvePool      = VK_NULL_HANDLE;
VkDescriptorSet       s_resolveSets[kFramesInFlight * 2] = {};   // [slot*2 + parity]
VkPipelineLayout      s_resolvePipeLayout = VK_NULL_HANDLE;
VkPipeline            s_resolvePipe = VK_NULL_HANDLE;

VkDescriptorSetLayout s_dbgSetLayout = VK_NULL_HANDLE;
VkDescriptorPool      s_dbgPool      = VK_NULL_HANDLE;
VkDescriptorSet       s_dbgSets[2]   = {};                       // [parity]
VkPipelineLayout      s_dbgPipeLayout = VK_NULL_HANDLE;
VkPipeline            s_dbgPipe = VK_NULL_HANDLE;

// What each set currently points at. A bubble rebuild swaps the TLAS AND both
// geometry buffers at once, and a set an in-flight command buffer still
// references must not be rewritten under it — so rewrite only on a real change
// (the retire stamps in vk_rt_scene are what keep the OLD buffers alive long
// enough for that to be safe). Same rule as the RTAO / RTGI / DDGI passes.
struct BoundGather {
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    VkBuffer    verts = VK_NULL_HANDLE, mats = VK_NULL_HANDLE, alb = VK_NULL_HANDLE;
    VkBuffer    consts = VK_NULL_HANDLE, sh = VK_NULL_HANDLE;
    VkImageView irr = VK_NULL_HANDLE, dep = VK_NULL_HANDLE, cube = VK_NULL_HANDLE;
    VkImageView depth = VK_NULL_HANDLE, normal = VK_NULL_HANDLE, out = VK_NULL_HANDLE;
    VkImageView outSH = VK_NULL_HANDLE;
    VkImageView prevColor = VK_NULL_HANDLE, prevDepth = VK_NULL_HANDLE, outDepth = VK_NULL_HANDLE;
    VkBuffer    wrcConsts = VK_NULL_HANDLE, wrcCells = VK_NULL_HANDLE,
                wrcList = VK_NULL_HANDLE, wrcCtrl = VK_NULL_HANDLE, openings = VK_NULL_HANDLE;
    // A new image may get the view value of the one it replaces (u64 last: memcmp, no padding).
    u32 depthGen = 0, ssaoGen = 0; u64 probeGen = 0;
};
BoundGather s_boundGather[kFramesInFlight] = {};

// ---- BLUE NOISE (r_gather_bn) ----------------------------------------------
// 64x64 two-channel void-and-cluster tile, uploaded once and never touched
// again. It is NOT tracked in BoundGather on purpose: the view is fixed for the
// life of the pass, so it can never be the thing that makes a set stale.
//
// WHY A TILE AND NOT ANOTHER HASH. This pass draws ONE cosine ray per pixel, and
// its two sampling dimensions decide where that ray goes. Azimuth was on
// interleaved-gradient noise (good) and ELEVATION on a plain hash (white) - and
// elevation is the axis that decides "sky or geometry", which is nearly all of
// the variance. White noise there leaves LOW-FREQUENCY clumps, and a clump is
// exactly what neither a 5x5 bilateral nor a temporal filter nor DLSS can
// remove: they all attack high frequencies. Blue noise does not make one ray
// more accurate - it moves the SAME error into the band the rest of the chain
// is built to delete.
CVulkanTexture* s_blueNoise = nullptr;

struct BoundResolve {
    VkImageView depth = VK_NULL_HANDLE, raw = VK_NULL_HANDLE, hist = VK_NULL_HANDLE;
    VkImageView mv = VK_NULL_HANDLE, out = VK_NULL_HANDLE;
    VkImageView rawSH = VK_NULL_HANDLE, histSH = VK_NULL_HANDLE, outSH = VK_NULL_HANDLE;
    VkImageView histAge = VK_NULL_HANDLE, outAge = VK_NULL_HANDLE;
    VkImageView normal = VK_NULL_HANDLE;   // r_gather_nrmw — the denoiser's normal weight
    u32 depthGen = 0, ssaoGen = 0; u64 mvGen = 0;   // see BoundGather
};
BoundResolve s_boundResolve[kFramesInFlight * 2] = {};
VkImageView  s_boundDbg[2] = {};

// ⚠ Mirrors the PC block in gather.comp.glsl EXACTLY.
struct GatherPush {
    float camDir[4];      // xyz = ray at NDC zero, w = gather ray length (m)
    float camRightT[4];
    float camTopT[4];
    float zp[4];          // x = proj _33, y = proj _43, z = rays, w = normal bias (m)
    float res[4];         // xy = target size, zw = 1 / size
    float camPos[4];      // xyz = camera world position, w = view-distance cutoff (m)
    float params[4];      // x = packed R2 phases, y = TLAS cull mask, z = cache weight, w = cache depth tolerance
    float prevVP[16];     // previous frame's view-proj, row-major Fmatrix copied verbatim (same deal as motion_vec.frag)
    float sh[4];          // x = write the 2-band SH (r_gather_sh); y = blue noise; z = scache-by-enclosedness; w = the field's world-cache ceiling
    float atest[4];       // the cutout alpha-test mode (r_gather_atest) — goes straight into rtAtest, see rt_shade.glsl
    float wind[4];        // x = how far the wind can hold a leaf from its rest pose (m), yzw unused
};
static_assert(sizeof(GatherPush) == 224, "must match gather.comp's PC block");

struct ResolvePush {
    float zp[4];          // x = proj _33, y = proj _43, z = the SH channel is live, w reserved
    float res[4];
    float temporal[4];    // x = EMA alpha, y = MV valid, z = history valid, w = spatial radius
    float weights[4];     // x = hit-distance gate strength, y = plane-aware depth weight (see the shader),
                          // z = reprojection depth tolerance (0 = off), w = camera forward advance (m)
    float hist[4];        // x = progressive alpha on, y = the count it saturates at
};
static_assert(sizeof(ResolvePush) == 80, "must match gather_resolve.comp's PC block");

struct DebugPush {
    float params[4];      // x = mode, y = 1/screenW, z = 1/screenH, w = ray length (m)
    float age[4];         // x = the count mode 6 normalises against, 1/(1-alpha)
};

// Offline paired daylight capture. The reference has a private set per
// frame slot. It borrows the gather layout, never its cache or history.
VkPipeline lampPipe = VK_NULL_HANDLE;
// r_gi_patch 11: light scattered by the air, traced, next to the froxel volume.
VkPipeline airPipe = VK_NULL_HANDLE;
VkPipelineLayout airPipeLayout = VK_NULL_HANDLE;
VkDescriptorSetLayout airSetLayout = VK_NULL_HANDLE;
VkDescriptorPool airPool = VK_NULL_HANDLE;
VkDescriptorSet airSets[kFramesInFlight] = {};
VkPipeline refPipe = VK_NULL_HANDLE;
VkPipeline stagePipe = VK_NULL_HANDLE, stageResolve = VK_NULL_HANDLE;
bool refStages = false, refFirst = false;
int refPatch = 0;
Fvector patchLo{}, patchHi{};
VkBuffer refBuffer = VK_NULL_HANDLE;
VmaAllocation refMemory = nullptr;
void* refMapped = nullptr;
u32 refSamples = 0, refGoal = 0;
Fvector refCamera{}, refDirection{};

void ReleaseReference()
{
    if (refBuffer) {
        VK_DeviceWaitIdleLocked();
        vmaDestroyBuffer(VulkanHW.m_Allocator, refBuffer, refMemory);
        ps_r_gi_reference = 0;
    }
    refBuffer = VK_NULL_HANDLE;
    refMemory = nullptr;
    refMapped = nullptr;
    refSamples = refGoal = 0;
}

void PrepareReference()
{
    if (!ps_r_gi_reference && !refBuffer) return;
    const bool stages = ps_r_gi_stages != 0;
    const bool first = ps_r_gi_debug == 3 && !stages;
    const bool air = ps_r_gi_patch == 11, lamps = air || ps_r_gi_patch == 10;
    const int patch = lamps ? 0 : ps_r_gi_patch;
    const bool angular = patch == 3;
    const bool relief = patch >= 7;     // 7, 8: tilted facets against the directional Gather; 9: material colour
    // GP03 samples 9 x 5 x 9 locations, six directions and eight independent sets.
    constexpr u32 angularRecords = 9 * 5 * 9 * 6 * 8;
    const Fvector& lo = ps_r_gi_patch_min;
    const Fvector& hi = ps_r_gi_patch_max;
    if (patch && !relief && ((angular ? ps_r_gi_debug != 6 || stages ||
                    s_extent.width * s_extent.height < angularRecords : !first) ||
                  !(lo.x < hi.x && lo.y < hi.y && lo.z < hi.z))) {
        Msg("![VK Ref] patch requires debug 3 (angular: 6, >=19440 pixels), stages 0 and ordered bounds");
        ReleaseReference();
        ps_r_gi_reference = 0;
        return;
    }
    const VkDeviceSize bytes = VkDeviceSize(s_extent.width)*s_extent.height*(lamps ? 128 : stages ? 144 : 80);
    const Fvector& eye = RV().vCameraPosition;
    const Fvector& dir = RV().vCameraDirection;
    const u32 target = (u32(_max(256, ps_r_gi_reference))+7u) & ~7u;
    if (!ps_r_gi_reference || (ps_r_gi_debug && !first && !angular) || (relief && (ps_r_gi_debug || stages)) || ps_r_gi_balance != 1 || !ColorSpace::Active() ||
        (lamps ? (stages || ps_r_gi_debug || !DDGI::ReferenceLights()) : ps_r_ddgi_lights != 0) || bytes > 128u*1024u*1024u ||
        (stages && s_shOn) || (refBuffer && (ps_r_gi_patch != refPatch ||
        (patch && (!patchLo.similar(lo) || !patchHi.similar(hi))) ||
        first != refFirst || stages != refStages || target != refGoal || refCamera.distance_to(eye)>0.05f || refDirection.distance_to(dir)>0.005f))) {
        Msg("![VK Ref] cancelled: require stationary camera, linear, balance 1, debug 0 or first bounce (3/6 without stages), ddgi lights 0 unless patch 10, <=128 MiB, SH off for stages");
        ReleaseReference();
        ps_r_gi_reference = 0;
        return;
    }
    if (refSamples == target) {
        VK_DeviceWaitIdleLocked();
        string_path name;
        xr_sprintf(name, air ? "vddgi_ref_air_%u_%llu.bin" : lamps ? "vddgi_ref_lamps_%u_%llu.bin" : relief ? "vddgi_ref_relief_%u_%llu.bin" : angular ? "vddgi_direction_%u_%llu.bin" : (patch >= 4 && patch <= 6) ? "vddgi_receiver_%u_%llu.bin" : patch ? "vddgi_patch_%u_%llu.bin" : first ? "vddgi_first_%u_%llu.bin" : stages ? "vddgi_stages_%u_%llu.bin" : "vddgi_ref_%u_%llu.bin", target, (unsigned long long)GetTickCount64());
        if (vmaInvalidateAllocation(VulkanHW.m_Allocator, refMemory, 0, VK_WHOLE_SIZE) == VK_SUCCESS) {
            if (IWriter* out = FS.w_open("$app_data_root$", name)) {
                const u32 header[] = {lamps ? 0x3130504Cu : relief ? 0x31304C52u : angular ? 0x33305047u : patch == 6 ? 0x36305047u : patch == 5 ? 0x35305047u : patch == 4 ? 0x34305047u : patch == 2 ? 0x32305047u : patch ? 0x31305047u : first ? 0x31304246u : stages ? 0x31375347u : 0x31335450u, s_extent.width, s_extent.height, target};
                out->w(header, sizeof(header));
                if (patch && !relief) {
                    const float box[] = {patchLo.x,patchLo.y,patchLo.z,patchHi.x,patchHi.y,patchHi.z};
                    out->w(box, sizeof(box));
                }
                out->w(refMapped, angular ? angularRecords * 80u : (u32)bytes);
                FS.w_close(out);
                Msg("[VK Ref] saved %s", name);
            } else Msg("![VK Ref] cannot open %s",name);
        } else Msg("![VK Ref] host read failed");
        ReleaseReference();
        return;
    }
    if (!refBuffer) {
        refStages = stages;
        refFirst = first;
        refPatch = ps_r_gi_patch;
        patchLo = lo;
        patchHi = hi;
        if (stages && !stageResolve)
            stageResolve = VK::CreateComputePipeline("gather_resolve_stages.comp.spv",s_resolvePipeLayout,"Gather/Stages");
        if (stages && !stagePipe)
            stagePipe = VK::CreateComputePipeline("gather_reference_stages.comp.spv",s_gatherPipeLayout,"Gather/StagesPT");
        if (air && !airPipe) {
            constexpr auto kTex = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            if (!airPipeLayout && !(VK::MakeDescriptorSets({ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kTex, kTex, kTex, kTex }, kFramesInFlight,
                    airSetLayout, airPool, airSets, VK_SHADER_STAGE_COMPUTE_BIT, "Gather/Air") &&
                  (airPipeLayout = VK::MakePipelineLayout({ s_gatherSetLayout, RTWorld::TexSetLayout(), airSetLayout }, sizeof(GatherPush)))))
                Msg("![VK Ref] air layout failed");
            else airPipe = VK::CreateComputePipeline("gather_air.comp.spv",airPipeLayout,"Gather/AirPT");
        }
        if (lamps && !air && !lampPipe)
            lampPipe = VK::CreateComputePipeline("gather_lamps.comp.spv",s_gatherPipeLayout,"Gather/LampPT");
        if (!lamps && !stages && !refPipe)
            refPipe = VK::CreateComputePipeline("gather_reference.comp.spv",s_gatherPipeLayout,"Gather/Reference");
        VkBufferCreateInfo info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        info.size = bytes;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO;
        aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo mapped{};
        if ((stages ? (!stageResolve || !stagePipe) : air ? !airPipe : lamps ? !lampPipe : !refPipe) || vmaCreateBuffer(VulkanHW.m_Allocator,&info,&aci,&refBuffer,&refMemory,&mapped) != VK_SUCCESS ||
            !mapped.pMappedData) {
            Msg("![VK Ref] pipeline or buffer allocation failed");
            ReleaseReference();
            ps_r_gi_reference = 0;
            return;
        }
        refMapped = mapped.pMappedData;
        refCamera = eye;
        refDirection = dir;
        refGoal = target;
        Msg("[VK Ref] start %ux%u, %u spp, %s",s_extent.width,s_extent.height,target,angular ? "angular probe test" : first ? "first diffuse bounce" : "4 diffuse bounces");
    }
}

void ReferenceStep(VkCommandBuffer cmd, u32 slot, u32 parity, VkDescriptorSet texSet, GatherPush gp)
{
    if (!refBuffer) return;
    VkDescriptorSet set = s_gatherSets[kFramesInFlight+slot];
    // Bindings 0-10, the previous colour and 15, the cache constants: the path tracer reads
    // r_gi_escape from them, so without 15 it saw 0 and the reference never
    // followed the renderer's ray reach.
    VkCopyDescriptorSet copies[13]{};
    for (u32 i=0; i<13; ++i) {
        copies[i].sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
        copies[i].srcSet = s_gatherSets[slot];
        copies[i].dstSet = set;
        copies[i].srcBinding = copies[i].dstBinding = i < 11 ? i : i == 11 ? 12 : 15;
        copies[i].descriptorCount = 1;
    }
    vkUpdateDescriptorSets(VulkanHW.m_Device,0,nullptr,13,copies);
    VK::DescriptorWriter(set).StorageImage(11,s_resView[parity]).StorageImage(19,s_shResView[parity]).StorageBuffer(21,refBuffer).Flush();
    gp.zp[2] = float(refSamples);
    // Offline reference never reads the previous camera matrix.
    const bool air = refPatch == 11, lamps = air || refPatch == 10;
    gp.prevVP[3] = lamps ? 0.f : float(refPatch);
    if (lamps) {
        VK::DescriptorWriter(set).StorageBuffer(22,DDGI::ReferenceLights()).Flush();
        if (!refSamples || refSamples + 8 == refGoal) {
            const auto& f = VK::Lights::CollectFrame(RV().vCameraPosition);
            Msg("[LampList] %u %u",refSamples,f.count);
            for (u32 i = 0; i < f.count; ++i) {
                const auto& l = f.gpu[i];
                Msg("[LampRow] %u %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g",
                    i,l.pos[0],l.pos[1],l.pos[2],l.pos[3],l.color[0],l.color[1],l.color[2],l.color[3],
                    l.dir[0],l.dir[1],l.dir[2],l.dir[3]);
            }
        }
    } else if (refPatch) {
        gp.prevVP[0] = patchLo.x; gp.prevVP[1] = patchLo.y; gp.prevVP[2] = patchLo.z;
        gp.prevVP[4] = patchHi.x; gp.prevVP[5] = patchHi.y; gp.prevVP[6] = patchHi.z;
    }
    VK::MemoryBarrier(cmd,VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    if (air) VK::Vol::WriteAirReference(airSets[slot],slot);
    const VkDescriptorSet sets[] = {set,texSet,airSets[slot]};
    const VkPipelineLayout layout = air ? airPipeLayout : s_gatherPipeLayout;
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,refStages ? stagePipe : air ? airPipe : lamps ? lampPipe : refPipe);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,air ? 3 : 2,sets,0,nullptr);
    vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(gp),&gp);
    vkCmdDispatch(cmd,(s_extent.width+7)/8,(s_extent.height+7)/8,1);
    refSamples += 8;
    if (refSamples == refGoal)
        VK::MemoryBarrier(cmd,VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_HOST_BIT,VK_ACCESS_2_HOST_READ_BIT);
}

// A sparse screen grid, sampled every frame without per-frame host waits.
// Binding 11 is shared with stage capture, never used by both at once.
constexpr u32 seqFrames = 160, seqWidth = 128, seqHeight = 72;
constexpr u32 seqBytes = seqFrames * seqWidth * seqHeight * 8 * sizeof(float);
VkPipeline seqPipe = VK_NULL_HANDLE;
VkBuffer seqBuffer = VK_NULL_HANDLE;
VmaAllocation seqMemory = nullptr;
void* seqMapped = nullptr;
u32 seqIndex = 0, seqMode = 0, seqScale = 0;
struct SequenceStamp { double seconds; float eye[3], dir[3], sunBoost; u32 frame; };
static_assert(sizeof(SequenceStamp) == 40);
SequenceStamp stamps[seqFrames]{};

void EndSequence(bool save)
{
    if (seqBuffer) {
        VK_DeviceWaitIdleLocked();
        if (save && vmaInvalidateAllocation(VulkanHW.m_Allocator, seqMemory, 0, VK_WHOLE_SIZE) == VK_SUCCESS) {
            string_path name;
            xr_sprintf(name, "vddgi_seq_%llu.bin", (unsigned long long)GetTickCount64());
            if (IWriter* out = FS.w_open("$app_data_root$", name)) {
                const u32 header[] = {0x31515347u, seqWidth, seqHeight, seqFrames,
                                      s_extent.width, s_extent.height, seqMode, seqScale};
                out->w(header, sizeof(header));
                out->w(stamps, sizeof(stamps));
                out->w(seqMapped, seqBytes);
                FS.w_close(out);
                Msg("[VK Sequence] saved %s", name);
            } else Msg("![VK Sequence] file creation failed");
        } else Msg("![VK Sequence] interrupted or readback failed");
        vmaDestroyBuffer(VulkanHW.m_Allocator, seqBuffer, seqMemory);
    }
    seqBuffer = VK_NULL_HANDLE;
    seqMemory = nullptr;
    seqMapped = nullptr;
    seqIndex = 0;
    ps_r_gi_sequence = 0;
}

bool PrepareSequence(ResolvePush& rp)
{
    if (!ps_r_gi_sequence && !seqBuffer) return false;
    if (seqIndex == seqFrames) {
        EndSequence(true);
        return false;
    }
    if (!ps_r_gi_sequence || refBuffer || ps_r_gi_reference || ps_r_gi_debug || s_shOn ||
        s_extent.width < seqWidth || s_extent.height < seqHeight ||
        (seqBuffer && (seqMode != u32(ps_r_gi_sequence) || seqScale != s_scale))) {
        Msg("![VK Sequence] require fixed scalar Gather mode, no debug or reference");
        EndSequence(false);
        return false;
    }
    if (!seqBuffer) {
        if (!seqPipe)
            seqPipe = VK::CreateComputePipeline("gather_sequence.comp.spv", s_resolvePipeLayout, "Gather/Sequence");
        VkBufferCreateInfo info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        info.size = seqBytes;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO;
        aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo mapped{};
        if (!seqPipe || vmaCreateBuffer(VulkanHW.m_Allocator, &info, &aci, &seqBuffer, &seqMemory, &mapped) != VK_SUCCESS ||
            !mapped.pMappedData) {
            Msg("![VK Sequence] pipeline or allocation failed");
            EndSequence(false);
            return false;
        }
        seqMapped = mapped.pMappedData;
        seqMode = u32(ps_r_gi_sequence);
        seqScale = s_scale;
        Msg("[VK Sequence] start mode %u scale %u", seqMode, seqScale);
    }
    const auto& eye = RV().vCameraPosition;
    const auto& dir = RV().vCameraDirection;
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    stamps[seqIndex] = {t, {eye.x, eye.y, eye.z}, {dir.x, dir.y, dir.z}, 1.f, u32(RV().frameIndex)};
    // Scalar only: the SH integration coefficient is unused.
    rp.zp[3] = float(seqIndex + 1) * (seqMode == 2 ? -1.f : 1.f);
    return true;
}

void DestroyTargets()
{
    if (seqBuffer) EndSequence(false);
    ReleaseReference();
    if (VulkanHW.m_Device == VK_NULL_HANDLE) return;
    if (s_rawView) { vkDestroyImageView(VulkanHW.m_Device, s_rawView, nullptr); s_rawView = VK_NULL_HANDLE; }
    if (s_rawImg)  { VK::Vram::DestroyImage(VulkanHW.m_Allocator, s_rawImg, s_rawAlloc); s_rawImg = VK_NULL_HANDLE; s_rawAlloc = nullptr; }
    if (s_shRawView) { vkDestroyImageView(VulkanHW.m_Device, s_shRawView, nullptr); s_shRawView = VK_NULL_HANDLE; }
    if (s_shRawImg)  { VK::Vram::DestroyImage(VulkanHW.m_Allocator, s_shRawImg, s_shRawAlloc); s_shRawImg = VK_NULL_HANDLE; s_shRawAlloc = nullptr; }
    for (u32 i = 0; i < 2; ++i) {
        if (s_shResView[i]) { vkDestroyImageView(VulkanHW.m_Device, s_shResView[i], nullptr); s_shResView[i] = VK_NULL_HANDLE; }
        if (s_shResImg[i])  { VK::Vram::DestroyImage(VulkanHW.m_Allocator, s_shResImg[i], s_shResAlloc[i]); s_shResImg[i] = VK_NULL_HANDLE; s_shResAlloc[i] = nullptr; }
        if (s_resView[i]) { vkDestroyImageView(VulkanHW.m_Device, s_resView[i], nullptr); s_resView[i] = VK_NULL_HANDLE; }
        if (s_resImg[i])  { VK::Vram::DestroyImage(VulkanHW.m_Allocator, s_resImg[i], s_resAlloc[i]); s_resImg[i] = VK_NULL_HANDLE; s_resAlloc[i] = nullptr; }
        if (s_dpView[i])  { vkDestroyImageView(VulkanHW.m_Device, s_dpView[i], nullptr); s_dpView[i] = VK_NULL_HANDLE; }
        if (s_dpImg[i])   { VK::Vram::DestroyImage(VulkanHW.m_Allocator, s_dpImg[i], s_dpAlloc[i]); s_dpImg[i] = VK_NULL_HANDLE; s_dpAlloc[i] = nullptr; }
        if (s_guideView[i]) { vkDestroyImageView(VulkanHW.m_Device, s_guideView[i], nullptr); s_guideView[i] = VK_NULL_HANDLE; }
        if (s_guideImg[i])  { VK::Vram::DestroyImage(VulkanHW.m_Allocator, s_guideImg[i], s_guideAlloc[i]); s_guideImg[i] = VK_NULL_HANDLE; s_guideAlloc[i] = nullptr; }
        if (s_ageView[i]) { vkDestroyImageView(VulkanHW.m_Device, s_ageView[i], nullptr); s_ageView[i] = VK_NULL_HANDLE; }
        if (s_ageImg[i])  { VK::Vram::DestroyImage(VulkanHW.m_Allocator, s_ageImg[i], s_ageAlloc[i]); s_ageImg[i] = VK_NULL_HANDLE; s_ageAlloc[i] = nullptr; }
    }
    s_prevVPvalid = false;   // the Z history just went away with the targets
    s_extent = {}; s_srcExtent = {}; s_scale = 0; s_shOn = false;
    s_needClear = true; s_hasResult = false; s_histValid = false;
    for (auto& b : s_boundGather)  b = BoundGather{};
    for (auto& b : s_boundResolve) b = BoundResolve{};
    for (auto& v : s_boundDbg)     v = VK_NULL_HANDLE;
    ++s_gen;
}

}   // anon namespace

// ONE KNOB, and this is the definition the OTHER gates defer to (vk_ddgi,
// vk_rt_scene): asking for the gathered answer IS asking for the pass that
// produces it, so r_gather_light alone means the same thing as r_gather 1.
bool Wanted() { return ps_r_gather != 0 || ps_r_gather_light > 0.f; }

// vk_pass_ssao asks this before deciding whether to keep filling the prev-colour
// history. Deliberately does NOT require Enabled(): the capture happens at the end
// of the frame, and demanding a live bubble here would mean the first frame the
// gather comes up finds an empty history and the cache stays dark for one frame
// longer than it has to.
bool WantsPrevColor() { return Wanted(); }

static bool CreateResources()
{
    if (s_inited) return !s_failed;
    s_inited = true;

    if (!RTScene::Init()) { s_failed = true; return false; }   // no ray query on this device
    if (!g_ShaderManager) { s_failed = true; return false; }

    // Set 1 is the world's diffuse array, owned by vk_rt_world and shared with the
    // probe trace and the RT preview: one publication of the table, one place a
    // material slot can be wrong.
    const VkDescriptorSetLayout texLayout = RTWorld::TexSetLayout();
    if (texLayout == VK_NULL_HANDLE) {
        Msg("![VK Gather] no RT diffuse array (descriptor indexing?) — final gather disabled");
        s_failed = true; return false;
    }

    // 0 TLAS, 1 verts, 2 per-tri attributes, 3 albedo table, 4 DDGI constants,
    // 5/6 the probe atlases (the radiance cache a hit reads), 7 sky SH9, 8 sky
    // cube, 9 scene depth, 10 normal G-buffer, 11 the raw gather target,
    // 12 last frame's colour + 13 last frame's Z (the screen-space cache),
    // 14 this frame's Z (which becomes 13 next frame),
    // 15..18 the WORLD radiance cache (vk_wrc) — cache #2, between the two,
    // 19 the 2-band SH's L1 (r_gather_sh; 1x1 and unwritten while that is off),
    // 20 the blue-noise tile (r_gather_bn) - constant for the life of the pass.
    if (!VK::MakeDescriptorSets({ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 21 = DDGI opening table
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 22 = offline lamps
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 23-25 cluster list, grid and indices + output
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  // 26-27 bright hits to aim at (previous / this frame)
                                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },
                                2*kFramesInFlight, s_gatherSetLayout, s_gatherPool, s_gatherSets,
                                VK_SHADER_STAGE_COMPUTE_BIT, "Gather")) {
        s_failed = true; return false;
    }
    // 0 depth, 1 raw gather, 2 history, 3 motion vectors, 4 resolved target,
    // 5/6/7 the same three for the SH's L1 (raw, history, target),
    // 8/9 the accumulated frame count (previous / this frame) that drives the
    // progressive alpha — see the header of gather_resolve.comp.glsl.
    // 10 the NORMAL G-buffer (r_gather_nrmw): the spatial weight idTech 8's denoiser
    // has and ours did not. Same image and the same NEAREST sampler the trace reads
    // it through, so the resolve weights by the very normal each ray started from.
    if (!VK::MakeDescriptorSets({ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER }, // 11: first frame of stage capture only
                                kFramesInFlight * 2, s_resolveSetLayout, s_resolvePool, s_resolveSets,
                                VK_SHADER_STAGE_COMPUTE_BIT, "GatherResolve")) {
        s_failed = true; return false;
    }
    // 0 resolved, 1 raw, 2 the SH's L1, 3 the accumulated frame count (mode 6).
    if (!VK::MakeDescriptorSets({ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER },
                                2, s_dbgSetLayout, s_dbgPool, s_dbgSets,
                                VK_SHADER_STAGE_FRAGMENT_BIT, "GatherDbg")) {
        s_failed = true; return false;
    }

    // ⚠ 192 B is past the 128 B every Vulkan device is REQUIRED to offer (the
    // motion-vector pass already spends 144 for the same reason: a mat4 costs 64).
    // Desktop drivers give 256, but say so out loud rather than letting
    // vkCreatePipelineLayout fail with a validation message nobody reads.
    if (sizeof(GatherPush) > VulkanHW.Caps.maxPushConstantsSize) {
        Msg("![VK Gather] GatherPush %u B exceeds device maxPushConstantsSize %u B — final gather disabled",
            u32(sizeof(GatherPush)), VulkanHW.Caps.maxPushConstantsSize);
        s_failed = true; return false;
    }
    s_gatherPipeLayout  = VK::MakePipelineLayout({ s_gatherSetLayout, texLayout }, sizeof(GatherPush));
    s_resolvePipeLayout = VK::MakePipelineLayout({ s_resolveSetLayout }, sizeof(ResolvePush));
    s_dbgPipeLayout     = VK::MakePipelineLayout({ s_dbgSetLayout }, sizeof(DebugPush),
                                                 VK_SHADER_STAGE_FRAGMENT_BIT);
    if (!s_gatherPipeLayout || !s_resolvePipeLayout || !s_dbgPipeLayout) { s_failed = true; return false; }

    // Linear + clamp: the receivers bilinearly upsample this to full resolution,
    // and the resolve reads its own neighbourhood through it.
    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = 0.f;
    if (vkCreateSampler(VulkanHW.m_Device, &si, nullptr, &s_sampler) != VK_SUCCESS) {
        Msg("![VK Gather] sampler create failed"); s_failed = true; return false;
    }
    // ⚠ NEAREST for depth and the normal G-buffer. gbuffer_recon.glsl reconstructs
    // at the texel CENTRE on purpose (the prepass rasterized the depth there), and
    // a filtered tap would average two surfaces across every silhouette — which
    // puts a ray origin in mid-air at exactly the edges the gather exists to
    // darken. The normal tag (a = 1 / 0.5 / 0) would be interpolated into nonsense
    // for the same reason.
    si.magFilter = si.minFilter = VK_FILTER_NEAREST;
    if (vkCreateSampler(VulkanHW.m_Device, &si, nullptr, &s_sampNear) != VK_SUCCESS) {
        Msg("![VK Gather] point sampler create failed"); s_failed = true; return false;
    }

    // The blue-noise tile. A hard failure rather than a silent fallback: the
    // shader uses binding 20 statically, so a null view here would be a validation
    // error on every dispatch rather than a feature quietly switching off.
    s_blueNoise = xr_new<CVulkanTexture>();
    s_blueNoise->CreateFromData(kGatherBlueNoiseRG, kGatherBlueNoiseDim, kGatherBlueNoiseDim,
                                VK_FORMAT_R8G8_UNORM, sizeof(kGatherBlueNoiseRG));
    if (!s_blueNoise->IsValid() || s_blueNoise->GetView() == VK_NULL_HANDLE) {
        Msg("![VK Gather] blue-noise tile upload failed"); s_failed = true; return false;
    }

    return true;
}

bool Init()
{
    if (s_building.load() || !CreateResources()) return false;
    if (s_resolvePipe) return true;     // the job's last one; missing after StopBuilds() dropped the job

    const VkFormat sceneFormat = VK::SceneColor::Format();
    PipelineCache::RequestBuild(s_building, [sceneFormat] {
        VkShaderModule vs = g_ShaderManager->Load("tonemap.vert.spv");     // shared fullscreen triangle
        VkShaderModule fs = g_ShaderManager->Load("gather_debug.frag.spv");
        if (vs != VK_NULL_HANDLE && fs != VK_NULL_HANDLE)
            s_dbgPipe = Fullscreen::CreatePipeline(vs, fs, sceneFormat, s_dbgPipeLayout,
                                                   Fullscreen::OpaqueAttachment(), "GatherDbg");
        // A missing debug pipeline is not fatal — it only costs the preview.
        if (s_dbgPipe == VK_NULL_HANDLE) Msg("![VK Gather] debug view unavailable (gather_debug.frag.spv)");

        s_lampSamples = VK::CreateComputePipeline("lamp_sample.comp.spv", s_gatherPipeLayout, "Gather/Lamps");
        s_gatherPipe  = VK::CreateComputePipeline("gather.comp.spv",         s_gatherPipeLayout,  "Gather");
        s_resolvePipe = VK::CreateComputePipeline("gather_resolve.comp.spv", s_resolvePipeLayout, "GatherResolve");
        s_failed = !s_gatherPipe || !s_resolvePipe;
        Msg(s_failed ? "![VK Gather] compute pipeline create failed — final gather off"
                     : "[VK Gather] init OK (final gather: 1 ray/pixel into the probe field, denoise + temporal)");
    });
    return !s_building.load() && !s_failed;
}

bool Building() { return s_building.load(); }

void Destroy()
{
    if (VulkanHW.m_Device == VK_NULL_HANDLE) return;
    if (s_building.load()) PipelineCache::StopBuilds();
    DestroyTargets();
    if (s_sampler)  { vkDestroySampler(VulkanHW.m_Device, s_sampler, nullptr); s_sampler = VK_NULL_HANDLE; }
    if (s_sampNear) { vkDestroySampler(VulkanHW.m_Device, s_sampNear, nullptr); s_sampNear = VK_NULL_HANDLE; }
    if (seqPipe) { vkDestroyPipeline(VulkanHW.m_Device, seqPipe, nullptr); seqPipe = VK_NULL_HANDLE; }
    if (stagePipe) { vkDestroyPipeline(VulkanHW.m_Device, stagePipe, nullptr); stagePipe = VK_NULL_HANDLE; }
    if (stageResolve) { vkDestroyPipeline(VulkanHW.m_Device, stageResolve, nullptr); stageResolve = VK_NULL_HANDLE; }
    if (airPipe) { vkDestroyPipeline(VulkanHW.m_Device, airPipe, nullptr); airPipe = VK_NULL_HANDLE; }
    if (airPipeLayout) { vkDestroyPipelineLayout(VulkanHW.m_Device, airPipeLayout, nullptr); airPipeLayout = VK_NULL_HANDLE; }
    if (airPool) { vkDestroyDescriptorPool(VulkanHW.m_Device, airPool, nullptr); airPool = VK_NULL_HANDLE; }
    if (airSetLayout) { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, airSetLayout, nullptr); airSetLayout = VK_NULL_HANDLE; }
    if (lampPipe) { vkDestroyPipeline(VulkanHW.m_Device, lampPipe, nullptr); lampPipe = VK_NULL_HANDLE; }
    if (refPipe) { vkDestroyPipeline(VulkanHW.m_Device, refPipe, nullptr); refPipe = VK_NULL_HANDLE; }
    if (s_lampSamples) { vkDestroyPipeline(VulkanHW.m_Device, s_lampSamples, nullptr); s_lampSamples = VK_NULL_HANDLE; }
    if (s_gatherPipe)  { vkDestroyPipeline(VulkanHW.m_Device, s_gatherPipe, nullptr);  s_gatherPipe = VK_NULL_HANDLE; }
    if (s_resolvePipe) { vkDestroyPipeline(VulkanHW.m_Device, s_resolvePipe, nullptr); s_resolvePipe = VK_NULL_HANDLE; }
    if (s_dbgPipe)     { vkDestroyPipeline(VulkanHW.m_Device, s_dbgPipe, nullptr);     s_dbgPipe = VK_NULL_HANDLE; }
    if (s_gatherPipeLayout)  { vkDestroyPipelineLayout(VulkanHW.m_Device, s_gatherPipeLayout, nullptr);  s_gatherPipeLayout = VK_NULL_HANDLE; }
    if (s_resolvePipeLayout) { vkDestroyPipelineLayout(VulkanHW.m_Device, s_resolvePipeLayout, nullptr); s_resolvePipeLayout = VK_NULL_HANDLE; }
    if (s_dbgPipeLayout)     { vkDestroyPipelineLayout(VulkanHW.m_Device, s_dbgPipeLayout, nullptr);     s_dbgPipeLayout = VK_NULL_HANDLE; }
    if (s_gatherPool)  { vkDestroyDescriptorPool(VulkanHW.m_Device, s_gatherPool, nullptr);  s_gatherPool = VK_NULL_HANDLE; }
    if (s_resolvePool) { vkDestroyDescriptorPool(VulkanHW.m_Device, s_resolvePool, nullptr); s_resolvePool = VK_NULL_HANDLE; }
    if (s_dbgPool)     { vkDestroyDescriptorPool(VulkanHW.m_Device, s_dbgPool, nullptr);     s_dbgPool = VK_NULL_HANDLE; }
    if (s_gatherSetLayout)  { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_gatherSetLayout, nullptr);  s_gatherSetLayout = VK_NULL_HANDLE; }
    if (s_resolveSetLayout) { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_resolveSetLayout, nullptr); s_resolveSetLayout = VK_NULL_HANDLE; }
    if (s_dbgSetLayout)     { vkDestroyDescriptorSetLayout(VulkanHW.m_Device, s_dbgSetLayout, nullptr);     s_dbgSetLayout = VK_NULL_HANDLE; }
    if (s_blueNoise) { s_blueNoise->Destroy(); xr_delete(s_blueNoise); }
    for (auto& s : s_gatherSets)  s = VK_NULL_HANDLE;
    for (auto& s : s_resolveSets) s = VK_NULL_HANDLE;
    for (auto& s : s_dbgSets)     s = VK_NULL_HANDLE;
    s_inited = false; s_failed = false;
}

void OnLevelUnload()
{
    // The BVH and the probe field both describe a world that is going away; the
    // history describes it too, so it must not survive into the next level (a
    // reprojected stranger is worse than a cold start).
    s_hasResult = false;
    s_histValid = false;
    s_needClear = true;
    s_prevVPvalid = false;   // the screen cache's history belongs to the old world too
}

bool Enabled()
{
    // The volume is not optional: it IS this pass's radiance cache. Asking for the
    // gather without it would trace a million rays into a black field, which looks
    // exactly like a broken shader — so the gate names the dependency instead.
    return Wanted() && s_inited && !s_building.load() && !s_failed && s_rawImg != VK_NULL_HANDLE
        && RTScene::Ready() && DDGI::Enabled();
}

u32 LampDivisor() { return 2u * _max(1u, s_scale); }

bool SampleLamps()
{
    return s_shOn && ps_r_sample_lamps == 1 && ps_r_clustered && !ps_r_clustered_debug && Clustered::Ready()
        && Dlss::RayReconEnabled() && Enabled() && s_lampSamples
        && u64(s_srcExtent.width) * s_srcExtent.height + u64(s_extent.width)*s_extent.height <= Clustered::kReceiverCapacity;
}

bool EnsureTargets(VkExtent2D sceneExtent)
{
    if (!Wanted()) {
        if (s_rawImg) {
            VK_DeviceWaitIdleLocked();
            DestroyTargets();
        }
        return false;
    }
    if (!Init()) return false;

    // Advance the ping-pong ONCE per frame, and do it HERE rather than in Execute:
    // EnvLight::Update binds ResultView() for the colour pass before the prepass
    // even runs, so the view a receiver will sample has to be settled before then.
    if (s_frame != RV().frameIndex) {
        s_frame = RV().frameIndex;
        if (s_hasResult) { s_cur ^= 1; s_histValid = true; }
        static int previousPatch = 0;
        static int previousView = 0;
        static int previousBalance = 0;
        if (previousView != ps_r_gi_debug || previousBalance != ps_r_gi_balance ||
            ((ps_r_gi_debug == 3 || ps_r_gi_debug == 6) && previousPatch != ps_r_gi_patch)) {
            previousPatch = ps_r_gi_patch;
            previousBalance = ps_r_gi_balance;
            previousView = ps_r_gi_debug;
            s_prevVPvalid = false;
            s_histValid = false;
            Msg("[VK GI] r_gi_debug %d, reset Gather history", previousView);
        }
    }

    const u32 scale = u32(_max(0, _min(4, ps_r_gather_scale)));
    const u32 div = 2u * _max(1u, scale);
    VkExtent2D want{ _max(1u, sceneExtent.width / div), _max(1u, sceneExtent.height / div) };
    const bool shOn = ps_r_gather_sh != 0 && !ps_r_gi_debug;
    if (s_rawImg && want.width == s_extent.width && want.height == s_extent.height
        && shOn == s_shOn) {
        if (scale != s_scale) {
            // Adaptive and uniform half share storage, but not history.
            s_histValid = false;
            s_prevVPvalid = false;
            s_scale = scale;
        }
        return true;
    }

    // The old targets may still be referenced by frames in flight. This only runs
    // on a resize or a console change, so a full idle is the honest way to be safe.
    if (s_rawImg) VK_DeviceWaitIdleLocked();
    DestroyTargets();

    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
                                  | VK_IMAGE_USAGE_TRANSFER_DST_BIT;   // cleared on first use
    // 1x1 when the SH is off — see the note on s_shRawImg. Three tiles tall when on.
    const VkExtent2D shWant = shOn ? VkExtent2D{ want.width, want.height * kSHTiles }
                                   : VkExtent2D{ 1u, 1u };
    if (!VK::CreateImage2D(kFormat, want, usage, s_rawImg, s_rawAlloc, "Gather/raw") ||
        !VK::CreateImage2D(kFormat, want, usage, s_resImg[0], s_resAlloc[0], "Gather/res0") ||
        !VK::CreateImage2D(kFormat, want, usage, s_resImg[1], s_resAlloc[1], "Gather/res1") ||
        !VK::CreateImage2D(kDepthFormat, want, usage, s_dpImg[0], s_dpAlloc[0], "Gather/z0") ||
        !VK::CreateImage2D(kDepthFormat, want, usage, s_dpImg[1], s_dpAlloc[1], "Gather/z1") ||
        !VK::CreateImage2D(kGuideFormat, want, usage, s_guideImg[0], s_guideAlloc[0], "Gather/guide0") ||
        !VK::CreateImage2D(kGuideFormat, want, usage, s_guideImg[1], s_guideAlloc[1], "Gather/guide1") ||
        !VK::CreateImage2D(kDepthFormat, want, usage, s_ageImg[0], s_ageAlloc[0], "Gather/age0") ||
        !VK::CreateImage2D(kDepthFormat, want, usage, s_ageImg[1], s_ageAlloc[1], "Gather/age1") ||
        !VK::CreateImage2D(kFormat, shWant, usage, s_shRawImg, s_shRawAlloc, "Gather/shRaw") ||
        !VK::CreateImage2D(kFormat, shWant, usage, s_shResImg[0], s_shResAlloc[0], "Gather/sh0") ||
        !VK::CreateImage2D(kFormat, shWant, usage, s_shResImg[1], s_shResAlloc[1], "Gather/sh1")) {
        Msg("![VK Gather] target create failed (%ux%u) — final gather off", want.width, want.height);
        DestroyTargets();
        return false;
    }
    s_rawView    = VK::CreateImageView(s_rawImg, kFormat);
    s_resView[0] = VK::CreateImageView(s_resImg[0], kFormat);
    s_resView[1] = VK::CreateImageView(s_resImg[1], kFormat);
    s_dpView[0]  = VK::CreateImageView(s_dpImg[0], kDepthFormat);
    s_dpView[1]  = VK::CreateImageView(s_dpImg[1], kDepthFormat);
    s_guideView[0] = VK::CreateImageView(s_guideImg[0], kGuideFormat);
    s_guideView[1] = VK::CreateImageView(s_guideImg[1], kGuideFormat);
    s_ageView[0] = VK::CreateImageView(s_ageImg[0], kDepthFormat);
    s_ageView[1] = VK::CreateImageView(s_ageImg[1], kDepthFormat);
    s_shRawView    = VK::CreateImageView(s_shRawImg, kFormat);
    s_shResView[0] = VK::CreateImageView(s_shResImg[0], kFormat);
    s_shResView[1] = VK::CreateImageView(s_shResImg[1], kFormat);
    if (!s_rawView || !s_resView[0] || !s_resView[1] || !s_dpView[0] || !s_dpView[1]
        || !s_ageView[0] || !s_ageView[1] || !s_guideView[0] || !s_guideView[1]
        || !s_shRawView || !s_shResView[0] || !s_shResView[1]) { DestroyTargets(); return false; }

    s_extent    = want;
    s_srcExtent = sceneExtent;
    s_scale     = scale;
    s_shOn      = shOn;
    s_cur = 0; s_hasResult = false; s_histValid = false; s_needClear = true;
    s_prevVPvalid = false;
    // The SH triples the RGBA16F footprint when it is on (three tiles x three
    // images), so it is named separately rather than folded into one number.
    Msg("[VK Gather] targets %ux%u (1/%u of %ux%u), %.1f MB%s",
        want.width, want.height, div, sceneExtent.width, sceneExtent.height,
        double(want.width) * want.height
            * (8.0 * 3.0 + 4.0 * 4.0 + 16.0 * 2.0 + (shOn ? 8.0 * 3.0 * double(kSHTiles) : 0.0)) / (1024.0 * 1024.0),
        shOn ? " (2-band SH on)" : "");
    return true;
}

VkImageView ResultView() { return (s_hasResult && s_resView[s_cur]) ? s_resView[s_cur] : VK_NULL_HANDLE; }
VkExtent2D  Extent()     { return s_extent; }
// ⚠ Gated on s_shOn, which is what the targets were BUILT with — not on the cvar.
// Between the frame the cvar changes and the frame EnsureTargets rebuilds, the
// image is still 1x1, and a receiver told to read directions out of it would be
// reading one texel stretched over the frame.
VkImageView SHResultView()
{
    return (s_hasResult && s_shOn && s_shResView[s_cur]) ? s_shResView[s_cur] : VK_NULL_HANDLE;
}
VkSampler   GetSampler() { return s_sampler; }
u32         Generation() { return s_gen; }

float Weight()
{
    if (!s_hasResult || !Enabled()) return 0.f;
    return _max(0.f, _min(1.f, ps_r_gather_light));
}

// ---- WHY THE PASS IS NOT RUNNING, SAID OUT LOUD ---------------------------
// ⚠⚠ EIGHT GATES CAN CLOSE THIS PASS AND ALL BUT ONE USED TO DO IT IN SILENCE.
// That is worse here than in most passes, because the probe lattice keeps
// answering when the gather stops: the room still lights up and still reacts to
// where the player stands, it just goes FLAT — no light through a window, no
// bounce, no contact darkening. A dead gather and a merely subtle one are the
// SAME SCREENSHOT, so the failure reaches a person as "the GI got worse" rather
// than as a log line. It cost a session; hence this.
//
// ⭐⭐ IT IS A SEPARATE ENTRY POINT ON PURPOSE. Pass_World cannot simply call
// Execute every frame — it has to put the depth into SHADER_READ first, and
// paying two layout transitions a frame for a pass the player switched off is not
// free. So the CHEAP half of the gate (`Wanted`, pure user intent) stays at the
// call site and the EXPENSIVE, IMPLICIT half lives here, where it can name itself.
// ⚠ A gate duplicated at a call site is a gate that can skip the pass without
// entering it, which is exactly how the normal-G-buffer failure stayed invisible.
//
// Returns true when the pass must not run. Prints on CHANGE, not per frame —
// including the recovery, because "it started working again" is half a diagnosis.
bool ReportGate(VkImageView depthView, VkImageView normalView)
{
    const char* why = nullptr;
    if      (!Wanted())                     why = "r_gather 0 and r_gather_light 0 (see r_gi)";
    else if (s_building.load() || WRC::Building() || DDGI::Building()) why = "the pipelines are still being built";
    else if (!s_inited || s_failed)         why = "init failed";
    else if (s_rawImg == VK_NULL_HANDLE)    why = "no targets";
    else if (!RTScene::Ready())             why = "the BVH bubble is not built (RTScene not ready)";
    else if (!DDGI::Enabled())              why = "the probe volume is off (r_ddgi) — it IS this pass's radiance cache";
    else if (depthView == VK_NULL_HANDLE)   why = "no prepass depth";
    else if (normalView == VK_NULL_HANDLE)  why = "no normal G-buffer — it belongs to the SSAO pass (r_ssao)";
    else if (s_extent.width == 0)           why = "the targets have no extent";

    static const char* s_lastWhy = "";      // a literal no branch above can produce
    if (why != s_lastWhy) {
        s_lastWhy = why;
        if (why) Msg("![VK Gather] NOT RUNNING: %s", why);
        else     Msg("[VK Gather] running again");
    }
    return why != nullptr;
}

void Execute(VkCommandBuffer cmd, VkExtent2D sceneExtent, VkImageView depthView,
             VkImageView normalView, const ProjTerms& pt, const Fmatrix& viewProj)
{
    if (ReportGate(depthView, normalView)) return;

    const VkAccelerationStructureKHR tlas = RTDyn::GITLAS();
    const VkBuffer verts = RTScene::VertexBuffer();
    const VkBuffer mats  = RTScene::MaterialBuffer();
    const VkBuffer alb   = RTScene::AlbedoBuffer();
    const VkDescriptorSet texSet = RTWorld::TexSet();
    const VkBuffer    openings = DDGI::OpeningBuffer();
    const VkBuffer    ddgiC = DDGI::ConstsBuffer();
    const VkImageView irrV  = DDGI::IrradianceView();
    const VkImageView depV  = DDGI::DistanceView();
    const VkSampler   ddgiS = DDGI::GetSampler();
    VkBuffer    shBuf = VK_NULL_HANDLE;
    VkImageView cubeV = VK_NULL_HANDLE;
    VkSampler   cubeS = VK_NULL_HANDLE;
    DDGI::SkyInputs(shBuf, cubeV, cubeS);   // the SAME sky the probe rays integrate
    // The world radiance cache. Its buffers are created and maintained by vk_wrc
    // inside DDGI::Update, which runs earlier in this frame; this pass only reads
    // them (and marks the cells its rays want). The shader declares all four
    // unconditionally, so a null is not a duller frame — it is an invalid set.
    const VkBuffer wrcConsts = WRC::ConstsBuffer();
    const VkBuffer wrcCells  = WRC::CellsBuffer();
    const VkBuffer wrcList   = WRC::ListBuffer();
    const VkBuffer wrcCtrl   = WRC::CtrlBuffer();
    if (!tlas || !verts || !mats || !alb || !texSet || !ddgiC || !irrV || !depV || !ddgiS ||
        !shBuf || !cubeV || !cubeS || !wrcConsts || !wrcCells || !wrcList || !wrcCtrl) {
        // Silence would read as "the shader is broken". Each missing piece has its
        // own cause, so name it once rather than leaving the pass quietly idle.
        static bool s_warned = false;
        if (!s_warned) {
            s_warned = true;
            Msg("![VK Gather] idle: tlas=%s geom=%s tex=%s ddgi=%s sky=%s wrc=%s",
                tlas ? "ok" : "MISSING", (verts && mats && alb) ? "ok" : "MISSING",
                texSet ? "ok" : "MISSING", (ddgiC && irrV && depV) ? "ok" : "MISSING",
                (shBuf && cubeV) ? "ok" : "MISSING",
                (wrcConsts && wrcCells && wrcList && wrcCtrl) ? "ok" : "MISSING");
        }
        return;
    }

    // Keep the view budget stable between BLAS rebuilds. Subtracting the
    // whole camera displacement treated every surface as directly ahead of
    // the motion, dropping even nearby rooms to probes. The shader checks
    // each biased ray origin against the current static coverage instead.
    const float rayLen = _max(0.5f, ps_r_gather_len);
    const Fvector& anchor = RTScene::Anchor();
    const float drift = RV().vCameraPosition.distance_to(anchor);
    const float safe = _max(0.f, RTScene::Coverage() * 0.85f - rayLen);
    const float cutoff = drift < RTScene::Coverage() ? _min(ps_r_gather_dist, safe) : 0.f;
    // The sixth gate, and the quietest of the lot: it depends on the BUBBLE and on
    // how far the player has walked from its anchor, so it can close in the middle
    // of a run with nothing on screen to say so — walk far enough from the anchor
    // and the gather simply stops, leaving the flat lattice behind.
    // ⚠ It is also the one that a large r_gather_len can close by itself, which is
    // why all four numbers are printed and not just the verdict.
    static int s_lastCut = -1;
    if (cutoff <= 1.f) {
        const int k = int(cutoff * 10.f);
        if (s_lastCut != k) {
            s_lastCut = k;
            Msg("![VK Gather] NOT RUNNING: no room for a ray — bubble %.1f m, drift from anchor %.1f m, "
                "ray %.1f m => cutoff %.1f m (needs > 1)", RTScene::Coverage(), drift, rayLen, cutoff);
        }
        return;
    }
    if (s_lastCut != -1) {
        s_lastCut = -1;
        Msg("[VK Gather] room for a ray again — bubble %.1f m, drift %.1f m => cutoff %.1f m",
            RTScene::Coverage(), drift, cutoff);
    }

    const u32 slot   = CommandManager.GetCurrentFrame() % kFramesInFlight;
    const u32 parity = s_cur & 1u;
    const u32 rIdx   = slot * 2u + parity;

    const int zone = VK::Prof::ZoneBegin(cmd, "World/Gather");

    // ---- first use: the targets hold undefined memory ----------------------
    if (s_needClear) {
        // ⚠ EXPLICIT stages, not the layout-derived overload: a layout transition IS
        // a write, and the derived form answers "compute storage read|write" for
        // GENERAL, which does not cover the transfer clear that follows (the exact
        // WRITE_AFTER_WRITE sync validation caught in the DDGI atlases).
        const VkImage imgs[12] = { s_guideImg[0], s_guideImg[1], s_rawImg, s_resImg[0], s_resImg[1], s_dpImg[0], s_dpImg[1],
                                   s_ageImg[0], s_ageImg[1],
                                   s_shRawImg, s_shResImg[0], s_shResImg[1] };
        for (VkImage img : imgs)
            VK::ImageBarrier(cmd, img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                             VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const VkClearColorValue zero{};
        VkImageSubresourceRange rng{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        for (VkImage img : imgs)
            vkCmdClearColorImage(cmd, img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
        VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                          VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        s_needClear = false;
    }

    // ---- screen-space radiance cache ---------------------------------------
    // Three things must all hold, and each fails differently:
    //  * the history buffer exists at all (r_ssao off ⇒ no capture, no cache);
    //  * it is EXACTLY one frame old — see the note on s_prevVPframe.
    // Anything short of that leaves the weight at 0, and the shader then reads the
    // probe field exactly as it did before this cache existed.
    const VkImageView prevColorView = SSAOPass::GetPrevColorView();
    // The same 10 m camera cut as DLSS. After a teleport or a skipped
    // Gather frame, neither the old screen cache nor the temporal result
    // represents the previous view. Depth coincidence cannot validate it.
    constexpr float cutDistanceSq = 10.f * 10.f;
    const bool continuous = s_prevVPvalid && RV().frameIndex == s_prevVPframe + 1
        && RV().vCameraPosition.distance_to_sqr(s_prevCamPos) <= cutDistanceSq;
    if (!continuous || !DDGI::Settled())
        s_histValid = false;
    const bool cacheLive = prevColorView != VK_NULL_HANDLE && continuous;
    const float cacheW    = cacheLive && ps_r_gather_scache ? 1.f : 0.f;
    // A statically used descriptor must point at a real image even when it is never
    // sampled — the resolved target is the same trick the motion-vector bind uses.
    const VkImageView   pcView   = prevColorView ? prevColorView : s_resView[0];
    const VkImageLayout pcLayout = prevColorView ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                 : VK_IMAGE_LAYOUT_GENERAL;

    // ---- descriptors -------------------------------------------------------
    {
        BoundGather want{ tlas, verts, mats, alb, ddgiC, shBuf, irrV, depV, cubeV,
                          depthView, normalView, s_rawView, s_shRawView,
                          pcView, s_dpView[parity ^ 1u], s_dpView[parity],
                          wrcConsts, wrcCells, wrcList, wrcCtrl, openings,
                          Swapchain.m_DepthGeneration, SSAOPass::Generation(), DDGI::Generation() };
        if (memcmp(&s_boundGather[slot], &want, sizeof(want)) != 0) {
            VkWriteDescriptorSetAccelerationStructureKHR asInfo{};
            asInfo.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
            asInfo.accelerationStructureCount = 1;
            asInfo.pAccelerationStructures    = &tlas;
            VkWriteDescriptorSet asWrite{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
            asWrite.pNext = &asInfo;
            asWrite.dstSet = s_gatherSets[slot];
            asWrite.dstBinding = 0;
            asWrite.descriptorCount = 1;
            asWrite.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            vkUpdateDescriptorSets(VulkanHW.m_Device, 1, &asWrite, 0, nullptr);

            // The probe atlases live in GENERAL permanently; the prefiltered sky cube
            // is left in SHADER_READ_ONLY by vk_ibl, like every other consumer of it.
            VK::DescriptorWriter(s_gatherSets[slot])
                .StorageBuffer(1, verts)
                .StorageBuffer(2, mats)
                .StorageBuffer(3, alb)
                .UniformBuffer(4, ddgiC)
                .ImageSampler(5, irrV, ddgiS, VK_IMAGE_LAYOUT_GENERAL)
                .ImageSampler(6, depV, ddgiS, VK_IMAGE_LAYOUT_GENERAL)
                .StorageBuffer(7, shBuf)
                .ImageSampler(8, cubeV, cubeS)
                .ImageSampler(9, depthView, s_sampNear)
                .ImageSampler(10, normalView, s_sampNear)
                .StorageImage(11, s_rawView)
                // ⚠ NEAREST for the Z history, LINEAR for the colour. Filtering a
                // depth across a silhouette invents a surface halfway between two,
                // and the cache would then accept a hit that neither of them shows.
                .ImageSampler(12, pcView, s_sampler, pcLayout)
                .ImageSampler(13, s_dpView[parity ^ 1u], s_sampNear, VK_IMAGE_LAYOUT_GENERAL)
                .StorageImage(14, s_dpView[parity])
                .UniformBuffer(15, wrcConsts)
                .StorageBuffer(16, wrcCells)
                .StorageBuffer(17, wrcList)
                .StorageBuffer(18, wrcCtrl)
                .StorageImage(19, s_shRawView)
                .ImageSampler(20, s_blueNoise->GetView(), s_blueNoise->GetSampler())
                .StorageBuffer(21, openings ? openings : verts)
                .StorageImage(26, s_guideView[parity ^ 1u])
                .StorageImage(27, s_guideView[parity])
                .Flush();
            s_boundGather[slot] = want;
        }
    }

    const bool  mvLive = MotionVec::Enabled() && MotionVec::GetResultView() != VK_NULL_HANDLE;
    // The cut's own vectors arrive one frame late. Skip those too.
    if (mvLive && continuous) { if (s_mvWarm < 4) ++s_mvWarm; } else s_mvWarm = 0;
    // ⚠ ONE FRAME STALE, ON PURPOSE. MotionVec::Execute runs after the world pass,
    // so what is bound here is the PREVIOUS frame's motion — the same deal
    // vk_pass_ssao takes for its own temporal, and the same warm-up counter.
    const bool  mvReady = s_histValid && (s_mvWarm >= 2);
    // The placeholder is never sampled when !mvReady, but a statically used
    // descriptor still has to point at a real, readable image.
    const VkImageView mvView = mvReady ? MotionVec::GetResultView() : s_resView[parity ^ 1u];
    const VkSampler   mvSamp = mvReady ? MotionVec::GetSampler() : s_sampler;
    const VkImageLayout mvLayout = mvReady ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
    {
        BoundResolve want{ depthView, s_rawView, s_resView[parity ^ 1u], mvView, s_resView[parity],
                           s_shRawView, s_shResView[parity ^ 1u], s_shResView[parity],
                           s_ageView[parity ^ 1u], s_ageView[parity], normalView,
                           Swapchain.m_DepthGeneration, SSAOPass::Generation(), MotionVec::Generation() };
        if (memcmp(&s_boundResolve[rIdx], &want, sizeof(want)) != 0) {
            VK::DescriptorWriter(s_resolveSets[rIdx])
                .ImageSampler(0, depthView, s_sampNear)
                .ImageSampler(1, s_rawView, s_sampler, VK_IMAGE_LAYOUT_GENERAL)
                .ImageSampler(2, s_resView[parity ^ 1u], s_sampler, VK_IMAGE_LAYOUT_GENERAL)
                .ImageSampler(3, mvView, mvSamp, mvLayout)
                .StorageImage(4, s_resView[parity])
                // ⚠ LINEAR on the SH history for the same reason as the radiance's:
                // the temporal tap is reprojected and lands between texels. The
                // shader keeps that filter half a texel inside its tile so it can
                // never blend one colour channel's direction into the next.
                .ImageSampler(5, s_shRawView, s_sampler, VK_IMAGE_LAYOUT_GENERAL)
                .ImageSampler(6, s_shResView[parity ^ 1u], s_sampler, VK_IMAGE_LAYOUT_GENERAL)
                .StorageImage(7, s_shResView[parity])
                // ⚠ NEAREST on the count, LINEAR on the radiance it travels with.
                // Filtering a sample count across a disocclusion edge would average
                // a settled 12 with a fresh 1 and hand the young side of the edge a
                // confidence it never earned — the exact thing the counter exists
                // to withhold.
                .ImageSampler(8, s_ageView[parity ^ 1u], s_sampNear, VK_IMAGE_LAYOUT_GENERAL)
                .StorageImage(9, s_ageView[parity])
                // ⚠ NEAREST, the same sampler the trace reads this image through: a
                // filtered normal on a silhouette is a direction no surface has, and
                // the weight would then reject BOTH sides of the edge.
                .ImageSampler(10, normalView, s_sampNear)
                .Flush();
            s_boundResolve[rIdx] = want;
        }
    }

    // ---- gather ------------------------------------------------------------
    // Two independent R2 increments (1/g, 1/g^2 for the plastic constant g).
    // Unsigned wrap performs the modulo before conversion to float, even in
    // long sessions. Pack the top 12 bits of each phase exactly in one float.
    const u32 frame = u32(RV().frameIndex);
    const u32 azimuth = (frame * 0xc13fa9a9u) >> 20;
    const u32 radial = (frame * 0x91e10da6u) >> 20;

    GatherPush gp{};
    // Invert the raster shift once, as in the RT AO ray basis.
    Fvector centre = pt.dir;
    centre.mad(pt.right, -RV().jitterX * pt.tanX);
    centre.mad(pt.top,   -RV().jitterY * pt.tanY);
    gp.camDir[0] = centre.x; gp.camDir[1] = centre.y; gp.camDir[2] = centre.z; gp.camDir[3] = rayLen;
    gp.camRightT[0] = pt.right.x * pt.tanX; gp.camRightT[1] = pt.right.y * pt.tanX;
    gp.camRightT[2] = pt.right.z * pt.tanX; gp.camRightT[3] = anchor.z;
    gp.camTopT[0]   = pt.top.x * pt.tanY;   gp.camTopT[1]   = pt.top.y * pt.tanY;
    gp.camTopT[2]   = pt.top.z * pt.tanY;   gp.camTopT[3]   = safe;
    gp.zp[0] = pt.p33;
    gp.zp[1] = pt.p43;
    gp.zp[2] = float(_max(1, _min(8, ps_r_gather_rays)));
    gp.zp[3] = ps_r_gather_bias;
    // Reuse the two tangent lanes and derive dimensions from outGather
    // in the shader to keep the push constant layout.
    gp.res[0] = anchor.x; gp.res[1] = anchor.y;
    gp.res[2] = 1.f / float(s_extent.width); gp.res[3] = 1.f / float(s_extent.height);
    gp.camPos[0] = RV().vCameraPosition.x;
    gp.camPos[1] = RV().vCameraPosition.y;
    gp.camPos[2] = RV().vCameraPosition.z;
    gp.camPos[3] = cutoff;
    gp.params[0] = float(azimuth | (radial << 12));
    // 0x01 = the opaque world, 0x02 = the alpha-tested cutouts (vk_rt_scene tags the
    // two structures). The forest is ~99% of the cutout triangles and every one of
    // them asks a texture on the way through, so dropping it is the one lever that
    // changes the cost of this pass by an order of magnitude.
    gp.params[1] = ps_r_gather_foliage ? 3.f : 1.f;
    gp.params[2] = ps_r_gi_debug ? 0.f : cacheW;
    gp.params[3] = _max(0.005f, _min(0.25f, ps_r_gather_scache_tol));
    // Row-major Fmatrix copied verbatim; the shader's mat4 reads it as the
    // transpose, which is what makes `prevVP * vec4(world,1)` the right order.
    // Same convention as motion_vec.frag — deliberately, so the two reprojections
    // cannot drift apart.
    std::memcpy(gp.prevVP, &s_prevVP, sizeof(gp.prevVP));
    // s_shOn, not the cvar: the shader writes into whatever this frame's targets
    // are, and those follow the rebuild rather than the console.
    // Negative means scalar adaptive Gather. SH and debug need all lanes.
    const bool adaptive = s_scale == 0 && !s_shOn && !ps_r_gi_debug;
    gp.sh[0] = s_shOn ? 1.f : (adaptive ? -1.f : 0.f);
    // Blue-noise tile (1) instead of the old IGN + white hash (0).
    gp.sh[1] = openings && ps_r_gather_portals ? 2.f : 1.f; // 2 also enables opening proposals
    // How much a point's enclosedness weights the screen
    // cache OUT of its hit chain. The cache returns raw-albedo raster pixels, the
    // rest of the chain carries the reflectance compensation — indoors the two
    // disagree by the whole boost, and the cache side is a darkness feedback loop
    // (measured 27-08, see the note at the cache blend in gather.comp).
    gp.sh[2] = 1.f;
    // r_gather_field_clamp: where the field prints straight to the pixel (past the
    // view cutoff or the static coverage boundary, and at
    // hits with no shaded cell), cap it at k x the world cache's own answer for
    // that surface. The cells are dark inside rooms no lattice resolves; outdoors
    // they carry direct sun on top and the cap never fires. 0 = off.
    gp.sh[3] = _max(0.f, ps_r_gather_field_clamp);
    // r_gather_atest — see the modes in vk_console_min.cpp and rt_shade.glsl. Modes
    // 1..3 CHANGE THE PICTURE (a solid or a stochastic canopy), which is exactly
    // what the profiler holds them for; only 0 is the shipped answer.
    gp.atest[0] = float(_max(0, _min(3, ps_r_gather_atest)));
    gp.atest[1] = _max(0.f, _min(1.f, ps_r_gather_atest_cov));
    gp.atest[2] = _max(0.f, _min(6.f, ps_r_gather_atest_lod));
    gp.atest[3] = _max(0.f, ps_r_gather_atest_dist);
    gp.wind[0] = RImplementation.Trees ? RImplementation.Trees->WindReach() : 0.f;

    if (SampleLamps()) {
        const int zone = VK::Prof::ZoneBegin(cmd, "Gather/Lamps");
        VK::DescriptorWriter(s_gatherSets[slot])
            .StorageBuffer(23, Clustered::GetLightsHandle(slot), Clustered::GetLightsRange(), Clustered::GetLightsOffset(slot))
            .StorageBuffer(24, Clustered::GetGridHandle())
            .StorageBuffer(25, Clustered::GetIndicesHandle()).Flush();
        const auto gz = Clustered::DeriveGridZ(pt);
        GatherPush lp = gp;
        lp.prevVP[0] = gz.sliceScale; lp.prevVP[1] = gz.sliceBias; lp.prevVP[2] = gz.nearZ;
        lp.prevVP[4] = Clustered::kGridX; lp.prevVP[5] = Clustered::kGridY;
        lp.prevVP[6] = Clustered::kGridZ; lp.prevVP[7] = Clustered::kMaxPerCluster;
        // Mirror the UBO's sixteen shadow assignments. Never sample a mapped light.
        const auto& lamps = Lights::CollectFrame(RV().vCameraPosition);
        u32 mapped = 0;
        for (u32 i = 0; i < lamps.count && i < 16; ++i)
            if (SpotShadow_TileOfLight(lamps.src[i]) >= 0 || PointShadow_CubeOfLight(lamps.src[i]) >= 0)
                mapped |= 1u << i;
        lp.prevVP[8] = float(mapped);
        lp.prevVP[9] = float(sceneExtent.width * sceneExtent.height);
        lp.prevVP[10] = float(s_extent.width);
        lp.prevVP[11] = float(s_extent.height);
        // Cluster slices still use the geometric camera forward.
        lp.prevVP[12] = pt.dir.x; lp.prevVP[13] = pt.dir.y; lp.prevVP[14] = pt.dir.z;
        VK::ComputeBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_lampSamples);
        const VkDescriptorSet sets[] = {s_gatherSets[slot], texSet};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_gatherPipeLayout, 0, 2, sets, 0, nullptr);
        vkCmdPushConstants(cmd, s_gatherPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(lp), &lp);
        vkCmdDispatch(cmd, (s_extent.width+7)/8, (s_extent.height+7)/8, 1);
        VK::ComputeBarrier(cmd);
        lp.prevVP[9] = 0.f;
        lp.res[2] = 1.f / float(sceneExtent.width);
        lp.res[3] = 1.f / float(sceneExtent.height);
        vkCmdPushConstants(cmd, s_gatherPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(lp), &lp);
        vkCmdDispatch(cmd, (sceneExtent.width+7)/8, (sceneExtent.height+7)/8, 1);
        VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        VK::Prof::ZoneEnd(cmd, zone);
    }

    {
        const int z = VK::Prof::ZoneBegin(cmd, "Gather/Trace");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_gatherPipe);
        const VkDescriptorSet sets[2] = { s_gatherSets[slot], texSet };
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_gatherPipeLayout, 0, 2, sets, 0, nullptr);
        vkCmdPushConstants(cmd, s_gatherPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
        vkCmdDispatch(cmd, (s_extent.width + 7) / 8, (s_extent.height + 7) / 8, 1);
        VK::Prof::ZoneEnd(cmd, z);
    }
    VK::ComputeBarrier(cmd);

    // ---- resolve -----------------------------------------------------------
    ResolvePush rp{};
    rp.zp[0] = pt.p33; rp.zp[1] = pt.p43;
    rp.zp[2] = s_shOn ? 1.f : 0.f;
    rp.res[0] = float(s_extent.width); rp.res[1] = float(s_extent.height); rp.res[2] = gp.res[2]; rp.res[3] = gp.res[3];
    // r_dlss_rr_raw: when Ray Reconstruction is actually running it OWNS the denoise
    // — its input is spelled "Noisy Ray Traced Input Color". Our accumulator and
    // spatial filter would hand it a signal whose low-frequency structure it cannot
    // remove (a denoiser reads smooth error as lighting), so zero them both and let
    // the network do the job it exists for. Gated on RayReconRunning(), not on the
    // cvar alone: with RR off this would simply un-denoise the frame.
    const bool rrOwnsDenoise = (ps_r_dlss_rr_raw != 0) && VK::Dlss::RayReconRunning();
    rp.temporal[0] = rrOwnsDenoise ? 0.f : _max(0.f, _min(0.98f, ps_r_gather_temporal));
    rp.temporal[1] = mvReady ? 1.f : 0.f;
    rp.temporal[2] = s_histValid ? 1.f : 0.f;
    rp.temporal[3] = rrOwnsDenoise ? 0.f : float(_max(0, _min(3, ps_r_gather_radius)));
    // The SH's own history weight. Never BELOW the radiance's (the shader takes the
    // max), and zero on the RR path for the same reason the radiance's is: there the
    // network owns the denoise and wants the rays raw.
    rp.zp[3] = rrOwnsDenoise ? 0.f : _max(0.f, _min(0.99f, ps_r_gather_sh_temporal));
    // Let changed lighting survive both history filters. Preserve raw RR and lower user weights.
    const float lightingResponse = WRC::LightingResponse();
    rp.temporal[0] = _min(rp.temporal[0], 0.98f - 0.32f * lightingResponse);
    rp.zp[3] = _min(rp.zp[3], 0.99f - 0.22f * lightingResponse);
    // The hit-distance gate is parked off (0); the plane-aware depth weight is a knob
    // that defaults to the shipped behaviour.
    rp.weights[0] = 0.f;
    rp.weights[1] = _max(0.f, _min(1.f, ps_r_gather_plane));
    // ---- the reprojection test, and why the rotation is a CPU scalar ----------
    // A static surface z0 away this frame stood z0 + dot(curEye - prevEye, fwd)
    // away last frame — one number for the whole screen, because the first-order
    // term of a translation along the view axis does not depend on the pixel.
    //
    // ⚠ ROTATION DOES depend on the pixel, and ignoring it entirely would make a
    // fast turn reject the whole frame: at the screen edge a turn of theta shifts
    // the view depth of a static point by up to z * tan(fovX/2) * theta. That is a
    // RELATIVE error with no pixel term left in it, so it belongs in the tolerance
    // rather than in a per-pixel reconstruction — one dot product here instead of
    // a prev-view matrix and a world-position rebuild in every invocation.
    {
        const float tolBase = 0.10f;   // reprojection depth tolerance, RELATIVE
        if (!continuous) {
            // No camera to measure against: leave the test off and behave exactly as
            // the pass did before it existed.
            rp.weights[2] = 0.f;
            rp.weights[3] = 0.f;
        } else {
            Fvector d; d.sub(RV().vCameraPosition, s_prevCamPos);
            rp.weights[3] = d.dotproduct(pt.dir);
            const float cosT  = _max(-1.f, _min(1.f, s_prevCamDir.dotproduct(pt.dir)));
            const float theta = acosf(cosT);
            rp.weights[2] = tolBase + pt.tanX * theta;
        }
    }
    // The progressive alpha. The saturation point is 1/(1-alpha) rather than a
    // cvar: past it n/(n+1) is already above alpha and the min() in the shader
    // picks alpha anyway, so any larger number would only cost R32F precision.
    rp.hist[0] = rrOwnsDenoise ? 0.f : 1.f;
    rp.hist[1] = (rp.temporal[0] < 0.999f) ? (1.f / (1.f - rp.temporal[0])) : 1024.f;
    // Spatial firefly rejection (r_gather_ffreject). Off when Ray Reconstruction
    // owns the denoise, for the same reason the temporal weight and the filter
    // radius above are: that path deliberately hands the raw estimate over intact,
    // and a clip applied on the way out would be one this pass cannot then measure.
    // The per-ray ceiling (r_gather_clamp) still applies in either case — it lives
    // in the trace, where the tail is actually born.
    rp.hist[2] = rrOwnsDenoise ? 0.f : _max(0.f, _min(8.f, ps_r_gather_ffreject));
    // Directional visibility and the sky reference must retain rare unobstructed rays.
    // Keep temporal integration, but remove the resolve's spatial kernel and outlier clip.
    if ((ps_r_gi_debug >= 13 && ps_r_gi_debug <= 15) || (ps_r_gi_debug >= 22 && ps_r_gi_debug <= 28)) {
        rp.temporal[3] = 0.f;
        rp.hist[2] = 0.f;
    }
    // The normal weight's exponent (r_gather_nrmw). Zeroed on the RR path with the
    // rest of the spatial pass — there the filter does not run at all.
    rp.hist[3] = rrOwnsDenoise ? 0.f : _max(0.f, _min(128.f, ps_r_gather_nrmw));
    {
        PrepareReference();
        const bool record = refBuffer && refStages && refSamples == 0;
        const bool sequence = PrepareSequence(rp);
        if (record || sequence)
            VK::DescriptorWriter(s_resolveSets[rIdx]).StorageBuffer(11, sequence ? seqBuffer : refBuffer).Flush();
        const int z = VK::Prof::ZoneBegin(cmd, "Gather/Resolve");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sequence ? seqPipe : (record ? stageResolve : s_resolvePipe));
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_resolvePipeLayout, 0, 1,
                                &s_resolveSets[rIdx], 0, nullptr);
        vkCmdPushConstants(cmd, s_resolvePipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rp), &rp);
        vkCmdDispatch(cmd, (s_extent.width + 7) / 8, (s_extent.height + 7) / 8, 1);
        if (sequence && ++seqIndex == seqFrames)
            VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                              VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        VK::Prof::ZoneEnd(cmd, z);
    }

    ReferenceStep(cmd,slot,parity,texSet,gp);

    // Storage writes -> sampled reads by the forward receivers, both in GENERAL.
    // The layout does not change, so the layout-derived barrier would be wrong here.
    VK::MemoryBarrier(cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    s_hasResult = true;
    // This frame's matrix + Z become next frame's cache. Stamped with the frame
    // number so the lookup can tell "one frame old" from "old".
    s_prevVP      = viewProj;
    s_prevCamPos  = RV().vCameraPosition;
    s_prevCamDir  = pt.dir;
    s_prevVPframe = RV().frameIndex;
    s_prevVPvalid = true;
    VK::Prof::ZoneEnd(cmd, zone);

    // One line, once, naming what the pass is actually doing. Without it "the
    // gather is on" and "the gather is on and tracing nothing" look identical.
    static u32 s_lastRays = 0xFFFFFFFFu;
    const u32 raysNow = u32(gp.zp[2]) | (ps_r_gather_foliage ? 0x100u : 0u) | (cacheW > 0.f ? 0x200u : 0u)
                      | (s_shOn ? 0x400u : 0u) | (s_scale << 12u) | (adaptive ? 0x800u : 0u);
    if (s_lastRays != raysNow) {
        s_lastRays = raysNow;
        Msg("[VK Gather] %u ray(s)/pixel at %ux%u, reach %.1f m, cutoff %.0f m, foliage %s, screen cache %s, SH %s",
            u32(gp.zp[2]), s_extent.width, s_extent.height, rayLen, cutoff,
            ps_r_gather_foliage ? "traced" : "skipped",
            cacheW > 0.f ? "on" : "WANTED BUT NO HISTORY",
            s_shOn ? "2-band (per-pixel probe)" : (adaptive ? "off (adaptive 2x2)" : "off (one colour per pixel)"));
    }
}

void DrawDebug(FrameContext& ctx)
{
    if (ps_r_gather_debug <= 0 || s_dbgPipe == VK_NULL_HANDLE) return;
    if (!s_hasResult || !s_resView[s_cur] || !s_rawView) return;

    const u32 parity = s_cur & 1u;
    if (s_boundDbg[parity] != s_resView[s_cur]) {
        VK::DescriptorWriter(s_dbgSets[parity])
            .ImageSampler(0, s_resView[s_cur],   s_sampler, VK_IMAGE_LAYOUT_GENERAL)
            .ImageSampler(1, s_rawView,          s_sampler, VK_IMAGE_LAYOUT_GENERAL)
            // Modes 4/5 read this; with the SH off it is the 1x1 image and those
            // two views are meaningless, which is what the log line above says.
            .ImageSampler(2, s_shResView[s_cur], s_sampler, VK_IMAGE_LAYOUT_GENERAL)
            // ⚠ s_cur, not s_cur^1: the resolve has already run this frame, so the
            // count that describes the image bound at 0 is the one it just wrote.
            .ImageSampler(3, s_ageView[s_cur], s_sampNear, VK_IMAGE_LAYOUT_GENERAL)
            .Flush();
        s_boundDbg[parity] = s_resView[s_cur];
    }

    DebugPush dp{};
    dp.params[0] = float(ps_r_gather_debug);
    dp.params[1] = 1.f / float(ctx.extent.width);
    dp.params[2] = 1.f / float(ctx.extent.height);
    dp.params[3] = _max(0.5f, ps_r_gather_len);
    // The same saturation point the resolve uses, so white in mode 6 means
    // "handed over to the exponential window" and not some display constant.
    {
        const float a = _max(0.f, _min(0.98f, ps_r_gather_temporal));
        dp.age[0] = (a < 0.999f) ? (1.f / (1.f - a)) : 1024.f;
    }

    const int zone = VK::Prof::ZoneBegin(ctx.cmd, "World/GatherDbg");
    RenderingBuilder rb(ctx.extent);
    rb.Color(ctx.colorView, VK_ATTACHMENT_LOAD_OP_LOAD);
    rb.BeginPlain(ctx.cmd);
    vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_dbgPipe);
    vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_dbgPipeLayout, 0, 1,
                            &s_dbgSets[parity], 0, nullptr);
    vkCmdPushConstants(ctx.cmd, s_dbgPipeLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(dp), &dp);
    vkCmdDraw(ctx.cmd, 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cmd);
    VK::Prof::ZoneEnd(ctx.cmd, zone);
}

}}  // namespace VK::GatherPass
