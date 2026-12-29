// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).
//
// xrRenderVulkan - reflection rays of bare metal and glaze. See vk_surface_rays.h.
#include "stdafx.h"
#include "vk_render_view.h"
#include "vk_surface_rays.h"
#include "vk_barriers.h"
#include "vk_buffer.h"
#include "vk_command_buffer.h"
#include "vk_compute_util.h"
#include "vk_ddgi.h"
#include "vk_descriptors.h"
#include "vk_framegraph.h"
#include "vk_gfx_pipeline.h"
#include "vk_image.h"
#include "vk_motionvec.h"
#include "vk_pass_context.h"
#include "vk_pass_ssao.h"
#include "vk_pipeline_cache.h"
#include "vk_profiler.h"
#include "vk_rendering.h"
#include "vk_rt_dyn.h"
#include "vk_rt_scene.h"
#include "vk_rt_world.h"
#include "vk_scene_color.h"
#include "vk_shaders.h"
#include "vk_wrc.h"
#include "../../xr_3da/device.h"
#include <atomic>

extern int   ps_r_surface_reflect, ps_r_surface_rays, ps_r_surface_rays_debug;
extern int   ps_r_rtao;
extern float ps_r_surface_rays_len;

namespace VK { namespace SurfaceRays {

namespace {

constexpr u32 kFramesInFlight = CVulkanCommandManager::FRAMES_IN_FLIGHT;
constexpr u32 kTile = 16;            // SURF_TILE
constexpr u32 kHead = 16;            // SurfTiles::surfHead
constexpr VkShaderStageFlags kStages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

struct RaysFrame {                   // surface_rays.glsl
    float camDir[4], camRightT[4], camTopT[4], hudRightT[4], hudTopT[4], camPos[4], zp[4], hudZp[4], res[4];
    Fmatrix prevVP;
    u32   misc[4];
    float tune[4];
};
static_assert(sizeof(RaysFrame) == 15 * 16);

ComputeProgram  s_prog;              // the tile list; its layout and pool serve all four pipelines
VkPipeline      s_trace = VK_NULL_HANDLE, s_resolve = VK_NULL_HANDLE, s_compose = VK_NULL_HANDLE, s_debug = VK_NULL_HANDLE;
VkDescriptorSet s_sets[kFramesInFlight * 3] = {};    // a frame: rays, history, picture
VkSampler       s_near = VK_NULL_HANDLE, s_linear = VK_NULL_HANDLE;
CVulkanBuffer   s_frame[kFramesInFlight], s_met[kFramesInFlight], s_tiles, s_records, s_list;
VkExtent2D      s_extent{}, s_half{};
u32             s_gen = 1;
bool            s_inited = false, s_built = false;
std::atomic<bool> s_failed{ false }, s_building{ false };

struct Target { VkImage image = VK_NULL_HANDLE; VmaAllocation alloc = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; };
Target s_ray, s_guide[2], s_light[2];
bool   s_fresh = false;              // the images hold nothing yet
bool   s_clearGuide[2] = {};   // each history slot is cleared before its first write after tag wrap

std::atomic<u32> s_worldFrame{ 0 }, s_handFrame{ 0 };   // the last frame a mirror was met, + kMetHold
constexpr u32 kMetHold = 45;
constexpr u32 kWorldEnough = 600;    // pixels of the half-size picture: a smaller mirror shows no people
std::atomic<bool> s_people{ false };
u32 s_awake = 0;                     // until this frame; nobody met any mirror for long = look every 4th frame

u32     s_tag = 0, s_prevTag = 0, s_prevFrame = 0;
Fmatrix s_prevVP;
Fvector s_prevEye;

bool Wanted() { return (ps_r_surface_rays == 2 || (ps_r_surface_rays && ps_r_rtao)) && ps_r_surface_reflect && !s_failed && RTScene::Supported(); }

// Everything Init() can make at once. The pipelines come from the build workers.
bool InitLayouts()
{
    constexpr auto kTex = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    constexpr auto kBuf = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    constexpr auto kUbo = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    constexpr auto kImg = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    if (!s_prog.Sets({ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kBuf, kBuf, kBuf,   // 0..3 ray world
                       kUbo, kTex, kTex, kBuf, kTex, kBuf,                                 // 4..9 probes, sky, lamps
                       kTex, kUbo, kBuf, kBuf, kBuf,                                       // 10 depth, 11..14 radiance cache
                       kBuf, kBuf, kBuf, kImg, kImg,                                       // 15 rows, 16 tiles, 17 records, 18 ray, 19 guide
                       kUbo, kTex, kTex, kImg, kBuf },                                     // 20 frame, 21, 22 read, 23 written, 24 list
                     kFramesInFlight * 3, s_sets, kStages, "SurfaceRays")) return false;
    const VkDescriptorSetLayout tex = RTWorld::TexSetLayout();
    if (!tex) return false;
    s_prog.layout = MakePipelineLayout({ s_prog.setLayout, tex }, sizeof(float) * 2, VK_SHADER_STAGE_VERTEX_BIT);
    if (!s_prog.layout) return false;
    VkSamplerCreateInfo sci{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(VulkanHW.m_Device, &sci, nullptr, &s_near) != VK_SUCCESS) return false;
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    return vkCreateSampler(VulkanHW.m_Device, &sci, nullptr, &s_linear) == VK_SUCCESS;
}

bool BuildPipelines(VkFormat color)
{
    CVulkanSPIRVLoader modules;
    const VkShaderModule tiles = modules.Load("surface_rays_tiles.comp.spv"), trace = modules.Load("surface_rays.comp.spv"),
                         resolve = modules.Load("surface_rays_resolve.comp.spv"),
                         vs = modules.Load("surface_rays_tile.vert.spv"), fs = modules.Load("surface_rays.frag.spv");
    if (!tiles || !trace || !resolve || !vs || !fs) return false;
    s_prog.pipeline = CreateComputePipeline(tiles, s_prog.layout, "SurfaceRays/Tiles");
    s_trace   = CreateComputePipeline(trace, s_prog.layout, "SurfaceRays/Trace");
    s_resolve = CreateComputePipeline(resolve, s_prog.layout, "SurfaceRays/Resolve");
    VkPipelineColorBlendAttachmentState add{};
    add.blendEnable = VK_TRUE;
    add.srcColorBlendFactor = add.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    add.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO; add.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    add.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
    s_compose = GfxPipelineBuilder(s_prog.layout).Vert(vs).Frag(fs).Cull(VK_CULL_MODE_NONE)
                    .ColorBlend(color, add).Build("SurfaceRays/Compose");
    s_debug = GfxPipelineBuilder(s_prog.layout).Vert(vs).Frag(fs).Cull(VK_CULL_MODE_NONE)
                .Color(color).Build("SurfaceRays/Debug");      // r_surface_rays_debug
    return s_prog.pipeline && s_trace && s_resolve && s_compose;
}

// False while the pipelines are being built: the world shader then draws its mirrors as it does without rays.
bool Init()
{
    if (s_building.load() || s_failed) return false;
    if (s_built) return true;
    if (!s_inited) {
        s_inited = true;
        if (!InitLayouts()) { s_failed = true; return false; }
    }
    PipelineCache::RequestBuild(s_building, [color = SceneColor::Format()] {
        s_built = BuildPipelines(color);
        if (s_built) Msg("[VK SurfaceRays] init OK");
        else s_failed = true;
    });
    return !s_building.load() && s_built;
}

void Free(Target& t)
{
    if (t.view)  vkDestroyImageView(VulkanHW.m_Device, t.view, nullptr);
    if (t.image) VK::Vram::DestroyImage(VulkanHW.m_Allocator, t.image, t.alloc);
    t = {};
}
bool Make(Target& t, VkFormat format, const char* name)
{
    ImageDesc d;
    d.format = format;
    d.extent = { s_half.width, s_half.height, 1 };
    d.usage  = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    d.name   = name;
    if (!CreateImage(d, t.image, t.alloc)) return false;
    t.view = CreateImageView(t.image, format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1);
    return t.view != VK_NULL_HANDLE;
}
void FreeTargets() { Free(s_ray); for (auto& t : s_guide) Free(t); for (auto& t : s_light) Free(t); }

u32 TilesX() { return (s_extent.width + kTile - 1) / kTile; }
u32 TilesY() { return (s_extent.height + kTile - 1) / kTile; }

void Copy(float* to, const Fvector& v, float scale, float w = 0.f) { to[0] = v.x * scale; to[1] = v.y * scale; to[2] = v.z * scale; to[3] = w; }

} // namespace

bool Active() { return Wanted() && RTScene::Ready() && RTWorld::Ready() && DDGI::Enabled(); }

bool  NeedsPlayer() { return Active() && RV().frameIndex < s_worldFrame; }
bool  AsksForPeople() { return !NeedsPlayer() && Active() && RV().frameIndex < s_handFrame; }
void  PeopleNear(bool any) { s_people = any; }
float BodyReach()   { return NeedsPlayer() ? (ps_r_rtao ? 14.f : 10.f) : s_people && AsksForPeople() ? 6.f : 0.f; }

VkBuffer Tiles()      { return s_tiles.GetHandle(); }
VkBuffer Records()    { return s_records.GetHandle(); }
u32      Generation() { return s_gen; }

void Begin(VkCommandBuffer cmd, VkExtent2D extent)
{
    const bool on = Active() && Init();
    // The colour pass has both buffers bound for good, so they exist even when nothing is asked for.
    if (!s_tiles.IsValid() || (on && (s_extent.width != extent.width || s_extent.height != extent.height))) {
        // A new size comes with a new swapchain or upscaler, but nothing says the device is idle then.
        if (s_tiles.IsValid()) VK_DeviceWaitIdleLocked();
        FreeTargets();
        s_tiles.Destroy(); s_records.Destroy(); s_list.Destroy();
        s_extent = on ? extent : VkExtent2D{};
        s_half   = { (extent.width + 1) / 2, (extent.height + 1) / 2 };
        const u32 tiles = TilesX() * TilesY();
        constexpr auto kUse = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        s_tiles.Create(kHead + _max(tiles, 1u) * 4, kUse, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
        s_records.Create(_max<VkDeviceSize>(VkDeviceSize(s_extent.width) * s_extent.height, 1) * 16, kUse, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
        s_list.Create(32 + _max(tiles, 1u) * 4, kUse | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
        vkCmdFillBuffer(cmd, s_tiles.GetHandle(), 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd, s_records.GetHandle(), 0, VK_WHOLE_SIZE, ~0u);
        ++s_gen;
        s_tag = s_prevTag = 0;
        if (on && !(Make(s_ray, VK_FORMAT_R16G16B16A16_SFLOAT, "SurfaceRays.Ray") &&
                    Make(s_guide[0], VK_FORMAT_R32_UINT, "SurfaceRays.Guide0") && Make(s_guide[1], VK_FORMAT_R32_UINT, "SurfaceRays.Guide1") &&
                    Make(s_light[0], VK_FORMAT_R16G16B16A16_SFLOAT, "SurfaceRays.Light0") && Make(s_light[1], VK_FORMAT_R16G16B16A16_SFLOAT, "SurfaceRays.Light1"))) {
            Msg("![VK SurfaceRays] no memory for the targets");
            s_failed = true;
        }
        s_fresh = true;
        if (on) Msg("[VK SurfaceRays] %ux%u, records %.1f MB, targets %.1f MB", extent.width, extent.height,
                    float(s_records.GetSize()) / 1048576.f, float(s_half.width * s_half.height) * (3 * 8 + 2 * 4) / 1048576.f);
        VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    }
    const bool live = on && !s_failed;
    if (auto& met = s_met[CommandManager.GetCurrentFrame() % kFramesInFlight]; met.IsValid())
        if (auto* p = static_cast<u32*>(met.Map())) {       // this slot's previous frame is done
            met.Invalidate();
            if (*p >> 2 >= kWorldEnough) s_worldFrame = RV().frameIndex + kMetHold;
            if (*p & 2u) s_handFrame = RV().frameIndex + kMetHold;
            if (*p) s_awake = RV().frameIndex + kMetHold;
            *p = 0; met.Flush(); met.Unmap();
        }
    static u32 s_counter = 0, s_lastHead = ~0u;
    s_tag = live ? 254u - s_counter++ % 254u : 0u;      // down: a newer record is less than an older one
    if (s_tag == 254u) {                                // all over again, and no old record may win
        VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        vkCmdFillBuffer(cmd, s_records.GetHandle(), 0, VK_WHOLE_SIZE, ~0u);
        vkCmdFillBuffer(cmd, s_tiles.GetHandle(), kHead, VK_WHOLE_SIZE, 0u);
        s_clearGuide[0] = s_clearGuide[1] = true;
    }
    if (!live && s_lastHead == 0u) return;       // the header already says off
    s_lastHead = s_tag;
    const u32 head[4] = { s_extent.width, s_extent.height, s_tag, TilesX() };
    VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    vkCmdUpdateBuffer(cmd, s_tiles.GetHandle(), 0, sizeof(head), head);
    VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
}

void Execute(const FrameContext& ctx)
{
    if (!s_tag || ctx.extent.width != s_extent.width || ctx.extent.height != s_extent.height) { s_prevTag = 0; return; }
    if (RV().frameIndex >= s_awake && (RV().frameIndex & 3u)) { s_prevTag = 0; return; }
    VkCommandBuffer cmd = ctx.cmd;
    RTDyn::Update(cmd);              // already built where RTAO runs
    // A hit on a body is coloured through its row: without the rows of this very frame, the level alone.
    const bool people = RTDyn::Rows() != VK_NULL_HANDLE;
    const auto scene  = people ? RTDyn::TLAS() : RTScene::TLAS();
    const auto rows   = people ? RTDyn::Rows() : s_records.GetHandle();
    const auto texSet = RTWorld::TexSet();
    VkBuffer sh = VK_NULL_HANDLE; VkImageView cube = VK_NULL_HANDLE; VkSampler cubeS = VK_NULL_HANDLE;
    DDGI::SkyInputs(sh, cube, cubeS);
    if (!scene || !rows || !texSet || !sh || !cube || !cubeS ||
        !RTScene::VertexBuffer() || !RTScene::MaterialBuffer() || !RTScene::AlbedoBuffer() ||
        !DDGI::ConstsBuffer() || !DDGI::IrradianceView() || !DDGI::DistanceView() || !DDGI::ReferenceLights() ||
        !WRC::ConstsBuffer() || !WRC::CellsBuffer() || !WRC::ListBuffer() || !WRC::CtrlBuffer()) { s_prevTag = 0; return; }

    const u32 slot = CommandManager.GetCurrentFrame() % kFramesInFlight;
    const u32 cur  = RV().frameIndex & 1u;
    const Fvector eye = RV().vCameraPosition;
    const bool history = s_prevTag && s_prevFrame + 1 == RV().frameIndex && eye.distance_to_sqr(s_prevEye) <= 100.f;

    RaysFrame f{};
    const ProjTerms pt = DeriveProjTerms(*ctx.viewProj), hud = DeriveProjTerms(RV().mFullTransform_hud);
    Copy(f.camDir, pt.dir, 1.f);
    Copy(f.camRightT, pt.right, pt.tanX);   Copy(f.camTopT, pt.top, pt.tanY);
    Copy(f.hudRightT, hud.right, hud.tanX); Copy(f.hudTopT, hud.top, hud.tanY);
    Copy(f.camPos, eye, 1.f, _max(1.f, ps_r_surface_rays_len));
    f.zp[0] = pt.p33; f.zp[1] = pt.p43;
    f.hudZp[0] = hud.p33; f.hudZp[1] = hud.p43; f.hudZp[2] = 0.02f;     // the viewport of Skinned_RenderHUD
    MotionVec::FrameJitter(f.zp[2], f.zp[3]);
    f.res[0] = float(s_extent.width); f.res[1] = float(s_extent.height);
    f.res[2] = 1.f / f.res[0];        f.res[3] = 1.f / f.res[1];
    f.prevVP  = history ? s_prevVP : *ctx.viewProj;
    f.misc[0] = s_tag; f.misc[1] = history ? s_prevTag : 0u; f.misc[2] = RV().frameIndex;
    f.misc[3] = 0x01u | 0x04u | 0x08u;     // no leaves: a mirror this soft does not need them
    f.tune[0] = ps_r_rtao ? 14.f : 24.f; f.tune[2] = float(ps_r_surface_rays_debug);
    EnsureBuffer(s_frame[slot], sizeof(f), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, false);
    WriteHost(s_frame[slot], &f, sizeof(f));

    const int zone = VK::Prof::ZoneBegin(cmd, "SurfaceRays");
    if (s_fresh) {
        s_fresh = false;
        for (const Target* t : { &s_ray, &s_guide[0], &s_guide[1], &s_light[0], &s_light[1] }) {
            VK::ImageBarrier(cmd, t->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                             VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            const VkClearColorValue zero{};
            const VkImageSubresourceRange all{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            vkCmdClearColorImage(cmd, t->image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &all);
        }
        s_clearGuide[0] = s_clearGuide[1] = false;
    } else if (s_clearGuide[cur]) {
        // Leave the previous slot intact for reprojection across the wrap.
        VK::ImageBarrier(cmd, s_guide[cur].image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const VkClearColorValue zero{};
        const VkImageSubresourceRange all{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCmdClearColorImage(cmd, s_guide[cur].image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &all);
        s_clearGuide[cur] = false;
    }
    SceneDepthToSampled(cmd, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

    VkWriteDescriptorSetAccelerationStructureKHR as{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR };
    as.accelerationStructureCount = 1;
    as.pAccelerationStructures = &scene;
    constexpr auto kGeneral = VK_IMAGE_LAYOUT_GENERAL;
    const VkDescriptorSet* sets = &s_sets[slot * 3];
    for (u32 i = 0; i < 2; ++i) {            // 0: rays and history, 1: the picture reads what 0 wrote
        VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &as };
        write.dstSet = sets[i]; write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        vkUpdateDescriptorSets(VulkanHW.m_Device, 1, &write, 0, nullptr);
        const u32 read = i ? cur : cur ^ 1u;
        DescriptorWriter(sets[i])
            .StorageBuffer(1, RTScene::VertexBuffer()).StorageBuffer(2, RTScene::MaterialBuffer()).StorageBuffer(3, RTScene::AlbedoBuffer())
            .UniformBuffer(4, DDGI::ConstsBuffer())
            .ImageSampler(5, DDGI::IrradianceView(), DDGI::GetSampler(), kGeneral).ImageSampler(6, DDGI::DistanceView(), DDGI::GetSampler(), kGeneral)
            .StorageBuffer(7, sh).ImageSampler(8, cube, cubeS).StorageBuffer(9, DDGI::ReferenceLights())
            .ImageSampler(10, ctx.depthView, s_near)
            .UniformBuffer(11, WRC::ConstsBuffer()).StorageBuffer(12, WRC::CellsBuffer()).StorageBuffer(13, WRC::ListBuffer()).StorageBuffer(14, WRC::CtrlBuffer())
            .StorageBuffer(15, rows).StorageBuffer(16, s_tiles.GetHandle()).StorageBuffer(17, s_records.GetHandle())
            .StorageImage(18, s_ray.view).StorageImage(19, s_guide[cur].view)
            .UniformBuffer(20, s_frame[slot].GetHandle(), sizeof(f))
            .ImageSampler(21, s_light[read].view, s_linear, kGeneral).ImageSampler(22, s_guide[read].view, s_near, kGeneral)
            .StorageImage(23, s_light[cur].view).StorageBuffer(24, s_list.GetHandle())
            .Flush();
    }

    constexpr auto kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    constexpr auto kStorage = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    const u32 head[8] = { 0, 1, 1, 0, 6, 0, 0, 0 };
    VK::MemoryBarrier(cmd, kCompute | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);   // last frame's
    vkCmdUpdateBuffer(cmd, s_list.GetHandle(), 0, sizeof(head), head);
    VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | kCompute,
        VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute, kStorage | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    const VkDescriptorSet bound[] = { sets[0], texSet };
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_prog.layout, 0, 2, bound, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_prog.pipeline);
    vkCmdDispatch(cmd, (TilesX() * TilesY() + 63) / 64, 1, 1);
    VK::MemoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        kCompute | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, kStorage | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    const int zTrace = VK::Prof::ZoneBegin(cmd, "SurfaceRays/Trace");
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_trace);
    vkCmdDispatchIndirect(cmd, s_list.GetHandle(), 0);
    VK::Prof::ZoneEnd(cmd, zTrace);
    VK::ComputeBarrier(cmd);
    EnsureBuffer(s_met[slot], 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    VK::MemoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    const VkBufferCopy word{ 12, 0, 4 };
    vkCmdCopyBuffer(cmd, s_list.GetHandle(), s_met[slot].GetHandle(), 1, &word);
    const int zResolve = VK::Prof::ZoneBegin(cmd, "SurfaceRays/Resolve");
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_resolve);
    vkCmdDispatchIndirect(cmd, s_list.GetHandle(), 0);
    VK::Prof::ZoneEnd(cmd, zResolve);
    VK::MemoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    const int zCompose = VK::Prof::ZoneBegin(cmd, "SurfaceRays/Compose");
    VK::RenderingBuilder(ctx.extent).Color(ctx.colorView).BeginPlain(cmd);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ps_r_surface_rays_debug ? s_debug : s_compose);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_prog.layout, 0, 1, &sets[1], 0, nullptr);
    const float scale[2] = { 2.f * kTile * f.res[2], 2.f * kTile * f.res[3] };
    vkCmdPushConstants(cmd, s_prog.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(scale), scale);
    vkCmdDrawIndirect(cmd, s_list.GetHandle(), 16, 1, 16);
    vkCmdEndRendering(cmd);
    VK::Prof::ZoneEnd(cmd, zCompose);
    SceneDepthEndSample(cmd);
    VK::Prof::ZoneEnd(cmd, zone);

    s_prevVP = *ctx.viewProj; s_prevEye = eye; s_prevFrame = RV().frameIndex; s_prevTag = s_tag;
}

void Destroy()
{
    if (s_building.load()) PipelineCache::StopBuilds();
    if (VulkanHW.m_Device == VK_NULL_HANDLE) return;
    s_prog.Destroy();
    for (VkPipeline* p : { &s_trace, &s_resolve, &s_compose, &s_debug })
        if (*p) { vkDestroyPipeline(VulkanHW.m_Device, *p, nullptr); *p = VK_NULL_HANDLE; }
    for (VkSampler* s : { &s_near, &s_linear })
        if (*s) { vkDestroySampler(VulkanHW.m_Device, *s, nullptr); *s = VK_NULL_HANDLE; }
    FreeTargets();
    for (auto& b : s_frame) b.Destroy();
    for (auto& b : s_met) b.Destroy();
    s_tiles.Destroy(); s_records.Destroy(); s_list.Destroy();
    s_extent = {};
    s_inited = s_built = false; s_failed = false;
    s_tag = s_prevTag = 0;
}

}} // namespace VK::SurfaceRays
