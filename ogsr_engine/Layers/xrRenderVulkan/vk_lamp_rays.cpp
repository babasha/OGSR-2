// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).
//
// xrRenderVulkan - one shadow ray per pixel for all lamps. See vk_lamp_rays.h.
#include "stdafx.h"
#include "vk_render_view.h"
#include "vk_lamp_rays.h"
#include "vk_barriers.h"
#include "vk_buffer.h"
#include "vk_clustered.h"
#include "vk_command_buffer.h"
#include "vk_compute_util.h"
#include "vk_ddgi.h"
#include "vk_descriptors.h"
#include "vk_light.h"
#include "vk_motionvec.h"
#include "vk_pipeline_cache.h"
#include "vk_profiler.h"
#include "vk_rt_dyn.h"
#include "vk_rt_scene.h"
#include "vk_rt_world.h"
#include "../../xr_3da/device.h"

extern int ps_r_sample_lamps;
extern int ps_r_clustered;
extern int ps_r_clustered_debug;
extern int ps_r_pom_terrain;
extern float ps_r_pom_zoff;

namespace VK { namespace LampRays {

namespace {

constexpr u32 kFramesInFlight = CVulkanCommandManager::FRAMES_IN_FLIGHT;
// lamp_tiles.glsl: LAMP_SLOTS, LAMP_WORDS, HISTORY_WORDS.
constexpr u32 kSlots = 32, kTileWords = kSlots / 4, kHistoryWords = kSlots / 2;

struct LampFrame {
    float camDir[4], camRightT[4], camTopT[4], zp[4], res[4], camPos[4];
    float gridZ[4], grid[4];
    float prevVP[16];
    s32   tiles[4];
    float noise[4];
    u32   before[8];
};
static_assert(sizeof(LampFrame) == 256);

ComputeProgram  s_prog;
VkPipeline      s_knownPipe = VK_NULL_HANDLE; // the remembered visibility, for all tiles
VkPipeline      s_eyePipe = VK_NULL_HANDLE;   // the space around the eye
VkDescriptorSet s_sets[kFramesInFlight] = {};
VkSampler       s_near = VK_NULL_HANDLE;
CVulkanBuffer   s_frameBuf[kFramesInFlight];
CVulkanBuffer   s_history;
bool s_inited = false, s_failed = false;
std::atomic<bool> s_building{false};    // the background job owns the pipelines and s_failed
bool s_tooLarge = false;   // more pixels than Clustered::kReceiverCapacity: shadow maps

// The previous frame, for the tile history.
u32         s_prevFrame = 0;
bool        s_prevValid = false;
u32         s_half = 0;
VkExtent2D  s_prevExtent{};
Fmatrix     s_prevVP;
Fvector     s_prevEye;
const void* s_prevLamp[kSlots] = {};

bool CreateResources()
{
    if (s_inited) return !s_failed;
    s_inited = true;
    s_failed = true;
    constexpr auto kTex = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    constexpr auto kBuf = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    if (!s_prog.Sets({ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kBuf, kBuf, kBuf, kTex, kTex,
                       kBuf, kBuf, kBuf, kBuf, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER },
                     kFramesInFlight, s_sets, VK_SHADER_STAGE_COMPUTE_BIT, "LampRays")) return false;
    const VkDescriptorSetLayout tex = RTWorld::TexSetLayout();
    if (!tex) return false;
    s_prog.layout = MakePipelineLayout({ s_prog.setLayout, tex }, 0);
    if (!s_prog.layout) return false;
    VkSamplerCreateInfo sci{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(VulkanHW.m_Device, &sci, nullptr, &s_near) != VK_SUCCESS) return false;
    s_failed = false;
    return true;
}

u32 Tiles(u32 pixels) { return (pixels + 7) / 8; }

} // namespace

bool Wanted() { return ps_r_sample_lamps == 2 && ps_r_clustered && !ps_r_clustered_debug; }

bool Init()
{
    if (s_building.load() || !CreateResources()) return false;
    if (s_knownPipe) return true;       // the job's last one; missing after StopBuilds() dropped the job

    PipelineCache::RequestBuild(s_building, [] {
        const bool traced = s_prog.Compute("lamp_rays.comp.spv", "LampRays");
        s_eyePipe   = VK::CreateComputePipeline("lamp_rays_eye.comp.spv", s_prog.layout, "LampRays/Eye");
        s_knownPipe = VK::CreateComputePipeline("lamp_rays_known.comp.spv", s_prog.layout, "LampRays/Known");
        s_failed = !traced || !s_eyePipe || !s_knownPipe;
        Msg(s_failed ? "![VK LampRays] compute pipeline create failed, the lamps keep their shadow maps" : "[VK LampRays] init OK");
    });
    return !s_building.load() && !s_failed;
}

bool Building() { return s_building.load(); }

bool Active()
{
    return Wanted() && Clustered::Ready() && DDGI::Enabled() && RTScene::Ready()
        && !s_building.load() && s_knownPipe && !s_failed && !s_tooLarge;
}

void Execute(VkCommandBuffer cmd, VkExtent2D extent, VkImageView depthView,
             VkImageView normalView, const ProjTerms& pt, const Fmatrix& viewProj)
{
    if (ps_r_sample_lamps != 2 || !Clustered::Ready()) { s_prevValid = false; return; }
    const u32 records = extent.width * extent.height;
    const u32 tiles   = Tiles(extent.width) * Tiles(extent.height);
    const VkDeviceSize first = VkDeviceSize(Clustered::kClusters) * Clustered::kMaxPerCluster * 4;
    s_tooLarge = records + (tiles + 1) * kTileWords > Clustered::kReceiverCapacity;
    if (s_tooLarge) { s_prevValid = false; return; }

    const VkDeviceSize historyBytes = VkDeviceSize(2) * (tiles + 1) * kHistoryWords * 4;
    if (Active()) {
        RTDyn::Update(cmd);
        if (s_history.GetSize() < historyBytes) s_prevValid = false;
        EnsureBuffer(s_history, historyBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    }
    const auto scene = RTDyn::Ready() ? RTDyn::TLAS() : RTScene::TLAS();
    const auto texSet = RTWorld::TexSet();
    if (!Active() || !scene || !texSet || !depthView || !normalView || !s_history.IsValid() ||
        !RTScene::VertexBuffer() || !RTScene::MaterialBuffer() || !RTScene::AlbedoBuffer()) {
        s_prevValid = false;
        VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        vkCmdFillBuffer(cmd, Clustered::GetIndicesHandle(), first, VkDeviceSize(records) * 4, 0u);
        vkCmdFillBuffer(cmd, Clustered::GetIndicesHandle(), first + VkDeviceSize(records) * 4,
                        VkDeviceSize(tiles + 1) * kTileWords * 4, ~0u);
        VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        return;
    }

    const int zone = VK::Prof::ZoneBegin(cmd, "World/Lamps");
    const u32 slot = CommandManager.GetCurrentFrame() % kFramesInFlight;
    const Fvector eye = RV().vCameraPosition;
    const auto& lamps = Lights::CollectFrame(eye);
    // The same camera cut as DLSS and Gather.
    const bool valid = s_prevValid && s_prevFrame + 1 == RV().frameIndex
        && s_prevExtent.width == extent.width && s_prevExtent.height == extent.height
        && eye.distance_to_sqr(s_prevEye) <= 100.f;

    LampFrame f{};
    f.camDir[0] = pt.dir.x; f.camDir[1] = pt.dir.y; f.camDir[2] = pt.dir.z;
    f.camRightT[0] = pt.right.x*pt.tanX; f.camRightT[1] = pt.right.y*pt.tanX; f.camRightT[2] = pt.right.z*pt.tanX;
    f.camTopT[0] = pt.top.x*pt.tanY; f.camTopT[1] = pt.top.y*pt.tanY; f.camTopT[2] = pt.top.z*pt.tanY;
    f.zp[0] = pt.p33; f.zp[1] = pt.p43;
    f.res[0] = float(extent.width); f.res[1] = float(extent.height);
    f.res[2] = 1.f/extent.width;    f.res[3] = 1.f/extent.height;
    f.camPos[0] = eye.x; f.camPos[1] = eye.y; f.camPos[2] = eye.z;
    const auto gz = Clustered::DeriveGridZ(pt);
    f.gridZ[0] = gz.sliceScale; f.gridZ[1] = gz.sliceBias; f.gridZ[2] = gz.nearZ;
    f.gridZ[3] = ps_r_pom_terrain ? 0.11f * _max(ps_r_pom_zoff, 0.f) + 0.012f : 0.f;   // terrainZoffDepth
    f.grid[0] = Clustered::kGridX; f.grid[1] = Clustered::kGridY;
    f.grid[2] = Clustered::kGridZ; f.grid[3] = Clustered::kMaxPerCluster;
    memcpy(f.prevVP, valid ? &s_prevVP : &viewProj, sizeof(f.prevVP));
    s_half ^= 1u;
    f.tiles[0] = Tiles(extent.width); f.tiles[1] = Tiles(extent.height);
    f.tiles[2] = s_half; f.tiles[3] = valid;
    f.noise[0] = float(RV().frameIndex & 1023u);
    f.noise[1] = float(lamps.count);
    MotionVec::FrameJitter(f.noise[2], f.noise[3]);
    // The light list is sorted anew every frame.
    u8* before = reinterpret_cast<u8*>(f.before);
    memset(before, 0xFF, sizeof(f.before));
    const void* now[kSlots] = {};
    for (u32 i = 0; i < kSlots && i < lamps.count; ++i) {
        now[i] = lamps.src[i];
        for (u32 k = 0; now[i] && k < kSlots; ++k)
            if (s_prevLamp[k] == now[i]) { before[i] = u8(k); break; }
    }
    memcpy(s_prevLamp, now, sizeof(now));
    EnsureBuffer(s_frameBuf[slot], sizeof(f), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, false);
    WriteHost(s_frameBuf[slot], &f, sizeof(f));

    VkWriteDescriptorSetAccelerationStructureKHR as{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR };
    as.accelerationStructureCount = 1;
    as.pAccelerationStructures = &scene;
    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &as };
    write.dstSet = s_sets[slot];
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    vkUpdateDescriptorSets(VulkanHW.m_Device, 1, &write, 0, nullptr);
    DescriptorWriter(s_sets[slot])
        .StorageBuffer(1, RTScene::VertexBuffer())
        .StorageBuffer(2, RTScene::MaterialBuffer())
        .StorageBuffer(3, RTScene::AlbedoBuffer())
        .ImageSampler(4, depthView, s_near)
        .ImageSampler(5, normalView, s_near)
        .StorageBuffer(6, Clustered::GetLightsHandle(slot), Clustered::GetLightsRange(), Clustered::GetLightsOffset(slot))
        .StorageBuffer(7, Clustered::GetGridHandle())
        .StorageBuffer(8, Clustered::GetIndicesHandle())
        .StorageBuffer(9, s_history.GetHandle())
        .UniformBuffer(10, s_frameBuf[slot].GetHandle(), sizeof(f))
        .Flush();

    VK::ComputeBarrier(cmd);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_knownPipe);
    const VkDescriptorSet sets[] = { s_sets[slot], texSet };
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_prog.layout, 0, 2, sets, 0, nullptr);
    vkCmdDispatch(cmd, f.tiles[0], f.tiles[1], 1);
    VK::ComputeBarrier(cmd);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_prog.pipeline);
    vkCmdDispatch(cmd, f.tiles[0], f.tiles[1], 1);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_eyePipe);
    vkCmdDispatch(cmd, kSlots / 8, 1, 1);
    VK::MemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    VK::Prof::ZoneEnd(cmd, zone);

    s_prevVP = viewProj; s_prevEye = eye; s_prevExtent = extent;
    s_prevFrame = RV().frameIndex; s_prevValid = true;
}

void Destroy()
{
    if (VulkanHW.m_Device == VK_NULL_HANDLE) return;
    if (s_building.load()) PipelineCache::StopBuilds();
    s_prog.Destroy();
    if (s_knownPipe) { vkDestroyPipeline(VulkanHW.m_Device, s_knownPipe, nullptr); s_knownPipe = VK_NULL_HANDLE; }
    if (s_eyePipe) { vkDestroyPipeline(VulkanHW.m_Device, s_eyePipe, nullptr); s_eyePipe = VK_NULL_HANDLE; }
    if (s_near) { vkDestroySampler(VulkanHW.m_Device, s_near, nullptr); s_near = VK_NULL_HANDLE; }
    for (auto& b : s_frameBuf) b.Destroy();
    s_history.Destroy();
    for (auto& s : s_sets) s = VK_NULL_HANDLE;
    s_inited = s_failed = s_prevValid = false;
}

}} // namespace VK::LampRays
