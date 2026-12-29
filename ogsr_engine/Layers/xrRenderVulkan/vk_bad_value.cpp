// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

#include "stdafx.h"
#include "vk_bad_value.h"
#include "vk_compute_util.h"
#include "vk_descriptors.h"
#include "vk_buffer.h"
#include "vk_barriers.h"
#include "vk_image.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

// Console variables (defined in vk_console_min.cpp)
extern int   ps_r_bad_value;
extern float ps_r_bad_value_threshold;

namespace VK { namespace BadValue {

namespace
{
constexpr u32 kRingSlots = 4;     // frames in flight before CPU reads back
constexpr u32 kMaxChecks = 16;    // max textures inspected per frame
constexpr u32 kSlotWords = 8;     // matches SLOT_WORDS in bad_values.comp.glsl

constexpr u32 W_NAN_COUNT = 0;
constexpr u32 W_INF_COUNT = 1;
constexpr u32 W_FF_COUNT  = 2;
constexpr u32 W_FIRST_AT  = 3;
constexpr u32 W_MOST_BITS = 4;
constexpr u32 W_MOST_AT   = 5;
constexpr u32 W_KINDS     = 6;

constexpr u32 KIND_NAN     = 1u;
constexpr u32 KIND_INF     = 2u;
constexpr u32 KIND_FIREFLY = 4u;

constexpr VkDeviceSize kSliceBytes = VkDeviceSize(kMaxChecks) * kSlotWords * sizeof(u32);

struct BadValuePush
{
    u32   width;
    u32   height;
    u32   slot;
    u32   channelMask;
    float threshold;
    u32   pad0;
    u32   pad1;
    u32   pad2;
};
static_assert(sizeof(BadValuePush) == 32, "must match bad_values.comp.glsl push_constant");

struct CheckMeta
{
    char name[48];
    u32  width  = 0;
    u32  height = 0;
};

struct FrameRecord
{
    u32       frameNum = 0;
    u32       count    = 0;
    bool      written  = false;
    CheckMeta checks[kMaxChecks];
};

VK::ComputeProgram s_prog;
VkDescriptorSet    s_sets[kRingSlots * kMaxChecks] = {};
VkSampler          s_sampler = VK_NULL_HANDLE;
CVulkanBuffer      s_devBuf;       // device-local SSBO (kRingSlots * kSliceBytes)
CVulkanBuffer      s_readbackBuf;  // host-cached readback ring (kRingSlots * kSliceBytes)
u32*               s_readbackPtr = nullptr;

FrameRecord        s_ring[kRingSlots];
u32                s_ringCursor   = 0;
u32                s_activeRing   = 0;
bool               s_frameOpen    = false;
bool               s_inited       = false;

// Throttle repeated identical bad-value logs to avoid console flood.
u32                s_lastLogFrame     = 0;
u64                s_lastBadSignature = 0;
u32                s_lastCleanLog     = 0;

std::atomic<bool>  s_selfTestRequested{ false };

// Template used to initialize one frame slice via vkCmdUpdateBuffer.
u32 s_initSlice[kMaxChecks * kSlotWords];

void BuildInitTemplate()
{
    std::memset(s_initSlice, 0, sizeof(s_initSlice));
    for (u32 i = 0; i < kMaxChecks; ++i)
        s_initSlice[i * kSlotWords + W_FIRST_AT] = 0xFFFFFFFFu;
}

float BitsToFloat(u32 bits)
{
    float v = 0.f;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

void ProcessCompletedRingSlot(u32 ringIdx)
{
    FrameRecord& rec = s_ring[ringIdx];
    if (!rec.written || rec.count == 0 || !s_readbackPtr)
        return;

    s_readbackBuf.Invalidate();
    const u32* base = s_readbackPtr + ringIdx * (kMaxChecks * kSlotWords);

    u32 totalBad = 0;
    u64 signature = 14695981039346656037ull;
    std::string badLine;
    std::string cleanLine;

    for (u32 i = 0; i < rec.count; ++i)
    {
        const u32* w = base + i * kSlotWords;
        const u32 nanCnt = w[W_NAN_COUNT];
        const u32 infCnt = w[W_INF_COUNT];
        const u32 ffCnt  = w[W_FF_COUNT];
        const u32 sum    = nanCnt + infCnt + ffCnt;
        const u32 width  = rec.checks[i].width ? rec.checks[i].width : 1u;
        const float peak = BitsToFloat(w[W_MOST_BITS]);
        const u32 peakAt = w[W_MOST_AT] & 0x7FFFFFu;

        if (sum > 0)
        {
            totalBad += sum;
            const u32 firstAt = w[W_FIRST_AT];
            // Hash pass index + kinds + rough magnitude so new offenders log immediately.
            signature ^= (u64(i + 1) << 32) | u64(w[W_KINDS]);
            signature *= 1099511628211ull;

            char buf[320];
            std::snprintf(buf, sizeof(buf),
                "%s%s: %u bad (NaN=%u, Inf=%u, firefly=%u) first=(%u,%u)/%ux%u peak=%.4g@(%u,%u)",
                badLine.empty() ? "" : "; then ",
                rec.checks[i].name, sum, nanCnt, infCnt, ffCnt,
                firstAt % width, firstAt / width,
                rec.checks[i].width, rec.checks[i].height,
                peak, peakAt % width, peakAt / width);
            badLine += buf;
        }
        else
        {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "%s%s=%.4g",
                cleanLine.empty() ? "" : ", ", rec.checks[i].name, peak);
            cleanLine += buf;
        }
    }

    if (totalBad > 0)
    {
        const bool sigChanged = (signature != s_lastBadSignature);
        const bool due        = (rec.frameNum - s_lastLogFrame) >= 60u;
        if (sigChanged || due || s_lastLogFrame == 0)
        {
            s_lastBadSignature = signature;
            s_lastLogFrame     = rec.frameNum;
            if (cleanLine.empty())
                Msg("![VK BadValue] frame %u: %s", rec.frameNum, badLine.c_str());
            else
                Msg("![VK BadValue] frame %u: %s | clean peaks: %s",
                    rec.frameNum, badLine.c_str(), cleanLine.c_str());
        }
    }
    else
    {
        s_lastBadSignature = 0;
        if (ps_r_bad_value >= 2 && (s_lastCleanLog == 0 || (rec.frameNum - s_lastCleanLog) >= 60u))
        {
            s_lastCleanLog = rec.frameNum;
            Msg("[VK BadValue] frame %u OK | peaks: %s", rec.frameNum, cleanLine.c_str());
        }
    }

    rec.written = false;
    rec.count   = 0;
}

bool ExecuteGpuSelfTest()
{
    if (!s_inited || VulkanHW.m_Device == VK_NULL_HANDLE)
    {
        Msg("![VK BadValue] SELF-TEST FAIL: detector not initialized");
        return false;
    }

    constexpr u32 W = 64;
    constexpr u32 H = 64;
    constexpr u32 N = W * H;
    constexpr VkDeviceSize imgBytes = VkDeviceSize(N) * 4 * sizeof(float);

    // 1. Prepare two synthetic RGBA32F images:
    //    Image 0 (dirty): normal values + NaN@(10,5), +Inf@(20,12), -Inf@(21,12), firefly 99999.0@(42,33)
    //    Image 1 (clean): normal values with peak 42.5@(7,9)
    xr_vector<float> dirty(N * 4, 0.25f);
    xr_vector<float> clean(N * 4, 0.5f);

    auto setPx = [](xr_vector<float>& buf, u32 x, u32 y, float r, float g, float b, float a) {
        const size_t o = (size_t(y) * W + x) * 4;
        buf[o + 0] = r; buf[o + 1] = g; buf[o + 2] = b; buf[o + 3] = a;
    };

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    setPx(dirty, 10,  5, qnan,   0.0f,  0.0f, 1.0f); // NaN (first bad pixel)
    setPx(dirty, 20, 12, 0.0f,   pinf,  0.0f, 1.0f); // +Inf
    setPx(dirty, 21, 12, 0.0f,   0.0f, -pinf, 1.0f); // -Inf
    setPx(dirty, 42, 33, 0.0f, 99999.f, 0.0f, 1.0f); // Firefly (peak finite)
    // Put a huge value in alpha ONLY to verify channelMask=MASK_RGB ignores alpha!
    setPx(dirty,  1,  1, 0.1f,   0.2f,  0.3f, qnan);

    setPx(clean,  7,  9, 1.0f,  42.5f,  2.0f, 1.0f); // Clean peak

    // Create temporary staging + 2 GPU images + result buffers
    CVulkanBuffer stg0, stg1, devOut, hostOut;
    stg0.Create(imgBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST);
    stg1.Create(imgBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST);
    if (void* p0 = stg0.Map()) { std::memcpy(p0, dirty.data(), imgBytes); stg0.Flush(); stg0.Unmap(); }
    if (void* p1 = stg1.Map()) { std::memcpy(p1, clean.data(), imgBytes); stg1.Flush(); stg1.Unmap(); }

    const VkDeviceSize outBytes = VkDeviceSize(2) * kSlotWords * sizeof(u32);
    devOut.Create(outBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true /*gpuOnly*/);
    hostOut.Create(outBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        false, false, true /*hostRead*/);

    VkImage img0 = VK_NULL_HANDLE, img1 = VK_NULL_HANDLE;
    VmaAllocation alloc0 = VK_NULL_HANDLE, alloc1 = VK_NULL_HANDLE;
    VkImageView view0 = VK_NULL_HANDLE, view1 = VK_NULL_HANDLE;

    auto cleanup = [&]() {
        if (view0)  vkDestroyImageView(VulkanHW.m_Device, view0, nullptr);
        if (view1)  vkDestroyImageView(VulkanHW.m_Device, view1, nullptr);
        if (img0)   vmaDestroyImage(VulkanHW.m_Allocator, img0, alloc0);
        if (img1)   vmaDestroyImage(VulkanHW.m_Allocator, img1, alloc1);
        stg0.Destroy(); stg1.Destroy(); devOut.Destroy(); hostOut.Destroy();
    };

    const VkImageUsageFlags imgUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!VK::CreateImage2D(VK_FORMAT_R32G32B32A32_SFLOAT, { W, H }, imgUsage, img0, alloc0, "BadValueTest0") ||
        !VK::CreateImage2D(VK_FORMAT_R32G32B32A32_SFLOAT, { W, H }, imgUsage, img1, alloc1, "BadValueTest1"))
    {
        cleanup();
        Msg("![VK BadValue] SELF-TEST FAIL: could not create test images");
        return false;
    }
    view0 = VK::CreateImageView(img0, VK_FORMAT_R32G32B32A32_SFLOAT);
    view1 = VK::CreateImageView(img1, VK_FORMAT_R32G32B32A32_SFLOAT);

    // Allocate 2 temporary descriptor sets from a tiny local pool
    VkDescriptorPool tmpPool = VK::MakeDescriptorPool(
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
        2, "BadValueSelfTest");
    VkDescriptorSet tmpSets[2] = {};
    if (!tmpPool || !VK::AllocSets(tmpPool, s_prog.setLayout, 2, tmpSets, "BadValueSelfTest"))
    {
        if (tmpPool) vkDestroyDescriptorPool(VulkanHW.m_Device, tmpPool, nullptr);
        cleanup();
        Msg("![VK BadValue] SELF-TEST FAIL: descriptor alloc failed");
        return false;
    }

    VK::DescriptorWriter(tmpSets[0])
        .ImageSampler(0, view0, s_sampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
        .StorageBuffer(1, devOut.GetHandle(), outBytes, 0)
        .Flush();
    VK::DescriptorWriter(tmpSets[1])
        .ImageSampler(0, view1, s_sampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
        .StorageBuffer(1, devOut.GetHandle(), outBytes, 0)
        .Flush();

    // Run on a one-shot command buffer and wait for completion
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpci.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    cpci.queueFamilyIndex = VulkanHW.m_GraphicsFamily;
    vkCreateCommandPool(VulkanHW.m_Device, &cpci, nullptr, &cmdPool);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbai.commandPool        = cmdPool;
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vkAllocateCommandBuffers(VulkanHW.m_Device, &cbai, &cmd);

    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);

    // Init result buffer
    vkCmdUpdateBuffer(cmd, devOut.GetHandle(), 0, outBytes, s_initSlice);
    VK::BufferBarrier(cmd, devOut.GetHandle(),
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    // Upload test images
    VK::ImageBarrier(cmd, img0, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VK::ImageBarrier(cmd, img1, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy copy{};
    copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    copy.imageExtent      = { W, H, 1 };
    vkCmdCopyBufferToImage(cmd, stg0.GetHandle(), img0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    vkCmdCopyBufferToImage(cmd, stg1.GetHandle(), img1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    VK::ImageBarrier(cmd, img0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    VK::ImageBarrier(cmd, img1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    // Dispatch shader on both images
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_prog.pipeline);
    const u32 gx = (W + 7u) / 8u;
    const u32 gy = (H + 7u) / 8u;

    BadValuePush p0{ W, H, 0, MASK_RGB, 50000.0f, 0, 0, 0 };
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_prog.layout, 0, 1, &tmpSets[0], 0, nullptr);
    vkCmdPushConstants(cmd, s_prog.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p0), &p0);
    vkCmdDispatch(cmd, gx, gy, 1);

    BadValuePush p1{ W, H, 1, MASK_RGB, 50000.0f, 0, 0, 0 };
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_prog.layout, 0, 1, &tmpSets[1], 0, nullptr);
    vkCmdPushConstants(cmd, s_prog.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p1), &p1);
    vkCmdDispatch(cmd, gx, gy, 1);

    VK::BufferBarrier(cmd, devOut.GetHandle(),
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferCopy bc{ 0, 0, outBytes };
    vkCmdCopyBuffer(cmd, devOut.GetHandle(), hostOut.GetHandle(), 1, &bc);
    VK::BufferBarrier(cmd, hostOut.GetHandle(),
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);

    vkEndCommandBuffer(cmd);

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    vkCreateFence(VulkanHW.m_Device, &fci, nullptr, &fence);

    VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cmd;
    {
        std::lock_guard<std::mutex> qlk(g_VkQueueMx);
        vkQueueSubmit(VulkanHW.m_GraphicsQueue, 1, &si, fence);
    }
    vkWaitForFences(VulkanHW.m_Device, 1, &fence, VK_TRUE, UINT64_MAX);

    vkDestroyFence(VulkanHW.m_Device, fence, nullptr);
    vkDestroyCommandPool(VulkanHW.m_Device, cmdPool, nullptr);
    vkDestroyDescriptorPool(VulkanHW.m_Device, tmpPool, nullptr);

    hostOut.Invalidate();
    const u32* res = static_cast<const u32*>(hostOut.Map());
    const u32* s0  = res;
    const u32* s1  = res + kSlotWords;

    const u32 dNan   = s0[W_NAN_COUNT];
    const u32 dInf   = s0[W_INF_COUNT];
    const u32 dFf    = s0[W_FF_COUNT];
    const u32 dFirst = s0[W_FIRST_AT];
    const float dPeak = BitsToFloat(s0[W_MOST_BITS]);
    const u32 dPeakAt = s0[W_MOST_AT] & 0x7FFFFFu;
    const u32 dKinds  = s0[W_KINDS];

    const u32 cBad    = s1[W_NAN_COUNT] + s1[W_INF_COUNT] + s1[W_FF_COUNT];
    const float cPeak = BitsToFloat(s1[W_MOST_BITS]);
    const u32 cPeakAt = s1[W_MOST_AT] & 0x7FFFFFu;

    hostOut.Unmap();
    cleanup();

    const bool ok =
        dNan == 1u &&
        dInf == 2u &&
        dFf  == 1u &&
        dFirst == (5u * W + 10u) &&
        std::fabs(dPeak - 99999.0f) < 0.5f &&
        dPeakAt == (33u * W + 42u) &&
        dKinds == (KIND_NAN | KIND_INF | KIND_FIREFLY) &&
        cBad == 0u &&
        std::fabs(cPeak - 42.5f) < 0.01f &&
        cPeakAt == (9u * W + 7u);

    if (ok)
    {
        Msg("[VK BadValue] SELF-TEST PASSED: dirty(NaN=%u Inf=%u ff=%u first=(%u,%u) peak=%.1f@(%u,%u) alphaNaN=ignored), clean(bad=%u peak=%.1f@(%u,%u))",
            dNan, dInf, dFf, dFirst % W, dFirst / W, dPeak, dPeakAt % W, dPeakAt / W,
            cBad, cPeak, cPeakAt % W, cPeakAt / W);
    }
    else
    {
        Msg("![VK BadValue] SELF-TEST FAILED: dirty(NaN=%u Inf=%u ff=%u first=(%u,%u) peak=%.4g@(%u,%u) kinds=0x%x) clean(bad=%u peak=%.4g@(%u,%u))",
            dNan, dInf, dFf, dFirst % W, dFirst / W, dPeak, dPeakAt % W, dPeakAt / W, dKinds,
            cBad, cPeak, cPeakAt % W, cPeakAt / W);
    }
    return ok;
}

} // anonymous namespace

bool Init()
{
    if (s_inited)
        return true;

    BuildInitTemplate();

    if (!s_prog.Create("bad_values.comp.spv",
                       { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                       kRingSlots * kMaxChecks, s_sets,
                       sizeof(BadValuePush), "BadValue"))
    {
        Msg("![VK BadValue] Init failed (bad_values.comp.spv missing or pipeline error)");
        return false;
    }

    VkSamplerCreateInfo sci{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sci.magFilter        = VK_FILTER_NEAREST;
    sci.minFilter        = VK_FILTER_NEAREST;
    sci.mipmapMode       = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU     = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV     = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW     = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(VulkanHW.m_Device, &sci, nullptr, &s_sampler) != VK_SUCCESS)
    {
        s_prog.Destroy();
        return false;
    }

    const VkDeviceSize totalBytes = kRingSlots * kSliceBytes;
    s_devBuf.Create(totalBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true /*gpuOnly*/);
    s_readbackBuf.Create(totalBytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST, false, false, true /*hostRead*/);
    s_readbackPtr = static_cast<u32*>(s_readbackBuf.Map());

    if (!s_devBuf.IsValid() || !s_readbackPtr)
    {
        Destroy();
        return false;
    }

    s_inited = true;
    Msg("[VK BadValue] initialized (ring=%u, maxChecks=%u, default threshold=%.0f)",
        kRingSlots, kMaxChecks, ps_r_bad_value_threshold);
    return true;
}

void Destroy()
{
    s_inited      = false;
    s_frameOpen   = false;
    s_ringCursor  = 0;
    s_activeRing  = 0;
    s_lastLogFrame     = 0;
    s_lastBadSignature = 0;
    s_lastCleanLog     = 0;
    for (FrameRecord& r : s_ring) r = FrameRecord{};

    if (s_readbackPtr)
    {
        s_readbackBuf.Unmap();
        s_readbackPtr = nullptr;
    }
    s_readbackBuf.Destroy();
    s_devBuf.Destroy();

    if (s_sampler != VK_NULL_HANDLE && VulkanHW.m_Device != VK_NULL_HANDLE)
    {
        vkDestroySampler(VulkanHW.m_Device, s_sampler, nullptr);
        s_sampler = VK_NULL_HANDLE;
    }
    s_prog.Destroy();
    std::memset(s_sets, 0, sizeof(s_sets));
}

bool Enabled()
{
    return s_inited && ps_r_bad_value > 0;
}

void BeginFrame(VkCommandBuffer cmd, u32 frameNum)
{
    s_frameOpen = false;
    if (!Enabled() || cmd == VK_NULL_HANDLE)
        return;

    s_activeRing = s_ringCursor % kRingSlots;
    ++s_ringCursor;

    // Drain findings from kRingSlots frames ago before reusing this slot.
    ProcessCompletedRingSlot(s_activeRing);

    FrameRecord& rec = s_ring[s_activeRing];
    rec.frameNum = frameNum;
    rec.count    = 0;
    rec.written  = false;

    const VkDeviceSize offset = VkDeviceSize(s_activeRing) * kSliceBytes;
    vkCmdUpdateBuffer(cmd, s_devBuf.GetHandle(), offset, kSliceBytes, s_initSlice);
    VK::BufferBarrier(cmd, s_devBuf.GetHandle(),
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        offset, kSliceBytes);

    s_frameOpen = true;
}

void Check(VkCommandBuffer cmd, VkImage image, VkImageView view, VkExtent2D extent,
           VkImageLayout currentLayout, const char* name,
           u32 channelMask, float thresholdOverride)
{
    if (!s_frameOpen || cmd == VK_NULL_HANDLE || view == VK_NULL_HANDLE ||
        extent.width == 0 || extent.height == 0)
        return;

    FrameRecord& rec = s_ring[s_activeRing];
    if (rec.count >= kMaxChecks)
        return;

    const bool needTransition = (currentLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    if (needTransition && image == VK_NULL_HANDLE)
        return;

    const u32 slot = rec.count++;
    CheckMeta& m = rec.checks[slot];
    std::snprintf(m.name, sizeof(m.name), "%s", name ? name : "unnamed");
    m.width  = extent.width;
    m.height = extent.height;

    const VkImageLayout bindLayout = needTransition ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : currentLayout;

    if (needTransition)
    {
        VK::ImageBarrier(cmd, image,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    else if (image != VK_NULL_HANDLE)
    {
        VK::ImageBarrier(cmd, image,
            currentLayout, currentLayout,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    else
    {
        VK::MemoryBarrier(cmd,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    const u32 setIdx = s_activeRing * kMaxChecks + slot;
    const VkDeviceSize sliceOffset = VkDeviceSize(s_activeRing) * kSliceBytes;

    VK::DescriptorWriter(s_sets[setIdx])
        .ImageSampler(0, view, s_sampler, bindLayout)
        .StorageBuffer(1, s_devBuf.GetHandle(), kSliceBytes, sliceOffset)
        .Flush();

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_prog.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_prog.layout, 0, 1, &s_sets[setIdx], 0, nullptr);

    const float thresh = (thresholdOverride > 0.f) ? thresholdOverride : ps_r_bad_value_threshold;
    BadValuePush push{ extent.width, extent.height, slot, channelMask, thresh, 0, 0, 0 };
    vkCmdPushConstants(cmd, s_prog.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (extent.width + 7u) / 8u, (extent.height + 7u) / 8u, 1u);

    if (needTransition)
    {
        VK::ImageBarrier(cmd, image,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
    }
}

void EndFrame(VkCommandBuffer cmd)
{
    if (!s_frameOpen || cmd == VK_NULL_HANDLE)
        return;

    FrameRecord& rec = s_ring[s_activeRing];
    if (rec.count > 0)
    {
        const VkDeviceSize offset    = VkDeviceSize(s_activeRing) * kSliceBytes;
        const VkDeviceSize copyBytes = VkDeviceSize(rec.count) * kSlotWords * sizeof(u32);

        VK::BufferBarrier(cmd, s_devBuf.GetHandle(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            offset, copyBytes);

        VkBufferCopy region{ offset, offset, copyBytes };
        vkCmdCopyBuffer(cmd, s_devBuf.GetHandle(), s_readbackBuf.GetHandle(), 1, &region);

        VK::BufferBarrier(cmd, s_readbackBuf.GetHandle(),
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT,
            offset, copyBytes);

        rec.written = true;
    }
    s_frameOpen = false;
}

void RequestSelfTest()
{
    s_selfTestRequested.store(true, std::memory_order_release);
}

void RunSelfTestIfRequested(VkCommandBuffer /*cmd*/)
{
    if (s_selfTestRequested.exchange(false, std::memory_order_acq_rel))
        ExecuteGpuSelfTest();
}

}} // namespace VK::BadValue
