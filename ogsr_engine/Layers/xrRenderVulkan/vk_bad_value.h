// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

// ============================================================================
//  GPU BAD-VALUE DETECTOR (vk_bad_value) — NaN / Inf / firefly scanner
// ============================================================================
//  Scans key render targets (SSAO, SSIL, GatherGI, MotionVec, RR guides,
//  SceneColor HDR, DLSS/FSR output, Bloom) on the GPU via bad_values.comp.spv
//  and reads back the compact per-pass summary kSlots frames later via a
//  zero-stall ring buffer (same pattern as vk_hzb_readback).
//
//  Controlled by:
//    r_bad_value 0|1|2         — 0 off, 1 log bad pixels, 2 verbose (also clean peaks)
//    r_bad_value_threshold F   — firefly threshold (default 50000.0)
//    r_bad_value_test          — run a GPU self-test with synthetic NaN/Inf/firefly
// ============================================================================
#pragma once
#include "HW_Vulkan.h"

namespace VK { namespace BadValue {

// Channel bitmasks for Check()
constexpr u32 MASK_R    = 0x1u;
constexpr u32 MASK_RG   = 0x3u;
constexpr u32 MASK_RGB  = 0x7u;
constexpr u32 MASK_RGBA = 0xFu;

bool Init();
void Destroy();

// True when r_bad_value > 0 and pipeline/buffers initialized.
bool Enabled();

// Call once per frame before any Check() calls (outside a rendering scope).
// Drains the completed readback from kSlots frames ago and clears this frame's GPU slice.
void BeginFrame(VkCommandBuffer cmd, u32 frameNum);

// Inspect one 2D float/color render target. Must be called OUTSIDE a rendering scope.
// - If currentLayout is SHADER_READ_ONLY_OPTIMAL or GENERAL, binds in-place with a
//   visibility barrier (image may be VK_NULL_HANDLE in that case).
// - If currentLayout is COLOR_ATTACHMENT_OPTIMAL, image MUST be valid; transitions
//   COLOR_ATTACHMENT -> SHADER_READ_ONLY for the dispatch and restores COLOR_ATTACHMENT.
void Check(VkCommandBuffer cmd, VkImage image, VkImageView view, VkExtent2D extent,
           VkImageLayout currentLayout, const char* name,
           u32 channelMask = MASK_RGB, float thresholdOverride = 0.f);

// Copy this frame's GPU results to the host readback ring (call after last Check()).
void EndFrame(VkCommandBuffer cmd);

// Console command `r_bad_value_test` — schedules a synchronous GPU self-test
// on the render thread (injects known NaN, +Inf, -Inf, firefly and clean peak
// into tiny test images, runs bad_values.comp.spv, verifies every counter).
void RequestSelfTest();
void RunSelfTestIfRequested(VkCommandBuffer cmd);

}} // namespace VK::BadValue
