// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

// Half-resolution AO. Standalone mode replaces GTAO, hybrid mode takes
// the minimum. Both feed the RT denoiser and leave the SSIL target intact.
#pragma once
#include "HW_Vulkan.h"
#include "vk_pass_ssao.h"   // VK::ProjTerms (shared depth-reconstruction terms)

namespace VK { namespace RTAOPass {

// Pipelines + sets. Call after the shader manager exists; a failure here is not
// fatal (RTAO simply stays off and GTAO keeps running alone).
bool Init(VkDescriptorSetLayout resolveLayout, VkFormat fullFormat);
void Destroy();

// Device supports ray query, init succeeded, r_rtao is on and the RT scene has a
// TLAS covering the camera. SSAOPass tests this before calling Overlay.
bool Enabled();

// Called after Enabled() with raw targets in COLOR_ATTACHMENT_OPTIMAL.
void Overlay(VkCommandBuffer cmd, VkImageView aoView, VkImageView ilView, VkExtent2D extent,
             VkImageView depthView, VkImageView normalView, VkSampler sampNear,
             const ProjTerms& pt, float jitterPhase, bool hybrid, bool hasIL);

// Optional replacement for the bilateral draw. False selects the ordinary resolve.
bool UpsampleContacts(VkCommandBuffer cmd, VkImageView dst, VkExtent2D extent,
                      VkDescriptorSet resolveSet, SSAOPass::SSAOPush push);

}}  // namespace VK::RTAOPass
