// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).
//
// ============================================================================
//  LAMP RAYS (vk_lamp_rays) - every point/spot lamp from one ray per pixel
// ============================================================================
//  Replaces the spot atlas and the point cubes where rays are available. Each
//  pixel picks one lamp by how uncertain its light is there and traces it.
//  Receivers add up all lamps with the remembered visibility of their 8x8 tile
//  and correct the picked one by the ray. See shaders/lamp_tiles.glsl.
// ============================================================================
#pragma once
#include "HW_Vulkan.h"
#include "vk_pass_ssao.h"   // VK::ProjTerms

namespace VK { namespace LampRays {

// The settings ask for it.
bool Wanted();
// False while the pipelines are still being built in the background. DDGI::Update asks for them.
bool Init();
bool Building();

// r_sample_lamps 2 with everything it needs: no lamp gets a shadow map then.
bool Active();

// Per frame, outside a render pass, after the prepass and the cluster cull,
// with the scene depth in SHADER_READ_ONLY. A frame that cannot trace leaves
// all lamps unshadowed instead of last frame's records.
void Execute(VkCommandBuffer cmd, VkExtent2D extent, VkImageView depthView,
             VkImageView normalView, const ProjTerms& pt, const Fmatrix& viewProj);

void Destroy();

}} // namespace VK::LampRays
