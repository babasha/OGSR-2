// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).
//
// ============================================================================
//  SURFACE RAYS (vk_surface_rays) - the real world in bare metal and glaze
// ============================================================================
//  r_surface_reflect gives those surfaces the light AROUND them. With
//  r_surface_rays a ray per 2x2 pixels finds what stands there: the room, a
//  window, a man walking past, behind the camera too.
//
//  Colour pass:  a mirroring pixel writes a record (shaders/surface_record.glsl).
//  Execute():    tiles with records -> rays at half resolution -> filter and
//                history -> the difference to what the pixel shows is added.
//  A frame without mirrors reads the tile tags and stops there.
// ============================================================================
#pragma once
#include "HW_Vulkan.h"

namespace VK {
struct FrameContext;

namespace SurfaceRays {

bool Active();          // both switches on and the ray world is there

// People, props and the player himself join the ray scene only while something on the screen
// can show them: the pass reports what it met, a few frames late.
bool  NeedsPlayer();    // glaze or bare metal in the world
bool  AsksForPeople(); // only the weapon in hands mirrors: tell PeopleNear whether anybody is close
void  PeopleNear(bool any);
float BodyReach();      // metres; the weapon in hands shows only those close by; 0 = nobody

// Before EnvLight::Update: the buffers of the records, and the tag of this frame.
void Begin(VkCommandBuffer cmd, VkExtent2D extent);
VkBuffer Tiles();
VkBuffer Records();
u32      Generation();  // bumps when either buffer is replaced

void Execute(const FrameContext& ctx);
void Destroy();

}} // namespace VK::SurfaceRays
