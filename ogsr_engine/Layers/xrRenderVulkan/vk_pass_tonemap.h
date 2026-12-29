// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

// xrRenderVulkan — tonemap / exposure composite pass.
//
// Runs after every scene pass: reads the HDR scene target (vk_scene_color),
// applies exposure + a Reinhard-with-white operator (R4 combine_tonemap.ps),
// and writes the result to the swapchain image. The UI pass then draws on top
// of the swapchain (UI is NOT tonemapped).
#pragma once
#include "vk_core.h"
#include "vk_pass_context.h"

namespace VK {

namespace TonemapPass {
    bool Init();
    void Destroy();
}

// What belongs to the scene and not to the display: the puddles, then the air over them.
// Drawn at render resolution over a copy, the meter keeps reading the scene itself. image/view
// come in as the scene and leave as the picture for the upscaler or, without one, the composite.
// Both are in COLOR_ATTACHMENT.
void PrepareScene(FrameContext& ctx, VkImage& image, VkImageView& view);
// Composite the upscaler's output, or that picture, to the swapchain image[imageIndex].
void Pass_TonemapComposite(FrameContext& ctx, VkImage scene, VkImageView sceneView);
// RENDER_THREAD_PLAN step 8: the exposure enclosure rays, PREPARE phase (extract side).
void Tonemap_ExtractEnclosure();
// Five-ray roof fraction from this frame's prepare slot, or -1 if unavailable.
float Tonemap_EnclosureSample();

}  // namespace VK
