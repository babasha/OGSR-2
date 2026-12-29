// xrRenderVulkan — FSR 1 (EASU upscale + RCAS sharpen).
//
// The spatial upscaler: one frame in, one frame out, no motion vectors, jitter or
// history, so it runs on any card that runs the renderer at all. It works on the
// tonemapped, display-referred image - the order FSR 1 asks for:
//
//   scene (render res) -> tonemap composite (render res) -> EASU -> RCAS
//   -> swapchain (display res) -> UI (display res, never scaled)
//
// The quality modes are the FSR 3.1 ones (r_fsr_quality): 1.0 / 1.5 / 1.7 / 2.0 / 3.0x.
#pragma once
#include "vk_core.h"

namespace VK { namespace Fsr1 {

// r_fsr1, unless a temporal upscaler has the frame (DLSS or FSR 3.1 win).
bool Enabled();
bool Upscaling();   // true when the current mode renders below display res
void GetRenderExtent(u32 displayW, u32 displayH, u32& outW, u32& outH);

// Tonemap side. BeginInput returns the render-res LDR target, already in
// COLOR_ATTACHMENT_OPTIMAL, that the composite has to draw into; VK_NULL_HANDLE
// means the pass cannot run and the composite draws to the swapchain as usual.
// It has the swapchain's format, so the composite's pipelines serve both.
VkImageView BeginInput(VkCommandBuffer cmd, VkExtent2D render, VkExtent2D display);

// EASU + RCAS from that input into `dst` (display res, COLOR_ATTACHMENT_OPTIMAL).
// `dither` is the output dither amplitude in 8-bit LSBs (the composite's r_dither).
void Execute(VkCommandBuffer cmd, VkImageView dst, float dither);

void Destroy();

}} // namespace VK::Fsr1
