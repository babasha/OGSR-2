// The opaque scene and its depth as the glass sees them (shaders/glass.glsl,
// env bindings 40 and 41). Implemented in vk_hd_pane.inl.
#pragma once
#include "HW_Vulkan.h"

namespace VK {
struct FrameContext;
namespace GlassBackdrop {

void Prepare(VkCommandBuffer cmd);    // (re)create at the render size; outside a render pass
bool Views(VkImageView& scene, VkImageView& depth, VkSampler& sceneSampler, VkSampler& depthSampler);
u32  Generation();                    // bumped with every new pair of images
void Capture(FrameContext& ctx, const VkRect2D* part = nullptr);   // copy colour and depth, right before the glass draws; part = a piece of the screen (vk_wallmarks.cpp)
void Destroy();

}}  // namespace VK::GlassBackdrop
