#pragma once
#include "vk_gfx_pipeline.h"
#include "vk_pass_context.h"
#include "vk_rr_guides.h"

namespace VK::FoliageRR {
using Pairs = xr_vector<std::pair<VkPipeline, VkPipeline>>;

// Guide formats are fixed, but the targets can appear and disappear at run time.
// Build twins with the same shader, cutout, specialization and vertex input.
template<class... Args>
VkPipeline Build(Pairs& pairs, GfxPipelineBuilder& b, bool writes, const char* tag, Args... args)
{
    VkPipeline plain = b.Build(tag, args...);
    if (!plain) return VK_NULL_HANDLE;
    const VkColorComponentFlags mask = writes ? 0xfu : 0u;
    b.Color(RRGuide::NormalFormat(),mask).Color(RRGuide::DiffAlbFormat(),mask).Color(RRGuide::SpecAlbFormat(),mask);
    auto guided = b.Build(tag, args...);
    pairs.emplace_back(plain, guided);
    if (!guided) Msg("![Foliage RR] missing MRT pipeline, using colour-only pass");
    return plain;
}

inline void Release(Pairs& pairs, VkDevice dev)
{
    for (auto& pair : pairs)
        if (pair.second) vkDestroyPipeline(dev, pair.second, nullptr);
    pairs.clear();
}

inline bool Begin(VkCommandBuffer cmd, const FrameContext& ctx, const Pairs& pairs)
{
    bool enabled = RRGuide::Ready() && !pairs.empty();
    if (enabled)
        for (const auto& p : pairs) if (!p.second) { enabled=false; break; }
    RenderingBuilder rb(ctx.extent);
    rb.Color(ctx.colorView);
    if (enabled) RRGuide::Attach(rb);
    rb.Depth(ctx.depthView, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE).BeginFlipped(cmd);
    return enabled;
}

inline VkPipeline Pick(const Pairs& pairs, VkPipeline p, bool enabled)
{
    if (!enabled) return p;
    for (const auto& pair : pairs)
        if (pair.first == p) return pair.second;
    R_ASSERT(false);
    return VK_NULL_HANDLE;
}
} // namespace VK::FoliageRR
