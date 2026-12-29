#version 460
#extension GL_GOOGLE_include_directive : require
// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).
//
// Collects the 16x16 tiles that hold a mirror this frame. Everything after runs on this list,
// so a frame without mirrors pays for this one read of the tile tags.
#include "surface_rays.glsl"

layout(std430, set = 0, binding = 24) buffer RaysList {
    uint groups, groupsY, groupsZ, pad0;                 // VkDispatchIndirectCommand
    uint vertexCount, instanceCount, firstVertex, firstInstance;   // VkDrawIndirectCommand
    uint tiles[];
};
layout(local_size_x = 64) in;
void main()
{
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(surfTile.length()) || i >= surfHead.w * ((surfHead.y + SURF_TILE - 1u) / SURF_TILE)) return;
    if (surfTile[i] != rf.misc.x) return;
    uint at = atomicAdd(groups, 1u);
    atomicAdd(instanceCount, 1u);
    tiles[at] = (i / surfHead.w) << 16u | (i % surfHead.w);
}
