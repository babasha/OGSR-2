#version 460
// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).
//
// A quad for every tile of the list: no other pixel runs the fragment shader.
layout(std430, set = 0, binding = 24) readonly buffer RaysList { uint head[8]; uint tiles[]; };
layout(push_constant) uniform PC { vec2 scale; } pc;     // 32 / render size: a tile in ndc
void main()
{
    uint t = tiles[gl_InstanceIndex];
    vec2 c = vec2(uvec2(gl_VertexIndex == 1 || gl_VertexIndex >= 4 ? 1 : 0, gl_VertexIndex == 2 || gl_VertexIndex == 3 || gl_VertexIndex == 5 ? 1 : 0));
    gl_Position = vec4((vec2(t & 0xffffu, t >> 16u) + c) * pc.scale - 1.0, 0.0, 1.0);
}
