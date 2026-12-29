// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).
//
// Shared by the reflection ray passes (vk_surface_rays.cpp): frame block, buffers, images.
#ifndef SURFACE_RAYS_GLSL
#define SURFACE_RAYS_GLSL

#define SURF_SET       0
#define SURF_B_TILES   16
#define SURF_B_RECORDS 17
#define SURF_ACCESS    readonly
#include "surface_record.glsl"

layout(std140, set = 0, binding = 20) uniform RaysFrame {
    vec4  camDir;        // unit
    vec4  camRightT;     // right * tan(fov/2)
    vec4  camTopT;
    vec4  hudRightT;     // the same basis for hands and weapon, which have a field of view of their own
    vec4  hudTopT;
    vec4  camPos;        // w = reach of a ray, metres
    vec4  zp;            // proj _33, _43; z, w = jitter in ndc
    vec4  hudZp;         // _33, _43 of hands and weapon, and the far end of their depth range
    vec4  res;           // render size, 1 / size
    mat4  prevVP;
    uvec4 misc;          // tag, tag of the previous frame (0 = no history), frame index, ray mask
    vec4  tune;          // x = longest history in frames, z = debug view
} rf;

layout(set = 0, binding = 10) uniform sampler2D uDepth;

// Half resolution. Guide: depth (half) << 16 | glaze << 11 | subpixel << 9 | hud << 8 | tag.
uint raysGuide(float z, bool hud, uint tag)
{
    return (packHalf2x16(vec2(z, 0.0)) << 16u) | (hud ? 256u : 0u) | tag;
}
float raysGuideZ(uint g) { return unpackHalf2x16(g >> 16u).x; }

// View depth of a pixel, 0 = it belongs to the other world (hands against the level).
float raysDepth(ivec2 px, bool hud)
{
    float d = texelFetch(uDepth, px, 0).r;
    if (hud != (d < rf.hudZp.z)) return 0.0;
    return hud ? rf.hudZp.y / (d / rf.hudZp.z - rf.hudZp.x) : rf.zp.y / (d - rf.zp.x);
}

// The record of a full-resolution pixel, if it is what the screen shows there.
bool raysRecord(ivec2 px, out SurfaceRecord r)
{
    uvec4 v = surfRecord[uint(px.y) * surfHead.x + uint(px.x)];
    if ((v.w >> 24u) != rf.misc.x) return false;
    r = surfDecode(v);
    float z = raysDepth(px, r.hud);
    return z != 0.0 && abs(z - r.z) < (r.hud ? 0.002 : 0.02) + 0.01 * z;
}

// From the eye to the surface, metres.
vec3 raysView(ivec2 px, float z, bool hud)
{
    vec2 ndc = vec2((float(px.x) + 0.5) * rf.res.z * 2.0 - 1.0, 1.0 - (float(px.y) + 0.5) * rf.res.w * 2.0) - rf.zp.zw;
    return (rf.camDir.xyz + (hud ? rf.hudRightT.xyz : rf.camRightT.xyz) * ndc.x
                          + (hud ? rf.hudTopT.xyz   : rf.camTopT.xyz)   * ndc.y) * z;
}
#endif
