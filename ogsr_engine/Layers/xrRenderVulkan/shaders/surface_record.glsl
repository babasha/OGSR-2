// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).
//
// What a mirroring pixel leaves for the reflection rays (r_surface_rays, vk_surface_rays.h).
//
// The colour pass knows the material, the normal with its bumps and the reflection it has just
// added; the ray pass runs after it. One record per pixel, 16 bytes, written only by bare metal
// and glaze. The last word orders them: a newer frame is less (the tag counts down), then the
// weapon in hands before the world, then the nearer depth. atomicMin on it leaves the nearest
// surface whatever the drawing order, and nothing has to be cleared between frames.
//
// SURF_SET must be defined. Fragment shaders include it through surface_reflect.glsl.
#ifndef SURFACE_RECORD_GLSL
#define SURFACE_RECORD_GLSL

const uint SURF_TILE = 16u;

layout(std430, set = SURF_SET, binding = SURF_B_TILES) SURF_ACCESS buffer SurfTiles {
    uvec4 surfHead;      // width, height, tag of this frame (0 = off), tiles in a row
    uint  surfTile[];    // tag of the last frame with a record in this tile
};
layout(std430, set = SURF_SET, binding = SURF_B_RECORDS) SURF_ACCESS buffer SurfRecords { uvec4 surfRecord[]; };

struct SurfaceRecord {
    vec3  N;
    float z;         // view depth, metres
    float rough;
    bool  glaze, hud;
    vec3  weight;    // the mirrored fraction, everything the pixel does to it included
    vec3  env;       // what the pixel already shows in that mirror
};

uint surfPack9995(vec3 c)
{
    c = clamp(c, vec3(0.0), vec3(65408.0));
    float top = max(max(c.r, c.g), max(c.b, 1e-7));
    int   e   = clamp(int(floor(log2(top))) + 16, 0, 31);
    float k   = exp2(float(24 - e));
    if (floor(top * k + 0.5) >= 512.0) { ++e; k *= 0.5; }
    uvec3 m = uvec3(min(floor(c * k + 0.5), vec3(511.0)));
    return m.r | (m.g << 9u) | (m.b << 18u) | (uint(min(e, 31)) << 27u);
}
vec3 surfUnpack9995(uint v)
{
    return vec3(v & 511u, (v >> 9u) & 511u, (v >> 18u) & 511u) * exp2(float(int(v >> 27u) - 24));
}
uint surfPackNormal(vec3 n)
{
    vec2 p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    if (n.z < 0.0) p = (1.0 - abs(p.yx)) * vec2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
    return packSnorm2x16(p);
}
vec3 surfUnpackNormal(uint v)
{
    vec2 p = unpackSnorm2x16(v);
    vec3 n = vec3(p, 1.0 - abs(p.x) - abs(p.y));
    float t = max(-n.z, 0.0);
    n.xy += vec2(n.x >= 0.0 ? -t : t, n.y >= 0.0 ? -t : t);
    return normalize(n);
}

uint surfWord(SurfaceRecord r, uint tag)
{
    return (tag << 24u) | (r.hud ? 0u : 1u << 23u) | ((packHalf2x16(vec2(r.z, 0.0)) & 0xffffu) << 7u)
         | (uint(clamp(r.rough, 0.0, 1.0) * 63.0 + 0.5) << 1u) | (r.glaze ? 1u : 0u);
}
SurfaceRecord surfDecode(uvec4 v)
{
    SurfaceRecord r;
    r.N      = surfUnpackNormal(v.x);
    r.weight = surfUnpack9995(v.y);
    r.env    = surfUnpack9995(v.z);
    r.z      = unpackHalf2x16((v.w >> 7u) & 0xffffu).x;
    r.rough  = float((v.w >> 1u) & 63u) / 63.0;
    r.glaze  = (v.w & 1u) != 0u;
    r.hud    = (v.w & (1u << 23u)) == 0u;
    return r;
}
#endif
