#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require
// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).
//
// REFLECTION RAYS of bare metal and glaze (r_surface_rays): one ray for 2x2 pixels, spread by the
// roughness, so a thing close to the tile is sharp and a far one soft.
//
// The ray meets the same scene as everybody else: the level, and on top of it people, doors and
// props whether the camera sees them or not, and the player's own body (RTDyn). A level hit takes
// its light from the world radiance cache, a moving one from the probes, sun and lamps.
#define RT_SET      0
#define RT_B_TLAS   0
#define RT_B_VERTS  1
#define RT_B_MATS   2
#define RT_B_ALBEDO 3
#define RT_TEX_SET  1
#define RT_RIGID_GI
#define RT_SELF_ROW   992u     // RTDyn::kSelfRow
#define RT_RIGID_LAST 1023u
#define RT_B_LIGHTS 9
#define RT_LIGHTS
#include "light_atten.glsl"
#include "rt_shade.glsl"

#define DDGI_SET      0
#define DDGI_B_CONSTS 4
#define DDGI_B_IRR    5
#define DDGI_B_DEP    6
#define DDGI_SAMPLE
#include "ddgi_common.glsl"
#define DDGI_B_SKYSH   7
#define DDGI_B_SKYCUBE 8
#include "ddgi_sky.glsl"
#define WRC_SET      0
#define WRC_B_CONSTS 11
#define WRC_B_CELLS  12
#define WRC_B_LIST   13
#define WRC_B_CTRL   14
#include "wrc_common.glsl"
#include "wrc_material.glsl"
#include "surface_rays.glsl"

// Two rows a leaf: vertex and index addresses; texture, 32-bit indices, odd half, no texture.
layout(std430, set = 0, binding = 15) readonly buffer RaysRows { uvec4 raysRow[]; };
uvec4 rtRigidRow(uint i) { return raysRow[i]; }

layout(rgba16f, set = 0, binding = 18) uniform writeonly image2D outRay;     // light, length of the ray
layout(r32ui,   set = 0, binding = 19) uniform writeonly uimage2D outGuide;
layout(std430, set = 0, binding = 24) buffer RaysList { uint head[8]; uint tiles[]; };   // head[3]: what was met, bit 1 = in hands, above it the pixels in the world

layout(local_size_x = 8, local_size_y = 8) in;

vec2 raysNoise(ivec2 p)
{
    // Interleaved gradient noise, walked through time by the R2 sequence.
    float a = fract(52.9829189 * fract(dot(vec2(p), vec2(0.06711056, 0.00583715))));
    float b = fract(52.9829189 * fract(dot(vec2(p.yx) + 47.0, vec2(0.06711056, 0.00583715))));
    return fract(vec2(a, b) + float(rf.misc.z & 63u) * vec2(0.7548776662, 0.5698402910));
}

vec3 raysAmbient(vec3 P, vec3 N, vec3 V)
{
    float f   = ddgiVolumeFade(P);
    vec3  sky = ddgiSkyIrradiance(N) * ddgi.skyColor.w;
    return f <= 0.0 ? sky : mix(sky, ddgiSampleIrradiance(P, N, V), f);
}

vec3 raysLight(RTHit h, vec2 bary, vec3 dir)
{
    if (rtRigid(h.prim)) {
        vec3 rho  = rtRigidRow(rtRigidBase(h.prim) + 1u).w != 0u ? vec3(0.12) : rtHitAlbedo(h.prim, bary, h.dist);
        vec3 light = raysAmbient(h.pos, h.nrm, -dir)
                   + ddgi.sunColor.rgb * rtDirectSun(h, ddgi.sunDir.xyz, ddgi.sunDir.w)
                   + rtShadeLights(h.pos, h.nrm, ddgi.casc.z, 1e30, 0.0, -1);
        return rho * light;
    }
    vec3 rho = rtHitAlbedo(h.prim, bary, h.dist);
    vec3 cached; uint key, update, slot;
    // A cell is a noisy square of 12 cm or more: every ray asks one of the cells around, so the
    // squares melt into each other.
    int  level = wrcLevel(h.pos);
    vec2 to    = (raysNoise(ivec2(gl_GlobalInvocationID.xy) + ivec2(gl_WorkGroupID.x * 13u, 29)) * 2.0 - 1.0) * wrcCellSize(level);
    vec3 side  = normalize(cross(abs(h.nrm.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), h.nrm));
    vec3 there = h.pos + side * to.x + cross(h.nrm, side) * to.y;
    float known = wrcQuerySlotLevel(level, there, h.nrm, cached, key, update, slot);
    if (update != WRC_NO_UPDATE)
        wrcSubmitLinear(update, h.pos, h.nrm, wrcHitAlbedo(h, bary));
    if (known > 0.0) {
        // The light of the cell on the texture of this very spot, as the screen shows the wall. The
        // cell was lit through many spots of the texture, so it is divided by their mean.
        return cached * ddgi.skyColor.w * min(rho / max(wrcHitAlbedo(h, bary, 8.0), vec3(0.02)), vec3(2.0));
    }
    return rho * (raysAmbient(h.pos, h.nrm, -dir) + ddgi.sunColor.rgb * rtDirectSun(h, ddgi.sunDir.xyz, ddgi.sunDir.w));
}

// Visible normals of GGX (Heitz 2018), V and the result in the frame of N.
vec3 visibleNormal(vec3 V, float a, vec2 u)
{
    vec3  Vh = normalize(vec3(a * V.x, a * V.y, V.z));
    float l2 = dot(Vh.xy, Vh.xy);
    vec3  T1 = l2 > 1e-7 ? vec3(-Vh.y, Vh.x, 0.0) * inversesqrt(l2) : vec3(1.0, 0.0, 0.0);
    vec3  T2 = cross(Vh, T1);
    float r = sqrt(u.x), phi = 6.28318530718 * u.y;
    float t1 = r * cos(phi), t2 = r * sin(phi), s = 0.5 * (1.0 + Vh.z);
    t2 = mix(sqrt(max(0.0, 1.0 - t1 * t1)), t2, s);
    vec3 H = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    return normalize(vec3(a * H.x, a * H.y, max(H.z, 1e-4)));
}

// The flat side the pixel lies on, from the depth around it. r.N carries the relief of the texture,
// and on the edge of a joint it lies almost along the wall. No plane (an edge all round): r.N.
vec3 raysPlane(ivec2 px, SurfaceRecord r, vec3 toP)
{
    vec3 d[2];
    for (int a = 0; a < 2; ++a) {
        float best = 1e30;
        for (int s = -1; s <= 1; s += 2) {
            ivec2 q = px + (a == 0 ? ivec2(s, 0) : ivec2(0, s));
            if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, ivec2(rf.res.xy)))) continue;
            float z = raysDepth(q, r.hud);
            if (z <= 0.0 || abs(z - r.z) >= best) continue;
            best = abs(z - r.z);
            d[a] = (raysView(q, z, r.hud) - toP) * float(s);
        }
        if (best > 0.05 * r.z) return r.N;
    }
    vec3  n = cross(d[0], d[1]);
    float l = length(n);
    if (l < 1e-12) return r.N;
    n *= (dot(n, toP) > 0.0 ? -1.0 : 1.0) / l;          // to the eye; r.N may lean behind the wall
    return n;
}

void main()
{
    giBalanced = ddgi.edge.w < 0.0;
    uint  t  = tiles[gl_WorkGroupID.x];
    ivec2 hp = ivec2(t & 0xffffu, t >> 16u) * 8 + ivec2(gl_LocalInvocationID.xy);
    if (any(greaterThanEqual(hp, imageSize(outGuide)))) return;
    imageStore(outGuide, hp, uvec4(0u));

    // One pixel of the four stands for the quad, another one every frame.
    SurfaceRecord r;
    ivec2 px = ivec2(0);
    bool  found = false;
    for (uint i = 0u; i < 4u && !found; ++i) {
        uint k = (i + rf.misc.z) & 3u;
        px = hp * 2 + ivec2(k & 1u, (k >> 1u) ^ (k & 1u));
        found = all(lessThan(px, ivec2(rf.res.xy))) && raysRecord(px, r);
    }
    if (!found) return;

    if (!r.hud) { if (head[3] < 4u * 1024u) atomicAdd(head[3], 4u); }
    else if ((head[3] & 2u) == 0u) atomicOr(head[3], 2u);
    vec3 toP = raysView(px, r.z, r.hud);
    vec3 V   = -normalize(toP);
    vec3 T   = normalize(cross(abs(r.N.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), r.N));
    vec3 B   = cross(r.N, T);
    vec2 u   = raysNoise(hp);
    vec3 H   = visibleNormal(vec3(dot(V, T), dot(V, B), max(dot(V, r.N), 0.02)), r.rough * r.rough, vec2(u.x * 0.8, u.y));
    vec3 R   = reflect(-V, T * H.x + B * H.y + r.N * H.z);
    if (dot(R, r.N) <= 0.02) R = reflect(-V, r.N);

    // The body of the player is not in the way of what he holds in his hands.
    uint mask = rf.misc.w & (r.hud ? ~8u : ~0u);
    vec3 o    = rf.camPos.xyz + toP + r.N * (0.01 + 0.002 * r.z);
    vec2 bary;
    RTHit h = rtTraceGeometry(o, R, 0.01, rf.camPos.w, mask, bary);
    vec3 light = h.hit ? raysLight(h, bary, R) : ddgiSkyRadiance(R) * ddgi.skyColor.w;
    // The relief may turn the ray into the wall it starts from. When it comes out behind and meets
    // nothing there, that is no sky: the wall is in the way.
    if (!h.hit) {
        SurfaceRecord e = r;
        e.z = raysDepth(px, r.hud);          // the record holds it rounded, too coarse for a plane
        if (dot(R, raysPlane(px, e, raysView(px, e.z, r.hud))) < 0.0) light = vec3(0.0);
    }
    imageStore(outRay, hp, vec4(min(light, vec3(200.0)), h.hit ? h.dist : rf.camPos.w));
    // Keep the traced subpixel and material for reprojection.
    uint sampleBits = (uint(px.x & 1) << 9u) | (uint(px.y & 1) << 10u) | (r.glaze ? 2048u : 0u);
    imageStore(outGuide, hp, uvec4(raysGuide(r.z, r.hud, rf.misc.x) | sampleBits));
}
