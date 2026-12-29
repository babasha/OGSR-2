#version 460
#extension GL_GOOGLE_include_directive : require
// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).
//
// Puts the traced light into the mirrors: added over the scene is the difference between what the
// ray saw and what the pixel already shows there, so without a ray the surface keeps its look.
#include "surface_rays.glsl"
layout(set = 0, binding = 21) uniform sampler2D  uLight;      // this frame's
layout(set = 0, binding = 22) uniform usampler2D uGuide;
layout(location = 0) out vec4 outColor;
void main()
{
    ivec2 px = ivec2(gl_FragCoord.xy);
    SurfaceRecord r;
    if (!raysRecord(px, r)) discard;

    ivec2 size = textureSize(uGuide, 0);
    vec2  at   = (vec2(px) + 0.5) * 0.5 - 0.5;
    ivec2 base = ivec2(floor(at));
    vec2  f    = at - vec2(base);
    vec3  light = vec3(0.0);
    float weight = 0.0;
    for (int k = 0; k < 4; ++k) {
        ivec2 o = ivec2(k & 1, k >> 1);
        ivec2 q = clamp(base + o, ivec2(0), size - 1);
        uint  g = texelFetch(uGuide, q, 0).r;
        if ((g & 255u) != rf.misc.x || ((g & 256u) != 0u) != r.hud) continue;
        float w = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y) + 0.01;
        w *= exp(-abs(raysGuideZ(g) - r.z) / (0.01 * r.z + 0.003));
        light += texelFetch(uLight, q, 0).rgb * w;
        weight += w;
    }
    if (weight < 1e-4) discard;
    light /= weight;

    if (rf.tune.z > 0.5) { outColor = vec4(rf.tune.z < 1.5 ? light : r.weight * light, 0.0); return; }
    if (!r.glaze) {
        // The gloss of metal was tuned on the light around it, which is several times what a wall
        // returns. So the ray only says how much brighter or darker than an ordinary wall the
        // mirrored place is, and in what colour: the strength stays, the world appears in it.
        const vec3 lum = vec3(0.2126, 0.7152, 0.0722);
        float seen = dot(light, lum);
        float x = seen / max(0.22 * dot(r.env, lum), 1e-5);
        light = r.env * (x / (1.0 + (max(x, 1.0) - 1.0) * 0.35))
              * mix(vec3(1.0), light / max(seen, 1e-6), 0.6);
    }
    outColor = vec4(r.weight * (light - r.env), 0.0);
}
