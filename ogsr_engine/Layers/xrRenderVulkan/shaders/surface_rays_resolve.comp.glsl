#version 460
#extension GL_GOOGLE_include_directive : require
// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).
//
// One ray for a pixel is noise: its neighbours on the same surface, then the previous frames.
//
// A flat mirror shows things where they stand BEHIND it, so the history of glaze moves with that
// point and not with the tile. The history is held inside the spread of the fresh neighbours: a
// man who has passed leaves no tail.
#include "surface_rays.glsl"

layout(set = 0, binding = 21) uniform sampler2D  uHistory;       // rgb, a = frames in it
layout(set = 0, binding = 22) uniform usampler2D uHistoryGuide;
layout(rgba16f, set = 0, binding = 18) uniform readonly image2D  inRay;
layout(r32ui,   set = 0, binding = 19) uniform readonly uimage2D inGuide;
layout(rgba16f, set = 0, binding = 23) uniform writeonly image2D outLight;
layout(std430, set = 0, binding = 24) readonly buffer RaysList { uint head[8]; uint tiles[]; };

layout(local_size_x = 8, local_size_y = 8) in;

const vec3 kLum = vec3(0.2126, 0.7152, 0.0722);
// Averages in this space, so one ray into a lamp does not outweigh its neighbours.
vec3 squeeze(vec3 c)   { return c / (1.0 + dot(c, kLum) * 2.0); }
vec3 unsqueeze(vec3 c) { return c / max(1.0 - dot(c, kLum) * 2.0, 0.002); }

void main()
{
    uint  t  = tiles[gl_WorkGroupID.x];
    ivec2 hp = ivec2(t & 0xffffu, t >> 16u) * 8 + ivec2(gl_LocalInvocationID.xy);
    ivec2 extent = imageSize(inGuide);
    if (any(greaterThanEqual(hp, extent))) return;
    uint  g  = imageLoad(inGuide, hp).r;
    if ((g & 255u) != rf.misc.x) return;
    float z   = raysGuideZ(g);
    bool  hud = (g & 256u) != 0u;

    vec3  sum = vec3(0.0), m1 = vec3(0.0), m2 = vec3(0.0);
    float weight = 0.0, count = 0.0, reach = 0.0;
    for (int y = -2; y <= 2; ++y)
    for (int x = -2; x <= 2; ++x) {
        ivec2 q  = hp + ivec2(x, y);
        if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, extent))) continue;
        uint  gq = imageLoad(inGuide, q).r;
        if ((gq & 511u) != (g & 511u) || abs(raysGuideZ(gq) - z) > 0.03 * z + 0.01) continue;
        vec4  s = imageLoad(inRay, q);
        vec3  c = squeeze(s.rgb);
        float w = exp(-0.35 * float(x * x + y * y));
        sum += c * w; weight += w; reach += s.a * w;
        m1 += c; m2 += c * c; count += 1.0;
    }
    sum /= weight; reach /= weight; m1 /= count;
    vec3 dev = sqrt(max(m2 / count - m1 * m1, vec3(0.0)));

    float frames = 1.0;
    if (rf.misc.y != 0u) {
        vec2 uv = (vec2(hp) + 0.5) / vec2(imageSize(inRay));
        float zWas = z;
        if (!hud) {
            ivec2 px = hp * 2 + ivec2((g >> 9u) & 1u, (g >> 10u) & 1u);
            vec3  toP  = raysView(px, z, false);
            vec4  was  = rf.prevVP * vec4(rf.camPos.xyz + toP, 1.0);
            zWas = was.w;
            vec4  seen = (g & 2048u) != 0u ? rf.prevVP * vec4(rf.camPos.xyz + toP * (1.0 + reach / length(toP)), 1.0) : was;
            uv = seen.w > 0.05 ? vec2(seen.x, -seen.y) / seen.w * 0.5 + 0.5 : vec2(-1.0);
        }
        if (all(greaterThan(uv, vec2(0.0))) && all(lessThan(uv, vec2(1.0)))) {
            ivec2 size = textureSize(uHistoryGuide, 0);
            uint  gw   = texelFetch(uHistoryGuide, min(ivec2(uv * vec2(size)), size - 1), 0).r;
            if ((gw & 255u) == rf.misc.y && ((gw ^ g) & 256u) == 0u && abs(raysGuideZ(gw) - zWas) < 0.08 * zWas + 0.02) {
                vec4 old = textureLod(uHistory, uv, 0.0);
                vec3 lo = m1 - dev * 1.25, hi = m1 + dev * 1.25;
                vec3 kept = clamp(squeeze(old.rgb), min(lo, sum), max(hi, sum));
                frames = min(old.a + 1.0, rf.tune.x);
                sum = mix(kept, sum, 1.0 / max(frames, 1.0));
            }
        }
    }
    imageStore(outLight, hp, vec4(unsqueeze(sum), frames));
}
