#version 450
#extension GL_GOOGLE_include_directive : require

// xrRenderVulkan - PER-LAMP window-light factors (patch 08), one workgroup per
// collected light (16), once per frame, before the World pass shades anything.
//
// WHY: windowEntry/windowColumn/windowSpill evaluated the lamp's own projection
// into the rain map, the bounds test and a dependent tap above the lamp PER PIXEL
// PER LAMP. The answer depends on the lamp alone. Street (r_light_debug): 5 pooled
// spots + 4 pooled points, mostly indoor, so windowEntry paid that whole lamp-side
// cost per pixel and then returned 0. Diag build with the window terms removed:
// World/Statics 2.05 -> 1.62 ms. The math is windowLampSide() from
// window_spill.glsl, unchanged; this only moves WHERE it runs.
//
// TIGHT BOUND FOR THE SPILL (z). windowSpill lights a receiver only when
//   d.y = wp.y - lamp.y <= 0.35                       (windowSpill's own test)
//   |wp - lamp| < radius                                (windowFalloff is 0 beyond)
//   cover = (b.z - rain(texel)) / |k| < 0.55           (else openSky == 0 exactly)
// for one of the four texels the receiver's bilinear gather reads. With a straight-
// down ortho, b.z = a.z + k * d.y, k = rain_vp[1].z < 0, so a receiver can exist
// only above a texel whose top surface satisfies (a.z - rain) / |k| < 0.9 m. If no
// texel within radius (+2 texels for the gather footprint) passes, every term the
// spill would sum is exactly 0 for this lamp, and z = 0 lets every pixel skip the
// column and the six cube taps. Margin: 1.0 m instead of 0.9. Any doubt (tilted
// projection, k >= 0, too large a footprint) keeps z = y, i.e. no bound.

layout(local_size_x = 64) in;

#define ENV_SET 0
#include "light_ubo.glsl"            // L.lights[], L.counts, L.rain_vp, uRainMap
#define WINDOW_LAMP_NO_SSBO
#include "window_spill.glsl"         // windowLampSide

layout(std430, set = ENV_SET, binding = 39) writeonly buffer WinLampOut { vec4 winLampOut[]; };

shared uint s_reach;

void main()
{
    const uint gi = gl_WorkGroupID.x;
    const uint t  = gl_LocalInvocationIndex;
    if (t == 0u) s_reach = 0u;
    barrier();

    const int  n     = int(L.counts.x + 0.5);
    const bool valid = int(gi) < n;
    const vec4 lp    = L.lights[gi].pos;
    const vec2 ls    = valid ? windowLampSide(lp.xyz, L.rain_vp) : vec2(0.0);

    // Spill is a point-lamp term (light_shade.glsl / foliage_shadow.glsl).
    if (valid && ls.y > 0.0 && L.lights[gi].color.w <= 0.5) {
        const mat4  M = L.rain_vp;
        const float k = M[1].z;
        const bool straight = abs(M[0].z) < 1e-7 && abs(M[2].z) < 1e-7
                           && abs(M[1].x) < 1e-7 && abs(M[1].y) < 1e-7 && k < 0.0;
        const ivec2 sz  = textureSize(uRainMap, 0);
        const vec2  tpm = 0.5 * vec2(sz) * vec2(abs(M[0].x) + abs(M[2].x), abs(M[0].y) + abs(M[2].y));
        const ivec2 R   = ivec2(ceil(lp.w * tpm)) + 2;
        if (!straight || R.x > 256 || R.y > 256) {
            if (t == 0u) s_reach = 1u;
        } else {
            const vec3  a    = (M * vec4(lp.xyz, 1.0)).xyz;
            const vec2  texL = (a.xy * vec2(0.5, -0.5) + 0.5) * vec2(sz);
            const ivec2 c0   = ivec2(floor(texL));
            const float lim  = a.z - 1.0 * abs(k);     // open iff rain > a.z - 1.0 m * |k|
            const int   W    = 2 * R.x + 1;
            const int   cnt  = W * (2 * R.y + 1);
            bool found = false;
            for (int i = int(t); i < cnt && !found; i += 64) {
                ivec2 c = clamp(c0 + ivec2(i % W - R.x, i / W - R.y), ivec2(0), sz - 1);
                found = texelFetch(uRainMap, c, 0).r > lim;
            }
            if (found) atomicOr(s_reach, 1u);
        }
    }
    barrier();
    if (t == 0u)
        winLampOut[gi] = vec4(ls.x, ls.y, (s_reach != 0u) ? ls.y : 0.0, 0.0);
}
