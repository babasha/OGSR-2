// Approximate diffuse spill beneath a lit opening. The shadow cube sees
// the aperture from the lamp; the top-down map checks the second leg
// down to the outdoor receiver. Both maps use the existing light budget.
#ifndef WINDOW_SPILL_GLSL
#define WINDOW_SPILL_GLSL

#include "window_light.glsl"

// Direct light through an opening: the overhead map identifies sheltered
// receivers. Only the light's own shadow map resolves the aperture and bars.
float windowRoof(vec3 p, mat4 topVP)
{
    vec3 c = (topVP * vec4(p, 1.0)).xyz;
    if (any(greaterThanEqual(abs(c.xy), vec2(1.0))) || c.z <= 0.0 || c.z >= 1.0)
        return 0.0;
    vec2 uv = c.xy * vec2(0.5, -0.5) + 0.5;
    vec4 h = (c.z - textureGather(uRainMap, uv)) / max(abs(topVP[1].z), 1e-6);
    vec4 roof = smoothstep(0.30, 0.95, h) * (1.0 - smoothstep(5.0, 8.0, h));
    vec2 f = fract(uv * vec2(textureSize(uRainMap, 0)) - 0.5);
    vec2 rows = mix(roof.wx, roof.zy, f.x);
    return mix(rows.x, rows.y, f.y);
}

float windowSunGain(vec3 p, mat4 topVP, float sky, float vis, vec3 sun)
{
    float shelter = 1.0 - smoothstep(0.12, 0.42, sky);
    float day = smoothstep(WINDOW_SUN_LOW, WINDOW_SUN_HIGH, dot(sun, vec3(0.2126, 0.7152, 0.0722)));
    float direct = shelter * day * smoothstep(0.08, 0.70, vis);
    if (direct <= 0.0) return 1.0;
    return 1.0 + WINDOW_SUN_EXTRA * direct * windowRoof(p, topVP);
}

// LAMP-SIDE FACTORS. Everything windowEntry and windowColumn read at the LAMP
// depends on the lamp alone: its projection into the rain map, the bounds test,
// the one tap above it. Per pixel per lamp that was a matrix, a dependent tap and
// two smoothsteps that every lane of the frame repeated with the same answer
// (r_light_debug on street: the pooled lamps are mostly indoor, so windowEntry
// spent its whole cost here and then returned 0). window_lamp.comp evaluates it
// once per lamp per frame into winLamp[gi]; vol_inject once per workgroup.
// x = outside (windowEntry), y = enclosed (windowColumn). 0 = lamp off the map.
// The expressions are the ones the two functions used, in the same order.
vec2 windowLampSide(vec3 lamp, mat4 topVP)
{
    vec3 a = (topVP * vec4(lamp, 1.0)).xyz;
    if (any(greaterThanEqual(abs(a.xy), vec2(1.0))) || a.z <= 0.0 || a.z >= 1.0)
        return vec2(0.0);
    vec2 uv = a.xy * vec2(0.5, -0.5) + 0.5;
    float h = (a.z - textureLod(uRainMap, uv, 0.0).r) / max(abs(topVP[1].z), 1e-6);
    float outside  = 1.0 - smoothstep(0.10, 0.35, h);
    float enclosed = smoothstep(0.12, 0.35, h) * (1.0 - smoothstep(4.0, 6.0, h));
    return vec2(outside, enclosed);
}

// Per-lamp factors for the surface passes, written by window_lamp.comp before the
// World pass: x = outside, y = enclosed, z = enclosed if an open-sky receiver below
// the lamp exists within its radius (else 0: the spill is exactly 0 everywhere,
// see window_lamp.comp for the bound), w = unused. Indexed by the collected light
// index gi; only pooled lamps read it, and a pooled lamp always has gi < 16.
#ifndef WINDOW_LAMP_NO_SSBO
layout(std430, set = ENV_SET, binding = 39) readonly buffer WinLamp { vec4 winLamp[]; };
#endif

float windowEntryF(vec3 p, float outside, mat4 topVP)
{
    if (outside <= 0.0) return 0.0;
    return outside * windowRoof(p, topVP);
}

float windowEntry(vec3 p, vec3 lamp, mat4 topVP)
{
    return windowEntryF(p, windowLampSide(lamp, topVP).x, topVP);
}

// The rain projection is orthographic. Convert its depth difference
// to metres, independent of the near/far planes. Filter coverage, not
// depth, to soften the edge of a roof without interpolating through it.
// `enclosed` = windowLampSide(lamp).y: rejects uncovered lights and high canopy
// over outdoor lights, and is 0 when the lamp projects off the map.
float windowColumnF(vec3 wp, float enclosed, mat4 topVP, vec3 daylight)
{
    // As the yard brightens, only the ordinary direct lamp remains.
    float skyLuma = dot(daylight, vec3(0.2126, 0.7152, 0.0722));
    float contrast = 1.0 - smoothstep(0.24, 0.56, skyLuma);
    if (contrast <= 0.0) return 0.0;
    if (enclosed <= 0.0) return 0.0;

    vec3 b = (topVP * vec4(wp, 1.0)).xyz;
    if (any(greaterThanEqual(abs(b.xy), vec2(1.0))) || b.z <= 0.0 || b.z >= 1.0) return 0.0;

    const vec2 scale = vec2(0.5, -0.5);
    float dz = max(abs(topVP[1].z), 1e-6);
    vec2 uv = b.xy * scale + 0.5;
    vec4 cover = (b.z - textureGather(uRainMap, uv)) / dz;
    vec4 openSky = 1.0 - smoothstep(0.10, 0.55, cover);
    vec2 f = fract(uv * vec2(textureSize(uRainMap, 0)) - 0.5);
    vec2 rows = mix(openSky.wx, openSky.zy, f.x);
    return mix(rows.x, rows.y, f.y) * contrast * enclosed;
}

float windowColumn(vec3 wp, vec3 lp, mat4 topVP, vec3 daylight)
{
    return windowColumnF(wp, windowLampSide(lp, topVP).y, topVP, daylight);
}

// The pooled point cube uses a 0.1 m near plane (see pointShadowF).
float windowTap(vec3 d, float radius, int cube)
{
    float z = max(max(abs(d.x), abs(d.y)), abs(d.z));
    float depth = textureLod(uPointShadow, vec4(d, float(cube)), 0.0).r;
    float hit = 0.1 * radius / max(radius - depth * (radius - 0.1), 1e-4);
    return smoothstep(-0.05, 0.03, hit - z);
}

// `enclosed` = winLamp[gi].z (the column's lamp factor, 0 when no receiver in reach).
float windowSpillF(vec3 wp, vec4 lamp, int cube, float dist, float enclosed, mat4 topVP, vec3 daylight)
{
    if (enclosed <= 0.0) return 0.0;
    vec3 d = wp - lamp.xyz;
    // Only project downward. A basement below the yard cannot light it.
    if (d.y > 0.35 || dot(d.xz, d.xz) < 1.0) return 0.0;
    float sky = windowColumnF(wp, enclosed, topVP, daylight);
    if (sky <= 0.0) return 0.0;

    // Integrate the visible column above the ground. Sample both sides
    // of the central path to soften the projected edges of window bars.
    vec3 axis = vec3(-d.z, 0.0, d.x) * 0.045;
    vec3 mid = vec3(d.x, min(d.y * 0.25, 0.0), d.z);
    vec3 stepY = vec3(0.0, clamp(-d.y * 0.24, 0.12, 0.45), 0.0);
    float aperture = 2.0 * windowTap(mid, lamp.w, cube)
        + windowTap(mid + axis + stepY, lamp.w, cube)
        + windowTap(mid - axis + stepY, lamp.w, cube)
        + windowTap(mid + axis - stepY, lamp.w, cube)
        + windowTap(mid - axis - stepY, lamp.w, cube);
    return (0.96 / 6.0) * aperture * windowFalloff(dist, lamp.w) * sky
         * (1.0 - smoothstep(0.0, 0.35, d.y));
}
#endif
