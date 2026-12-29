#version 450
#extension GL_GOOGLE_include_directive : require
#define ENV_SET 2
#define VSM_SET 2
#define CLUSTER_SET 2
#include "light_ubo.glsl"
#define VSM_GRASS_DIRECT
#include "vsm_sample.glsl"
#include "shadow_common.glsl"
#include "foliage_shadow.glsl"   // spotShadow1 (one tap: puffs overlap many times), cluster_lights.glsl
#include "env_common.glsl"
#include "ddgi_receiver.glsl"
#include "light_shade.glsl"
layout(location=3) in vec3 worldPos;
#ifdef PARTICLE_LAMPS
layout(location = 4) in vec3 lampLight;
layout(location = 5) in vec4 torchSeen;
#endif

// Particle billboard fragment shader (OGSR Vulkan).
// Samples the particle sprite and modulates by the per-vertex PAPI colour.
// Blending (additive / alpha / multiply) is configured per-effect on the
// pipeline; this shader just produces tex*color. OGSR's forward path is LDR
// (renders straight to the swapchain), so — unlike the monolith HDR port —
// there is NO sRGB→linear pow(2.2) step here (matches the world shaders).
//
// Stage-0 volumetric lighting: when the particle pass enables it (volParams.x > 0,
// world-phase smoke only — never HUD/distort, and only when r_vol is on) the smoke
// is brightened by the LOCAL froxel in-scatter at its position. That term already
// carries the sun shaft, campfire glow, HG phase and shadows (torches do not light
// the froxel air: torchOnSmoke adds them here, to smoke and steam but not to fog), so
// the smoke catches the light instead of reading as a flat unlit sticker. The probe
// is the density-independent radiance (in-scatter / extinction); it is ADDITIVE and
// scaled by coverage. The own colour of smoke and dust reflects that same light: at full strength it glowed at night.

layout(location = 0) in vec4  fragColor;
layout(location = 1) in vec2  fragUV;
layout(location = 2) in float fragVolW;

layout(set = 0, binding = 0) uniform sampler2D texSampler;
layout(set = 1, binding = 0) uniform sampler3D uScatter;   // local froxel in-scatter (rgb) + extinction (a)
#ifdef PARTICLE_LAMPS
#define PARTICLE_SOFT
#endif
// PARTICLE_PUFF: smoke only. The lit sheets below are most of this shader, and puffs overlap hundreds of times.
#ifdef PARTICLE_SOFT
layout(set = 1, binding = 1) uniform sampler2D uSceneDepth;

// A puff is a body of smoke drawn as one flat sheet. Where the sheet cut into a wall the smoke
// ended in a straight line, and at the eye it covered the screen and went out at once. Its smoke
// thins out before both: over half its radius at the wall, over all of it at the eye.
// BuildVertices puts the radius into uv.x, two units a step of 2 cm; no steps = a small or solid
// thing, it keeps its hard contact.
float softPuff(inout vec2 uv)
{
    float steps = floor(max(uv.x - 0.5, 0.0) * 0.5);
    if (steps < 1.0) return 1.0;
    uv.x -= 0.5 + 2.0 * steps;
    float depth = L.cam_rightT.w / (gl_FragCoord.z - L.cam_dir.w);
    float solid = L.cam_rightT.w / (texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy), 0).r - L.cam_dir.w);
    return smoothstep(0.0, 1.0, min(2.0 * (solid - depth), depth) / (steps * 0.02));
}
#endif

layout(push_constant) uniform PushConstants {
    mat4 viewProj;
    vec4 camPosNear;
    vec4 camDirLogFN;
    vec4 volParams;     // x = light-probe strength, yz = 1/extent, |w| = radiance clamp, w < 0 = fog: no torch light
    uvec4 torches;      // x = which of the first 32 lamps are torches, y = own colour: 0 glows, 1 reflects, 2 fire and its smoke in one picture
} pc;

layout(location = 0) out vec4 outColor;

// Radiance scattered by smoke at wp from the torches that own a spot tile, in the
// units of the froxel probe below. Isotropic: smoke scatters many times.
vec3 torchOnSmoke(vec3 wp)
{
    vec3 sum = vec3(0.0);
    uint left = pc.torches.x;   // not a loop over all lamps: puffs overlap hundreds of times
#ifdef PARTICLE_LAMPS
    // No shadow maps: the vertex shader traced the same four torches.
    for (int k = 0; k < 4 && left != 0u; ++k, left &= left - 1u) {
        ClusterLight lamp = clusterLights[findLSB(left)];
        vec3 ld;
        float d, ndl;
        sum += lamp.color.rgb * (torchSeen[k] * dynLightAtten(lamp.pos, lamp.color, lamp.dir, wp, vec3(0.0), ld, d, ndl));
    }
#else
    uint torches = uint(L.spot_flash.x + 0.5);
    if (torches == 0u) return sum;
    for (left &= (1u << uint(L.counts.x + 0.5)) - 1u; left != 0u; left &= left - 1u) {
        int i = findLSB(left);
        int tile = spotTileOf(i);
        if (tile < 0 || ((torches >> uint(tile)) & 1u) == 0u) continue;
        vec3 ld;
        float d, ndl;
        float att = dynLightAtten(L.lights[i].pos, L.lights[i].color, L.lights[i].dir, wp, vec3(0.0), ld, d, ndl);
        if (att > 0.0) sum += L.lights[i].color.rgb * (att * spotShadow1(wp, L.lights[i].pos.w, tile));
    }
#endif
    return sum * (0.25 / 3.14159265);
}

void main()
{
    vec2 at = fragUV;
#ifdef PARTICLE_SOFT
    float soft = softPuff(at);
#endif
    vec4 texColor = texture(texSampler, at);
    outColor = texColor * fragColor;
#ifdef PARTICLE_SOFT
    outColor.a *= soft;
#endif

    // Drop fully-transparent texels (cheap fill saving; black additive texels
    // contribute nothing anyway).
#ifdef PARTICLE_SOFT
    if (outColor.a < 0.0002)   // a thinned puff has a wide rim, and lit it shows where it is dropped
#else
    if (outColor.a < 0.0039)
#endif
        discard;

#ifndef PARTICLE_PUFF
    if (pc.volParams.x < 0.0) {
        // Drops of blood (vk_ParticleEffect.cpp, Blood()): the picture gives the shape only. A drop is
        // dark red and lets little through; what it scatters is the thin rim of it.
        if (pc.volParams.x < -2.5) outColor = vec4(0.050, 0.0036, 0.0026, 1.0 - exp(-4.0 * outColor.a));
        // Two-sided Lambert sheet. Each face receives E/pi in the same units
        // as opaque receivers. Equal reflection and transmission conserve
        // albedo: in a uniform field of radiance B both faces return rho*B.
        vec3 V = normalize(L.eye_pos.xyz - worldPos);
        vec3 N = V;
        vec3 light = L.ambient.rgb;
#ifdef PARTICLE_LAMPS
        light += lampLight;
#else
        lampReceiver = LAMP_TILE;   // no scene for the rays
#endif
        for (int face = 0; face < 2; ++face) {
            vec3 n = face == 0 ? N : -N;
            vec3 sky = skyAmbient(n) * L.sky_params.y;
            light += 0.5 * ddgiAmbient(sky, worldPos, n, V, 1.0);
#ifndef PARTICLE_LAMPS
            light += 0.5 * dynLights(worldPos, n);
#endif
        }
        light += 0.5 * L.sun_color.rgb * abs(dot(N, -L.sun_dir.xyz)) * (L.shadow_params.w > 0.5 && sunSide() > 0 ? vsmSunShadowGrassDirect(worldPos, 0.0) : sunShadow(worldPos));
        outColor.rgb *= light;
    } else
#endif
    {
    // In a picture of fire the warm and the white glow, the grey smoke around them reflects.
    float heat = pc.torches.y == 0u ? 1.0 : pc.torches.y == 1u ? 0.0
               : smoothstep(0.0, 0.1, max(texColor.r - texColor.b - 0.02, texColor.r - 0.3));
    vec3 glow = outColor.rgb * heat;
    vec3 own = outColor.rgb - glow;
    if (pc.volParams.x > 0.0) {
        vec2 uv  = gl_FragCoord.xy * pc.volParams.yz;          // screen UV (matches the tonemap composite)
        vec4 s   = texture(uScatter, vec3(uv, clamp(fragVolW, 0.0, 1.0)));
        vec3 rad = s.rgb / max(s.a, 6e-5);                     // density-independent local radiance; the floor is the least the volume stores well
        if (pc.volParams.w > 0.0) rad += torchOnSmoke(worldPos);
        rad = min(rad, vec3(abs(pc.volParams.w)));             // bound it (r_vol_smoke_clamp) so smoke doesn't blow to white next to a campfire / sun beam
        // One albedo, never over 1. Thick smoke turns white: painted nearly black, it would show no light at all.
        outColor.rgb = glow + rad * mix(own, vec3(1.0), min(pc.volParams.x * outColor.a, 1.0));
    } else
        outColor.rgb = glow + own * (skyAmbientUp() * L.sky_params.y + L.ambient.rgb);   // the air is not lit yet
    }
}
