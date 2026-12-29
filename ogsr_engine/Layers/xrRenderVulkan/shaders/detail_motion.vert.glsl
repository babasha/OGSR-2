#version 450
#extension GL_GOOGLE_include_directive : require
// xrRenderVulkan — grass wind-sway motion vectors. Pairs with detail_motion.frag.
// Re-draws the visible grass into the MV target, reprojecting the CURRENT and the
// PREVIOUS wind-displaced pose so blades swaying in the wind carry their true screen
// motion — the fullscreen depth-reconstruction MV pass only sees camera motion and
// misses the sway. Wind decode is IDENTICAL to detail.vert (keep them in sync); the
// current pose must bit-match detail.vert so depth LEQUAL passes over the grass the
// forward pass already wrote.

layout(location = 0) in vec3  aPos;
#include "detail_leaf.glsl"
layout(location = 1) in vec2  aUV;
layout(location = 2) in float aHeight;
layout(location = 3) in vec4  aInstRow0;
layout(location = 4) in vec4  aInstRow1;
layout(location = 5) in vec4  aInstRow2;
layout(location = 6) in vec4  aInstColor;   // (sun, giPacked, tuft coverage, hemi) — unused here

layout(push_constant) uniform DetailMotionConstants {
    mat4 curVP;             // 0    this frame's view-proj, UNJITTERED (jitter-free MV)
    mat4 prevVP;            // 64   previous frame's view-proj, UNJITTERED
    vec4 wind_params;       // 128  cur (.w = per-type wind scale, patched per draw)
    vec4 wsetup_grass;      // 144  SSFX (animspeed, turbulence, push, wave)
    vec4 wind_anim;         // 160  cur drift (Environment.wind_anim) + w = minWindSpeed
    vec4 wind_params_prev;  // 176  previous frame's wind params
    vec4 wind_anim_prev;    // 192  previous frame's drift
    vec4 jitter;            // 208  xy = raster jitter, zw = cutoff and mip compensation
} pc;

#include "detail_pose.glsl"

layout(location = 3) out vec3 vWPos;
layout(location = 4) flat out vec2 vCutout;
layout(location = 0) out vec4 vCurClip;
layout(location = 1) out vec4 vPrevClip;
layout(location = 2) out vec2 vUV;       // frag alpha-test (blade cutout)

#include "foliage_raster.glsl"

void main()
{
    // Reconstruct the 3×4 instance transform (as in detail.vert).
    mat4x3 inst = mat4x3(
        aInstRow0.xyz, aInstRow1.xyz, aInstRow2.xyz,
        vec3(aInstRow0.w, aInstRow1.w, aInstRow2.w));
    vec3 base = inst * vec4(aPos, 1.0);   // world position BEFORE wind (wind sample point)

    vec3 curWorld = grassPose(base, aHeight, (isLeaf(aUV) ? .38 : 1.) * aPos.y * aInstRow1.y, pc.wind_params, pc.wsetup_grass,
                              pc.wind_anim, pc.wind_params.w, 0);
    vec3 prevWorld = grassPose(base, aHeight, (isLeaf(aUV) ? .38 : 1.) * aPos.y * aInstRow1.y, pc.wind_params_prev, pc.wsetup_grass,
                               pc.wind_anim_prev, pc.wind_params.w, 1);
    vWPos = curWorld;
    vCutout = pc.jitter.zw;
    vCurClip    = pc.curVP  * vec4(curWorld,  1.0);   // unjittered → clean MV
    vPrevClip   = pc.prevVP * vec4(prevWorld, 1.0);
    gl_Position = foliageRasterVP(pc.curVP, pc.jitter.xy) * vec4(curWorld, 1.0);
    vUV         = leafUV(aUV);
}
