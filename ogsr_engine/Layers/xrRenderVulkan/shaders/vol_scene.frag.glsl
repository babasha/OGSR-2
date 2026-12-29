#version 450
#extension GL_GOOGLE_include_directive : require
// The air over the scene and its puddles at render resolution, before any upscaler.
// Depth carries this frame's sub-pixel jitter. Laid over the upscaled picture, the air would
// draw every silhouette at the raw jittered depth, and the edges would tremble in the haze.
layout(set = 0, binding = 3) uniform sampler2D uDepth;
layout(set = 0, binding = 4) uniform sampler3D uVolume;
layout(set = 0, binding = 6) uniform sampler2D uScene;
#include "light_ubo.glsl"
#include "vol_composite.glsl"

// The block of tonemap.frag: p4 = debug view + grid, p5.x = exposure, p6.xy = splash strength + threshold, p7 = reconstruction
layout(push_constant) uniform PC { vec4 p[8]; } pc;
layout(location = 0) out vec4 outColor;

void main()
{
    ivec2 px   = ivec2(gl_FragCoord.xy);
    vec2  uv   = gl_FragCoord.xy / vec2(textureSize(uScene, 0));
    float zndc = texelFetch(uDepth, px, 0).r;
    vec4  air  = volAtDepth(uVolume, uv, zndc, pc.p[4], pc.p[7].x > 0.5, pc.p[7].y);
    if (pc.p[4].x > 0.5) { outColor = vec4(air.rgb * 8.0, 1.0); return; }   // r_vol_debug: raw in-scatter

    vec3 scene = texelFetch(uScene, px, 0).rgb * air.a;
    vec3 c     = scene + air.rgb;
    // r_sun_beam_splash (parked, 0; see vk_console_min.cpp): where the lit shaft outshines
    // the ground it lands on, brighten the ground itself. Compared on the exposed picture.
    if (pc.p[6].x > 0.0 && zndc < 0.9999) {
        const vec3 W = vec3(0.299, 0.587, 0.114);
        vec3  beam = air.rgb * pc.p[5].x;
        float bl   = dot(beam, W);
        float gate = smoothstep(pc.p[6].y, pc.p[6].y * 2.0, bl) * clamp(bl - dot(scene, W) * pc.p[5].x, 0.0, 1.0);
        c += scene * beam / max(bl, 1e-4) * (gate * pc.p[6].x);
    }
    outColor = vec4(c, 1.0);
}
