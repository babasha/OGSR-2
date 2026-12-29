#version 450
// FSR 1 RCAS: contrast-adaptive sharpen of the EASU result (display res), written
// to the swapchain together with the output dither the tonemap left out.
//
// The filter is AMD's FsrRcasF, ported from FidelityFX SDK 1.1.4
// (sdk/include/FidelityFX/gpu/fsr1/ffx_fsr1.h), Copyright (C) 2024 Advanced
// Micro Devices, Inc., MIT licence - full text in fsr1_easu.frag.glsl.

layout(set = 0, binding = 0) uniform sampler2D uInput;

layout(push_constant) uniform PC {
    vec4 p0;   // x = lobe scale (exp2(-stops), 0 = no sharpening), y = dither amplitude in 8-bit LSBs
} pc;

layout(location = 0) out vec4 oColor;

#define RCAS_LIMIT (0.25 - (1.0 / 16.0))

void main()
{
    ivec2 sp = ivec2(gl_FragCoord.xy);
    ivec2 hi = textureSize(uInput, 0) - 1;
    //    b
    //  d e f
    //    h
    vec3 b = texelFetch(uInput, clamp(sp + ivec2( 0, -1), ivec2(0), hi), 0).rgb;
    vec3 d = texelFetch(uInput, clamp(sp + ivec2(-1,  0), ivec2(0), hi), 0).rgb;
    vec3 e = texelFetch(uInput, sp, 0).rgb;
    vec3 f = texelFetch(uInput, clamp(sp + ivec2( 1,  0), ivec2(0), hi), 0).rgb;
    vec3 h = texelFetch(uInput, clamp(sp + ivec2( 0,  1), ivec2(0), hi), 0).rgb;

    vec3 mn4 = min(min(min(b, d), f), h);
    vec3 mx4 = max(max(max(b, d), f), h);
    // The two clamps keep a flat black or flat white ring from producing 0/0.
    vec3 hitMin = mn4 / max(4.0 * mx4, vec3(1e-5));
    vec3 hitMax = (1.0 - mx4) / min(4.0 * mn4 - 4.0, vec3(-1e-5));
    vec3 lobeRGB = max(-hitMin, hitMax);
    float lobe = max(-RCAS_LIMIT, min(max(max(lobeRGB.r, lobeRGB.g), lobeRGB.b), 0.0)) * pc.p0.x;
    vec3 c = (lobe * (b + d + h + f) + e) / (4.0 * lobe + 1.0);

    // Same static TPDF pattern as the tonemap's own output dither (r_dither).
    if (pc.p0.y > 0.0) {
        float dA = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
        float dB = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(-0.00583715, 0.06711056))));
        c += vec3((dA - dB) * (pc.p0.y / 255.0));
    }
    oColor = vec4(c, 1.0);
}
