#version 450
// Bloom bright-pass (R4 bloom_build.ps port). Reads the upscaler's output, or the
// quarter-res mip of the scene when nothing upscales, applies the
// SAME auto-exposure the tonemap will use (R4's tonemap_high multiplies the
// s_tonemap scale at build time), then keeps only what exceeds the threshold —
// that's the energy that will glow. Soft knee so the cutoff doesn't shimmer.

layout(set = 0, binding = 0) uniform sampler2D uHDR;   // upscaled scene (one mip) or the scene with its full mip chain

layout(push_constant) uniform PC {
    vec4 p0;   // x=quarterLod, y=topMipLOD, z=middleGray, w=lowLum
    vec4 p1;   // x=expMin, y=expMax, z=threshold, w=knee
    vec4 p2;   // x = the exposure the composite APPLIES (CPU: robust meter +
               //     temporal ease + user comp); 0 = fall back to the in-shader
               //     instantaneous estimate below (first frames only)
               // yz = 1 / size of this target when uHDR is the upscaled scene, else 0
} pc;

layout(location = 0) out vec4 outColor;

const vec3 LUM = vec3(0.2126, 0.7152, 0.0722);

// THE SCENE BEFORE THE UPSCALER IS ONE JITTERED SAMPLE PER PIXEL. A slit of sky
// between a window bar and a roof, narrower than a pixel, is there in one frame
// and gone in the next, and the blur spreads each of them into a halo that blinks
// over the dark bar. The upscaled image holds the same light, already settled.
// Average the whole footprint, like the mip does.
vec3 resolvedScene()
{
    const vec2 cell = pc.p2.yz;
    const vec2 uv = gl_FragCoord.xy * cell;
    const ivec2 n = clamp(ivec2(ceil(vec2(textureSize(uHDR, 0)) * cell * 0.5)), ivec2(1), ivec2(6));
    vec3 sum = vec3(0.0);
    for (int y = 0; y < n.y; ++y)
        for (int x = 0; x < n.x; ++x) {
            vec3 s = textureLod(uHDR, uv + ((vec2(x, y) + 0.5) / vec2(n) - 0.5) * cell, 0.0).rgb;
            sum += mix(clamp(s, vec3(0.0), vec3(65504.0)), vec3(0.0), isnan(s));
        }
    return sum / float(n.x * n.y);
}

float estimateExposure()
{
    // Same R4 auto-exposure the tonemap applies (top mip = frame average).
    vec3  avg    = textureLod(uHDR, vec2(0.5), pc.p0.y).rgb;
    // NaN FIREWALL. The mip chain is built by LINEAR blits, which propagate a
    // non-finite scene pixel to every mip covering it — one NaN in the frame
    // reaches the top-mip average (killing the exposure) and the quarter mip
    // this pass eats. B10G11R11 stores NaN/Inf like any float format, and the
    // gaussian blurs downstream then smear one poisoned texel into a huge
    // hard-edged black block in the composite (bloom is ADDED over everything,
    // sky included). The select is mandatory: min/max/clamp against NaN is
    // undefined in SPIR-V, so clamp alone can pass it through.
    avg = mix(clamp(avg, vec3(0.0), vec3(65504.0)), vec3(0.0), isnan(avg));
    float avgLum = max(dot(avg, LUM), 1e-4);
    return clamp(pc.p0.z / (avgLum + pc.p0.w), pc.p1.x, pc.p1.y);
}

void main()
{
    // The upscaled source has only mip zero and uses the CPU exposure.
    float exposure = pc.p2.x > 0.0 ? pc.p2.x : estimateExposure();
    vec3 c;
    if (pc.p2.y > 0.0) {
        c = resolvedScene();
    } else {
        vec2 sz = vec2(textureSize(uHDR, int(pc.p0.x + 0.5)));
        c = textureLod(uHDR, gl_FragCoord.xy / sz, pc.p0.x).rgb;
    }
    c = mix(clamp(c, vec3(0.0), vec3(65504.0)), vec3(0.0), isnan(c)) * exposure;

    // Soft-knee bright pass: zero below (threshold-knee), quadratic ramp
    // through the knee, linear above. Keeps the bloom source stable.
    float lum  = dot(c, LUM);
    float thr  = pc.p1.z;
    float knee = pc.p1.w;
    float soft = clamp(lum - thr + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1e-4);
    // Spread exposure contrast instead of duplicating the entire HDR excess.
    // Unit slope at the knee, no hard ceiling. Only the optical veil
    // changes: the original scene radiance remains in the composite.
    float excess = max(soft, lum - thr);
    float contrib = thr * log(1.0 + excess / thr) / max(lum, 1e-4);

    outColor = vec4(c * contrib, 1.0);
}
