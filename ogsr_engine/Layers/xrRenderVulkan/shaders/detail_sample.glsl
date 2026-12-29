#include "lod_dither.glsl"

// Coverage and discard are identical for visible grass and its motion vectors.
// BC1 punch-through atlases filter transparent black into RGB, so unweight
// the chosen colour by its OWN alpha, never by the corrected silhouette.
vec4 sampleGrass(sampler2D tex, vec2 uv, float distanceM, vec2 cutout, bool straightAlpha)
{
    float threshold = cutout.x > 0.001 ? cutout.x : 0.5;
    float strength = cutout.y;
    float farWeight = smoothstep(15.0, 60.0, distanceM);
    float nearWeight = 1.0 - smoothstep(3.0, 12.0, distanceM);

    // Estimate coverage loss from the actual mip footprint, including
    // oblique cards. Use the existing far compensation as an envelope,
    // not a second multiplier. Never turn a fully empty texel opaque.
    float mip = smoothstep(0.0, 3.0, textureQueryLod(tex, uv).x);
    float compensation = max(farWeight, mix(0.85 * nearWeight, 1.0, mip));
    vec4 base = texture(tex, uv);
    float coverage = base.a;
    vec4 color = base;
    float bias = L.spot_flash.z;
    if (bias != 0.0) {
        vec4 sharp = texture(tex, uv, bias);
        // Retain thin features still present in the finer mip without
        // replacing the stable footprint with a flickering sharp cutout.
        float detail = (1.0 - farWeight) * smoothstep(0.0, 0.25, sharp.a);
        color = mix(base, sharp, detail);
        coverage += max(sharp.a - base.a, 0.0) * detail * min(strength, 0.5);
    }
    // A quarter-covered texel used to occlude the entire background.
    // Pull low cutoffs towards half coverage, retaining the density control.
    float cutoff = threshold / (1.0 + strength * compensation);
    cutoff += 0.5 * max(0.5 - cutoff, 0.0);

    // The shared four-frame phase is zero without temporal reconstruction.
    // Keep that sample deterministic. Stratify the other three thresholds
    // across pixels so silhouettes do not pulse together under DLAA/SR.
    float phase = fract(L.shorefoam.w);
    if (phase > 0.0) {
        float sampleIndex = (phase * 4.0 - 1.0) / 3.0;
        float width = min(0.36, 2.0 * min(cutoff, 1.0 - cutoff));
        cutoff += (fract(lodDither() + sampleIndex) - 0.5) * width;
    }
    if (coverage < cutoff) discard;
    // Pilot RGBA atlases dilate RGB across transparent borders.
    if (straightAlpha) return vec4(color.rgb, coverage);
    return vec4(color.rgb / max(color.a, 1.0 / 255.0), coverage);
}

vec4 sampleGrass(sampler2D tex, vec2 uv, float distanceM, vec2 cutout)
{
    return sampleGrass(tex, uv, distanceM, cutout, false);
}
