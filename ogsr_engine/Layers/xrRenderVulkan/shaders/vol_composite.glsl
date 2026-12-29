// Air between the eye and the surface at one pixel: rgb = in-scatter, a = transmittance.
// Used by vol_scene.frag.
// grid = near, far, log2(far/near) of the froxel volume in yzw. Needs light_ubo.glsl.
#include "vol_integral.glsl"

vec4 volAtDepth(sampler3D volume, vec2 uv, float zndc, vec4 grid, bool reconstruct, float spin)
{
    float near_ = grid.y, far_ = grid.z, logFN = grid.w;
    float zview = (zndc >= 0.9999) ? far_
                : clamp(L.cam_rightT.w / (zndc - L.cam_dir.w), near_, far_);
    // Sub-froxel dither (interleaved-gradient noise) breaks the residual grid
    // banding into fine grain. Kept SUBTLE (±0.25 froxel) — the higher-res grid
    // already smooths most of it, so a light dither avoids visible noise. (Full
    // convergence is the P4 temporal-accumulation job.)
    vec2 ign = vec2(
        fract(52.9829189 * fract(dot(gl_FragCoord.xy,             vec2(0.06711056, 0.00583715)))),
        fract(52.9829189 * fract(dot(gl_FragCoord.xy + 5.588238,  vec2(0.06711056, 0.00583715))))) - 0.5;
    ign *= 0.5;   // ±0.25 froxel
    vec3 vtex = vec3(textureSize(volume, 0));
    vec2 coord = volIntegralCoord(zview, near_, logFN, vtex.z);
    float vw = coord.x;
    float jitterZ = (ign.x + ign.y) * 0.5 / vtex.z;
    // Do not jitter past either endpoint (near fade and sky).
    vw += jitterZ * clamp(min(vw, 1.0 - vw) * vtex.z - 0.5, 0.0, 1.0);
    vec4 vol;
    if (reconstruct) {
        // RECONSTRUCTION (r_vol_upsample). The volume is ~7-8 screen pixels per
        // froxel, so a single tap resolves it at its own coarse resolution — that
        // is the "PS1 pixels" visible with r_vol_ta 0, and what the temporal pass
        // was really covering up. Four taps on a rotated grid inside ±0.5 froxel
        // form a tent over ~2 froxels: the blockiness (information the volume can
        // never carry anyway) turns into a smooth gradient. The Z offset keeps the
        // old per-pixel dither so slice banding stays broken up.
        //
        // The grid ROTATES per frame, but only while a temporal upscaler resolves
        // (spin, else 0). That inverts a trap: a screen-STATIC pattern is the worst
        // possible input to DLSS — it looks like stable detail, so DLSS preserves
        // the grain instead of averaging it. Rotating turns the same taps into free
        // supersampling of the volume. With no upscaler the pattern stays frozen,
        // since an animated one would just crawl.
        float ang = 2.39996323 * spin + 6.2831853 * ign.x;   // golden angle/frame + per-pixel decorrelation
        vec2  cs  = vec2(cos(ang), sin(ang));
        mat2  rot = mat2(cs.x, -cs.y, cs.y, cs.x);
        const vec2 kTap[4] = vec2[4](vec2( 0.35,  0.35), vec2(-0.35,  0.35),
                                     vec2( 0.35, -0.35), vec2(-0.35, -0.35));
        vol = vec4(0.0);
        for (int i = 0; i < 4; ++i)
            vol += textureLod(volume, vec3(uv + (rot * kTap[i]) / vtex.xy, vw), 0.0);
        vol *= 0.25;
    } else {
        vec3 vuvw = vec3(uv + ign * (1.0 / vtex.xy), vw);
        vol = textureLod(volume, vuvw, 0.0);
    }
    return mix(vec4(0, 0, 0, 1), vol, coord.y);
}
