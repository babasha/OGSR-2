#version 460
#extension GL_GOOGLE_include_directive : require
#include "wet_common.glsl"   // hash12
// Tonemap / auto-exposure / bloom / color-grading composite — the final step
// mapping the HDR scene to the display. Ports the R4 (Enhanced Shaders) chain:
//   1. auto-exposure (bloom_luminance_3.ps): exposure = middlegray/(avgLum+low),
//      avgLum from the HDR target's top mip, clamped.
//   2. bloom add (blend_soft, common_functions.h): R4 inverse-tonemaps the LDR,
//      adds the blurred bloom, re-tonemaps — mathematically "add bloom to the
//      linear HDR before tonemapping", which is exactly what we do here.
//   3. CDL color grading in log space (ACES_Color_Grading.h + ACES_settings.h):
//      Slope = r2_img_exposure, Power = 2*(1 - r2_img_cg), Sat = r2_img_saturation,
//      applied on ACEScc-encoded values (USE_LOG_GRADING). Neutral by default.
//      (R4's Contrast_Reduction 0.7 × Contrast_Boost 1.42857 cancel exactly — skipped.)
//   4. Reinhard x/(x+1) normalized by white = 11.2 (tonemap_srgb.h) — soft
//      filmic highlights instead of a hard clip; bloom supplies the glow.
//   5. gamma (img_corrections.h): pow(c, 1/r2_img_gamma).

layout(set = 0, binding = 0) uniform sampler2D uHDR;     // scene, full mip chain (avg-luminance only)
layout(set = 0, binding = 1) uniform sampler2D uBloom;   // blurred bright-pass (quarter res)
layout(set = 0, binding = 2) uniform sampler2D uDistort; // particle heat-haze offsets (rg, neutral 0.5)
layout(set = 0, binding = 5) uniform sampler2D uILScene;      // SSIL — half-res one-bounce indirect light (HDR, pre-exposure)
layout(set = 0, binding = 6) uniform sampler2D uResolved;// the picture to show: the upscaler's output, or the scene with its water and air

// Shared per-frame environment set (the SAME UBO + samplers the world shaders
// read at set 1 - vk_pass_tonemap binds EnvLight::GetSetLayout() there): rain, time, debug views.
//
// This used to be a hand-copied 29-field PREFIX of that UBO. A prefix only stays
// correct while every new field is appended at the TAIL; one insertion in the
// middle of light_ubo.glsl would have shifted everything here with no diagnostic.
#include "light_ubo.glsl"
layout(set = 1, binding = 14) uniform sampler2D uVsmMask; // VSM screen mask (B = dyn-atlas occlusion, r_vsm_debug_dyn overlay)

layout(push_constant) uniform PC {
    vec4 p0;   // x=whitePoint, y=topMipLOD, z=middleGray, w=lowLum
    vec4 p1;   // x=expMin, y=expMax, z=expComp, w=bloomIntensity
    vec4 p2;   // x=cdlSlope, y=cdlSaturation, z=invGamma, w=distortAmount (0 = off)
    vec4 p3;   // xyz=cdlPower (2*(1-cg)), w=r_dither (output-dither amplitude in 8-bit LSBs, 0=off)
    vec4 p4;   // tonemap_lean.frag only
    vec4 p5;   // SSIL: x=strength, y=debug (show only bounce), z=enable (0 = skip); w = VSM dyn-shadow debug (r_vsm_debug_dyn: red overlay)
    vec4 p6;   // xy reserved; z=DLSS CAS sharpen (r_dlss_sharp, 0=off); w=DLSS debug mode ±1..3 (r_dlss_debug; sign: + = DLSS output resolved this frame, − = plain scene)
    vec4 p7;   // xy reserved, zw = 1/target size when it is larger than uResolved and nothing upscaled (0 otherwise)
} pc;

layout(location = 0) out vec4 outColor;

const vec3 LUM = vec3(0.2126, 0.7152, 0.0722);

void main()
{
    // 1. Auto-exposure. The CPU passes a TEMPORALLY-SMOOTHED exposure in p5.x
    //    (eye adaptation — eases toward the metered target so the image doesn't
    //    darken/brighten instantly as the camera tilts sky↔ground). p5.x <= 0 on
    //    the first frames (before a readback is valid) → fall back to the
    //    instantaneous whole-frame-average estimate from the HDR top mip.
    float exposure = pc.p5.x;
    if (!(exposure > 0.0)) {
        vec3  avg    = textureLod(uHDR, vec2(0.5), pc.p0.y).rgb;
        // NaN FIREWALL on the average: the mip chain is LINEAR blits, so ONE
        // non-finite scene pixel reaches the top mip and this tap - and clamp/max
        // against NaN is undefined in SPIR-V, so without the select the exposure
        // (and everything scaled by it) rides on driver luck. Same guard as
        // bloom_build.frag (which eats the same chain).
        avg = mix(clamp(avg, vec3(0.0), vec3(65504.0)), vec3(0.0), isnan(avg));
        exposure = clamp(pc.p0.z / (max(dot(avg, LUM), 1e-4) + pc.p0.w), pc.p1.x, pc.p1.y) * pc.p1.z;
    }

    // Particle heat haze (R2/R4 combine_2.ps): offset the scene UV by the
    // distortion buffer (rg around neutral 0.5). At zero offset the linear
    // sample at the pixel centre equals the old texelFetch exactly.
    // UV from the DISPLAY-res resolved target (== render res when not upscaling), so
    // the fullscreen composite maps [0,1] correctly at the swapchain resolution.
    // p7.zw = 1/display size when the scene is rendered BELOW display resolution without an upscaler (r_render_scale < 1):
    // uResolved is then the small render-res image, and dividing the display-res fragment coordinate by ITS size put the
    // picture in the top-left corner with the edge stretched over the rest (Switch 540p, 30-09). 0 = old behaviour.
    vec2 uv = (pc.p7.z > 0.0) ? gl_FragCoord.xy * pc.p7.zw
                              : gl_FragCoord.xy / vec2(textureSize(uResolved, 0));
    vec2 sceneUV = uv;
    if (pc.p2.w > 0.0)
        sceneUV += (texture(uDistort, uv).rg - 0.5) * pc.p2.w;
    vec3 c = textureLod(uResolved, sceneUV, 0.0).rgb;
    // NaN FIREWALL on the composite input: a non-finite scene/DLSS pixel would
    // otherwise reach the display as a black dot. This guards the DISPLAY only
    // — the SSIL-history and water-refraction snapshots are blits of the scene
    // image taken UPSTREAM of this pass, so their feedback loops carry their
    // own guards (ssilBoost in ao_sampled.glsl). The firewall does not hide
    // the diagnosis either: r_dlss_debug 4 still classifies the raw scene
    // (magenta = NaN) from the untouched uHDR chain.
    c = mix(clamp(c, vec3(0.0), vec3(65504.0)), vec3(0.0), isnan(c)) * exposure;
#ifdef GI_RECEIVER_METER
    if (L.zoff_params.z == 103.0 || L.zoff_params.z == 111.0 ||
        L.zoff_params.z == 11.0 || L.zoff_params.z == 7.0) {
        float gain = L.zoff_params.z == 11.0 ? 1.0 : 8.0;
        outColor = vec4(sqrt(clamp(c * gain / max(exposure, 1e-6), 0.0, 1.0)), 1.0);
        return;
    }
#endif
    // Quantitative Gather views bypass the display grade. This branch
    // belongs to the final pass, never the RR input.
    if (L.zoff_params.z >= 122.0 && L.zoff_params.z <= 128.0) {
        outColor = vec4(sqrt(clamp(c / max(exposure,1e-6),0.0,1.0)),1.0);
        return;
    }
    if (L.zoff_params.z == 113.0 || L.zoff_params.z == 114.0) {
        vec3 m = c / max(exposure, 1e-6);
        if (L.zoff_params.z == 113.0) {
            outColor = vec4(vec3(sqrt(clamp(m.r,0.0,1.0))),1.0);
        } else {
            vec2 dir = clamp(m.rg / max(m.b,1e-6),vec2(0.0),vec2(1.0));
            outColor = vec4(m.b > 1e-6 ? vec3(dir,sqrt(min(m.b,1.0))) : vec3(0.0),1.0);
        }
        return;
    }
    vec3 casBase = c;   // raw exposed centre tap — the CAS sharpen (post-tonemap) works on this

    // ---- DLSS debug (r_dlss_debug, p6.w = ±mode; sign + = DLSS resolved this frame) ----
    //   1 = CAS delta heatmap (forces a floor sharpen so it shows even at r_dlss_sharp 0)
    //   2 = split screen: LEFT = render-res scene bilinear-upscaled (no DLSS), RIGHT = the
    //       real composite (DLSS output when on) — green seam at the split
    //   3 = gate flag: green tint = tonemap is compositing the DLSS output, red = plain scene
    //   4 = input sanitizer: classify the RENDER-RES scene (uHDR = what DLSS eats):
    //       magenta = NaN/Inf, red = negative channel, cyan = luminance > 1000 —
    //       any of those poisons the DLSS convolution into black smears.
    float dbgMode = abs(pc.p6.w);
    if (dbgMode > 1.5 && dbgMode < 2.5 && uv.x < 0.5) {
        c = textureLod(uHDR, sceneUV, 0.0).rgb * exposure;   // raw render-res scene, bilinear
        casBase = c;
    }
    if (dbgMode > 3.5) {
        vec3 s = textureLod(uHDR, uv, 0.0).rgb;   // pre-exposure raw scene
        vec3 col;
        if (any(isnan(s)) || any(isinf(s)))            col = vec3(1.0, 0.0, 1.0);
        else if (any(lessThan(s, vec3(0.0))))          col = vec3(1.0, 0.0, 0.0);
        else if (any(greaterThan(s, vec3(1000.0))))    col = vec3(0.0, 1.0, 1.0);
        else col = vec3(dot(s * exposure, LUM) * 0.15);   // dim grey scene for context
        outColor = vec4(col, 1.0);
        return;
    }

    // (CAS sharpen r_dlss_sharp moved POST-tonemap — sharpening here in HDR was a
    // near no-op: Reinhard's 1/(1+x)^2 slope crushed the unsharp delta before it
    // reached the screen. See the display-referred block after gamma below.)

    // Lens raindrops: screen-space droplets "on the camera", each a tiny lens that
    // REFRACTS the scene (magnify toward the drop centre) + a bright rim, sliding
    // DOWN over time. Density/size scale with rain intensity. (SSFX hud_raindrops.)
    float rainInt = clamp(L.rain_params.x, 0.0, 1.0);
    if (rainInt > 0.04 && L.rain_params.z >= 0.0) {
        vec2  res    = vec2(textureSize(uResolved, 0));
        float aspect = res.x / max(res.y, 1.0);
        float tt     = L.sky_params.w;
        for (int li = 0; li < 2; ++li) {
            float sc  = (li == 0) ? 13.0 : 20.0;
            float spd = (li == 0) ? 0.5  : 0.8;
            vec2 g = vec2(uv.x * aspect, uv.y) * sc;
            g.y -= tt * spd;                                   // run DOWN the screen (uv.y grows downward)
            vec2 cell = floor(g);
            if (hash12(cell + float(li) * 37.0) < 0.72) continue;  // only ~28% of cells carry a drop
            vec2 jit = vec2(hash12(cell + 5.0), hash12(cell + 9.0)) - 0.5;
            vec2 f   = fract(g) - 0.5 - jit * 0.6;
            float d  = length(f);
            float r  = (0.09 + 0.09 * hash12(cell + 3.0)) * (0.55 + 0.45 * rainInt);
            if (d > r) continue;
            float inside = smoothstep(r, r * 0.4, d) * 0.7;    // subtler
            vec2  refr   = (f / r) * inside * 0.03;            // gentle lens refraction
            vec3  drop   = textureLod(uResolved, sceneUV - refr, 0.0).rgb * exposure;
            c = mix(c, drop, inside);
            c += vec3(0.025) * smoothstep(r * 0.7, r, d) * inside;  // faint rim
        }
    }

    // The isolated VDDGI layers describe surfaces. Bloom would add light
    // even to a layer with zero energy (e.g. disabled RMS).
    bool giLayer = L.zoff_params.z >= 101.0 && L.zoff_params.z <= 128.0;

    // ---- SSIL debug view (r_ssil_debug) ----
    // SSIL is now applied in the FORWARD shaders (ssilBoost() multiplies the ambient
    // term, SSFX-style — see light_ubo.glsl), not here. The tonemap only offers a
    // visualization of the raw bounce buffer the receivers consume.
    if (pc.p5.y > 0.5) {
        vec3 il = textureLod(uILScene, uv, 0.0).rgb;
        il = il / (1.0 + il);   // SSFX compression → [0,1) so HDR bounce stays visible
        outColor = vec4(pow(clamp(il, 0.0, 1.0), vec3(pc.p2.z)), 1.0);
        return;
    }

    // 2. Bloom (built exposure-scaled at quarter res, gaussian-blurred) added in
    //    linear HDR — the blend_soft equivalence.
    if (!giLayer) c += texture(uBloom, uv).rgb * pc.p1.w;

#ifdef GI_RECEIVER_METER
    float preY = dot(c, LUM);
#endif
    // 3. CDL color grading in LINEAR space. R4's user build runs the USE_ACES
    //    path where the saved mod grading (e.g. Gunslinger's cg 0.515-green +
    //    saturation 1.3 in user.ltx) reads subtle; grading those same numbers
    //    in ACEScc LOG space (the non-ACES fallback) multiplies their leverage
    //    ~4× and tinted the whole world green. Linear CDL matches the ACES-path
    //    magnitude. Neutral at default console vars.
    c *= pc.p2.x;                                        // Slope (ssfx_exposure)
    c = pow(max(c, vec3(0.0)), pc.p3.xyz);               // Power (2*(1 - ssfx_color_grading))
    float luma = dot(c, LUM);
    c = luma + pc.p2.y * (c - luma);                     // Saturation (ssfx_saturation)
    c = max(c, vec3(0.0));

#ifdef GI_RECEIVER_METER
    float gradedY = dot(c, LUM);
#endif
    // 4. Reinhard normalized to white = 11.2 (R4 tonemap_sRGB).
    float W = pc.p0.x;
    c = (c / (c + 1.0)) / (W / (W + 1.0));

#ifdef GI_RECEIVER_METER
    if (L.zoff_params.z == 0.0) {
        outColor = vec4(sqrt(clamp(vec3(preY, gradedY, dot(c, LUM)) * 8.0, 0.0, 1.0)), 1.0);
        return;
    }
#endif
    // 5. Gamma (img_corrections).
    c = pow(max(c, vec3(0.0)), vec3(pc.p2.z));

    // ---- CAS sharpen on the DLSS-resolved colour (r_dlss_sharp, p6.z; 0 = off —
    // only set when DLSS ran this frame). NGX dropped built-in sharpening, so the
    // temporal resolve reads slightly soft. Runs DISPLAY-REFERRED (post Reinhard +
    // gamma, where AMD CAS lives): each raw tap goes through the same
    // exposure→Reinhard→gamma curve, the unsharp delta is built in that space and
    // ADDED to the graded pixel — sharpening in HDR was crushed by the tonemap's
    // 1/(1+x)^2 slope. Low-frequency terms (fog/bloom/CDL) cancel out of the delta.
    // Clamped to the tap neighbourhood min/max so edges sharpen without ringing.
    // Gentle display-referred contrast. Use one luminance curve for all
    // channels to preserve hue and the existing user colour controls.
    float y = clamp(dot(c, LUM), 0.0, 1.0);
    float contrast = 1.0 + 0.24 * (1.0 - y) * (y - 0.42);
    float vibrance = 1.0 + 0.055 * (1.0 - smoothstep(0.25, 0.7,
                     max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b))));
    c = max(vec3(0.0), (y + (c - y) * vibrance) * contrast);
    // Roll bright channels into white instead of hard clipping them.
    vec3 high = max(c - 0.86, vec3(0.0));
    c = min(c, vec3(0.86)) + high / (1.0 + high * 2.8);

    float sharpAmt = pc.p6.z;
    bool  casHeat  = (dbgMode > 0.5 && dbgMode < 1.5);   // r_dlss_debug 1
    if (casHeat) sharpAmt = max(sharpAmt, 0.3);          // heatmap shows even at sharp 0
    if (sharpAmt > 0.0) {
        float Wn = W / (W + 1.0);
        vec2 ts = 1.0 / vec2(textureSize(uResolved, 0));
        #define CAS_TM(x) pow(max((x) / ((x) + 1.0) / Wn, vec3(0.0)), vec3(pc.p2.z))
        vec3 t0 = CAS_TM(casBase);
        vec3 tN = CAS_TM(textureLod(uResolved, sceneUV + vec2(0.0, -ts.y), 0.0).rgb * exposure);
        vec3 tS = CAS_TM(textureLod(uResolved, sceneUV + vec2(0.0,  ts.y), 0.0).rgb * exposure);
        vec3 tW = CAS_TM(textureLod(uResolved, sceneUV + vec2(-ts.x, 0.0), 0.0).rgb * exposure);
        vec3 tE = CAS_TM(textureLod(uResolved, sceneUV + vec2( ts.x, 0.0), 0.0).rgb * exposure);
        #undef CAS_TM
        vec3 mn = min(t0, min(min(tN, tS), min(tW, tE)));
        vec3 mx = max(t0, max(max(tN, tS), max(tW, tE)));
        vec3 blur = (tN + tS + tW + tE) * 0.25;
        vec3 sharpened = clamp(t0 + (t0 - blur) * (sharpAmt * 2.0), mn, mx);
        vec3 delta = sharpened - t0;
        // Dark-halo guard: the DARKENING half of the unsharp mask reads as a black
        // fringe on thin high-contrast edges (foliage vs bright sky) — keep only a
        // third of the negative push; brightening keeps full strength.
        delta = max(delta, delta * 0.33);
        c = max(c + delta, vec3(0.0));
        // Heatmap: |delta| ×20 — grey speckle on detail = sharpen alive; pure black
        // = the unsharp mask finds nothing (or the gate is off — check the sign tint).
        if (casHeat) c = vec3(min(length(delta) * 20.0, 1.0));
    }

    // ---- VSM dyn-shadow debug (r_vsm_debug_dyn): pixels shadowed by the DYNAMIC
    // atlas (NPC/grass casters) tint RED. mask.B is written raw by vsm_resolve,
    // UNGATED by r_vsm_dyn_gate — it shows the dyn atlas's actual content, so
    // "red blob under the NPC" = casters render+bin fine (any shadow loss is the
    // resolve gate), "no red at all" = casters never reach the dyn atlas.
    if (pc.p5.w > 0.5) {
        float dyn = textureLod(uVsmMask, uv, 0.0).b;
        c = mix(c, vec3(1.0, 0.03, 0.03), 0.7 * clamp(dyn, 0.0, 1.0));
    }

    // 6. Output dither (r_dither). The swapchain is 8-bit UNORM, so any SLOW
    // gradient — AO-modulated ambient on flat asphalt, sky-ambient on distant
    // slopes, dusk sky — quantizes into visible contour STRIPES ("полосы"). The
    // AO-side data is smooth (offline-verified, _parked/gtao_band_repro.js); the
    // bands are born HERE, at the 8-bit write. This is why every geometric AO
    // bias was a no-op while forcing AO to a CONSTANT (grazing fade, strength 0,
    // debug 4) "fixed" them: a constant has no gradient to contour. TPDF dither
    // (difference of two decorrelated IGNs → triangular ±1 LSB) linearizes the
    // quantizer: steps become imperceptible per-pixel grain, mean is unchanged.
    // Monochrome (same offset per channel) to avoid chroma noise. Static pattern
    // — no temporal shimmer, and it must NOT depend on scene state.
    if (pc.p3.w > 0.0) {
        float dA = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
        float dB = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(-0.00583715, 0.06711056))));
        c += vec3((dA - dB) * (pc.p3.w / 255.0));
    }

    // ---- DLSS debug overlays (see the block after casBase above) ----
    if (dbgMode > 1.5 && dbgMode < 2.5) {
        // Split seam: 1px green line at the half-screen boundary.
        if (abs(uv.x - 0.5) * float(textureSize(uResolved, 0).x) < 1.0) c = vec3(0.0, 1.0, 0.0);
    } else if (dbgMode > 2.5) {
        // Gate flag: green = the composite reads the DLSS output this frame, red = plain scene.
        c = mix(c, (pc.p6.w > 0.0) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), 0.2);
    }

    outColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
