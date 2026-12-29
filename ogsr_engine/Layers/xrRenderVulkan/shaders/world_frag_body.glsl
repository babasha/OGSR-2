#extension GL_GOOGLE_include_directive : require
#include "world_bindless.glsl"   // r_world_bindless twins (-DWORLD_BINDLESS): first -- its #extension precedes every declaration
#include "light_ubo.glsl"       // DynLight + Lighting UBO (set 1 b0) + set-1 samplers (b1..13)
#include "world_variants.glsl"   // SPEC_POM/SNOW/WET/IBL/DEBUG variant spec constants (Inc 1)
#include "wet_common.glsl"       // vNoise/puddlesMaskProc/rippleLayer/rainRipples
#ifdef WORLD_GLASS
#define VSM_GRASS_DIRECT         // the sun at window glass (glass.glsl)
#endif
#include "vsm_sample.glsl"       // vsmSunShadow (set 1 b14)
#include "cluster_lights.glsl"   // clustered forward (set 1 b17..19, r_clustered)
#include "shadow_common.glsl"    // spotShadowF/pointShadowF/cascTap/cascSample/sunShadow
#include "env_common.glsl"       // gtaoVis/gtaoBentN/coloredAO/skyAmbient/rainVis
#ifdef WORLD_GLASS
// Lamps mirrored in the window glass: the highlight hook of light_shade.glsl.
#define SKINNED_PROP_LIGHT
vec3 propHighlights = vec3(0.0);
float propLampSpec(vec3 N, vec3 wp, vec3 ld);
#elif !defined(WORLD_FLAT)
#define WORLD_MIRROR             // bare metal and glaze: surface_reflect.glsl
#define SKINNED_PROP_LIGHT
vec3 propHighlights = vec3(0.0);
float propLampSpec(vec3 N, vec3 wp, vec3 ld);
#endif
#define TORCH_IN_SUN_MASK
#include "light_shade.glsl"      // shadeDynLight/dynLights
#include "flow_sim_sample.glsl"  // simWater*/simFlow/groundHm/waterDebugColor
#include "wetness.glsl"          // applyWetness (lmap/vlit) + applyWetnessCore
#include "bump_common.glsl"      // uTexBumpN (set 0 b4): material normal + gloss
#include "surface_field.glsl"    // SF_* (smart heightmap; r_sf_debug viz)
#include "surface_class.glsl"    // SC_* surface classification (r_sf_debug 5)
#include "tex_feedback.glsl"     // txfbReport — texture-streaming GPU feedback (set 1 b30)
#include "ddgi_receiver.glsl"    // ddgiAmbient — probe field in the ambient (set 1 b34..36)
#ifdef WORLD_GLASS
#define GLASS_BACKDROP_BINDINGS
#include "glass.glsl"            // the one glass: windows, panes, bottles
#endif
#include "rr_guides.glsl"
#ifdef WORLD_FLAT
#define NX_SUNMASK_READ                 // nfs46: + the half-res mask reader
#include "nx_sun_shadow.glsl"   // nfs43: live sun shadow for the R1 statics
#include "nx_wet.glsl"          // 10-10: rain wetness (the R3 logic, no G-buffer)
#include "nx_fog.glsl"          // 10-10: the fog fades into the sky behind (r_fog_sky)
#endif
//        // DLSS Ray Reconstruction guide outputs (locations 1..3)

// EARLY_ZTEST twin (glslc -DEARLY_ZTEST → *_earlyz.frag.spv): force the depth
// test BEFORE this shader runs. The txfbReport atomic is an FS side effect, and
// without this the driver must LATE-Z the draw (6-8x invocations vs visible,
// Кордон 23-07-2026). With it, occluded fragments never execute — feedback
// stays per-frame at zero occluded cost. ONLY legal on pipelines that don't
// write depth (early tests would write before the AT discard) — the pipeline
// cache binds this twin exactly for the no-z-write statics variants
// (Key::noZWrite / Key::atEqual, see EarlyTwin in vk_pipeline_cache.cpp).
// WORLD_GLASS (world_*_glass.frag.spv) is the window glass, bound by Key::glass. It never
// writes depth, so it takes the same early test: windows behind walls cost nothing.
#if defined(EARLY_ZTEST) || defined(WORLD_GLASS)
layout(early_fragment_tests) in;
#endif

// World pass, BOTH static-lighting variants (-DWORLD_VLIT picks vert-lit):
//   lmap — albedo x baked LIGHTMAP (hemi/AO)
//   vlit — albedo x baked VERTEX lighting (offline point lights + bounce, no sun)
// plus, identically for both: dynamic R4-style sun (per-pixel N·L x shadow map),
// env hemisphere sky fill, rain wetness and distance fog.
//
// The two used to be separate 470/399-line files that shared ~245 lines verbatim —
// POM, every debug view, wetness, IBL, glass and fog were maintained twice, and the
// vlit copy's comments had already decayed into "see world_lmap.frag" pointers. The
// ONLY real difference is where the baked occlusion scalar comes from; everything
// below keys off `bakeOcc` and is variant-agnostic. Shared lighting/shadow/wet
// helpers live in the includes above; only POM and main() stay here.

#ifndef WORLD_BINDLESS   // the bindless twins take these from uWorldTex[] (world_bindless.glsl)
layout(set = 0, binding = 0) uniform sampler2D uTexDiffuse;
layout(set = 0, binding = 1) uniform sampler2D uTexDetail;
layout(set = 0, binding = 2) uniform sampler2D uTexLmap;   // vlit: unused (white fallback)
layout(set = 0, binding = 3) uniform sampler2D uTexBumpX;   // .a = height (POM); flat=1 -> no parallax
#define WORLD_DETAIL_SCALE pc.detailScale
#define WORLD_STREAM_ID    pc.streamID
#endif

layout(push_constant) uniform PushConstants {
    mat4  mvp;
    vec2  uvScale;
    float alphaRef;
    float detailScale;
    float dynHemi;       // sky-ambient gate: 1.0 statics, ray-traced 0..1 for dynamics
    // 84..116 = per-frame tess block (TES); the FS only needs the feedback id past it.
    layout(offset = 116) uint streamID;   // texture-streaming feedback slot (0xFFFFFFFF = none)
    layout(offset = 120) uint hdMaterial;
} pc;

// Varyings. The two variants carry DIFFERENT baked data, so the slot assignment
// differs — it must keep matching world_{lmap,vlit}_vert_body.glsl exactly.
#ifdef WORLD_VLIT
layout(location = 0) in  vec2  vUV;
layout(location = 1) in  vec2  vDetailUV;
layout(location = 2) in  vec3  vBakedColor;  // offline point lights + bounce (NO direct sun)
#ifdef HD_INSTANCED
layout(location = 9) flat in uint vInstanceSurface;
#endif
layout(location = 3) in  float vSunMask;     // (legacy per-vertex sun mask; sun is now dynamic)
layout(location = 4) in  vec3  vWorldPos;
layout(location = 5) in  vec3  vNormal;
layout(location = 7) in  float vBakedHemi;   // NORMAL.a = baked sky access (see world_vlit_vert_body)
#else
layout(location = 0) in  vec2  vUV;
layout(location = 1) in  vec2  vDetailUV;
layout(location=6) in vec4 vPatchShape;
layout(location = 2) in  vec2  vLmapUV;
layout(location = 3) in  vec3  vWorldPos;
layout(location = 4) in  vec3  vNormal;
#endif
layout(location = 0) out vec4  outColor;

#ifndef WORLD_FLAT
#include "hd_material.glsl"
#else
#include "hd_layers.glsl"
layout(std430, set=0, binding=5) readonly buffer HDLibrary { HDMaterial hdLibrary[]; };
#endif

#ifdef WORLD_GLASS
float propLampSpec(vec3 N, vec3 wp, vec3 ld)
{
    vec3 V = normalize(L.eye_pos.xyz - wp);
    return glassLampGlint(dot(N, V) < 0.0 ? -N : N, V, ld);
}
#endif

#include "world_roughness.glsl"   // worldRoughness (shared with skinned.frag)
#ifdef WORLD_MIRROR
#include "surface_reflect.glsl"
float propLampSpec(vec3 N, vec3 wp, vec3 ld)
{
    return surfaceGlint(N, normalize(L.eye_pos.xyz - wp), ld);
}
#endif

// Height from the `#` alpha (geometry-based, R4's displacement source - NOT
// albedo, which on multi-tone brickwork makes dark-vs-light bricks into false
// cliffs). HIGH-PASSED against a blurred baseline: keeps only the detail (mortar
// grooves), centered at 0.5 so it carves both ways. gain deepens it.
float pomDepth(vec2 uv, float lod, float baseline)
{
    float h = textureLod(uTexBumpX, uv, lod).a;
    return clamp(0.5 - (h - baseline) * 4.0, 0.0, 1.0);
}

// Parallax occlusion (relief) mapping: steep linear march + binary refine, in a
// per-pixel screen-derivative tangent frame (Schueler) - no per-vertex tangent.
// Gated to materials with a real `#` (flat fallback alpha=1 -> skipped).
vec2 parallaxUV(vec2 uv, vec3 N, vec3 wp, out vec3 outN, out float outShadow, out float outAO, out float wallRelief)
{
    wallRelief = 0.0;
    outN = N;          // default: unperturbed geometric normal (early-outs below)
    outShadow = 1.0;   // default: no self-shadow
    outAO = 1.0;       // default: no contact AO
    float amp = L.pom_params.x;
    if (amp <= 0.0) return uv;
    if (textureLod(uTexBumpX, vec2(0.5), 8.0).a > 0.985) return uv;   // flat material -> no POM
    float dist = length(L.eye_pos.xyz - wp);
    float fade = 1.0 - smoothstep(L.pom_params.z * 0.5, L.pom_params.z, dist);   // full to far*0.5, gone by far
    amp *= fade;
    // Per-orientation strength: walls/fences (N.y~0) full; floors (N.y->+1) ->
    // r_pom_floor; ceilings (N.y->-1) -> r_pom_ceil.
    float orient = (N.y >= 0.0)
        ? mix(1.0, L.pom_params3.w, clamp( N.y, 0.0, 1.0))   // floor (up-facing)
        : mix(1.0, L.pom_params3.z, clamp(-N.y, 0.0, 1.0));  // ceiling (down-facing)
    amp *= orient;
    if (amp <= 1e-5) return uv;

    vec2 tsz  = vec2(textureSize(uTexBumpX, 0));
    vec2 ddx  = dFdx(uv) * tsz, ddy = dFdy(uv) * tsz;
    float lod = max(0.5 * log2(max(dot(ddx, ddx), dot(ddy, ddy))), 0.0) + L.pom_params2.x;
    float baseline = textureLod(uTexBumpX, uv, lod + 3.0).a;   // low-freq baseline for the high-pass

    // Cotangent frame from world-pos + uv derivatives (maps tangent -> world).
    vec3 dp1 = dFdx(wp),  dp2 = dFdy(wp);
    vec2 du1 = dFdx(uv),  du2 = dFdy(uv);
    vec3 dp2p = cross(dp2, N), dp1p = cross(N, dp1);
    vec3 T = dp2p * du1.x + dp1p * du2.x;
    vec3 B = dp2p * du1.y + dp1p * du2.y;
    float inv = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-18));
    T *= inv; B *= inv;

    // r_pom_height is WORLD metres, converted to THIS material's UV units via
    // the UV→world Jacobian (sqrt of world-area per UV-area). A fixed UV
    // amplitude looked right on densely-mapped brick but on cliffs/rocks —
    // whose UVs stretch metres per texel — the same 0.02 UV meant METRE-deep
    // relief: the march shredded them into "spikes". World-normalized depth
    // keeps walls as tuned and collapses on stretched mappings by itself.
    // The cap bounds tiny-density UVs (decal-scale) to the old-look ballpark.
    float uvArea = abs(du1.x * du2.y - du1.y * du2.x);
    float wPerUV = sqrt(length(cross(dp1, dp2)) / max(uvArea, 1e-12));
    amp = min(amp / max(wPerUV, 1e-3), 0.035);

    vec3 V   = normalize(L.eye_pos.xyz - wp);
    vec3 Vts = vec3(dot(V, T), dot(V, B), dot(V, N));
    vec2 Pmax = (Vts.xy / max(abs(Vts.z), 0.3)) * amp;   // total UV shift at full depth

    // More steps at grazing angle; FEWER as POM fades with distance.
    int steps = int(clamp(mix(L.pom_params.y, 12.0, abs(Vts.z)) * mix(0.5, 1.0, fade), 8.0, 64.0));
    float layerH = 1.0 / float(steps);
    vec2 dUV = Pmax * layerH;

    // Steep linear march to the first layer below the surface.
    float curD = 0.0;
    vec2  curUV = uv;
    float curH = pomDepth(curUV, lod, baseline);
    for (int i = 0; i < 64; ++i) {
        if (i >= steps || curD >= curH) break;
        curUV -= dUV;
        curD  += layerH;
        curH   = pomDepth(curUV, lod, baseline);
    }
    // Binary-search refine (relief mapping): removes the up-close stair-step shimmer.
    vec2 sUV = dUV; float sD = layerH;
    for (int j = 0; j < 6; ++j) {
        sUV *= 0.5; sD *= 0.5;
        if (curD < pomDepth(curUV, lod, baseline)) { curUV -= sUV; curD += sD; }
        else                                       { curUV += sUV; curD -= sD; }
    }

    // Perturbed normal from the height gradient at the hit point.
    float tU = exp2(lod) / tsz.x, tV = exp2(lod) / tsz.y;
    float hu = textureLod(uTexBumpX, curUV + vec2(tU, 0.0), lod).a
             - textureLod(uTexBumpX, curUV - vec2(tU, 0.0), lod).a;
    float hv = textureLod(uTexBumpX, curUV + vec2(0.0, tV), lod).a
             - textureLod(uTexBumpX, curUV - vec2(0.0, tV), lod).a;
    float ns = L.pom_params2.y * 12.0 * fade * orient;
    vec3 nTS = normalize(vec3(-hu * ns, -hv * ns, 1.0));
    outN = normalize(T * nTS.x + B * nTS.y + N * nTS.z);

    // Signed height relative to the local low-pass. Avoid imprinting
    // painted colour into the geometry of brick and plaster.
    float wall = (1.0 - smoothstep(0.25, 0.72, abs(N.y))) * fade;
    wallRelief = wall * clamp((0.5 - curD) * 2.0, -1.0, 1.0);

    // Self-shadow: horizon scan toward the sun through the height field.
    if (L.pom_params2.z > 0.0) {
        vec3 Ld  = normalize(-L.sun_dir.xyz);   // to-sun (sun_dir travels downward)
        vec3 Lts = vec3(dot(Ld, T), dot(Ld, B), dot(Ld, N));
        vec2 lxy = Lts.xy;
        if (Lts.z > 0.02 && dot(lxy, lxy) > 1e-6) {
            vec2  sdir  = normalize(lxy);
            float reach = (exp2(lod) / min(tsz.x, tsz.y)) * 6.0;
            float h0    = textureLod(uTexBumpX, curUV, lod).a;
            float occ   = 0.0;
            for (int s = 1; s <= 8; ++s) {
                float hs = textureLod(uTexBumpX, curUV + sdir * reach * (float(s) * 0.125), lod).a;
                occ = max(occ, hs - h0);
            }
            outShadow = mix(1.0, clamp(1.0 - occ * L.pom_params2.z * 20.0 * (1.0 - Lts.z) * orient, 0.0, 1.0), fade);
        }
    }
    // POM-AO: view-independent contact occlusion from the heightfield.
    if (L.pom_params2.w > 0.0) {
        float aoReach = (exp2(lod) / min(tsz.x, tsz.y)) * 4.0;
        float h0 = textureLod(uTexBumpX, curUV, lod).a;
        float aoSum =
              max(0.0, textureLod(uTexBumpX, curUV + vec2( aoReach, 0.0), lod).a - h0)
            + max(0.0, textureLod(uTexBumpX, curUV + vec2(-aoReach, 0.0), lod).a - h0)
            + max(0.0, textureLod(uTexBumpX, curUV + vec2(0.0,  aoReach), lod).a - h0)
            + max(0.0, textureLod(uTexBumpX, curUV + vec2(0.0, -aoReach), lod).a - h0);
        outAO = clamp(1.0 - (aoSum * 0.25) * L.pom_params2.w * 6.0, 0.35, 1.0);
        outAO = mix(1.0, outAO, orient * fade);
    }
    return curUV;
}

#ifdef CLUSTER_FADE
#ifdef WORLD_VLIT
layout(location = 6) flat in uint vFadeBits;
#else
layout(location = 5) flat in uint vFadeBits;
#endif
// 4x4 Bayer screen-door for the LOD crossfade: the appearing cluster keeps
// dither < fadeIn while its parent keeps dither >= fadeOut; both fades come
// from the SAME sphere/error values in the cull, so coverage sums to 1.
float clusterDither()
{
    const float kBayer[16] = float[16](0.,8.,2.,10., 12.,4.,14.,6., 3.,11.,1.,9., 15.,7.,13.,5.);
    ivec2 p = ivec2(gl_FragCoord.xy) & 3;
    return (kBayer[p.y * 4 + p.x] + 0.5) / 16.0;
}
#endif

#include "gi_reflectance.glsl"
void main()
{
#ifdef CLUSTER_FADE
    {
        uint fA = (vFadeBits >> 20) & 63u;   // fade-in vs parent (63 = solid)
        uint fB = (vFadeBits >> 26) & 63u;   // fade-out to children (0 = none)
        if (fA < 63u || fB > 0u) {
            float d = clusterDither();
            if (d >= float(fA) / 63.0 || d < float(fB) / 63.0) discard;
        }
    }
#endif
    if (pc.alphaRef < -1.5) lampReceiver = LAMP_TILE;   // glass: no prepass depth of its own
    // POM: offset the base UV before sampling; shift the detail UV by the same
    // world-space delta. Lightmap UV is NOT parallaxed (low-freq baked light).
    // SPEC_POM: true only for materials with a real `#` height (mat->tessellated).
    // Flat materials bake the false variant → the whole parallaxUV call and its VGPR
    // footprint vanish (same result the runtime flat-probe gave, off the register budget).
    // Shading normal, flipped toward the VIEWER when it points away: X-Ray statics
    // include one-sided zero-thickness sheets rendered two-sided (village plank
    // walls) — seen from behind, the vertex normal points THROUGH the sheet toward
    // the sun, so the interior "wall" shaded as sun-lit and no shadow bias could
    // save it (receiver depth ≈ caster depth, coplanar sheets). NOT gl_FrontFacing:
    // X-Ray content's winding is uncorrelated with its vertex normals (the D3D
    // renderer never used facing), so trusting it inverted CORRECT normals — the
    // wallpapered interior quad of the same wall lit up whole. dot(N, toEye) is
    // winding-agnostic: it only answers "does this normal face the visible side".
    vec3 vN = normalize(vNormal);
    if (dot(vN, L.eye_pos.xyz - vWorldPos) < 0.0) vN = -vN;
    float wallRelief = 0.0;
    vec3 pomN = vN; float pomShadow = 1.0, pomAO = 1.0;
    vec2 pUV = vUV;
#ifdef WORLD_BINDLESS
    uint hdMaterial = worldMatRec[vMatId].hdMaterial;
#else
    uint hdMaterial = pc.hdMaterial;
#endif
#ifdef HD_INSTANCED
    hdMaterial = vInstanceSurface;
#endif
    bool hdAtlas = (hdMaterial & 255u) != 0u;
#ifndef WORLD_FLAT
    bool hdFlame = false;
    if (hdAtlas)
        pUV = hdParallax(hdMaterial, vN, vWorldPos, vUV);
    else
#endif
    if (SPEC_POM)
        pUV = parallaxUV(vUV, vN, vWorldPos, pomN, pomShadow, pomAO, wallRelief);
    vec2 pDetailUV = vDetailUV + (pUV - vUV) * WORLD_DETAIL_SCALE;

#ifdef WORLD_FLAT
    // -nx_bisect2 statics sub-experiments (Switch, 01-10; vk_env_light sets zoff_params.w for ONE frame, 0 = normal):
    // 1 no diffuse texture (cutout materials keep the fetch for their alpha test), 2 diffuse mip +1, 3 no lightmap,
    // 4 no dynamic lights, 5 unlit (texture only), 6 constant colour (no texture, no lighting) = raster floor.
    int nxe = int(L.zoff_params.w + 0.5);
#else
    const int nxe = 0;
#endif
    vec4 base;
    if (nxe == 2)
        base = texture(uTexDiffuse, pUV, 1.0);
    else if ((nxe == 1 || nxe == 6) && pc.alphaRef < 0.0)
        base = vec4(0.5, 0.5, 0.5, 1.0);
    else
        base = texture(uTexDiffuse, pUV, L.spot_flash.z);   // DLSS mip bias (0 native)
    // Alpha UNBIASED for the cutout test — biased alpha mips shrink coverage on
    // fences/grates/foliage cards (black-hole artifacts under DLSS upscaling).
    if (L.spot_flash.z != 0.0) base.a = texture(uTexDiffuse, pUV).a;
    // Streaming feedback: the LOD this sample actually wanted (unclamped — negative
    // = resident mips are too coarse), before the cutout discard so even mostly-
    // discarded fences report. Includes the DLSS bias the color sample used.
    // SPEC_FEEDBACK = streamer master gate (off ⇒ the atomic is DCE'd away).
    // Occlusion cost is handled by the EARLY_ZTEST twin above, not by gating.
    if (SPEC_FEEDBACK)
        txfbReport(WORLD_STREAM_ID, textureQueryLod(uTexDiffuse, pUV).y + L.spot_flash.z);
#ifndef WORLD_FLAT
    if (hdAtlas) base.a = 1.0; // BC3 alpha stores height
#endif
    if (pc.alphaRef >= 0.0 && base.a < pc.alphaRef) discard;

    // EMISSIVE-ADDITIVE (aref == -3 ONLY: effects\glow halos, selflight): unlit
    // texture ADDS over the scene; lighting/fog don't apply. ANGLE FADE for the
    // crossed halo quads (edge-on quad → 0). Lightplanes are aref -4, below.
    if (pc.alphaRef < -2.5 && pc.alphaRef > -3.5) {
        vec3  Vv   = normalize(L.eye_pos.xyz - vWorldPos);
        float face = abs(dot(normalize(vNormal), Vv));
        float w    = face * face;
        outColor = vec4(base.rgb * 2.0 * w, base.a * w);
        return;
    }

    // r_ssao_debug 1: show the AO factor this pixel ACTUALLY multiplies its ambient
    // by — i.e. gtaoVis(), strength exponent included. It used to sample uAO raw,
    // which made r_ssao_strength look DEAD in this view (the pow lives in gtaoVis)
    // and sent a whole session chasing a knob that was working fine. The unmodified
    // buffer is still available: the readback stats and ssao_dump.bin read s_img[0]
    // directly and are untouched by the exponent.
    if (SPEC_DEBUG && L.ao_params.w > 0.5) {
        outColor = vec4(vec3(gtaoVis()), base.a);
        return;
    }

    // r_wet_debug 1 (darken arrives negative): rain-map visibility.
    if (SPEC_DEBUG && L.rain_params.z < 0.0) {
        outColor = vec4(vec3(rainVis(vWorldPos)), base.a);
        return;
    }

    // r_bump_debug: 1 = decoded WORLD normal, 2 = material gloss. The R4 unpack is
    // .wzy for the normal and .x for gloss; a mod texture authored as a plain RGB
    // normal map comes out of that swizzle inverted, which is trivial to spot as a
    // colour field and nearly impossible to spot as "the walls light oddly".
    if (SPEC_DEBUG && L.bump_params.y > 0.5) {
        float dbgG;
        vec3  dbgN = bumpNormal(normalize(vNormal), vWorldPos, pUV, 1.0, dbgG);
        outColor = (L.bump_params.y > 1.5) ? vec4(vec3(dbgG), base.a)
                                           : vec4(dbgN * 0.5 + 0.5, base.a);
        return;
    }

    // r_puddle_debug: sim on -> depth/flow; else the SSS puddle coverage (grayscale).
    int pdbg = int(L.pom_params5.w + 0.5);
    if (SPEC_DEBUG && pdbg > 0) {
        outColor = (L.pom_params6.x > 0.5)
            ? vec4(waterDebugColor(vWorldPos, pdbg), base.a)
            : vec4(vec3(puddlesMaskProc(vWorldPos.xz, clamp(L.rain_params.y * L.pom_params7.y * 1.5, 0.0, 1.0), L.pom_params7.w)), base.a);
        return;
    }

    // r_pom_debug 1: POM occlusion mask (contact AO x sun self-shadow).
    if (SPEC_DEBUG && L.pom_params3.x > 0.5) {
        outColor = vec4(vec3(pomAO * pomShadow), base.a);
        return;
    }

    // r_clustered_debug: per-cluster dynamic-light-count heatmap (blue 0 .. red many).
    if (SPEC_DEBUG && L.cluster_params.w > 1.5) {
        int cnt = clusterLightCount(vWorldPos, L.eye_pos.xyz, L.cam_dir.xyz, gl_FragCoord.xy, L.ao_params.xy, L.cluster_params, L.cluster_params2);
        outColor = vec4(clusterHeat(cnt), base.a);
        return;
    }

    // r_sf_debug: Surface Field viz (1 height, 2 slope, 3 curvature, 4 sky, 5 canopy).
    int sfdbg = int(L.sf_params.y + 0.5);
    if (SPEC_DEBUG && sfdbg > 0) {
        vec3 nn = normalize(vNormal);
        outColor = vec4((sfdbg == 5) ? SC_DebugColor(SC_Refine(SC_STATIC, nn))   // lmap = building, vlit = prop
                                      : SF_DebugColor(vWorldPos, nn, sfdbg), base.a);
        return;
    }

#ifdef WORLD_FLAT
    // r_world_flat 1 (WORLD_FLAT twin of this shader): R1 lighting. The original R1 renderer lit a lightmapped static as
    //     light = hemi + sun_color * N.L * lmap.a (+ baked static lights + dynamic lights)      out = diffuse * light
    // with the SUN'S SHADOW BAKED INTO THE LIGHTMAP ALPHA (the level's lmap#N_2 alpha is exactly that mask: building and road
    // footprints) and only the sun's colour/direction live. So static-on-static sun shadows cost one texel fetch and no
    // shadow map. No detail, no POM/bump, no IBL/GI/AO/wet/snow/SSAO. vlit statics have no baked sun mask in the data, so
    // their sky access stands in for it.
    {
        if (nxe >= 5) { outColor = vec4(base.rgb, base.a); return; }
        vec3  sunTo = normalize(-L.sun_dir.xyz);
        float nl    = max(dot(vN, sunTo), 0.0);
    #ifdef WORLD_VLIT
        float hemi   = clamp(vBakedHemi, 0.0, 1.0);
        float sunVis = hemi;
        vec3  baked  = hdAtlas ? vec3(0.) : vBakedColor * 1.5;
    #else
        vec4  lmv    = vec4(0.5, 0.5, 0.5, 1.0);
        if (nxe != 3) lmv = texture(uTexLmap, vLmapUV);
        float hemi   = dot(lmv.rgb, vec3(1.0 / 3.0));
        float sunVis = clamp(lmv.a * 2.0, 0.0, 1.0);
        vec3  baked  = vec3(0.0);
    #endif
        // nfs43: where a live sun map covers the point it replaces the baked mask (which was baked for one fixed sun);
        // beyond the far map the baked lightmap alpha stays. puddle_geo.w > 0.5 = no maps this frame.
        if (L.puddle_geo.w < 0.5 && nl > 0.005) {
            float cov;
            // nfs46: puddle_geo.w < -0.5 = the half-res sun mask was resolved this frame -> one depth-aware read.
            const float live = (L.puddle_geo.w < -0.5) ? nxSunMaskShadow(gl_FragCoord.xy, gl_FragCoord.z, cov)
                                                       : nxSunShadowCov(vWorldPos, cov);
            sunVis = mix(sunVis, live, cov);
        }
        vec3 light = L.sun_color.rgb * (nl * sunVis)
                   + skyAmbient(vN) * (hemi * L.sky_params.y)
                   + L.ambient.rgb * hemi
                   + baked
                   + vec3(0.10);                      // minimum light: an unlit room is dark, not black
        if (nxe != 4) light += dynLights(vWorldPos, vN);
        vec3 col = base.rgb * light * 2.0;   // R1: out = diffuse * light * 2 (same x2 the full path has in albedo)
        col = nxWetApply(col, nxWetAmount(vWorldPos, vN, hemi), vWorldPos, vN);   // 10-10: wet in the rain
        // 10-10: the distance fog, as the full path below and the R1 terrain/crowns/grass have it -- the fog ends at the far
        // plane (Environment_misc: fog_distance <= far_plane_render - 10), so the world fades out instead of being cut
        float fog = clamp(length(vWorldPos - L.eye_pos.xyz) * L.fog_params.w + L.fog_params.x, 0.0, 1.0);
        if (fog > 0.0) col = mix(col, nxFogColor(vWorldPos, fog), fog);   // r_fog_sky: into the sky behind
        outColor = vec4(col, base.a);
        return;
    }
#else
    // Keep the detail footprint continuous across parallax depth jumps.
    float detailBias = exp2(L.spot_flash.z);
    vec3 detail = hdAtlas ? vec3(.5) : textureGrad(uTexDetail, pDetailUV, dFdx(vDetailUV)*detailBias,
                              dFdy(vDetailUV)*detailBias).rgb;
    vec3 albedo = 2.0 * base.rgb * detail;

    // THE baked occlusion scalar — the one place the two variants genuinely differ.
    // Everything downstream (sky fill, IBL sky visibility, r_ao_flat, r_shade_debug)
    // reads `bakeOcc` and needs to know nothing about where it came from. The SUN is
    // fully dynamic in BOTH, R4-style: per-pixel N.L against the live sun direction x
    // the shadow map. sun_color/ambient arrive FINAL from vk_env_light.
#ifdef WORLD_VLIT
    // vlit has no lightmap, but it is NOT missing the data: X-Ray bakes the sky
    // access into the packed NORMAL's alpha (v_static_color `Nh : NORMAL //
    // (nx,ny,nz,hemi occlusion)`), which deffer_base_flat.ps reads straight back as
    // `h = I.position.w`. This is the lmap path's lightmap occlusion twin, so it
    // enters the sky term with the SAME weight (no extra 0.5).
    //
    // It used to be guessed from the baked vertex COLOUR instead — but that channel
    // holds offline POINT lights, which outdoors is nothing at all: measured over
    // level.geom, mean luminance is 0.006 on Cordon and exactly 0.000 on Pripyat
    // (its vertex colour AND sun mask are 100% zero). So the guess collapsed to its
    // own 0.15 floor for every vert-lit static on the map, open sky or basement
    // alike — benches, kerbs and fences rendered as if standing in the dark.
    float bakeOcc = clamp(vBakedHemi, 0.0, 1.0);
#else
    // Lightmap keeps HEMI/AO duty only: lm.rgb -> occlusion scalar.
    vec4  lm      = texture(uTexLmap, vLmapUV);
    float bakeOcc = dot(lm.rgb, vec3(1.0 / 3.0));
#endif
    vec3  geomN   = vN;   // flat, backface-flipped - for the sky fill (sharp cube -> perturbed = mirror)
    vec3  Nw      = pomN;   // POM-perturbed normal -> sun + dyn lights catch the relief
    // MATERIAL normal + gloss (`<bump>.dds`). REFINES the POM normal rather than
    // replacing it: parallax carries the big relief, the map carries the grain.
    // Materials without one bind a flat/zero-gloss 1x1, so this is a no-op for them.
    float matGloss = 0.0;
    vec3 lampN = Nw;
    if (!hdAtlas) {
        vec3 nt = readBump(pUV, L.bump_params.x, matGloss);
        vec3 dx = dFdx(vWorldPos), dy = dFdy(vWorldPos);
        vec2 du = dFdx(pUV), dv = dFdy(pUV);
        Nw = applyBump(pomN, nt, dx, dy, du, dv);
        // Local lights use the same sample without the extra relief tilt.
        lampN = Nw;
        if (SPEC_POM && pomN != geomN) {
            // Without a resident normal the fallback is the unperturbed face.
            lampN = geomN;
            if (nt != vec3(0.0)) {
                int count = L.cluster_params.w > 0.5
                          ? clusterLightCount(vWorldPos, L.eye_pos.xyz, L.cam_dir.xyz, gl_FragCoord.xy,
                                              L.ao_params.xy, L.cluster_params, L.cluster_params2)
                          : int(L.counts.x + 0.5);
                if (count > 0) lampN = applyBump(geomN, nt, dx, dy, du, dv);
            }
        }
    }
    // Matte recessed mortar and pitted concrete scatter more broadly than
    // exposed edges. Preserve existing high-gloss materials and flat walls.
    float porous = 1.0 - smoothstep(0.23,0.55,matGloss);
    float joint = max(-wallRelief,0.0) * porous;
    float face = max(wallRelief,0.0) * porous;
    matGloss *= 1.0 - 0.52*joint + 0.12*face;
    pomAO *= 1.0 - joint * clamp(L.pom_params2.w,0.0,1.0) * 0.56;
    albedo *= 1.0 + 0.045*face;
    if (L.sun_color.w > 1.5 && pc.alphaRef == -1.0)
        albedo = giLegacyReflectance(albedo);
    vec3 surfaceF0 = vec3(0.04);
    float surfaceRough = worldRoughness(matGloss, L.bump_params.z);
    float surfaceSpec  = worldReflectance(matGloss, L.bump_params.z);
#ifdef WORLD_MIRROR
    // An ordinary material keeps its kind where an HD one keeps its row and seed.
    uint surfaceKind = hdAtlas ? 0u : hdMaterial >> 8u;
    if (surfaceKind != 0u)
        surfaceMirror(surfaceKind, base.rgb, matGloss, textureLod(uTexBumpN, pUV, 20.0).x,
                      albedo, surfaceRough, surfaceF0, surfaceSpec);
#endif
#ifndef WORLD_FLAT
    if (hdAtlas) {
        vec4 shape=vec4(1.);
#ifdef WORLD_VLIT
        shape-=vec4(vBakedColor,vSunMask);
#else
        if(hdLibrary[hdMaterial&255u].control.w!=0u) shape=vPatchShape;
#endif
        hdSurface(hdMaterial, vN, vWorldPos, pUV, base.rgb, shape, albedo, Nw, surfaceRough, surfaceF0, hdFlame);
        surfaceSpec = 1.0;   // scanned materials bring a real F0
    }
#endif
    // SNOW (Surface Field consumer, r_snow): whiten by surface type x slope x sky
    // exposure - flat up-facing roofs/floors accumulate, walls/ceilings/steep none.
    // SF_SkyExposure() is ~9 rainVis gathers — skip the whole snow query when there
    // is none this frame (summer: sf_params.w == 0). Identical result: the term was
    // multiplied by clamp(sf_params.w,0,1) == 0 anyway, only the taps are saved.
    float snow = 0.0;
    if (SPEC_SNOW && L.sf_params.w > 0.0)
        snow = SC_SnowAmount(SC_Refine(SC_STATIC, geomN), geomN, SF_SkyExposure(vWorldPos)) * clamp(L.sf_params.w, 0.0, 1.0);
    albedo = mix(albedo, vec3(0.90, 0.93, 0.97), snow);
    // Finish local illumination before GI so the second normal dies here.
    lampN = normalize(mix(hdAtlas ? Nw : lampN, geomN, snow));
    vec3 localLight = dynLights(vWorldPos, lampN);
    Nw = normalize(mix(Nw, geomN, snow));   // snow smooths the microrelief -> less "texturey"

    float sunMask = max(dot(Nw, normalize(-L.sun_dir.xyz)), 0.0);
    float sunGain = 1.0;
    // Even a grazing positive cosine carries direct energy. Skipping the
    // shadow lookup here left thin, fully unshadowed strips in dark rooms.
    if (sunMask > 0.0) {
        // VSM (r_vsm) vs the cascade path - gated per frame by shadow_params.w.
        float sunSh = (L.shadow_params.w > 0.5) ? vsmSunShadow(gl_FragCoord.xy * L.ao_params.xy)
                                                : sunShadow(vWorldPos);
        if (L.sun_color.w == 0.0 && L.puddle_geo.w < 0.5)
            sunGain = windowSunGain(vWorldPos, L.rain_vp, bakeOcc, sunSh, L.sun_color.rgb);
        sunMask *= sunSh * pomShadow;   // sun shadow x POM groove self-shadow
    }

    // Hemisphere sky fill (R4 hmodel) replaces the flat hemi term.
    float visibility = gtaoVis();
    if (SPEC_DEBUG && L.zoff_params.z == 108.0) albedo = vec3(0.75);
    vec3 surfaceAO = coloredAO(visibility, albedo);
    vec3 localDetail = pomAO * ssilBoost();
    // dynHemi < -0.5 = dynamic visual (sign carries the "model xform follows" flag
    // for the VS); the real ray-traced sky visibility is -dynHemi-1.
    float dynHemiL = (pc.dynHemi < -0.5) ? (-pc.dynHemi - 1.0) : pc.dynHemi;
    if (SPEC_DEBUG && L.pom_params3.y > 0.5) { surfaceAO = localDetail = vec3(1.0); bakeOcc = 1.0; dynHemiL = 1.0; }   // r_ao_flat debug
    // Ambient takes the POM-perturbed normal now (see the note in world_terrain.frag):
    // the "sharp cube -> perturbed = mirror" reason for pinning it to geomN died with
    // the switch to SH9 irradiance, which is smooth by construction.
    //
    // The sky-hemisphere term, before AO. Named because the DDGI probe field
    // REPLACES exactly this quantity (r_ddgi_light) — see ddgi_receiver.glsl for
    // why replacing and not adding, and why the baked scalar stays on top of it.
    // With SPEC_DDGI off the ternary folds away and the sum below is the one that
    // was here before the volume existed.
    // ⚠ The scalar keeps its ORIGINAL factor order (float addition/multiplication
    // is not associative — the same rule that keeps the two sums below spelled out
    // per variant). bakeSky is the sky-ACCESS scalar on its own, for DDGI.
    vec3 ambientNormal = gtaoBentN(Nw);
    vec3 skyFill = skyAmbient(ambientNormal) * (bakeOcc * L.sky_params.y * dynHemiL);
    float bakeSky  = bakeOcc * dynHemiL;
    // Only the direct diffuse term gets the window contrast. Keep the
    // original visibility for wet surfaces and the specular BRDF.
    float sunDiffuse = sunMask * sunGain;
    vec3 occ = surfaceAO * localDetail;
    vec3 ambFill = skyFill;
    float flatK = 1.0;
    vec3 indirect = skyFill * occ;
    if (SPEC_DDGI && L.ddgi_params.x > 0.0)
        indirect = ddgiSurfaceAmbient(skyFill, vWorldPos, Nw, geomN, ambientNormal, bakeSky,
                                      visibility, surfaceAO, localDetail, flatK, ambFill);
    // Scale the existing diffuse bounce only. Preserve all AO and detail
    // ratios, do not add a floor or lift emissive/direct/specular terms.
    if (L.sun_dir.w > 0. && hdAtlas && hdLibrary[hdMaterial & 255u].metric.y == 0.) {
        float enclosed = 1. - smoothstep(.025, .38, bakeSky);
        indirect *= 1. + min(5., L.sun_dir.w * enclosed);
    }
    // ⭐ flatK == 0 (r_ddgi_light/gather weight 1, deep inside the volume): the flat fill is fully displaced by the
    // field and this term is an exact zero, so its 13-tap rain-map gate is not evaluated. Bit-identical (the gate is
    // clamped 0..1, the product was +0.0); flatK < 0 or > 0 takes the unchanged expression.
    vec3 flatFill = (flatK != 0.0) ? L.ambient.rgb * occ * skyAmbientGate(vWorldPos) * flatK : vec3(0.0);
#ifdef WORLD_VLIT
    // The offline lamps in vertex RGB are a flat fill like L.ambient: the field
    // traces the live lamps, so it displaces both. Lightmapped walls never had
    // this term, and props glowed in rooms whose walls were black (15 Dec 2026).
    // r_shade_debug 2 still shows the raw colour.
    vec3 lighting = (hdAtlas ? vec3(0.) : vBakedColor * (1.5 * max(flatK, 0.0)))
                  + L.sun_color.rgb  * sunDiffuse
                  + indirect
                  + flatFill   // flat sky fill gated by sky visibility (no indoor leak), faded by the field
                  + localLight;
#else
    vec3 lighting = indirect
                  + L.sun_color.rgb  * sunDiffuse
                  + flatFill   // flat sky fill gated by sky visibility (no indoor leak), faded by the field
                  + localLight;
#endif

    // r_shade_debug (zoff_params.z): lighting-component isolation. Same view
    // numbers in world_lmap / world_vlit / world_terrain:
    //  1 albedo  2 baked lightmap/vertex data  3 hemi-occ scalar  4 GTAO
    //  5 ambient sky gate  6 sky hemisphere colour  7 total lighting (no albedo)
    //  8 flat-ambient term AS SHIPPED (r_gi_flat folded in)  9 sun  10 wetness
    // 11 the ambient term AS SHIPPED — analytic sky fill with r_ddgi_light 0, the
    //    probe field with it up. The A/B for the whole of step 2 is this view
    //    against view 6 (which stays analytic) in ONE run.
    int ldbg = int(L.zoff_params.z + 0.5);
    float diagnosticSun = sunDiffuse;
    float diagnosticAlpha = 1.0;
#ifdef GI_RECEIVER_METER
    // Offline only. Pack three measurements of the same receiver in one frame.
    if (SPEC_DEBUG && (ldbg == 103 || ldbg == 111 || ldbg == 11 || ldbg == 7)) {
        vec3 lum = vec3(0.2126, 0.7152, 0.0722);
        vec3 raw = ldbg == 7 ? lighting : ambFill;
        vec3 shaded = ldbg == 7 ? lighting : indirect;
        outColor = vec4(dot(raw, lum), dot(shaded, lum), dot(shaded * albedo, lum), 1.0);
        if (ldbg == 11)
            outColor = vec4(dot(albedo, lum), visibility, dot(localDetail, lum), 1.0);
        return;
    }
#endif
#include "gi_debug.glsl"
    if (SPEC_DEBUG && ldbg > 0) {
        vec3 dbg =
            (ldbg == 1) ? albedo :
#ifdef WORLD_VLIT
            (ldbg == 2) ? (hdAtlas ? vec3(0.) : vBakedColor) :
#else
            (ldbg == 2) ? lm.rgb :
#endif
            (ldbg == 3) ? vec3(bakeOcc * dynHemiL) :
            (ldbg == 4) ? vec3(gtaoVis()) :
            (ldbg == 5) ? vec3(skyAmbientGate(vWorldPos)) :
            (ldbg == 6) ? skyAmbient(gtaoBentN(Nw)) :
            (ldbg == 7) ? lighting :
            (ldbg == 8) ? L.ambient.rgb * occ * skyAmbientGate(vWorldPos) * flatK :
            (ldbg == 9) ? L.sun_color.rgb * sunDiffuse :
            (ldbg == 11) ? ambFill :
                          vec3(clamp(L.rain_params.y, 0.0, 1.0) * rainVis(vWorldPos));
        // Debug sun shows irradiance without the material. A return here
        // otherwise leaves the three RR render targets undefined.
        if (SPEC_RRGUIDE && ldbg == 9 && pc.alphaRef >= -1.5)
            rrWriteGuides(Nw, 1.0, vec3(1.0), vec3(0.0), normalize(L.eye_pos.xyz - vWorldPos));
        outColor = vec4(dbg, 1.0);
        return;
    }

    // Rain wetness: darken + sky reflection where the rain map says open sky.
    // SPEC_WET: false in dry weather → the whole procedural wet path (noise/ripples/
    // reflection) is compiled out. applyWetness already returns 0 when dry, so identical.
    vec3 wetRefl = vec3(0.0);
    if (SPEC_WET && WET_FRAME)
        wetRefl = applyWetness(albedo, vWorldPos, Nw, sunMask, gtaoBentN(geomN), gtaoVisRaw());
    surfaceSpec = mix(surfaceSpec, 1.0, wetFilm);   // water shines on anything, as in skinned.frag

    // Sky specular IBL + sun GGX glint (r_ibl): dielectric grazing sky reflection
    // on every surface + a real sun highlight (the world sun path was diffuse-only).
    // Dielectric F0; roughness = matte base, glossier in wet weather on up-faces.
    // Occlusion-gated so it can't glow out of crevices. The strong puddle mirror
    // stays in applyWetness (this is the subtle base reflection under it).
    // r_ibl master gate hoisted up: iblSpecular/sunSpec self-early-out at ibl_params.x,
    // but the setup around them (Vv, skyVis, wetF's ~9 rainVis gathers, roughI) ran
    // regardless. Skip it all when IBL is off (default) — output identical (0 below).
    vec3  specIBL = vec3(0.0);
    float specE   = 0.0;   // reflected fraction — taken OFF the diffuse below
    if (SPEC_IBL && L.ibl_params.x > 0.004) {
        vec3  Vv      = normalize(L.eye_pos.xyz - vWorldPos);
        // sky reflection only where the surface SEES sky (baked occlusion × dynHemi).
        float skyVis  = smoothstep(0.12, 0.5, clamp(bakeOcc * dynHemiL, 0.0, 1.0));
        // ROUGHNESS FROM THE MATERIAL (r_gloss_scale). This was a flat 0.55 for the
        // entire world — plaster, rusted steel and glass reflecting the sky
        // identically, which is what made r_ibl read as one lacquer film instead of
        // material highlights. matGloss comes from the bump's .x (R4 gloss).
        // DRY BASE ONLY. This used to drop roughness 0.55 -> 0.25 on every up-facing
        // surface the moment it rained, which is two mistakes at once: it applied ONE
        // material to the entire world (statics carry no gloss map in this path, so
        // the roughness here is a stand-in, not data), and it duplicated the wet
        // reflection that applyWetness already owns behind r_wet_refl. Two systems
        // brightening the same pixels is why rain washed the frame out. Wet belongs to
        // applyWetness; this stays the honest dry sky term.
        float roughI  = surfaceRough;
        vec3  Rv      = reflect(-Vv, Nw);
        // Directional visibility along the REFLECTED ray, not just AO: the same
        // bent-normal cone the puddle mirror uses. Plain AO let the sky glow out of
        // crevices and from under overhangs, which is a second source of flat wash.
        float sOcc    = specOcclusion(gtaoBentN(geomN), Rv, gtaoVisRaw());
        float vis     = sOcc * skyVis * surfaceSpec;
        specIBL       = iblSpecular(Nw, Vv, roughI, surfaceF0) * vis;
        specIBL      += L.sun_color.rgb * sunSpec(Nw, Vv, normalize(-L.sun_dir.xyz), roughI, surfaceF0) * sunMask * surfaceSpec;
        specE         = iblSpecWeight(Nw, Vv, roughI, surfaceF0) * vis;
    }
#ifdef WORLD_MIRROR
    if (mirrorAmount > 0.0) {
        vec3  Vv = normalize(L.eye_pos.xyz - vWorldPos);
        vec3  Rv = reflect(-Vv, Nw);
        float open = smoothstep(0.12, 0.5, clamp(bakeSky, 0.0, 1.0))
                   * specOcclusion(gtaoBentN(geomN), Rv, gtaoVisRaw()) * smoothstep(-0.1, 0.1, Rv.y);
        surfaceReflect(Nw, Vv, surfaceRoom(vWorldPos, Nw, geomN, Rv, Vv, indirect, false), indirect, open,
                       L.sun_color.rgb * sunMask, propHighlights, specIBL, specE);
    }
#endif

    // Distance fog (R4): fade to the env haze colour with view distance.
    // Energy: the mirrored fraction is not also transmitted (see iblSpecWeight).
    vec3 col = albedo * lighting * (1.0 - specE) + wetRefl + specIBL;
#if defined(WORLD_VLIT) && !defined(WORLD_FLAT)
    if (hdFlame) {
        float phase = L.sky_params.w;
        float flicker = .94 + .06*sin(phase*17.) + .04*sin(phase*29.);
        float core = (1.-smoothstep(.20,.83,pUV.y))*max(0.,dot(vN,normalize(L.eye_pos.xyz-vWorldPos)));
        col = mix(vec3(2.4,.49,.045),vec3(6.,3.7,1.1),core)*flicker;
    }
#endif
    float fog = clamp(length(vWorldPos - L.eye_pos.xyz) * L.fog_params.w + L.fog_params.x, 0.0, 1.0);
    col = mix(col, L.fog_color.rgb, fog);
#ifdef WORLD_MIRROR
    surfaceAskRay(Nw, L.eye_pos.xyz - vWorldPos, false, 1.0 - fog);
#endif

    float outA = base.a;
    // (aref -4 lit-blend lightplanes sheets are never drawn — the render queue
    // drops them; Pass_LightCones draws real volumetric beams instead.)
#ifdef WORLD_GLASS
    {   // Window glass (alphaRef == -2, late blended pass): shaders/glass.glsl.
        GlassSurface s;
        s.P  = vWorldPos;
        s.N  = geomN;
        s.I  = normalize(vWorldPos - L.eye_pos.xyz);
        s.Ix = dFdx(s.I);
        s.Iy = dFdy(s.I);
        s.curv = glassCurvature(normalize(vN), vWorldPos);
        s.px   = max(length(dFdx(vWorldPos)), length(dFdy(vWorldPos)));
        s.G    = vWorldPos;
        // The baked sky access of the pane: a window deep inside a house mirrors the room.
        s.skyAccess = smoothstep(0.12, 0.5, clamp(bakeOcc * dynHemiL, 0.0, 1.0));
        s.texel  = vec4(albedo, base.a);
        bool picture = pc.alphaRef < -2.1;      // vk_glass_frame.h: alpha = its painted frame
        s.mask   = picture ? 0.0 : glassMask(textureLod(uTexDiffuse, pUV, 20.0).a);
        s.frame  = picture ? smoothstep(0.3, 0.7, base.a) : 0.0;
        s.tinted = false;
        s.plain  = false;
        s.bend   = true;
        vec4 g = glassShade(s, localLight, propHighlights);
        col  = mix(g.rgb, L.fog_color.rgb, fog);
        outA = g.a * (1.0 - fog) * (1.0 - fog);
    }
#endif
    if (SPEC_DEBUG && L.ibl_params.w > 0.5) { outColor = vec4(specIBL, 1.0); return; }   // r_ibl_debug
    if (SPEC_DEBUG) {
        vec4 ptdbg = pointDebugOverlay(vWorldPos);
        if (ptdbg.a > 0.5) { outColor = vec4(ptdbg.rgb, 1.0); return; }
    }
    // ---- RR GUIDE G-BUFFER ------------------------------------------------
    // Nw / albedo / matGloss are the values THIS pixel shaded with, which is the
    // whole point of emitting the guide from the colour pass instead of a cheap
    // re-raster: a second pass would hand RR the vertex normal and the base
    // texture, and RR would then subtract a material the frame never used.
    // ⚠GLASS (alphaRef < -1.5) is excluded. It is blended over whatever is behind
    // it, so its albedo does not describe the pixel — the guide keeps the opaque
    // surface underneath, which is the one RR has to demodulate.
    if (SPEC_RRGUIDE && pc.alphaRef >= -1.5) {
        rrWriteGuides(Nw, surfaceRough, albedo, surfaceF0 * surfaceSpec,
                      normalize(L.eye_pos.xyz - vWorldPos));
    }
    outColor = vec4(col, outA);
#endif
}
