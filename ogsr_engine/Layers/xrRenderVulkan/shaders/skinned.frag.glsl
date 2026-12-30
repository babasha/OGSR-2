#version 450
#extension GL_GOOGLE_include_directive : require
// Skinned binds the SHARED EnvLight descriptor set (vk_env_light.h, the very same
// VkDescriptorSetLayout the world uses) — only at set 2 instead of set 1, because
// set 1 carries the leaf's WorldMaterial. So every shared header works verbatim
// once the set index is pointed at 2; nothing here needs a private copy.
#define ENV_SET     2
#define VSM_GRASS_DIRECT
#define VSM_SET     2
#define CLUSTER_SET 2
#include "tex_feedback.glsl"
#include "light_ubo.glsl"         // DynLight + Lighting UBO (set 2 b0) + set-2 samplers
#define VSM_BILINEAR_PCF          // the HUD reads the atlas directly, centimetres from the eye
#include "vsm_sample.glsl"        // vsmSunShadow — screen-space VSM mask (set 2, binding 14)
#include "cluster_lights.glsl"    // clustered forward (set 2 bindings 17-19, r_clustered)
#include "shadow_common.glsl"     // spotShadowF/pointShadowF/cascTap/cascSample/sunShadow
#include "env_common.glsl"        // gtaoVis*/coloredAO/ssilBoost/skyAmbient/ibl* (pulls sky_ambient)
#include "ddgi_receiver.glsl"
#include "nx_fog.glsl"            // 10-10: the fog fades into the sky behind (r_fog_sky)
#include "world_variants.glsl"    // SPEC_IBL/DEBUG/LAMPSH/RRGUIDE -- the world's frame variants (before light_shade)
#define BUMP_SET 1
#include "bump_common.glsl"
#include "world_roughness.glsl"    // worldRoughness: gloss map -> roughness, the walls' rule
#include "surface_reflect.glsl"    // bare metal and glaze, one rule with the walls
#define GLASS_BACKDROP_BINDINGS
#include "glass.glsl"
#define SKINNED_PROP_LIGHT
#define IBL_FRAME (SPEC_IBL && L.ibl_params.x > 0.004)   // the test that sets WS_IBL
vec3 propHighlights = vec3(0.0);
float propRoughness = 0.6;
float propF0 = 0.04;
float propSpec = 1.0;   // how much of the reflection the surface keeps (gloss map amplitude)
int propKind = 0;
bool glassSurface = false;

float propLampSpec(vec3 N, vec3 wp, vec3 ld)
{
    if (dot(N, ld) <= 0.0) return 0.0;
    vec3 V = normalize(L.eye_pos.xyz - wp);
    if (mirrorAmount > 0.0) return surfaceGlint(N, V, ld);
    if (!IBL_FRAME) return 0.0;
    if (glassSurface) return glassLampGlint(dot(N, V) < 0.0 ? -N : N, V, ld);
    if (propKind == 0) return 0.0;
    if (dot(V, ld) < -0.9999) return 0.0;
    // A small area source broadens the peak at grazing angles.
    float spec = sunSpec(N, V, ld, max((propKind == 6 || propKind == 8) ? 0.23 : 0.36, propRoughness), vec3(propF0)).r;
    return min(spec, (propKind == 6 || propKind == 8) ? 1.1 : 0.48) * max(dot(N, ld), 0.0);
}
#define LAMP_VERTEX_FACE
vec3 lampFace;                    // the vertex normal: which side of the skin a lamp is on
#include "light_shade.glsl"       // shadeDynLight/dynLights
#include "rr_guides.glsl"         // DLSS Ray Reconstruction guide outputs (locations 1..3)
// skinned.frag - forward skinned shading with the diffuse texture.
// The leaf's WorldMaterial descriptor set (base/detail/lmap) is bound as set 1;
// we sample the base diffuse (binding 0) and light it with the REAL environment
// sun + hemi + ambient (set 2), so dynamics track time-of-day like the sky does.
// vertHW UVs are raw floats (no SHORT2 scale), so v_uv is used directly.

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec3 v_nrm;
layout(location = 2) in vec3 v_wpos;   // world-space position (shadow lookup)
layout(location = 4) in vec4 v_hudGI; // xyz doubles as bind-space coordinates outside the HUD
layout(location = 5) in vec4 v_marks;    // edge, base, seam, traffic
layout(location = 6) in vec4 v_deposits; // residue, stain, soil, leak
layout(location = 3) in float v_hudSun;  // 10-10 r_hud_vsun: the sun visibility of the HUD, per vertex (skinned.vert)

layout(location = 0) out vec4 o_color;

layout(set = 1, binding = 0) uniform sampler2D uTexDiffuse;

// Shared with skinned.vert; the fragment only reads hudMode (offset 76).
layout(push_constant) uniform PC {
    mat4  mvp;
    uint  skinMode;
    uint  baseBone;
    uint  boneCount;
    float hudMode;    // 1 = first-person HUD (hands/weapon)
    float hemi;       // sky-ambient gate (ray-traced sky visibility, 0..1)
    uint surfaceKind;
    uint profile;
    float originU, originV;
    float offsetX, offsetY, offsetZ;
    vec4 projection;
} pc;

// Which half of this shader the pipeline runs (vk_pass_skinned bakes it): 1 = the world
// (NPCs, kinematics props), 2 = the first-person HUD (hands/weapon). The two share almost
// nothing -- the HUD has no world position, so no shadow map, AO, lamps, IBL or fog -- and
// a pipeline carrying both paid the registers of both. 0 (unspecialized) = decide per draw
// by pc.hudMode, the shader as it was.
layout(constant_id = 9) const int SPEC_SKIN_PATH = 0;

// Per-frame environment lighting (CEnvDescriptorMixer, filled in Pass_Skinned)
// now comes from light_ubo.glsl. sun_dir.xyz is X-Ray's direction the light
// TRAVELS (points downward, .y<0); toward the sun for N·L is therefore -sun_dir.
//
// This file used to hand-mirror that UBO: 50 fields, 24 of them `_pad_*` whose
// only job was to hold the offsets of the ~15 fields skinned actually reads. It
// was in sync — but nothing enforced that. std140 offsets are positional, so a
// field inserted anywhere in the middle of the real UBO silently shifts every
// later field here, with no compile error and no validation warning: the shader
// just reads a neighbouring vec4. One shared declaration cannot drift.

// GTAO visibility for SKINNED receivers. Deliberately NOT env_common.glsl's
// gtaoVis(): NPCs use HALF the strength exponent. AO normals come from half-res
// depth derivatives, which are noisy on small curvy skinned geometry (limbs,
// folds) - full strength reads as dark "dirt" speckle on characters. They still
// CAST full-strength AO onto the world.
float gtaoVisSkinned()
{
    float ao = textureLod(uAO, gl_FragCoord.xy * L.ao_params.xy, 0.0).r;
    return pow(clamp(ao, 0.0, 1.0), L.ao_params.z * (propKind != 0 ? 0.60 : 0.5));
}


// spotTileOf/pointCubeOf (light_ubo.glsl), spotShadowF/pointShadowF/cascTap/
// cascSample/sunShadow (shadow_common.glsl) and shadeDynLight/dynLights
// (light_shade.glsl) used to be copied in here, because those headers name the
// env descriptor set and skinned binds it at 2. ENV_SET settles that — and the
// copies had ALREADY drifted from the originals: see the header comment above.

#include "surface_wear.glsl"
#include "surface_layers.glsl"
#include "flame_pulse.glsl"
#include "wet_common.glsl"        // vNoise

// Rain on what moves. x: how soaked, more on top than underneath. y: where water stands on it,
// as drops and runs. One smooth film over everything looked like lacquer.
vec2 rainOn(vec3 at, vec3 n, vec2 uv)
{
    float wet = clamp(L.rain_params.y, 0.0, 1.0);
    if (wet < 0.005) return vec2(0.0);
    wet *= rainVis(at);
    float top = smoothstep(-0.3, 0.8, n.y);
    float drops = 0.55 * vNoise(mat2(0.796,0.605,-0.605,0.796) * uv * 61.0)
                + 0.45 * vNoise(mat2(-0.351,0.936,-0.936,-0.351) * uv * 173.0 + 3.7);
    // Smaller than a pixel they would only sparkle.
    float near = 1.0 - smoothstep(0.25, 0.8, max(length(dFdx(uv)), length(dFdy(uv))) * 173.0);
    return vec2(wet * mix(0.45, 1.0, top), wet * mix(0.12, smoothstep(0.56, 0.84, drops + 0.12 * (top - 0.5)), near));
}

void main()
{
    bool hud = (SPEC_SKIN_PATH == 2) || (SPEC_SKIN_PATH == 0 && pc.hudMode > 0.5);
    vec2 uv = v_uv - vec2(pc.originU,pc.originV);
    int profile = int(pc.profile);
    if (pc.surfaceKind == 1u) {
        // Optional material decal bounds on a repeating base texture.
        if (pc.projection.x == 0. || all(lessThan(abs(uv),pc.projection.xy)))
            propKind = profile;
        else
            uv = v_uv;
    }
    bool glazed = propKind == 14;
    if (glazed) propKind = 5;
    bool relief = pc.surfaceKind == 3u;
    bool layered = relief && profile>=9 && profile<=13;
    int tile = layered ? (profile==13 ? 3 : (profile==12 ? 2 : 1)) : profile;
    bool weathered = pc.surfaceKind >= 2u;
    vec3 localP = v_hudGI.xyz;
    if (weathered) {
        propKind = tile<=3 ? tile : 0;
        if(relief) {
            float depth = tile==1 ? .0038 : .0017;
            if(layered && profile==11) depth = uv.y>.76 ? .0016 : .00085;
            uv = surfaceRelief(uv,v_wpos,normalize(v_nrm),depth);
        }
    }
    vec4 base = texture(uTexDiffuse, uv, L.spot_flash.z);   // DLSS mip bias (0 native)
    // Report before discard so derivatives are valid even on alpha cutouts.
    uint slotPlusOne = pc.skinMode >> 8;
    if (slotPlusOne != 0u)
        txfbReport(slotPlusOne - 1u, textureQueryLod(uTexDiffuse, uv).y + L.spot_flash.z);
    // Alpha UNBIASED — biased alpha mips shrink the cutout coverage (straps/hair
    // edges pixelate under DLSS upscaling; same physics as the tree-crown holes).
    if (L.spot_flash.z != 0.0) base.a = texture(uTexDiffuse, uv).a;

    // Collimator/red-dot sight marks (R4 hud_reddotsight: additive, unlit):
    // output the texture as-is — the additive pipeline ADDS it over the sight
    // glass; lighting/fog/alpha-test don't apply. ×2 keeps the mark vivid
    // through the HDR exposure+tonemap.
    if ((pc.skinMode & 16u) != 0u) {
        // Angle fade for light-beam planes (weapon torches, lamp selflight) — an
        // edge-on plane vanishes instead of showing as a hard line; collimator
        // marks are face-on when aiming, so they keep full brightness. The HUD's
        // v_wpos is camera-relative → the view vector is just -v_wpos there.
        vec3  Vv   = (hud && dot(v_wpos, v_wpos) < 9.0)
                   ? -normalize(v_wpos)
                   : normalize(L.eye_pos.xyz - v_wpos);
        float face = abs(dot(normalize(v_nrm), Vv));
        float w    = face * face;
        if (pc.projection.w == -1.0) {
            // Bound lamp: projected radiance, not a grazing billboard.
            vec3 bulb = max(base.r, max(base.g, base.b)) * pc.projection.rgb;
            // Compress chroma above diffuse white at constant luminance.
            // Bounded channel differences let a hot core roll to white together.
            float Y = dot(bulb, vec3(0.2126, 0.7152, 0.0722));
            o_color = vec4(mix(vec3(Y), bulb, 1.0 / max(1.0, Y)), base.a);
            return;
        }
        o_color = vec4(base.rgb * 2.0 * w, base.a * w);
        return;
    }

    // GLASS pane (skinMode bit 32 — kinematics furniture/door panes, blended
    // pipeline): keep the lit shading but skip the cutout test (semi-transparent
    // glass texels would all be discarded) and cap the blend alpha at the end.
    bool isGlass = (pc.skinMode & 32u) != 0u;
    if (propKind == 6 && !isGlass) {
        // Tinted bottle. The old window texture stores grime in alpha.
        base.rgb = mix(vec3(0.028, 0.048, 0.021), base.rgb * vec3(0.41, 0.51, 0.23), 0.52);
        base.a = 1.0;
    }
    // Glass needs the surface's derivatives, so take them before anything is discarded.
    GlassSurface glass;
    bool glassHidden = false;
    if (isGlass) {
        glassSurface = true;
        glass.P    = hud ? L.eye_pos.xyz + v_wpos : v_wpos;
        glass.I    = normalize(glass.P - L.eye_pos.xyz);
        glass.Ix   = dFdx(glass.I);
        glass.Iy   = dFdy(glass.I);
        glass.curv = glassCurvature(normalize(v_nrm), v_wpos);
        glass.px   = max(length(dFdx(v_wpos)), length(dFdy(v_wpos)));
        // A vessel is drawn from its front only: the far wall is part of the same trip through it.
        glassHidden = glass.curv > 4.0 && dot(v_nrm, glass.I) > 0.0;
        if (glassQuadAll(glassHidden)) discard;
    }
    vec4 surfaceTexel = base;
    float wear = 0.0;
    if (weathered) {
        if (relief) base.a=1.0;
        if (tile==5) {
            base=vec4(.82,.74,.59,1);
        } else if(!layered) {
            wear=surfaceWear(localP,normalize(v_nrm),base.rgb);
        }
    }
    if (!isGlass && base.a < 0.25)   // alpha-tested skinned parts (straps, hair, foliage)
        discard;

    // r_skin_flat_probe (SPEC_SKIN_PATH 3, 10-09 A/B): texture x const, the same alpha test -- what the NPC colour
    // pass costs without its per-pixel lighting. A specialization, so the rest compiles out of this pipeline.
    if (SPEC_SKIN_PATH == 3) {
        o_color = vec4(base.rgb * 0.5, 1.0);
        return;
    }

    // r_ssao_debug 1: NPCs draw the APPLIED factor — half strength, as they shade (never the HUD hands).
    if (SPEC_DEBUG && L.ao_params.w > 0.5 && !hud) {
        o_color = vec4(vec3(gtaoVisSkinned()), 1.0);
        return;
    }

    vec3  N     = normalize(v_nrm);
    float skinScatter = 0.;
    vec3 materialF0 = vec3(propF0);
    if (layered) {
        SurfaceLayer mat = surfaceStack(profile,localP,N,uv,surfaceTexel);
        if(dot(N,mat.normal)>.35) N=mat.normal;
        propRoughness = mat.rough;
        materialF0 = mix(vec3(mat.reflectance),mat.colour,mat.metal);
        propF0 = dot(materialF0,vec3(.2126,.7152,.0722));
        // When specular is disabled keep the source colour on metal.
        base.rgb = mat.colour*(IBL_FRAME ? 1.-mat.metal : 1.);
    } else if (isGlass) {
        propRoughness = 0.06;
        propF0 = 0.04;
    } else if (propKind == 6 || propKind == 8) {
        // Keep the paper band matte, including its printed edges.
        float label = propKind == 8 ? smoothstep(0.645, 0.675, uv.y) * (1.0 - smoothstep(0.81, 0.83, uv.y)) : 0.0;
        propRoughness = mix(0.21, 0.68, label);
        propF0 = mix(0.055, 0.025, label);
    } else if (propKind == 7) {
        propRoughness = 1.0;
        propF0 = 0.0;
    } else if (propKind == 0 && (pc.skinMode & 64u) != 0u) {
        // People: skin, cloth and leather, on NPCs and on the first-person arms.
        // Dry, none of it shows a highlight. The bump map's gloss channel does not
        // tell them apart, so it is not asked. Do not tint the diffuse.
        if ((pc.skinMode & 128u) != 0u) {
            float gloss;
            vec3 mapped = bumpNormal(N, v_wpos, uv, 0.62, gloss);
            if (dot(N, mapped) > 0.35) N = mapped;
        }
        propRoughness = 0.90;
        propF0 = 0.022;
        // Private Wolf atlases. R stores response after dirt and abrasion.
        if ((pc.skinMode & 128u) != 0u && uv.x >= 32. && uv.x < 49.1) {
            float g = texture(uTexBumpN,uv).r;
            bool head = uv.x >= 40. && uv.x < 42.;
            skinScatter = head ? smoothstep(.02,.12,base.r-base.b) : 0.;
            propRoughness = clamp(.96-.78*g,.25,.96);
            propF0 = mix(.022,.19,smoothstep(.66,.96,g));
            if (uv.x < 38.) {
                vec3 f = cross(dFdx(v_wpos),dFdy(v_wpos));
                f /= max(length(f),1e-10);
                N = normalize(N + .55*sign(dot(f,N))*f);
            }
        }
        // Rain: they darken and gain a water sheen where the rain can reach them.
        // Cloth drinks the water: it goes dark and stays matt, only what stands on it shines.
        vec2 rain = rainOn(hud ? L.eye_pos.xyz : v_wpos, N, uv);
        base.rgb *= 1.0 - max(L.rain_params.z, 0.0) * rain.x;
        propRoughness = mix(propRoughness, min(propRoughness, 0.82), rain.x);
        propRoughness = mix(propRoughness, min(propRoughness, 0.64), rain.y);
    } else if (propKind == 0 && (pc.skinMode & 128u) == 0u) {
        // Everything else that moves: the bolt, weapons and detectors in the hands or on an
        // NPC, doors, vehicles. Their gloss maps say what shines and what does not, read by
        // the same rule as the walls (worldRoughness). One roughness for all made worn steel look oiled.
        float gloss;
        vec3 mapped = bumpNormal(N, v_wpos, uv, L.bump_params.x, gloss);
        if (dot(N, mapped) > 0.35) N = mapped;
        propRoughness = worldRoughness(gloss, L.bump_params.z);
        propSpec = worldReflectance(gloss, L.bump_params.z);
        materialF0 = vec3(propF0);
        if (pc.surfaceKind == 0u && pc.profile != 0u)
            surfaceMirror(pc.profile, base.rgb, gloss, textureLod(uTexBumpN, uv, 20.0).x,
                          base.rgb, propRoughness, materialF0, propSpec);
        float wet = L.rain_params.y;
        // Water shines on anything, where there is water: drops and runs, thin between them.
        vec2 rain = rainOn(hud ? L.eye_pos.xyz : v_wpos, N, uv);
        float film = max(rain.y, 0.2 * rain.x);
        propRoughness = mix(propRoughness, min(propRoughness, 0.30), film);
        propSpec = mix(propSpec, 1.0, film);
    } else if (propKind != 0) {
        float gloss;
        vec3 mapped = bumpNormal(N, v_wpos, uv, weathered ? (propKind == 2 ? 0.83 : 0.72) : (propKind == 2 ? 0.64 : 0.45), gloss);
        if (!any(isnan(mapped)) && dot(N, mapped) > 0.35) N = mapped;
        float patina = 1.0 - smoothstep(0.07, 0.34, dot(base.rgb, vec3(0.30, 0.58, 0.12)));
        if (propKind == 1) propRoughness = 0.74 - 0.25 * gloss;
        if (propKind == 2) { propRoughness = 0.91 - 0.12 * gloss; propF0 = 0.025; }
        if (propKind == 3) { propRoughness = 0.44 + 0.22 * patina - 0.14 * gloss; propF0 = mix(0.22, 0.055, patina); }
        if (propKind == 4) propRoughness = 0.40 + 0.26 * patina - 0.09 * gloss;
        if (propKind == 5) propRoughness = 0.34 + 0.13 * patina - 0.08 * gloss;
        if (glazed) {
            materialF0 = vec3(propF0);
            surfaceMirror(SURFACE_GLAZE, base.rgb, gloss, textureLod(uTexBumpN, uv, 20.0).x,
                          base.rgb, propRoughness, materialF0, propSpec);
        }
    }
    if (!layered && mirrorAmount <= 0.0) materialF0 = vec3(propF0);
    if (weathered) propRoughness = mix(propRoughness,0.94,wear);
    vec3  toSun = normalize(-L.sun_dir.xyz);          // direction toward the sun
    float ndl   = max(dot(N, toSun), 0.0);            // directional (sun) term
    // mView_hud has world axes and zero eye translation. A HUD pixel
    // has no corresponding depth, AO, gather or VSM mask sample.
    vec3 wp = hud ? L.eye_pos.xyz + v_wpos : v_wpos;
    float sunGain = 1.0;
    if (hud && ndl > 0.0) {
        ndl *= (L.shadow_params.w > 0.5) ? vsmSunShadowGrassDirect(wp, 0.0) :
               (pc.hudMode > 1.5) ? v_hudSun :
               (L.puddle_geo.w > 0.5) ? L.puddle_geo.w - 1.0 : sunShadow(wp);
    }
    if (ndl > 0.0 && !hud) {
        // VSM screen-space mask (r_vsm) vs cascade. NOTE: the VSM atlas has no skinned
        // casters yet → NPC self-shadow returns with that work; static-cast shadows
        // (building on NPC) are correct now and match the VSM-shadowed world.
        float sunSh = (L.puddle_geo.w > 0.5) ? pc.hemi      // no shadow maps: the object's own sky visibility stands in
                    : (L.shadow_params.w > 0.5) ? vsmSunShadow(gl_FragCoord.xy * L.ao_params.xy)
                                                : sunShadow(v_wpos + N * 0.05);
        if (L.sun_color.w == 0.0 && L.puddle_geo.w < 0.5)
            sunGain = windowSunGain(v_wpos, L.rain_vp, pc.hemi, sunSh, L.sun_color.rgb);
        ndl *= sunSh;
    }

    // Full env sun colour - the world shaders use it untinted (dynamic R4-style
    // N-L sun), so NPCs must match or they read "standing in the dark" next to
    // a warm-lit wall. (The old 60%-desaturate hack predates env-lit statics.)
    // sun_color/ambient arrive final from vk_env_light - same values as the world shaders.
    vec3 sun = L.sun_color.rgb;

    vec3 light = sun * (ndl * sunGain);
    // Warm diffuse wrap under the existing sun visibility, not a screen blur.
    if (skinScatter > 0. && ndl > 0.) {
        float cosine = max(dot(N,toSun),.001);
        light += sun * (sunGain*ndl/cosine) * skinScatter * vec3(.17,.065,.03)*(1.-cosine);
    }
    vec3 lampLight = vec3(0.0);
    vec3 room = vec3(0.0);
    float skySeen = 1.0;
    {
        vec3 bent = hud ? N : gtaoBentN(N);
        float visibility = hud ? 1.0 : gtaoVisSkinned();
        vec3 ao = coloredAO(visibility, base.rgb);
        vec3 detail = hud ? vec3(1.0) : ssilBoost();
        vec3 sky = skyAmbient(bent) * (L.sky_params.y * 0.7 * pc.hemi);
        vec3 indirect = sky * (ao * detail);
        float flatK = 1.0;
        // The screen gather belongs to the opaque prepass surface. Glass
        // and view-relative HUD geometry cannot use that receiver.
        if (hud && !isGlass && L.ddgi_params.x > 0.0) {
            indirect = ddgiBlendField(sky, v_hudGI.rgb, pc.hemi, v_hudGI.w);
            flatK -= L.ddgi_params.w * (v_hudGI.w / L.ddgi_params.x);
        } else if (!isGlass && L.ddgi_params.x > 0.0) {
            vec3 unused;
            indirect = ddgiSurfaceAmbient(sky, v_wpos, N, normalize(v_nrm), bent, pc.hemi,
                                          visibility, ao, detail, flatK, unused);
        }
        // pc.hemi is one number for the whole model. The field knows the walls and trees around it:
        // the model mirrors no more of the sky than lights it.
        const vec3 kLum = vec3(0.2126, 0.7152, 0.0722);
        skySeen = min(1.0, dot(indirect, kLum) / max(dot(hud ? sky : sky * (ao * detail), kLum), 1e-5));
        vec3 fill = L.ambient.rgb * (ao * detail) * flatK + indirect;
        light += fill;
        room = fill;
        lampReceiver = hud ? LAMP_EYE : isGlass ? LAMP_TILE : LAMP_PIXEL;
        lampFace = normalize(v_nrm);
        vec3 lamps = dynLights(wp, N);
        // Limit the half-resolution AO footprint on direct diffuse light.
        // Lamp reflections already use shadow visibility in shadeDynLight.
        float contact = propKind == 0 ? 1.0 : mix(0.85, 1.0, visibility);
        light += lamps * contact;
        lampLight = lamps;
    }

    vec3 col = base.rgb * light;
    float outA = 1.0;

    vec3  specIBL = vec3(0.0);
    float specE   = 0.0;
    if (IBL_FRAME) {
        vec3 Vview = normalize(L.eye_pos.xyz - wp);
        float skyAccess = pc.hemi * skySeen;
        if (hud || (propKind == 0 && !isGlass)) {
            // The sky cubemap also covers the lower hemisphere. A reflection
            // below the horizon sees the ground instead. Use the GGX slope
            // to soften this transition.
            vec3  R = reflect(-Vview, N);
            float slope = propRoughness * propRoughness;
            skyAccess *= smoothstep(-slope, slope, R.y);
            // In the world the same direction must also be inside the open cone
            // of the screen AO. The HUD has no AO of its own: it is the wall's.
            if (!hud) {
                float edge = 1.0 - gtaoVisRaw();
                skyAccess *= smoothstep(edge - 0.15, edge + 0.15, dot(gtaoBentN(N), R));
            }
        }
        specIBL  = iblSpecular(N, Vview, propRoughness, materialF0) * skyAccess;
        specIBL += sun * sunSpec(N, Vview, normalize(-L.sun_dir.xyz), propRoughness, materialF0) * max(ndl, 0.0);
        specE    = iblSpecWeight(N, Vview, propRoughness, materialF0) * skyAccess;
        specIBL *= propSpec;
        specE   *= propSpec;
    }
    if (mirrorAmount > 0.0) {
        vec3 Vm = normalize(L.eye_pos.xyz - wp);
        vec3 Rm = reflect(-Vm, N);
        float open = pc.hemi * smoothstep(-0.1, 0.1, Rm.y);
        if (!hud) {
            float edge = 1.0 - gtaoVisRaw();
            open *= smoothstep(edge - 0.15, edge + 0.15, dot(gtaoBentN(N), Rm));
        }
        surfaceReflect(N, Vm, surfaceRoom(wp, N, normalize(v_nrm), Rm, Vm, room, hud), room, open,
                       sun * (ndl / max(dot(N, toSun), 1e-3)), propHighlights, specIBL, specE);
        propHighlights = vec3(0.0);   // already in specIBL
    }
    // Energy: what the gear mirrors away it does not also transmit. NPCs keep their
    // sky glint — it just stops being free light added on top of full diffuse.
    col = col * (1.0 - specE) + specIBL + propHighlights;

    // GLASS pane (kinematics furniture/doors/vehicle windows, NPC glasses) —
    // R4 model_env_lq.ps: colour = light × lerp(ENV REFLECTION, texture, a),
    // blend alpha = the texture's own alpha. Clean glass ≈ invisible + sheen.
    // (Lit-blend lightplanes leaves are never drawn — Pass_LightCones replaces
    // them with real volumetric beams; DrawSkinnedList skips the draw.)
    if (!isGlass && (propKind == 6 || propKind == 8)) {
        // A dim reflection on the sheltered, opaque bottle surfaces.
        vec3 V = normalize(L.eye_pos.xyz - v_wpos);
        vec3 R = reflect(-V, N);
        float fresnel = pow(1.0 - clamp(dot(V, N), 0.0, 1.0), 4.0);
        vec3 envRef = glassEnv(R, propRoughness, pc.hemi, glassLight(v_wpos, N, V, R, pc.hemi));
        float coat = 1.0 - smoothstep(0.24, 0.62, propRoughness);
        col += coat * (0.055 + 0.62 * fresnel) * (envRef * 0.28 + 0.13 * light);
    }
    if (propKind == 7) {
        // The stock particle emitter is bound to the stock oil_lamp path.
        // UV height on the HD flame runs from the wick to the tip.
        float phase = L.sky_params.w;
        float flicker = flamePulse(phase);
        float core = (1.0 - smoothstep(0.20, 0.83, uv.y)) * clamp(dot(N, normalize(L.eye_pos.xyz - v_wpos)), 0.0, 1.0);
        col = mix(vec3(2.4, 0.49, 0.045), vec3(6.0, 3.7, 1.1), core) * flicker;
    }
    if (isGlass) {
        // Same glass as the windows: shaders/glass.glsl.
        glass.N = N;
        glass.G = v_hudGI.xyz;          // bind pose: the dirt stays on a moving bottle or door
        glass.skyAccess = pc.hemi;
        glass.texel  = base;
        glass.mask   = glassMask(textureLod(uTexDiffuse, uv, 20.0).a);
        glass.frame  = 0.0;             // no painted windows among the models
        glass.tinted = propKind == 6;
        glass.plain  = hud || (pc.skinMode & 64u) != 0u;
        glass.bend   = !hud;
        vec4 g = glassShade(glass, lampLight, propHighlights);
        if (glassHidden) discard;
        col  = g.rgb;
        outA = g.a;
    }

    // Distance fog (R4) - see world_lmap.frag. NEVER on the HUD: its v_wpos is
    // view-relative, not a world position, so the distance would be garbage.
    float fog = 0.0;
    if (!hud) {
        fog = clamp(length(v_wpos - L.eye_pos.xyz) * L.fog_params.w + L.fog_params.x, 0.0, 1.0);
        if (fog > 0.0) col = mix(col, nxFogColor(v_wpos, fog), fog);   // 10-10 r_fog_sky: into the sky behind
        if (isGlass) outA *= (1.0 - fog) * (1.0 - fog);   // R4: alpha fades with fog²
    }
    if (!isGlass) surfaceAskRay(N, L.eye_pos.xyz - wp, hud, 1.0 - fog);

    // ---- RR GUIDE G-BUFFER ------------------------------------------------
    // ⭐This is the class that matters INDOORS. It is not only NPCs: every
    // kinematics prop — doors, lamps, wires, handles, screens, furniture — renders
    // through this shader, and a room is made of them. While they wrote no guides
    // they read to RR as "flat grey material with no surface", which is exactly the
    // signal that makes a denoiser produce blotches.
    // ⚠GLASS excluded: it is blended over what is behind it, so the guide must keep
    // describing the opaque surface underneath (same rule as world_frag_body).
    // Use the same roughness and F0 for reconstruction and lighting.
    // ⚠HUD (hands/weapon): its bones are view-attached, so N swings with the camera
    // — but it swings the way a held weapon really does, and v_wpos is documented as
    // WORLD-ORIENTED (camera-relative by translation only). So the vector is in the
    // buffer's space, and writing it beats leaving the centre of every frame blank.
    if (SPEC_RRGUIDE && !isGlass) {
        vec3 Vg = (hud && dot(v_wpos, v_wpos) < 9.0)
                ? -normalize(v_wpos)
                : normalize(L.eye_pos.xyz - v_wpos);
        rrWriteGuides(N, propRoughness, base.rgb, materialF0 * propSpec, Vg);
    }

    if (SPEC_DEBUG && L.ibl_params.w > 0.5) { o_color = vec4(specIBL, 1.0); return; }   // r_ibl_debug
    o_color = vec4(col, outA);
}
