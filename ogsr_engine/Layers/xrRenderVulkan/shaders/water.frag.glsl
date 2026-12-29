#version 460
#ifdef RT_REFLECTIONS
#extension GL_EXT_ray_query : require
#ifndef RT_SCALAR
#extension GL_KHR_shader_subgroup_quad : require
#extension GL_KHR_shader_subgroup_ballot : require
#endif
#define WATER_RT_SURFACE
#extension GL_EXT_nonuniform_qualifier : require
#endif
#extension GL_GOOGLE_include_directive : require
// xrRenderVulkan — WATER surface, fragment stage.
//
// A blended surface layer, NOT an opaque one. The bottom is already in the
// colour target when this runs (water is drawn after the whole opaque world +
// sky, writes no depth, and is excluded from the depth prepass), so the "see
// through the water" half of the picture costs nothing: it is the destination
// side of the blend. That is why there is no scene-colour copy here.
//
// Composite, with PREMULTIPLIED alpha (src = ONE, dst = ONE_MINUS_SRC_ALPHA):
//
//   out.rgb = F·reflection + (1-F)·(1-T)·scatter + sun glitter
//   out.a   = 1 - T·(1-F)
//
// where F is the Fresnel reflectance of the surface and T = exp(-k·thickness)
// the Beer-Lambert transmittance of the water column the view ray crosses. The
// three energy terms sum to one: F reflected, (1-F)(1-T) scattered back out of
// the body, (1-F)T transmitted from the bottom — which is exactly what the
// blend leaves of the destination.
//
// Waves are an ANALYTIC slope field (no normal map): stock content ships no
// water normal texture, and an analytic sum gives exact derivatives, which is
// what the sun glitter needs in order to spread into a path instead of
// sparkling into per-pixel noise.
//
// WATER_LEAN — the Switch twin (water_lean.frag.spv, picked by r_wtr_lean). Same
// surface model, minus everything that needs a pass of its own or a pile of taps:
// no spectral field, no ripple sim, no local fetch map, no shelter query (13
// rain-map taps), no refraction copy / caustics, no shore break or grid hand-over.
// Six swell octaves instead of nine, and the sun shadow comes from the R1
// receivers' one-gather-per-cascade lookup at the SURFACE (the half-res sun mask
// would describe the bottom: water is not in the prepass).
#ifdef WATER_LEAN
#define WATER_NO_FFT
#define WATER_NO_RIPPLE
#define WATER_SWELL_OCT 3     // 12-10: 6 -> 3 (Switch probe: the wave stage was 1.55 ms with the pond half the screen)
#define WATER_GUST_ONE        // one noise for the gust patches, not two
#define WATER_NO_MICRO        // the capillary ripple: 0.012 of slope, nothing on screen
#endif
#include "light_ubo.glsl"
#ifdef RT_REFLECTIONS
#include "rt_reflections.glsl"
#elif !defined(WATER_LEAN)
#include "reflection_screen.glsl"
#endif
#include "wet_common.glsl"      // rainRipples (drop-impact rings — reused verbatim)
#include "vsm_sample.glsl"      // vsmSunShadow (screen-space VSM mask)
#include "shadow_common.glsl"   // sunShadow / cascTap (cascade fallback)
#include "env_common.glsl"      // rainVis + skyAmbient (via sky_ambient.glsl)
#ifdef WATER_LEAN
#define NX_SUNMASK_READ        // the half-res sun mask reader (nxSunMaskShadow)
#include "nx_sun_shadow.glsl"   // nxSunShadowCov: cascade 0 / 1 / far, one gather each
#endif

// Scene depth of whatever is BEHIND the water — the bottom. The pass binds NO
// depth attachment at all (same shape as the light-cone pass): the depth image
// is a plain sampled texture here, and the LEQUAL test is done by hand below.
// That sidesteps the "sample the attachment you are testing against" feedback
// loop entirely; water writes no depth, so the hardware test bought nothing but
// early-Z on a few big quads.
layout(set = 0, binding = 0) uniform sampler2D uSceneDepth;

// Half-resolution copy of the HDR scene taken just before this pass — the
// bottom, as a texture we can sample at a bent UV. Half res on purpose: murky
// water refracts through centimetres of moving surface, so the extra sharpness
// would be thrown away by the very distortion it is sampled through, and the
// full-res copy costs 4x the bandwidth and VRAM for it.
layout(set = 0, binding = 3) uniform sampler2D uRefract;

// Pool mask of the ripple sim (surface height per texel, very negative = dry).
// Grid coverage for reflection scheduling and r_wtr_debug 7: "does the sim think this puddle is its own body of
// water?" is not answerable by staring at ripples, and guessing it cost two
// wrong fixes.
layout(set = 0, binding = 4) uniform sampler2D uPoolMask;

// The push block is shared with the vertex/TESE stages. This stage ignores the
// matrix but needs `basin`: the UBO is per-frame and therefore per-WORLD, and
// the whole point of the fetch work is that a flooded cellar and an open pond
// are not the same body of water. Per-surface data has nowhere else to go.
layout(push_constant) uniform PC {
    mat4 mvp;
    vec4 basin;   // x = span of this water body in metres (0 = open water)
} pc;
//
// The wave field, the tuning UBO and the ripple-sim sampler all live in
// water_common.glsl — SHARED with the tessellation evaluation stage, which
// displaces geometry by the very same function this stage shades with. Two
// copies of a wave function is two waves.
#include "water_common.glsl"
#include "water_shore.glsl"   // the break: phased by DEPTH, so it arrives at the beach

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vUV;
layout(location = 0) out vec4 outColor;
void main()
{
    // ---- manual depth test (the pass binds no depth attachment) -----------
    // D3D-style [0,1] depth, larger = farther: this fragment is hidden whenever
    // the opaque scene in front of it is NEARER. The epsilon keeps water that is
    // exactly coplanar with its own bottom (a puddle modelled ON the ground)
    // from stippling itself away.
    vec2  suv0 = gl_FragCoord.xy * L.ao_params.xy;
    float zScn = textureLod(uSceneDepth, suv0, 0.0).r;
    if (gl_FragCoord.z > zScn + 1e-6) discard;
#ifndef WATER_LEAN
    // The near grid keeps a quad whole when any corner of it is wet, so half a metre of it
    // hangs over dry ground around a small pool. Water ends where the level's own sheet ends.
    // The height is stored for the whole sheet, also where the bank covers it.
    if (pc.basin.y > 0.5 && textureLod(uPoolMask, (vWorldPos.xz - W.p6.yz) / W.p6.w, 0.0).r < -9000.0
        && textureLod(uWaterSurf, (vWorldPos.xz - W.p6.yz) / W.p6.w, 0.0).b < -9000.0) discard;
#endif

    // ---- geometry ---------------------------------------------------------
    vec3  toEye = L.eye_pos.xyz - vWorldPos;
    float dist  = length(toEye);
    vec3  V     = toEye / max(dist, 1e-4);
    vec3  Ng    = normalize(vNormal);
    if (dot(Ng, V) < 0.0) Ng = -Ng;      // X-Ray winding is uncorrelated with normals
#ifdef WATER_LEAN
    // STAGE PROBES (12-10-2026, Switch: the lean surface was 7.3 ms of GPU with the water across the screen). The ids
    // the PC twin uses for its sim/FFT views are free here: r_wtr_debug 7 = stop after the depth test, 8 = after the
    // wave normal, 9 = after the sun/reflection/body -- the A/B of 7/8/9/0 is the cost of each stage.
    const int dbgL = int(W.p3.w + 0.5);
    if (dbgL == 7) { outColor = vec4(Ng * 0.02 + 0.03, 0.5); return; }
    const vec3 skyUp = skyAmbient(vec3(0.0, 1.0, 0.0));   // once a pixel: the zenith of the reflection and the body light share it
#endif

#ifndef WATER_LEAN
    // The near grid resolves against the opaque snapshot and replaces this
    // sheet in its interior. Keep a cheap *visible* fallback for uncovered
    // samples. Never discard by tile bounds alone (missing ground on Cordon).
    if (pc.basin.w > 0.5 && W.p9.w > 0.0 && W.p6.w > 0.0 && W.p3.w < 0.5) {
        vec2 tile = (vWorldPos.xz-W.p6.yz)/W.p6.w;
        if (all(lessThan(abs(tile-0.5),vec2(0.37)))) {
            float level = textureLod(uPoolMask,tile,0.0).r;
            if (abs(level-vWorldPos.y) <= 0.4) {
                float sceneZ = L.cam_rightT.w / (zScn-L.cam_dir.w);
                float waterZ = L.cam_rightT.w / (gl_FragCoord.z-L.cam_dir.w);
                float path = max(sceneZ-waterZ,0.0)*dist/max(waterZ,0.001);
                float f = 0.02037 + 0.97963*pow(1.0-abs(V.y),5.0);
                vec3 env = skyAmbient(vec3(0,1,0));
                vec3 sky = L.ibl_params.x > 0.004
                    ? textureLod(uSkySpec,vec3(-V.x,abs(V.y),-V.z),W.p3.y*L.ibl_params.z).rgb : env;
                float opacity = 1.0-exp(-W.p1.z*path);
                float shore = smoothstep(0.0,max(W.p4.x,0.001),path*abs(V.y));
                float fog = clamp(dist*L.fog_params.w+L.fog_params.x,0.0,1.0);
                vec3 rgb = mix(W.p2.rgb*env*opacity,sky*W.p2.w,f);
                outColor = vec4(rgb,mix(opacity,1.0,f))*shore*(1.0-fog);
                return;
            }
        }
    }
#endif

    // ---- waves ------------------------------------------------------------
    // ONE field for geometry and shading: waterField is what the TESE displaced
    // this vertex by, evaluated here per pixel. Swell (wind-driven, domain-
    // warped octaves) + the interactive ripple sim + capillary micro-ripple.
    // Two things the wave field used to know nothing about, and between them the
    // whole "why is the flooded cellar simulating surf" complaint:
    //   FETCH   — the span of this pool. A 28-metre swell cannot exist in a room
    //             five metres across; only the centimetre ripple can.
    //   SHELTER — whether there is sky overhead at all. Wind waves need wind.
    // ⚠ pc.basin.x is the span of the MESH, and level water is one mesh: the same
    // number reached the river and the two-metre circle inside a well in the same
    // visual. waterLocalFetch measures this texel's own body out of the pool mask
    // and can only make it smaller — open water keeps pc.basin.x untouched.
#ifdef WATER_LEAN
    float fetch   = pc.basin.x;    // no sim tile, so no local fetch map: the mesh's own span
    float shelter = 1.0;
#else
    float fetch   = waterLocalFetch(vWorldPos.xz, pc.basin.x);
    float shelter = waterShelter(uRainMap, vWorldPos);
#endif
    // What is left of the LONG swell here — the waves that run up a shore, bare
    // the bottom and break into foam. Drives the swash and the foam band below.
    float energy  = waterSwellEnergy(fetch) * shelter;
    vec4 spectrum;
    vec4 field = waterField(vWorldPos.xz, dist, fetch, shelter, spectrum);
    vec2  dh      = field.yz;
    float lod   = clamp(1.0 - dist / max(W.p3.x, 1.0), 0.0, 1.0) * 0.85 + 0.15;

    // Rain rings — the same Lagarde-style drop layers the puddles use, so a
    // downpour stipples ponds and puddles with ONE look. rainVis gates by the
    // rain occlusion map: water under a roof stays smooth.
    float rain = W.p1.w;
#ifndef WATER_LEAN
    float vis = 0.0;
#endif
    if (rain > 0.01) {
#ifdef WATER_LEAN
        float vis = rainVis(vWorldPos);
#else
        vis = rainVis(vWorldPos);
#endif
        dh += rainRipples(vWorldPos.xz, W.p0.x) * (rain * vis * 0.9 * lod);
    }

#ifndef WATER_LEAN
    // Contact ripples follow nearby opaque stems/rocks. Limit to the water
    // plane so foreground silhouettes and distant banks cannot generate waves.
    float wind = clamp(L.counts.w, 0.0, 1.0);
    dh += windSlope(vWorldPos.xz,W.p0.x,dist)*shelter;
    bool contact = dist < 17.0 && shelter > 0.15;
#ifdef RT_REFLECTIONS
    contact = contact && reflectionTier() >= 3;
#endif
    if (contact) {
        vec2 stepUV = L.ao_params.xy * clamp(35.0/max(dist,1.0),2.0,9.0);
        float plane = L.cam_rightT.w / (gl_FragCoord.z - L.cam_dir.w);
        vec2 grad = vec2(0.0);
        for (int j=0; j<4; ++j) {
            vec2 axis = j<2 ? vec2(1,0) : vec2(0,1);
            if ((j&1)==1) axis = -axis;
            float z = textureLod(uSceneDepth, suv0 + axis*stepUV, 0.0).r;
            float dz = abs(L.cam_rightT.w / (z - L.cam_dir.w) - plane);
            grad += axis * (1.0-smoothstep(0.035,0.22,dz));
        }
        vec2 worldDir = L.cam_rightT.xz*grad.x - L.cam_topT.xz*grad.y;
        float phase = dot(vWorldPos.xz,vec2(27.0,19.0)) - W.p0.x*(3.0+wind*4.0);
        dh += worldDir*sin(phase)*(0.008+0.018*wind)*shelter*(1.0-smoothstep(8.0,17.0,dist));
    }
    if (rain>0.01 && dist<16.0)
        dh += rippleLayer(vWorldPos.xz*2.7+3.4,W.p0.x*1.9)*rain*vis*shelter*0.055*(1.0-smoothstep(6.0,16.0,dist));
#endif
    // Slope -> normal. Water bodies are horizontal, so the slope field is built
    // in world XZ; `abs(Ng.y)` blends back to the geometric normal on anything
    // tilted (a sloped stream surface keeps its own orientation).
    vec3 Nw = normalize(vec3(-dh.x, 1.0, -dh.y));
    vec3 N  = normalize(mix(Ng, Nw, clamp(abs(Ng.y), 0.0, 1.0)));
    if (dot(N, V) < 0.0) N = Ng;          // a steep wave must never face away
#ifdef WATER_LEAN
    if (dbgL == 8) { outColor = vec4(N * 0.02 + 0.03 + energy * 0.001, 0.5); return; }
#endif

    // ---- water column the view ray crosses --------------------------------
    // zview = p43 / (zndc - p33) — the same reconstruction the SSR puddles and
    // the light cones use (p33 = L.cam_dir.w, p43 = L.cam_rightT.w).
    vec2  suv  = suv0;
    float zndc = zScn;
    float zvS  = L.cam_rightT.w / (zndc          - L.cam_dir.w);
    float zvW  = L.cam_rightT.w / (gl_FragCoord.z - L.cam_dir.w);
    // View-space Z is the depth ALONG THE CAMERA AXIS; the ray basis converts
    // it to distance along this pixel's ray, which is the real path length.
    vec2  ndc  = vec2(suv.x * 2.0 - 1.0, 1.0 - 2.0 * suv.y);
    float rl   = length(L.cam_dir.xyz + L.cam_rightT.xyz * ndc.x + L.cam_topT.xyz * ndc.y);
    float thick = max(zvS - zvW, 0.0) * rl;
    // The bottom can be MISSING (sky behind the water at a shoreline gap, or a
    // hole in the level): zndc == 1 gives a huge thickness, which is the right
    // answer anyway — treat it as deep.
    thick = min(thick, 200.0);
    // ...and the VERTICAL drop from the surface to the bottom, which is a
    // different number and the one the shoreline actually needs. `thick` is a
    // PATH LENGTH: at a grazing angle the ray crosses metres of water through a
    // sheet a centimetre deep, so a fade keyed to it reads "deep" everywhere and
    // the water/land seam stays a razor cut no matter how r_wtr_shore is set.
    // The path vector is rayDir * thick, so its vertical component is thick*|V.y|
    // — exact at any angle, and it keeps the units honest for the swash below,
    // which is a wave HEIGHT in metres and was being added to a path length.
    float depthV = thick * abs(V.y);

    // ---- sun ---------------------------------------------------------------
#ifdef WATER_LEAN
    float sunCov;
    // 12-10-2026: from the half-res SUN MASK the world pass already resolved, compared against the BOTTOM's depth (the
    // mask describes the bottom: water is not in the prepass). For the Switch's ponds -- tens of centimetres deep -- the
    // bottom's shadow is the surface's. The cascade walk (nxSunShadowCov) was 0.87 ms with the water across the screen.
    float sunSh = mix(1.0, nxSunMaskShadow(gl_FragCoord.xy, zScn, sunCov), sunCov);
#else
    float sunSh = (L.shadow_params.w > 0.5) ? vsmSunShadow(suv) : sunShadow(vWorldPos);
#endif
    vec3  Ld    = normalize(-L.sun_dir.xyz);

    // ---- reflection --------------------------------------------------------
    // Schlick with water's F0 = 0.02: nearly transparent looking down, a mirror
    // at grazing angles. This one term is most of what reads as "water".
    float NoV = clamp(dot(N, V), 0.0, 1.0);
#ifdef WATER_LEAN
    float F = 0.02 + 0.98 * pow(1.0 - NoV, 5.0);
#endif

    // Roughness grows with distance: the sub-pixel chop that the LOD fade just
    // removed from the NORMAL has to come back as spread in the SPECULAR, or the
    // sun path turns into a field of flickering white dots.
    float rough = clamp(W.p3.y + dist * 0.0016, 0.02, 0.6);

#ifndef WATER_LEAN
    // Small basins collect silt. Rain lifts sediment most in the shallows.
    float pool = fetch > 0.0 ? 1.0-smoothstep(8.0,55.0,fetch) : 0.0;
    float shallows = 1.0-smoothstep(0.08,0.9,depthV);
    float sediment = clamp(0.52*pool + 0.35*rain*vis + 0.23*shallows*wind,0.0,1.0);
    rough = min(0.6,rough + 0.026*sediment + 0.055*rain*vis);
    // Average the grazing Fresnel peak over the unresolved wave slopes.
    float F = 0.02037 + (0.97963 - rough*0.45)*pow(1.0-NoV,5.0);
#endif
    vec3 R = reflect(-V, N);
    R.y = abs(R.y);                       // keep sky samples above the horizon
    vec3 refl;
    if (L.ibl_params.x > 0.004) {
        refl = textureLod(uSkySpec, R, rough * L.ibl_params.z).rgb;   // prefiltered sky probe
    } else {
        // NO PROBE (r_ibl 0). The diffuse fallback is an SH irradiance: correct
        // as fill light, but so low-frequency that the mirror it produces is
        // almost a constant — and a reflection with no gradient cannot show a
        // wave, however big the wave is. ("Абсолютный штиль" with r_ibl 0 is
        // this, not the wave amplitude.) Synthesize the one gradient that always
        // exists outdoors instead: haze at the horizon, sky overhead. The ripple
        // then rides that ramp and becomes visible.
#ifdef WATER_LEAN
        vec3 zenith  = skyUp * 1.35;
#else
        vec3 zenith  = skyAmbient(vec3(0.0, 1.0, 0.0)) * 1.35;
#endif
#ifdef WATER_LEAN
        // the horizon from the zenith already in hand: one SH evaluation a pixel instead of two
        vec3 horizon = mix(L.fog_color.rgb, zenith * 0.74, 0.5);
#else
        vec3 horizon = mix(L.fog_color.rgb, skyAmbient(normalize(vec3(R.x, 0.15, R.z))), 0.5);
#endif
        refl = mix(horizon, zenith, smoothstep(0.0, 0.45, R.y));
    }

    // Water under a roof cannot mirror a sky it cannot see. Both branches above
    // hand back SKY — the probe samples it, the fallback synthesizes it — and at
    // a grazing angle Fresnel goes to 1, so that sky covers the ENTIRE surface.
    // In a flooded cellar that is a bright white film over the water with no
    // source in the room, which is exactly what "покрыта пенкой" describes: it
    // is not foam at all, it is a reflection of outdoors indoors. Not driven to
    // zero — an interior still has walls and lamps to reflect, and water that
    // reflects nothing is the black water this whole pass was written to fix.
    refl *= mix(0.22, 1.0, shelter);
#ifdef RT_REFLECTIONS
    if (W.p2.w > 0.0 && rough < 0.42) {
        vec3 lamps;
        vec4 scene = reflectedScene(vWorldPos, reflect(-V, N),rough,uSceneDepth,uRefract,W.p9.w>0.0,F*W.p2.w,lamps);
        refl = mix(refl, scene.rgb, scene.a * mix(0.82, 0.0, smoothstep(0.04, 0.42, rough))) + lamps;
    }
#elif !defined(WATER_LEAN)
    // Trace visible geometry only when the opaque colour snapshot is current.
    // Keep the environment for screen edges, distant water and missed rays.
    vec3 dir = reflect(-V, N);
    if (W.p9.w > 0.0 && W.p2.w > 0.0 && rough < 0.42 && dir.y > 0.005 && dist < 30.0) {
        float hitDist;
        vec4 ss = reflectedScreen(uSceneDepth, uRefract, vWorldPos + vec3(0, 0.035, 0),
                                  dir, 16.0, rough, hitDist);
        float fade = (1.0 - smoothstep(18.0, 30.0, dist)) * (1.0 - smoothstep(0.04, 0.42, rough));
        refl = mix(refl, ss.rgb, 0.75 * ss.a * fade);
    }
#endif
    refl *= W.p2.w;

    // Sun glitter — GGX with the wave normal. Deliberately NOT env_common's
    // sunSpec(): that one early-outs when the IBL probe is off, and the glitter
    // is the single most alive thing on a water surface.
    vec3  H   = normalize(V + Ld);
    float NoH = clamp(dot(N, H), 0.0, 1.0);
    float VoH = clamp(dot(V, H), 0.0, 1.0);
    float a   = max(rough * rough, 0.004);
    float dd  = NoH * NoH * (a * a - 1.0) + 1.0;
    float D   = (a * a) / (3.14159265 * dd * dd);
    float Fs  = 0.02 + 0.98 * pow(1.0 - VoH, 5.0);
    vec3  glint = vec3(D * 0.25 * Fs) * L.sun_color.rgb * sunSh * W.p3.z;

    // ---- body --------------------------------------------------------------
    // STILL WATER IS MURKY WATER. A pond is flushed by rain, inflow and wind
    // mixing; a flooded cellar has none of that, so silt, rust and algae stay in
    // suspension and the bottom goes dim after a few centimetres. Same shelter
    // signal, because the thing it really measures is "is this water connected to
    // the weather" — which is exactly what decides whether it stays clear.
    float kMurk = W.p1.z * mix(W.p10.z, 1.0, shelter);
    // Beer-Lambert through the column. Shallow water at the shoreline keeps the
    // bottom visible and fades into the murk as it deepens — the gradient that
    // makes a pond read as having a shape instead of being a painted plane.
#ifndef WATER_LEAN
    kMurk *= 1.0 + 0.55*sediment;
#endif
    float T = exp(-kMurk * thick);
    // Light that gets INTO the body: sky from above plus the sun it still sees.
    // Sky light entering the body is gated the same way and for the same reason:
    // no sky over the room means no sky pouring into the water in it. The sun
    // term needs no gate — the shadow map already zeroes it indoors.
#ifdef WATER_LEAN
    vec3  bodyLight = skyUp * 0.75 * mix(0.3, 1.0, shelter)
#else
    vec3  bodyLight = skyAmbient(vec3(0.0, 1.0, 0.0)) * 0.75 * mix(0.3, 1.0, shelter)
#endif
                    + L.sun_color.rgb * sunSh * max(Ld.y, 0.0) * 0.55;
    vec3  scatter   = W.p2.rgb * bodyLight;

    // ---- the bottom, seen THROUGH the surface ------------------------------
    // Up to here the bottom arrived for free as the destination of the blend —
    // correct, but a blend cannot MOVE what is behind it, so the riverbed sat
    // there dead straight while the surface rippled over it. Sampling the scene
    // copy ourselves buys three things at once: the refraction offset, a
    // PER-CHANNEL Beer-Lambert tint (green survives, red dies first — the thing
    // that actually reads as "deep"), and somewhere to put the caustics.
    vec3  bottom     = vec3(0.0);
    float haveBottom = 0.0;
#ifndef WATER_LEAN
    if (W.p9.w > 0.0) {
        // Offset along the surface slope, shrinking with distance so the far
        // field does not smear, and with thickness so a puddle barely bends.
        vec2 off = -dh * W.p9.x * clamp(thick, 0.0, 1.5) / (1.0 + dist * 0.05);
        vec2 ruv = clamp(suv + off, vec2(0.001), vec2(0.999));
        // A refraction offset must never reach IN FRONT of the water: sampling
        // a foreground object drags its colour into the pond (the classic
        // "the rock is smeared under the surface" artefact). If the offset
        // landed nearer than this fragment, fall back to the straight sample.
        float zOff = textureLod(uSceneDepth, ruv, 0.0).r;
        if (zOff < gl_FragCoord.z) ruv = suv;
        bottom = textureLod(uRefract, ruv, 0.0).rgb;
        haveBottom = 1.0;

        // Caustics ride ON the bottom, so they are attenuated by the same water
        // column the bottom is — light that has to come back up through the murk.
        float caus = waterCaustic(vWorldPos.xz, thick, L.sun_dir.xyz, dist, fetch, shelter)
                   * sunSh * clamp(-L.sun_dir.y, 0.0, 1.0);
        bottom += bottom * caus * L.sun_color.rgb;
    }
#endif
#ifdef WATER_LEAN
    vec3 Tc = exp(-kMurk * thick * (vec3(1.0) - clamp(W.p2.rgb * 3.0, 0.0, 0.95)));
#endif

    vec3  rgb   = F * refl + (1.0 - F) * (1.0 - T) * scatter + glint;
    float alpha = clamp(1.0 - T * (1.0 - F), 0.0, 1.0);
#ifdef WATER_LEAN
    if (dbgL == 9) { outColor = vec4(rgb, alpha); return; }
#endif
#ifndef WATER_LEAN
    if (haveBottom > 0.0) {
        // We own the pixel now: add the transmitted bottom ourselves and let
        // alpha go to 1, instead of leaving the destination to shine through
        // untinted and unbent. The shore fade below still returns the pixel to
        // the destination where the layer vanishes.
        // Use the same spectral extinction for lost bottom light and in-scatter.
        // Red attenuates fastest in clear water, suspended silt absorbs blue.
        vec3 extinction = mix(vec3(1.22,0.84,0.92),vec3(1.04,0.89,1.36),sediment);
        vec3 Tc = exp(-kMurk*thick*extinction);
        vec3 tint = mix(vec3(1.0),vec3(1.24,1.01,0.65),sediment);
        vec3 inScatter = scatter*tint*(0.62+0.38*exp(-0.65*kMurk*depthV));
        bottom *= 1.0-0.16*shallows*smoothstep(0.0,0.12,thick);
        rgb = F*refl + glint + (1.0-F)*mix(inScatter,bottom,Tc);
        alpha = 1.0;
    }
#endif

    // ---- shoreline ---------------------------------------------------------
    // Absorption alone does NOT soften the water/terrain seam, because the
    // Fresnel term puts a floor under the alpha: at a grazing angle F -> 1, so
    // even a millimetre-deep film stayed a full mirror and the intersection with
    // the ground came out as a hard, aliased cut. Physically a film that thin
    // reflects almost nothing coherently — so fade the WHOLE layer out over the
    // last few centimetres of depth, which is what makes the edge dissolve.
    // SWASH: the waterline has to MOVE. A wave arriving at a beach runs up it
    // and drains back; a shoreline that only fades by depth is a painted line
    // whatever else the surface does. The column thickness used for the fade is
    // therefore offset by the local wave height — crest arrives, the water
    // climbs the sand; trough follows, the sand is bared. Free, because the
    // wave height is already in hand.
    // Swash is a LONG-wave phenomenon — a run-up needs a wave train with metres
    // between crests. In a small pool there is none, so the waterline must stand
    // still even though the capillary ripple is still alive on it.
    // field.w, not field.x: the SWELL alone runs the waterline up and down. See
    // waterField — the ripple in field.x is a local disturbance, and letting it
    // drive the run-up made your own footstep rings erase the water layer.
    // ⚠ NOT `field.w * gain`, and no longer a function of the WIND either. The
    // swell is symmetric in time and has no front, so scaling it only made the
    // whole waterline breathe in place; and a wind-phased run-up slides ALONG a
    // beach instead of arriving at it. The break is phased by the still water
    // DEPTH (water_shore.glsl), which is the one field that already knows where
    // the shore is — iso-depth lines are the shoreline.
    //
    // Falls back to the wind-phased swash outside the tile, where there is no
    // depth map to ask; at that distance the difference is a few pixels.
    vec2  sw    = vec2(0.0);
    float shoreW = 0.0;
#ifdef WATER_LEAN
    float dShore = -1e9;            // no depth field without the sim tile
#else
    float dShore = (W.p11.w > 0.0) ? waterShoreDepth(vWorldPos.xz) : -1e9;
#endif
#ifndef WATER_LEAN
    if (dShore > -1e8) {
        sw     = waterShoreBreak(dShore, W.p0.x, W.p11.z, W.p10.x, W.p10.w, W.p11.x);
        shoreW = sw.y;
    } else {
        sw = waterSwash(vWorldPos.xz, W.p0.x, W.p10.x, W.p10.w, W.p1.xy, energy);
    }
#endif
    // (lean: no run-up -- a pond on the Switch has a still waterline; the swash was a noise + a hash a pixel)
    float swash  = sw.x;
    // ⚠⚠ THE RUN-UP IS A FILM, NOT A COLUMN — and on the grid it is not a fake at
    // all. `swash` is how high the sheet CLIMBS; adding it to the depth silently
    // claims that much water is STANDING there, so at 45 cm of run-up the bank came
    // out wearing a 45 cm slab of opaque water with a vertical face on it.
    //
    // The grid's vertex stage now lays the sheet ON the sand, so the depth buffer
    // already reports the true couple of centimetres and nothing needs faking. The
    // level's own far-field polygons are flat and cannot do that, so they keep the
    // offset — capped at a film, because a swash tongue is something you see the
    // sand through and what makes it read is the FOAM riding on it, not its body.
    float thickS;
    if (pc.basin.y > 0.5) {
        thickS = max(depthV, 0.0);                   // grid: the geometry IS the run-up
    } else {
        thickS = max(depthV + swash, 0.0);
        if (W.p11.w > 0.0) thickS = min(thickS, max(depthV, 0.0) + W.p11.w);
    }
    float shore  = smoothstep(0.0, max(W.p4.x, 0.001), thickS);
    rgb   *= shore;
    alpha *= shore;

    // Foam along that same band. A shoreline reads as a shore because of the
    // scum line, not because the water stops; a thin animated band hides what
    // is left of the seam and costs two noise taps. Broken up with the wave
    // field so it is a ragged edge rather than a contour line.
    // The band can only be as wide as the wave is actually able to bare the
    // bottom. Keyed to the absolute depth alone it said "foam wherever the water
    // is shallower than 45 cm" — so a flooded cellar, which is shallower than
    // that everywhere, came out covered in shoreline foam end to end with no
    // shoreline in sight. Scaled so an open pond at the default wave height
    // still gets the full r_wtr_foam_w and nothing about open water changes.
    float waveAmp = W.p0.y * energy;                 // metres of swell really here
    // The band has to be able to cover the RUN-UP as well, or the surge climbs the
    // sand as a pane of clear water with the scum line left behind at the still
    // level — which is the one thing that would give the whole effect away.
    float foamW   = min(max(W.p4.z, 0.01), (waveAmp + swash) * 2.5);
    if (W.p4.y > 0.001 && foamW > 0.005) {
        float band = 1.0 - smoothstep(0.0, foamW, thickS);
        band *= shore;                                   // dies with the layer itself
#ifdef WATER_LEAN
        // one noise tap, and only inside the band: the open pond pays nothing for its shoreline
        float n = (band > 0.001) ? vNoise(vWorldPos.xz * 4.3 + vec2(W.p0.x * 0.05, 0.0)) : 0.0;
#else
        float n = vNoise(vWorldPos.xz * 3.1 + vec2(W.p0.x * 0.05, 0.0)) * 0.6
                + vNoise(vWorldPos.xz * 9.7 - vec2(0.0, W.p0.x * 0.09)) * 0.4;
#endif
        // A BORE IS WHITE, a backwash is a lace of bubbles. sw.y carries that
        // difference straight from the swash cycle, so the front of the surge comes
        // up bright and what drains back off it does not.
        float f = clamp(band * (0.45 + 0.85 * n) * (1.0 + 1.6 * sw.y), 0.0, 1.0) * W.p4.y;
        // Foam is lit by the same sky/sun as the body, never pure white.
#ifdef WATER_LEAN
        rgb   += f * bodyLight * 0.85;
        alpha  = clamp(alpha + f, 0.0, 1.0);
#else
        // Only breaking crests make a continuous line of white water.
        f *= smoothstep(0.32,0.80,n) * mix(0.14,1.0,clamp(sw.y+0.55*wind+0.3*rain*vis,0.0,1.0));
        rgb = mix(rgb,bodyLight*0.82,f);
        alpha += (1.0-alpha)*f;
#endif
    }

    // ---- WHITEWATER --------------------------------------------------------
    // What a broken wave actually IS. Not a band along a contour and not a tint:
    // an OPAQUE, matte, aerated sheet that is made at the front of the bore and
    // left behind it, thinning as the water drains back off the sand. This is the
    // "foams when it hits the ground" half — it appears exactly where the crest
    // can no longer stand over the depth beneath it, which the break model above
    // has already worked out.
    if (shoreW > 0.002 && W.p11.y > 0.001) {
        float wn = vNoise(vWorldPos.xz * 2.3 + vec2(W.p0.x * 0.30, W.p0.x * -0.21)) * 0.60
                 + vNoise(vWorldPos.xz * 7.4 - vec2(W.p0.x * 0.44, 0.0)) * 0.40;
        // Torn at the edges, solid in the middle of the tongue — a uniform wash
        // reads as fog on the water.
        float wf = clamp(shoreW * smoothstep(0.22, 0.78, wn) * W.p11.y, 0.0, 1.0);
        // Gated on the FILM, not on `shore`. The body of a swash tongue is a
        // couple of centimetres and therefore nearly transparent — but the foam on
        // it is not, and dimming the foam by the body's own alpha would leave the
        // run-up as a faint smear. Foam appears wherever there is any water at all.
        wf *= smoothstep(0.0, 0.025, thickS);
        // Aerated water is diffuse and BRIGHT: it hides the bottom (alpha) instead
        // of reflecting the sky, so it goes in as light plus opacity, not as gloss.
        rgb   = mix(rgb, bodyLight * 1.15, wf);
        alpha = clamp(alpha + wf * (1.0 - alpha), 0.0, 1.0);
    }

    // ---- WHITECAPS ---------------------------------------------------------
    // Foam ON THE WAVE, not only where it meets the land. This is the cue that
    // separates water from a polished floor at ANY distance, and the one this
    // surface never had: crests tear and go white while the troughs stay dark, so
    // the wave field becomes readable even out where the mesh is far too coarse to
    // displace anything. It is also the honest way round — a shore foam line on a
    // mirror reads as a decal; a broken crest reads as water.
    //
    // Two gates, because both are physical: near the TOP of the crest, and STEEP.
    // A lazy swell does not break however high it is, which is what keeps a calm
    // pond from coming out speckled.
#ifndef WATER_LEAN   // no whitecaps on the Switch: a pond's swell barely reaches them, and they were two noises a pixel
    if (W.p4.y > 0.001 && waveAmp > 0.02) {
        float capH   = clamp(field.w / max(waveAmp, 0.005), 0.0, 1.0);
        float steep  = length(field.yz);
        float caps   = smoothstep(0.52, 0.90, capH)
                     * smoothstep(0.18, 0.70, steep)
                     * smoothstep(0.03, 0.12, waveAmp);
        if (caps > 0.002) {
            // Torn, and DRIFTING with the wind — foam that sits still on a moving
            // wave is the giveaway that it was painted on.
            vec2 drift = W.p1.xy * (W.p0.x * 0.35);
            float cn = vNoise(vWorldPos.xz * 1.9 - drift * 1.9) * 0.62
                     + vNoise(vWorldPos.xz * 6.1 - drift * 3.4) * 0.38;
            float cf = clamp(caps * smoothstep(0.32, 0.82, cn), 0.0, 1.0) * W.p4.y;
            rgb   += cf * bodyLight * 0.95;
            alpha  = clamp(alpha + cf * 0.85, 0.0, 1.0);
        }
    }
#endif

    // ---- SPECTRAL WHITEWATER (the Jacobian) --------------------------------
    // The same idea one level deeper. The heuristic above asks "is this vertex
    // high, and is it steep" — a decent proxy, and all the analytic field can
    // offer. The spectral field can answer the actual question: has the surface
    // FOLDED OVER ITSELF here? The horizontal displacement is known, so the
    // determinant of its Jacobian says so outright. Below one, water is being
    // squeezed into less area than it came from; past zero it has turned inside
    // out, which is what a breaking wave IS. It also lands on the crest FRONT,
    // where waves really break, instead of symmetrically around the peak.
#ifndef WATER_LEAN
    if (W.p13.x > 0.5 && W.p13.y > 0.0) {
        float jf = clamp(spectrum.w * W.p13.y, 0.0, 1.0);
        if (jf > 0.002) {
            // Torn and drifting, for the same reason the whitecaps above are:
            // foam that holds still on a moving wave reads as painted on.
            vec2  drift = W.p1.xy * (W.p0.x * 0.35);
            float cn = vNoise(vWorldPos.xz * 2.7 - drift * 2.2) * 0.60
                     + vNoise(vWorldPos.xz * 8.3 - drift * 4.1) * 0.40;
            float cf = clamp(jf * smoothstep(0.22, 0.85, cn), 0.0, 1.0);
            rgb   += cf * bodyLight * 0.95;
            alpha  = clamp(alpha + cf * 0.85, 0.0, 1.0);
        }
    }
#endif

    // ---- fog ---------------------------------------------------------------
    // The bottom behind this pixel already carries its own fog, so haze is
    // applied by FADING THE LAYER OUT (premultiplied: scale rgb and alpha
    // together) — distant water dissolves into the same haze as everything else
    // instead of painting a second fog on top of an already-fogged background.
    float fog = clamp(dist * L.fog_params.w + L.fog_params.x, 0.0, 1.0);
    rgb   *= (1.0 - fog);
    alpha *= (1.0 - fog);

#ifndef WATER_LEAN
    // A tile is not a coverage mask. The grid can lack ground samples or fail
    // the scene depth test. Keep the level sheet underneath. With a snapshot
    // the grid already composites the bottom and replaces the sheet. Without
    // one use only the sheet to avoid applying transmission twice.
    if (pc.basin.y > 0.5) {
        vec2 g = (vWorldPos.xz - W.p6.yz) / max(W.p6.w, 0.001);
        vec2 e = min(g, vec2(1.0) - g);
        float w = smoothstep(0.0, 0.12, min(e.x, e.y));
        // Resolve partial shore/fog coverage against the original scene,
        // otherwise the underlying sheet would tint the shallows twice.
        if (alpha < 1.0)
            rgb += (1.0 - alpha) * textureLod(uRefract, suv0, 0.0).rgb;
        rgb *= w;
        alpha = w;
    }
#endif

    // ---- debug (r_wtr_debug) ----------------------------------------------
    int dbg = int(W.p3.w + 0.5);
    if (dbg > 0) {
        vec3 c = vec3(0.0);
        if      (dbg == 1) c = vec3(1.0, 0.0, 1.0);                    // flat magenta: does the pass run?
        else if (dbg == 2) c = vec3(clamp(depthV / 3.0, 0.0, 1.0));    // VERTICAL depth (white = 3 m+)
        else if (dbg == 3) c = N * 0.5 + 0.5;                          // wave normal
        else if (dbg == 4) c = vec3(alpha);                            // composite alpha
        else if (dbg == 5) c = vec3(F);                                // Fresnel
        // Fetch: green = open water (full swell), red = a pool too small to
        // carry one. Answers "why is this puddle flat / why is that cellar
        // heaving" without a second guess about which surface it belongs to.
        else if (dbg == 6) c = vec3(1.0 - energy, energy, shelter);   // blue = open to the sky
#ifndef WATER_LEAN
        // 7 = the ripple sim's POOL MASK. Red = this texel is DRY to the sim (no
        // wave may exist here), green/blue = wet, shaded by surface height so two
        // pools at different levels read as different colours. Outside the sim
        // tile: black.
        // 8 = the ripple FIELD itself: red = crest, blue = trough, black = still.
        // Answers the question the mask view cannot — whether a wave actually
        // EXISTS in the far puddles, or whether what reads as motion there comes
        // from somewhere else entirely.
        else if (dbg == 8) {
            float hr = waterRipple(vWorldPos.xz).x;
            c = vec3(clamp(hr * 60.0, 0.0, 1.0), 0.0, clamp(-hr * 60.0, 0.0, 1.0));
        }
        // 9 = the SPECTRAL field. Red = crest, blue = trough, green = the fold
        // (Jacobian) that whitewater comes from. Black means the field is not
        // reaching this water at all — which separates "the transform is dead"
        // from "the fetch gate has decided this pool is too small for it", and
        // those two have nothing in common but the symptom.
        else if (dbg == 9) {
            vec4 ff = spectrum;
            c = vec3(clamp(ff.y * 2.0, 0.0, 1.0), clamp(ff.w, 0.0, 1.0), clamp(-ff.y * 2.0, 0.0, 1.0));
        }
        else if (dbg == 7) {
            vec2 muv = (vWorldPos.xz - W.p6.yz) / max(W.p6.w, 0.001);
            if (muv.x < 0.0 || muv.x > 1.0 || muv.y < 0.0 || muv.y > 1.0) c = vec3(0.0);
            else {
                float ym = textureLod(uPoolMask, muv, 0.0).r;
                c = (ym < -9000.0) ? vec3(1.0, 0.0, 0.0)
                                   : vec3(0.0, 0.55 + 0.45 * sin(ym * 3.0), 0.6);
            }
        }
#endif
        outColor = vec4(c, 1.0);
        return;
    }

    outColor = vec4(rgb, alpha);
}
