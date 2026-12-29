#version 460
#ifdef SUN_GRASS_TEST
#define SUN_GRASS
#endif
#ifdef SUN_GRASS
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_control_flow_attributes : require
#endif
#extension GL_GOOGLE_include_directive : require
#define DETAIL_ACTORS
#ifdef SUN_GRASS_TEST
layout(early_fragment_tests) in;
#endif
#ifdef SUN_GRASS
#define RT_SET 2
#define RT_B_TLAS 10
#define RT_B_VERTS 11
#define RT_B_MATS 12
#define RT_B_ALBEDO 13
#define RT_TEX_SET 3
#define RT_ALPHA_LOD 0.0
#include "rt_shade.glsl"
#endif
#if !defined(GRASS_DEPTH_ONLY) && !defined(DETAIL_R1)
#define VSM_DETAIL_ROOT
layout(location = 9) flat in vec3 vRoot;
#endif
#define LEAF_CONTACT_PCF
#define VSM_GRASS_DIRECT           // grass samples the VSM static atlas at its OWN 3D pos (b15/16/23)
#define VSM_GRASS_CANOPY           // the blade takes over where its casters stop
#include "vsm_sample.glsl"         // vsmSunShadow (set 1 b14) + vsmSunShadowGrassDirect
#include "light_ubo.glsl"          // DynLight + Lighting UBO (set 1 b0) + samplers (set 1 b1..13)
#define CLUSTER_SET 1
#include "foliage_shadow.glsl"     // foliageLightShadow — grass receives spot/point pool shadows
#include "surface_class.glsl"      // SC_* classification + snow (grass)
#include "shore_wet.glsl"       // shoreWet/shoreFoam — reeds standing in water
#include "ao_common.glsl"       // coloredAO (shared with env_common.glsl)
#include "common_math.glsl"     // EnvBRDFApprox — pure, shared with world/tree
#include "ao_sampled.glsl"      // gtaoVis / ssilBoost — after light_ubo.glsl (uAO/uIL/L)
// ⭐GRASS READS THE PROBE FIELD TOO (set 1, b34..37). Measured 22-08: with only the
// world and terrain receivers sampling it, turning GI up left every blade, bush and
// tuft lit by the flat weather constant — light patches standing on ground that had
// just been re-lit. In a forest or a field that vegetation IS most of the frame, so
// the feature was invisible for the most ordinary of reasons: it was not applied to
// what the camera actually sees.
#include "ddgi_receiver.glsl"

// xrRenderVulkan - detail (grass) fragment shader. set 0/binding 0 = per-type
// diffuse (alpha-cutoff 0.5, punch-out). set 1 = the shared EnvLight, now via
// light_ubo.glsl (was a hand-rolled partial copy). Sun gets a single shadow tap;
// grass overdraw noise hides the hard edge.
layout(set = 0, binding = 0) uniform sampler2D uDiffuse;

// Rain visibility - is this blade open to the sky? Single tap (grass overdraw is noisy).
float rainVisGrass(vec3 wp)
{
    vec3 n = (L.rain_vp * vec4(wp, 1.0)).xyz;
    vec2 uv = n.xy * 0.5 + 0.5; uv.y = 1.0 - uv.y;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || n.z <= 0.0 || n.z >= 1.0)
        return 1.0;
    return (n.z - 0.0015 <= texture(uRainMap, uv).r) ? 1.0 : 0.0;
}

// Sky ambient (grass samples straight up — no real normal, same light as the
// terrain beneath it) now comes from the shared header, so grass gets the SH9
// irradiance the world does instead of a private point-sampled copy.
#include "sky_ambient.glsl"

#include "foliage_sheen.glsl"

// Dielectric cuticle. The sun uses the same irradiance scale as the
// diffuse pass (pi times BRDF). Narrower along the blade than across it.
float leafSpec(vec3 N,vec3 V,vec3 S,vec3 along,float rough,float aspect)
{
    float nl=dot(N,S), nv=max(.001,dot(N,V));
    if(nl<=0. || dot(S+V,S+V)<1e-7)return 0.;
    vec3 H=normalize(S+V);
    float a=rough*rough;

    vec2 axes=vec2(a/aspect,a*aspect);
    vec3 tangent=along-N*dot(N,along);
    if(dot(tangent,tangent)<1e-10)
        tangent=cross(N,abs(N.y)<.96 ? vec3(0.,1.,0.) : vec3(1.,0.,0.));
    tangent=normalize(tangent);
    vec3 side=cross(N,tangent);
    vec3 h=vec3(vec2(dot(H,tangent),dot(H,side))/axes,max(dot(N,H),0.));
    float denom=dot(h,h);
    float d=1./(axes.x*axes.y*denom*denom);
    vec2 l=axes*vec2(dot(S,tangent),dot(S,side));
    vec2 v=axes*vec2(dot(V,tangent),dot(V,side));
    float vis=.5/max(1e-6,nv*sqrt(nl*nl+dot(l,l))+nl*sqrt(nv*nv+dot(v,v)));
    float f=.035+.965*pow(1.-clamp(dot(H,V),0.,1.),5.);
    return nl*d*vis*f;
}

vec3 leafSky(vec3 N,vec3 V,float rough,float access)
{
    if(L.ibl_params.x<.004)return vec3(0.);
    vec3 R=reflect(-V,N);
    float horizon=smoothstep(-.22,.34,R.y);
    vec3 probe=textureLod(uSkySpec,R,rough*L.ibl_params.z).rgb;
    return probe*EnvBRDFApprox(vec3(.035),rough,clamp(dot(N,V),0.,1.))*
        (L.ibl_params.x*L.ibl_params.y*horizon*access);
}

// dynLightsFoliage → foliage_shadow.glsl (shared with the other foliage pass).

// ⭐ THE WHOLE BLOCK, from the shared header — not a hand-copied twin of
// detail.vert's (the two copies' field comments had already diverged; the
// offsets were next). Same cure as tree_gfx_push.glsl.
#include "detail_gfx_push.glsl"   // DetailConstants (144 B) — matches DetailGfxPushConstants

// ---- INTERPOLANTS: 8 components (was 13) — see detail.vert for the diet.
// vHemi/vSunOcc are `flat` (per-slot values from the instance record); the sun
// COLOUR is rebuilt here from the push constant instead of interpolated.
layout(location = 7) in vec4 vLeaf;
layout(location = 8) in vec3 vLeafContact;
layout(location = 0) in vec2  vUV;
layout(location = 1) flat in float vHemi;    // baked per-slot hemi occlusion
layout(location = 2) in float vHeight;
layout(location = 6) flat in float vCoverage;
layout(location = 3) flat in float vSunOcc;  // baked per-slot sun occlusion
layout(location = 4) in vec3  vWPos;
#ifdef GRASS_GI_INST
// r_grass_gi_inst 1 twin (detail_giinst.frag.spv): the probe field arrives
// PRECOMPUTED — one rgb9e5 sample per tuft from detail_generate.comp — instead
// of this shader walking ~16 atlas taps per fragment on the most overdrawn pass
// in the frame. Same cure, same reasons as the crown's r_tree_gi_inst (the
// per-fragment walk measured Trees 2.2 → 11.9 ms). The per-pixel twin stays
// compiled from this same source WITHOUT the define, so the A/B is two
// pipelines over identical resources, flipped live by the cvar.
#include "rgb9e5.glsl"
layout(location = 5) flat in uint vGI9;
#endif
layout(location = 0) out vec4 outColor;
#include "rr_guides.glsl"

// 1-tap sun shadow - see world_lmap.frag.
float sunShadow1(vec3 worldPos)
{
    vec4 c = L.sun_vp * vec4(worldPos, 1.0);
    if (c.w <= 0.0) return 1.0;
    vec3 ndc = c.xyz / c.w;
    vec2 uv = ndc.xy * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) return 1.0;
    return (ndc.z - 0.0015 <= texture(uShadow, uv).r) ? 1.0 : 0.0;
}

// Grass skips the opaque prepass. AO, SSIL and the final gather belong
// to the surface BEHIND the blade. Borrow them only at a confirmed contact.
// The VSM guide stores radial distance, the gather stores axial view depth.
float grassGroundWeight(float distanceM)
{
    float root = 1.0 - smoothstep(0.03, 0.36, vHeight);
    if (root <= 0.0) return 0.0;
    vec2 uv = gl_FragCoord.xy * L.ao_params.xy;
    float gap;
    if (L.shadow_params.w > 0.5)
        gap = abs(textureLod(uVsmMask, uv, 0.0).g - distanceM);
    else if (L.ddgi_params.z > 0.0) {
        // A filtered depth at a silhouette can invent a contact in empty space.
        ivec2 size = textureSize(uGather, 0);
        ivec2 px = clamp(ivec2(uv * size), ivec2(0), size - 1);
        gap = abs(texelFetch(uGather, px, 0).a - dot(vWPos - L.eye_pos.xyz, L.cam_dir.xyz));
    } else
        return 0.0;
    return root * (1.0 - smoothstep(0.025, 0.12, gap));
}

float grassVisibility(float distanceM, out float contact)
{
    contact = grassGroundWeight(distanceM);
    float strength = L.ao_params.z > 0.0 ? pc.wind_params.z : 0.0;
    float height = smoothstep(0.02, 0.88, vHeight);
    float nearWeight = 1.0 - smoothstep(18.0, 32.0, distanceM);
    // Dense clusters also trap light between the stems. Keep the open
    // tips and sparse tufts, and bound this term by the same AO control.
    float interior = (1.0 - height) * (1.0 + height * vCoverage);
    float roots = strength * nearWeight * interior * mix(0.35, 1.0, vCoverage);
    // RTAO already darkens the soil using the same painted density. Bound
    // visibility by the stronger term to avoid double shading at the base.
    float ground = contact > 0.0 ? mix(1.0, gtaoVis(), contact) : 1.0;
    return min(ground, 1.0 - roots);
}

#include "detail_debug.glsl"      // grassDebugColor, SPEC_GRASS_DEBUG

#include "leaf_transmission.glsl"
#include "foliage_light.glsl"

#include "detail_sample.glsl"

void main()
{
    float camDist = length(vWPos - L.eye_pos.xyz);
    // Get a two-sided plane orientation before the cutout. This controls
    // broad sky exposure only, never probe bias or specular reflection.
    vec3 plane = cross(dFdx(vWPos), dFdy(vWPos));
    float up = abs(plane.y) * inversesqrt(max(dot(plane, plane), 1e-24));
    bool scanned=abs(vLeaf.w)>0.;
    vec3 V=normalize(L.eye_pos.xyz-vWPos);
    vec3 N=vec3(0.,1.,0.);
    vec2 dx=dFdx(vUV), dy=dFdy(vUV);
    vec3 px=dFdx(vWPos), py=dFdy(vWPos);
    vec4 diff = sampleGrass(uDiffuse, vUV, camDist, pc.vConsts.xy, scanned && vLeafContact.x >= 0.);
#ifdef GRASS_DEPTH_ONLY
    // r_grass_prepass: the depth twin. Same VS, same cutout code on the same
    // interpolants, so it keeps exactly the fragments the colour pass keeps;
    // colour writes are masked off in the pipeline. Everything below is lighting.
    outColor = vec4(0.0, 0.0, 0.0, 0.125);   // the tag of grass in the normal G-buffer (lamp_rays.comp)
    return;
#elif defined(DETAIL_R1)
    // nfs22 (Switch): R1 detail lighting -- the tuft's baked sun occlusion and sky openness times the environment's sun
    // and hemi colours (x1.5, the sky boost the crowns use), plus the flat ambient; fogged. No shadows, SH, GI, AO,
    // SSIL, dynamic lights, wetness, sheen or foam: the grass a handheld screen can afford, and what R1 drew.
    {
        vec3 r1 = diff.rgb * (pc.vSunColor.rgb * vSunOcc + L.hemi_color.rgb * (1.5 * vHemi * L.sky_params.y) + L.ambient.rgb);
        const float fogR1 = clamp(camDist * L.fog_params.w + L.fog_params.x, 0.0, 1.0);
        outColor = vec4(mix(r1, L.fog_color.rgb, fogR1), 1.0);
        return;
    }
#else

    // r_grass_debug: lighting-component isolation views (see grassDebugColor).
    int gdbg = SPEC_GRASS_DEBUG ? int(L.spot_params.z + 0.5) : 0;
    if (gdbg > 0 && gdbg != 9)
    {
        outColor = vec4(grassDebugColor(gdbg), 1.0);
        return;
    }

    // r_ssao_debug 1: grass shows the APPLIED AO factor too (see world_frag_body).
    if (L.ao_params.w > 0.5) {
        float contact;
        outColor = vec4(vec3(grassVisibility(camDist, contact)), 1.0);
        return;
    }
    // r_sf_debug 5: surface classification - grass (cyan).
    if (int(L.sf_params.y + 0.5) == 5) {
        outColor = vec4(SC_DebugColor(SC_Refine(SC_GRASS, vec3(0.0, 1.0, 0.0))), 1.0);
        return;
    }

    // rainVis: ONE tap of the rain map for the snow gate, the wet darken and
    // the sheen's wetness — this used to be three independent lookups of the
    // same answer at the same position (one of them buried inside the sheen).
    float rainVis = rainVisGrass(vWPos);

    // SNOW cover on the grass (Surface Field consumer, r_snow), gated by sky
    // exposure so grass under cover stays green.
    float snow = SC_SnowAmount(SC_Refine(SC_GRASS, vec3(0.0, 1.0, 0.0)), vec3(0.0, 1.0, 0.0), rainVis) * clamp(L.sf_params.w, 0.0, 1.0);
    diff.rgb = mix(diff.rgb, vec3(0.92, 0.94, 0.98), snow);

    // Rebuilt here instead of interpolated — same move as the crown: both
    // factors are constant across the draw (push constant × flat per-slot
    // scalar), so this is one multiply against three interpolants held for the
    // whole shader. Sun colour arrives final from the CPU.
    vec3 along=py*dx.x-px*dy.x;
    bool broad=vLeaf.w<0.;
    // Match the scan at the end of the close-up normal-map fade.
    float rough=broad ? .56 : .46;

    if(scanned) {
        N=dot(vLeaf.xyz,vLeaf.xyz)>.0001 ? normalize(vLeaf.xyz) : N;
        if(camDist<9.) {
            vec3 T=px*dy.y-py*dx.y, B=py*dx.x-px*dy.x;
            float dir=sign(dx.x*dy.y-dy.x*dx.y);
            T-=N*dot(T,N);
            if(dot(T,T)>1e-22 && dir!=0.) {
                T=normalize(T)*dir;
                vec3 bitan=cross(N,T)*sign(dot(cross(N,T),B)*dir);
                // Bottom half shares the colour sampler. Its blue channel is
                // 128, which becomes 0.216 on an sRGB view. Alpha stays linear.
                vec4 data=textureGrad(uDiffuse,vUV+vec2(0.,.5),dx,dy);

                vec2 encoded=data.xy;
                if(data.b<.35)
                    encoded=mix(12.92*encoded,1.055*pow(encoded,vec2(1./2.4))-.055,greaterThan(encoded,vec2(.0031308)));
                float fade=smoothstep(4.,9.,camDist);
                rough=mix(clamp(data.a,.26,.85),rough,fade);
                vec2 bump=encoded*2.-1.;
                N=normalize(N+(T*bump.x-bitan*bump.y)*(.82*(1.-smoothstep(4.,9.,camDist))));
            }
        }
        if(dot(N,V)<0.) N=-N;
    }
    float wetLeaf=clamp(L.rain_params.y*rainVis,0.,1.);
    float fibreRough=rough;
    if(scanned) {
        // On dry vegetation, fine cuticle texture broadens the GGX lobe.
        // Accumulate variance in alpha (roughness squared). A rain film
        // fills the fine relief first, preserving coarser veins and straw.
        float micro=broad ? .61 : .56;
        float alpha=rough*rough;
        float dry=sqrt(length(vec2(alpha,micro*micro)));
        float soaked=max(.34,rough*.84);
        rough=mix(dry,soaked,wetLeaf);
    } else rough=mix(rough,.24,wetLeaf);
    rough=mix(rough,.81,snow);
    // Filter a subpixel highlight as the change in normal across one pixel grows.
    vec3 nx=dFdx(N),ny=dFdy(N);
    float variance=min(.036,.031*(dot(nx,nx)+dot(ny,ny)));
    rough=sqrt(rough*rough+variance);
    // RR accepts a single isotropic roughness. Match the area of the
    // elliptical GGX lobe and mix in alpha space, even inside shadow.
    float closeLeaf=vLeafContact.x>=0. ? 1.-smoothstep(6.,12.,camDist) : 0.;
    float fibreWeight=broad ? 0. : .78*closeLeaf*(1.-wetLeaf)*(1.-snow);
    float aspect=1.,ridge=rough;
    if(fibreWeight>0.) {
        // Project screen-space normal gradients onto the blade.
        // The curved cross-section should not blur the longitudinal lobe.
        vec2 axis=vec2(-dy.x,dx.x);
        axis*=inversesqrt(max(dot(axis,axis),1.e-22));
        vec3 dn=nx*axis.x+ny*axis.y;
        float longitudinal=max(.033,.16*fibreRough*fibreRough)+min(.036,.031*dot(dn,dn));
        float transverse=max(.18,.65*fibreRough*fibreRough)+variance;
        aspect=sqrt(transverse/longitudinal);
        ridge=sqrt(longitudinal*aspect);
    }
    // UV and position differentials both shrink with pixel footprint.
    // Normalize their product before testing for a degenerate tangent.
    if(fibreWeight>0.) along*=inversesqrt(max(dot(along,along),1e-30));
    float guideRough=sqrt(mix(rough*rough,ridge*ridge,fibreWeight));
    vec3 sunGlint=vec3(0.), scatterLight=vec3(0.), shadowLight=vec3(0.);
    // Slot-average sunlight includes occlusion already resolved by the
    // leaf's own VSM tap. Keep baked visibility only without live shadows.
    vec3 sunPart = pc.vSunColor.rgb * ((scanned && L.shadow_params.w>.5 && L.puddle_geo.w<.5) ? 1. : vSunOcc);
    if (dot(sunPart, sunPart) > 0.0) {
        // VSM (r_vsm) vs the 1-tap cascade - gated by shadow_params.w. Grass does NOT
        // read the screen-space mask (it belongs to the surface BEHIND the blade —
        // terrain shadows 20 m away painted themselves onto the bush): it samples
        // BOTH VSM atlases directly at the blade's own 3D position (static = trees/
        // buildings; dyn = grass/NPC with the r_grass_self_bias anti-acne slack).
        // Zero parallax by construction — same principle as the cascade path.
        vec3 passed=vec3(0.); float hit;
        // The baked visibility replaces the first 15 cm along the
        // sun ray. Leave static occluders and longer VSM paths live.
        float grassBias=mix(min(L.spot_params.w,mix(.035,.008,closeLeaf)),.15,vLeafContact.z);
        float sunSh = (L.shadow_params.w > 0.5)
            ? sampleLeafShadow(vWPos, scanned ? grassBias : L.spot_params.w,hit,passed,closeLeaf)
            : sunShadow1(vWPos);
        // Blades cast only near the camera: into the animated level 0 of the clipmap, and up to
        // the caster fade. Past either edge they sit in the static atlas behind its 0.6 m bias
        // or nowhere, so a distant tuft got a sun its near neighbours never see; their darkening is
        // already gone by the caster fade, so the term comes in ahead of it. Take the canopy
        // still above this point instead (Beer-Lambert along the sun ray, never brighter than the
        // atlas). The path grows with the sun's cotangent; above ~55 deg the light drops between
        // the tufts. Tips count too (1.25): at a low sun the neighbours reach over them. Fitted
        // so near grass without casters comes out about as dark as with them (sun 9 deg).
        if (L.shadow_params.w > 0.5 && vsmCE.grassFade.x > 0.5) {
            vec2 fromCentre = abs((vsmCE.view * vec4(vWPos, 1.0)).xy - vsmCE.level[0].xy - 0.5 * vsmCE.level[0].z);
            float farGrass = max(smoothstep(0.6, 1.0, 2.0 * max(fromCentre.x, fromCentre.y) / vsmCE.level[0].z),
                                 smoothstep(0.5 * VSM_GRASS_FADE_NEAR, VSM_GRASS_FADE_NEAR, camDist));
            float cotSun = length(L.sun_dir.xz) / max(-L.sun_dir.y, 0.02);
            float through = exp(-4.0 * vCoverage * (1.25 - vHeight) * max(cotSun - 0.7, 0.0));
            sunSh = mix(sunSh, min(sunSh, through), farGrass);
        }
        // Only exposed tips receive the full forward-scattering lobe.
        // Leave diffuse light, snow, and already-shadowed leaves alone.
        vec3 leaf = foliageSun(diff.rgb, vWPos, snow, 1.0);
        float shelter = vCoverage * (1.0 - smoothstep(0.08, 0.92, vHeight));
        if(scanned) {
            vec3 S=-L.sun_dir.xyz;
            float nl=dot(N,S);
            // Wrap back light around a thin blade. Scattered light is already
            // pigment-filtered, unlike the reflected diffuse component.
            vec3 scattered=thinScatter(diff.rgb,nl,dot(-S,V),snow);
            // Close neighbours intercept only the unblocked sun. Keep
            // light transmitted through them coloured, never specular.
            float contactShade=(1.-clamp(vLeafContact.x,0.,1.))*closeLeaf;
            float blocked=sunSh*contactShade;
            sunSh-=blocked;
            passed+=blocked*leafFilter(diff.rgb)*(1.-snow);
            vec3 incident=sunPart*(vec3(sunSh)+passed);
            scatterLight=incident*scattered;
            shadowLight=sunPart*passed*(scattered+diff.rgb*max(0.,nl)*.965);
            // Longitudinal fibres scatter less along the stem than
            // across it. Split the same specular energy between exposed
            // ridges and weathered tissue, fading into the rain film.
            float lobe=leafSpec(N,V,S,along,rough,broad ? 1. : 1.48);
            if(fibreWeight>0.) {
                lobe=mix(lobe,leafSpec(N,V,S,along,ridge,aspect),fibreWeight);
            }
            sunGlint+=sunPart*sunSh*lobe;
            sunPart=incident*max(0.,nl)*.965;
        } else sunPart *= sunSh * (leaf - max(leaf - 1.0, vec3(0.0)) * shelter);
    }

    float contact;
    float visibility = grassVisibility(camDist, contact);
    // The final gather is resolved at opaque depth, even when all
    // bilateral taps miss. Use world-space probes across the whole tuft.
    float giFade = L.ddgi_params.x > 0.0 ? ddgiVolumeFade(vWPos) : 0.0;
    float weight = L.ddgi_params.x * giFade;
    vec3 fill = (scanned ? skyAmbient(N) : skyAmbientUp()) * (vHemi * L.sky_params.y);
    if (weight > 0.0) {
#ifdef GRASS_GI_INST
        vec3 gi = unpackRGB9E5(vGI9);
        if(scanned && camDist<9.) gi=mix(ddgiSampleIrradiance(vWPos,N,V,N),gi,smoothstep(5.,9.,camDist));
#else
        vec3 upN = N;
        vec3 gi = ddgiSampleIrradiance(vWPos, upN, normalize(L.eye_pos.xyz - vWPos), upN);
#endif
        fill = mix(fill, gi * mix(1.0, vHemi, L.ddgi_params.y), weight);
    }
    vec3 ambient = (fill + L.ambient.rgb * (1.0 - L.ddgi_params.w * giFade))
                 * coloredAO(visibility, diff.rgb);
    if (contact > 0.0) ambient *= mix(vec3(1.0), ssilBoost(), contact);

    // Leaves buried inside a clump see less sky. Taper the response
    // towards the open tips and the distant LOD.
    float nearWeight = 1.0 - smoothstep(8.0, 24.0, camDist);
    float exposed = smoothstep(0.02, 0.83, vHeight);
    float skyAccess = mix(0.52, 1.0, exposed) * mix(0.65, 1.0, up);
    ambient *= scanned ? abs(vLeaf.w) : mix(1.0, skyAccess, nearWeight);

    if (gdbg == 9) {
        outColor = vec4(ambient, 1.0);
        return;
    }

    vec3 lamps = dynLightsFoliage(vWPos);
    float sw   = shoreWet(vWPos);
    float wetF = max(clamp(L.rain_params.y, 0.0, 1.0) * rainVis, sw);

    // Sky specular sheen (r_ibl) — additive, after the wet darken (reflected sky, not absorbed).
    // Directional contact and hemispherical occlusion cover the same
    // leaves. Limit sky reflection by the stronger of the two.
    float skySpecAccess=min(abs(vLeaf.w),mix(1.,vLeafContact.y,nearWeight));
    vec3 skySheen = scanned ? leafSky(N,V,rough,skySpecAccess*vHemi)
                         : foliageSkySheen(vWPos,vHemi,wetF,.75,.05);
#ifdef SUN_GRASS
    // Finish material and probe lookups before the ray. Only the three
    // directional terms can change when a nearby blocker is found.
    if (L.shadow_params.w > 0.5 && !gl_HelperInvocation &&
        any(notEqual(sunPart + scatterLight + sunGlint, vec3(0.))) &&
        possibleSunHit((vsmCE.view * vec4(vWPos, 1.0)).xy) &&
        rtOccluded(vWPos, -transpose(mat3(vsmCE.view))[2],
                   vsmCE.zparams.w / vsmCE.zparams.y, 1.0 / vsmCE.zparams.y)) {
        sunPart = scatterLight = sunGlint = vec3(0.);
    }
#endif
    vec3 col = diff.rgb * (ambient + sunPart + lamps);
    vec3 sheen = skySheen + sunGlint;

    // Wet grass: blades open to the rain darken slightly (+ a touch cooler).
    float wet = clamp(L.rain_params.y, 0.0, 1.0) * max(L.rain_params.z, 0.0);
    if (wet > 0.005) {
        float wv = wet * rainVis;
        col *= 1.0 - 0.5 * wv;
        col = mix(col, col * vec3(0.85, 0.92, 1.0), 0.5 * wv);
    }

    col += sheen+scatterLight;

    // SOAKED IS DARK. The sheen alone does not read as wet — it is a grazing-angle
    // highlight, and a reed standing in a river is read by TONE first. Applied
    // after the lighting so it darkens the lit result, which is what water in the
    // blade does: it fills the surface pores and stops them scattering back.
    if (shoreWetDebug()) { outColor = vec4(sw, sw * 0.3, 0.0, 1.0); return; }   // red = wet
    // Wet vegetation is markedly darker than dry — more so than soil, because a
    // film of water on a blade kills the diffuse scatter that makes it look pale.
    col *= 1.0 - 0.65 * sw;
    // ...and then the foam the surge left ON it. Grass at a waterline is where the
    // scum line actually catches, so leaving this to the terrain alone would put the
    // foam under the very blades it hangs off. Lightening the LIT colour rather than
    // an albedo, because that is where this shader's wetness already works.
    float sf = shoreFoam(vWPos);
    if (sf > 0.003) col = mix(col, vec3(0.80, 0.81, 0.78) * (0.35 + 0.65 * vHemi), sf * 0.8);

    // Distance fog (R4).
    float fog = clamp(camDist * L.fog_params.w + L.fog_params.x, 0.0, 1.0);
    col = mix(col, L.fog_color.rgb, fog);

    if (L.ibl_params.w > 0.5) { outColor = vec4(sheen, 1.0); return; }   // r_ibl_debug
    vec4 ptdbg = foliagePointDebug(vWPos);
    if (ptdbg.a > 0.5) { outColor = vec4(ptdbg.rgb, 1.0); return; }
    vec3 guideN=N;
    if(!scanned && dot(plane,plane)>1e-20) guideN=normalize(plane);
    if(dot(guideN,V)<0.) guideN=-guideN;
    float stain = wet>.005 ? .5*wet*rainVis : 0.;
    vec3 guideDiff=diff.rgb*(1.-stain)*mix(vec3(1),vec3(.85,.92,1),stain)*(1.-.65*sw);
    rrWriteGuides(guideN,scanned ? guideRough : mix(.75,.55,wetF),guideDiff,vec3(scanned ? .035 : .04),V);
    outColor = vec4(col, 1.0);
#endif
}
