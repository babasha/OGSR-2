// xrRenderVulkan - shared dynamic-light shading (point/spot, clustered or UBO
// fallback). Was copy-pasted into world_lmap / world_terrain / world_vlit.
// #include AFTER light_ubo.glsl, shadow_common.glsl (spot/pointShadowF) AND
// cluster_lights.glsl (clusterOfFragment + the SSBOs); after world_variants.glsl
// when the shader has the world variants (SPEC_LAMPSH), otherwise the lamp
// shadow lookups are always compiled in (skinned).
#ifndef LIGHT_SHADE_GLSL
#define LIGHT_SHADE_GLSL

#include "window_spill.glsl"

#include "lamp_receiver.glsl"
#include "light_atten.glsl"   // dynLightAtten — falloff/cone/N.L, shared with the RT world

#ifdef LAMP_OWN_RAY
// r_sample_lamps 2 for a surface that is not in the prepass depth but can trace: the
// visibility stored for its pixel and its tile is that of what stands behind it.
bool rtOccluded(vec3 o, vec3 d, float tmin, float tmax);   // rt_shade.glsl, included later
float lampOwnRay(ClusterLight lamp, vec3 wp, vec3 face)
{
    vec3 to = lamp.pos.xyz - wp;
    if (lampFlame(lamp.color, lamp.dir)) to.y += lamp.dir.y - 100.0;   // the middle of the flame
    float dist = max(length(to), 1e-3), end = lampRayLength(dist, lamp.color, lamp.dir);
    if (dist >= lamp.pos.w) return 0.0;
    return end <= 0.01 || !rtOccluded(wp + 0.004 * normalize(face), to / dist, 0.002, end) ? 1.0 : 0.0;
}
#endif

#ifdef WORLD_VARIANTS_GLSL
#ifdef TORCH_IN_SUN_MASK   // world and terrain: with lamp_terrain.y set the sun mask holds the torch's shadow and cookie
#define LAMP_SHADOWS (SPEC_LAMPSH && L.lamp_terrain.y < 0.5)
#else
#define LAMP_SHADOWS SPEC_LAMPSH
#endif
#else
#define LAMP_SHADOWS true
#endif

#if defined(WORLD_FLAT) || defined(TERRAIN_FLAT)
// 10-09 (Switch, r_flash_mask): the flashlight's shadow x cookie, resolved once per 2x2 into the half-res sun mask's A
// (nx_sunmask.frag) -- the texel whose stored depth is closest to this pixel's, the same pick as nxSunMaskShadow. The
// R1 statics/terrain then shade the torch on the LIGHT variant: the LAMPSH lookups cost them 1-2 ms (v281).
float torchFromMask()
{
    const vec2 uv = gl_FragCoord.xy * 0.5 / vec2(textureSize(uVsmMask, 0));
    const vec4 a  = textureGather(uVsmMask, uv, 3);
    const vec4 dz = abs(textureGather(uVsmMask, uv, 2) - vec4(gl_FragCoord.z));
    float best = dz.x, t = a.x;
    if (dz.y < best) { best = dz.y; t = a.y; }
    if (dz.z < best) { best = dz.z; t = a.z; }
    if (dz.w < best) { t = a.w; }
    return t;
}
#endif

// Shade ONE dynamic point/spot light: linear-squared falloff, N.L diffuse, smooth
// spot cone, + the two shadow-budget lights' shadow maps & cookie. Fields are
// passed in so this serves BOTH the UBO array (fallback) and the clustered SSBO.
// gi = the light's GLOBAL index (for the shadow picks).
vec3 shadeDynLight(vec4 lpos, vec4 lcol, vec4 ldir, vec3 wp, vec3 N, vec3 face, int gi, int sIdx, int pIdx)
{
    // Falloff + cone + wrapped N·L → light_atten.glsl, shared with the RT world so
    // the bounce agrees with the light it is a bounce of. Everything below this
    // line is the part that needs shadow maps, which the probe pass replaces with
    // a shadow RAY.
    vec3  ld;
    float d, ndl;
    float att = dynLightAtten(lpos, lcol, ldir, wp, N, ld, d, ndl);
    if (att <= 0.0) return vec3(0.0);
    // A smooth shading normal must not admit a reflector through the back
    // of an opaque triangle. The shadow map cannot reject the receiver itself.
    if (lcol.w < 0.0 && dot(face, ld) < 0.0) return vec3(0.0);
    vec3 tint = lcol.rgb;
#ifdef SKINNED_PROP_LIGHT
    // Use the same falloff, spotlight cookie and shadow visibility as diffuse.
    // Window spill is indirect and contributes no point-source glint.
    float glint = propLampSpec(N, wp, ld);
#endif
    if (!LAMP_SHADOWS) {   // no lamp has a map or cookie this frame -- or the torch's are in the sun mask
#if defined(WORLD_FLAT) || defined(TERRAIN_FLAT)
        if (gi == sIdx && L.lamp_terrain.y > 0.5) att *= torchFromMask();
#endif
#ifdef SKINNED_PROP_LIGHT
        propHighlights += tint * (att * glint);
#endif
        return tint * (att * max(ndl, 0.0));
    }
    if (lcol.w > 0.5) {
        // Spot shadow POOL: every pooled spot samples its own atlas tile —
        // several headlights/searchlights + the flashlight all shadow at once.
        int tile = spotTileOf(gi);
        if (tile >= 0) {
            att *= spotShadowF(wp, lpos.w, tile);
#if !defined(WORLD_FLAT) && !defined(TERRAIN_FLAT)
            if (L.sun_color.w == 0.0 && att > 0.0 && ndl > 0.0)
                att *= 1.0 + WINDOW_SPOT_EXTRA * windowEntryF(wp, winLamp[gi].x, L.rain_vp);
#endif
        }
        tint *= spotCookie(gi, wp);
    }
    else {
        // Point shadow POOL: a pooled point samples its own cube.
        int cube = pointCubeOf(gi);
        if (cube >= 0) {
            setPointNear(lcol.w);
            float vis = pointShadowF(wp, lpos.xyz, lpos.w, cube);
#if !defined(WORLD_FLAT) && !defined(TERRAIN_FLAT)
            // Unlike diffuse spill into the yard, entry is direct light:
            // keep the cube visibility, including the shadow of the sill.
            if (L.sun_color.w == 0.0 && vis > 0.0 && ndl > 0.0)
                att += WINDOW_POINT_EXTRA * windowEntryF(wp, winLamp[gi].x, L.rain_vp) * windowFalloff(d, lpos.w);
#endif
            float response = max(N.y, ndl * vis);
            float spill = L.sun_color.w == 0.0 && response > 0.0 ? windowSpillF(wp, lpos, cube, d, winLamp[gi].z, L.rain_vp, L.hemi_color.rgb + 0.25 * L.sun_color.rgb) : 0.0;
#ifdef SKINNED_PROP_LIGHT
            propHighlights += tint * (att * vis * glint);
#endif
            return tint * (att * vis * max(ndl, 0.0) + spill * response);
        }
    }
#ifdef SKINNED_PROP_LIGHT
    propHighlights += tint * (att * glint);
#endif
    return tint * (att * max(ndl, 0.0));
}

// Dynamic light accumulation. Clustered (r_clustered): iterate only the froxel's
// lights from the SSBO. Fallback: the per-fragment loop over the UBO's 16.
// skip = lights[0..15] to leave out (bit i = light i); the terrain passes
// L.lamp_terrain.x, everything else 0 (folds away).
vec3 dynLightsSkip(vec3 wp, vec3 N, uint skip)
{
    vec3 face = vec3(0.0);
#ifdef WORLD_VARIANTS_GLSL
    // Take derivatives before the divergent cluster walk. Orient to the
    // viewed side regardless of winding. Particle sprites have no solid face.
    face = cross(dFdx(wp), dFdy(wp));
    if (dot(face, L.eye_pos.xyz - wp) < 0.0) face = -face;
#endif
#ifdef LAMP_VERTEX_FACE
    // A head is some hundred flat triangles under a smooth normal. Asked one by one
    // whether they face the lamp, they go dark whole, as hard-edged patches on a cheek.
    face = lampFace;
#endif
    int sIdx = int(L.shadow_params.x);
    int pIdx = int(L.shadow_params.y);
    vec3 acc = vec3(0.0);
    if (L.cluster_params.w > 0.5) {
        bool rays = lampRays();
        ivec2 pixel = rays ? lampPixel() : ivec2(0);
        bool sampled = !rays && L.cluster_params.w < 1.0;
        uint record = 0u;
        if (sampled) {
            ivec4 grid = ivec4(L.cluster_params2);
            ivec2 extent = ivec2(round(1.0 / L.ao_params.xy));
            ivec2 px = clamp(ivec2(gl_FragCoord.xy * L.ao_params.xy * vec2(extent)), ivec2(0), extent - 1);
            record = clusterIndex[grid.x * grid.y * grid.z * grid.w + px.y * extent.x + px.x];
        }
        int ci  = clusterOfFragment(wp, L.eye_pos.xyz, L.cam_dir.xyz, gl_FragCoord.xy, L.ao_params.xy, L.cluster_params, L.cluster_params2);
        int mxp = int(L.cluster_params2.w);
        int cnt = int(clusterGrid[ci]);
        for (int k = 0; k < cnt; ++k) {
            int gi = int(clusterIndex[ci * mxp + k]);
            if (gi < 16 && ((skip >> uint(gi)) & 1u) != 0u) continue;
            ClusterLight lamp = clusterLights[gi];
            if (rays) {
                // The ray left the triangle, not the normal map.
                if (dot(face, lamp.pos.xyz - wp) < 0.0) continue;
#ifdef LAMP_OWN_RAY
                float factor = lampOwnRay(lamp, wp, face);
#else
                float factor = lampFactor(gi, pixel);
#endif
                if (factor == 0.0) continue;
                lamp.color.rgb *= factor;
                if (lamp.color.w > 0.5) lamp.color.rgb *= lampBeam(gi, lamp.pos, lamp.dir, wp);
            }
            if (sampled && spotTileOf(gi) < 0 && pointCubeOf(gi) < 0) {
                if (record == 0u || uint(gi) != (record & 255u)) continue;
                lamp.color.rgb *= uintBitsToFloat(record & 0xffffff00u);
            }
            acc += shadeDynLight(lamp.pos, lamp.color, lamp.dir, wp, N, face, gi, sIdx, pIdx);
        }
        if (rays) acc = max(acc, vec3(0.0));
    } else {
        int n = int(L.counts.x + 0.5);
        for (int i = 0; i < n; ++i) {
            if (((skip >> uint(i)) & 1u) != 0u) continue;
            acc += shadeDynLight(L.lights[i].pos, L.lights[i].color, L.lights[i].dir, wp, N, face, i, sIdx, pIdx);
        }
    }
    return acc;
}

vec3 dynLights(vec3 wp, vec3 N)        { return dynLightsSkip(wp, N, 0u); }
// The terrain: lamps standing in another sector than the ground above them (a basement
// lamp under the village) are left out -- the CPU decides that once per lamp.
vec3 dynLightsTerrain(vec3 wp, vec3 N) { return dynLightsSkip(wp, N, uint(L.lamp_terrain.x + 0.5)); }

#endif // LIGHT_SHADE_GLSL
