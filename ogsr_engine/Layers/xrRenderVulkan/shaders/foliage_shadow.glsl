#include "light_atten.glsl"
// xrRenderVulkan — cheap 1-tap dynamic-light shadows for FOLIAGE (grass/trees).
// Foliage is dense/overdrawn, so it samples the spot atlas / point cube ONCE
// (no 3x3 PCF — that lives in shadow_common.glsl for opaque receivers). This
// makes NPCs/props around a campfire or under a lamp cast onto the grass, not
// just the terrain. Uses texture() (implicit LOD) → FRAGMENT stage only, so it
// lives here and NOT in the stage-shared light_ubo.glsl. #include AFTER
// light_ubo.glsl (needs L + uSpotShadow/uPointShadow + spotTileOf/pointCubeOf).
#ifndef FOLIAGE_SHADOW_GLSL
#define FOLIAGE_SHADOW_GLSL

#include "window_spill.glsl"
#include "cluster_lights.glsl"
#include "lamp_receiver.glsl"

float spotShadow1(vec3 wp, float range, int tile)
{
    vec4 c = L.spot_pool_vp[tile] * vec4(wp, 1.0);
    if (c.w <= 0.0) return 1.0;
    vec3 ndc = c.xyz / c.w;
    vec2 uv = ndc.xy * 0.5 + 0.5; uv.y = 1.0 - uv.y;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) return 1.0;
    const vec2 kTileScale = vec2(0.25, 0.5);       // 4 cols, 2 rows
    vec2  tBase = vec2(float(tile & 3), float(tile >> 2)) * kTileScale;
    float tScale = abs(L.spot_flash.w) > 0.01 ? abs(L.spot_flash.w) : 1.0;   // r_spot_scale (shadow_common.glsl)
    vec2 halfTexel = 0.5 / vec2(textureSize(uSpotShadow, 0));
    vec2 extent = kTileScale * tScale;
    vec2 auv = tBase + clamp(uv * extent, halfTexel, extent - halfTexel);
    float f = max(range, 1.0);
    float zRef = lampShadowRef(spotLinZ(ndc.z, f), 0.02);
    float zMap = spotLinZ(textureLod(uSpotShadow, auv, 0.0).r, f);
    return (zRef <= zMap) ? 1.0 : 0.0;
}
#include "point_shadow1.glsl"   // pointShadow1
// One dynamic light's shadow factor for foliage (spot tile OR point cube).
float foliageLightShadow(int i, vec3 wp)
{
    if (L.lights[i].color.w > 0.5) {
        int tile = spotTileOf(i);
        return (tile >= 0) ? spotShadow1(wp, L.lights[i].pos.w, tile) : 1.0;
    }
    int cube = pointCubeOf(i);
    setPointNear(L.lights[i].color.w);
    return (cube >= 0) ? pointShadow1(wp, L.lights[i].pos.xyz, L.lights[i].pos.w, cube) : 1.0;
}

// r_point_debug (L.spot_params.y) overlay for foliage — matches the opaque one
// in shadow_common.glsl so grass/tree blades show the SAME green(lit)/red(shadow)
// as the ground. a>0 = override the blade colour.
vec4 foliagePointDebug(vec3 wp)
{
    if (L.spot_params.y < 0.5) return vec4(0.0);
    int n = int(L.counts.x + 0.5);
    float reach = 0.0, shadow = 1.0;
    for (int i = 0; i < n; ++i) {
        if (L.lights[i].color.w > 0.5) continue;
        int cube = pointCubeOf(i);
        if (cube < 0) continue;
        vec3  dv = L.lights[i].pos.xyz - wp;
        float r  = L.lights[i].pos.w;
        if (dot(dv, dv) >= r * r) continue;
        reach = 1.0;
        setPointNear(L.lights[i].color.w);
        shadow = min(shadow, pointShadow1(wp, L.lights[i].pos.xyz, r, cube));
    }
    if (reach < 0.5) return vec4(0.0);
    return vec4(mix(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), shadow), 1.0);
}

// Dynamic point/spot accumulation for FOLIAGE. Attenuation-only (leaves and
// blades carry no per-pixel normal, so there is no N-L term) + the 1-tap shadow
// above. The opaque receivers use light_shade.glsl::dynLights instead; the beam
// falloff/cone maths is kept in step with it deliberately.

// Pass a zero normal for leaves and blades. Trunks and rigid props sharing
// the tree pass have a real surface, so they take the cosine like the world.
vec3 dynLightsFoliage(vec3 wp, vec3 N)
{
    bool solid = dot(N, N) > 0.0;
    vec3 acc = vec3(0.0);
    if (lampRays()) {
        ivec2 pixel = lampPixel();
        int ci = clusterOfFragment(wp, L.eye_pos.xyz, L.cam_dir.xyz, gl_FragCoord.xy, L.ao_params.xy, L.cluster_params, L.cluster_params2);
        int count = int(clusterGrid[ci]);
        for (int k = 0; k < count; ++k) {
            int i = int(clusterIndex[ci * int(L.cluster_params2.w) + k]);
            float factor = lampFactor(i, pixel);
            if (factor == 0.0) continue;
            ClusterLight lamp = clusterLights[i];
            vec3 ld; float d, ndl;
            float att = dynLightAtten(lamp.pos, lamp.color, lamp.dir, wp, N, ld, d, ndl) * factor;
            vec3 tint = lamp.color.rgb;
            if (lamp.color.w > 0.5) tint *= lampBeam(i, lamp.pos, lamp.dir, wp);
            acc += tint * (att * (solid ? max(ndl, 0.0) : 0.7));
        }
        return max(acc, vec3(0.0));
    }
    int n = int(L.counts.x + 0.5);
    for (int i = 0; i < n; ++i) {
        vec3 ld; float d, ndl;
        float att = dynLightAtten(L.lights[i].pos, L.lights[i].color, L.lights[i].dir,
                                  wp, N, ld, d, ndl);
        if (solid) att *= max(ndl, 0.0);
        if (att <= 0.0) continue;
        // Dynamic shadow (spot tile / point cube): NPCs/props around a campfire or
        // under a lamp cast onto the foliage, not just the terrain.
        att *= foliageLightShadow(i, wp);
        int cube = pointCubeOf(i);
        setPointNear(L.lights[i].color.w);
        if (cube >= 0 && L.sun_color.w == 0.0) att += windowSpillF(wp, L.lights[i].pos, cube, d, winLamp[i].z, L.rain_vp, L.hemi_color.rgb + 0.25 * L.sun_color.rgb);
        vec3 tint = L.lights[i].color.rgb;
        if (L.lights[i].color.w > 0.5) tint *= spotCookie(i, wp);
        acc += tint * (solid ? att : att * 0.7);
    }
    return acc;
}

vec3 dynLightsFoliage(vec3 wp) { return dynLightsFoliage(wp, vec3(0.0)); }

#endif // FOLIAGE_SHADOW_GLSL
