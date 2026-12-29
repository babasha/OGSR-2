#version 460
#ifdef FOG_RAY
#extension GL_EXT_ray_query : require
layout(set=1,binding=0) uniform accelerationStructureEXT fogScene;
#endif
#extension GL_GOOGLE_include_directive : require
#include "vsm_common.glsl"   // VSM clipmap math (vsmSelect/vsmPageIndex) for the smooth atlas occlusion
#include "froxel.glsl"        // exp-Z slice <-> view-Z mapping (shared with tonemap + particle probe)
#include "shadow_math.glsl"   // spotLinZ/cascTap — set-agnostic, shared with shadow_common.glsl
#include "gi_sh.glsl"         // the froxel GI field: what its two images mean, and the phase integral
// xrRenderVulkan — froxel volumetric INJECTION (vk_volumetrics, P1).
//
// One thread per froxel. Reconstruct the froxel's world position from the camera
// basis (DeriveProjTerms scheme — camDir + right*tanX*ndc.x + top*tanY*ndc.y,
// scaled by the exponential view-Z), evaluate height/base fog density, then the
// sun in-scatter = Henyey-Greenstein phase * cascade sun-shadow * sun colour
// (+ a flat sky-ambient fill), all * density. Output: rgb = in-scatter,
// a = extinction (= density). vol_integrate then marches Z over this.
//
// Occlusion = the sun CASCADE maps (cascSample/cascTap ported from
// world_lmap.frag) — the r_vsm-OFF path + the permanent fallback. VSM-atlas
// sampling is the P4 upgrade.

layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;


#include "vol_params.glsl"   // Vol UBO (set 0 b0) — matches VK::Volumetrics::VolUBO

layout(set = 0, binding = 1) uniform sampler2D uShadowNear; // cascade 0
layout(set = 0, binding = 2) uniform sampler2D uShadowC1;   // cascade 1
layout(set = 0, binding = 3) uniform sampler2D uShadow;     // far cached map
layout(set = 0, binding = 4, rgba16f) uniform writeonly image3D uScatter;
layout(set = 0, binding = 5) uniform sampler2D uRainMap;    // top-down statics depth (sky visibility)
layout(set = 0, binding = 6) uniform sampler3D uHistory;    // prev frame's blended scatter (temporal)
// VSM static atlas occlusion (smooth, no cache tick) — gated by gridParams.w.
layout(set = 0, binding = 7) uniform sampler2D uVsmAtlas;   // static VSM atlas (opaque + trees)
layout(set = 0, binding = 8) readonly buffer VsmPageTable { uint vsmPageTable[]; }; // virtual page → atlas slot
layout(set = 0, binding = 9) uniform VsmClipmap {
    mat4 view;                 // world → sun light space
    vec4 level[VSM_LEVELS];    // xy = level origin (light XY of texel 0,0), z = extent (m)
    vec4 zparams;              // x = zNear, y = 1/(zFar-zNear), z = depth bias
    vec4 grassFade;
    mat4 fogView;
    vec4 fogField;
} vsmC;
// binding 10 — RESERVED hole (was the dedicated fog sun-shadow, removed 12-08-2026).
// Not declared here on purpose: the C++ side still BINDS it (the set layout list is
// positional, so removing the slot would renumber 11..19), and a bound descriptor
// that no shader declares is perfectly legal.
layout(set = 0, binding = 11) uniform sampler2D   uSpotShadow;  // spot (flashlight) shadow — occlude the fog cone
layout(set = 0, binding = 12) uniform samplerCubeArray uPointShadow; // point shadow cube POOL
layout(set = 0, binding = 13) uniform sampler3D   uSmokeMedia;  // Stage-1 VMS: splatted+resolved smoke (rgb=albedo, a=density)
// DYNAMIC VSM atlas (NPC / grass / near wind-swaying trees, re-rendered per frame).
// Without it the fog only saw the STATIC atlas — every caster inside the wind-hybrid
// radius (~40 m) simply DID NOT EXIST for the god rays: sun shafts pushed straight
// through near tree crowns and trunks. Same demand-page table as the resolve.
layout(set = 0, binding = 14) uniform sampler2D uVsmAtlasDyn;
layout(set = 0, binding = 15) readonly buffer VsmPageTableDyn { uint vsmPageTableDyn[]; };
layout(set = 0, binding = 16) readonly buffer VsmDynUsed      { uint vsmDynUsed[]; };  // dyn slot -> has-caster flag (skip empty pages)
// PREVIOUS frame's scene depth (inject runs BEFORE this frame's prepass, so last
// frame's depth is still intact in the attachment) — DEPTH REJECTION: a froxel
// whose centre lies BEHIND the opaque geometry of its own view column is invisible,
// yet its in-scatter leaks onto walls via the trilinear volume fetch (slice spans
// the wall → the sunlit-outdoors half glows THROUGH it). Reprojected via
// prevViewProj (the same transform the temporal blend uses).
layout(set = 0, binding = 17) uniform sampler2D uSceneDepthPrev;
#include "vol_depth.glsl"
layout(set = 0, binding = 18) uniform sampler2D uTerrainH;   // baked TERRAIN height (ground anchor)
// GRASS CANOPY field, baked once per level from the level's own detail-slot grid:
// R = canopy height (× canopy.y metres), G = coverage 0..1. See BakeGrassCanopy.
layout(set = 0, binding = 19) uniform sampler2D uCanopy;
// STEP 6 — the GI field resampled into THIS frustum (vk_gi_froxel). Same normalised
// frustum coordinates as this grid, at half its resolution in every axis, so a
// froxel reads its own air with one trilinear tap. rgb of L0 = mean radiance,
// a = the field weight (0 outside the probe volume → keep the analytic fill);
// rgb of L1 = the directional band. See gi_sh.glsl for what the numbers mean.
layout(set = 0, binding = 20) uniform sampler3D uGiL0;
layout(set = 0, binding = 21) uniform sampler3D uGiL1;
layout(set = 0, binding = 25, rgba16f) uniform writeonly image3D uSmokeLit;   // uScatter + torches

// UNITS. A surface here shines albedo * light * NdL with no 1/PI, so a sun or lamp colour
// is irradiance / PI. Air scatters irradiance * phase, hence PI at the sun and the lamps.
// The GI field already is radiance and needs none.
const float PI = 3.14159265;

#include "sample_lamp.glsl"
#include "vol_medium.glsl"

// --- Sun shadow, R4 cascade scheme (ported from world_lmap.frag) -------------
// cascTap → shadow_math.glsl (included at the top). cascSample below is
// deliberately NOT the shared one: the fog wants a WIDE, soft penumbra.
float cascSample(sampler2D smap, mat4 vp, vec3 wp, float bias_)
{
    vec3 n = (vp * vec4(wp, 1.0)).xyz;          // ortho → already NDC
    vec2 uv = n.xy * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;
    if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99 || n.z <= 0.0 || n.z >= 1.0)
        return -1.0;
    float ref = n.z - bias_;
    // WIDE 3x3 PCF (spacing = r_vol_soft texels): a SOFT penumbra. The fog doesn't
    // need crisp shadows — a soft shadow makes the foliage dapple a gentle gradient
    // instead of sharp speckles, so the cascade cache TICK (sun creep) barely shows.
    vec2  tx  = (1.0 / vec2(textureSize(smap, 0))) * max(V.zParams.w, 0.5);
    float s = 0.0;
    for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx)
        s += cascTap(smap, uv + vec2(float(dx), float(dy)) * tx, ref);
    return s * (1.0 / 9.0);
}
// VSM atlas occlusion (port of vsm_resolve sampleVSM — STATIC atlas + the DYNAMIC
// atlas on pages with binned casters):
// world → light → clipmap level → page → atlas slot → 3x3 PCF depth compare. The
// VSM updates SMOOTHLY per frame (no cascade cache TICK) → stable shafts. Returns
// lit 1..0, or -1.0 when this point has NO resident VSM page → caller falls back to
// the cascade (covers off-screen gaps in the view-dependent VSM).
#define SUN_FOG
#define SUN_CLIP vsmC
layout(set=0, binding=26) readonly buffer SunField { uint sunDepth[]; };
#define SUN_TABLE sunDepth
#include "sun_field.glsl"

float sampleVSMStatic(vec3 wp)
{
    vec3 lp = (vsmC.view * vec4(wp, 1.0)).xyz;
    vec2 luv; ivec2 page;
    int  L = vsmSelect(lp.xy, vsmC.level, luv, page);
    if (L < 0) return -1.0;                       // outside the clipmap → cascade fallback
    // Coarser-level fallback (mirrors vsm_resolve): the throttle LOD bias marks pages
    // coarser and the dirty budget can unmap one for a frame — walk up before giving
    // the froxel to the cascade path. Steady state exits on the first iteration.
    uint slot = VSM_UNMAPPED;
    for (; L < VSM_LEVELS; ++L) {
        vec2 t = (lp.xy - vsmC.level[L].xy) / vsmC.level[L].z;
        page   = clamp(ivec2(floor(t * float(VSM_PAGES_AXIS))), ivec2(0), ivec2(VSM_PAGES_AXIS - 1));
        slot   = vsmPageTable[vsmPageIndex(L, page)];
        if (slot < uint(VSM_MAX_PHYS_S)) { luv = t; break; }
    }
    if (L >= VSM_LEVELS) return -1.0;              // page not resident → cascade fallback

    // DYNAMIC atlas page at the same virtual index (near wind-trees / NPC / grass) —
    // only pages a caster actually binned into (dynUsed) pay the extra taps.
    uint slotD = vsmPageTableDyn[vsmPageIndex(L, page)];
    bool hasD  = slotD < uint(VSM_MAX_PHYS) && vsmDynUsed[slotD] != 0u;

    vec2  pageLocal = luv * float(VSM_PAGES_AXIS) - vec2(page);
    vec2  base  = vec2(float(slot % uint(VSM_ATLAS_W_S)), float(slot / uint(VSM_ATLAS_W_S)));
    vec2  baseD = vec2(float(slotD % uint(VSM_ATLAS_W)), float(slotD / uint(VSM_ATLAS_W)));
    float zHere = (lp.z - vsmC.zparams.x) * vsmC.zparams.y;
    // AIR bias (air.w, r_vol_vsm_bias; 0 = legacy). A froxel is in the air — there
    // is NO self-shadow acne to hide, so it doesn't need the surface receivers' 0.6 m
    // terrain slack. That slack lit a 0.6 m shell of fog BEHIND every occluder, i.e.
    // straight through thin roofs / trunks / walls. A tight bias only needs to cover
    // the D16 quantization (~3 cm) + the write-side raster bias.
    float bias  = (V.air.w > 0.0) ? V.air.w : vsmC.zparams.z;
    float biasD = vsmC.zparams.w;
    const vec2  dim   = vec2(float(VSM_ATLAS_W_S), float(VSM_ATLAS_H_S));
    const vec2  dimD  = vec2(float(VSM_ATLAS_W),   float(VSM_ATLAS_H));
    const float tp    = 1.0 / float(VSM_PAGE_SIZE);
    const float inset = 0.5 * tp;
    float lit = 0.0;
    for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
        vec2 pl = clamp(pageLocal + vec2(float(dx), float(dy)) * tp, vec2(inset), vec2(1.0 - inset));
        float occ = texture(uVsmAtlas, (base + pl) / dim).r;
        bool  sh  = (zHere - bias > occ);
        if (hasD && !sh)
            sh = (zHere - biasD > texture(uVsmAtlasDyn, (baseD + pl) / dimD).r);
        lit += sh ? 0.0 : 1.0;
    }
    return lit * (1.0 / 9.0);
}

// (sampleFogShadow lived here — REMOVED 12-08-2026 with the dedicated fog sun-shadow
// map it read. Sun occlusion now comes from the VSM atlas, falling back to the
// cascades. Binding 10 is a reserved hole; see vk_volumetrics.cpp.)


// Occlusion-source tag of the LAST sunShadow call (leak forensics, r_vol_debug 4):
// 0 = cascade / fog-shadow path, 1 = VSM atlas hit, 2 = VSM page miss -> skyVis.
int g_occSrc = 0;

float sunShadow(vec3 worldPos, float sky)
{
    // Occlusion source (gridParams.w): 1 = VSM atlas, 0 = cascade. (Mode 2, the
    // dedicated per-frame fog shadow, was removed 12-08-2026.) Cascades are current only outside VSM mode.
    float mode = V.gridParams.w;
    if (mode > 0.5) {
        float v = sampleVSMStatic(worldPos);
        g_occSrc = (v >= 0.0) ? 1 : 2;
        return (v >= 0.0 ? v : sky) * nearSun((vsmC.fogView * vec4(worldPos, 1.0)).xyz, 0.0);
    } else {
        g_occSrc = 0;
    }
    // Smaller bias than the surface receivers: a froxel is in AIR (no self-shadow
    // acne to hide), so a tight bias just reduces light leaking THROUGH walls.
    float s = cascSample(uShadowNear, V.sun_near_vp, worldPos, 0.00015);
    if (s >= 0.0) return s;
    s = cascSample(uShadowC1, V.sun_c1_vp, worldPos, 0.00025);
    if (s >= 0.0) return s;

    vec4 c = V.sun_vp * vec4(worldPos, 1.0);
    if (c.w <= 0.0) return sky;
    vec3 ndc = c.xyz / c.w;
    vec2 uv = ndc.xy * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) return sky;
    float ref = ndc.z - 0.0008;
    return cascTap(uShadow, uv, ref);
}

// Sky visibility (top-down statics depth): 1 = open to the sky, 0 = under a roof.
// Occludes the unconditional ambient term so the air inside a building doesn't glow
// with outdoor haze (the sun beam through the window still lights via the cascade).
float skyVis(vec3 wp, out bool covered)
{
    vec3 n = (V.rain_vp * vec4(wp, 1.0)).xyz;   // ortho → already NDC
    vec2 uv = n.xy * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;
    covered = all(greaterThanEqual(uv, vec2(0))) && all(lessThanEqual(uv, vec2(1))) && n.z > 0.0 && n.z < 1.0;
    if (!covered)
        return 1.0;                              // outside the map = open sky
    float ref = n.z - 0.002;
    vec2  px  = 1.0 / vec2(textureSize(uRainMap, 0));
    return 0.25 * (cascTap(uRainMap, uv + vec2(-0.5, -0.5) * px, ref)
                 + cascTap(uRainMap, uv + vec2( 0.5, -0.5) * px, ref)
                 + cascTap(uRainMap, uv + vec2(-0.5,  0.5) * px, ref)
                 + cascTap(uRainMap, uv + vec2( 0.5,  0.5) * px, ref));
}

// Spot shadow POOL — 3x3 PCF in the light's own atlas tile (4x2 of 1024², see
// shadow_common.glsl), LINEAR-depth compare with a world epsilon. Occludes the
// fog cone of EVERY pooled spot so beams stop at walls / grass cuts them.
// spotLinZ → shadow_math.glsl (included at the top).
float spotShadowF(vec3 wp, float range, int tile)
{
    vec4 c = V.spot_pool_vp[tile] * vec4(wp, 1.0);
    if (c.w <= 0.0) return 1.0;
    vec3 ndc = c.xyz / c.w;
    vec2 uv = ndc.xy * 0.5 + 0.5; uv.y = 1.0 - uv.y;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z > 1.0) return 1.0;
    float f    = max(range, 1.0);
    float zRef = lampShadowRef(spotLinZ(ndc.z, f), 0.02);
    const vec2 kTileScale = vec2(0.25, 0.5);
    vec2  texel = 1.0 / vec2(textureSize(uSpotShadow, 0));
    vec2  tBase = vec2(float(tile & 3), float(tile >> 2)) * kTileScale;
    vec2  tMin  = tBase + texel * 1.5;
    vec2  tMax  = tBase + kTileScale * V.sampleFrame.w - texel * 1.5;
    vec2  auv   = tBase + uv * (kTileScale * V.sampleFrame.w);
    float sum = 0.0;
    for (int y = -1; y <= 1; ++y)
    for (int x = -1; x <= 1; ++x)
        sum += (zRef <= spotLinZ(texture(uSpotShadow, clamp(auv + vec2(x, y) * texel, tMin, tMax)).r, f)) ? 1.0 : 0.0;
    return sum * (1.0 / 9.0);
}
#include "point_shadow1.glsl"   // pointShadow1: the point POOL, 1 tap

// Reuse surface clusters and the common source profile.
#define CLUSTER_SET 0
#define CLUSTER_LIGHT_BINDING 22
#include "cluster_lights.glsl"
#include "light_atten.glsl"
#include "lamp_tiles.glsl"
// A flame has no point its light comes from: the air inside it is lit from all round, and only
// as strongly as the volume allows. 1/r^2 averaged over the flame (FlameOf) and over this slice.
// The height is a sum over its axis; the disc is a core of half its radius, exact on the axis,
// where the mean of 1/r over the disc is 2/radius. mean = where the light comes from; shorter
// than a unit vector where it comes from many sides.
float flameLight(vec3 toLamp, vec4 dir, vec3 viewDir, vec2 segment, out vec3 mean)
{
    const int parts = 8;
    float core2 = 0.25 * dir.x * dir.x + 1e-6, sum = 0.0;
    mean = vec3(0.0);
    for (int i = 0; i < parts; ++i) {
        vec3 to = toLamp;
        to.y += dir.y - 100.0 + dir.z * ((2.0 * float(i) + 1.0) / float(parts) - 1.0);
        float axis = dot(to, viewDir), d2 = dot(to, to);
        float b = sqrt(max(d2 - axis * axis, 0.0) + core2);
        vec2  angle = atan((segment - axis) / b);
        float part = (angle.y - angle.x) / b;
        sum  += part;
        mean += to * (part / sqrt(d2 + core2));
    }
    mean /= max(sum, 1e-9);
    return sum / (float(parts) * (segment.y - segment.x));
}

vec3 localLights(vec3 world, vec3 viewDir, vec2 uv, vec2 segment)
{
    bool clustered = V.lightParams.w < 0.0;
    int ci = clusterOfFragment(world, V.camPos.xyz, V.camDir.xyz, uv, vec2(1), V.lightParams, V.clusterDims);
    int n = clustered ? int(clusterGrid[ci]) : int(V.lightParams.w);
    vec3 acc = vec3(0);
#ifdef FOG_RAY
    vec3 selected = vec3(0), direction = vec3(0);
    float total = 0.0, distanceToLight = 0.0;
    // A float hash over (slice + frame) picks rare, dim lights too often.
    uvec3 cell = gl_GlobalInvocationID;
    uint seed = wrcMix(cell.x + cell.y * 65536u) ^ wrcMix(uint(V.sampleFrame.x));
#endif
    for (int k = 0; k < n; ++k) {
        int i = k;
        ClusterLight l;
        if (clustered) {
            i = int(clusterIndex[ci * int(V.clusterDims.w) + k]);
            l = clusterLights[i];
        } else {
            l = ClusterLight(V.fallback[i].pos, V.fallback[i].color, V.fallback[i].dir);
        }
        int tile = V.shadowSlot[i >> 2][i & 3];
        if (tile < -1) continue;   // a torch: lights surfaces, not the air
        vec3 ld;
        float dist, ndl;
        float att = dynLightAtten(l.pos, l.color, l.dir, world, vec3(0), ld, dist, ndl);
        if (att <= 0.0) continue;
        // Integrate the finite inverse-square core along this logarithmic slice.
        // Keep the sampled profile, visibility and phase. Outside the adjacent
        // slices use the usual jittered estimate. A tube has no such core.
        float radius = lampRadius(l.color, l.dir);
        vec3 from = ld;
        if (lampFlame(l.color, l.dir) && dist <= segment.y - segment.x + 8.0 * max(l.dir.x, l.dir.z)) {
            att *= max(dist*dist + radius*radius, 1e-6) * flameLight(ld * dist, l.dir, viewDir, segment, from);
        } else if (dist <= segment.y - segment.x && l.color.w > -2.5) {
            vec3 delta = l.pos.xyz - world;
            float axis = dot(delta, viewDir);
            vec3 offset = delta - axis * viewDir;
            float b = sqrt(max(1e-6, dot(offset, offset) + radius * radius));
            vec2 angle = atan((segment - axis) / b);
            att *= (dist*dist + radius*radius) * (angle.y-angle.x) / (b*(segment.y-segment.x));
        }
        if (tile < 0) {
#ifdef FOG_RAY
            vec3 radiance = l.color.rgb * (att * dualLobe(dot(viewDir, from), V.fog.w, V.fog4.y, V.fog4.z));
            float weight = dot(radiance, vec3(0.2126, 0.7152, 0.0722));
            if (weight > 0.0) {
                uint key = wrcMix(seed ^ wrcMix(cell.z + uint(k) * 65536u));
                if (takeLamp(weight, total, key)) {
                    selected = radiance / weight;
                    direction = ld;
                    distanceToLight = lampRayLength(dist, l.color, l.dir);
                    if (lampFlame(l.color, l.dir)) {
                        vec3 to = ld * dist + lampFlamePoint(l.dir, vec3(wrcMix(key) & 0xffffu, wrcMix(key + 1u) & 0xffffu, wrcMix(key + 2u) & 0xffffu) / 65535.0);
                        distanceToLight = max(0.0, length(to) + l.dir.w);
                        direction = normalize(to);
                    }
                }
            }
#endif
            continue;
        } else if (l.color.w > 0.5) {
            att *= spotShadowF(world, l.pos.w, tile);
        } else {
            setPointNear(l.color.w);
            att *= pointShadow1(world, l.pos.xyz, l.pos.w, tile);
        }
        acc += l.color.rgb * (att * dualLobe(dot(viewDir, from), V.fog.w, V.fog4.y, V.fog4.z));
    }
#ifdef FOG_RAY
    // Weighted reservoir: P(i) = weight(i) / total.
    if (total > 0.0 && distanceToLight <= 0.002) return acc + selected * total;
    if (total > 0.0) {
        rayQueryEXT q;
        rayQueryInitializeEXT(q, fogScene, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullNoOpaqueEXT,
                              0xff, world, 0.0, direction, distanceToLight - 0.001);
        while (rayQueryProceedEXT(q)) {}
        if (rayQueryGetIntersectionTypeEXT(q, true) != gl_RayQueryCommittedIntersectionNoneEXT) return acc;
    }
    acc += selected * total;
#endif
    return acc;
}

// The grid runs for the smoke alone (r_vol 0): what the puffs read is the air plus the torches, which
// the air itself leaves out. Outside the history, or the beam would trail behind a turning hand.
// Isotropic and in the units of the probe, as torchOnSmoke (particle.frag.glsl) does it for each pixel.
void storeSmokeLit(ivec3 id, vec4 air, vec3 wp)
{
    if (V.sampleFrame.y < 65536.0) return;
    vec3 sum = vec3(0.0);
    for (uint left = (uint(V.sampleFrame.y) & 0xffffu) | uint(V.sampleFrame.z) << 16; left != 0u; left &= left - 1u) {
        int i = findLSB(left);
        ClusterLight l;
        if (V.lightParams.w < 0.0) l = clusterLights[i];
        else l = ClusterLight(V.fallback[i].pos, V.fallback[i].color, V.fallback[i].dir);
        vec3 ld;
        float dist, ndl;
        float att = dynLightAtten(l.pos, l.color, l.dir, wp, vec3(0), ld, dist, ndl);
        if (att > 0.0) sum += l.color.rgb * (att * spotShadowF(wp, l.pos.w, -3 - V.shadowSlot[i >> 2][i & 3]));
    }
    float a = max(air.a, 6e-5);   // the puff divides by it
    imageStore(uSmokeLit, id, vec4(min(air.rgb + sum * (0.25 / PI * a), vec3(16384.0)), a));
}

// Stage-2: smoke media density at an arbitrary WORLD point (inverse of the splat/inject
// froxel basis — same math as vol_splat). 0 outside the grid frustum. Used to march
// optical depth toward the sun for smoke self-shadow.
float smokeDensityAt(vec3 wpos)
{
    vec3  rel = wpos - V.camPos.xyz;
    float vz  = dot(rel, V.camDir.xyz);
    if (vz <= V.zParams.x || vz >= V.zParams.y) return 0.0;
    float ndcx = dot(rel, V.camRightT.xyz) / (vz * dot(V.camRightT.xyz, V.camRightT.xyz));
    float ndcy = dot(rel, V.camTopT.xyz)   / (vz * dot(V.camTopT.xyz,   V.camTopT.xyz));
    if (abs(ndcx) > 1.0 || abs(ndcy) > 1.0) return 0.0;
    vec2  smuv = vec2(ndcx * 0.5 + 0.5, (1.0 - ndcy) * 0.5);
    float smw  = Froxel_SliceFromViewZ(vz, V.zParams.x, V.zParams.z);
    return texture(uSmokeMedia, vec3(smuv, smw)).a;
}

// The HUD WEAPON writes into this same depth buffer, at arm's length, over a big
// slab of screen. Rejecting against it carved a weapon-shaped hole through the
// whole fog column — and since the depth is the PREVIOUS frame's, the hole lagged
// the gun and smeared into a trail whenever the camera swung. Nothing at 2 m is a
// legitimate occluder for a fog column anyway (that stretch of air scatters almost
// nothing), so treat a near surface as "can't tell" and keep the fog.
float openShare(vec3 wp, float viewZ)
{
    float share = V.sun_dir.w > 0.0 ? depthReach(wp) : 1e9;
    return share * viewZ < 2.0 ? 1e9 : share;
}

vec4 blendHistory(vec4 cur, vec3 worldCenter)
{
    // ---- Temporal accumulation: reproject this froxel's world pos into the PREV
    // frame's volume and EMA-blend (alpha = temporal.w). Converges the jittered
    // samples into a clean, dense volume; rejected (off-screen / behind cam) → cur.
    float alpha = V.temporal.w;
    if (alpha > 0.0) {
        vec4 pc = V.prevViewProj * vec4(worldCenter, 1.0);
        if (pc.w > 0.0) {
            vec2 puv = (pc.xy / pc.w) * 0.5 + 0.5;
            puv.y = 1.0 - puv.y;
            float pvz = dot(worldCenter - V.prevCamPos.xyz, V.prevCamDir.xyz);   // prev view-space depth
            float pw  = Froxel_SliceFromViewZ(max(pvz, 1e-3), V.prevCamPos.w, V.prevCamDir.w);
            if (all(greaterThanEqual(vec3(puv, pw), vec3(0.0))) &&
                all(lessThanEqual   (vec3(puv, pw), vec3(1.0)))) {
                // Full EMA blend (no rejection): the moving-sun shadow crawl through
                // foliage is exactly the noise temporal accumulation is meant to
                // average into a stable shaft. Rejecting it (drop history on change)
                // re-exposed the crawl = "trembling". Off-screen → reprojection bounds
                // above already fall back to `cur`, so disocclusion can't ghost badly.
                vec4 hist = textureLod(uHistory, vec3(puv, pw), 0.0);
                if (hist.rgb != vec3(0.0)) cur = mix(cur, hist, alpha);   // black = it was behind a surface
            }
        }
    }
    return cur;
}

void main()
{
    ivec3 id = ivec3(gl_GlobalInvocationID);
    int dimX = int(V.gridParams.x), dimY = int(V.gridParams.y), dimZ = int(V.gridParams.z);
    if (id.x >= dimX || id.y >= dimY || id.z >= dimZ) return;

    float nearZ = V.zParams.x, logFN = V.zParams.z;

    // Froxel sample world pos with the sub-froxel JITTER (temporal.xyz, Halton per
    // frame) → supersamples the shadow/density. cur (below) uses THIS.
    vec2 uv  = (vec2(id.xy) + 0.5 + V.temporal.xy) / vec2(dimX, dimY);
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - 2.0 * uv.y);
    float viewZ = Froxel_ViewZFromSlice((float(id.z) + 0.5 + V.temporal.z) / float(dimZ), nearZ, logFN);
    vec3 ray   = V.camDir.xyz + V.camRightT.xyz * ndc.x + V.camTopT.xyz * ndc.y;
    vec3 world = V.camPos.xyz + ray * viewZ;

    // UNJITTERED froxel CENTRE — used ONLY for the history reprojection. The history
    // is indexed at integer froxel centres, so reprojecting the JITTERED world made
    // the lookup wobble by the jitter every frame → it never settled = "trembling".
    // Reprojecting the stable centre lets the jittered samples accumulate cleanly.
    vec2 uvC  = (vec2(id.xy) + 0.5) / vec2(dimX, dimY);
    vec2 ndcC = vec2(uvC.x * 2.0 - 1.0, 1.0 - 2.0 * uvC.y);
    float viewZC = Froxel_ViewZFromSlice((float(id.z) + 0.5) / float(dimZ), nearZ, logFN);
    vec3 worldCenter = V.camPos.xyz + (V.camDir.xyz + V.camRightT.xyz * ndcC.x + V.camTopT.xyz * ndcC.y) * viewZC;


    float ground, hGround, extDust, extMist;
    airDensity(world, ground, hGround, extDust, extMist);   // vol_medium.glsl
    float extinction = extDust + extMist;
    // P3 — animated dust/mist: slowly-drifting 3D noise for wisps/pockets in the lit
    // fog. V-0: it now modulates the SCATTERING coefficient, not the extinction
    // (fog3.y = r_vol_noise_scatter). Noise on extinction makes the AIR'S OPACITY
    // flicker: the temporal pass reprojects a froxel CENTRE while the noise field
    // drifts through the world on a wall clock, so history and current never agree
    // and the transmittance keeps hissing. On the scattering side the same wisps read
    // as shape in the LIGHT, where a residual shimmer is far less visible — and the
    // transmittance stays smooth, which is what the composite multiplies the scene by.
    // PERF: only the legacy mode (noise on thickness) changes the extinction, which
    // the occluded-froxel early-out below still needs. The scattering-side noise
    // (fog3.y = 1, the shipped mode) is evaluated after that early-out, together with
    // skyVis: neither feeds the extinction, so a blocked froxel never pays for them.
    float noiseMul = 1.0;
    if (V.fog3.y < 0.5) {
        noiseMul = airNoise(world);
        extDust *= noiseMul; extMist *= noiseMul; extinction *= noiseMul; noiseMul = 1.0;   // legacy: noise on thickness
    }

    // V-0 — ALBEDO: the scattering coefficient finally has its own life. Until now
    // sigma_s was IDENTICALLY sigma_t (albedo == 1 everywhere, hardcoded), so "how
    // much light this air throws at the eye" and "how much of the world it hides"
    // were one number: thinning the fog to clear the distance also killed the shafts,
    // and thickening it for shafts turned the scene into grey soup. r_vol_albedo (1 =
    // the old behaviour) splits them, which is also what the "god rays without fog"
    // hybrid needs — a thin, high-albedo, strongly forward-scattering medium.
    // Per-layer sigma_s: the sun term below weights each layer by its OWN scattering
    // coefficient AND its own phase function, which is the whole point of splitting
    // them — the thin dust can keep a razor forward lobe (a visible shaft) while the
    // mist bank scatters near-isotropically (a soft glowing body) in the same froxel.
    // Everything non-directional (ambient, lamps) sees only the total.
    // Air behind a surface is not seen: skip shadow maps, GI, lamps and phase functions there
    // and store black, with the exact extinction. The two slices next to the surface are lit all
    // the same: the composite reads between slices, and with black ones the haze ended in steps.
    if (V.sun_color.w < 2.5 && V.terra.w <= 1.5 && V.smokeParams.y <= 0.5
        && openShare(worldCenter, viewZC) < exp2(-2.0 * logFN / float(dimZ))) {
        float a = blendHistory(vec4(0.0, 0.0, 0.0, extinction), worldCenter).a;
        a = isnan(a) ? 0.0 : clamp(a, 0.0, 16384.0);
        imageStore(uScatter, id, vec4(0.0, 0.0, 0.0, a));
        storeSmokeLit(id, vec4(0.0, 0.0, 0.0, a), worldCenter);
        return;
    }
    // A sample that fell behind the surface (sunlit outdoors, seen from a room) is taken
    // from the last open air in front of it.
    float reach  = openShare(world, viewZ);
    float sliceW = (float(id.z) + 0.5 + V.temporal.z) / float(dimZ);
    if (reach < 1.0) {
        world  = V.camPos.xyz + ray * (viewZ * reach);
        sliceW = Froxel_SliceFromViewZ(max(viewZ * reach, nearZ), nearZ, logFN);
    }

    // Sky visibility (0 under a roof, 1 open) drives BOTH the indoor density boost
    // and the ambient occlusion — sampled once, and only for froxels that get lit.
    bool covered;
    float skyv = skyVis(world, covered);
    if (V.fog3.y >= 0.5) noiseMul = airNoise(world);
    float sigmaSDust = extDust * V.fog3.x * noiseMul;
    float sigmaSMist = extMist * V.fog3.x * noiseMul;
    float sigmaS     = sigmaSDust + sigmaSMist;

    // Sun in-scatter (cascade-occluded → the beam stops at walls/roof, passing
    // only through openings like windows) + sky ambient (occluded by sky visibility
    // → interiors don't glow uniformly, so the sun beam stands out).
    vec3  viewDir = normalize(ray);
    vec3  toSun   = normalize(-V.sun_dir.xyz);
    float cosT    = dot(viewDir, toSun);
    float occ     = sunShadow(world, covered ? skyv : 0.0);
    // Grass canopy. Composed with min(), NOT a product: inside the ~48 m band where
    // grass is also in the shadow atlas these two describe the SAME occluder, and
    // multiplying would double-darken exactly where the player stands. Taking the
    // stronger one keeps the transition across that boundary invisible.
    occ = min(occ, canopyOcclusion(world, hGround, toSun));
    // Ambient: FULL outdoors (skyv 1), but only a FLOOR fraction (fog2.y) under a
    // roof — interiors keep visible haze (real rooms aren't pitch black) while the
    // sun beam from a window still stands out against the dimmer indoor fill.
    float ambK    = V.fog2.y + (1.0 - V.fog2.y) * skyv;
    vec3  ambient = V.sky_ambient.rgb * ambK;

    // ---- STEP 6: THE GI FIELD REPLACES THAT FILL, IT DOES NOT ADD TO IT ---------
    // The two lines above are an ESTIMATE of the same quantity the field measures:
    // how much light reaches this bit of air from everywhere that is not the sun.
    // One is a per-frame constant times a top-down sky-visibility scalar; the other
    // is eight probes that traced the actual room. Adding them would count the sky
    // twice and wash the interior out — the same call ddgi_receiver.glsl makes for
    // surfaces, and for the same reason.
    //
    // ⭐ WHAT THIS IS FOR: `ambK` is the whole reason interiors read as a uniform
    // grey pall. A single scalar cannot say "bright near the window, dark at the
    // back of the room" — it can only dim the ENTIRE room by one number. The field
    // can, because it has a value per froxel; and its band-1 term can say WHICH WAY
    // the light comes from, which is what makes the air near an opening glow when
    // you look toward it (r_gi_froxel_dir).
    //
    // ⚠ The field weight in a is not decoration: outside the probe volume the
    // lookup is black by construction, and mixing toward it there would paint the
    // far half of the frustum dark with a boundary sweeping across the frame.
    if (V.gi.x > 0.0) {
        vec3  giUVW = vec3(uv, clamp(sliceW, 0.0, 1.0));
        vec4  giL0  = texture(uGiL0, giUVW);
        float giW   = giL0.a * V.gi.x;
        if (giW > 0.0) {
            // The phase's own mean cosine, dialled by r_gi_froxel_dir. The DUST lobe's
            // g is used for a term that rides both layers: the mist's g only differs
            // where the mist is dense, and there the ambient is a soft body anyway.
            const float g = mix(V.fog.w, V.fog4.y, V.fog4.z) * V.gi.y;   // of both lobes
            vec3 giAmb = GiField_Inscatter(giL0.rgb, texture(uGiL1, giUVW).rgb, viewDir, g);
            ambient = mix(ambient, giAmb, giW);
        }
    }
    // Single scattering, one phase per layer: the thin air of this game scatters a photon
    // once, and that is what the traced reference (r_gi_patch 11) is compared with.
    vec3 sunLight       = V.sun_color.rgb * (PI * occ);
    vec3 sunScatter     = sunLight * dualLobe(cosT, V.fog.w, V.fog4.y, V.fog4.z);
    vec3 sunScatterMist = sunLight * dualLobe(cosT, V.fog5.z, V.fog4.y, V.fog4.z);
    vec3 localL = vec3(0.0);
    vec3 smUVW = vec3(uv, sliceW);
    vec4 sm = V.smokeParams.x > 0.0 ? textureLod(uSmokeMedia, smUVW, 0.0) : vec4(0);
    if (sigmaS > 0.0)
        localL = PI * localLights(world, viewDir, uv,
            length(ray) * (nearZ * exp2((float(id.z) + vec2(0,1)) * (logFN / float(dimZ))) - viewZ));
    // Kept as named terms so r_vol_term can isolate them (see the selector below).
    // Phase and extinction are already included, with identical incident light.
    vec3 termSun = sunScatter * sigmaSDust + sunScatterMist * sigmaSMist;
    vec3 termAmb = ambient * sigmaS;
    vec3  termLocal  = localL * sigmaS;
    vec3  inscatter  = termSun + termAmb + termLocal;

    // ---- Stage-1 VMS: the splatted smoke at this froxel (same normalized frustum coords as
    // the fog). It only shades the sun: the drawn smoke reads this light, so its far side darkens.
    if (V.smokeParams.x > 0.0) {
        // Stage-2 SELF-SHADOW: march the smoke media from here toward the sun and
        // accumulate optical depth → the cloud's sun side stays bright, its far/deep
        // side darkens (gives the cloud real volume/form). Only smoky froxels march
        // (cheap); gated on r_vol_smoke_shadow (smokeParams.z), step = smokeParams.w.
        float sunVis = 1.0;
        if (V.smokeParams.z > 0.0 && sm.a > 1e-5) {
            float mstep = V.smokeParams.w;
            // Seed with THIS froxel's own density so even a thin / single-cell cloud
            // self-attenuates the sun (a smoky cell dims the light passing through it) —
            // the march on top adds the directional gradient (far/deep side darker) when
            // the cloud is thick enough to span several cells toward the sun.
            float tau = sm.a;
            vec3  sp  = world;
            for (int s = 0; s < 6; ++s) { sp += toSun * mstep; tau += smokeDensityAt(sp); }
            sunVis = exp(-tau * mstep * V.smokeParams.z);
        }

        if (V.smokeParams.y > 0.5) {
            // DEBUG (r_vol_smoke_debug): isolate the smoke in the composite. 1 = colour
            // (albedo glow), 2 = density heatmap (grey), 3 = SELF-SHADOW sunVis (blue =
            // shadowed/deep side, warm = sun-lit side) → shows the Stage-2 gradient
            // directly. Empty froxels stay 0 → scene shows through clean.
            float dd      = sm.a;
            float present = (dd > 1e-4) ? 1.0 : 0.0;
            vec3  col;
            if      (V.smokeParams.y > 2.5) col = mix(vec3(0.0, 0.06, 0.5), vec3(1.0, 0.25, 0.0), clamp((1.0 - sunVis) * 4.0, 0.0, 1.0)) * (5.0 * present);  // shadow heatmap: blue=lit, red=self-shadowed (×4 so faint shows)
            else if (V.smokeParams.y > 1.5) col = vec3(dd) * 25.0;
            else                            col = (sm.rgb + 0.15) * dd * 25.0;
            inscatter  = col;
            extinction = dd;
        } else {
            // The puff is drawn as a sheet, with its own thickness and the light it takes from
            // here. Its few froxels must not be thick or bright too: they showed as balls in it.
            inscatter -= termSun * (1.0 - sunVis);
            termSun   *= sunVis;
        }
    }

    // ---- Leak forensics (sun_color.w = r_vol_debug; tonemap shows the RAW volume):
    //  3 = froxel sun visibility as grey air (occ; constant density, rejection shown
    //      as a dim blue tint so "shadowed" and "rejected" read differently);
    //  4 = occlusion source: green = VSM page hit, red = miss -> skyVis fallback,
    //      blue = cascade/fog-shadow path. Brightness follows the lit factor.
    float dbgMode = V.sun_color.w;
    if (dbgMode > 2.5) {
        vec3 paint;
        if (dbgMode > 3.5)
            paint = (g_occSrc == 2) ? vec3(1.0, 0.05, 0.05)
                  : (g_occSrc == 1) ? vec3(0.05, 1.0, 0.05) : vec3(0.1, 0.1, 1.0);
        else
            paint = vec3(1.0);
        inscatter = paint * (0.03 * occ + 0.001);
        if (reach < 1.0) inscatter = vec3(0.0005, 0.0005, 0.004);   // depth-rejected → dim blue
        extinction = 0.0;   // no self-absorption → the paint reads at full range
    }

    // r_vol_term — TERM ISOLATION (fog4.w). The fog's look is a sum of three sources
    // and tuning it blind means changing whichever one happens to be loudest. Show
    // exactly one: 1 sun beam, 2 sky ambient, 3 local lights. Whatever is still bright when the
    // others are muted is what actually paints the fog — everything else is a knob that cannot
    // move the picture.
    {
        int term = int(V.fog4.w + 0.5);
        if (term > 0) {
            inscatter = (term == 1) ? termSun
                      : (term == 2) ? termAmb
                      : (term == 3) ? termLocal
                                    : vec3(0.0);
        }
    }
    vec4 cur = vec4(inscatter, extinction);

    cur = blendHistory(cur, worldCenter);

    // GROUND-ANCHOR FORENSICS (terra.w == 2, r_vol_ground_debug): paint the froxel's
    // height ABOVE THE BAKED TERRAIN instead of light, and pin the extinction so the
    // pattern is actually visible through the composite. Read with r_vol_debug 1.
    //   terrain-shaped bands that stay put as you walk = the anchor is alive;
    //   a flat wash that slides with the camera        = the map read is failing and
    //                                                    the shader is on the fallback.
    // Green channel flags which branch produced `ground` (1 = sampled map, 0 = fallback).
    if (V.terra.w > 3.5) {
        // GRASS-CANOPY forensics (r_vol_ground_debug 3, view with r_vol_debug 1).
        // Proves the baked field is REAL before anyone tunes r_vol_canopy — the
        // terrain bake once cost a whole session to a map that was silently all-1.0,
        // and "the log printed a count" proved nothing.
        //   GREEN, brighter = taller canopy × coverage
        //   BLUE            = the detail grid says bare ground here
        //   RED             = outside the detail grid entirely
        vec2 cuv = vec2(world.x * V.canopy_uv.x + V.canopy_uv.y,
                        world.z * V.canopy_uv.z + V.canopy_uv.w);
        vec3 col;
        if (any(lessThan(cuv, vec2(0.0))) || any(greaterThan(cuv, vec2(1.0))))
            col = vec3(0.2, 0.0, 0.0);
        else {
            vec2 c = textureLod(uCanopy, cuv, 0.0).rg;
            col = (c.g <= 0.004) ? vec3(0.0, 0.0, 0.15)
                                 : vec3(0.02) + vec3(0.0, clamp(c.r * V.canopy.y * 0.5, 0.0, 0.5) * c.g, 0.0);
        }
        cur = vec4(col, 0.05);
    }
    else if (V.terra.w > 2.5) {
        // MICRO-RELIEF forensics (r_vol_ground_debug 2, view with r_vol_debug 1).
        // Answers the only question that matters before tuning the micro term: is
        // there any small-scale relief IN THE DATA at all, or is the ground a flat
        // sheet at 14.6 cm/texel too? Painted at the froxels just above the surface:
        //   GREEN, brighter = deeper dip (this spot sits below its 2 m neighbourhood)
        //   BLUE            = the rain map disagrees with the baked terrain by >1.5 m
        //                     (roof / canopy / crate) → the micro term refuses to read it
        //   RED             = outside the rain map's ±75 m box
        //   BLACK           = ground that really is flat here — nothing to pool into
        vec3  n   = (V.rain_vp * vec4(world, 1.0)).xyz;
        vec2  ruv = n.xy * 0.5 + 0.5; ruv.y = 1.0 - ruv.y;
        bool  outside = (ruv.x < 0.0 || ruv.x > 1.0 || ruv.y < 0.0 || ruv.y > 1.0 || n.z <= 0.0 || n.z >= 1.0);
        float rH  = outside ? 0.0 : rainSurfaceY(ruv);
        vec3  col;
        if (outside)                        col = vec3(0.2, 0.0, 0.0);
        else if (abs(rH - ground) > 1.5)    col = vec3(0.0, 0.0, 0.2);
        // Dim grey base so FLAT ground reads as "measured, nothing there" instead of
        // being indistinguishable from a dead debug view; green rides on top of it.
        else                                col = vec3(0.02) + vec3(0.0, clamp(microDip(world, ground) * 10.0, 0.0, 0.25), 0.0);
        // Paint the WHOLE column (ground_debug 1 does the same): the integrator sums
        // along the ray, so tagging only the sliver of air at the surface contributes
        // almost nothing. Pin a small extinction — with T decaying, the column
        // converges to ~col/0.05 instead of accumulating over the full far distance.
        cur = vec4(col, 0.05);
    }
    else if (V.terra.w > 1.5) {
        float h = clamp((world.y - ground) * 0.1, 0.0, 1.0);   // 0..10 m above ground
        // green = the height came from the baked map (not the eye-relative legacy
        // anchor and not the box-floor last resort — both of those read as a hole).
        float onMap = (ground != V.fog.y && ground > V.terra.x - (V.terra.y + V.terra.z) + 0.01) ? 1.0 : 0.0;
        cur = vec4(h, onMap, 1.0 - h, V.fog.x);
    }

    // ---- NaN FIREWALL — last thing before the store, and the store feeds an
    // integrator with INFINITE memory: the EMA above blends history in every
    // frame and Execute copies this very image back INTO that history, so one
    // non-finite froxel latches forever — and the trilinear history fetch then
    // seeds its neighbours, so the artifact GROWS. On screen that is hard-edged
    // black blocks at froxel scale, flickering, usually after a level load (the
    // composite adds vol.rgb straight into the frame). The sources are transient
    // — garbage read during load, a degenerate frame — but the accumulator made
    // them permanent. clamp() bounds Inf; the select kills NaN (clamp alone does
    // NOT: min/max against NaN is undefined in SPIR-V and can pass it through).
    cur = mix(clamp(cur, vec4(0.0), vec4(16384.0)), vec4(0.0), isnan(cur));
    imageStore(uScatter, id, cur);
    storeSmokeLit(id, cur, worldCenter);
}
