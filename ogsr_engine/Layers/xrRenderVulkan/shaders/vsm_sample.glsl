// xrRenderVulkan — VSM receiver lookup. TWO receiver paths live here:
//
// 1) SURFACES (world/terrain/skinned/tree — anything in the depth prepass): the
//    screen-space MASK. A compute pass (vsm_resolve.comp) does the world->light->
//    page->atlas lookup ONCE per pixel at prepass depth, temporally accumulates
//    it, and receivers sample the result by screen UV — one tap (vsmSunShadow).
//    Bound on set VSM_SET binding 14 (EnvLight).
//
// 2) GRASS (NOT in the prepass): DIRECT atlas lookup at the blade's own world
//    position (vsmSunShadowGrassDirect, guarded by VSM_GRASS_DIRECT — only
//    detail.frag defines it). The mask is WRONG for grass by construction: at a
//    blade pixel it describes the surface BEHIND the blade, so terrain shadows
//    20 m away painted themselves onto bushes (the 2026-07-04 "shadows through
//    the grass" saga; diagnosed with r_grass_debug). Costs the full page lookup
//    + 3x3 PCF per fragment — the price of a correct 3D sample.
//
// Both gated by L.shadow_params.w (receiver decides VSM vs cascade fallback).
#ifndef VSM_SAMPLE_GLSL
#define VSM_SAMPLE_GLSL

// The mask lives on the shared EnvLight descriptor set — bound at set 1 for world/grass
// shaders, set 2 for skinned/tree. Define VSM_SET before #include to pick the index.
#ifndef VSM_SET
#define VSM_SET 1
#endif
layout(set = VSM_SET, binding = 14) uniform sampler2D uVsmMask;   // R = sun lit factor (temporally resolved)

// screenUV = gl_FragCoord.xy * (1/screenDims). Returns lit factor 1 = lit .. 0 = shadowed.
float vsmSunShadow(vec2 screenUV)
{
    return texture(uVsmMask, screenUV).r;
}

// GRASS receiver: DIRECT static-atlas lookup at the blade's own world position.
// The screen-space mask CANNOT serve grass: it is resolved at PREPASS depth, where
// grass doesn't exist, so a blade pixel reads the shadow of whatever surface is
// BEHIND it — squat in front of a bush and a tree shadow lying on the ground 20 m
// away paints itself onto the bush (user-confirmed via r_grass_debug 1..3: both
// mask channels carry it, by construction). Fix = do the world->light->page->atlas
// lookup the resolve does, but at vWPos. BOTH atlases: static (trees/buildings) at
// the normal receiver bias, and the DYNAMIC atlas (grass/NPC casters) with an EXTRA
// ~0.3 m bias — the blade is IN that atlas, so the extra slack stops it acne-ing on
// its own depth while shadows from clumps/NPCs further along the sun ray survive.
// No temporal EMA here: the clipmap origin jitter wiggles edges by a texel/frame,
// but 3x3 PCF + wind sway + alpha noise hide it.
// Guarded: only detail.frag defines VSM_GRASS_DIRECT (bindings 15/16 have carried
// the real page table + clipmap UBO on the EnvLight set since Phase 1C; 23/24 = the
// static/dyn atlases, 25 = the dyn page table; white fallback until AtlasReady).
#ifdef VSM_GRASS_DIRECT
#include "vsm_common.glsl"
layout(set = VSM_SET, binding = 23) uniform sampler2D uVsmAtlasS;
layout(set = VSM_SET, binding = 24) uniform sampler2D uVsmAtlasD;
layout(set = VSM_SET, binding = 15) readonly buffer VsmPageTableEnv    { uint vsmPageTableEnv[]; };
layout(set = VSM_SET, binding = 25) readonly buffer VsmPageTableDynEnv { uint vsmPageTableDynEnv[]; };
layout(set = VSM_SET, binding = 16) uniform VsmClipmapEnv {
    mat4 view;                 // world -> sun light space
    vec4 level[VSM_LEVELS];    // xy = level origin, z = extent (m)
    vec4 zparams;              // x = zNear, y = 1/(zFar-zNear), z = bias
#ifdef VSM_GRASS_CANOPY
    vec4 grassFade;            // x = 1 while grass casts near the camera only
#endif
} vsmCE;
#define SUN_CLIP vsmCE
layout(set=VSM_SET, binding=45) readonly buffer SunField { uint sunDepth[]; };
#define SUN_TABLE sunDepth
#include "sun_field.glsl"
#ifdef SUN_GRASS
layout(set=2, binding=15) readonly buffer SunTiles { uint tiles[]; };
#define SUN_READ_TILES
#include "sun_tiles.glsl"
#endif

vec2 leafPageBase(uint slot, uint width)
{
    return vec2(float(slot % width), float(slot / width));
}

// Caller applies the receiver bias before the comparison. Dynamic taps
// also need the sampled depth and UV for foliage transmission.
bool leafDepthTap(sampler2D atlas, vec2 base, vec2 local, vec2 dim, float z,
                  out vec2 uv, out float depth)
{
    uv = (base + local) / dim;
    depth = textureLod(atlas, uv, 0.0).r;
    return z > depth;
}

// Lit factor 1..0 at world position wp (mirrors vol_inject sampleVSMStatic).
// Outside the clipmap / page resident in neither atlas -> lit (resolve's policy).
// selfBiasM = anti-acne slack (m along the sun ray) for the DYN atlas taps: a
// casting blade vs its own rasterized depth + PCF neighbour taps span tens of cm
// in light depth. Occluders closer than this don't shadow (self + same-clump);
// dappling clumps/NPCs do. Live: r_grass_self_bias -> L.spot_params.w.
// dynHit (out) = fraction of taps shadowed by the DYN atlas alone (grass/NPC
// casters) while the static atlas leaves them lit — r_grass_debug 11 paints it red.
#ifdef LEAF_CONTACT_PCF
float sampleLeafShadow(vec3 wp, float selfBiasM, out float dynHit, out vec3 transmission, float narrow)
#else
float sampleLeafShadow(vec3 wp, float selfBiasM, out float dynHit, out vec3 transmission)
#endif
{
    transmission = vec3(0.);
    dynHit = 0.0;
    vec3 lp = (vsmCE.view * vec4(wp, 1.0)).xyz;
#ifdef SUN_GRASS
    // The colour pass tests near blockers after filtering the atlas.
    const float nearLit = 1.0;
#else
    float nearLit = nearSun(lp, selfBiasM + vsmCE.zparams.w / vsmCE.zparams.y);
#endif
    vec2 luv; ivec2 page;
    int  lvl = vsmSelect(lp.xy, vsmCE.level, luv, page);
    if (lvl < 0) return nearLit;
    // Walk COARSER until the STATIC page is mapped (throttle LOD bias marks coarser
    // levels; a dirty-budget deferral unmaps a page for a frame or two) — mirrors the
    // vsm_resolve fallback. Steady state exits on the first iteration.
    uint slotS = VSM_UNMAPPED;
    for (; lvl < VSM_LEVELS; ++lvl) {
        vec2 t = (lp.xy - vsmCE.level[lvl].xy) / vsmCE.level[lvl].z;
        page   = clamp(ivec2(floor(t * float(VSM_PAGES_AXIS))), ivec2(0), ivec2(VSM_PAGES_AXIS - 1));
        slotS  = vsmPageTableEnv[vsmPageIndex(lvl, page)];
        if (slotS < uint(VSM_MAX_PHYS_S)) { luv = t; break; }
    }
    if (lvl >= VSM_LEVELS) {
#ifdef VSM_DETAIL_ROOT
        // No depth prepass for detail. Only on a miss, test the planted
        // origin in the two atlases, with a single tap per valid layer.
        vec3 root = (vsmCE.view * vec4(vRoot, 1.0)).xyz;
        int k = vsmSelect(root.xy, vsmCE.level, luv, page);
        if (k >= 0) {
            int j = vsmPageIndex(k, page);
            uint s = vsmPageTableEnv[j];
            uint d = vsmPageTableDynEnv[j];
            float z = (root.z - vsmCE.zparams.x) * vsmCE.zparams.y;
            vec2 f = fract(luv * float(VSM_PAGES_AXIS));
            vec2 uv;
            float depth;
            if (s < uint(VSM_MAX_PHYS_S)) {
                if (leafDepthTap(uVsmAtlasS, leafPageBase(s, uint(VSM_ATLAS_W_S)), f,
                    vec2(VSM_ATLAS_W_S, VSM_ATLAS_H_S), z - vsmCE.zparams.z, uv, depth)) return 0.;
            }
            if (d < uint(VSM_MAX_PHYS)) {
                if (leafDepthTap(uVsmAtlasD, leafPageBase(d, uint(VSM_ATLAS_W)), f,
                    vec2(VSM_ATLAS_W, VSM_ATLAS_H),
                    z - vsmCE.zparams.w - selfBiasM * vsmCE.zparams.y, uv, depth)) {
                    dynHit = 1.;
                    return 0.;
                }
            }
            if (s < uint(VSM_MAX_PHYS_S)) return nearLit;
        }
        // No resident root either.
#endif
        return nearLit;
    }
    int  idx   = vsmPageIndex(lvl, page);
    uint slotD = vsmPageTableDynEnv[idx];
    bool hasS  = slotS < uint(VSM_MAX_PHYS_S);
    bool hasD  = slotD < uint(VSM_MAX_PHYS);
    if (!hasS && !hasD) return nearLit;

    vec2  pageLocal = luv * float(VSM_PAGES_AXIS) - vec2(page);
    vec2  baseS = leafPageBase(slotS, uint(VSM_ATLAS_W_S));
    vec2  baseD = leafPageBase(slotD, uint(VSM_ATLAS_W));
    float zHere = (lp.z - vsmCE.zparams.x) * vsmCE.zparams.y;
    float bias  = vsmCE.zparams.z;   // static atlas: terrain acne slack (0.6 m at defaults)
    // Dyn atlas: tiny epsilon base (zparams.w — no ground in that atlas to acne on)
    // + the self-shadow slack. The old base was the STATIC bias = 0.6 m along the sun
    // ray, which silently rejected every dyn occluder below knee height (see resolve).
    float biasD = vsmCE.zparams.w + selfBiasM * vsmCE.zparams.y;
    const vec2  dimS  = vec2(float(VSM_ATLAS_W_S), float(VSM_ATLAS_H_S));
    const vec2  dimD  = vec2(float(VSM_ATLAS_W),   float(VSM_ATLAS_H));
    const float tp    = 1.0 / float(VSM_PAGE_SIZE);
    const float inset = 0.5 * tp;
    float lit = 0.0;
#ifdef VSM_BILINEAR_PCF
    // A 3x3 box that moves with the point: taps on texel centres, the outer rows and
    // columns weighted by the position inside the texel. Nine whole texels anywhere,
    // so a shadow edge does not step with the texel grid.
    vec2 inTexel = fract(pageLocal * float(VSM_PAGE_SIZE) - 0.5);
    vec2 tapBase = pageLocal + (0.5 - inTexel) * tp;
#define VSM_TAP_BASE tapBase
#define VSM_TAP_LAST 2
#else
#define VSM_TAP_BASE pageLocal
#define VSM_TAP_LAST 1
#endif
#ifdef SUN_GRASS
    // The tent is zero at a distance of one texel. When there is no box
    // component, only the centre and the neighbour on each sample side remain.
    vec2 offset = fract(pageLocal * float(VSM_PAGE_SIZE)) - 0.5;
    ivec2 first = narrow == 1.0 ? ivec2(lessThan(offset, vec2(0.))) * -1 : ivec2(-1);
    ivec2 last  = narrow == 1.0 ? first + 1 : ivec2(1);
    for (int dy = first.y; dy <= last.y; ++dy)
    [[unroll]]
    for (int dx = -1; dx <= 1; ++dx) {
#else
    for (int dy = -1; dy <= VSM_TAP_LAST; ++dy)
    for (int dx = -1; dx <= VSM_TAP_LAST; ++dx) {
#endif
        vec2 pl = clamp(VSM_TAP_BASE + vec2(float(dx), float(dy)) * tp, vec2(inset), vec2(1.0 - inset));
#ifdef VSM_BILINEAR_PCF
        float w = (dx < 0 ? 1.0 - inTexel.x : dx > 1 ? inTexel.x : 1.0) * (dy < 0 ? 1.0 - inTexel.y : dy > 1 ? inTexel.y : 1.0);
#endif
        bool shS = false, shD = false;
#ifdef LEAF_CONTACT_PCF
        // Keep a smooth transition at cell boundaries, but preserve
        // the umbra of a single blade through the middle of a texel. The
        // weight sum is nine so the old normalization holds at any blend.
        vec2 delta=fract(pageLocal*float(VSM_PAGE_SIZE))-.5-vec2(dx,dy);
        vec2 tent=1.-smoothstep(vec2(.28),vec2(.72),abs(delta));
        float w=mix(1.,9.*tent.x*tent.y,narrow);
#ifdef SUN_GRASS
        if (w == 0.) continue;
#endif
#endif
        // textureLod(..., 0.0) rather than texture(): both VSM atlases are created with
        // mipLevels = 1 (vk_vsm.cpp), so the two are the same fetch — but the explicit
        // form carries no implicit derivative, which makes this whole function callable
        // from a VERTEX shader. The crown cube tier needs exactly that: it shades once
        // per cube instead of once per fragment, and a fragment-only lookup would have
        // forced either a third copy of this walk or per-pixel cost it cannot afford.
        vec2 uvD;
        float occ;
        if (hasS) shS = leafDepthTap(uVsmAtlasS, baseS, pl, dimS, zHere - bias, uvD, occ);
        if (hasD) {
#ifdef SUN_GRASS
            // The dynamic depth and transmission share a nearest texel.
            ivec2 texel = ivec2((baseD + pl) * float(VSM_PAGE_SIZE));
            occ = texelFetch(uVsmAtlasD, texel, 0).r;
            shD = zHere - biasD > occ;
#else
            shD = leafDepthTap(uVsmAtlasD, baseD, pl, dimD, zHere - biasD, uvD, occ);
#endif
            if(shD && !shS && vsmPageTableDynEnv.length()>=VSM_PAGE_COUNT+4194304) {
#ifdef SUN_GRASS
                uvec2 xy = uvec2(texel);
#else
                uvec2 xy=uvec2(uvD*(dimD*float(VSM_PAGE_SIZE)));
#endif
                uint index=xy.y*8192u+xy.x;
                uint code=vsmPageTableDynEnv[VSM_PAGE_COUNT+(index&4194303u)];
                if(code!=0xffffffffu && ((code>>13)&7u)==index>>22 &&
                   abs(int(code>>16)-int(round(65535.*occ)))<=1) {
                    vec3 pigment=vec3((code>>9)&15u,(code>>4)&31u,code&15u)/vec3(15,31,15);
                    float path=(zHere-occ)/vsmCE.zparams.y;
#if defined(LEAF_CONTACT_PCF) || defined(VSM_BILINEAR_PCF)
                    transmission+=w*pigment*exp2(-.75*max(0.,path))/(3.*9.);
#else
                    transmission+=pigment*exp2(-.75*max(0.,path))/(3.*9.);
#endif
                }
            }
        }
#if defined(LEAF_CONTACT_PCF) || defined(VSM_BILINEAR_PCF)
        if (shD && !shS) dynHit += w / 9.0;
        lit += (shS || shD) ? 0.0 : w;
#else
        if (shD && !shS) dynHit += 1.0 / 9.0;
        lit += (shS || shD) ? 0.0 : 1.0;
#endif
    }
    transmission *= nearLit;
    dynHit += (1.0 - nearLit) * lit * (1.0 / 9.0);
    return nearLit * lit * (1.0 / 9.0);
}

#ifdef LEAF_CONTACT_PCF
float sampleLeafShadow(vec3 wp, float selfBiasM, out float dynHit, out vec3 transmission) {
    return sampleLeafShadow(wp,selfBiasM,dynHit,transmission,0.);
}
#endif
float vsmSunShadowGrassDirectDbg(vec3 wp,float bias,out float dynHit) {
    vec3 unused;
    return sampleLeafShadow(wp,bias,dynHit,unused);
}
float vsmSunShadowGrassDirect(vec3 wp, float selfBiasM)
{
    float dh;
    return vsmSunShadowGrassDirectDbg(wp, selfBiasM, dh);
}
#endif // VSM_GRASS_DIRECT

#endif
