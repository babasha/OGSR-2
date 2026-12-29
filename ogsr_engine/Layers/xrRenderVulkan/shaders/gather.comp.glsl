#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#define RT_RIGID_GI
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require   // the RT diffuse array is indexed per invocation
#extension GL_GOOGLE_include_directive : require
// ===========================================================================
//  xrRenderVulkan — FINAL GATHER (step 4 of the RT arc), after idTech 8.
// ===========================================================================
//  A probe grid answers "what light arrives around here" on a 3 m lattice. That
//  is enough to make a room glow and nowhere near enough to make it look SHARP:
//  the wall next to a red crate gets the same low-frequency answer as the wall
//  two metres further along, and every contact between surfaces is missing.
//
//  idTech 8's answer, and this pass, is to give EVERY PIXEL its own gather ray
//  and to keep the probe field as the FALLBACK the ray reads at its hit point.
//  Two properties make that affordable, and both are the opposite of what a
//  naive "trace GI per pixel" would do:
//
//   1. THE RAY DOES NOT SHADE ANYTHING. No sun ray, no light loop, no shadow
//      map — the hit only LOOKS UP radiance that something else already
//      computed. Here that is the DDGI field (ddgiSampleIrradiance), which the
//      probe pass filled with sun + sky + dynamic lights + the previous bounce.
//      idTech 8 queries a hashed world radiance cache first and the volumes only
//      as the last resort; we have no such cache yet, so the volume IS the cache.
//      A gather ray therefore costs traversal + one texture lookup, not a second
//      lighting pass.
//
//   2. THE RESULT IS LOW-FREQUENCY BUT THE VISIBILITY IS NOT. What the ray adds
//      over a plain probe lookup is not a better radiance value — it is the fact
//      that THIS pixel's hemisphere was tested from THIS point. Occlusion,
//      contact darkening and colour bleeding come out sharp even though every
//      radiance value in the sum is a smooth probe answer.
//
//  ONE RAY PER PIXEL IS NOISE, BY CONSTRUCTION. This pass produces a noisy
//  estimate on purpose and hands it to gather_resolve.comp (spatial bilateral +
//  motion-vector temporal). Judging the raw output on its own is judging half a
//  pass — that is why r_gather_debug shows the RESOLVED image by default.
//
//  THE UNITS ARE THE PROBE FIELD'S UNITS. ddgi_blend_irr stores the COSINE-
//  WEIGHTED MEAN RADIANCE (no 1/pi — this engine's direct lighting carries no
//  radiometric normalisation either), so a cosine-weighted MC estimator's plain
//  mean is that same quantity. That is what lets ddgiAmbient swap one for the
//  other with a blend factor instead of an exposure knob.
//
//  Directional final gather (r_gather_sh). The three spare raw alpha lanes
//  carry the tangent moment of the sampled directions for gather_resolve.
//  This lets the filter cancel the random tilt of a constant radiance field.
//  A single RGB value answers "how much light arrives on THE SURFACE THE DEPTH
//  BUFFER SHOWS", and that surface is flat. Every bump the normal map carves
//  into it then receives exactly the same ambient — the detail an ambient term
//  exists to reveal is the detail this representation cannot hold. idTech 8
//  stores its gather as a 2-BAND SH per pixel (3 x RGBA16F) so that each pixel
//  becomes its own little irradiance probe and the receiver can re-evaluate it
//  for the normal it actually shades with.
//
//  The same quantity, in two parts:
//    L0 — the cosine-weighted mean radiance, unchanged, in outGather.rgb;
//    L1 — a DEVIATION VECTOR per colour channel, in outSH (three tiles stacked
//         vertically: R, G, B), which the receiver adds as dot(d, n).
//
//  ⭐⭐ THE DEVIATION IS PERPENDICULAR TO N BY CONSTRUCTION, and that is the
//  safety property of the whole representation: evaluated with the gather's OWN
//  normal it contributes exactly zero, so L0 comes back untouched. Turning
//  r_gather_sh on therefore CANNOT change the mean of the frame — it can only
//  redistribute light across normal-mapped detail. A measured shift in the mean
//  means the wiring is wrong, which makes this a falsifiable claim instead of an
//  impression.
//
//  The estimator, with directions drawn from the cosine lobe about N:
//      a0 = mean(L)            <- this is L0, and E[a0] is the answer for N
//      a1 = mean(L * omega)
//  For a linear (2-band) radiance field L = p + q.omega the perpendicular part
//  of a1 recovers the gradient EXACTLY at d = (8/3)(a1 - (a1.N) N), giving back
//  R(n) = L0 + dot(d, n). (a1's component ALONG N is dropped on purpose: the
//  cosine lobe barely separates p from q.N there, and recovering it takes a
//  factor of 18 — an amplifier for noise and nothing else.)
//  ⚠ For an ISOTROPIC field d is zero only IN EXPECTATION: a single ray always
//  reports some direction. So this channel is pure noise wherever the light is
//  flat, and it leans on the same denoiser and the same temporal filter the
//  radiance does.
// ===========================================================================

#define RT_B_TLAS   0
#define RT_B_VERTS  1
#define RT_B_MATS   2
#define RT_B_ALBEDO 3
#define RT_TEX_SET  1     // vk_rt_world: the world diffuse array (per-texel albedo + cutout alpha)
// r_gather_atest: this pass owns the ray-cost profiler, so it is the one that
// compiles the alpha-test modes. The probe update and the world cache include the
// same file and stay bit-identical until a mode is worth shipping to them too.
#define RT_ATEST_DYN
#ifdef GI_LAMPS
#define RT_B_LIGHTS 22
#define RT_LIGHTS
#include "light_atten.glsl"
#endif
#include "rt_shade.glsl"

#define DDGI_SET      0
#define DDGI_B_CONSTS 4
#define DDGI_B_IRR    5
#define DDGI_B_DEP    6
#define DDGI_SAMPLE
#include "ddgi_common.glsl"
#define DDGI_B_SKYSH   7
#define DDGI_B_SKYCUBE 8
#include "ddgi_sky.glsl"   // the SAME sky the probes integrate — see the header there

layout(set = 0, binding = 9)  uniform sampler2D uDepth;    // full-res prepass depth (D32), NEAREST
layout(set = 0, binding = 10) uniform sampler2D uNormal;   // normal G-buffer (rgb = N*0.5+0.5, a = source tag)
#ifdef GI_REFERENCE
layout(rgba16f, set = 0, binding = 11) uniform readonly image2D outGather;
#else
layout(rgba16f, set = 0, binding = 11) uniform writeonly image2D outGather;
#endif

// ---- SCREEN-SPACE RADIANCE CACHE (r_gather_scache) -------------------------
// Cache #1 in idTech 8's lookup chain, and the one this pass did not have: before
// falling back to the probe lattice, ASK THE PREVIOUS FRAME. If the hit point was
// on screen last frame and nothing moved in front of it, that pixel already holds
// the fully lit outgoing radiance of exactly this surface — sun, its shadow, the
// dynamic lights, wetness and all — at PIXEL resolution instead of the lattice's
// 3 m. It costs one reprojection and two taps, and it is what turns "the crate is
// somewhere in a lit region" into "the crate is lit HERE, by this much".
layout(set = 0, binding = 12) uniform sampler2D uPrevColor;   // half-res lit HDR of the PREVIOUS frame (the SSIL history buffer)
layout(set = 0, binding = 13) uniform sampler2D uPrevDepth;   // half-res linear view Z of that SAME frame, written by this pass below
layout(r32f, set = 0, binding = 14) uniform writeonly image2D outDepth;   // this frame's linear view Z -> next frame's uPrevDepth

// ---- WORLD RADIANCE CACHE (r_wrc) — cache #2 of the chain -------------------
// The middle link, and the one that was missing: a hash of 25 cm world cells
// holding the SHADED radiance of the patch. Twelve times finer than the probe
// lattice it stands in front of, and — unlike the screen cache above — valid
// behind the camera, inside a room the player is not looking at, and everywhere
// else a gather ray goes that the frame does not show.
#define WRC_SET      0
#define WRC_B_CONSTS 15
#define WRC_B_CELLS  16
#define WRC_B_LIST   17
#define WRC_B_CTRL   18
#include "wrc_common.glsl"
#include "wrc_material.glsl"
#include "gi_leaf.glsl"

// The 2-band SH's L1, three tiles stacked vertically (R, G, B), each texel xyz =
// the deviation vector of that colour channel. ⭐ ONE image and one binding
// instead of three: a plain 2D target also keeps every placeholder view in the
// engine usable while r_gather_sh is off, which an array view would not be.
#ifdef GI_REFERENCE
layout(rgba16f, set = 0, binding = 19) uniform readonly image2D outSH;
#else
layout(rgba16f, set = 0, binding = 19) uniform writeonly image2D outSH;
#endif

// ---- BLUE NOISE (r_gather_bn) ----------------------------------------------
// 64x64 two-channel void-and-cluster tile: R drives the azimuth, G the elevation.
// Read with texelFetch and an explicit mask rather than a filtered sample, so no
// sampler state can affect it and the tile wraps exactly at its own period.
layout(set = 0, binding = 20) uniform sampler2D uBlueNoise;

layout(push_constant) uniform PC {
    vec4 camDir;     // xyz = ray at NDC zero, w = gather ray length (m)
    vec4 camRightT;  // xyz = right * tan(fovX/2), w = RT anchor Z
    vec4 camTopT;    // xyz = top   * tan(fovY/2), w = safe half extent for ray origins
    vec4 zp;         // x = proj _33, y = proj _43, z = rays per pixel, w = normal-offset bias (m)
    vec4 res;        // xy = RT anchor XY, zw = 1 / gather target size
    vec4 camPos;     // xyz = camera world position, w = view-distance cutoff (m)
    vec4 params;     // x = packed 12+12 bit R2 phases, y = TLAS cull mask, z = screen-cache weight, w = its relative depth tolerance
    mat4 prevVP;     // the PREVIOUS frame's view-proj (row-major Fmatrix, GLSL reads it as the transpose) — the matrix that rendered uPrevColor/uPrevDepth
    vec4 sh;         // x = write the 2-band SH (r_gather_sh); y = blue noise on (r_gather_bn); z = suppress the screen cache by enclosedness (r_gather_scache_indoor); w = k of the world-cache ceiling on the probe fallback (r_gather_field_clamp, 0 = off)
    vec4 atest;      // the cutout alpha-test mode — goes straight into rtAtest, see rt_shade.glsl
    vec4 wind;       // x = how far the wind can hold a leaf from its rest pose (m)
} pc;

// EVERY exit from main() writes the SH, including the ones that write a plain
// probe lookup: an isotropic answer has NO deviation, and leaving last frame's
// there would print a directional term on sky and out-of-bubble texels that the
// radiance sitting next to it does not agree with.
#ifndef GI_REFERENCE
void shStore(ivec2 px, vec3 dR, vec3 dG, vec3 dB, vec3 unitMoment)
{
    if (pc.sh.x < 0.5) return;
    const int H = imageSize(outGather).y;
    imageStore(outSH, ivec2(px.x, px.y),         vec4(dR, unitMoment.x));
    imageStore(outSH, ivec2(px.x, px.y +     H), vec4(dG, unitMoment.y));
    imageStore(outSH, ivec2(px.x, px.y + 2 * H), vec4(dB, unitMoment.z));
}
#endif

#include "gbuffer_recon.glsl"   // fetchPos / reconNormal, shared with rtao.frag
#include "gather_seat.glsl"

const float PI = 3.14159265;

// FALLBACK PAIR (r_gather_bn 0), kept as the A/B against the blue-noise tile
// above. Interleaved-gradient noise (Jimenez) for the azimuth, a plain hash for the
// elevation. ONE noise source driving BOTH dimensions locks them together and
// prints IGN's diagonal gradient straight into the result — the corduroy
// hatching RTAO showed at 2 rays, and it is worse here because the signal is
// coloured. See rtao.frag for the same pair and the same reason.
float ign(vec2 p)
{
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

#include "hash12.glsl"   // hash12

// van der Corput / radical inverse base 2 — stratifies the elevation across the
// ray budget so 2 rays cover two different elevations instead of one twice.
float radicalInverse(int i)
{
    uint b = uint(i);
    b = (b << 16u) | (b >> 16u);
    b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
    b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
    b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
    b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
    return float(b) * 2.3283064365386963e-10;
}

// The ambient answer WITHOUT tracing: the probe lookup this pass replaces. It is
// the fallback everywhere a ray cannot be trusted — beyond the BLAS bubble, and
// on the sky texels a bilinear tap at a silhouette will inevitably touch.
//
// WRITING IT INTO THE TEXTURE rather than signalling "invalid" is what keeps the
// receiver simple: every texel of this image is a usable ambient answer, so
// ddgiAmbient blends ONE value with one weight instead of carrying a validity
// mask through the denoiser, the upsample and three receivers.
vec3 probeFallback(vec3 P, vec3 N, vec3 V)
{
    const float f   = ddgiVolumeFade(P);
    const vec3  sky = ddgiSkyIrradiance(N) * ddgi.skyColor.w;
    if (f <= 0.0) return sky;
    return mix(sky, ddgiSampleIrradiance(P, N, V), f);
}

// r_gather_field_clamp (sh.w): the BAKED-HEMI energy ceiling on the fallback
// ambient, at the two call sites where it prints STRAIGHT to the pixel — past
// the trace cutoff (the bubble keeps it at 5-30 m, much nearer than
// r_gather_dist suggests) and the bubble-edge mix below.
//
// WHY THE BAKE. The field cannot represent enclosure past the fine cascades —
// a 4-8 m lattice has no probe inside a room, so distant interiors read
// "street" (measured 28-08: the same wall 0.081 from inside, 0.889 from 25 m).
// One full day of receiver-side repairs reconstructed "how enclosed is this
// surface" from runtime side-channels — radiance-cache cells (pos lottery,
// staircase holes, shot noise), cover rays, cascade disagreement — and each
// patch uncovered the next blind spot (the arc lives in the session notes:
// crossfade → cells → EMA → cross → median → no-cell up-ray). The level
// compiler already measured that number per-texel, offline, exactly: the baked
// hemi, which the statics normal prepass carries in the tag's alpha
// (world_normal.frag; r_ssao_static_normals must be on — it is the default).
//
//   cap = k × hemi × (full-sky irradiance),  k = r_gather_field_clamp (≈3:
//   the multi-bounce gain of an enclosure at the boosted albedo, the same
//   constant the WRC budget clamp derived)
//
// Deep interior wall (hemi ~0.05, close-up truth 0.014): cap ≈ 0.12 — dark at
// ANY distance, nothing breathes because the bake is static. Street wall
// (hemi 0.6+): cap ≥ 1.4 — never fires. A ceiling indoors (hemi ~0.03): dark —
// the case no runtime cache ever covered (rays do not land on distant
// down-faces; MISS 60/60 measured). ⚠ ON THE FINAL VALUE, SKY FILL INCLUDED:
// capping only the field moved the white windows from 50 m to 70 m — past the
// outermost cascade the sky fill was the leak.
//
// No bake under the pixel (dynamics, trees/grass/terrain write no normal tag):
// plain fallback. The runtime-cell ceilings that once stood here for that case
// were removed with the rest of the tower — their reach never justified their
// failure modes, and the surfaces without a bake are the ones that rarely read
// as "a lit room" anyway. 0 = off, the uncapped path bit-exact.
vec3 probeFallbackCapped(vec3 P, vec3 N, vec3 V, float bakedHemi)
{
    vec3 amb = probeFallback(P, N, V);
    if (pc.sh.w > 0.0 && bakedHemi >= 0.0) {
        const vec3  lw    = vec3(0.2126, 0.7152, 0.0722);
        const float skyUp = dot(ddgiSkyIrradiance(vec3(0.0, 1.0, 0.0)) * ddgi.skyColor.w, lw);
        const float cap   = pc.sh.w * max(bakedHemi, 0.02) * skyUp;
        const float lumA  = dot(amb, lw);
        if (lumA > cap) amb *= cap / max(lumA, 1e-6);
    }
    return amb;
}

// Reproject a hit into the PREVIOUS frame and read the lit colour it left there,
// if that pixel really shows this surface. Returns a CONFIDENCE (0 = miss).
//
// ⚠ THE DEPTH TEST IS THE WHOLE THING. Without it a hit behind a wall would
// cheerfully read whatever that wall painted last frame — the classic
// screen-space leak, and it looks exactly like light passing through geometry.
// `pclip.w` IS the previous camera's view Z (a D3D-style projection puts it
// there), so it compares directly against the linear Z this pass stored.
//
// ⚠ THE CONFIDENCE FADES AT THE SCREEN EDGE rather than switching off. A hard cut
// there crawls across the frame as the camera turns, and the temporal filter then
// smears that switch over a dozen frames instead of hiding it.
float scacheLookup(vec3 hitPos, out vec3 rad)
{
    rad = vec3(0.0);
    if (pc.params.z <= 0.0) return 0.0;

    const vec4 pclip = pc.prevVP * vec4(hitPos, 1.0);
    if (pclip.w <= 0.05) return 0.0;                                // behind the previous eye
    const vec2 pndc = pclip.xy / pclip.w;
    if (any(greaterThan(abs(pndc), vec2(1.0)))) return 0.0;         // off screen last frame

    const vec2  uvp   = vec2(pndc.x * 0.5 + 0.5, 0.5 - 0.5 * pndc.y);
    const float zPrev = texture(uPrevDepth, uvp).r;
    // RELATIVE tolerance: a fixed metric one is either too tight at 60 m or too
    // loose at 2 m, and this test runs at both ends of the bubble in one frame.
    if (abs(zPrev - pclip.w) > pc.params.w * pclip.w) return 0.0;   // occluded, or disoccluded

    // PREFILTERED (r_gather_scache_blur, ddgi.edge.z). A rendered pixel carries
    // specular, sun glints and texture detail; a DIFFUSE bounce has no use for any
    // of it, and at one ray per pixel that detail arrives as variance instead —
    // two neighbouring rays landing on a lit and a shaded leaf disagree by tens of
    // times. Lumen prefilters its screen-space radiance cache for this same reason.
    // s_prevColor is already a half-res blit; this is the second filtering step.
    // ⚠ THE DEPTH TEST ABOVE STAYS ON THE CENTRE TAP. Widening it would let the
    // cache answer for a surface it never validated — the taps blur the RADIANCE,
    // they do not extend the cache's claim about what is visible.
    if (ddgi.edge.z > 0.0) {
        const vec2 t = vec2(1.0) / vec2(textureSize(uPrevColor, 0));
        rad = texture(uPrevColor, uvp).rgb * 0.5
            + (texture(uPrevColor, uvp + vec2( t.x,  t.y)).rgb
            +  texture(uPrevColor, uvp + vec2(-t.x,  t.y)).rgb
            +  texture(uPrevColor, uvp + vec2( t.x, -t.y)).rgb
            +  texture(uPrevColor, uvp + vec2(-t.x, -t.y)).rgb) * 0.125;
    } else {
        rad = texture(uPrevColor, uvp).rgb;
    }
    const vec2 edge = min(uvp, vec2(1.0) - uvp);
    return smoothstep(0.0, 0.06, min(edge.x, edge.y)) * pc.params.z;
}

layout(local_size_x = 8, local_size_y = 8) in;

// A smooth vertex normal on the far bevel of a sill can face away
// from the eye while the triangle is still visible. Flipping that normal
// towards the eye then points *through* the floor. Check the local plane
// before using it for both the ray origin and the cosine hemisphere.
vec3 gatherSurfaceNormal(vec2 uv, vec4 C, vec3 viewV, vec3 N)
{
    // Nearest full-resolution neighbours, even for a quarter-res gather.
    // Use the shorter side on each axis to stay on this side of a step.
    vec2 size = vec2(textureSize(uDepth, 0));
    vec2 centre = (floor(uv * size) + 0.5) / size;
    vec2 dx = vec2(1.0 / size.x, 0.0);
    vec2 dy = vec2(0.0, 1.0 / size.y);
    vec3 right = fetchPos(centre + dx).xyz - C.xyz;
    vec3 left  = C.xyz - fetchPos(centre - dx).xyz;
    vec3 down  = fetchPos(centre + dy).xyz - C.xyz;
    vec3 up    = C.xyz - fetchPos(centre - dy).xyz;
    vec3 x = dot(right, right) < dot(left, left) ? right : left;
    vec3 y = dot(down, down) < dot(up, up) ? down : up;
    vec3 plane = cross(y, x);
    float len2 = dot(plane, plane);
    if (len2 < 1e-20) return N;
    plane *= inversesqrt(len2);
    if (dot(plane, viewV) < 0.0) plane = -plane;
    return dot(N, plane) < 0.0 ? plane : N;
}

// ---- r_gather_origin: LIFT THE RAY ORIGIN OUT OF THE CREASE ---------------
// The origin is the G-buffer point pushed along its normal. A wall pixel a few
// millimetres above the floor keeps that height, and some of its rays then get
// out of a closed room; a seam in the render geometry is the likely way, not
// traced to a triangle. In dark Garbage rooms that drew dashed white lines along
// skirtings and door frames: 90% of the bright pixels within 2 px of a normal
// edge, at 100-1000x the room (14 Dec 2026). The reference starts from the same
// point and saw them too. The camera looks into every crease it sees, so a push
// towards it leaves both surfaces at once, through space the camera has seen.
// 0.5% of depth is under a quarter-res pixel; a constant 5 cm instead took the
// contact shading off creases (PT +6-12%); 1 cm + 0.5% mostly costs 1-5%.
//
// An underside seen from above (the hem of a mattress lying on the floor) is
// the one case where the normal push works against that: it points down, and
// within a centimetre of the floor it puts the origin below it. Every ray then
// runs under the level, where nothing is built, and the hem glowed 100 times
// brighter than the room (15 Dec 2026). Never start below the seen point.
vec3 gatherOriginClear(vec3 toCam, float z, vec3 P, vec3 N, float seenY)
{
    if (wrc.params4.w > 0.0) P += toCam * min(wrc.params4.w + z * 0.005, 0.5 * z);
    if (N.y < 0.0 && toCam.y > 0.0) P.y = max(P.y, seenY + 0.01 + z * 0.001);
    return P;
}

#include "rest_pose.glsl"

// How close to its start a ray may hit. The start already stands centimetres off
// its own surface, so this only has to clear rounding. One centimetre let the rays
// of floors and furniture that are objects step over a wall standing nearer than
// that: at the foot of a wall 38% of them came out in the hollow behind it and
// brought back the sunrise as a red dot (24 Dec 2026).
const float NEAR = 0.001;

#ifdef SAMPLE_LAMPS
#include "lamp_sample.glsl"
#elif defined(GI_REFERENCE)
#include "gather_reference.glsl"
#else
#define OPENING_BINDING 21
#include "level_openings.glsl"
// First crossing of either measured opening. Count overlapping rectangles
// only once. A cone from a legacy table has no measurable plane.
float meterCrossing(vec3 d, vec4 cone, vec4 plane, float range, float limit)
{
    if (plane.w <= 0.0 || openingRatio(cone,plane,range,d,1.0) <= 0.0)
        return limit;
    return min(limit, dot(cone.xz*range,plane.xy) / dot(d.xz,plane.xy));
}

// Cosine-weighted geometric reference, independent of GI strength, cache,
// screen history and the importance distribution used for regular shading.
vec3 geometryMeter(int view, vec3 P, vec3 N, vec3 T, vec3 B,
                   float rot, float rad, float nearT, float farT)
{
    vec4 first = vec4(0.0), second = vec4(0.0);
    vec2 ranges = vec2(0.0), widths;
    OpeningPlanes planes = OpeningPlanes(vec4(0.0),vec4(0.0));
    bool apertures = view == 24 || view == 25;
    if (apertures && (ddgi.edge.w == -1.0 || ddgi.edge.w == -4.0) && ddgi.prevBase[4].w == 3 &&
        wrc.params3.w > 0.0 && wrc.ctl2.w > 0u)
        first = openingCone(P,N,second,ranges,widths,planes);

    const int count = 32;
    vec3 sum = vec3(0.0);
    for (int i = 0; i < count; ++i) {
        float phi = 2.0*PI*(float(i)+rot)/float(count);
        float u = fract(radicalInverse(i)+rad);
        vec3 d = normalize((T*cos(phi)+B*sin(phi))*sqrt(u)+N*sqrt(1.0-u));
        vec2 bary;
        if (view == 23) {
            if (d.y <= 0.0) continue;
            // Only count cutouts that actually hide otherwise clear sky.
            RTHit solid = rtTraceGeometry(P,d,nearT,farT,1u,bary);
            if (solid.hit) continue;
            RTHit cut = rtTraceGeometry(P,d,nearT,farT,2u,bary);
            if (!cut.hit) sum.r++;
            else {
                if (giLeafMaterial(cut.prim)) sum.g++;
                else sum.b++;
            }
            continue;
        }
        float t = farT;
        if (apertures) {
            t = meterCrossing(d,first,planes.first,ranges.x,farT);
            t = meterCrossing(d,second,planes.second,ranges.y,t);
            if (view == 24 && t >= farT) continue;
        }
        RTHit h = rtTraceGeometry(P,d,nearT,farT,3u,bary);
        if (view >= 27) {
            if (!h.hit || !giLeafMaterial(h.prim)) continue;
            uint seed = wrcMix(floatBitsToUint(rot) ^ wrcMix(floatBitsToUint(rad)) ^ uint(i));
            if (view == 27) {
                vec3 ray = giLeafDirection(-h.nrm,wrcMix(seed ^ wrcMix(h.prim) ^ wrcMix(wrc.ctl.y)));
                RTHit next = rtTraceGeometry(h.pos-h.nrm*0.003,ray,0.001,max(0.5,wrc.params2.x),0xffu,bary);
                if (!next.hit && ray.y>0.0) sum.r++;
                else if (next.hit && next.prim!=h.prim && giLeafMaterial(next.prim)) sum.g++;
                else sum.b++;
            } else {
                // Independent three-leaf reference. Encode small values
                // before resolve to keep faint third-order paths measurable.
                vec3 orders;
                giCanopy(h,bary,seed,orders);
                sum += orders * 64.0;
            }
            continue;
        }
        bool sky = !h.hit && d.y > 0.0;
        if (view == 24) {
            // Distance along ray, not wall thickness. Nearby hits can be
            // trim, sills or a mismatch in the estimated aperture.
            if (h.hit && h.dist < t-0.20) sum.r++;
            else if (h.hit && h.dist <= t+0.20) sum.g++;
            else sum.b++;
        } else if (view == 25) {
            if (sky) {
                if (t < farT) sum.r++;
                else sum.b++;
            } else if (t < farT && h.hit && h.dist > t+0.20) sum.g++;
        } else if (sky) {
            if (view == 22) sum.r++;
        } else if (h.hit && openAbove(h.pos-d*0.04)) {
            if (view == 22) {
                if (d.y > 0.0) sum.g++;
                else sum.b++;
            } else {
                if (h.nrm.y > 0.7) sum.r++;
                else if (abs(h.nrm.y) < 0.3) sum.g++;
                else sum.b++;
            }
        }
    }
    return sum / float(count);
}


// Distance to the measured rectangle, including the sill and jambs.
bool nearAperture(vec3 delta, vec4 plane, float radius)
{
    if (plane.w <= 0.0) return false;
    vec2 local = vec2(dot(delta.xz, vec2(-plane.y, plane.x)), delta.y);
    vec2 beyond = max(abs(local) - 0.5 * plane.zw, vec2(0.0));
    float depth = dot(delta.xz, plane.xy);
    return dot(beyond, beyond) + depth * depth < radius * radius;
}

float gatherDepthCurve(vec2 uv, float zview)
{
    const float zL = fetchPos(uv - vec2(pc.res.z, 0.0)).w;
    const float zR = fetchPos(uv + vec2(pc.res.z, 0.0)).w;
    const float zU = fetchPos(uv - vec2(0.0, pc.res.w)).w;
    const float zD = fetchPos(uv + vec2(0.0, pc.res.w)).w;
    return max(abs(zL + zR - 2.0 * zview), abs(zU + zD - 2.0 * zview)) / max(zview, 0.001);
}

// One decision per aligned quad. Pack the 16 leaders together so a
// smooth tile can retire the other lanes before any ray queries.
shared uint fineQuad[16];
// Keep the true depth magnitude for rate selection. A negative sign
// disqualifies a sheltered hit from the next frame's radiance lookup:
// the raster shadow pool is not a visibility test for every local lamp.
float cacheDepth(float z, float tag)
{
    bool sheltered = tag > 0.27 && tag < 0.30 + 0.45 * 0.42;
    return giBalanced && ddgi.casc.z > 0 && sheltered ? -z : z;
}

bool replicate = false;

void storeRaw(ivec2 p, vec4 value)
{
    imageStore(outGather, p, value);
    if (replicate) {
        imageStore(outGather, p + ivec2(1,0), value);
        imageStore(outGather, p + ivec2(0,1), value);
        imageStore(outGather, p + ivec2(1,1), value);
    }
}

#include "gather_guide.glsl"

bool refineQuad(ivec2 base)
{
    if (any(greaterThanEqual(base + 1, imageSize(outGather)))) return true;
    vec2 uv = (vec2(base) + 1.0) * pc.res.zw;
    vec4 C = fetchPos(uv);
    vec4 n = texture(uNormal, uv);
    bool interior = n.a > 0.27 && n.a < 0.55;
    bool surfaceEdge = false;
    bool touchesInterior = interior;
    vec3 P = pc.camPos.xyz + C.xyz;
    float lo = 1e20, hi = 0.0;
    // Reproject the footprint once. HDR contrast only chooses the rate,
    // never the incoming energy. Ignore stale or occluded history.
    vec4 clip = pc.prevVP * vec4(P, 1.0);
    vec2 prev = 0.5 + vec2(0.5,-0.5) * clip.xy / max(clip.w, 0.05);
    bool lit = interior && pc.params.z > 0.0 && clip.w > 0.05 &&
               all(greaterThan(prev, pc.res.zw)) && all(lessThan(prev, 1.0-pc.res.zw)) &&
               abs(abs(texture(uPrevDepth, prev).r) - clip.w) < pc.params.w * clip.w;
    for (int j = 0; j < 4; ++j) {
        vec2 d = (vec2(j & 1,j >> 1) - 0.5) * pc.res.zw;
        vec4 g = texture(uNormal, uv+d);
        float z = fetchPos(uv+d).w;
        touchesInterior = touchesInterior || (g.a > 0.27 && g.a < 0.55);
        surfaceEdge = surfaceEdge || abs(g.a-n.a) > 0.08 || distance(g.rgb,n.rgb) > 0.25 ||
                      abs(z-C.w) > 0.02 * max(C.w,0.1);
        if (lit) {
            float l = dot(texture(uPrevColor, prev+d).rgb, vec3(0.2126,0.7152,0.0722));
            lo = min(lo,l);
            hi = max(hi,l);
        }
    }
    if (surfaceEdge && touchesInterior) return true;
    if (!interior || C.w >= pc.camPos.w) return false;
    if (hi > 2.0*lo + 0.01 || gatherDepthCurve(uv,C.w) > 0.02) return true;
    if (ddgi.edge.w != -1.0 || ddgi.prevBase[4].w != 3 ||
        wrc.params3.w <= 0.0 || wrc.ctl2.w == 0u) return false;
    // Query measured apertures even on a wall facing away from the window.
    uint probes = uint(ddgi.casc.x * ddgi.casc.y);
    uint table = uint(ddgi.casc.y) + (probes + 31u)/32u + probes;
    ivec2 cell = ivec2(floor(P.xz / 8.0));
    uint bin = (uint(cell.x)*73856093u ^ uint(cell.y)*19349663u) & 4095u;
    uint end = levelMap.slots[table + bin + 1u];
    for (uint i = levelMap.slots[table + bin]; i < end; ++i) {
        uint at = table + levelMap.slots[table+i];
        vec3 center = vec3(uintBitsToFloat(levelMap.slots[at]),
                           uintBitsToFloat(levelMap.slots[at+1u]),
                           uintBitsToFloat(levelMap.slots[at+2u]));
        vec4 plane = vec4(uintBitsToFloat(levelMap.slots[at+4u]),
                          uintBitsToFloat(levelMap.slots[at+6u]),
                          uintBitsToFloat(levelMap.slots[at+3u]),
                          uintBitsToFloat(levelMap.slots[at+7u])-8.0);
        if (nearAperture(P-center,plane,0.45)) return true;
    }
    return false;
}

void main()
{
    // GI-only reflectance scale (r_rt_albedo), shipped as an int x256 in the slot
    // that used to be reserved. Used only when resolving a diffuse material.
    giBalanced = ddgi.edge.w < 0.0;
    giCalibrateDiffuse = ddgi.edge.w == -2.0;
    giWhiteMaterial = ddgi.edge2.w == 8.0 || ddgi.edge2.w == 29.0;
    rtAlbedoBoost = float(ddgi.casc.w) * (1.0 / 256.0);
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (pc.sh.x < -0.5) {
        int lane = int(gl_LocalInvocationIndex);
        int q = lane & 15;
        ivec2 base = ivec2(gl_WorkGroupID.xy)*8 + 2*ivec2(q & 3,q >> 2);
        if (lane < 16) fineQuad[q] = refineQuad(base) ? 1u : 0u;
        barrier();
        replicate = fineQuad[q] == 0u;
        px = base + ivec2((lane >> 4)&1,lane >> 5);
        if (replicate) {
            // Retain exact depth for reprojection even where GI is shared.
            vec2 st = (vec2(px)+0.5) * pc.res.zw;
            float z = texture(uDepth,st).r >= 0.9999 ? 1.0e6 : fetchPos(st).w;
            imageStore(outDepth,px,vec4(cacheDepth(z, texture(uNormal,st).a),0.0,0.0,0.0));
            if (lane >= 16) return;
        }
    }
    if (any(greaterThanEqual(px, imageSize(outGather)))) return;
    const vec2 middle = (vec2(px) + (replicate ? 1.0 : 0.5)) * pc.res.zw;
    // Only with the directional channel: its spare lanes carry the normal by which
    // the receivers tell the two surfaces apart.
    const vec2 uv = pc.sh.x > 0.5 ? gatherSeat(px, middle) : middle;

    // Sky / no prepass coverage. Nothing shades from this texel directly (the sky
    // is its own pass), but the bilinear upsample in the receiver WILL touch it
    // along every silhouette, so it has to hold a plausible ambient rather than
    // black — black there prints a dark rim around every roof edge.
    const float zndc = texture(uDepth, uv).r;
    if (zndc >= 0.9999) {
        // ⚠ THE SKY MUST STILL WRITE A Z. The next frame's cache test reads this
        // image everywhere, and a texel left over from two frames ago is the one
        // thing that turns a visibility guard into a lie. "Infinitely far" fails
        // every tolerance test, which is exactly the answer for a sky texel.
        if (!replicate) imageStore(outDepth, px, vec4(1.0e6, 0.0, 0.0, 0.0));
        storeRaw(px, vec4(ddgiSkyIrradiance(vec3(0.0, 1.0, 0.0)) * ddgi.skyColor.w, pc.camDir.w));   // "nothing was hit", not "hit at zero" — the alpha is a HIT DISTANCE and both the denoiser weight and the debug ramp read it as one
        shStore(px, vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0));
        storeGuide(px, vec3(0.0), 0.0, 0.0);
        return;
    }

    const vec4  C     = fetchPos(uv);
    const vec3  cPos  = C.xyz;
    const float zview = C.w;
    const vec3  viewV = -normalize(cPos);
    vec3 N = reconNormal(uv, C, viewV);
    const float gbTag = texture(uNormal, uv).a;
    if (gbTag > 0.27 && gbTag < 0.77 && dot(N, viewV) < 0.65)
        N = gatherSurfaceNormal(uv, C, viewV, N);

    // THIS frame's linear Z, for the NEXT frame's cache test — written HERE, before
    // every early-out below, so the image is always complete and always this frame's.
    // Always of the middle pixel: the test interpolates between texels.
    if (!replicate) {
        const bool moved = uv != middle;
        const bool sky = moved && texture(uDepth, middle).r >= 0.9999;
        imageStore(outDepth, px, vec4(sky ? 1.0e6 : cacheDepth(moved ? fetchPos(middle).w : zview,
                                                              moved ? texture(uNormal, middle).a : gbTag), 0.0, 0.0, 0.0));
    }

    // World-space ray origin, lifted off the surface: the reconstructed position
    // carries depth quantisation, and with r_rt_src 0 the BVH is collision
    // geometry that does not sit exactly on the rendered surface at all.
    vec3 P = pc.camPos.xyz + cPos + N * (pc.zp.w + zview * 0.002);

    // The baked hemi under this pixel, decoded from the normal tag's alpha
    // (0.30 + hemi*0.45 for statics — see world_normal.frag). -1 = no bake
    // (skinned at 1.0, no-normal at 0.0): the fallback keeps its runtime chain.
    const float bakedHemi = (gbTag > 0.27 && gbTag < 0.77)
                          ? clamp((gbTag - 0.30) / 0.45, 0.0, 1.0) : -1.0;

    // For nearby static interiors offset towards the camera (known free
    // space), with only a small push along the normal. The usual 5 cm
    // normal bias can put the origin past a wall at a re-entrant corner.
    float enclosure = bakedHemi < 0.0 ? 0.0 : 1.0-smoothstep(0.12,0.42,bakedHemi);
    float local = enclosure * (1.0-smoothstep(8.0,16.0,zview));
    if (local > 0.0) {
        float bias = min(pc.zp.w,0.006) + zview * 0.0005;
        P = mix(P,pc.camPos.xyz + cPos + (N+viewV)*bias,local);
    }
    P = gatherOriginClear(viewV, zview, P, N, pc.camPos.y + cPos.y);
    P = gatherRestPose(viewV, zview, P, gbTag, pc.wind.x, uint(pc.params.y) & 2u, pc.zp.w);

    // Past the cutoff the bubble no longer covers the geometry, so a miss would
    // mean "nothing built" and every ray would report open sky. Fall back to the
    // probe field, which is what this pixel would have used anyway.
    bool sunOnly = ddgi.edge2.w == 31.0;
    int view = (sunOnly || ddgi.edge2.w == 29.0) ? 3 : int(ddgi.edge2.w);
    bool skyMeter = view >= 13 && view <= 15;
    bool layers = skyMeter || (view >= 16 && view <= 28) || view == 2 || view == 3 || view == 4 || view == 7 || view == 9 || view == 10;
    const float cutoff = pc.camPos.w;
    // The static RT cut covers an axis-aligned box. A full-length ray
    // fits in every direction if its origin clears all six faces. Fade
    // near the actual boundary independently of the view-distance limit.
    const vec3 offset = abs(P - vec3(pc.res.xy, pc.camRightT.w));
    const float extent = max(offset.x, max(offset.y, offset.z));
    const float safe = pc.camTopT.w;
    const float edge = smoothstep(safe - min(4.0, 0.25 * safe), safe, extent);
    const float fade = 1.0 - max(edge, smoothstep(cutoff * 0.75, cutoff, zview));
    if (fade <= 0.001) {
        vec3 distant = (!layers || view == 9) ? probeFallbackCapped(P, N, viewV, bakedHemi) : vec3(0.0);
        storeRaw(px, vec4(distant, pc.camDir.w));
        shStore(px, vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0));   // the lattice answer has no direction of its own
        storeGuide(px, vec3(0.0), 0.0, 0.0);
        return;
    }

    // Tangent frame for the cosine-weighted hemisphere.
    const vec3 up = abs(N.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    const vec3 T  = normalize(cross(up, N));
    const vec3 B  = cross(N, T);

    // ADAPTIVE RAY COUNT (r_gather_rays_edge, ddgi.edge.w) --------------------
    //
    // Variance in a one-sample estimate is not spread evenly over the frame. It is
    // concentrated where the hemisphere is CUT BY THIN GEOMETRY — a wall seen past
    // a bush, a window frame, foliage against sky — because there the single ray is
    // a coin flip between "leaf, one metre" and "open sky", and no amount of
    // filtering downstream can invent the sample that was not taken. Everywhere
    // else one ray is genuinely enough, which is why paying for more rays GLOBALLY
    // (measured 28-08: +0.85 ms for rays 1 -> 3, fps 91 -> 83) buys quality almost
    // entirely in places that did not need it.
    //
    // ⭐ THE TEST IS THE SECOND DERIVATIVE OF DEPTH, NOT THE FIRST. A first
    // difference flags every SLOPED surface — a floor at a grazing angle has
    // neighbours at genuinely different depths, and that is the exact mistake the
    // resolve's own plane-aware weight exists to avoid. Curvature is ~0 on any
    // plane no matter how it is tilted, and large only where the surface actually
    // breaks. Four depth taps, from the image the pass already has bound.
    int rays = int(pc.zp.z);
    if (ddgi.edge.w > 0.0 && zview > 0.0) {
        const float curve = gatherDepthCurve(uv, zview);
        if (curve > 0.02) rays = min(rays + int(ddgi.edge.w), 8);
    }
    const float tmax = pc.camDir.w;
    const uint  mask = uint(pc.params.y);
    rtAtest = pc.atest;   // r_gather_atest — set before the first trace of the pixel

    // Two independent offsets, one per sampling dimension, both advancing with the
    // per-frame phase so the temporal filter averages a genuinely new ray set.
    //
    // r_gather_bn: BOTH dimensions come from the blue-noise tile instead of IGN +
    // a hash. What changes is not accuracy - one ray is one ray - but WHERE the
    // residual error sits in frequency, and that is the whole game: every filter
    // downstream (the 5x5 bilateral in gather_resolve, the temporal EMA, TAA/DLSS)
    // removes HIGH frequencies. The old hash on ELEVATION was the worst possible
    // place for white noise, because elevation is the axis that decides whether the
    // ray escapes to sky or strikes geometry - nearly all of a 1-spp estimate's
    // variance - so its low-frequency clumps were simultaneously the largest error
    // and the one shape nothing later could remove.
    //
    // Each dimension gets its own full-range temporal rotation. Scaling
    // an already wrapped azimuth had left a permanent gap in elevation
    // and tied the two coordinates together on a line for each pixel.
    //
    // ⚠ 63 IS THE TILE SIZE MINUS ONE. A mask only because the generator emits a
    // power of two; it has to stay in step with kGatherBlueNoiseDim in the header
    // that produced the tile.
    const vec2  bn  = texelFetch(uBlueNoise, (replicate ? px / 2 : px) & ivec2(63), 0).rg;
    const bool  bnOn = pc.sh.y > 0.5;
    const uint phases = uint(pc.params.x);
    const vec2 shift = vec2(phases & 4095u, phases >> 12u) * (1.0/4096.0);
    const float rot = fract((bnOn ? bn.x : ign(vec2(px))) + shift.x);
    const float rad = fract((bnOn ? bn.y : hash12(vec2(px))) + shift.y);

    // Receiver enclosure controls the screen cache and local window term.
    // Material reflectance has its own stable test at the secondary hit.
    // edge2.z disables this per-pixel receiver query for profiling.
    // Independent cosine reference. Do not use opening metadata, cache hits,
    // baked sky exposure or the normal ray budget to decide where to look.
    if (view >= 22 && view <= 28) {
        vec3 meter = geometryMeter(view,P,N,T,B,rot,rad,NEAR,tmax);
        storeRaw(px, vec4(meter*fade,tmax));
        return;
    }
    if (skyMeter) {
        const int count = 32;
        vec3 sum = vec3(0.0);
        for (int i = 0; i < count; ++i) {
            float phi = 2.0*PI*(float(i)+rot)/float(count);
            float u = fract(radicalInverse(i)+rad);
            vec3 d = normalize((T*cos(phi)+B*sin(phi))*sqrt(u)+N*sqrt(1.0-u));
            if (view != 15 && d.y <= 0.0) continue;
            vec2 bary;
            RTHit sampleHit = rtTraceGeometry(P,d,NEAR,tmax,mask,bary);
            if (sampleHit.hit) continue;
            if (view == 13) {
                sum += vec3(1.0);
            } else if (view == 14) {
                // Two shifted horizontal moments plus their total weight.
                // Divide only after spatial reconstruction and temporal accumulation.
                float luma = dot(ddgiSkyRadiance(d), vec3(0.2126,0.7152,0.0722));
                sum += vec3(d.xz*0.5+0.5,1.0)*max(luma,0.0);
            } else {
                vec3 sky = ddgiSkyRadiance(d)*ddgi.skyColor.w;
                float cap = ddgi.edge.y > 0.0 ? ddgi.edge.y : ddgi.params.z;
                float peak = max(sky.r,max(sky.g,sky.b));
                sum += peak > cap ? sky*(cap/peak) : sky;
            }
        }
        storeRaw(px, vec4(sum*(fade/float(count)),tmax));
        return;
    }

    float indoorF = 0.0;
    if ((abs(ddgi.indoor.x - 1.0) > 0.001 || pc.sh.z > 0.0) && ddgi.edge2.z > 0.0) {
        const vec2 j = vec2(fract(rot + 0.3), fract(rad + 0.7));
        indoorF = rtIndoorUp(P, ddgi.indoor.y, j);
    }

    // Require a ceiling and low baked sky access on a static receiver.
    // Only escaping rays receive the daylight scale below.
    const vec3 luminance = vec3(0.2126, 0.7152, 0.0722);
    float outside = dot(ddgi.skyColor.rgb + ddgi.sunColor.rgb * max(ddgi.sunDir.y,0.0), luminance);
    float daylight = smoothstep(0.195,0.38,outside);
    float inside = enclosure * indoorF * daylight;
    bool useCache = wrc.params2.z > 1.5 && ddgi.edge2.y > 0.0 && wrc.ctl2.z == 0u
                    && wrc.ctl2.w > 0u && wrc.params.z > 0.0 && ddgi.edge2.z > 0.0;
    if (!useCache) inside = 0.0;
    // Small windows occupy only a few percent of a wall's cosine lobe.
    // Sample it more densely before the spatial outlier filter.
    if (inside > 0.0) rays = max(rays, 6);
    // Trim only the outdoor indirect term on bright days. Leave the sun,
    // sky background, exposure and the night response alone.
    float openFill = useCache && !giBalanced ? 1.0 - 0.15 * (1.0 - indoorF)
                     * smoothstep(0.38, 1.0, outside) * wrc.params.z : 1.0;

    // A fully suppressed screen hit must not read last frame's depth or colour.
    const float screenWeight = 1.0 - pc.sh.z * indoorF;
    vec3  acc     = vec3(0.0);
    // The L1 moment, one column per colour channel: column c accumulates
    // radiance_c * omega. outerProduct(dir, rad3)[c] IS dir * rad3[c], so all
    // three channels ride in one matrix and cost one madd each.
    mat3  accD    = mat3(0.0);
    vec3  dirSum  = vec3(0.0);
    float hitDist = 0.0;
    // The opening is an importance proposal only. Every ray traces the
    // actual scene, including the frame, furniture and exterior surfaces.
    bool sawDaylight = false;
    // In balanced mode openings change only the proposal distribution.
    // The CPU gates focus on a valid level table. No RMS or extra exterior hits.
    // The daylight ramp controls the extra rays, not whether a window
    // can be sampled. In dim light reuse the normal ray budget on dark
    // statics (same tag as Resolve). Keep this decision independent of
    // the random pair used both for the ceiling test and for sampling.
    bool dimStatic = giBalanced && useCache && daylight == 0.0 &&
                     gbTag > 0.27 && gbTag < 0.42;
    bool guide = (inside > 0.0 || dimStatic) && ddgi.prevBase[4].w == 3 &&
                 (giBalanced ? wrc.params3.w > 0.0 :
                  (pc.sh.y > 1.5 || (wrc.params3.y > 0.0 && wrc.params3.w > 0.0)));
    OpeningPlanes planes = OpeningPlanes(vec4(0.0),vec4(0.0));
    vec4 cone = vec4(0.0);
    vec4 second = vec4(0.0);
    vec2 ranges = vec2(0.0), widths = vec2(0.0);
    if (guide) cone = openingCone(P,N,second,ranges,widths, planes);
    // Floors, beds and tables of many houses are objects, not level geometry: no
    // baked sky, so the enclosure above leaves them out. Yet the window is most of
    // their light. A cosine ray finds it once in many frames and the filter draws
    // that hit as a square. The roof overhead decides here, by one ray that shares
    // no random number with the samples below. Only the directions change, not the
    // amount of light. Without daylight an opening is as dark as the wall and would
    // only take rays away from the lamps.
    else if (daylight > 0.0 && giBalanced && useCache && gbTag > 0.25 && ddgi.prevBase[4].w == 3 && wrc.params3.w > 0.0) {
        cone = openingCone(P,N,second,ranges,widths, planes);
        if (cone.w > 0.0 && openAbove(P)) {
            cone = second = vec4(0.0);
            planes = OpeningPlanes(vec4(0.0),vec4(0.0));
        }
        if (cone.w > 0.0) rays = max(rays, 6);
    }
    // Refine large projected openings and pixels on a frame or sill.
    // Reuse the regular depth test's second difference so a sloping
    // floor alone does not trigger the edge budget.
    if (!dimStatic && ddgi.edge.w == -1.0 && planes.first.w > 0.0) {
        float coverage = projectedOpening(cone.xyz, planes.first, ranges.x, N)
                       + projectedOpening(second.xyz, planes.second, ranges.y, N);
        float curve = gatherDepthCurve(uv, zview);
        if (curve > 0.02 || coverage > 0.25)
            rays = max(rays, 8);
    }
    float sparse = giBalanced ? 0.0 : sparseAperture(widths, ranges);
    vec3 windowEnergy = vec3(0.0), skyEnergy = vec3(0.0);
    mat3 windowDirection = mat3(0.0);
    int aimed = cone.w > 0.0 ? min(rays/2, max(2, int(wrc.params3.w * 1.5))) : 0;
    // One ray in three goes to bright hits found earlier, see gather_guide.glsl,
    // where they carry a noticeable part of the pixel's light.
    uint seed = wrcMix((uint(px.y)<<16u) | uint(px.x)) ^ wrcMix(phases);
    Guides found = loadGuides(px, P, N, seed);
    float keptEnergy = found.total*kGuideDecay/float(kGuides);
    vec3 kept = found.at[pickGuide(found, unitFloat(seed ^ 0x5bd1e995u))];
    bool guided = rays > 1 && giBalanced && useCache && found.total > 0.0 &&
                  found.total*(1.0-kGuideDecay)/float(kGuides) > 0.05*found.mean;
    int lit = guided ? max(1, rays/3) : 0;
    if (guided) aimed = min(aimed, rays-lit-1);
    int others = rays - lit;
    int cosineCount = others - aimed;
    for (int i = 0; i < rays; ++i) {
        const float phi = 2.0 * PI * ((float(i) + rot) / float(cosineCount));
        const float u   = fract(radicalInverse(i) + rad);
        const float r   = sqrt(u);
        vec3 dir = normalize(T * (r * cos(phi)) + B * (r * sin(phi)) + N * sqrt(max(0.0, 1.0 - u)));
        if (i >= others)
            dir = guideDirection(found.lobe[pickGuide(found, unitFloat(seed + uint(i)))],
                                 u, fract(rot + 0.61 + float(i-others)/float(lit)));
        float weight = openingSample(cone, second, planes, ranges, N, i < others ? i : 0, others, aimed, fract(rot+0.37), u, dir);
        if (guided) {
            float cosine = dot(N,dir);
            if (cosine <= 0.0 || weight <= 0.0) continue;
            weight = float(rays)/(float(others)/weight + float(lit)*guideRatio(found,dir,cosine));
        }
        if (weight <= 0.0) continue;

        vec2 bary;
        RTHit h = rtTraceGeometry(P, dir, NEAR, tmax, mask, bary);
        // Out of reach is not open sky (r_gi_escape, see vk_console_min.cpp). The
        // ray continues, and a far hit takes the ordinary hit path below. Shading
        // it on the spot instead (its own sun and sky rays, or the probe field)
        // read the same and cost twice as much outdoors.
        if (!h.hit && giBalanced && (int(wrc.params4.z) & 2) != 0 && wrc.params4.y > tmax) {
            vec2 fb;
            RTHit far = rtTraceGeometry(P, dir, tmax, wrc.params4.y, mask, fb);
            if (far.hit) { h = far; bary = fb; }
        }

        // Hoisted out of the hit branch so the debug view below can paint a MISS
        // black. Leaving that to the branch is what made r_wrc_debug 2 unreadable
        // the first time: at one ray per pixel, half the frame was still sky
        // radiance, so "only the cache" came out as salt and pepper over the sky.
        vec3  wr   = vec3(0.0);
        uint  wkey = 0u, slot = WRC_NO_UPDATE;
        float ww   = 0.0;
        // Reflected sun at this ray's own hit, when it replaced the cell's.
        bool  nearSun = false;
        vec3  hitSun  = vec3(0.0);

        float scw = 0.0;
        vec3 rad3;
        if (h.hit) {
            // ZERO SHADING — still the whole point. Neither source re-lights the
            // hit: one is a pixel something already shaded, the other is a field
            // the probe pass already filled with sun + sky + lights + last bounce.
            // THE CACHE CHAIN, cheapest and sharpest first: last frame's screen,
            // then the probe lattice. Both answer the SAME question — the radiance
            // leaving this hit towards us — so the confidence BLENDS them rather
            // than picking one, and a cache miss degrades to exactly the previous
            // behaviour instead of to a hole.
            // ⚠ uPrevColor is already albedo x lighting (it is a rendered pixel).
            // Multiplying it by h.albedo again would darken every cached hit by a
            // second albedo — the mistake this blend is written out to prevent.
            //
            // ⭐⭐ CACHE #1 IS ASKED FIRST, AND THAT IS NOT A STYLE CHOICE. It wins
            // wherever it answers with full confidence, so asking the world hash
            // there would walk a probe chain only to have the result thrown away —
            // and, far worse, would CLAIM A CELL that nothing will ever read and
            // that the shade pass will then pay to fill.
            //
            // Measured 22-08, first version: ~1M queries a frame against 512k
            // slots, 10-15% of them lost to full chains and the shade queue
            // overflowing every frame. Most of that table was surface the screen
            // already had. This cache's real job is the rest of the hemisphere —
            // behind the camera, round a corner, under a canopy — and the
            // screenWins counter is what keeps that claim a number.
            vec3 sc = vec3(0.0);
            // ⚠⚠ THE SCREEN IS THE ONE CACHE IN THIS CHAIN THAT BYPASSES THE
            // REFLECTANCE COMPENSATION. A rendered pixel is raw-albedo x lighting;
            // the lattice and the world cache both carry albedo x rtAlbedoBoost
            // (r_rt_albedo x the indoor boost) — indoors they disagree by ~3x, and
            // because the cache answers for most of an interior hemisphere it drags
            // the gather down to the RASTER's dark equilibrium instead of the
            // boosted one: dark walls -> dark screen -> the cache feeds the
            // darkness back. 📏Measured 27-08 with r_gi_probe on the wall by the
            // door: scache 0 -> gather == lattice (0.041); scache 1 -> gather
            // 0.014 and the wall followed at ambient x albedo. So the cache is
            // weighted out by the enclosure at the receiver
            // (r_gather_scache_indoor rides in sh.z; 0 = the old behaviour) —
            // outdoors indoorF is 0 and nothing changes.
            if (screenWeight > 0.0)
                scw = scacheLookup(h.pos, sc) * screenWeight;

            // edge2.y = r_gather_wrc: the world cache's own switch INSIDE the gather
            // (r_wrc turns the cache off everywhere, which is a different question).
            // It exists so the ray-cost profiler can price this link of the chain
            // alone — a hash walk with linear probing runs on every hit the screen
            // did not answer for.
            uint updateIdx = WRC_NO_UPDATE;
            if (scw < 0.99 && ddgi.edge2.y > 0.0) {
                int level = wrcLevel(h.pos);
                if (ddgi.edge.w == -1.0 && pc.sh.y > 1.5 && planes.first.w > 0.0 &&
                    (nearAperture(h.pos - P - cone.xyz * ranges.x, planes.first, 0.375) ||
                     nearAperture(h.pos - P - second.xyz * ranges.y, planes.second, 0.375)))
                    level -= 1;
                // A nearby facing surface subtends a large solid angle.
                // Refine only short paths across a corner. Share the existing
                // half-cell key with aperture refinement, never stack them.
                if (giBalanced && level == 0 && h.dist < 4.0 * wrc.camPos.w &&
                    abs(dot(N, h.nrm)) < 0.5)
                    level = -1;
                ww = wrcQuerySlotLevel(level, h.pos, h.nrm, wr, wkey, updateIdx, slot);
                // A cell averages direct sun over 12.5-25 cm. From a few
                // centimetres away that average spreads a narrow sunlit strip
                // over a wide solid angle, and the contact loses its peak.
                // Short rays swap the cell's reflected sun for the sun at
                // their own hit, with the cell's reflectance, and keep the
                // cell's sky and bounce. One shadow ray, only when the hit
                // faces the sun.
                if (giBalanced && ww > 0.0 && h.dist < wrc.params4.x && slot <= wrc.ctl.x &&
                    (ddgi.edge2.w == 0.0 || sunOnly)) {
                    const uint plane = 3u * wrc.ctl.z + slot;
                    const uint packed = plane < uint(wrcList.length()) ? wrcList[plane] : 0xffffffffu;
                    if (packed != 0xffffffffu) {
                        const vec3 rho = wrcStoredRho(wrcCell[slot].surf);
                        hitSun = rho * ddgi.sunColor.rgb * rtDirectSun(h, ddgi.sunDir.xyz, ddgi.sunDir.w);
                        wr = max(wr - wrcUnpackRad(packed) + hitSun, vec3(0.0));
                        nearSun = true;
                    }
                }
            }
            else if (scw >= 0.99 && wrc.ctl2.y != 0u) atomicAdd(wrcCtrl.screenWins, 1u);

            // The chain is APPLIED cheapest-and-bluntest first, each better answer
            // blending over the last, so it reads in the opposite order from the
            // priority list: lattice, then world cache, then screen.
            //
            // ⭐⭐⭐ AND IT IS EVALUATED LAZILY, WHICH THE ORDER ABOVE MADE LOOK
            // IMPOSSIBLE. The final value is mix(mix(lattice, cell, ww), sc, scw),
            // so the lattice enters with weight (1-scw)*(1-ww) — and where the
            // screen answered with full confidence that weight is EXACTLY ZERO
            // while the cost was not: probeFallback is ddgiSampleIrradiance, i.e.
            // a cascade walk with eight probes, trilinear weights and a Chebyshev
            // visibility test — tens of texture fetches, thrown away. The comment
            // three blocks up already states the rule ("asking the world hash there
            // would walk a probe chain only to have the result thrown away"); it
            // was enforced for the WORLD cache and not for the lattice.
            //
            // ⚠ BIT-EXACT WHERE IT MATTERS: the skipped branch is taken only when
            // the lattice's own weight rounds to nothing, and both diagnostics
            // below need the lattice for their comparison — so with the stats or a
            // debug view on, the old unconditional path runs unchanged.
            const bool wantLattice = ddgi.edge2.x <= 0.0
                                   || ((1.0 - scw) * (1.0 - ww) > 1e-4)
                                   || wrc.ctl2.y != 0u || wrc.ctl2.z != 0u;
            // A resolved screen/cache hit needs no material unless it won
            // the cell refresh. Debug and audit paths still request the lattice.
            if (wantLattice || updateIdx != WRC_NO_UPDATE)
                h.albedo = wrcHitAlbedo(h, bary);
            if (updateIdx != WRC_NO_UPDATE)
                wrcSubmitLinear(updateIdx, h.pos, h.nrm, h.albedo);

            vec3 lattice = vec3(0.0);
            // The cells hold the radiance LEAVING the patch, in the same unscaled
            // units ddgi_trace produces (hence the skyColor.w here and on the sky
            // line below), so this replaces the whole `albedo x irradiance` product
            // rather than one factor of it.
            if (wantLattice) {
                // Cap the coarse fallback at a closed receiver, just as at
                // the outer edge of the BVH. Never cap a resolved cache hit.
                // A negative hemi disables the cap. Keep one probe lookup across mixed lanes.
                const float hemi = local > 0.0 && indoorF > 0.0 && wrc.params.z > 0.0 ? bakedHemi : -1.0;
                lattice = h.albedo * probeFallbackCapped(h.pos, h.nrm, -dir, hemi);
                rad3 = lattice;
                if (ww  > 0.0) rad3 = mix(rad3, wr * ddgi.skyColor.w, ww);
                if (scw > 0.0) rad3 = mix(rad3, sc, scw);
            } else {
                rad3 = mix(wr * ddgi.skyColor.w, sc, scw);
            }

            // ⭐⭐⭐ MEASURE THE DISAGREEMENT, DO NOT LOOK FOR IT. How far the cache's
            // answer is from the lattice answer it displaced, relative to the
            // lattice — the one number that says whether this cache is worth its
            // 0.3 ms, and the one an eye cannot supply. See the ctrl block.
            if (ww > 0.0 && wrc.ctl2.y != 0u) {
                const vec3  cached = wr * ddgi.skyColor.w;
                const float rel    = length(cached - lattice) / max(length(lattice), 1e-4);
                atomicAdd(wrcCtrl.deltaSum, uint(min(rel, 16.0) * 1024.0));
                atomicAdd(wrcCtrl.deltaCount, 1u);
            }

            hitDist += min(h.dist, tmax) * weight;   // a continued hit (r_gi_escape) stays in the resolve's range
        } else {
            // RADIANCE, not irradiance, and scaled by the same energy the probe
            // rays apply — a miss here has to be worth exactly what a probe's miss
            // was worth, or the swap in ddgiAmbient reads as an exposure change.
            rad3 = ddgiSkyRadiance(dir) * ddgi.skyColor.w;
            hitDist += tmax * weight;
        }

        // r_wrc_debug, applied to HIT AND MISS alike so the view shows the cache
        // and nothing else: 1 = a colour per cell (cell size, LOD rings and
        // collision churn visible at once), 2 = only what the cache contributed,
        // 3 = where it DISAGREES with the lattice (green = agrees, red = replaced
        // the answer outright) — the view that answers "is this cache doing
        // anything" without waiting for the stats line.
        if (wrc.ctl2.z != 0u) {
            if (ww <= 0.0) {
                rad3 = vec3(0.0);
            } else if (wrc.ctl2.z == 1u) {
                rad3 = wrcDebugColor(wkey);
            } else if (wrc.ctl2.z == 2u) {
                rad3 = wr * ddgi.skyColor.w;
            } else {
                const vec3  latt = h.albedo * probeFallback(h.pos, h.nrm, -dir);
                const float rel  = length(wr * ddgi.skyColor.w - latt) / max(length(latt), 1e-4);
                rad3 = vec3(min(rel, 1.0), 1.0 - min(rel, 1.0), 0.0);
            }
        }

        // Convert the additional daylight from the renderer's display
        // space to energy before integrating small, bright sources.
        if (inside > 0.0 && wrc.params3.y > 0.0 &&
            throughOpening(cone,second,ranges,dir,h.dist)) {
            vec3 incoming = h.hit ? exteriorReturn(h, bary, dir) * ddgi.skyColor.w
                                  : (dir.y > 0.0 ? rad3 : vec3(0.0));
            if (!h.hit && dir.y > 0.0)
                rad3 *= 1.0 + (1.0-sparse) * inside * wrc.params3.y;
            vec3 energy = incoming * incoming * weight;
            windowEnergy += energy;
            if (layers && !h.hit) skyEnergy += energy;
            if (pc.sh.x >= 0.5) windowDirection += outerProduct(dir, energy);
        } else if (inside > 0.0 && !h.hit && dir.y > 0.0) {
            rad3 *= 1.0 + inside * wrc.params3.y;
            sawDaylight = true;
        }

        vec3 transmitted = vec3(0.0);
        if (giLeavesEnabled() && h.hit && wrc.ctl2.z == 0u && scw < 1.0) {
            uint seed = wrcMix((uint(px.y)<<16u) | uint(px.x)) ^ uint(i);
            transmitted = giLeafLight(h,bary,seed) * (1.0-scw) * ddgi.skyColor.w;
            rad3 += transmitted;
        }
        // Rare sky paths and fully resolved world-cache returns can carry
        // most of a wall's daylight. Use the existing daylight cap in resolve.
        // Mixed probe/screen estimates retain the normal outlier threshold.
        if (giBalanced && bakedHemi >= 0.0 &&
            ((!h.hit && dir.y > 0.0) || (h.hit && ww >= 0.999 && scw == 0.0)))
            sawDaylight = true;
        rad3 *= openFill;

        // Clamp BEFORE the mean, like the probe trace: one bright outlier out of
        // one or two rays would otherwise dominate the pixel and then live on in
        // the temporal history for dozens of frames.
        //
        // ⭐ THE CEILING IS THE GATHER'S OWN (r_gather_clamp, ddgi.edge.y), NOT the
        // shared params.z. The shared one is sized for a 64-ray probe update; this
        // loop runs ONE ray by default, and the same number that politely trims a
        // 64-sample mean lets a single sample BE the pixel. It applies to the
        // blended rad3, so the screen cache — a rendered HDR pixel, tens of units
        // on a sunlit leaf, and the heaviest tail in the chain — is cut here too.
        // 0 = inherit params.z: the old behaviour, bit-exact.
        const float clampTo = ddgi.edge.y > 0.0 ? ddgi.edge.y : ddgi.params.z;
        const float m = max(max(rad3.r, rad3.g), rad3.b);
        if (layers) {
            // Isolate terms before resolving. Screen reuse is off for diagnostics.
            float scale = m > clampTo ? clampTo / m : 1.0;
            if (view >= 19 && view <= 21) {
                // Independent direct-sun reference at exposed first hits.
                // Same ray and weight for incident, reflected and quantized
                // light. No temporal cell reuse or radiance clamp here.
                rad3 = vec3(0.0);
                if (h.hit && openAbove(h.pos - dir*0.04)) {
                    rad3 = ddgi.sunColor.rgb * rtDirectSun(h, ddgi.sunDir.xyz, ddgi.sunDir.w);
                    if (view != 19) {
                        vec3 rho = wrcHitAlbedo(h, bary);
                        if (view == 21)
                            rho = wrcStoredRho(wrcPackSurf(h.nrm, wrcEncodeRho(rho)));
                        rad3 *= rho;
                    }
                }
            }
            else if (view == 18) rad3 = transmitted * openFill * scale;
            else if (view == 16 || view == 17) {
                // Proxy for exterior exposure, not a room or portal identifier.
                bool exposed = h.hit && openAbove(h.pos - dir*0.04);
                rad3 = h.hit && exposed == (view == 16) ? rad3 * scale : vec3(0.0);
            }
            else if (view == 7) rad3 *= 1.0 - scale;
            else if (view == 2) rad3 = h.hit ? vec3(0.0) : rad3 * scale;
            else if (view == 10 || !h.hit) rad3 = vec3(0.0);
            else {
                vec3 first = vec3(0.0), known = vec3(0.0);
                uint plane = 3u * wrc.ctl.z + slot;
                if (ww > 0.0 && slot <= wrc.ctl.x && plane < uint(wrcList.length())) {
                    uint packed = wrcList[plane];
                    if (packed != 0xffffffffu) {
                        float k = ww * ddgi.skyColor.w * openFill;
                        known = wr * k;
                        first = min(known, (nearSun ? hitSun : wrcUnpackRad(packed)) * k);
                    }
                }
                rad3 = max(vec3(0.0), sunOnly ? first : view == 3 ? first+transmitted : view == 4 ? known-first : rad3-known-transmitted) * scale;
            }
        } else if (m > clampTo) {
            // Cached reflected light has already been averaged. Keep its
            // non-solar part, but still guard direct sun and screen outliers.
            vec3 stable = vec3(0.0);
            if (ddgi.casc.z > 0 && ww > 0.0 && slot <= wrc.ctl.x) {
                uint plane = 3u * wrc.ctl.z + slot;
                if (plane < uint(wrcList.length())) {
                    uint packed = wrcList[plane];
                    if (packed != 0xffffffffu) {
                        vec3 sun = nearSun ? hitSun : wrcUnpackRad(packed);
                        stable = min(rad3, max(wr - sun, vec3(0.0)) *
                            (ww * (1.0-scw) * ddgi.skyColor.w * openFill));
                    }
                }
            }
            vec3 tail = rad3 - stable;
            float peak = max(max(tail.r,tail.g),tail.b);
            rad3 = stable + tail * (clampTo / max(clampTo,peak));
        }

        // Remember one hit well above the pixel's own mean, by its energy.
        float bright = dot(rad3,luminance);
        float energy = bright*weight/float(rays);
        if (bright > 4.0*found.mean && energy > 0.0) {
            keptEnergy += energy;
            if (unitFloat(seed ^ (uint(i)*0x9e3779b9u + 7u))*keptEnergy < energy)
                kept = h.hit ? h.pos : P + dir*8.0;
        }

        rad3 *= weight;
        acc += rad3;
        if (pc.sh.x >= 0.5) {
            accD += outerProduct(dir, rad3);
            dirSum += dir * weight;
        }
    }
    if (!sunOnly && any(greaterThan(windowEnergy, vec3(0.0)))) {
        vec3 extra = sqrt(windowEnergy * float(rays)) * (sparse * inside * wrc.params3.y);
        if (layers && view != 10) {
            // Assign the marginal RMS contribution of exterior hits to bounce one.
            vec3 skyPart = sqrt(skyEnergy * float(rays)) * (sparse * inside * wrc.params3.y);
            extra = view == 2 ? skyPart : view == 3 ? max(extra - skyPart, vec3(0.0)) : vec3(0.0);
        }
        acc += extra;
        if (pc.sh.x >= 0.5)
            for (int c = 0; c < 3; ++c)
                accD[c] += windowDirection[c] * (extra[c] / max(windowEnergy[c], 1e-8));
        sawDaylight = true;
    }
    vec3 irr = acc / float(rays);

    storeGuide(px, kept, keptEnergy, max(mix(found.mean, dot(irr,luminance), found.mean > 0.0 ? 0.1 : 1.0), 1e-6));

    // At the bubble's edge slide back to the probe answer over the same band the
    // cutoff test uses, so the boundary does not sweep a visible seam across the
    // frame as the player walks.
    if (fade < 0.999)
        irr = mix((!layers || view == 9) ? probeFallbackCapped(P,N,viewV,bakedHemi) : vec3(0.0), irr, fade);

    // L1: strip the component along N (see the header — it is the part the cosine
    // lobe cannot measure), scale by 8/3 so that a linear field is reproduced
    // exactly, and fade it on the SAME band the radiance uses. The fade is not
    // decoration: the probe answer this crossfades into is isotropic, so the
    // deviation has to arrive at the boundary already at zero, or the seam the
    // crossfade exists to hide would show up in the direction instead.
    if (pc.sh.x >= 0.5) {
        const float k = (8.0 / 3.0) * fade / float(rays);
        vec3 d[3];
        for (int c = 0; c < 3; ++c) {
            const vec3 a1 = accD[c];
            d[c] = (a1 - dot(a1, N) * N) * k;
        }
        const vec3 unitMoment = (dirSum - dot(dirSum, N) * N) * k;
        shStore(px, d[0], d[1], d[2], unitMoment);
    }

    // Raw alpha carries distance in its magnitude. Its sign tells resolve
    // which samples contain window light. The resolved alpha stays view Z.
    storeRaw(px, vec4(irr, (sawDaylight ? -hitDist : hitDist) / float(rays)));
}
#endif // GI_REFERENCE
