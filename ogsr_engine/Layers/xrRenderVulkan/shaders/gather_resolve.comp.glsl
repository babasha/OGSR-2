#version 450
#extension GL_GOOGLE_include_directive : require
// ===========================================================================
//  xrRenderVulkan — FINAL GATHER RESOLVE: spatial bilateral + temporal EMA.
// ===========================================================================
//  gather.comp deliberately produces a NOISY estimate (one or two rays per
//  pixel). This pass is the other half of it, and in idTech 8's own cost table
//  denoise + upscale are 1.4 ms of the 1.7 ms the whole GI system spends — the
//  tracing is the cheap part. So this is not "a blur added at the end": without
//  it the gather is not a feature, it is a noise generator.
//
//   Spatial and temporal weights:
//
//   * VIEW-DEPTH similarity — the same exp(-|dz|*16/z) gate ssao_blur uses, so
//     indirect light never bleeds across a silhouette (a bright wall's bounce
//     must not wash onto the sky-lit ground 10 m behind it).
//
//   * TEMPORAL history through the motion vectors, with a RELAXED neighbourhood
//     clamp. The clamp bounds ghosting on disocclusion; the slack exists because
//     a tight min/max clamp drags the smooth history back into this frame's
//     narrow jittered range every frame and undoes the accumulation (the lesson
//     ssao_blur already paid for).
//
//  HOW LONG THE LIGHT TAKES TO ARRIVE IS THIS FILTER'S ALPHA, AND IT WAS FIXED
//  ---------------------------------------------------------------------------
//  ⭐⭐⭐ A CONSTANT alpha ANSWERS THE WRONG QUESTION ON THE FIRST FRAME. At 0.92 a
//  pixel needs ~12 frames per e-fold and ~30 to settle, so EVERY pixel the camera
//  newly reveals spends half a second climbing towards a value the very first
//  sample already estimated without bias. That is not denoising — it is a fade-in,
//  and it is what "turn around and wait for the light" actually is.
//
//  The fix is the one every progressive integrator uses: alpha is not a constant,
//  it is n/(n+1) where n is HOW MANY FRAMES THIS PIXEL HAS ACTUALLY ACCUMULATED.
//  Sample 1 is taken whole, sample 2 averages two, sample 3 averages three, and
//  once n passes 1/(1-alpha) the ramp hands over to the exponential window that
//  was always there. ⭐ Same steady state, same noise floor, same cost — the ONLY
//  thing that changes is that the first frames are an unbiased mean instead of 8%
//  of one. `n` lives in its own R32F ping-pong (uAge / outAge).
//
//  ⚠⚠ THE COUNTER IS ONLY HONEST IF IT IS RESET WHEN THE HISTORY IS A STRANGER,
//  and until now nothing checked. The only test was "is prevUV on screen": a pixel
//  disoccluded from BEHIND an object reprojects to a perfectly valid on-screen
//  texel belonging to the occluder, and the neighbourhood clamp below is
//  deliberately loose (three times the local spread), so that stranger was
//  accepted at 92% weight and dragged along — the smear when the player walks.
//
//  Each of the four history texels carries its own view depth in alpha.
//  Check each depth against z + weights.w before interpolating radiance.
//  The CPU expands the relative tolerance for camera rotation. The age
//  comes from the strongest compatible texel. With no support we keep the
//  current spatial result and start at age one.
//
//  ⚠ THE HISTORY IS A PING-PONG, NOT A COPY. The previous frame's resolved image
//  is bound as `uHist` and this frame writes the OTHER one, so there is no blit
//  between them and no frame where a consumer could sample a half-written image.
//
//  THE SH RIDES ALONG ON THE SAME WEIGHTS (r_gather_sh)
//  ----------------------------------------------------
//  With the 2-band SH on, gather.comp also writes an L1 deviation vector per
//  colour channel (see its header). It is the NOISIEST part of the estimate — a
//  single ray always reports a direction, even where the light has none — so it
//  needs this filter more than the radiance does, not less.
//
//  ⚠⚠ IT NEEDS A HARDER FILTER THAN THE RADIANCE, AND THIS WAS MEASURED. The
//  first version shared the radiance's weights and its history weight, and
//  r_gather_debug 5 came back SATURATED: |d| / L0 stood at the limiter's ceiling
//  across the whole frame, which means the term was carrying noise, not
//  direction. The arithmetic agrees — one cosine-sampled ray reports
//  |d| = (8/3)|sin theta| L, about 1.6x the mean it sits next to, so the filter
//  has to remove an order of magnitude more from this channel than from that one.
//
//  Two changes, both from what the quantity IS rather than from taste:
//   * THE SPATIAL GATE compares receiver geometry for both channels.
//   * ITS OWN, LONGER HISTORY (r_gather_sh_temporal, 0.98 against the radiance's
//     0.92). Where light comes FROM changes far more slowly than how much of it
//     arrives, so this channel can afford four times the accumulation — and it
//     needs it: 0.92 leaves ~24 effective samples, and 1.6 / sqrt(24) is still a
//     third of the value it is meant to modulate.
// ===========================================================================

layout(set = 0, binding = 0) uniform sampler2D uDepth;   // full-res prepass depth (D32)
layout(set = 0, binding = 1) uniform sampler2D uRaw;     // this frame's raw gather (rgb = irradiance, abs(a) = mean hit distance, negative flags a daylight path)
layout(set = 0, binding = 2) uniform sampler2D uHist;    // previous frame's RESOLVED gather
layout(set = 0, binding = 3) uniform sampler2D uMV;      // full-res motion vectors (prevUV - curUV)
layout(rgba16f, set = 0, binding = 4) uniform writeonly image2D outResolved;
// The 2-band SH's L1: three tiles stacked vertically (R, G, B channel), each
// texel xyz = that channel's deviation vector. Same ping-pong as the radiance.
layout(set = 0, binding = 5) uniform sampler2D uRawSH;    // this frame's raw L1
layout(set = 0, binding = 6) uniform sampler2D uHistSH;   // previous frame's RESOLVED L1
layout(rgba16f, set = 0, binding = 7) uniform writeonly image2D outSH;
// How many frames the pixel at this texel has accumulated, ping-ponged with the
// radiance. ⚠ NEAREST, unlike the radiance history it travels with: a count
// blended across a disocclusion edge would claim confidence the texel on the far
// side of that edge never earned.
layout(set = 0, binding = 8) uniform sampler2D uAge;
layout(r32f, set = 0, binding = 9) uniform writeonly image2D outAge;
// The normal G-buffer (rgb = worldN*0.5+0.5, a = source tag), read at the SAME uv
// the trace reconstructed its ray basis from — so "same surface" here means the
// same thing it meant when the sample was taken. NEAREST, like the trace reads it.
layout(set = 0, binding = 10) uniform sampler2D uNormal;

layout(push_constant) uniform PC {
    vec4 zp;         // x = proj _33, y = proj _43, z = SH channel live (r_gather_sh), w = the SH's own EMA alpha
    vec4 res;        // xy = gather target size, zw = 1 / size
    vec4 temporal;   // x = EMA alpha (0 = off), y = MV valid, z = history valid, w = spatial radius (texels)
    //   x reserved.
    //   y = r_gather_plane: how much the depth weight compares against the
    //       PLANE through the centre tap instead of against its depth alone.
    //       0 = as shipped. A floor seen at a grazing angle has neighbours at
    //       genuinely different depths, so the shipped test decays with ring
    //       number on the largest surface in the frame - which is exactly the
    //       saturation the measurement found.
    //   z = r_gather_disocc: RELATIVE depth tolerance of the reprojection test,
    //       with the frame's rotation already folded in on the CPU. 0 = OFF, i.e.
    //       exactly the shipped behaviour (accept any on-screen history).
    //   w = the camera's forward advance since the previous frame, in metres:
    //       dot(curEye - prevEye, curFwd). A static point that was z0 away this
    //       frame stood z0 + this far away last frame.
    vec4 weights;
    // x = r_gather_adapt: how much of the n/(n+1) ramp to apply. 1 = the full
    //     progressive mean, 0 = the shipped constant alpha (the A/B), and the
    //     values between trade response for stability continuously.
    // y = the count at which the ramp hands over to the exponential window,
    //     1/(1-alpha) - past it n/(n+1) is already above alpha and min() picks
    //     alpha. Computed on the CPU so the shader never divides by zero here.
    // z = r_gather_ffreject: k of the spatial sigma clip below (0 = off).
    // w reserved.
    vec4 hist;
} pc;

// uAge / outAge hold two numbers: the sample count, plus this many times the
// count of consecutive frames whose whole kernel came back dark.
const float DARK_STEP = 2048.0;
const float DARK_MAX = 15.0;
const float DARK_FROM = 4.0;
const float DARK_FULL = 10.0;

// Storing to a half float may drop the low bits, and an accumulator repeats
// that every frame: at 25 frames of history it cost 3% of the light. Round
// up or down at random in proportion to the remainder, so the mean stays.
vec3 roundHalf(vec3 v, ivec2 px)
{
    uvec3 h = floatBitsToUint(v) ^ (uvec3(px, px.x ^ px.y) * uvec3(73856093u, 19349663u, 83492791u));
    h = (h ^ (h >> 16)) * 0x7feb352du;
    h = (h ^ (h >> 15)) * 0x846ca68bu;
    vec3 r = vec3((h ^ (h >> 16)) >> 8) * (1.0 / 16777216.0);
    vec3 ulp = exp2(max(floor(log2(max(v, vec3(1e-9)))), vec3(-14.0)) - 10.0);
    return floor(v / ulp + r) * ulp;
}

#include "gather_seat.glsl"
// The pixel this texel's rays started from: every question about the surface goes there.
bool seats()
{
    return pc.zp.z > 0.5;
}
vec2 seatOf(vec2 middle)
{
    return seats() ? gatherSeat(ivec2(floor(middle * pc.res.xy)), middle) : middle;
}

float viewDepth(vec2 uv)
{
    const float zndc = texture(uDepth, uv).r;
    return clamp(pc.zp.y / (zndc - pc.zp.x), 0.0, 10000.0);
}

// SPATIAL FIREFLY REJECTION (r_gather_ffreject) ------------------------------
//
// The filter below is a WEIGHTED MEAN, and a mean is not a robust estimator: one
// surviving outlier out of 25 taps still deposits ~1/25 of its brightness on this
// texel, and the receiver's 4-tap upsample then spreads that over a 4x4 block of
// screen pixels. That is why the artefact reads as a DOT rather than as noise, and
// why widening the aperture never helped — more taps dilute the outlier but also
// dilute the signal, so the dot only gets bigger and dimmer.
//
// The ceiling is mean + k*sigma of the 3x3 luminance window. ⚠ COMPUTED WITH ONE
// ROUND OF SIGMA CLIPPING, and that round is the whole point: a lone fireball in
// the window inflates BOTH the mean and the sigma it would be tested against, so
// the naive one-pass statistic quietly excuses the very sample it exists to catch
// (a 8.0 outlier among eight 0.15 neighbours lifts mean+2sigma to ~6, and passes).
// Pass one gets a first mean/sigma, pass two recomputes them from the taps within
// 2 sigma of it — cheap, because the nine luminances are already in registers.
//
// The clip is applied to every tap AND to the centre, before any weighting, so a
// pixel whose own ray came back a fireball is repaired by its neighbourhood rather
// than exported to it. Genuine contrast survives: a real edge inside a 3x3 window
// sits well within 2 sigma of a distribution that contains both of its sides.
#ifdef GI_SEQUENCE
// One sampled texel per screen bin. Frames use disjoint ranges in the
// readback buffer. Negative frame codes enable the controlled step test.
layout(std430, set=0, binding=11) writeonly buffer Timeline { vec4 samples[]; };
uint sequenceFrame() { return uint(abs(pc.zp.w)) - 1u; }
vec4 sequenceRaw(vec2 uv)
{
    vec4 value = texture(uRaw, uv);
    if (pc.zp.w < 0.0 && sequenceFrame() >= 32u && sequenceFrame() < 96u)
        value.rgb = vec3(0.0);
    return value;
}
#endif

float ffLuma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

float ffCeiling(vec2 uv)
{
    if (pc.hist.z <= 0.0) return 1e30;

    float l[9];
    int   n = 0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
            l[n++] = ffLuma(texture(uRaw, uv + vec2(x, y) * pc.res.zw).rgb);

    float s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < 9; ++i) { s1 += l[i]; s2 += l[i] * l[i]; }
    float mean = s1 / 9.0;
    float sd   = sqrt(max(s2 / 9.0 - mean * mean, 0.0));

    // Round two: the same two moments over the taps the first round did not flag.
    // The count cannot reach zero — the mean itself is always within 2 sigma — so
    // no guard is needed beyond the one the divide already has.
    const float lim = mean + 2.0 * sd;
    s1 = 0.0; s2 = 0.0; n = 0;
    for (int i = 0; i < 9; ++i)
        if (l[i] <= lim) { s1 += l[i]; s2 += l[i] * l[i]; ++n; }
    mean = s1 / float(n);
    sd   = sqrt(max(s2 / float(n) - mean * mean, 0.0));

    return mean + pc.hist.z * sd;
}

vec3 ffClip(vec3 c, float cap)
{
    const float l = ffLuma(c);
    return (l > cap) ? c * (cap / max(l, 1e-6)) : c;
}

// THE NORMAL WEIGHT (r_gather_nrmw) ------------------------------------------
//
// idTech 8's spatial denoise weights by normal, depth and hit-distance delta; ours
// had the last two. Depth alone cannot separate two surfaces meeting at an edge —
// a wall and the floor it stands on agree on depth right at the seam — so without
// this the filter either bleeds across the seam or has to buy its selectivity from
// the hit-distance gate, which at 1 spp rejects for BRIGHTNESS as much as for
// geometry. This is the honest half of that job.
//
// ⚠ Returns 1 where either side has no normal. Foliage, grass and terrain write no
// tag (see gbuffer_recon), and a missing normal must never veto a tap: those are
// the surfaces whose neighbourhoods are already hardest to filter.
vec3 nrmAt(vec2 uv)
{
    const vec4 n = texture(uNormal, uv);
    const bool ok = n.a > 0.25 && dot(n.xyz - 0.5, n.xyz - 0.5) > 1e-6;
    return ok ? normalize(n.xyz * 2.0 - 1.0) : vec3(0.0);
}

// One 8x8 group shares the depth and decoded normals for up to a 7x7 filter.
// Sample at each gather texel's own centre, just as the trace pass does. Keep
// out-of-image UVs for the full-resolution clamp-to-edge samplers.
const int halo = 3;
const int pitch = 8 + 2 * halo;
shared vec4 geometry[pitch * pitch]; // xyz = unit normal or zero, w = view depth

shared vec4 radiance[pitch * pitch];
shared float kept[pitch * pitch];    // the share of the sample left in radiance[]
shared vec4 spareAt[pitch * pitch];  // the rest, in cells of 2x2 texels: normal, depth
shared vec4 spare[pitch * pitch];    // rgb = light, a = inside the image
shared uint anySpare;

// With the directional channel only, where one ray serves a 4x4 block of pixels.
bool spreadOn() { return pc.temporal.z > 0.5 && pc.temporal.w >= 1.0 && pc.hist.w > 0.0 && pc.zp.z > 0.5; }

// ONE RARE RAY AGAINST ITS SURROUNDINGS. A path found once in hundreds of rays
// comes back hundreds of times brighter than the light it is a sample of. The
// kernel below hands it out in equal parts to 7x7 texels: a pale square, for as
// long as the history remembers it. Dropping it would darken the room, so it is
// split instead. Up to a few times the light already known here it stays in the
// kernel, the rest goes to a disc eight times larger. Nothing is lost.
// Returns the share that stays. Both loaders must agree on it.
const float SPARE_FROM = 8.0;
float keptShare(vec2 uv, vec3 light)
{
    const float l = ffLuma(light);
    if (l <= 1e-6) return 1.0;
    const vec2 prev = uv + (pc.temporal.y > 0.5 ? texture(uMV, uv).rg : vec2(0.0));
    if (any(lessThan(prev, vec2(0.0))) || any(greaterThanEqual(prev, vec2(1.0)))) return 1.0;
    const vec4 h = texelFetch(uHist, ivec2(prev * pc.res.xy), 0);
    const float limit = SPARE_FROM * max(ffLuma(h.rgb), 1e-5);
    if (l <= limit) return 1.0;
    const float z = viewDepth(uv) + pc.weights.w;
    return abs(h.a - z) <= pc.weights.z * max(z, 1.0) ? limit / l : 1.0;
}

void loadSpare()
{
    const ivec2 origin = ivec2(gl_WorkGroupID.xy) * 8 - 10;
    for (int i = int(gl_LocalInvocationIndex); i < pitch * pitch; i += 64) {
        const ivec2 p = origin + 2 * ivec2(i % pitch, i / pitch);
        vec3 light = vec3(0.0);
        vec2 at = (vec2(p) + 0.5) * pc.res.zw;
        float most = 0.0;
        const bool inside = all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, ivec2(pc.res.xy)));
        if (inside)
            for (int j = 0; j < 4; ++j) {
                const vec2 q = (vec2(p + ivec2(j & 1, j >> 1)) + 0.5) * pc.res.zw;
                if (any(greaterThan(q, vec2(1.0)))) continue;
#ifdef GI_SEQUENCE
                const vec3 c = sequenceRaw(q).rgb;
#else
                const vec3 c = texture(uRaw, q).rgb;
#endif
                const vec3 e = c * (1.0 - keptShare(q, c));
                const float l = ffLuma(e);
                light += e;
                if (l > most) { most = l; at = q; }   // the cell lies where its light does
            }
        if (most > 0.0) at = seatOf(at);
        spareAt[i] = vec4(nrmAt(at), viewDepth(at));
        spare[i] = vec4(light * 0.25, inside ? 1.0 : 0.0);
        if (most > 0.0) atomicOr(anySpare, 1u);
    }
}

vec3 spreadSpare(float z, vec3 normal, vec2 slope, vec3 own)
{
    if (anySpare == 0u) return vec3(0.0);
    const ivec2 p = ivec2(gl_LocalInvocationID.xy);
    vec4 total = vec4(0.0);
    for (int y = 0; y < 11; ++y)
        for (int x = 0; x < 11; ++x) {
            const ivec2 cell = p / 2 + ivec2(x, y);
            const int i = cell.y * pitch + cell.x;
            const vec2 d = vec2(2 * cell - p) - 9.5;
            const vec4 g = spareAt[i];
            float w = 1.0 - smoothstep(36.0, 110.0, dot(d, d));
            w *= spare[i].a * exp(-abs(g.w - (z + dot(slope, d))) * 16.0 / max(z, 0.1));
            if (dot(normal, normal) > 0.0 && dot(g.xyz, g.xyz) > 0.0)
                w *= pow(max(dot(normal, g.xyz), 0.0), pc.hist.w * 0.25);
            total += vec4(spare[i].rgb, 1.0) * w;
        }
    return mix(own, total.rgb / max(total.a, 1e-4), smoothstep(0.25, 2.0, total.a));
}

void loadTile()
{
    const bool split = spreadOn();
    const ivec2 origin = ivec2(gl_WorkGroupID.xy) * 8 - ivec2(halo);
    for (int i = int(gl_LocalInvocationIndex); i < pitch * pitch; i += 64) {
        const ivec2 q = origin + ivec2(i % pitch, i / pitch);
        const vec2 uv = (vec2(q) + 0.5) * pc.res.zw;
        const vec2 at = seatOf(uv);
        const vec3 n = pc.hist.w > 0.0 ? nrmAt(at) : vec3(0.0);
        geometry[i] = vec4(n, viewDepth(at));
#ifdef GI_SEQUENCE
        radiance[i] = sequenceRaw(uv);
#else
        radiance[i] = texture(uRaw, uv);
#endif
        kept[i] = split ? keptShare(uv, radiance[i].rgb) : 1.0;
        radiance[i].rgb *= kept[i];
    }
}

// A tile of the raw SH, addressed by TEXEL. texelFetch and not texture(): the
// neighbourhood taps land on texel centres anyway, and an integer address cannot
// wander into the next tile the way a filtered one can.
vec4 rawSH(ivec2 p, int c)
{
    const ivec2 hi = ivec2(int(pc.res.x) - 1, int(pc.res.y) - 1);
    const ivec2 q  = clamp(p, ivec2(0), hi);
    return texelFetch(uRawSH, ivec2(q.x, q.y + c * int(pc.res.y)), 0);
}

// Reproject colour and directional moments through the same surface mask.
// Depth itself must never be interpolated across a disocclusion.
struct HistoryFootprint {
    ivec2 base;
    vec4 weights;
    vec3 colour;
    ivec2 agePixel;
};

ivec2 historyPixel(ivec2 base, int i)
{
    return clamp(base + ivec2(i & 1, i >> 1), ivec2(0), ivec2(pc.res.xy) - 1);
}

vec3 histNormal(ivec2 p)
{
    const int H = int(pc.res.y);
    return vec3(texelFetch(uHistSH, p, 0).w, texelFetch(uHistSH, ivec2(p.x, p.y + H), 0).w,
                texelFetch(uHistSH, ivec2(p.x, p.y + 2 * H), 0).w);
}

float loadHistory(vec2 uv, float expected, vec3 normal, out HistoryFootprint h)
{
    vec2 p = uv * pc.res.xy - 0.5;
    vec2 f = fract(p);
    h.base = ivec2(floor(p));
    h.weights = vec4(1.0-f.x, f.x, 1.0-f.x, f.x)
              * vec4(1.0-f.y, 1.0-f.y, f.y, f.y);
    h.colour = vec3(0.0);
    h.agePixel = ivec2(0);
    float best = 0.0;
    float tol = pc.weights.z * max(expected, 1.0);
    for (int i = 0; i < 4; ++i) {
        if (h.weights[i] == 0.0) continue;
        ivec2 q = historyPixel(h.base, i);
        vec4 tap = texelFetch(uHist, q, 0);
        if (pc.weights.z > 0.0 && !(abs(tap.a - expected) <= tol)) {
            h.weights[i] = 0.0;
            continue;
        }
        // Neighbouring texels may stand on different surfaces at one depth.
        if (seats() && dot(normal, normal) > 0.0) {
            const vec3 then = histNormal(q);
            if (dot(then, then) > 0.25 && abs(dot(then, normal)) < SEAT_FACING) {
                h.weights[i] = 0.0;
                continue;
            }
        }
        h.colour += tap.rgb * h.weights[i];
        // The strongest surviving tap is the nearest compatible surface.
        if (h.weights[i] >= best) {
            best = h.weights[i];
            h.agePixel = q;
        }
    }
    float mass = dot(h.weights, vec4(1.0));
    // On the move the turns shift: where this surface was, the texel may have stood on the
    // other one. Its neighbour did not, so take the nearest texel of this surface.
    if (mass < 0.25 && seats() && dot(normal, normal) > 0.0) {
        float near = 1e9;
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                const ivec2 q = ivec2(floor(p + 0.5)) + ivec2(x, y);
                const vec2  d = vec2(q) - p;
                if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, ivec2(pc.res.xy))) || dot(d, d) >= near) continue;
                const vec3 then = histNormal(q);
                if (dot(then, then) < 0.25 || abs(dot(then, normal)) < SEAT_FACING) continue;
                const vec4 tap = texelFetch(uHist, q, 0);
                if (pc.weights.z > 0.0 && !(abs(tap.a - expected) <= tol)) continue;
                near = dot(d, d);
                h.base = h.agePixel = q;
                h.colour = tap.rgb;
            }
        if (near < 1e9) { h.weights = vec4(1.0, 0.0, 0.0, 0.0); return 1.0; }
    }
    if (mass < 1e-4) return 0.0;
    h.weights /= mass;
    h.colour /= mass;
    // A tiny surviving corner cannot carry a full history on its own.
    return min(1.0, 4.0 * mass);
}

vec3 histSH(HistoryFootprint h, int c)
{
    vec3 result = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        if (h.weights[i] == 0.0) continue;
        ivec2 q = historyPixel(h.base, i);
        q.y += c * int(pc.res.y);
        result += texelFetch(uHistSH, q, 0).xyz * h.weights[i];
    }
    return result;
}

#ifdef GI_STAGES
#include "gather_capture.glsl"
layout(std430,set=0,binding=11) writeonly buffer StageOutput { ReferencePixel capture[]; };
#endif
layout(local_size_x = 8, local_size_y = 8) in;

// Bound history with samples from the receiving surface. A weak tap
// fades into the centre instead of opening the entire clamp interval.
// Full agreement keeps even a single bright sample at its original value.
vec3 historyBound(vec3 centre, vec3 sampleValue, float weight)
{
    return mix(centre, sampleValue, smoothstep(0.0625, 0.25, weight));
}

shared uint needWide;

// Reuse the 14x14 tile after the ordinary fit. Each cell now spans 2x2
// gather texels. Only combine complete patches on the same surface.
void loadWideTile()
{
    ivec2 origin = ivec2(gl_WorkGroupID.xy) * 8 - 10;
    for (int i = int(gl_LocalInvocationIndex); i < pitch*pitch; i += 64) {
        ivec2 p = origin + 2 * ivec2(i % pitch, i / pitch);
        vec3 light = vec3(0.0), normal = vec3(0.0);
        float lo = 1e30, hi = 0.0;
        for (int j = 0; j < 4; ++j) {
            vec2 q = (vec2(p + ivec2(j & 1, j >> 1)) + 0.5) * pc.res.zw;
            const vec2 s = seatOf(q);
            float z = viewDepth(s);
            lo = min(lo, z);
            hi = max(hi, z);
            normal += nrmAt(s);
#ifdef GI_SEQUENCE
            light += sequenceRaw(q).rgb;
#else
            light += texture(uRaw, q).rgb;
#endif
        }
        bool same = hi - lo < 0.06 * lo && dot(normal, normal) > 15.5;
        geometry[i] = vec4(same ? normalize(normal) : vec3(0.0), (lo + hi) * 0.5);
        radiance[i] = vec4(light * 0.25, 1.0);
    }
}

vec3 wideLight(float z, vec3 normal, vec2 slope, vec3 fallback)
{
    ivec2 p = ivec2(gl_LocalInvocationID.xy);
    vec4 total = vec4(0.0);
    for (int y = 0; y < 11; ++y)
        for (int x = 0; x < 11; ++x) {
            ivec2 cell = p / 2 + ivec2(x, y);
            int i = cell.y * pitch + cell.x;
            vec2 d = vec2(2 * cell - p) - 9.5;
            vec4 g = geometry[i];
            float k = max(0.0, 1.0 - dot(d, d) / 121.0);
            float dz = abs(g.w - (z + dot(slope, d)));
            float w = k*k * exp(-dz * 16.0 / max(z, 0.1));
            w *= pow(max(dot(normal, g.xyz), 0.0), pc.hist.w);
            total += radiance[i] * w;
        }
    return total.a > 1.0 ? total.rgb / total.a : fallback;
}

void main()
{
    // Partial workgroups must populate the halo before out-of-bounds lanes exit.
    const bool spatial = pc.temporal.w >= 1.0;
    if (spatial) {
        if (gl_LocalInvocationIndex == 0u) { needWide = 0u; anySpare = 0u; }
        barrier();
        loadTile();
        if (spreadOn()) loadSpare();
        barrier();
    }
    const ivec2 centre = ivec2(gl_LocalInvocationID.xy) + ivec2(halo);
    const int idx = centre.y * pitch + centre.x;
    // Edge lanes must reach the tile barriers before exiting.
    const ivec2 lane = ivec2(gl_GlobalInvocationID.xy);
    const ivec2 px = min(lane, ivec2(pc.res.xy) - 1);
    const vec2 uv = (vec2(px) + 0.5) * pc.res.zw;
    const vec2 at = seatOf(uv);

#ifdef GI_SEQUENCE
    const vec4 c0 = spatial ? radiance[idx] : sequenceRaw(uv);
#else
    const vec4  c0 = spatial ? radiance[idx] : texture(uRaw, uv);
#endif
    const float z0 = spatial ? geometry[idx].w : viewDepth(at);

    const float ffCap = ffCeiling(uv);

    // Temporal rejection still needs the selected normal with a zero spatial radius.
    const vec3 N0 = spatial ? geometry[idx].xyz
                            : (seats() && pc.hist.w > 0.0 ? nrmAt(at) : vec3(0.0));
    const bool useNormal = pc.hist.w > 0.0 && dot(N0, N0) > 0.0;

    // Narrow daylight paths at a quarter-resolution gather are rare enough
    // to leave moving patches even after reconstruction. Spend an extra
    // ring only on dark static receivers, keeping the plane and normal tests.
    // Raw RR and spatial-off both supply radius zero.
    const float tag = texture(uNormal, at).a;
    // Floors, beds and tables of many houses are objects without baked sky, and
    // they need the same care. Their history follows the object by its motion
    // vector and passes the depth test, so a moving one only adapts more slowly.
    const bool object = tag > 0.77 && pc.zp.z > 0.5;
    const bool darkStatic = (tag > 0.27 && tag < 0.42) || object;
    const int radius = min(int(pc.temporal.w), halo);
    const bool sparse = darkStatic && radius >= 2 && pc.hist.w > 0.0;
    const int R = sparse ? max(radius, 3) : radius;

    // Screen-space depth slope, central differences, in HALF-RES TEXELS: what turns
    // "is my neighbour at MY DEPTH" into "is my neighbour ON MY PLANE".
    // ⚠ CLAMPED, and that cap is the whole safety of it: at a silhouette the
    // difference is not a slope at all, and an unclamped prediction would happily
    // reach across the edge and accept a tap from the surface behind. The cap is a
    // fraction of z0, so it scales with the same distance the tolerance below does.
    vec2 slope = vec2(0.0);
    if (spatial && pc.weights.y > 0.0) {
        const float zxp = geometry[idx + 1].w, zxm = geometry[idx - 1].w;
        const float zyp = geometry[idx + pitch].w, zym = geometry[idx - pitch].w;
        const float cap = max(z0, 0.1) * 0.05;
        slope = clamp(vec2(zxp - zxm, zyp - zym) * 0.5, vec2(-cap), vec2(cap)) * pc.weights.y;
    }

    // A seam between planks or a scrap of paper has a normal of its own, and
    // with no neighbour to share a sample with it prints its single ray as a
    // dot. Accept a wider spread of normals there. A right angle stays rejected.
    float normalPower = pc.hist.w;
    if (spatial && useNormal) {
        float near = 0.0;
        for (int i = 0; i < 9; ++i) {
            const vec4 g = geometry[idx + (i / 3 - 1) * pitch + i % 3 - 1];
            if (i != 4) near += dot(g.xyz, g.xyz) > 0.0 ? pow(max(dot(N0, g.xyz), 0.0), pc.hist.w) : 1.0;
        }
        normalPower *= mix(0.125, 1.0, smoothstep(1.0, 3.0, near));
    }

    // A confirmed path through an opening is sparse on a dark surface.
    // Keep the ordinary sigma clip on all other taps, even on this pixel.
    const float centreCap = c0.a < 0.0 ? max(ffCap, 1.0) : ffCap;
    const vec3 c0f = ffClip(c0.rgb, centreCap);

    // Use unclipped samples, including rejected taps. A single surviving
    // path through a narrow aperture vetoes the fast decay.
    float localPeak = ffLuma(c0.rgb);
    vec3  sum  = c0f;
    float wsum = 1.0;
    // Weighted first and second moments of the tap offsets and of the
    // radiance along them, for the plane fit below.
    vec2 sP = vec2(0.0);
    vec3 sPP = vec3(0.0);   // xx, yy, xy
    vec3 sFx = vec3(0.0), sFy = vec3(0.0);
    vec3 tapHi = c0f;
    vec3  mn   = c0f;
    vec3  mx   = c0f;

    // One column per colour channel, exactly as gather.comp accumulated them.
    const bool shOn = pc.zp.z > 0.5;
    mat3  shCentre = mat3(0.0);
    mat3  shSum = mat3(0.0), shMn = mat3(0.0), shMx = mat3(0.0);
    float shWsum = 1.0;   // its own accumulator: the SH's gate is not the radiance's
    vec3 shUnit = vec3(0.0);
    vec3 shLight = c0f;
    mat3 shProduct = mat3(0.0);
    float shW2 = 1.0;
    if (shOn) {
        const float l = ffLuma(c0.rgb);
        const float scale = R > 0 && l > centreCap ? centreCap / max(l, 1e-6) : 1.0;
        for (int c = 0; c < 3; ++c) {
            const vec4 m = rawSH(px, c);
            shCentre[c] = shSum[c] = shMn[c] = shMx[c] = m.xyz * (scale * (spatial ? kept[idx] : 1.0));
            shUnit[c] = m.w;
        }
        shProduct = outerProduct(shUnit, c0f);
    }


    for (int y = -R; y <= R; ++y)
        for (int x = -R; x <= R; ++x) {
            if (x == 0 && y == 0) continue;
            const int tap = idx + y * pitch + x;
            const vec4 t  = radiance[tap];
            localPeak = max(localPeak, ffLuma(t.rgb));
            const vec4 g = geometry[tap];
            const float zi = g.w;

            // The depth this tap WOULD have if it lay on the centre's plane. With
            // r_gather_plane 0 the slope is zero and this is the shipped test.
            const float zRef = z0 + slope.x * float(x) + slope.y * float(y);
            float w = exp(-abs(zi - zRef) * 16.0 / max(z0, 0.1));
            // Geometry, judged by geometry — see nrmWeight. Applied to the radiance
            // AND to the SH's gate below it: a direction borrowed from a surface
            // facing elsewhere is wrong for exactly the same reason a radiance is.
            if (useNormal && dot(g.xyz, g.xyz) > 0.0)
                w *= pow(max(dot(N0, g.xyz), 0.0), normalPower);
            const float wSH = w;

            // Clipped before it is weighted, and the min/max the temporal clamp
            // rides on are taken from the CLIPPED value too — otherwise a fireball
            // this filter just refused would still widen the window that decides
            // how far the history is allowed to move.
            const float tapCap = t.a < 0.0 ? max(ffCap, 1.0) : ffCap;
            const vec3 tf = ffClip(t.rgb, tapCap);
            sum  += tf * w;
            wsum += w;
            const vec2 p = vec2(x, y);
            sP  += w * p;
            sPP += w * vec3(p.x * p.x, p.y * p.y, p.x * p.y);
            sFx += tf * (w * p.x);
            sFy += tf * (w * p.y);
            if (w > 1e-3) tapHi = max(tapHi, tf);
            const vec3 bound = historyBound(c0f, tf, w);
            mn = min(mn, bound);
            mx = max(mx, bound);

            if (shOn && wSH > 1e-5) {
                // Clip both radiance moments by the same ratio. The unit
                // moment describes sampling geometry, so it stays unscaled.
                const float l = ffLuma(t.rgb);
                const float scale = l > tapCap ? tapCap / max(l, 1e-6) : 1.0;
                shLight += tf * wSH;
                vec3 unitTap;
                for (int c = 0; c < 3; ++c) {
                    const vec4 m = rawSH(px + ivec2(x, y), c);
                    const vec3 v = m.xyz * (scale * kept[tap]);
                    unitTap[c] = m.w;
                    shSum[c] += v * wSH;
                    const vec3 directionBound = historyBound(shCentre[c], v, wSH);
                    shMn[c] = min(shMn[c], directionBound);
                    shMx[c] = max(shMx[c], directionBound);
                }
                shUnit += unitTap * wSH;
                shProduct += outerProduct(unitTap, tf) * wSH;
                shW2 += wSH * wSH;
                shWsum += wSH;
            }
        }

    vec3 val = sum / max(wsum, 1e-4);
    {
        // Where geometry rejects one side of the kernel the surviving taps
        // sit off-centre, and their mean is the light THERE, not here: at a
        // contact it is biased away from the peak. Fit a plane through the
        // same taps and take it at the centre instead. With a symmetric
        // kernel the centroid is zero and this is exactly the mean, and every
        // term is a smooth function of the weights, so taps entering or
        // leaving the footprint move it continuously. The ridge damps the
        // slope where the taps span barely a texel, and the clamp to the taps'
        // own range keeps a noisy fit from extrapolating past what was seen.
        const vec2 c = sP / wsum;
        const float ridge = 0.5;
        const float vxx = sPP.x / wsum - c.x * c.x + ridge;
        const float vyy = sPP.y / wsum - c.y * c.y + ridge;
        const float vxy = sPP.z / wsum - c.x * c.y;
        const float det = vxx * vyy - vxy * vxy;
        const vec3 gx = sFx / wsum - val * c.x;
        const vec3 gy = sFy / wsum - val * c.y;
        const vec3 slopeX = (gx * vyy - gy * vxy) / det;
        const vec3 slopeY = (gy * vxx - gx * vxy) / det;
        val = clamp(val - slopeX * c.x - slopeY * c.y, vec3(0.0), tapHi);
    }
    if (spatial && spreadOn())
        val += spreadSpare(z0, N0, slope, c0.rgb * (1.0 / max(kept[idx], 1e-6) - 1.0));
#ifdef GI_SEQUENCE
    float spatialY = ffLuma(val);
    vec2 seqMV = vec2(0.0);
    float seqWeight = 0.0;
#endif
    // The estimate itself remains admissible when several weak taps add up.
    mn = min(mn, val);
    mx = max(mx, val);
#ifdef GI_STAGES
    if (all(equal(px, lane))) capture[px.y*int(pc.res.x)+px.x].stages = vec4(ffLuma(c0.rgb), ffLuma(val), 0.0, 0.0);
#endif
    mat3 shVal = mat3(0.0);
    if (shOn) {
        // E[tangent(dir)] = 0 under cosine sampling. Subtract the local
        // constant component before accumulating history. Pool across the
        // surface so even one ray per pixel can retain a directional signal.
        // A single isolated tap has no independent baseline (also RR raw).
        // Correct the finite-sample loss only for covariance BETWEEN taps.
        // Rays inside a tap are stratified and share a rotation. Limit the
        // correction to 2x when geometry rejects most of the neighbourhood.
        const vec3 baseline = shWsum > 1.001 ? shLight / shWsum : vec3(0.0);
        const float fraction = shW2 / (shWsum * shWsum);
        const float correction = shWsum > 1.001 ? min(fraction, 0.5) / max(1.0 - fraction, 0.5) : 0.0;
        for (int c = 0; c < 3; ++c) {
            const vec3 dc = baseline[c] * shUnit;
            shVal[c] = (shSum[c] - dc + correction * (shProduct[c] - dc)) / shWsum;
            // Include zero and the corrected estimate in the temporal bounds.
            shMn[c] = min(shMn[c], min(vec3(0.0), shVal[c]));
            shMx[c] = max(shMx[c], max(vec3(0.0), shVal[c]));
        }
    }

    const float alpha = pc.temporal.x;
    // How many frames this pixel will have accumulated once this one is stored.
    // 1 means "only the sample computed above" — the value every rejected or
    // history-less pixel restarts from, so the NEXT frame averages two samples
    // instead of throwing the first one away at 8% weight.
    vec3 current = val;
    float currentWeight = 1.0;
    float ageOut = 1.0;
    float darkOut = 0.0;
    if (alpha > 0.0 && pc.temporal.z > 0.5) {
        const vec2 mv     = (pc.temporal.y > 0.5) ? texture(uMV, at).rg : vec2(0.0);
#ifdef GI_SEQUENCE
        seqMV = mv * pc.res.xy;
#endif
        const vec2 prevUV = uv + mv;
        if (all(greaterThanEqual(prevUV, vec2(0.0))) && all(lessThanEqual(prevUV, vec2(1.0)))) {
            HistoryFootprint footprint;
            const float confidence = loadHistory(prevUV, z0 + pc.weights.w, N0, footprint);
            if (confidence > 0.0) {
                // n/(n+1) while the pixel is young, alpha once it has enough
                // samples for the exponential window to be the tighter of the two.
                // ⚠ min(), not a branch on the count: at the handover frame the two
                // are equal, so the weight is continuous and no pixel ever jumps.
                const float packedAge = texelFetch(uAge, footprint.agePixel, 0).r;
                const float darkFrames = floor(packedAge / DARK_STEP);
                const float n     = max(packedAge - darkFrames * DARK_STEP, 1.0);
                // ⚠ A STRENGTH, NOT A SWITCH, and the reason is a real trade: at one
                // ray per pixel the gather's SHARPNESS came from the temporal
                // accumulation, so a young pixel taking its sample whole leaves the
                // 5x5 spatial blur carrying the whole denoise — flatter, and indoors
                // that costs LEVEL too, because the screen cache's bounce feeds on
                // this pass's own output and a truncated history truncates the
                // bounce with it. 1 = the full ramp, 0 = the shipped constant alpha.
                // Use a longer integration only while the same receiver
                // stays put. Keep the original response during a pan, on
                // disocclusion and on large changes to the incident light.
                const float motion = length(mv * pc.res.xy);
                const float still = 1.0 - smoothstep(0.25, 1.5, motion);
                const vec3 previous = footprint.colour;
                const float change = abs(ffLuma(previous) - ffLuma(val));
                const float stable = sparse ? still * (1.0 - smoothstep(0.08, 0.28, change)) : 0.0;
                const float a = alpha + 0.5 * stable * min(alpha, 1.0 - alpha);
                // A coherent loss of illumination invalidates the long still tail.
                const float prevY = ffLuma(previous);
                // Keep an empty kernel young even after history fades to zero,
                // so returning light does not have to displace a full black history.
                // One dark kernel is no proof: light from a small window reaches
                // only some frames, and dropping the history on each miss lost
                // 12% of it. Wait for a run of them.
                const float dark = R > 0
                    ? 1.0 - smoothstep(0.02, 0.10, localPeak / max(prevY, 1e-5)) : 0.0;
                darkOut = dark > 0.0 ? min(darkFrames + 1.0, DARK_MAX) : 0.0;
                const float loss = dark * smoothstep(DARK_FROM, DARK_FULL, darkOut);
                const float cap = mix(1.0, 0.55, loss);
                const float aEff = min(cap, mix(a, min(a, n / (n + 1.0)), pc.hist.x));

                // On dark static surfaces a small opening can disappear from
                // the entire kernel for a frame. Allow a bounded positive
                // history tail after depth validation, only for still pixels.
                const float tail = darkStatic && R > 0 ? 0.20 * still : 0.0;
                const vec3 range = max(mx - mn, vec3(1e-3));
                // A frame where no neighbour hit the bright path says nothing
                // about the light: the path is rare, not gone. Lowering the
                // history to this frame's taps drops those samples for good.
                // Raw Gather averaged to 100% of the path-traced light in a
                // room lit by one window, the clamped history to 88%. Keep the
                // depth-validated history of a static surface whole. `loss`
                // still releases it when the light really goes out.
                const float retained = spatial && pc.weights.z > 0.0
                    ? confidence * (tag > 0.27 && (tag < 0.77 || object) ? 1.0 : still) : 0.0;
                const vec3 upper = max(mx + max(range, vec3(tail)), previous * retained);
                const vec3 hist = clamp(previous, mn - range, upper);
                // At radius zero mn == mx == the current noisy sample. Clamping
                // to it discards the history of sparse sky paths on static pixels.
                // On a thin frame the centre may be the only surviving
                // estimate. A narrow interval then measures sampling noise.
                // Relax it only for a stationary, depth-validated history.
                const float sparseHistory = spatial && pc.weights.z > 0.0
                    ? still * confidence * (1.0 - smoothstep(1.0, 5.0, wsum))
                    : 0.0;
                const float relax = (!spatial && pc.hist.z <= 0.0) ? still : sparseHistory;
                vec3 history = mix(hist, previous, relax);
#ifdef GI_SEQUENCE
                seqWeight = aEff * confidence;
#endif
                currentWeight = 1.0 - aEff * confidence;
                val = mix(val, history, aEff * confidence);

                // Same clamp shape, per channel, but the SH's OWN alpha — see the
                // header. ⚠ The deviation is SIGNED and centred on zero, so a clamp
                // written against a "brightness" intuition (min 0, scale by the mean)
                // would quietly forbid half of its range; the only bound that means
                // anything here is the neighbourhood's own spread.
                const float alphaSH = mix(max(alpha, pc.zp.w),
                                          min(max(alpha, pc.zp.w), n / (n + 1.0)), pc.hist.x);
                if (shOn)
                    for (int c = 0; c < 3; ++c) {
                        const vec3 r = max(shMx[c] - shMn[c], vec3(1e-3));
                        const vec3 h = clamp(histSH(footprint, c), shMn[c] - r, shMx[c] + r);
                        shVal[c] = mix(shVal[c], h, min(cap, alphaSH) * confidence);
                    }

                // Saturate at the handover point. Letting it run to thousands would
                // make no difference to aEff (min() already picks alpha) and would
                // only cost precision in the R32F it is stored in.
                ageOut = min(n * confidence + 1.0, max(pc.hist.y * (1.0 + stable), 1.0));
                ageOut = mix(ageOut, 1.0, loss);
            }
        }
    }

    if (spatial) {
        bool young = sparse && useNormal && alpha > 0.0 && ageOut < 8.0;
        if (young) atomicOr(needWide, 1u);
        barrier();
        if (needWide != 0u) loadWideTile();
        barrier();
        if (young) {
            float fade = 1.0 - smoothstep(3.0, 8.0, ageOut);
            val += (wideLight(z0, N0, slope, current) - current) * (currentWeight * fade);
        }
    }
    if (any(notEqual(px, lane))) return;

    // ⚠ALPHA IS THE VIEW DEPTH, not the hit distance any more. The receivers need
    // it to upsample this half-res image without smearing across silhouettes
    // (ddgi_receiver::gatherUpsample), and that is worth more than republishing a
    // number only the debug view read — which now takes the RAW hit distance
    // instead, straight from the buffer that produced it.
#ifdef GI_SEQUENCE
    const ivec2 grid = ivec2(128,72);
    ivec2 size = ivec2(pc.res.xy);
    ivec2 bin = px * grid / size;
    // Last pixel in each bin, even if extent is not a multiple of grid.
    if (all(notEqual(bin, (px+1)*grid/size))) {
        uint i = 2u * (sequenceFrame()*9216u + uint(bin.y*128+bin.x));
        samples[i] = vec4(ffLuma(c0.rgb),spatialY,ffLuma(val),z0);
        samples[i+1u] = vec4(seqMV,seqWeight,ageOut);
    }
#endif
    imageStore(outResolved, px, vec4(roundHalf(max(val, vec3(0.0)), px), z0));
    // ⚠ WRITTEN FOR EVERY TEXEL, EVERY FRAME, including the ones that took no
    // history. The image is a ping-pong, so a texel left unwritten would keep the
    // count from TWO frames ago and quietly claim confidence it does not have.
    imageStore(outAge, px, vec4(ageOut + DARK_STEP * darkOut, 0.0, 0.0, 0.0));

    if (shOn) {
        const int H = int(pc.res.y);
        // The spare lanes carry the normal of the surface this texel stands on, one
        // axis per tile. Zero = grass, trees and terrain, which write none.
        const vec3 N = nrmAt(at);
        for (int c = 0; c < 3; ++c)
            imageStore(outSH, ivec2(px.x, px.y + c * H), vec4(shVal[c], N[c]));
    }
}
