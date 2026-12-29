#version 460
#extension GL_GOOGLE_include_directive : require
// xrRenderVulkan — DDGI irradiance blend: this frame's rays -> one probe's
// octahedral irradiance map, mixed into history.
//
// One workgroup per probe, one thread per texel of the (N+2)^2 tile. Each
// INTERIOR texel stands for a direction, and integrates every ray weighted by
// max(0, dot(texelDir, rayDir)) — the cosine lobe around that direction.
//
// The result stored is the cosine-weighted MEAN RADIANCE, not radiance times pi.
// That is deliberate: this engine's direct lighting is `albedo * sun_color * NdL`
// with no radiometric normalisation, so a probe that integrated the physical
// convention would come out consistently darker than every surface beside it.
// Matching the engine matters more here than matching radiometry — the same call
// rt_shade.glsl documents.
//
// The border texels are filled in the SAME dispatch, from shared memory rather
// than by reading the image back: the interior values are computed, published to
// shared, and only then does every thread (interior and border alike) write its
// texel. That avoids a second dispatch and an intra-dispatch image round-trip.

#define DDGI_LIGHT_STEP
#define DDGI_SET      0
#define DDGI_B_CONSTS 0
#include "ddgi_common.glsl"
#define WORK_SET 1
#define DDGI_WRITE_ERROR
#include "ddgi_work.glsl"

layout(std430, set = 0, binding = 1) readonly buffer DDGIRays { vec4 rayIn[]; };
layout(rgba16f, set = 0, binding = 2) uniform image2D irrImage;

const int N    = DDGI_IRR_N;      // 6
const int TILE = DDGI_IRR_N + 2;  // 8

layout(local_size_x = 8, local_size_y = 8) in;

const int kMaxRays = 96;
shared vec4 sRad[kMaxRays];   // rgb = radiance, a = distance (unused here)
shared vec4 sDir[kMaxRays]; // xyz direction, w inverse sampling density
shared vec3 sVal[N][N];       // NEW estimates first, then the blended interior (see the two barriers)
shared float sPriorError;
shared float sMeanError;     // estimated standard error of the rotated set
shared float sPrevL[N][N];    // history luminance — the probe-mean change test reads it

float probeBrightness(float mean)
{
    return smoothstep(0.015, 0.08, mean);
}

void main()
{
    const int casc  = ddgi.layout_.w;                    // the cascade this frame updates
    const int probe = scheduledProbe(gl_WorkGroupID.x);             // slot WITHIN that cascade
    if (probe >= ddgi.casc.y) return;
    const int gprobe = ddgiGlobalProbe(casc, probe);      // where it lives in the shared atlas

    // The rotated set only: rays [0, F) are the fixed relocation rays and carry no
    // radiance (ddgiProbeRayDir in ddgi_common.glsl). F = 0 is the old loop.
    const int rays   = min(ddgiBlendRays() + rayDelta(gl_WorkGroupID.x), kMaxRays);
    const int lane   = int(gl_LocalInvocationIndex);

    // The probe's strip texel: the "just moved" flag and the classification bit.
    // Read by every thread, before any barrier, because an inactive probe that is
    // not due for its refresh leaves the WHOLE WORKGROUP here — history untouched.
    const int flags = (ddgi.reloc.z != 0) ? int(round(imageLoad(irrImage, ddgiOffsetTexel(gprobe)).w)) : 0;
    const ivec3 absC = ddgiSlotToAbs(ddgiSlotCoord(probe), casc);
    const bool  isNew = ddgiSlotIsNew(absC, casc);
    if (!isNew && ddgiSkipInactive(probe, flags)) return;

    // Cache the ray set once per probe: 64 threads each reading all 32 rays would
    // be 2048 loads per workgroup instead of 32.
    for (int r = lane; r < rays; r += 64) {
        sRad[r] = rayIn[blendRayIndex(gl_WorkGroupID.x, probe, r)];
        sDir[r] = guidedRay(r, rays, guideCode(gl_WorkGroupID.x));
        // One bad ray would otherwise stay in the probe for good: NaN survives any blend
        // weight, zero included, and the next bounce carries it to the neighbours.
        if (any(isnan(sRad[r].rgb)) || any(isinf(sRad[r].rgb))) { sRad[r] = vec4(0.0); sDir[r].w = 0.0; }
    }
    barrier();

    const ivec2 xy       = ivec2(gl_LocalInvocationID.xy);
    const bool  interior = (xy.x >= 1 && xy.x <= N && xy.y >= 1 && xy.y <= N);

    const int   ppr      = ddgi.layout_.x;
    const ivec2 tileBase = ivec2(gprobe % ppr, gprobe / ppr) * TILE;
    // Batches this history is the plain mean of, kept in the tile's alpha. While they
    // are few, a fixed weight would let one lucky ray stand out for seconds.
    float batches = isNew ? 0.0 : imageLoad(irrImage, tileBase + ivec2(1)).a;

    // One bright ray through a small opening can fool the relative-change
    // detector in a dark room. Estimate uncertainty from the actual rays, not
    // the 36 correlated texels. The existing tile barrier publishes the result.
    const bool stabilize = ddgi.prevBase[0].w != 0;
    const bool guiding = ddgi.prevBase[4].w != 0;
    if ((stabilize || ddgi.prevBase[3].w != 0 || guiding) && lane == 0) {
        sPriorError = 0.0;
        vec3 moment = vec3(0.0);
        float sumL = 0.0, sumSq = 0.0;
        for (int r = 0; r < rays; ++r) {
            float lum = dot(sRad[r].rgb, vec3(0.2126, 0.7152, 0.0722));
            lum *= sDir[r].w;
            if (guiding) moment += lum * sDir[r].xyz;
            sumL += lum;
            sumSq += lum * lum;
        }
        float n = float(max(rays, 2));
        sMeanError = sqrt(max(0.0, sumSq - sumL * sumL / n) / (n * (n - 1.0)));
        if (ddgi.prevBase[3].w != 0 || guiding) {
            // Estimate relative error at the BASE sample count. Using the
            // actual count here makes donors and recipients swap every visit.
            float mean = sumL / n;
            float error = sMeanError * sqrt(n / float(ddgiBlendRays()));
            float score = error / (mean + 0.005);
            int at = ddgi.casc.y + (ddgi.casc.x * ddgi.casc.y + 31) / 32 + gprobe;
            uint fresh = 1u + uint(clamp(score * 512.0, 0.0, 254.0));
            uint prior = work.slots[at] & 255u;
            // Missing a small bright patch can give a black batch with zero
            // measured variance. Recover the previous relative standard error
            // at this batch size, excluding obsolete geometry and new slots.
            if (ddgi.prevBase[0].w == 2 && prior > 1u && !isNew && !ddgiDirty(absC, casc) &&
                (flags & DDGI_FLAG_MOVED) == 0)
                sPriorError = float(prior - 1u) / 512.0 * sqrt(float(ddgiBlendRays()) / n);
            uint filtered = isNew || prior == 0u || ddgiDirty(absC, casc)
                ? fresh : (prior * 3u + fresh + 2u) / 4u;
            // Use a directional first moment, not the brightest individual ray.
            // Broad or mutually opposing sources fall back to uniform sampling.
            uint code = 0u;
            if (guiding && mean > 0.002 && filtered >= 48u && length(moment) > 0.45 * sumL) {
                vec3 axis = normalize(moment);
                uint old = guideCode(gl_WorkGroupID.x);
                if (old != 0u && (flags & DDGI_FLAG_MOVED) == 0) {
                    vec3 last = guideAxis(old);
                    if (dot(axis, last) > 0.5) axis = normalize(mix(last, axis, 0.35));
                }
                uvec2 q = uvec2(round(clamp(ddgiOctEncode(axis)*0.5 + 0.5, 0.0, 1.0)*63.0));
                code = 1u + q.x + 64u*q.y;
            }
            work.slots[at] = filtered | (code << 8);
        }
    }

    // Live across the barriers below: the estimate, the history texel and the
    // blend weight belong to THIS thread's texel, but the weight is only settled
    // after the whole probe's means are known.
    vec3  val  = vec3(0.0);
    vec3  prev = vec3(0.0);
    float hyst = 0.0;

    if (interior) {
        const ivec2 ic  = xy - ivec2(1);
        const vec3  dir = ddgiTexelDir(ic, N);

        vec3  sum = vec3(0.0);
        float wsum = 0.0;
        for (int r = 0; r < rays; ++r) {
            const float w = max(0.0, dot(dir, sDir[r].xyz)) * sDir[r].w;
            if (w > 1e-4) { sum += sRad[r].rgb * w; wsum += w; }
        }
        val = (wsum > 1e-6) ? (sum / wsum) : vec3(0.0);

        // A slot that scrolled into the window this frame holds a stranger's
        // measurement; taking the new value whole is the only correct blend.
        //
        // ⭐ A PROBE THAT JUST MOVED IS THE SAME CASE. Relocation can slide a probe
        // most of a cell in one update, and the history in this tile was measured
        // from where it used to stand — with the hysteresis at 0.97 that stale
        // answer would outlive the move by ~30 updates and smear the very leak the
        // move was meant to fix. The relocation pass flags such a probe in w of its
        // offset texel; the flag is written AFTER this blend, so what we read here
        // is "did it move since the measurement this history is made of", which is
        // exactly the question.
        // `flags` is 0 while relocation is off — the strip is all zeroes then
        // anyway, and this keeps the blend bit-for-bit as it was.
        const bool  jumped = (flags & DDGI_FLAG_MOVED) != 0;
        // An inactive probe on its refresh carries `period` updates' worth of
        // change in one; ddgiRefreshHysteresis is plain grid.y otherwise.
        hyst = (isNew || jumped) ? 0.0 : min(ddgiRefreshHysteresis(ddgi.grid.y, flags), ddgiDirty(absC, casc) ? 0.65 : 1.0);

        // Fixed dirty-brick gain, independent of this batch's radiance.
        if (ddgi.lightStep.w > 0.0 &&
            distance(ddgiLatticePos(absC, casc), ddgi.lightStep.xyz) < ddgi.lightStep.w)
            batches = min(batches, 0.65 / 0.35);
        if (jumped) batches = 0.0;
        hyst = min(hyst, batches / (batches + 1.0));

        prev = imageLoad(irrImage, tileBase + xy).rgb;
        if (any(isnan(prev)) || any(isinf(prev))) { prev = val; hyst = 0.0; }

        // Publish the RAW estimate first: the adaptive-hysteresis test below needs
        // the whole probe's new mean before any texel commits to a blend weight.
        sVal[ic.x][ic.y]   = val;
        sPrevL[ic.x][ic.y] = dot(prev, vec3(0.2126, 0.7152, 0.0722));
    }
    barrier();

    // ADAPTIVE HYSTERESIS (r_ddgi_fast, rides in ddgi.indoor.w) — a probe whose
    // fresh measurement DISAGREES with its history sheds that history fast.
    //
    // ⭐WHY: the fixed 0.95 is tuned for noise, but the bounce feedback multiplies
    // its settling time by ~1/(1-albedo_eff) — with the boosted albedo near the
    // 0.9 cap, a WRONG initial level (run into a house whose interior was until
    // now answered by a coarse cascade full of street-lit probes) takes 10-30
    // SECONDS to decay: the measured "забежал в дом — супер ярко, жди полминуты"
    // (27-08). The test is the PROBE-MEAN over the tile — 36 texels x 64 cosine-
    // weighted rays — whose frame noise is a few percent, far under the 0.25
    // threshold, so noise cannot trigger it; a x2 brightness step scores ~0.5
    // and drops the blend toward the floor, cutting the settle to ~1-2 s.
    if (interior && ddgi.indoor.w > 0.0 && hyst > 0.0) {
        float mNew = 0.0, mPrev = 0.0;
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                mNew  += dot(sVal[x][y], vec3(0.2126, 0.7152, 0.0722));
                mPrev += sPrevL[x][y];
            }
        float change = abs(mNew - mPrev);
        if (stabilize) {
            float level = max(mNew, mPrev) / float(N * N);
            float dark = 1.0 - probeBrightness(level);
            float uncertainty = 1.5 * dark * sMeanError * float(N * N);
            if (mNew < mPrev)
                uncertainty = max(uncertainty, sPriorError * mPrev);
            change = max(0.0, change - uncertainty);
        }
        const float rel = change / max(max(mNew, mPrev), 1e-3);
        // A miss in a dark probe has almost no measured variance. Letting
        // that batch set its own gain erases rare paths through openings.
        // In steady light use the ordinary history weight there. Use the
        // previous level for the transition, independent of this ray set.
        // Keep fast response to daylight steps and dirty bricks.
        float k = smoothstep(0.25, 1.0, rel);
        if (ddgi.prevBase[0].w == 2 && !ddgiDirty(absC, casc))
            k *= probeBrightness(mPrev / float(N * N));
        hyst = mix(hyst, min(ddgi.indoor.w, hyst), k);
    }
    barrier();   // every thread past the mean loop before any texel overwrites sVal

    if (interior) {
        const ivec2 ic = xy - ivec2(1);
        val = mix(val, prev, hyst);
        sVal[ic.x][ic.y] = val;
    }
    barrier();

    // Border: an octahedral map wraps to the OPPOSITE edge, mirrored. Without
    // this a bilinear tap at a tile edge would read its neighbour probe's texels
    // and every probe would show a seam.
    ivec2 src = xy;
    if (xy.x == 0 && xy.y == 0)                 src = ivec2(N, N);
    else if (xy.x == 0        && xy.y == N + 1) src = ivec2(N, 1);
    else if (xy.x == N + 1    && xy.y == 0)     src = ivec2(1, N);
    else if (xy.x == N + 1    && xy.y == N + 1) src = ivec2(1, 1);
    else if (xy.x == 0)                         src = ivec2(1, N + 1 - xy.y);
    else if (xy.x == N + 1)                     src = ivec2(N, N + 1 - xy.y);
    else if (xy.y == 0)                         src = ivec2(N + 1 - xy.x, 1);
    else if (xy.y == N + 1)                     src = ivec2(N + 1 - xy.x, N);

    const vec3 outVal = sVal[src.x - 1][src.y - 1];
    imageStore(irrImage, tileBase + xy, vec4(outVal, min(batches + 1.0, 1024.0)));
}
