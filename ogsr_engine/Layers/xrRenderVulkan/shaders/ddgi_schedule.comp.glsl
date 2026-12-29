#version 460
#extension GL_GOOGLE_include_directive : require
#define DDGI_SET 0
#define DDGI_B_CONSTS 0
#include "ddgi_common.glsl"

// One group owns the entire cascade. Each lane counts a contiguous range, then
// writes its disjoint queue intervals. No global atomic races for the last slot.
layout(local_size_x = 128) in;
layout(std430, binding = 1) buffer DDGIWork {
    uint args[9];
    uint slots[]; // local queue followed by the global demand bitset
} work;
layout(std430, binding = 2) writeonly buffer ScheduleStats {
    uvec4 totals; // cascade, available, scheduled, rays per scheduled probe
    uvec4 detail; // new, visible (excluding new), visible scheduled, background scheduled
    uvec4 trades; // pairs, rays per trade, opening-guided, all guided
} stats;
shared uint pairs, guided, throughOpening;
struct Opening { vec4 centerWidth; vec4 normalSamples; };
layout(push_constant) uniform Apertures { Opening opening[4]; } portals;

// Level mode reads a world-space hash table after the score history.
// Its records are two-sided. The camera mode uses the original four hints.
// This never bypasses an occluder. A false positive costs sampling efficiency.
uint openingProposal(uint p)
{
    int c = ddgi.layout_.w;
    if (ddgiSpacing(c) > 2.0) return 0u;
    vec3 pos = ddgiLatticePos(ddgiSlotToAbs(ddgiSlotCoord(int(p)), c), c);
    float best = 0.0;
    uint code = 0u;
    bool level = ddgi.prevBase[4].w == 3;
    uint probes = uint(ddgi.casc.x * ddgi.casc.y);
    uint table = uint(ddgi.casc.y) + (probes+31u)/32u + probes;
    uint first=0u, end=4u;
    if (level) {
        ivec2 cell = ivec2(floor(pos.xz / 8.0));
        uint bin = (uint(cell.x)*73856093u ^ uint(cell.y)*19349663u) & 4095u;
        first = work.slots[table + bin];
        end = work.slots[table + bin + 1u];
    }
    for (uint i = first; i < end; ++i) {
        Opening a;
        if (level) {
            uint at = table + work.slots[table+i];
            for (uint k=0u; k<4u; ++k) {
                a.centerWidth[k] = uintBitsToFloat(work.slots[at+k]);
                a.normalSamples[k] = uintBitsToFloat(work.slots[at+4u+k]);
            }
        } else a = portals.opening[i];
        float width = a.centerWidth.w;
        if (width <= 0.0) break;
        vec3 to = a.centerWidth.xyz - pos;
        float d2 = dot(to,to);
        float side = -dot(to, a.normalSamples.xyz);
        if (level) side = abs(side);
        if (side < 0.20 || d2 > 64.0 || side*side < 0.09*d2) continue;
        float score = width*width * side * inversesqrt(d2) / d2;
        if (a.normalSamples.w < 2.0) score *= 0.5;
        if (score <= best) continue;
        best = score;
        uvec2 q = uvec2(round(clamp(ddgiOctEncode(to)*0.5 + 0.5, 0.0, 1.0)*63.0));
        code = 1u + q.x + 64u*q.y;
        // The four octahedral corners all encode the same pole. Reserve
        // zero for uniform and reuse the first corner for the last one.
        if (d2 > 6.25 * width*width)
            code = 4096u + (code == 4096u ? 1u : code);
    }
    return code;
}
shared uvec3 prefix[128];

uint priorityOf(uint p)
{
    int c = ddgi.layout_.w;
    ivec3 cell = ddgiSlotToAbs(ddgiSlotCoord(int(p)), c);
    if (ddgiSlotIsNew(cell, c) || ddgiDirty(cell, c)) return 0u;
    int gp = ddgiGlobalProbe(c, int(p));
    uint mask = work.slots[ddgi.casc.y + (gp >> 5)];
    if ((mask & (1u << (gp & 31))) != 0u) return 1u;
    // Stable pages keep all visible demand and rotate through offscreen
    // probes in sixteen visits. Fresh and dirty slots already won above.
    if (ddgiPaged(c) && (ddgiBrick(ddgiSlotCoord(int(p)), c).w & 256) != 0 &&
        ((p + uint(ddgi.classify.z)) & 15u) != 0u) return 3u;
    // Preserve the original staggered quarter when the budget is disabled.
    if (abs(ddgi.classify.w) == 1 && ((p + uint(ddgi.classify.z)) & 3u) != 0u) return 3u;
    return 2u;
}

void main()
{
    uint n = uint(ddgi.casc.y);
    uint lane = gl_LocalInvocationIndex;
    uint limit = uint(abs(ddgi.classify.w) - 1);
    uint budget = limit == 0u ? n : min(limit, n);
    // Advance the start within each cascade independently. Even under sustained
    // visible demand the background gets a turn, including off-screen bounces.
    uint step = max(1u, budget / 8u);
    uint start = ((uint(ddgi.classify.z) % n) * step) % n;
    uint first = n * lane / 128u;
    uint end = n * (lane + 1u) / 128u;
    uvec3 count = uvec3(0);
    for (uint i = first; i < end; ++i) {
        uint k = priorityOf((start + i) % n);
        if (k < 3u) count[k]++;
    }
    prefix[lane] = count;
    barrier();
    for (uint stride = 1u; stride < 128u; stride *= 2u) {
        uvec3 delta = lane >= stride ? prefix[lane - stride] : uvec3(0);
        barrier();
        prefix[lane] += delta;
        barrier();
    }

    uvec3 total = prefix[127];
    // New slots and up to two geometry-dirty blocks take precedence over
    // the soft budget. Spare capacity refreshes up to a quarter.
    uint room = max(budget, total.x) - total.x;
    uint quota = room == 1u ? uint((ddgi.classify.z & 7) == 0) : room / 2u;
    uint reserve = limit == 0u ? 0u : min(total.z, min(step, quota));
    uint visible = min(total.y, room - reserve);
    uint background = min(total.z, min(room - visible, (n + 3u) / 4u));
    uvec3 take = uvec3(total.x, visible, background);
    uvec3 base = uvec3(0, total.x, total.x + visible);
    uvec3 rank = prefix[lane] - count;
    uint offset = n + (uint(ddgi.casc.x) * n + 31u) / 32u + uint(ddgi.layout_.w) * n;
    uint localGuided = 0u, localOpening = 0u;
    if (lane == 0u) {
        uint size = base.z + background;
        uint rays = uint(ddgi.dims.w);
        work.args[0] = (size * rays + 63u) / 64u;
        work.args[3] = size;
        work.args[6] = (size + 63u) / 64u;
        for (int i = 0; i < 9; i += 3) {
            work.args[i + 1] = 1u;
            work.args[i + 2] = 1u;
        }
        if (ddgi.classify.w < 0) {
            stats.totals = uvec4(ddgi.layout_.w, n, size, rays);
            stats.detail = uvec4(total.xy, visible, background);
            stats.trades = uvec4(0);
            pairs = 0u;
            guided = 0u;
            throughOpening = 0u;
        }
    }
    for (uint i = first; i < end; ++i) {
        uint p = (start + i) % n;
        uint k = priorityOf(p);
        if (k < 3u && rank[k] < take[k]) {
            // Snapshot the proposal for both blends before irradiance writes
            // next visit's history. Geometry needs no prior measurement.
            uint guide = ddgi.prevBase[4].w >= 2 ? openingProposal(p) : 0u;
            if (guide != 0u) ++localOpening;
            else if (ddgi.prevBase[4].w != 0 && k != 0u)
                guide = (work.slots[offset + p] >> 8) & 8191u;
            if (guide != 0u) ++localGuided;
            work.slots[base[k] + rank[k]] = p | (guide << 17);
            rank[k]++;
        }
    }
    if (ddgi.prevBase[4].w != 0 && ddgi.classify.w < 0) {
        barrier();
        atomicAdd(guided, localGuided);
        atomicAdd(throughOpening, localOpening);
        barrier();
        if (lane == 0u) stats.trades.zw = uvec2(throughOpening, guided);
    }
    if (ddgi.prevBase[3].w == 0) return;
    memoryBarrierBuffer();
    barrier();

    // The front of the queue belongs to new/invalidated probes. They keep
    // their full rate. Pair visible and background entries from opposite
    // ends, never touching a pair twice, even with an odd queue length.
    uint size = base.z + background;
    uint localPairs = 0u;
    for (uint i = total.x + lane; i < size / 2u; i += 128u) {
        uint j = size - 1u - i;
        uint a = work.slots[i], b = work.slots[j];
        uint sa = work.slots[offset + (a & 0x1ffffu)] & 255u;
        uint sb = work.slots[offset + (b & 0x1ffffu)] & 255u;
        // Never take samples from unknown probes or two similarly noisy
        // probes. At 64 rays, 52 units is about 10% relative standard error.
        if (min(sa,sb) == 0u || min(sa,sb) > 52u || max(sa,sb) < 65u) continue;
        work.slots[i] = a | ((sa > sb ? 2u : 1u) << 30);
        work.slots[j] = b | ((sb > sa ? 2u : 1u) << 30);
        ++localPairs;
    }
    if (ddgi.classify.w < 0) {
        atomicAdd(pairs, localPairs);
        barrier();
        if (lane == 0u) stats.trades = uvec4(pairs, ddgi.prevBase[3].w, throughOpening, guided);
    }
}
