#version 450
#extension GL_GOOGLE_include_directive : require
// xrRenderVulkan — VSM grass-caster binning, near/far STATIC-CACHE HYBRID. One thread
// per grass instance slot in the GPU-driven detail buffer (VisibleSSBO, previous frame
// — grass gen runs AFTER the VSM atlas in the frame, so casting uses 1-frame-stale
// instances; invisible since grass is near-static). For each VALID, NEAR instance
// append a COMPACT (instance, page-slot) PAIR for every accepted page its light-space
// footprint overlaps. The page pass draws exactly pairCount[type] instances per type
// via indirect. A single dispatch bins L0 to the dynamic atlas and L1/L2
// to dirty static slots. Mode 1 freezes L0. Mode 2 keeps all levels dynamic.
// The receiver reads the FINEST resident level per point (vsmSelect), so the L0/L1
// boundary is exact and needs no transition logic: pages entering/leaving the L0
// window are re-marked/re-rendered by the existing residency machinery.
#include "vsm_common.glsl"

layout(local_size_x = 64) in;

struct DetailInstance { vec4 row0, row1, row2, color; };   // 64 B (matches DetailInstance; translation = row*.w)
layout(set = 0, binding = 0) readonly buffer Visible  { DetailInstance inst[]; };
layout(set = 0, binding = 1) readonly buffer Indirect { uint indirect[]; };       // 5 u32 / type, instanceCount @ +1
#define VSM_PARAMS_SET     0
#define VSM_PARAMS_BINDING 2
#include "vsm_params.glsl"   // VsmParams UBO (clipmap view/levels/depth)
layout(binding=3) readonly buffer PageTable { uint pageTable[]; };
layout(binding=4) writeonly buffer GrassPairs { uint pairs[]; };
layout(binding=5) buffer Stats { uint stats[]; };
layout(binding=6) buffer DynUsed { uint dynUsed[]; };
layout(binding=7) buffer PairCount { uint pairCount[]; };
layout(binding=8) readonly buffer StaticTable { uint staticTable[]; };
layout(binding=9) writeonly buffer StaticPairs { uint staticPairs[]; };
layout(binding=10) readonly buffer Dirty { uint dirty[]; };
layout(binding=11) buffer StaticCount { uint staticCount[]; };
struct GrassBounds { vec4 center; vec4 extent; };
layout(binding=12) readonly buffer Work { uint args[72]; GrassBounds bounds[]; };

layout(push_constant) uniform Push {
    uint sectionSize;   // per-type stride in VisibleSSBO (instances)
    uint typeCount;
    uint pairSection;   // per-type pair-arena capacity (per-mode buffer)
    uint mode;          // 0 = hybrid | 1 = static L1..L2 dirty | 2 = dyn L0..L2 (no-hybrid fallback)
    vec4 camRange;      // xyz = camera world pos, abs(w) = max cast distance, negative enables fade
    uint staticSection, diagnostics;
} pc;

void main()
{
    uint group = gl_WorkGroupID.x;
    // Upper bound on the 64 prefix offsets. Empty types have equal offsets.
    uint type = 0u;
    for (uint step = 32u; step != 0u; step >>= 1u)
        if (args[6u + type + step] <= group) type += step;
    uint local = (group - args[6u + type]) * 64u + gl_LocalInvocationIndex;
    if (local >= min(indirect[type * 5u + 1u], pc.sectionSize)) return;
    uint g = type * pc.sectionSize + local;
    bool diag = pc.diagnostics != 0u;
    DetailInstance di = inst[g];
    vec3 center = vec3(di.row0.w, di.row1.w, di.row2.w);
    vec3 delta = center - pc.camRange.xyz;
    if (dot(delta, delta) > pc.camRange.w * pc.camRange.w) return;
    if (pc.camRange.w < 0.0) {
        // World-locked dither, shared by dynamic and cached pages. Never use frame noise here.
        float pick = fract(52.982 * fract(dot(center.xz, vec2(0.06711056, 0.00583715))));
        if (pick < smoothstep(VSM_GRASS_FADE_NEAR, VSM_GRASS_FADE_FAR, length(delta))) return;
    }
    if (diag && pc.mode != 1u) atomicAdd(stats[4], 1u);   // diag: candidates past the count+distance culls (count once)

    // Append a pair for EVERY accepted page the tuft's light-space footprint
    // overlaps, per level up to a 4x4 window. An L0 page is only 0.75 m — smaller
    // than a tuft — and the page VS hard-clips to page bounds; a 4-CORNER probe
    // missed the MIDDLE pages whenever the footprint spanned 3 pages (low sun
    // stretches a blade's footprint along the light-space up axis), cutting shadows
    // into page-grid squares. Footprint = segment base -> base + lightUp*Hmax,
    // inflated laterally by R; the window clamp keeps the BASE page (contact shadow
    // wins if a very grazing sun stretches further).
    // R covers the WIDEST detail geometry, not just a blade: flat ground ferns put
    // fronds ~1 m from the instance centre — R=0.5 left their outer pages unbinned
    // and the page clip cut those shadows along straight 0.75 m page-grid edges
    // (user-visible). Same reason the window is 4x4, not 3x3: R=1 alone widens the
    // bb past 3 pages, and afternoon sun stretches a 1.4 m blade past 2.25 m too.
    const float R    = 1.0;    // lateral half-extent (m, light XY == world m: rotation)
    const float Hmax = 1.4;    // conservative tall-blade height (m)
    vec2  lp  = (vsm.view * vec4(center, 1.0)).xy;
    vec2  upL = (vsm.view * vec4(0.0, Hmax, 0.0, 0.0)).xy;   // tip offset in light XY
    vec2  bbMin = min(lp, lp + upL) - vec2(R);
    vec2  bbMax = max(lp, lp + upL) + vec2(R);
    // Rigid L1/L2 use exactly the same instance columns as vsm_grass_page_body.
    // Project the mesh box once. Keep the conservative wind envelope for dynamic pages.
    vec2 rigidMin = bbMin, rigidMax = bbMax;
    if (pc.mode != 2u && bounds[type].center.w > 0.0) {
        mat3 axes = mat3(vsm.view) * mat3(di.row0.xyz, di.row1.xyz, di.row2.xyz);
        vec2 mid = lp + (axes * bounds[type].center.xyz).xy;
        vec3 e = bounds[type].extent.xyz;
        vec2 halfSize = abs(axes[0].xy)*e.x + abs(axes[1].xy)*e.y + abs(axes[2].xy)*e.z;
        rigidMin = mid - halfSize - vec2(0.002);
        rigidMax = mid + halfSize + vec2(0.002);
    }
    bool any_ = false;
    for (int L = pc.mode == 1u ? 1 : 0; L < 3; ++L) {
        bool st = L > 0 && pc.mode != 2u;
        uint slotCap = st ? uint(VSM_MAX_PHYS_S) : uint(VSM_MAX_PHYS);
        uint capacity = st ? pc.staticSection : pc.pairSection;
        vec2  o   = vsm.level[L].xy;
        float pw  = vsm.level[L].z / float(VSM_PAGES_AXIS);
        ivec2 pBase = ivec2(floor((lp    - o) / pw));
        ivec2 w0 = clamp(ivec2(floor((bbMin - o) / pw)), pBase - ivec2(3), pBase);
        ivec2 w1 = min(ivec2(floor((bbMax - o) / pw)), w0 + ivec2(3));
        if (st) {
            w0 = max(ivec2(0), ivec2(floor((rigidMin - o) / pw)));
            w1 = min(ivec2(VSM_PAGES_AXIS - 1), ivec2(floor((rigidMax - o) / pw)));
        }
        for (int py = w0.y; py <= w1.y; ++py)
        for (int px = w0.x; px <= w1.x; ++px) {
            if (px < 0 || px >= VSM_PAGES_AXIS || py < 0 || py >= VSM_PAGES_AXIS) continue;
            uint page = vsmPageIndex(L, ivec2(px, py));
            uint slot = st ? staticTable[page] : pageTable[page];
            if (slot >= slotCap) continue;
            if (st && dirty[slot] == 0u) continue;
            uint idx;
            if (st) idx = atomicAdd(staticCount[type], 1u);
            else idx = atomicAdd(pairCount[type], 1u);
            if (idx >= capacity) {
                if (st) atomicAdd(staticCount[type], 0xFFFFFFFFu);
                else atomicAdd(pairCount[type], 0xFFFFFFFFu);
                if (diag) atomicAdd(stats[1], 1u);
                continue;
            }
            uint pair = (slot << 19) | (local & 0x7FFFFu);
            if (st) staticPairs[type * capacity + idx] = pair;
            else {
                pairs[type * capacity + idx] = pair;
                atomicOr(dynUsed[slot], 1u);
                any_ = true;
            }
            if (diag) atomicAdd(stats[st ? 3 : 2], 1u);
        }
    }
    if (diag && any_ && pc.mode != 1u) atomicAdd(stats[0], 1u);
}
