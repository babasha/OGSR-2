#version 450
#extension GL_GOOGLE_include_directive : require
// xrRenderVulkan — VSM TREE-caster binning, near/far WIND HYBRID (r_vsm_tree_wind).
// One thread per tree: find the allocated clipmap pages its world sphere overlaps and
// emit ONE indexed-indirect draw (instanceCount = page count). TWO dispatches per frame
// over the same shader, selected by push.mode:
//   mode 0  STATIC atlas: FAR trees only (nearFlags[c]==0), DIRTY pages only (binding 6
//           slotDirty — the toroidal cache filter), rigid raster. [Phase 1]
//   mode 1  DYNAMIC atlas: NEAR trees only (nearFlags[c]!=0), ALL resident pages (the
//           dyn atlas re-renders every frame), marks dynUsed (binding 7) so the resolve's
//           r_vsm_dyn_gate keeps their taps. Rendered with live wind → smooth sway.
// nearFlags (binding 8) is CPU-computed with hysteresis (single source of truth — the
// CPU also emits residency invalidation circles when a tree crosses the boundary).
// See vk_vsm.cpp / vk_TreeManager_Render.cpp.
#include "vsm_common.glsl"

layout(local_size_x = 64) in;

struct TreeMeta { vec3 sphere_P; float sphere_R; uint index_count, ib_first, first_vertex, pad; };
layout(set = 0, binding = 0) readonly buffer Meta { TreeMeta meta[]; };
#define VSM_PARAMS_SET     0
#define VSM_PARAMS_BINDING 1
#include "vsm_params.glsl"   // VsmParams UBO (clipmap view/levels/depth)
layout(set = 0, binding = 2) readonly buffer PageTable  { uint pageTable[]; };   // virtual page -> slot / UNMAPPED (static or dyn table per mode)
layout(set = 0, binding = 3) buffer CasterPages { uint casterPages[]; };         // shared ARENA: (treeIdx<<13)|slot; cursor = stats[6] (static+dyn dispatches share it)
layout(set = 0, binding = 4) buffer Indirect    { uint indirect[]; };            // 5 u32 per tree (per-mode buffer); firstInstance = arena base
layout(set = 0, binding = 5) buffer Stats       { uint stats[]; };               // [0]=draws [1]=instances [2]=maxPages [3]=dynInst [4]=hzbCulled [5]=rmaskCulled [6]=ARENA CURSOR [7]=arena drops
layout(set = 0, binding = 6) readonly buffer SlotDirty { uint slotDirty[]; };     // STATIC dirty set (mode 0 only)

#include "vsm_dirty.glsl"   // touchesDirty

layout(set = 0, binding = 7) buffer DynUsed     { uint dynUsed[]; };             // mode 1: dyn slot -> has-caster flag (resolve gate). mode 0: bound to the residency's clear-draw command, so dynUsed[1] = the frame's static DIRTY PAGE COUNT
layout(set = 0, binding = 8) readonly buffer NearFlags { uint nearFlags[]; };     // tree -> 1 if in the NEAR (dynamic wind) set
layout(set = 0, binding = 9) readonly buffer PageMax   { float pageMax[]; };       // shadow-HZB: per STATIC slot, max prior depth (1.0 = no occlusion)
layout(set = 0, binding = 10) readonly buffer StaticPT { uint staticPT[]; };       // virtual page -> STATIC slot (Option A: dyn near-trees query static occluders)
layout(set = 0, binding = 11) readonly buffer RMask    { uint rmask[]; };          // receiver mask: 2 u32/page, 8×8 sampled cells (r_vsm_rmask, mode 1 only)
layout(set = 0, binding = 12) buffer TreeBits { uint treeBits[]; };                // diag bitsets: [0..W) dyn per-frame, [W..2W) static-accum (W = pc.bitBase words)

layout(push_constant) uniform Push { uint casterCount; uint arenaSlots; uint mode; uint hzbOn; float margin; uint rmaskOn; uint bitBase; } pc;

// One accepted (tree, page) test, shared by the COUNT and WRITE passes — all inputs
// (pageTable/slotDirty/rmask/pageMax) are read-only for this whole dispatch, so the
// two passes see identical results. Returns the page slot or VSM_UNMAPPED, and only
// bumps the cull diagnostics on the counting pass (countStats).
uint acceptPage(int L, ivec2 p, vec2 lo, vec2 hi, float nearestD, bool countStats)
{
    uint vpi  = vsmPageIndex(L, p);
    uint slot = pageTable[vpi];
    if (slot == VSM_UNMAPPED) return VSM_UNMAPPED;
    if (pc.mode == 0u && slotDirty[slot] == 0u) return VSM_UNMAPPED;   // static cache: dirty pages only
    // RECEIVER MASK (r_vsm_rmask, UE5 idea): drop the (tree, page) pair when the
    // tree's light-XY rect misses every 8×8 cell visible receivers sample in this
    // page. DYN pass only (mode 1): a mask-culled STATIC page would cache incomplete.
    if (pc.rmaskOn != 0u && pc.mode == 1u) {
        ivec2 c0 = clamp(ivec2(floor((lo - vec2(p)) * 8.0)), ivec2(0), ivec2(7));
        ivec2 c1 = clamp(ivec2(floor((hi - vec2(p)) * 8.0)), ivec2(0), ivec2(7));
        uvec2 rm = vsmRectMask8(c0, c1);
        if (((rmask[vpi * 2u] & rm.x) | (rmask[vpi * 2u + 1u] & rm.y)) == 0u) {
            if (countStats) atomicAdd(stats[5], 1u);
            return VSM_UNMAPPED;
        }
    }
    // shadow-HZB: skip a page whose cached STATIC occluders are all NEARER to the light
    // than the tree's front. mode 0: occluder slot == this slot; mode 1 (Option A): the
    // STATIC page for the same world page, via staticPT.
    if (pc.hzbOn != 0u) {
        uint sslot = (pc.mode == 0u) ? slot : staticPT[vpi];
        if (sslot != VSM_UNMAPPED && nearestD > pageMax[sslot] + pc.margin) {
            if (countStats) atomicAdd(stats[4], 1u);
            return VSM_UNMAPPED;
        }
    }
    return slot;
}

// ---- mode 1 (DYNAMIC, near trees): ONE WORKGROUP PER TREE -------------------------
// The near set is ~tens of trees among thousands, and each near tree walks a page
// rectangle on every clipmap level, twice (count, write), with dependent table reads
// at every step. One thread per tree made that walk a serial tail in a few lanes
// (street: VSM/Bins 0.71 -> 0.22 ms with r_vsm_tree_wind 0, for 27 trees). Here the
// 64 lanes split the walk. The accepted (tree, page) set is the same; only the order
// of a tree's pairs inside its arena run differs, and the dyn atlas is depth-only, so
// the rendered atlas does not depend on that order. Dispatched as a 2D grid
// (x <= 65535) because the caster count can exceed the guaranteed x limit.
shared uint  s_cnt, s_w, s_abase, s_inst;
shared uint  s_base[VSM_LEVELS + 1];
shared ivec4 s_rng[VSM_LEVELS];     // p0.xy, width, height
shared vec4  s_lohi[VSM_LEVELS];

void groupMain()
{
    const uint c = gl_WorkGroupID.y * 65535u + gl_WorkGroupID.x;
    const uint t = gl_LocalInvocationIndex;
    if (c >= pc.casterCount) return;                     // uniform per group
    const bool pass = (nearFlags[c] & 9u) == 1u; // bit 3 belongs to the sun BLAS
    TreeMeta m = meta[c];
    if (!pass) {                                         // far tree: inst = 0, abase = 0 (as before)
        if (t == 0u) {
            uint base = c * 5u;
            indirect[base + 0] = m.index_count;
            indirect[base + 1] = 0u;
            indirect[base + 2] = m.ib_first;
            indirect[base + 3] = m.first_vertex;
            indirect[base + 4] = 0u;
        }
        return;                                          // uniform per group
    }
    vec3  lc = (vsm.view * vec4(m.sphere_P, 1.0)).xyz;
    vec2  lp = lc.xy;
    float R  = m.sphere_R;
    float nearestD = (lc.z - R - vsm.zparams.x) * vsm.zparams.y;

    if (t == 0u) {
        uint acc = 0u;
        for (int L = 0; L < VSM_LEVELS; ++L) {
            s_base[L] = acc;
            s_rng[L]  = ivec4(0);
            s_lohi[L] = vec4(0.0);
            VSM_PAGE_RANGE(L, lp, R, lo, hi, p0, p1);
            if (pc.mode == 0u && !touchesDirty(L, p0, p1)) continue;
            s_rng[L]  = ivec4(p0, p1 - p0 + ivec2(1));
            s_lohi[L] = vec4(lo, hi);
            acc += uint(s_rng[L].z * s_rng[L].w);
        }
        s_base[VSM_LEVELS] = acc;
        s_cnt = 0u; s_w = 0u;
    }
    barrier();
    const uint total = s_base[VSM_LEVELS];

    // Pass 1: COUNT.
    for (uint i = t; i < total; i += 64u) {
        int L = 0;
        while (L + 1 < VSM_LEVELS && i >= s_base[L + 1]) ++L;
        uint  k  = i - s_base[L];
        uint  w  = uint(s_rng[L].z);
        ivec2 pp = s_rng[L].xy + ivec2(int(k % w), int(k / w));
        if (acceptPage(L, pp, s_lohi[L].xy, s_lohi[L].zw, nearestD, true) != VSM_UNMAPPED)
            atomicAdd(s_cnt, 1u);
    }
    barrier();
    if (t == 0u) {
        uint cnt = s_cnt, abase = 0u, inst = 0u;
        if (cnt > 0u) {
            atomicMax(stats[2], cnt);
            abase = atomicAdd(stats[6], cnt);
            if (abase < pc.arenaSlots) inst = min(cnt, pc.arenaSlots - abase);
            else atomicAdd(stats[7], 1u);
        }
        s_abase = abase; s_inst = inst;
    }
    barrier();
    const uint abase = s_abase, inst = s_inst;

    // Pass 2: WRITE (treeIdx<<13)|slot into this tree's run.
    if (inst > 0u)
    for (uint i = t; i < total; i += 64u) {
        int L = 0;
        while (L + 1 < VSM_LEVELS && i >= s_base[L + 1]) ++L;
        uint  k  = i - s_base[L];
        uint  w  = uint(s_rng[L].z);
        ivec2 pp = s_rng[L].xy + ivec2(int(k % w), int(k / w));
        uint slot = acceptPage(L, pp, s_lohi[L].xy, s_lohi[L].zw, nearestD, false);
        if (slot == VSM_UNMAPPED) continue;
        uint o = atomicAdd(s_w, 1u);
        if (o < inst) {
            casterPages[abase + o] = (c << 13u) | (slot & 0x1FFFu);
            atomicOr(dynUsed[slot], 1u);
        }
    }
    if (t == 0u) {
        uint base = c * 5u;
        indirect[base + 0] = m.index_count;
        indirect[base + 1] = inst;
        indirect[base + 2] = m.ib_first;
        indirect[base + 3] = m.first_vertex;
        indirect[base + 4] = abase;
        if (inst > 0u) {
            atomicAdd(stats[0], 1u); atomicAdd(stats[1], inst); atomicAdd(stats[3], inst);
            atomicOr(treeBits[c >> 5u], 1u << (c & 31u));
        }
    }
}

void main()
{
    if (pc.mode == 1u) { groupMain(); return; }
    uint c = gl_GlobalInvocationID.x;
    if (c >= pc.casterCount) return;

    TreeMeta m  = meta[c];
    vec3     lc = (vsm.view * vec4(m.sphere_P, 1.0)).xyz;
    vec2     lp = lc.xy;
    float    R  = m.sphere_R;
    // shadow-HZB: the tree's nearest-to-light normalized depth (sphere front point). If this is
    // farther than a page's cached MAX depth, the whole tree is behind the occluders in that page.
    float    nearestD = (lc.z - R - vsm.zparams.x) * vsm.zparams.y;
    // Near/far split: each tree casts into exactly ONE atlas per frame. Test BIT 0 only —
    // the upper bits carry the crown-hull tiers (bit1 = near-hull, bit2 = far-hull, see
    // vsm_hull_cmd.comp) and must not flip a far tree into the dynamic pass.
    bool pass = (nearFlags[c] & 9u) == pc.mode;
    // mode 0, no dirty static page this frame: acceptPage() rejects every (tree, page) pair
    // (slotDirty is all zero), so cnt would be 0 for every tree after a six-level page walk
    // each. dirty == 0 is the steady state of a parked or slowly moving camera. Skip the
    // walk; the inst = 0 command is still written below, exactly as before.
    if (pc.mode == 0u && dynUsed[1] == 0u) pass = false;

    // Pass 1: COUNT the accepted pages. The old per-tree 512-slot slicing made
    // casterPages the single biggest VRAM line item (trees × cap × 4 B = 396 MB on a
    // 193k-tree map) — big enough to spill the VRAM budget and push tree buffers onto
    // PCIe (the 25-40 ms Bins/Tree* zones). The shared arena reserves EXACTLY what a
    // frame bins (~thousands of pairs), like the cluster bin's arena.
    uint cnt = 0u;
    if (pass)
    for (int L = 0; L < VSM_LEVELS; ++L) {
        VSM_PAGE_RANGE(L, lp, R, lo, hi, p0, p1);
        if (pc.mode == 0u && !touchesDirty(L, p0, p1)) continue;
        for (int py = p0.y; py <= p1.y; ++py)
        for (int px = p0.x; px <= p1.x; ++px)
            if (acceptPage(L, ivec2(px, py), lo, hi, nearestD, true) != VSM_UNMAPPED) ++cnt;
    }
    if (cnt > 0u) atomicMax(stats[2], cnt);   // gated: 193k same-address no-op atomics are not free

    // Reserve an exact contiguous arena run, then pass 2: WRITE (treeIdx<<13)|slot —
    // the page/hull/vox/impostor VS unpack both from the entry (the old contract
    // derived the tree from gl_InstanceIndex / cap, which an arena can't provide).
    uint abase = 0u;
    uint inst  = 0u;
    if (cnt > 0u) {
        abase = atomicAdd(stats[6], cnt);
        if (abase < pc.arenaSlots) {
            inst = min(cnt, pc.arenaSlots - abase);
            uint w = 0u;
            for (int L = 0; L < VSM_LEVELS; ++L) {
                VSM_PAGE_RANGE(L, lp, R, lo, hi, p0, p1);
                if (pc.mode == 0u && !touchesDirty(L, p0, p1)) continue;
                for (int py = p0.y; py <= p1.y; ++py)
                for (int px = p0.x; px <= p1.x; ++px) {
                    uint slot = acceptPage(L, ivec2(px, py), lo, hi, nearestD, false);
                    if (slot == VSM_UNMAPPED) continue;
                    if (w < inst) {
                        casterPages[abase + w] = (c << 13u) | (slot & 0x1FFFu);
                        if (pc.mode == 1u) atomicOr(dynUsed[slot], 1u);   // dyn page gets real caster depth
                    }
                    ++w;
                }
            }
        } else {
            atomicAdd(stats[7], 1u);   // arena full → tree drops this frame (diag)
        }
    }

    // ALWAYS write the command (inst=0 for skipped trees) — stale counts must not draw.
    uint base = c * 5u;                          // VkDrawIndexedIndirectCommand = 5 u32
    indirect[base + 0] = m.index_count;          // indexCount
    indirect[base + 1] = inst;                   // instanceCount
    indirect[base + 2] = m.ib_first;             // firstIndex
    indirect[base + 3] = m.first_vertex;         // vertexOffset (>=0 -> uint bits == int)
    indirect[base + 4] = abase;                  // firstInstance -> this tree's arena run
    if (inst > 0u) { atomicAdd(stats[0], 1u); atomicAdd(stats[1], inst); }
    if (pc.mode == 1u && inst > 0u) atomicAdd(stats[3], inst);   // dyn-pass instances (hybrid diagnostic)
    // Diag bitsets: which DISTINCT trees shadowed through the dyn atlas this frame
    // (bits [0..W), cleared per frame) vs entered the cached static atlas (bits
    // [W..2W), accumulated — static bins only touch dirty pages, so per-frame
    // counts there are meaningless).
    if (inst > 0u)
        atomicOr(treeBits[(pc.mode == 1u ? 0u : pc.bitBase) + (c >> 5u)], 1u << (c & 31u));
}
