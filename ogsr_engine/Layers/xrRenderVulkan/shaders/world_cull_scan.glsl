// Full scan for the single pass and the early phase of two-pass culling.
#ifdef WORLD_CULL_TWO_PHASE
void mainEarly()
#else
void main()
#endif
{
    uint l = gl_GlobalInvocationID.x;
    if (l >= pc.total) return;

    Meta m = metas[l];
    vec3 c = m.sphere.xyz;
    float r = m.sphere.w;
    if ((m.flags & 4u)!=0u && ((m.flags>>3u)&1023u)!=0u &&
        distance(c,pc.cameraPos.xyz)>float((m.flags>>3u)&1023u)+r) return;
    for (int i = 0; i < 6; ++i)
        if (dot(pc.planes[i].xyz, c) + pc.planes[i].w < -r) return;   // outside this plane

    // SSA cull (r_ssa_px): plain WHOLE meshes (flags bit1) never cluster/LOD —
    // they rendered full geometry to the horizon, and that sub-pixel triangle
    // soup cost 8x in quad helpers (r_fsinv_split, 23-07-2026). Skip the mesh
    // once its sphere's projected DIAMETER drops under the threshold:
    // 2·r·pxScale/viewZ < ssaPx  ⟺  r·ssaCull < viewZ. Clusters are exempt —
    // a large surface's small clusters must not evaporate piecewise.
    if (pc.ssaCull > 0.0 && (m.flags & 2u) != 0u) {
        float dz = max(pc.lodParams.y, dot(pc.viewDir.xyz, c - pc.cameraPos.xyz) - r);
        if (r * pc.ssaCull < dz) return;
    }

    // ---- Stage B residency ----
    uint sb = (streamBits[l >> 4u] >> ((l & 15u) * 2u)) & 3u;
    if ((sb & 1u) == 0u) {
        // DIRECT DEMAND (17-07, white-polygon fix): parent-driven requests
        // cannot reach a cohort whose DAG links are degenerate — the self-loop
        // cut leaves stall-chain / merged-prop groups with NO parent to carry
        // a leaf bit, so they'd stay dead forever. If the cut NEEDS this level
        // here (parent too coarse, own error fine), name the entry ITSELF; the
        // CPU decode fetches its member cohort. Top bit = direct-request flag
        // (urgency is 7 bits on both request paths).
        float spd = projErr(m.lodSelf,   m.selfError);
        float ppd = projErr(m.lodParent, m.parentError);
        if (ppd > 1.0 && spd <= 1.0) {
            uint slot = atomicAdd(reqCount, 1u);
            if (slot < kReqCap)
                reqItems[slot] = (l & 0xFFFFFFu) | 0x80000000u | (uint(clamp(ppd * 8.0, 0.0, 127.0)) << 24);
        }
        return;                         // a coarser ancestor covers meanwhile (when one exists)
    }
    bool sleaf = (sb & 2u) != 0u;       // children missing → act as the cut leaf

    // ---- LOD DAG cut (with optional crossfade band, pc.lodParams.z) ----
    // Hard cut: draw iff selfProj <= 1 < parentProj. With a band, visibility
    // widens to [parentProj > 1, selfProj <= 1+band] and two 6-bit fades ride
    // in firstInstance: the fragment keeps fadeOut <= dither < fadeIn — the
    // parent's fadeOut equals its children's fadeIn (same sphere/error inputs),
    // so the screen-door masks are exactly complementary. Alpha-tested
    // materials (flags bit0) always hard-cut: their depth pipeline can't dither.
    // A streaming LEAF ignores the "descend" side (children can't show) and
    // draws fully opaque (fB = 0) — the absent children discard nothing.
    float sp = projErr(m.lodSelf,   m.selfError);
    float pp = projErr(m.lodParent, m.parentError);

    // Page request: this entry's level is in the cut (pp > 1) and we'll want
    // the children soon (0.7 prefetch margin) but they aren't resident. CPU
    // maps entry id -> child group -> missing pages. Clamp BEFORE the uint
    // conversion (float->uint of a huge value is undefined in GLSL).
    if (sleaf && sp > 0.7 && pp > 1.0) {
        uint slot = atomicAdd(reqCount, 1u);
        if (slot < kReqCap)
            reqItems[slot] = (l & 0xFFFFFFu) | (uint(clamp(sp * 32.0, 0.0, 127.0)) << 24);
    }

    float band = pc.lodParams.z;
    uint fA = 63u, fB = 0u;
    if (band <= 0.0 || (m.flags & 1u) != 0u) {
        if ((sp > 1.0 && !sleaf) || pp <= 1.0) return;
    } else {
        if (pp <= 1.0 || (sp > 1.0 + band && !sleaf)) return;
        fA = uint(clamp((pp - 1.0) / band, 0.0, 1.0) * 63.0 + 0.5);
        fB = sleaf ? 0u : uint(clamp((sp - 1.0) / band, 0.0, 1.0) * 63.0 + 0.5);
        if (fA == 0u) return;   // not visible yet
    }

    atomicOr(touched[m._p1 >> 5u], 1u << (m._p1 & 31u));   // page LRU feedback

#ifdef WORLD_CULL_TWO_PHASE
    // ---- The occlusion split ----
    // Crossfading pairs are EXEMPT (same reason as world_cull_hzb.comp): the
    // parent and its children draw with complementary dither masks, and deferring
    // only ONE half of the pair to phase 2 would put them in different draws with
    // a pyramid rebuilt in between — the half-lit facade failure. Transitions last
    // fractions of a second; drawing them in phase 1 costs nothing.
    bool testable = (pc.hzbValid != 0u) && (fA == 63u) && (fB == 0u);
    if (testable && HZB_SphereOccluded(u_HZB, pc.viewProj, c, r, hzbEye(), pc.lodParams.w))
    {
        // Hidden against LAST frame's depth — defer. If the list is full we draw
        // it right here instead: a lost entry would be a hole, a redundant draw
        // is only cost.
        uint packed = l | (fA << 20) | (fB << 26);
        uint o = atomicAdd(lateCount, 1u);
        if (o < pc.lateCap) {
            lateItems[o] = packed;
            // One more 256-wide workgroup for the indirect dispatch, bumped by
            // whoever takes the first slot of each group. Cheaper than a separate
            // "prepare args" dispatch and exact for any count.
            if ((o & 255u) == 0u) atomicAdd(dispatchX, 1u);
            return;
        }
        emitDrawCmd(m, l, fA, fB);   // list full — draw it now rather than lose it
        return;
    }
#endif
    emitDrawCmd(m, l, fA, fB);
}
