#ifndef VSM_DIRTY_GLSL
#define VSM_DIRTY_GLSL
// Does the page rectangle [first, last] of clipmap `level` touch a dirty page?
// Requires, before the #include: vsm_common.glsl and the `slotDirty` SSBO, whose
// words at VSM_MAX_PHYS_S + level are the level's dirty bits (8x4 grid, as vsm_resid).
// Conservative rectangle: keep exact page tests.
bool touchesDirty(int level, ivec2 first, ivec2 last)
{
    uint dirty = slotDirty[VSM_MAX_PHYS_S + level];
    uint cols = (0xffu << (first.x >> 2)) & (0xffu >> (7 - (last.x >> 2)));
    uint rows = (0xffffffffu << ((first.y >> 3) * 8)) & (0xffffffffu >> ((3 - (last.y >> 3)) * 8));
    return (dirty & rows & (cols * 0x01010101u)) != 0u;
}
#endif // VSM_DIRTY_GLSL
