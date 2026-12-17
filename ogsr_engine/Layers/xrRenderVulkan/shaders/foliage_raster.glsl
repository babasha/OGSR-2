// Match RenderView::ApplyJitter: translate the VP columns BEFORE the
// position transform. A post-transform offset changes depth interpolation
// enough to reject thin cards at LEQUAL. Leave motion varyings unjittered.
mat4 foliageRasterVP(mat4 vp, vec2 jitter)
{
    for (int i = 0; i < 4; ++i) {
        precise vec2 shifted = vp[i].xy + jitter * vp[i].w;
        vp[i].xy = shifted;
    }
    return vp;
}
