#ifndef HZB_TEST_GLSL
#define HZB_TEST_GLSL
// xrRenderVulkan — shared Hi-Z (HZB) occlusion test for bounding spheres.
//
// ONE copy of this test, used by every consumer of the pyramid CDetailManager
// builds (hzb_build.comp.glsl): world_cull_hzb.comp, tree_cull.comp,
// lod_cull.comp. It used to be copy-pasted into each of them, and every fix
// below had to be re-applied by hand — twice it was not, and the stale copy
// kept false-culling. Fix it HERE.
//
// WHY IT IS SAFE TO CULL ONLY THE COLOUR SET (the argument every caller relies on):
// the pyramid is a MAX reduction of THIS frame's finished depth PREPASS, and the
// geometry being tested is part of that prepass. Anything visible in the prepass
// therefore has its own depth inside its own footprint, so hzbDepth >= its near
// face and this test can NEVER cull it. Whatever this test does drop contributed
// nothing to the depth buffer — so nothing is left written-but-unshaded (the
// black-silhouette failure). The prepass must keep drawing the full frustum set:
// it IS the pyramid's source.
//
// CONVENTIONS ASSUMED (all true for the X-Ray/VK camera path):
//   * standard Z: NDC z in [0,1], depth cleared to 1.0, LEQUAL — so MAX reduction
//     is the conservative direction and sky (1.0) never occludes anything;
//   * viewProj such that viewProj * vec4(p,1) = clip and clip.w = view-space Z;
//   * the colour/depth viewport uses NEGATIVE height => HZB Y is flipped;
// Bound both screen axes and depth with the rows of the actual projection.
// HZB mip 0 folds the last pixel of odd dimensions into the last pair.
// Higher levels follow the same rule, so use shifted integer endpoints.
//
// Returns TRUE when the sphere is entirely behind the farthest surface in its
// screen footprint (safe to skip). Any doubt — off screen, behind the camera,
// camera inside the sphere, footprint larger than the pyramid — returns FALSE
// (keep), because over-culling is a visible hole and under-culling is only cost.
bool HZB_SphereOccluded(sampler2D hzb, mat4 viewProj, vec3 centre, float radius,
                        vec3 eye, float focal /* 1/tan(fovY/2) = P11 */)
{
    vec4 clipC = viewProj * vec4(centre, 1.0);
    if (clipC.w <= 0.0) return false;                     // centre behind the camera

    vec2 ndc = clipC.xy / clipC.w;
    vec2 uv  = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);   // Y flip (negative-height viewport)
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return false;

    // For any displacement d inside the sphere, the NDC shift on x is
    // dot(rowX - ndc.x * rowW, d) / (clipC.w + dot(rowW, d)).
    // Bound the numerator and denominator separately, including off-axis.
    mat4 rows = transpose(viewProj);
    vec3 rw = rows[3].xyz;
    float minW = clipC.w - radius * length(rw);
    if (minW <= 0.0) return false;
    vec2 halfUV = (0.5 * radius / minW) *
        vec2(length(rows[0].xyz - ndc.x * rw), length(rows[1].xyz - ndc.y * rw));

    // A source dimension can be 2 * size or 2 * size + 1.
    vec2 size = vec2(textureSize(hzb, 0));
    ivec2 lo = ivec2(floor(max(uv - halfUV, vec2(0.0)) * size));
    ivec2 hi = ivec2(floor(min(uv + halfUV, vec2(1.0)) * (size + 0.5)));
    ivec2 span = hi - lo;
    int mi = 1 + findMSB(max(1, max(span.x, span.y)) - 1);
    if (mi >= textureQueryLevels(hzb)) return false;
    ivec2 tmax = textureSize(hzb, mi) - 1;
    ivec2 t0 = min(lo >> mi, tmax);
    ivec2 t1 = min(hi >> mi, tmax);

    float d0 = texelFetch(hzb, ivec2(t0.x, t0.y), mi).r;
    float d1 = texelFetch(hzb, ivec2(t1.x, t0.y), mi).r;
    float d2 = texelFetch(hzb, ivec2(t0.x, t1.y), mi).r;
    float d3 = texelFetch(hzb, ivec2(t1.x, t1.y), mi).r;
    float hzbDepth = max(max(d0, d1), max(d2, d3));

    // hzbDepth == 0 = "no pyramid content here" (never written / bound dummy) —
    // treat as visible rather than culling everything against a zero.
    // The whole sphere must lie behind the plane clip.z = hzbDepth * clip.w.
    vec3 plane = rows[2].xyz - hzbDepth * rw;
    return hzbDepth > 0.0 && clipC.z - hzbDepth * clipC.w > radius * length(plane);
}

#endif   // HZB_TEST_GLSL
