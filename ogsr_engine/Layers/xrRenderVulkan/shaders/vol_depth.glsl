// Where the opaque scene stands in a view column, for the passes that fill the air in front of
// it: vol_inject and gi_froxel. Needs vol_params.glsl (V) and uSceneDepthPrev above it.
#ifndef VOL_DEPTH_GLSL
#define VOL_DEPTH_GLSL

// How far toward a world point its view ray gets through open air, by the PREV frame's
// scene depth (r_vol_depth_reject): where the surface stands, as a share of the point's own
// distance. Below 1 = the point is hidden behind the opaque geometry of its view column,
// 1e9 = open / can't tell (off-screen, behind cam, sky). The
// compare uses the FARTHEST depth in a ~froxel-sized neighbourhood, so columns
// partially over an opening (window/doorway) keep their beams. Reprojected with
// prevViewProj (the transform the temporal blend already uses); camPos.w/camDir.w
// carry the projection's _43/_33: viewZ = P43 / (ndcZ - P33).
float depthReach(vec3 wp)
{
    vec4 rc = V.prevViewProj * vec4(wp, 1.0);
    if (rc.w <= 0.0) return 1e9;
    vec2 ruv = (rc.xy / rc.w) * 0.5 + 0.5;
    ruv.y = 1.0 - ruv.y;
    if (any(lessThan(ruv, vec2(0.001))) || any(greaterThan(ruv, vec2(0.999)))) return 1e9;
    vec2 rr = vec2(0.35) / V.gridParams.xy;
    vec4 g0 = textureGather(uSceneDepthPrev, ruv - rr, 0);
    vec4 g1 = textureGather(uSceneDepthPrev, ruv + rr, 0);
    float dmax = max(max(max(g0.x, g0.y), max(g0.z, g0.w)),
                     max(max(g1.x, g1.y), max(g1.z, g1.w)));
    if (dmax >= 0.99999) return 1e9;   // sky in the neighbourhood → column open
    float vzScene = V.camPos.w / min(dmax - V.camDir.w, -1e-6);
    // sky_ambient.w (r_vol_surf_clip) pulls the cut IN FRONT of the surface: the
    // "lit shell" of air hugging a sun-facing THIN wall is unfixable on the VSM
    // side (the atlas write bias + D16 quantization ≈ the wall's own thickness, so
    // no receiver bias can tell inside from outside) — but that air sits within
    // centimetres of a VISIBLE surface, where fog contributes nothing legit anyway.
    return (vzScene + V.sun_dir.w - V.sky_ambient.w) / rc.w;
}

#endif // VOL_DEPTH_GLSL
