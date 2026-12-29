#ifndef FOLIAGE_SHEEN_GLSL
#define FOLIAGE_SHEEN_GLSL
// Sky sheen of bark, leaves and grass (r_ibl): subtle when dry, glistens when wet.
// All three are many small surfaces at every angle, so the grazing response is averaged
// over a spread of orientations. Taken as one plane facing up, wet bark and grass mirror
// the sky like a puddle seen edge-on: flat pale silhouettes.
// wetF comes from the caller, which needs it too: shoreWet is up to five texture taps.
vec3 foliageSkySheen(vec3 wp, float openness, float wetF, float dryRough, float dryGloss)
{
    if (L.ibl_params.x < 0.004) return vec3(0.0);
    const vec3 up = vec3(0.0, 1.0, 0.0);
    vec3  V     = normalize(L.eye_pos.xyz - wp);
    float NoV   = clamp(dot(up, V), 0.0, 1.0);
    NoV = mix(NoV, 0.35 + 0.65 * NoV, wetF);
    float rough = dryRough - 0.06 * wetF;
    vec3  pref  = textureLod(uSkySpec, reflect(-V, up), rough * L.ibl_params.z).rgb;
    return pref * EnvBRDFApprox(vec3(0.04), rough, NoV)
         * (L.ibl_params.x * L.ibl_params.y * openness * (dryGloss + 0.30 * wetF));
}
#endif
