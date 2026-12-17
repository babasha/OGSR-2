// Two-sided leaf cards have no reliable per-leaf normal. Approximate a
// distribution of leaf orientations with forward scattering around the sun.
// Apply only to incident, shadowed sunlight. No transmission through bark,
// snowy surfaces or fully occluded cards. No new texture reads.
vec3 foliageSun(vec3 albedo, vec3 world, float snow, float blade)
{
    float peak = max(max(albedo.r, albedo.g), albedo.b);
    float pigment = (albedo.g - albedo.b) / max(peak, 0.025);
    float leaf = smoothstep(0.12, 0.48, pigment) *
                 smoothstep(-0.18, 0.04, (albedo.g-albedo.r) / max(peak, 0.025));
    float thin = mix(leaf, 0.58 + 0.42 * leaf, blade) * (1.0-clamp(snow, 0.0, 1.0));
    vec3 ray = world - L.eye_pos.xyz;
    float facing = dot(ray, -L.sun_dir.xyz) * inversesqrt(max(dot(ray,ray), 1e-5));
    float lobe = max(facing, 0.0);
    lobe *= lobe;
    float transmission = lobe * (0.38 + 0.62 * lobe);
    // Reallocate some diffuse energy to a warmer, green transmission lobe.
    return mix(vec3(1.0), vec3(0.87,0.94,0.90)
             + vec3(0.53,0.69,0.24) * transmission, thin);
}
