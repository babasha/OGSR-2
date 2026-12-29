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

// What a crown card gives back of the sun: tree.frag, and the pictures of far trees (lod_imposter.frag).
// The card stands for many leaves with a spread of orientations. view = toward the eye.
vec3 crownSun(vec3 albedo, vec3 world, vec3 view, vec3 n, float snow)
{
    if (dot(n, view) < 0.0) n = -n;
    float nl = dot(n, -L.sun_dir.xyz);
    vec3 scatter = thinScatter(albedo, nl, dot(L.sun_dir.xyz, view), snow);
    return mix(foliageSun(albedo, world, snow, 0.0), vec3(max(0.0, nl) * 0.96) + scatter / max(albedo, vec3(0.008)), 0.52);
}
