// xrRenderVulkan - Surface Field: a queryable representation of the ground surface
// (height / slope / curvature / sky-exposure / canopy) that procedural systems
// (snow, leaf litter, valley fog, water/puddle bias) READ and deformation will
// WRITE. The "smart heightmap" substrate.
//
// PHASE 2.0: derived IN-SHADER. HEIGHT/CURVATURE come from the top-down RAIN
// occlusion map (uRainMap, b9) at metre-scale (~14.6 cm/texel over +-75 m) - the
// known-good, actually-rendered map (statics+terrain; +trees only WHILE RAINING).
// We use the rain map (matching groundHm), NOT the dedicated no-trees ground map
// (uGround, b13), which is only rendered when r_water_sim is on. SLOPE comes from
// the shaded fragment's OWN normal (clean per-pixel; the map's canopy/roof tops
// would otherwise read as huge false slopes). A later phase bakes a dedicated near
// cascade (own no-overhead render, toroidal) + the derivatives into a compute
// texture, fixing the top-down map's overhead-structure noise at the source; the
// SF_* API stays the same. #include AFTER light_ubo.glsl (uRainMap b9, rain_vp,
// sf_params) and env_common.glsl (rainVis = sky exposure).
#ifndef SURFACE_FIELD_GLSL
#define SURFACE_FIELD_GLSL

// Rain ortho depth range (vk_shadow: kRainZFar - kRainZNear = 350 - 1). Matches groundHm().
const float SF_ZRANGE = 349.0;

// World -> rain-map UV (straight-down ortho). Returns false if off-map.
bool SF_MapUV(vec3 wp, out vec2 uv) {
    vec4 c = L.rain_vp * vec4(wp, 1.0);
    if (c.w <= 0.0) { uv = vec2(0.0); return false; }
    uv = c.xy * 0.5 + 0.5; uv.y = 1.0 - uv.y;
    return !(any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))));
}

// Surface height (metres, relative; higher = larger) at wp's XZ from the rain map.
float SF_HeightAt(vec3 wp) {
    vec2 uv; if (!SF_MapUV(wp, uv)) return 0.0;
    return -textureLod(uRainMap, uv, 0.0).r * SF_ZRANGE;
}

// Finite-difference epsilon (metres) for the map derivatives (sf_params.z = r_sf_eps).
float SF_Eps() { return max(L.sf_params.z, 0.05); }

// Sky openness: 1 = open (rained/snowed on, lit), 0 = covered (roof/tunnel/canopy).
float SF_SkyExposure(vec3 wp) { return rainVis(wp); }

// SLOPE from the shaded surface's OWN geometric normal: 0 = flat (up-facing),
// 1 = vertical. Per-pixel and CLEAN - independent of the top-down map, so tree
// canopy / roof tops in the map don't create false slopes. This is what snow /
// water sitting on the fragment actually see. (Pass the geometric normal.)
float SF_SlopeFromN(vec3 N) { return clamp(length(N.xz), 0.0, 1.0); }

// Is this fragment a valid OPEN-GROUND sample for the top-down field? Up-facing
// AND the topmost surface at its XZ. Rejects walls/fences (vertical), ceilings
// (down-facing), and interior floors / ground-under-canopy (where the map's depth
// describes a roof/canopy ABOVE the fragment, not the fragment itself). The
// height/curvature debug and future consumers (snow/water) gate by this.
float SF_Valid(vec3 wp, vec3 N) {
    float up = smoothstep(0.35, 0.60, N.y);
    if (up <= 0.0) return 0.0;
    vec2 uv; if (!SF_MapUV(wp, uv)) return up;                     // off-map -> treat as open
    float fragZ = (L.rain_vp * vec4(wp, 1.0)).z;                  // fragment depth in the rain ortho
    float mapZ  = textureLod(uRainMap, uv, 0.0).r;                // stored topmost-surface depth
    float onTop = 1.0 - smoothstep(0.0015, 0.005, fragZ - mapZ);  // fragment below the top surface -> invalid
    return up * onTop;
}

// The lie of the ground around a point, off the rain map: x = mean curvature (Laplacian
// of height, >0 concave: basins, ruts, pits where rain, snow and leaves collect),
// y = share of the surroundings that lie lower and drain it.
// Twelve taps over a disc, turned by a slow function of the place. Four taps along the axes
// printed every kerb, slab and wall into the water as shifted copies with straight edges.
// A neighbour steeper than a bank is a wall or a box and tells nothing about the ground.
vec2 SF_Ground(vec3 wp) {
    float reach = SF_Eps() * 1.1;
    // A missing neighbour has no height. Do not treat it as the near plane.
    vec2 uv;
    if (!SF_MapUV(wp, uv)) return vec2(0.0);
    vec2 dx = abs(L.rain_vp[0].xy) * (0.5 * reach);
    vec2 dz = abs(L.rain_vp[2].xy) * (0.5 * reach);
    if (any(lessThan(min(uv, 1.0 - uv), dx + dz))) return vec2(0.0);
    float h = -textureLod(uRainMap, uv, 0.0).r * SF_ZRANGE;
    float turn = 2.6 * sin(wp.x * 0.83 + 1.3 * sin(wp.z * 0.57)) + 2.1 * sin(wp.z * 0.71 - 1.1 * sin(wp.x * 0.49));
    vec2 sum = vec2(0.0);
    for (int i = 0; i < 12; ++i) {
        float r = reach * sqrt((float(i) + 0.5) / 12.0);
        float a = turn + float(i) * 2.399963;
        float d = SF_HeightAt(wp + vec3(cos(a) * r, 0.0, sin(a) * r)) - h;
        float s = d / r;
        sum += vec2((1.0 - smoothstep(0.25, 0.5, abs(s))) * 4.0 * d / (r * r), smoothstep(0.02, 0.14, -s));
    }
    return sum / 12.0;
}
float SF_Curvature(vec3 wp) { return SF_Ground(wp).x; }

// Concavity 0..1: open basins where rain/snow/leaves/fog collect. Positive
// curvature = concave, GATED by sky exposure so (a) the unreliable under-cover map
// reads neutral and (b) it only fires where the sky is actually open (physically:
// nothing collects under a solid roof). The primary consumer signal.
float SF_Concavity(vec3 wp) { return clamp(SF_Curvature(wp) * 4.0, 0.0, 1.0) * SF_SkyExposure(wp); }

// Canopy/overhead mass. DEFERRED to the 2.1 cascade (needs a with-trees minus
// no-trees diff; the no-trees map isn't rendered here). Sky exposure (mode 4)
// already captures "covered overhead" meanwhile.
float SF_Canopy(vec3 wp) { return 0.0; }

// Debug visualization (r_sf_debug): 1 height (5 m bands), 2 slope (from normal),
// 3 curvature (blue basin / red ridge, exposure-gated), 4 sky exposure, 5 canopy.
vec3 SF_DebugColor(vec3 wp, vec3 N, int mode) {
    if (mode == 2) return vec3(SF_SlopeFromN(N));               // clean per-pixel (ungated)
    if (mode == 4) return vec3(SF_SkyExposure(wp));
    if (mode == 5) return vec3(SF_Canopy(wp));
    float valid = SF_Valid(wp, N);                             // only open up-facing top ground
    if (mode == 1) return vec3(fract(SF_HeightAt(wp) * 0.2) * valid);   // 1 band / 5 m
    // mode 3: curvature, blue basin / red ridge, off non-ground surfaces. The
    // extra blurred sky-exposure term softly suppresses the tree/canopy vicinity
    // (the rain map's blocky canopy depth makes the sharp `valid` test checkerboard
    // there) instead of leaving hard squares.
    float c     = SF_Curvature(wp) * valid * SF_SkyExposure(wp);
    float pit   = clamp( c * 4.0, 0.0, 1.0);                   // concave basin -> blue
    float ridge = clamp(-c * 4.0, 0.0, 1.0);                   // convex ridge  -> red
    return vec3(0.08 * valid + ridge, 0.08 * valid, 0.08 * valid + pit);
}

#endif // SURFACE_FIELD_GLSL
