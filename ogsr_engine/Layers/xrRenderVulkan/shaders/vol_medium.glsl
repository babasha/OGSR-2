#ifndef VOL_MEDIUM_GLSL
#define VOL_MEDIUM_GLSL
// The air itself: how dense it is at a world point, how it scatters, what grass takes
// from the sun. Shared by the froxel inject and the traced reference (r_gi_patch 11),
// so both light the same medium. Needs V, uRainMap, uTerrainH and uCanopy.

// --- P3: cheap animated 3D value noise (drifting dust / "living air") -----------
float hash13(vec3 p)
{
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}
float vnoise3(vec3 x)
{
    vec3 i = floor(x), f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash13(i + vec3(0,0,0)), hash13(i + vec3(1,0,0)), f.x),
                   mix(hash13(i + vec3(0,1,0)), hash13(i + vec3(1,1,0)), f.x), f.y),
               mix(mix(hash13(i + vec3(0,0,1)), hash13(i + vec3(1,0,1)), f.x),
                   mix(hash13(i + vec3(0,1,1)), hash13(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float fbm3(vec3 p) { return 0.62 * vnoise3(p) + 0.38 * vnoise3(p * 2.3 + 11.7); }

// World height of the TOP-MOST surface in the rain map (ortho, straight down).
// fog6.z = eyeY - zNear, fog6.w = zFar - zNear (see ShadowMap::RainZNear/Far).
float rainSurfaceY(vec2 uv)
{
    return V.fog6.z - textureLod(uRainMap, uv, 0.0).r * V.fog6.w;
}

// MICRO relief for the ground mist: how much this spot dips below what immediately
// surrounds it, in metres. The baked terrain field is 71 cm/texel over the whole
// level — enough to tell a valley from a ridge, but it averages a rut or a shell
// crater away to nothing. The RAIN map is 14.6 cm/texel over ±75 m around the
// camera, i.e. 5x finer exactly where the player can see fog pooling at their feet.
//
// ⚠ It stores the TOP-MOST surface — roofs, canopies, crates. Reading it as "the
// ground" is the same mistake that once floated the fog up onto rooftops. Hence the
// consistency gate: use it ONLY where it agrees with the baked terrain height, i.e.
// where the thing directly overhead IS the ground. Under a roof or a tree it
// disagrees by metres and the micro term switches itself off.
float microDip(vec3 wp, float ground)
{
    vec3 n = (V.rain_vp * vec4(wp, 1.0)).xyz;    // ortho → already NDC
    vec2 uv = n.xy * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || n.z <= 0.0 || n.z >= 1.0)
        return 0.0;                              // outside the ±75 m box
    float h0 = rainSurfaceY(uv);
    if (abs(h0 - ground) > 1.5) return 0.0;      // roof / canopy / crate — not our ground
    // Neighbourhood at ~2 m (14 texels): the scale of a rut, ditch or wheel track.
    vec2 px = 1.0 / vec2(textureSize(uRainMap, 0));
    const vec2 kNb[4] = vec2[4](vec2(14.0, 0.0), vec2(-14.0, 0.0), vec2(0.0, 14.0), vec2(0.0, -14.0));
    float sum = 0.0;
    for (int i = 0; i < 4; ++i) sum += rainSurfaceY(clamp(uv + kNb[i] * px, vec2(0.0), vec2(1.0)));
    return sum * 0.25 - h0;                      // >0 = this spot sits in a dip
}

// How far under a roof this point is, 0..1, softened over a metre so a doorway is no edge. Crowns of trees stand in the
// rain map too, hence only while the camera itself is under a roof (V.air.z, rays against the level's collision).
float underRoof(vec3 wp)
{
    vec3 n = (V.rain_vp * vec4(wp, 1.0)).xyz;
    vec2 uv = n.xy * 0.5 + 0.5;
    uv.y = 1.0 - uv.y;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return 0.0;
    vec2 px = 7.0 / vec2(textureSize(uRainMap, 0));
    vec4 above = vec4(rainSurfaceY(uv + vec2(px.x, 0.0)), rainSurfaceY(uv - vec2(px.x, 0.0)),
                      rainSurfaceY(uv + vec2(0.0, px.y)), rainSurfaceY(uv - vec2(0.0, px.y))) - wp.y;
    return dot(smoothstep(vec4(0.1), vec4(0.6), above), vec4(0.25));
}

// A cleared depth is a hole, not a very low patch of terrain. Hardware
// bilinear filtering across the edge of a building mixes in 1.0 *before*
// the hole test. At the eye this can switch off immersion thinning for
// the entire volume for a fraction of a metre. Renormalize valid taps.
float terrainDepth(vec2 uv)
{
    vec4 d = textureGather(uTerrainH, uv).wzxy;
    vec2 f = fract(uv * vec2(textureSize(uTerrainH, 0)) - 0.5);
    vec4 w = vec4(1.0-f.x, f.x, 1.0-f.x, f.x) *
             vec4(1.0-f.y, 1.0-f.y, f.y, f.y);
    w *= 1.0 - step(vec4(0.99999), d);
    float coverage = dot(w, vec4(1.0));
    return coverage > 1e-5 ? dot(d, w) / coverage : 1.0;
}

// Ground height (world Y) under an arbitrary world position, read from the terrain
// field baked once per level. Height fog is measured from the GROUND, not from the
// camera: fog.y (eye.y - 2) is only the fallback for positions outside the baked map
// or before it exists — with a camera-relative anchor the whole layer travels with
// the player, so hollows never fill and a rooftop lifts the fog with you.
// ⚠ Extracted from main() so the CAMERA can be evaluated by exactly the same rule as
// a froxel (the immersion fade below needs it); two copies of this WILL drift apart.
// tuvOut = the sampled UV in the height map, <0 when there is no usable read.
float terrainGround(vec3 wp, out vec2 tuvOut)
{
    tuvOut = vec2(-1.0);
    if (V.terra.w <= 0.5) return V.fog.y;   // no field baked at all → legacy eye-relative
    // World-anchored last resort: the floor of the baked box. NEVER fall back to
    // anything camera-relative here — an eye-relative anchor over a map hole makes
    // that column follow the camera upward, which is a pillar of full-density fog
    // rising out of the hole to any altitude ("fog to space" over the houses).
    float g = V.terra.x - (V.terra.y + V.terra.z);
    vec4 tc = V.terra_vp * vec4(wp, 1.0);
    if (tc.w <= 0.0) return g;
    vec2 t = (tc.xy / tc.w) * 0.5 + 0.5;
    t.y = 1.0 - t.y;
    if (any(lessThan(t, vec2(0.0))) || any(greaterThan(t, vec2(1.0)))) return g;
    tuvOut = t;
    float td = terrainDepth(t);
    // 1.0 = cleared texel. X-Ray levels CUT the terrain under buildings and roads, so
    // those footprints are holes in this map. Heal them from the surroundings: take
    // the smallest depth (= highest surface) among a few rings, so the fog sheet stays
    // continuous across a building instead of dropping out or spiking. Only the miss
    // path pays for the taps.
    if (td >= 0.99999) {
        vec2 px = 1.0 / vec2(textureSize(uTerrainH, 0));
        const vec2 kRing[8] = vec2[8](
            vec2( 16.0, 0.0), vec2(-16.0, 0.0), vec2(0.0,  16.0), vec2(0.0, -16.0),
            vec2( 40.0, 40.0), vec2(-40.0, 40.0), vec2(40.0, -40.0), vec2(-40.0, -40.0));
        for (int i = 0; i < 8; ++i)
            td = min(td, terrainDepth(t + kRing[i] * px));
    }
    if (td < 0.99999) g = V.terra.x - (V.terra.y + td * V.terra.z);
    return g;
}

// GRASS CANOPY occlusion of the SUN term. Returns lit 1..0.
//
// Why this exists at all, given grass IS a shadow caster: as an occluder it only
// reaches ~48 m from the camera (near band into the dynamic atlas, far band rigid
// into the static cache), it is a centimetre-scale stipple that the 3x3 PCF at
// froxel scale averages straight back into "about half lit", and it sways, so the
// little it does contribute shimmers frame to frame. All three are the same mistake:
// treating a field of grass as a crowd of individual blades. It is a MEDIUM — the
// question is not "is this froxel behind a blade" but "how much grass did the
// sunlight cross to get here".
//
// Beer-Lambert along the SLANT path to the sun: a froxel one blade-height down under
// a low sun sits behind metres of grass, which is exactly why a real field goes dark
// at grazing light while the air above it stays bright. Height/coverage come from the
// level's authored detail grid, so this works at ANY distance, never flickers, and
// costs one bilinear fetch — taken only below the tallest canopy on the level.
float canopyOcclusion(vec3 wp, float hGround, vec3 toSun)
{
    if (V.canopy.x <= 0.001 || hGround >= V.canopy.z) return 1.0;
    vec2 uv = vec2(wp.x * V.canopy_uv.x + V.canopy_uv.y,
                   wp.z * V.canopy_uv.z + V.canopy_uv.w);
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return 1.0;
    vec2  c   = textureLod(uCanopy, uv, 0.0).rg;
    float top = c.r * V.canopy.y;            // canopy height above the ground, metres
    float cov = c.g;                          // mean coverage of the slot, 0..1
    if (cov <= 0.004 || hGround >= top) return 1.0;
    // Metres of canopy still above this froxel, walked along the ray to the sun. The
    // elevation floor keeps a sunset from producing a kilometre-long path; the clamp
    // is what bounds it in practice (a shallow sun should saturate, not explode).
    float depth = top - hGround;
    float path  = min(depth / max(toSun.y, 0.12), 25.0);
    return exp(-V.canopy.x * cov * path);
}

// HOLLOW GATE (fog5.w, metres) — shared by the mist bank and the immersion fade.
// Real ground fog pools where the air is still and cold: valleys, riverbeds, the dip
// behind a ridge. Compare this position's ground against a WIDE neighbourhood in the
// baked field; a positive drop means the terrain here sits below what surrounds it, a
// ridge gives a negative one. 0 = no gating (fog everywhere at a uniform thickness,
// i.e. weather-wide fog). Returns 1 (= no gating) whenever it cannot decide.
float hollowGate(vec2 tuv, float ground, float hGround)
{
    if (V.fog5.w <= 0.01 || tuv.x < 0.0 || V.fog5.x <= 1e-6 || hGround >= 12.0) return 1.0;
    vec2 px = 1.0 / vec2(textureSize(uTerrainH, 0));
    const vec2 kFar[4] = vec2[4](vec2(64.0, 0.0), vec2(-64.0, 0.0), vec2(0.0, 64.0), vec2(0.0, -64.0));
    float sum = 0.0, n = 0.0;
    for (int i = 0; i < 4; ++i) {
        float td = terrainDepth(clamp(tuv + kFar[i] * px, vec2(0.0), vec2(1.0)));
        if (td < 0.99999) { sum += V.terra.x - (V.terra.y + td * V.terra.z); n += 1.0; }
    }
    return (n > 0.5) ? smoothstep(0.0, V.fog5.w, sum / n - ground) : 1.0;
}

// Henyey-Greenstein phase: peaks at cosT=+1 for g>0 (forward scatter = the bright
// halo when looking toward the sun).
float hgPhase(float cosT, float g)
{
    float g2 = g * g;
    float d  = 1.0 + g2 - 2.0 * g * cosT;
    return (1.0 - g2) / (4.0 * PI * pow(max(d, 1e-4), 1.5));
}

// V-1 — DUAL-LOBE phase. Real fog/haze scatters strongly FORWARD (the halo around
// the sun) but also keeps a weaker BACKWARD lobe (the glow you see with the sun
// behind you). A single HG lobe can only do one of them, so the sun term never
// dominated the flat ambient veil at any angle — the fog read as a uniform pall
// instead of light with direction. Two lobes cost one extra HG evaluation.
float dualLobe(float cosT, float gF, float gB, float wB)
{
    return mix(hgPhase(cosT, gF), hgPhase(cosT, gB), clamp(wB, 0.0, 1.0));
}

void airDensity(vec3 world, out float ground, out float hGround, out float extDust, out float extMist)
{
    // Base extinction: base × exponential height falloff above the anchor.
    // This drives the TRANSMITTANCE (scene dimming) — kept at base so small rooms
    // aren't over-darkened (over-darkening is why the fog read as "just darker").
    vec2  tuv;                                     // this froxel's UV in the baked height map (<0 = no usable read)
    ground = terrainGround(world, tuv);      // see terrainGround(): ground-anchored, never camera-relative
    // ---- V-1: TWO MEDIA LAYERS ------------------------------------------------
    // One exponential layer cannot be both "a barely-there haze that still catches
    // god rays" and "milk pooling in the hollow" — those want opposite densities.
    // Tuning for the first gives sigma_t ~0.005, at which no amount of gain makes a
    // valley read as fog; tuning for the second turns the whole map into soup. So
    // the medium is now a SUM of two independent layers, each with its own density,
    // thickness and phase, added into the same sigma_s/sigma_t the grid already
    // marches (zero cost to the integrator, it never learns there are two):
    //   DUST  (fog.x / fog.z / fog.w)  — thin, tall, strongly forward-scattering:
    //                                    shafts in clear weather, "volume" in the air.
    //   MIST  (fog5)                   — dense, ground-hugging, closer to isotropic:
    //                                    the actual fog bank. Off by default (fog5.x = 0),
    //                                    so with r_vol_mist 0 this is byte-identical.
    hGround  = max(0.0, world.y - ground);
    extDust  = V.fog.x * exp(-hGround * V.fog.z);
    extMist  = 0.0;

    // Hollow gate — computed here (not inside the mist block) because the micro term
    // needs it too: without it a puddle of mist appears in every rut ON A MOUNTAIN.
    // V-2 bypass (fog7.w, driven by the weather's fog_density): a real fog day is not
    // confined to the valleys. Lift the gate TOWARD 1 rather than narrowing its ramp —
    // narrowing turns a smoothstep into a step, and that shipped clear-edged holes in
    // the middle of dense fog wherever the ground sat level with its surroundings.
    float lowGate = mix(hollowGate(tuv, ground, hGround), 1.0, clamp(V.fog7.w, 0.0, 1.0));

    // ---- V-1b: DENSE FROM OUTSIDE, LIVEABLE FROM INSIDE (fog7) -------------------
    // The bank reads beautifully from a hilltop — cloud lying at the foot of the
    // slope — and is unpleasant to stand in: once you are inside, optical depth
    // accumulates from zero metres and every direction saturates to milk within a few
    // steps. That is physically right, but this fog is SCENERY, so the density the
    // player swims in is deliberately decoupled from the density the player looks at.
    // The target is expressed as a multiple of the DUST layer (r_vol_mist_inside) —
    // "inside the bank the air is only a little thicker than everywhere else" — and
    // arrives already divided by the mist density, as a scale in 0..1 (1 = off).
    //   fog7.z = 1 → IMMERSION fade: keyed on how deep the CAMERA sits in the layer,
    //                so the whole bank opens up once you are in it and is untouched
    //                while you look at it from above.
    //   fog7.y > 0 → NEAR fade: keyed on distance from the camera, so only the metres
    //                around the player clear out while the bank keeps its body
    //                further away. Independent of where the camera is.
    // Applied to the BANK only: the micro mist pooling in the ruts is already thin and
    // is exactly the thing you are meant to still see at your feet.
    float mistScale = 1.0;
    if (V.fog7.x < 0.999 && V.fog5.x > 1e-6) {
        float sImm = 1.0;
        if (V.fog7.z > 1e-6 && V.terra.w > 0.5) {
            // The same layer profile, evaluated at the eye. NO fbm height-warp here:
            // the warp is per-froxel shape, and feeding it into a GLOBAL scale would
            // make the whole valley pulse as the billows drift past the camera.
            // Cost is near zero despite running per froxel — every invocation reads
            // the same handful of texels, so it is a texture-cache hit.
            vec2  ctuv;
            float cGround = terrainGround(V.camPos.xyz, ctuv);
            float cH      = max(0.0, V.camPos.y - cGround);
            // Same weather bypass as the froxel gate above — otherwise, on a fog day
            // that fills the ridges, the camera would still be judged "outside the
            // bank" on high ground and the fade would never engage where it is needed.
            float cGate   = mix(hollowGate(ctuv, cGround, cH), 1.0, clamp(V.fog7.w, 0.0, 1.0));
            // ⚠ The height falloff here is DELIBERATELY NOT the layer's own thickness
            // (fog5.y), which is what the first cut used — and it made the effect
            // non-monotone in the worst way: step onto a 6 m roof, or jump off
            // anything raised, and the eye left a 4 m layer, the thinning switched
            // off, and the world got DENSER one metre higher than it was below. A
            // rooftop in the valley is not "viewing the bank from outside".
            // Deciding whether the camera is in the same low ground as the bank is the
            // HOLLOW GATE's job (and it does it well — a hilltop reads 0 through it).
            // All this term has to answer is "am I above the whole thing", which lives
            // on a scale of tens of metres: fog7.z = 1/r_vol_mist_inside_h.
            float cDens   = exp(-cH * V.fog7.z) * cGate;
            // Smooth in the camera's height, so descending a slope ramps the bank out
            // gradually instead of snapping the moment you cross into it.
            sImm = mix(1.0, V.fog7.x, smoothstep(0.05, 0.5, cDens));
        }
        float sNear = 1.0;
        if (V.fog7.y > 0.01)
            sNear = mix(V.fog7.x, 1.0, smoothstep(0.0, V.fog7.y, distance(world, V.camPos.xyz)));
        mistScale = min(sImm, sNear);   // whichever opens the air up more wins
    }

    if (V.fog5.x > 1e-6) {
        // BILLOWS, not a lid. A pure exponential in height has a mathematically smooth
        // top, and at the density a fog bank needs that surface reads as a WALL of
        // grey standing in the hollow — the layer is a solid, not a cloud. (The
        // existing r_vol_noise cannot fix it: V-0 deliberately moved that noise onto
        // the SCATTERING coefficient, where it shapes light, not shape.) So the mist
        // gets its own fbm applied to its HEIGHT: the layer's top surface rises and
        // falls by a fraction of its own thickness, which is what makes fog read as
        // lying in a hollow rather than filling it to a level line. Drifts slower than
        // the dust — a fog bank moves with the valley air, not with the wind.
        float mh = hGround;
        if (V.fog3.z > 0.001) {
            float t  = V.noiseParams.z * V.noiseParams.w * 0.35;
            vec3  np = world * V.fog3.w + vec3(t, t * 0.2, t * 0.6);
            // (fbm-0.5) in units of layer thickness (1/fog5.y): +/- fog3.z thicknesses.
            mh = max(0.0, hGround - (fbm3(np) - 0.5) * 2.0 * V.fog3.z / max(V.fog5.y, 1e-3));
        }
        // Base layer density at this height, BEFORE the terrain gating below. The micro
        // term needs it: mist pooling in a wheel rut is a local, self-contained thing
        // and must not depend on whether that rut happens to lie in a valley.
        extMist = V.fog5.x * exp(-mh * V.fog5.y) * lowGate * mistScale;
    }

    // ---- MICRO MIST: an INDEPENDENT third contribution, not a modifier ------------
    // Deliberately outside the mist block above, and carrying its own ABSOLUTE density
    // rather than a multiplier. Two earlier shapes both failed in game:
    //   x extMist * k  — the relief gate had already zeroed extMist on flat ground, so
    //                    0 x 24 = 0: a rut could only hold mist inside a valley.
    //   x mistBase * k — tied to r_vol_mist, so the only way to see fog in the ruts was
    //                    a bank so thick the player could not stand in it.
    // Thin air pooling in a wheel track is its own phenomenon: it should be available
    // with the fog bank turned OFF entirely. Cost is gated by height — the taps only
    // run for froxels low enough for any dip to reach them.
    if (V.fog6.y > 0.001 && hGround < 4.0) {
        float dip = microDip(world, ground);
        if (dip > 0.0) {
            // The mist FILLS the dip up to its rim: `fill` is 1 at the bottom and 0
            // level with the surrounding ground, so the depth of the hole IS the height
            // of the fog in it. The band has a 25 cm floor purely for legibility — a
            // 5 cm ribbon is thinner than a froxel beyond a few metres and would never
            // survive the grid (its DENSITY still scales with the real depth via the
            // smoothstep, so a shallow rut stays subtler than a crater).
            float band = max(dip, 0.25);
            float fill = clamp(1.0 - hGround / band, 0.0, 1.0);
            // NOT gated by the hollow map: tried that, and the user's verdict was to go
            // back — a rut holds mist wherever it is. If ruts on high ground ever need
            // to stay dry, multiply by `lowGate` here (it is already computed above).
            extMist += V.fog6.y * fill * smoothstep(0.0, V.fog6.x, dip);
        }
    }
    // Default immersion mode: thin only ground mist, including small hollows.
    // Preserve explicit off and custom near-radius modes (r_vol_mist_fade 0/2/3).
    if (V.fog7.z > 0.0 && V.fog7.y <= 0.01)
        extMist *= mix(0.25, 1.0, smoothstep(0.0, 20.0, distance(world, V.camPos.xyz)));
    if (V.air.z > 0.01) {
        float roof = V.air.z * underRoof(world);
        extDust *= mix(1.0, V.air.x, roof);
        extMist *= mix(1.0, V.air.y, roof);
    }
}

// Drifting wisps on the scattering side, mean 1.
float airNoise(vec3 world)
{
    if (V.noiseParams.x <= 0.001) return 1.0;
    float t  = V.noiseParams.z * V.noiseParams.w;
    vec3  np = world * V.noiseParams.y + vec3(t, t * 0.4, t * 0.8);
    return max(1.0 + V.noiseParams.x * (fbm3(np) - 0.5) * 2.0, 0.0);
}

#endif
