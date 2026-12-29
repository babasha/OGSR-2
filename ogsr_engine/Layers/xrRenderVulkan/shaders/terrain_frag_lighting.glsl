// world_terrain.frag main() body 3/4 — textual include INSIDE main(). Snow
// cover; sun N.L x shadow + beam-gap recovery + the parked beam ground deposit;
// hemisphere/DDGI ambient; the lighting sum; r_shade_debug views.
// Reads: geomN, Nw, albedo, hemiOcc, pomShadow, pomAO, detH. Defines for the
// final body: snow, rawNL, sunMask, beamGround, occ, hemiOccL, ambFill, flatK, lighting.

    // SNOW (Surface Field consumer, r_snow): whiten by surface type x slope x sky
    // exposure - flat up-facing ground accumulates, steep/under-cover none.
    // The WHOLE block sits under SPEC_SNOW: the no-snow variant used to keep the
    // covThr noise (3 vNoise octaves), the albedo/Nw mixes and the SnowFootprint
    // machinery live for a value that was constant 0. The runtime sf_params.w
    // gate makes a snow variant draw a snowless frame exactly like the lean one.
    float snow = 0.0;
    if (SPEC_SNOW && L.sf_params.w > 0.0) {
        float snowBase = SC_SnowAmount(SC_Refine(SC_GROUND, geomN), geomN, SF_SkyExposure(vWorldPos));
        // Organic growth: vary the coverage ONSET per world-location (multi-scale noise) so
        // partial snow fills in irregular PATCHES, not per-terrain-triangle. At full coverage
        // (sf_params.w -> 1) every threshold is met -> uniform snow.
        float covThr = (vNoise(vWorldPos.xz * 0.13) * 0.55 + vNoise(vWorldPos.xz * 0.43) * 0.30
                      + vNoise(vWorldPos.xz * 1.30) * 0.15) * 0.75;
        snow = snowBase * smoothstep(covThr, covThr + 0.22, clamp(L.sf_params.w, 0.0, 1.0));
        albedo = mix(albedo, vec3(0.90, 0.93, 0.97), snow);
        Nw = normalize(mix(Nw, geomN, snow));   // snow smooths the microrelief -> less "texturey"
        if (L.deform_tex.x < 1.5)               // MESH mode: the snow mesh draws the dents on top
            SnowFootprint(albedo, Nw, vWorldPos, snow);   // pressed-snow prints at recent foot contacts
    }

    float rawNL   = max(dot(Nw, normalize(-L.sun_dir.xyz)), 0.0);   // unshadowed sun N.L
    float sunMask = rawNL;
    if (sunMask > 0.0) {
        float sunSh = (L.shadow_params.w > 0.5) ? vsmSunShadow(gl_FragCoord.xy * L.ao_params.xy)
                                                : sunShadow(vWorldPos);
        // BEAM-GAP RECOVERY (r_sun_beam, VSM only): the screen mask above is temporally
        // smeared (vsm_resolve EMA), so a thin sun gap through a crown — which the
        // volumetric shaft shows crisply — gets closed here and the ground stays dark
        // under a visible beam. Re-sample the crisp atlas at THIS world pos (same source
        // the shaft uses) and take the max, re-opening the gap so the ground lights up in
        // agreement with the shaft. Skip already-lit ground (no gap to recover) and far
        // ground (non-resident pages -> the direct sample defaults to lit). beamKick adds
        // a small extra sun in the recovered gap so the landing reads as a bright splash.
        float beamKick = 1.0;
        if (L.shadow_params.w > 0.5 && L.beam_params.x > 0.0 && sunSh < 0.98) {
            float d    = distance(L.eye_pos.xyz, vWorldPos);
            float fade = (1.0 - smoothstep(L.beam_params.y * 0.7, L.beam_params.y, d)) * L.beam_params.x;
            if (fade > 0.001) {
                float directLit = vsmSunShadowGrassDirect(vWorldPos, L.beam_params.w);
                float gap = clamp(directLit - sunSh, 0.0, 1.0);   // the gap the temporal mask swallowed
                sunSh    = mix(sunSh, max(sunSh, directLit), fade);
                beamKick = 1.0 + gap * fade * (L.beam_params.z - 1.0);
            }
        }
        sunMask *= sunSh * pomShadow * beamKick;
    }

    // SUN-BEAM GROUND DEPOSIT (r_sun_beam_ground, L.beam2). The visible god-ray is lit
    // air your view ray gathered through the crown gap → the integrated in-scatter at
    // THIS pixel is bright, even though the sun is geometrically occluded on the ground
    // here (proven r_terrain_debug 7: no atlas gap). So don't fake a glow — deposit the
    // sun the SHADOW removed, gated by the beam and shaped by the surface's own N.L, so
    // the terrain lights exactly like the sunlit ground beside it, just switched on by
    // the shaft. Folded into the sun bucket below → gets ×albedo = real sun on the
    // ground, not haze. Aesthetic (no direct light physically reaches this point).
    float beamGround = 0.0;   // PARKED: L.beam2.z (r_sun_beam_ground) defaults 0 → block skipped
    if (L.beam2.z > 0.0 && rawNL > 0.005) {
        float beam = shaftOverhead(vWorldPos);   // brightest shaft in-scatter above this point
        float gate = smoothstep(L.beam2.w, L.beam2.w * 2.0, beam);
        beamGround = clamp(gate * L.beam2.z, 0.0, 1.0) * max(rawNL - sunMask, 0.0);
    }

    // Hemisphere sky fill (R4 hmodel). sun_color/ambient arrive final from vk_env_light.
    float visibility = gtaoVis();
    if (SPEC_DEBUG && L.zoff_params.z == 108.0) albedo = vec3(0.75);
    vec3 surfaceAO = coloredAO(visibility, albedo);
    vec3 localDetail = pomAO * ssilBoost();
    float hemiOccL = hemiOcc;
    if (SPEC_DEBUG && L.pom_params3.y > 0.5) { surfaceAO = localDetail = vec3(1.0); hemiOccL = 1.0; }   // r_ao_flat debug
    // Ambient takes the DETAIL normal (Nw), not the flat geometric one. It used to
    // take geomN for a concrete reason — skyAmbient was a point sample of a sharp
    // single-mip cube, so perturbing its direction per pixel turned the sky fill
    // into a mirror. SH9 irradiance is smooth by construction, so that constraint
    // is gone, and terrain relief finally modulates the ambient instead of only
    // the sun. This is what makes slopes read as shaped at dusk, when the sun is
    // below the horizon and ambient is nearly the only light there is.
    //
    // The DDGI probe field REPLACES this term when r_ddgi_light is up (see
    // ddgi_receiver.glsl). Terrain is where the swap is most visible: it is the
    // large, mostly flat, mostly up-facing surface that a coloured wall or a rusted
    // hull actually bounces onto, and the analytic fill has no way to know that.
    vec3 ambientNormal = gtaoBentN(Nw);
    vec3 skyFill = skyAmbient(ambientNormal) * (hemiOccL * L.sky_params.y);
    vec3 occ = surfaceAO * localDetail;
    vec3 ambFill = skyFill;
    float flatK = 1.0;
    vec3 indirect = skyFill * occ;
    if (SPEC_DDGI && L.ddgi_params.x > 0.0)
        indirect = ddgiSurfaceAmbient(skyFill, vWorldPos, Nw, vec3(0.0), ambientNormal, hemiOccL,
                                      visibility, surfaceAO, localDetail, flatK, ambFill);
    // ⭐ flatK == 0 (r_ddgi_light/gather weight 1, deep inside the volume): the flat fill is fully displaced by the
    // field and this term is an exact zero, so its 13-tap rain-map gate is not evaluated. Bit-identical (the gate is
    // clamped 0..1, the product was +0.0); flatK < 0 or > 0 takes the unchanged expression.
    vec3 flatFill = (flatK != 0.0) ? L.ambient.rgb * occ * skyAmbientGate(vWorldPos) * flatK : vec3(0.0);
    vec3 thinSun=vec3(0.);
    if(L.shadow_params.w>.5 && rawNL>sunMask && distance(vWorldPos,L.eye_pos.xyz)<18.) {
        float hits;
        sampleLeafShadow(vWorldPos,0.,hits,thinSun);
        thinSun*=min(rawNL*max(0.,pomShadow),max(0.,rawNL-sunMask-beamGround)/max(.001,hits));
    }
    vec3 lighting = indirect
                  + L.sun_color.rgb  * (sunMask + beamGround + thinSun)   // + sun-beam ground deposit
                  + flatFill   // flat sky fill, faded by the field
                  + dynLightsTerrain(vWorldPos, Nw);

    // r_shade_debug (zoff_params.z) — same view numbers as world_lmap.frag.
    int ldbg = SPEC_DEBUG ? int(L.zoff_params.z + 0.5) : 0;   // SPEC_DEBUG off -> shade-debug branches DCE
    float diagnosticSun = sunMask + beamGround;
    float diagnosticAlpha = base.a;
#include "gi_debug.glsl"
    if (ldbg > 0) {
        vec3 dbg =
            (ldbg == 1) ? albedo :
            (ldbg == 2) ? lm.rgb :
            (ldbg == 3) ? vec3(hemiOccL) :
            (ldbg == 4) ? vec3(gtaoVis()) :
            (ldbg == 5) ? vec3(skyAmbientGate(vWorldPos)) :
            (ldbg == 6) ? skyAmbient(gtaoBentN(geomN)) :
            (ldbg == 7) ? lighting :
            (ldbg == 8) ? L.ambient.rgb * occ * skyAmbientGate(vWorldPos) * flatK :
            (ldbg == 9) ? L.sun_color.rgb * sunMask :
            (ldbg == 11) ? ambFill :          // the ambient AS SHIPPED (probe field when r_ddgi_light > 0)
                          vec3(clamp(L.rain_params.y, 0.0, 1.0) * rainVis(vWorldPos));
        outColor = vec4(dbg, base.a);
        return;
    }
