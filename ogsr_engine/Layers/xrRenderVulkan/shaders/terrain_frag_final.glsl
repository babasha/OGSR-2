// world_terrain.frag main() body 4/4 — textual include INSIDE main(). Dry sun
// gloss; rain wetness; sky specular IBL; distance fog; IBL/point debug
// overlays; DLSS-RR guide writes; the final outColor.
// Reads: albedo, lighting, Nw, glossT, sunMask, snow, pud, base, microH.

    float pooled=streetWeight*smoothstep(.52,.89,streetShape.a)*(1.-snow);
    float damp=streetWeight*smoothstep(.025,.56,streetShape.a)*(1.-snow);
    albedo*=1.-.39*damp;
    // Dry sun gloss (R4 gloss in bump .r): material-aware Blinn specular -
    // asphalt/gravel glint, grass matte. Fades out as the ground wets.
    // Match the dry specular lobe, prefiltered environment and RR guide.
    float baseRough = dot(bw, vec4(0.91,0.78,0.94,0.83));
    float roughI = clamp(baseRough - 0.42*clamp(glossT,0.0,1.0) + 0.07*cav,0.35,0.98);
    roughI = mix(roughI,streetShape.b,streetWeight);
    roughI = mix(roughI,.52,damp);
    roughI = mix(roughI,0.92,snow);
    vec3  drySpec  = vec3(0.0);
    float glossStr = L.pom_params5.x;
    if (glossStr > 0.0 && glossT > 0.0 && sunMask > 0.005) {
        vec3  Ld   = normalize(-L.sun_dir.xyz);
        vec3  V    = normalize(L.eye_pos.xyz - vWorldPos);
        vec3  H    = normalize(Ld + V);
        float g    = clamp(glossT, 0.0, 1.0);
        float shin = mix(12.0, 160.0, (1.0-roughI)*(1.0-roughI));             // glossier -> tighter highlight
        float s    = pow(max(dot(Nw, H), 0.0), shin) * g;
        float dry  = (1.0 - clamp(L.rain_params.y, 0.0, 1.0)) * (1.0 - snow);   // snow also kills the dry gloss
        drySpec    = L.sun_color.rgb * (s * glossStr * sunMask * dry);
    }

    // Mirror the terrain mixture used for the ground albedo and roughness.
    vec3 wetRefl = vec3(0.0);
    if (SPEC_WET && WET_FRAME)
    {
        vec4 wetMat = terrainWetMaterial(bw,groundH,groundDist);
        float standing = max(pud*wetMat.w,mudWater)*(1.0-snow);
        // Grass blades retain more diffuse fill than exposed earth. Reuse
        // the splat and filtered grain height so ridges stay lighter as
        // the soil in between them soaks up the first rain.
        float absorption = dot(bw,vec4(0.37,0.71,0.96,0.76));
        absorption *= (1.0-snow)*(1.0-reliefFade*(0.34*(grit-0.5)+0.28*patches));
        // Residual rain in a rut survives dry weather. Use the same wet BRDF,
        // never a second additive reflection when the regular rain pass is on.
        if(damp>0. && L.rain_params.y<.005) {
            // Absorbing wet bank, broad sky lobe only on standing water.
            vec3 eye=normalize(L.eye_pos.xyz-vWorldPos);
            vec3 nr=normalize(mix(Nw,vec3(0,1,0),.94));
            vec3 rr=reflect(-eye,nr);
            vec3 sky=mix(textureLod(uSky0,rr,2.5).rgb,textureLod(uSky1,rr,2.5).rgb,clamp(L.sky_params.x,0.,1.));
            // Bent visibility attenuates the sky near occluders. A street tree
            // canopy cast into the field lowers the incident sky in shaded ruts.
            // Project the reflected ray to two canopy heights. Bound the
            // estimate at grazing angles and keep samples inside this atlas.
            vec2 delta=rr.xz/max(.29,rr.y);
            vec2 rayUV=streetFieldUV+delta*(2.4/32.);
            vec2 farUV=streetFieldUV+delta*(5.0/32.);
            float a=textureLod(uStreetDetail,vec2(.5,0.)+clamp(rayUV*.5,.003,.497),3.).a;
            float b=textureLod(uStreetDetail,vec2(.5,0.)+clamp(farUV*.5,.003,.497),4.).a;
            sky*=mix(vec3(.29,.35,.20),vec3(1.),min(a,b));
            float fresnel=.02+.98*pow(1.-clamp(dot(eye,nr),0.,1.),5.);
            float reflectance=pooled*fresnel*specOcclusion(gtaoBentN(geomN),rr,gtaoVisRaw());
            wetRefl=sky*reflectance*vec3(.93,.91,.86);
            albedo*=1.-reflectance;
        }
        else wetRefl = applyWetnessTerrain(albedo,vWorldPos,Nw,standing,sunMask,
                                      gtaoBentN(geomN),gtaoVisRaw(),absorption,roughI,puddleRainVis);
    }

    // Sky specular IBL (r_ibl): grazing sky reflection on the ground. SKY ONLY —
    // terrain's own drySpec already owns the sun highlight (no double glint).
    // Ground is MATTE when dry (dirt/grass ≈ no gloss); a constant reflection on
    // near-flat ground reads as "lacquer/varnish" at grazing angles. So keep it very
    // rough + scale the strength by WETNESS — the sky sheen appears only as the ground
    // gets wet (physically right), and dry terrain gets just a faint soft sky tint.
    // Wet gloss gated by rainVis (ground under sheds/canopy stays matte) and toned
    // down so wet ground reads as a soft sheen, not a mirror.
    // r_ibl master gate hoisted up: iblSpecular self-early-outs at ibl_params.x, but
    // Vv/wetF's rainVis gathers/roughI ran regardless. Skip when IBL is off (default)
    // — output identical (iblSpecular returned 0 below the same threshold).
    vec3  specIBL = vec3(0.0);
    float specE   = 0.0;   // reflected fraction — taken OFF the diffuse below
    if (SPEC_IBL && L.ibl_params.x > 0.004) {
        vec3  Vv      = normalize(L.eye_pos.xyz - vWorldPos);
        // DRY BASE ONLY. The wet half used to live here too (roughness 0.9 -> 0.5,
        // strength scaled by wetness), on top of the wet reflection applyWetness
        // already produces — the same pixels brightened twice every time it rained.
        // One owner per effect: wet ground is applyWetness's (r_wet_refl), this is
        // the faint dry sky tint that keeps matte dirt from looking cut out.

        vec3  Rv      = reflect(-Vv, Nw);
        float vis     = specOcclusion(gtaoBentN(geomN), Rv, gtaoVisRaw()) * 0.08;
        specIBL       = iblSpecular(Nw, Vv, roughI, vec3(0.04)) * vis;
        specE         = iblSpecWeight(Nw, Vv, roughI, vec3(0.04)) * vis;
    }

    // Distance fog (R4).
    // Energy: the mirrored fraction is not also transmitted (see iblSpecWeight).
    // The legacy gloss input is a specular amplitude. Soil scan roughness
    // controls the lobe width only, not the strength of that lobe.
    drySpec *= (1.-damp)*mix(1.,.04,streetWeight);
    specIBL *= 1.-damp;
    specE *= 1.-damp;
    vec3 col = albedo * lighting * (1.0 - specE) + drySpec + wetRefl + specIBL;
    float fog = clamp(length(vWorldPos - L.eye_pos.xyz) * L.fog_params.w + L.fog_params.x, 0.0, 1.0);
    col = mix(col, L.fog_color.rgb, fog);

    if (SPEC_DEBUG && L.ibl_params.w > 0.5) { outColor = vec4(specIBL, base.a); return; }   // r_ibl_debug
    if (SPEC_DEBUG) {
        vec4 ptdbg = pointDebugOverlay(vWorldPos);
        if (ptdbg.a > 0.5) { outColor = vec4(ptdbg.rgb, base.a); return; }
    }

    // ---- RR GUIDE G-BUFFER ------------------------------------------------
    // Terrain is most of an outdoor frame, so this is the single most valuable
    // guide writer in the renderer. Nw here is the full shading normal (detail
    // bump + mud dents + snow smoothing) and albedo has micro-AO / grime / snow
    // already folded in — exactly what the lighting was multiplied by.
    if (SPEC_RRGUIDE) {
        rrWriteGuides(Nw, roughI, albedo, vec3(0.04),
                      normalize(L.eye_pos.xyz - vWorldPos));
    }
    outColor = vec4(col, base.a);
