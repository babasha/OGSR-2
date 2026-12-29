// Shared by regular world and terrain receivers, inside main().
// Use the raw component before albedo, specular and fog. Post processing
// still applies. No analytic fallback for missing diagnostic resources.
if (SPEC_DEBUG && ldbg >= 101) {
    int mode = ldbg - 100;
    vec3 component = vec3(0.0);
    if (mode == 1) component = L.sun_color.rgb * diagnosticSun;
    else if (mode == 5) component = vec3(visibility);
    else if (mode == 6) {
        if (SPEC_DDGI && L.ddgi_params.x > 0.0)
            component = ddgiSampleIrradiance(vWorldPos, Nw, normalize(L.eye_pos.xyz-vWorldPos), ambientNormal)
                      * ddgiVolumeFade(vWorldPos);
    } else if (mode == 8) component = 0.75 * lighting;
    else if (mode == 11) component = indirect;
    else if (mode == 12)
        component = vec3(L.shadow_params.w > 0.5 ? vsmSunShadow(gl_FragCoord.xy * L.ao_params.xy)
                                                  : sunShadow(vWorldPos));
    else if (SPEC_DDGI && L.ddgi_params.z > 0.0)
        component = gatherUpsample(gl_FragCoord.xy, dot(vWorldPos - L.eye_pos.xyz, L.cam_dir.xyz));
    outColor = vec4(component, diagnosticAlpha);
    return;
}
