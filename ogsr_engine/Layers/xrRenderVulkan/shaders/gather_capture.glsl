struct ReferencePixel {
    vec4 origin; // w = near distance, zero for invalid pixels
    vec4 normal; // w = view depth
    vec4 gather;
    vec4 evenSum;
    vec4 oddSum;
#ifdef GI_LAMPS
    vec4 lampSum; // reflected RGB and response to unit white emission (Y)
    vec4 direct;  // shadowed receiver RGB, lamp count
    vec4 plain;   // receiver before visibility, emission near lights
#endif
#ifdef GI_STAGES
    // Frozen first frame. The last two lanes compare upsampling kernels.
    vec4 stages; // raw Y, spatial Y, bilinear Y, depth x64 Y
    vec4 fullOrigin;
    vec4 fullNormal;
    vec4 fullSum; // full-res PT sum RGB, depth x16 Y
#endif
};
