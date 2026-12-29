#ifndef GI_REFLECTANCE_GLSL
#define GI_REFLECTANCE_GLSL
// Experimental +1 EV for legacy opaque diffuse maps in linear space.
// Bound the strongest channel, preserving hue and leaving black black.
vec3 giLegacyReflectance(vec3 diffuse)
{
    vec3 rho = 2.0 * max(diffuse, vec3(0.0));
    float peak = max(rho.r, max(rho.g, rho.b));
    return rho * (0.9 / max(0.9, peak));
}
#endif
