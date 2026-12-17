#ifndef WINDOW_LIGHT_GLSL
#define WINDOW_LIGHT_GLSL

// Incident direct light only. The raster and GI passes have different
// visibility data but must use the same response at the lit surface.
const float WINDOW_SUN_EXTRA = 1.65;
const float WINDOW_SPOT_EXTRA = 0.85;
const float WINDOW_POINT_EXTRA = 0.75;
const float WINDOW_SUN_LOW = 0.04;
const float WINDOW_SUN_HIGH = 0.40;

// Fade inside the actual shadow radius, even on a short-range lamp.
// This term is added separately from the direct light's squared falloff.
float windowFalloff(float dist, float radius)
{
    float fade = smoothstep(0.0, min(0.38 * radius, 2.8), radius - dist);
    return fade / (1.0 + 0.045 * dist * dist);
}

#endif
