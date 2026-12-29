#ifndef DEBUG_RAMP_GLSL
#define DEBUG_RAMP_GLSL
// Blue (low) → green → red (high) for the debug views. Deliberately not a hue
// rotation of the radiance: the eye reads a ramp quantitatively and a hue
// qualitatively.
vec3 powerRamp(float x)
{
    x = clamp(x, 0.0, 1.0);
    return (x < 0.5) ? mix(vec3(0.05, 0.1, 0.8), vec3(0.1, 0.9, 0.2), x * 2.0)
                     : mix(vec3(0.1, 0.9, 0.2), vec3(1.0, 0.25, 0.05), (x - 0.5) * 2.0);
}
#endif // DEBUG_RAMP_GLSL
