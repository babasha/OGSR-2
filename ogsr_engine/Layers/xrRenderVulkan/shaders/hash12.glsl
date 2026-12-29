#ifndef HASH12_GLSL
#define HASH12_GLSL
// Plain white-noise hash of a 2D point ("hash without sine"), 0..1.
float hash12(vec2 p)
{
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
#endif // HASH12_GLSL
