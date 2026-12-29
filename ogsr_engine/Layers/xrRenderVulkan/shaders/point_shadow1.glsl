#ifndef POINT_SHADOW1_GLSL
#define POINT_SHADOW1_GLSL
#include "shadow_math.glsl"
// Point POOL (cube array) shadow, 1 tap, for foliage and fog. `cube` = the light's
// cube-array index. Requires `uPointShadow` (cube array) declared before the #include.
float pointShadow1(vec3 wp, vec3 lp, float range, int cube)
{
    // LINEAR-depth compare, world epsilon (same fix as the spot pool) — the old
    // 0.01 NDC bias grew to metres at the range edge and ate far NPC shadows.
    vec3 d = wp - lp;
    float z = max(max(abs(d.x), abs(d.y)), abs(d.z));
    float zMap = texture(uPointShadow, vec4(d, float(cube))).r;
    zMap = pointLinZ(zMap, range);
    return (lampShadowRef(z, 2.0 / float(textureSize(uPointShadow, 0).x)) <= zMap) ? 1.0 : 0.0;
}
#endif // POINT_SHADOW1_GLSL
