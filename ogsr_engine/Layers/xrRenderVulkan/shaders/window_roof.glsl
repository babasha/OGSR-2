#ifndef WINDOW_ROOF_GLSL
#define WINDOW_ROOF_GLSL
#include "window_light.glsl"
// Direct light through an opening: the overhead map identifies sheltered
// receivers. Only the light's own shadow map resolves the aperture and bars.
float windowRoof(vec3 p, mat4 topVP)
{
    vec3 c = (topVP * vec4(p, 1.0)).xyz;
    if (any(greaterThanEqual(abs(c.xy), vec2(1.0))) || c.z <= 0.0 || c.z >= 1.0)
        return 0.0;
    vec2 uv = c.xy * vec2(0.5, -0.5) + 0.5;
    vec4 h = (c.z - textureGather(uRainMap, uv)) / max(abs(topVP[1].z), 1e-6);
    vec4 roof = smoothstep(0.30, 0.95, h) * (1.0 - smoothstep(5.0, 8.0, h));
    vec2 f = fract(uv * vec2(textureSize(uRainMap, 0)) - 0.5);
    vec2 rows = mix(roof.wx, roof.zy, f.x);
    return mix(rows.x, rows.y, f.y);
}
#endif
