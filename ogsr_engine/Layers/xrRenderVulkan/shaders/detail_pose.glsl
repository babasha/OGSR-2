// Shared vertex deformation. Motion must rasterize the same silhouette as
// forward and use the previous actor positions as well as the previous wind.
#define DETAIL_ACTORS
#include "light_ubo.glsl"
#include "ssfx_wind.glsl"

vec3 grassPose(vec3 base, float h, float heightM, vec4 wind, vec4 setup, vec4 drift, float scale, int frame)
{
    WindSetup W = ssfx_wind_setup(wind, setup, drift.w);
    vec3 pos = base + ssfx_wind_grass(base, h, heightM, W, drift.xy) * scale;
    if (h < 0.01) return pos;

    // Pick the strongest contact, so overlapping actors cannot stack bends.
    // A smooth radial field has zero sideways displacement at the centre:
    // compress there instead of flipping the direction across the foot.
    float strongest = 0.0;
    vec3 bend = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        vec4 actor = L.grass_actors[frame][i];
        vec3 d = pos - actor.xyz;
        float d2 = dot(d.xz, d.xz);
        if (d2 >= actor.w * actor.w || abs(d.y - 0.5) > 1.0) continue;
        float t = 1.0 - d2 / (actor.w * actor.w);
        float weight = t * t * (1.0 - smoothstep(0.55, 1.0, abs(d.y - 0.5)));
        if (weight > strongest) {
            strongest = weight;
            bend = vec3(d.x, -0.22 * actor.w, d.z);
        }
    }
    // Low plants fold less than tall blades, especially right underfoot.
    return pos + bend * (strongest * h * h * clamp(heightM * 3.0, 0.0, 1.0));
}
