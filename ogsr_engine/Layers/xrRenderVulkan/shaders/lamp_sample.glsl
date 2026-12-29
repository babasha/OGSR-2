// A single shadow query per occupied receiver. Keep the BRDF and
// cookie evaluation at the real fragment, storing only ID and 1/P.
#define CLUSTER_SET 0
#define CLUSTER_LIGHT_BINDING 23
#include "cluster_lights.glsl"
#include "light_atten.glsl"
#include "sample_lamp.glsl"

void main()
{
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = ivec2(round(1.0 / pc.res.zw));
    if (any(greaterThanEqual(px, size))) return;
    vec4 grid = pc.prevVP[1];
    int first = int(grid.x * grid.y * grid.z * grid.w);
    int dst = first + int(pc.prevVP[2].y) + px.y * size.x + px.x;
    clusterIndex[dst] = 0u;
    vec2 uv = (vec2(px) + 0.5) * pc.res.zw;
    if (textureLod(uDepth, uv, 0).r >= 0.9999) return;
    vec4 pos = fetchPos(uv);
    vec3 p = pc.camPos.xyz + pos.xyz;
    int ci = clusterOfFragment(p, pc.camPos.xyz, pc.prevVP[3].xyz, uv, vec2(1), pc.prevVP[0], grid);
    int count = int(clusterGrid[ci]);
    if (count == 0) return;
    vec3 n = reconNormal(uv, pos, -normalize(pos.xyz));
    uint seed = wrcMix(uint(dst)) ^ wrcMix(uint(pc.params.x));
    // The coarse records follow the render pixels. Only reuse samples from
    // the same surface. At silhouettes trace the actual receiver below.
    if (pc.prevVP[2].y == 0.0) {
        ivec2 coarse = ivec2(pc.prevVP[2].zw);
        vec2 at = uv * vec2(coarse) - 0.5;
        float mass = 0.0;
        uint record = 0u;
        for (int j=0; j<4; ++j) {
            ivec2 q = ivec2(floor(at)) + ivec2(j&1,j>>1);
            if (any(lessThan(q,ivec2(0))) || any(greaterThanEqual(q,coarse))) continue;
            vec2 st = (vec2(q)+0.5)/vec2(coarse);
            vec4 r = fetchPos(st);
            vec3 v = r.xyz-pos.xyz;
            float plane = abs(dot(n,v));
            if (plane > max(0.002,0.1*length(v))) continue;
            float cosine = dot(n,reconNormal(st,r,-normalize(r.xyz)));
            if (cosine < 0.9) continue;
            vec2 w = 1.0-abs(at-vec2(q));
            float weight = w.x*w.y*cosine;
            if (weight > 0.0 && takeLamp(weight,mass,wrcMix(seed ^ uint(j))))
                record = clusterIndex[first+size.x*size.y+q.y*coarse.x+q.x];
        }
        if (mass > 0.0) { clusterIndex[dst] = record; return; }
    }
    float total = 0.0, chosen = 0.0;
    uint id = 0u;
    for (int k = 0; k < count; ++k) {
        uint i = clusterIndex[ci * int(grid.w) + k];
        if (i < 16u && (uint(pc.prevVP[2].x) & (1u << i)) != 0u) continue;
        ClusterLight light = clusterLights[i];
        vec3 dir;
        float dist, ndl;
        float a = dynLightAtten(light.pos, light.color, light.dir, p, n, dir, dist, ndl);
        float w = a * max(ndl, 0.0) * dot(light.color.rgb, vec3(0.2126, 0.7152, 0.0722));
        if (w > 0.0 && takeLamp(w, total, wrcMix(seed ^ wrcMix(i)))) {
            chosen = w;
            id = i;
        }
    }
    if (chosen == 0.0) return;
    vec3 d = clusterLights[id].pos.xyz - p;
    float dist = length(d);
    rtAtest = pc.atest;
    float end = lampShadowLength(dist, clusterLights[id].color, clusterLights[id].dir);
    if (end > 0.01 && rtOccluded(p + n * 0.02, d / dist, 0.01, end)) return;
    clusterIndex[dst] = (floatBitsToUint(total / chosen) & 0xffffff00u) | id;
}
