#ifndef LAMP_RECEIVER_GLSL
#define LAMP_RECEIVER_GLSL
// What a lit surface reads of lamp_rays.comp. Needs the Lighting UBO `L` and
// cluster_lights.glsl.
#include "lamp_tiles.glsl"
layout(set = ENV_SET, binding = 42) uniform sampler2D uBeams[8];   // beam patterns of the spots

// r_sample_lamps 2 (LampRays::Active): no lamp has a map, all come from lamp_tiles.
bool lampRays() { return L.cluster_params.w > 0.9 && L.cluster_params.w < 1.0; }

// Whose ray a surface may use. Set before dynLights where it is not the default.
const int LAMP_PIXEL = 0;   // the surface is in the prepass depth
const int LAMP_TILE  = 1;   // it is not (glass, particles): only the visibility of its tile
const int LAMP_EYE   = 2;   // it is held at the eye (hands, weapon)
int lampReceiver = LAMP_PIXEL;

ivec2 lampExtent() { return ivec2(round(1.0 / L.ao_params.xy)); }
ivec2 lampPixel()
{
    ivec2 size = lampExtent();
    return clamp(ivec2(gl_FragCoord.xy * L.ao_params.xy * vec2(size)), ivec2(0), size - 1);
}
// The factor of lamp i at pixel px. May be negative: only the sum over all lamps
// and the mean over pixels are light.
float lampFactor(int i, ivec2 px)
{
    ivec4 grid = ivec4(L.cluster_params2);
    int first = grid.x * grid.y * grid.z * grid.w;
    ivec2 size = lampExtent();
    float v = round(LAMP_UNKNOWN * 255.0) / 255.0;
    if (i < LAMP_SLOTS)
        v = lampReceiver == LAMP_EYE ? float((clusterIndex[first + lampEyeWord(size) + (i >> 2)] >> (8 * (i & 3))) & 255u) / 255.0
                                     : lampTileVisibility(first, i, px, size);
    if (lampReceiver != LAMP_PIXEL) return v;
    uint record = clusterIndex[first + px.y * size.x + px.x];
    if (record != 0u && (record & 255u) == uint(i)) v += uintBitsToFloat(record & 0xffffff00u);
    return v;
}

// The beam pattern of spot i (Clustered::Beam, behind the light records).
vec3 lampBeam(int i, vec4 pos, vec4 dir, vec3 wp)
{
    ClusterLight row = clusterLights[256 + i / 6];
    int r = i % 6;
    vec4 pair = r < 2 ? row.pos : r < 4 ? row.color : row.dir;
    vec2 beam = (r & 1) == 0 ? pair.xy : pair.zw;
    if (beam.y < 0.5) return vec3(1.0);
    vec3 v = wp - pos.xyz;
    float z = dot(v, dir.xyz);
    if (z <= 0.0) return vec3(1.0);
    vec3 up = abs(dir.y) > 0.99 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
    up = normalize(up - dir.xyz * dot(up, dir.xyz));
    vec3 right = cross(up, dir.xyz);
    vec2 uv = clamp(vec2(dot(v, right), -dot(v, up)) / (z * beam.x) * 0.5 + 0.5, 0.0, 1.0);
    int k = int(beam.y) - 1;
    // Constant indices: neighbouring pixels may stand in different beams.
    if (k == 0) return textureLod(uBeams[0], uv, 0.0).rgb;
    if (k == 1) return textureLod(uBeams[1], uv, 0.0).rgb;
    if (k == 2) return textureLod(uBeams[2], uv, 0.0).rgb;
    if (k == 3) return textureLod(uBeams[3], uv, 0.0).rgb;
    if (k == 4) return textureLod(uBeams[4], uv, 0.0).rgb;
    if (k == 5) return textureLod(uBeams[5], uv, 0.0).rgb;
    if (k == 6) return textureLod(uBeams[6], uv, 0.0).rgb;
    return textureLod(uBeams[7], uv, 0.0).rgb;
}
#endif
