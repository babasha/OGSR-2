#version 460
#extension GL_GOOGLE_include_directive : require
#define DDGI_SET 0
#include "ddgi_demand.glsl"
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 2) uniform sampler2D sceneZ;
layout(push_constant) uniform Push { mat4 invViewProj; } pc;
void main()
{
    ivec2 px = ivec2(gl_GlobalInvocationID.xy) * 4;
    ivec2 size = textureSize(sceneZ, 0);
    if (any(greaterThanEqual(px, size))) return;
    float z = texelFetch(sceneZ, px, 0).r;
    if (z >= 0.99999) return;
    vec2 uv = (vec2(px) + 0.5) / vec2(size);
    vec4 pos = pc.invViewProj * vec4(uv * vec2(2,-2) + vec2(-1,1), z, 1);
    markReceiver(pos.xyz / pos.w);
}
