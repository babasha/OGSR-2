#version 450
layout(local_size_x=64) in;
struct State { vec4 sphere; vec4 threshold; uvec4 history; };
layout(std430,binding=6) buffer Selection { State item[]; };
layout(push_constant) uniform Camera { vec4 eye; vec4 forwardScale; } pc;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if (i>=item.length()) return;
    vec4 sphere=item[i].sphere;
    float z=dot(sphere.xyz-pc.eye.xyz,pc.forwardScale.xyz);
    float px=pc.forwardScale.w*sphere.w/max(z,.001);
    vec4 edges=item[i].threshold;
    uint old=item[i].history.x;
    uint lod=0u;
    for (uint n=0u;n<4u;++n) {
        float scale=old==~0u ? 1. : old>n ? 1.10 : .90;
        if (edges[n]<=0. || px>=edges[n]*scale) break;
        ++lod;
    }
    item[i].history.x=lod;
}
