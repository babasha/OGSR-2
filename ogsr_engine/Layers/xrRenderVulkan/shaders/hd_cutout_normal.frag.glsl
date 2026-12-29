#version 450
#extension GL_GOOGLE_include_directive : require
#define HD_SET 0
#include "hd_coverage.glsl"
layout(location=2) in vec4 nHemi;
layout(location=0) out vec4 packedNormal;
void main()
{
    coverage();
    packedNormal=vec4(normalize(nHemi.xyz)*0.5+0.5,0.30+clamp(nHemi.w,0.,1.)*0.45);
}
