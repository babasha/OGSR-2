#version 450
#extension GL_GOOGLE_include_directive : require
layout(location=0) in vec2 vUV;
layout(set=1,binding=0) uniform sampler2D uDiffuse;
layout(push_constant) uniform PC { float uvScale; float alphaRef; uint cap; uint pad; } pc;
layout(set=2,binding=3) buffer ThinPages { uint leafPages[]; };
#include "leaf_shadow_store.glsl"
void main() {
    vec4 c=texture(uDiffuse,vUV);
    if(c.a<pc.alphaRef) discard;
    if(c.g>c.b*1.18 && c.g>c.r*.95) storeLeaf(c.rgb);
}
