#version 450
#extension GL_GOOGLE_include_directive : require
layout(location=0) in vec2 vUV;
layout(set=1,binding=0) uniform sampler2D uDiffuse;
layout(location=1) flat in uint thinBlade;
layout(set=0,binding=4) buffer ThinPages { uint leafPages[]; };
#include "leaf_shadow_store.glsl"
void main() {
    vec4 c=texture(uDiffuse,vUV);
    if(c.a<.5) discard;
    if(thinBlade!=0u) storeLeaf(c.rgb);
}
