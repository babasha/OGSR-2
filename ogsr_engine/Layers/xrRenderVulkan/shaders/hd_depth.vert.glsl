#version 450
#extension GL_GOOGLE_include_directive : require
#include "hd_instance.glsl"
layout(location=0) in vec3 pos;
layout(push_constant) uniform PC {mat4 vp;} pc;
void main(){gl_Position=pc.vp*vec4(hdPosition(pos),1.);}
