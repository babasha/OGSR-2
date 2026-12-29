#version 450
#extension GL_GOOGLE_include_directive : require
#include "hd_instance.glsl"
layout(location=0) in vec3 pos;
layout(location=1) in vec4 normal;
layout(location=0) out vec3 vNormal;
layout(location=2) out float vHemi;
layout(push_constant) uniform PC {mat4 vp;} pc;
void main(){
    gl_Position=pc.vp*vec4(hdPosition(pos),1.);
    vNormal=hdRotation()*(normal.bgr*2.-1.);
    vHemi=hdSky();
}
