#version 450
#extension GL_GOOGLE_include_directive : require
#include "hd_instance.glsl"
#include "hd_cutout_uv.glsl"
layout(location=4) in vec4 normal;
layout(location=2) out vec4 nHemi;
layout(push_constant) uniform PC { mat4 vp; } pc;
void main()
{
    gl_Position=pc.vp*vec4(hdPosition(pos),1.);
    nHemi=vec4(hdRotation()*(normal.bgr*2.-1.),hdSky());
    material=hdC.w;
    vUV=decodeUV();
}
