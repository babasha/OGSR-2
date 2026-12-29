#version 460
layout(location=0) in vec3 pos;
layout(location=1) in vec2 raw;
layout(location=2) in vec4 packedN;
layout(constant_id=200) const float XR_SHORT_ATTR=1.0;
layout(push_constant) uniform Pane {mat4 vp; vec4 optics;} pc;
layout(location=0) out vec3 wp;
layout(location=1) out vec2 fromFrame;
layout(location=2) out vec3 normal;
layout(location=3) out float paneSky;
void main(){
    gl_Position=pc.vp*vec4(pos,1);
    wp=pos;
    paneSky=packedN.a;
    fromFrame=raw*(XR_SHORT_ATTR/1024.);
    normal=packedN.bgr*2.-1.;
}
