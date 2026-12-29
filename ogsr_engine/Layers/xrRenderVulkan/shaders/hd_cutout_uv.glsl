layout(location=0) in vec3 pos;
layout(location=1) in vec2 uvShort;
layout(location=2) in vec4 tangent;
layout(location=3) in vec4 binormal;
layout(constant_id=200) const float XR_SHORT_ATTR=1.0;
layout(location=0) out vec2 vUV;
layout(location=1) flat out uint material;
vec2 decodeUV() { return (uvShort*XR_SHORT_ATTR+vec2(tangent.a,binormal.a))/1024.; }
