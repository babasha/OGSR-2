#version 450
// WorldLmapVS + world_lmap.tesc. Fractional odd spacing matches the world.
// The signed alpha field already contains boundary/contact weights.
layout(triangles, fractional_odd_spacing, ccw) in;
layout(set=0,binding=3) uniform sampler2D heightMap;
layout(location=0) in vec2 uv[];
layout(location=1) in vec2 detail[];
layout(location=2) in vec2 lightmap[];
layout(location=3) in vec3 world[];
layout(location=4) in vec3 normal[];
layout(location=0) out vec2 vUV;
layout(location=1) out vec2 vDetailUV;
layout(location=6) in vec4 tPatchShape[];
layout(location=6) out vec4 vPatchShape;
layout(location=2) out vec2 vLmapUV;
layout(location=3) out vec3 vWorldPos;
layout(location=4) out vec3 vNormal;
layout(push_constant) uniform Relief {
    mat4 vp;
    layout(offset=88) float nearM;
    float farM;
    vec4 eyeHeight;
} pc;
invariant gl_Position;

void main() {
    vec3 w=gl_TessCoord;
    vUV=uv[0]*w.x+uv[1]*w.y+uv[2]*w.z;
    vDetailUV=detail[0]*w.x+detail[1]*w.y+detail[2]*w.z;
    vPatchShape=tPatchShape[0]*w.x+tPatchShape[1]*w.y+tPatchShape[2]*w.z;
    vLmapUV=lightmap[0]*w.x+lightmap[1]*w.y+lightmap[2]*w.z;
    precise vec3 p=world[0]*w.x+world[1]*w.y+world[2]*w.z;
    vNormal=normalize(normal[0]*w.x+normal[1]*w.y+normal[2]*w.z);
    float t=1.-smoothstep(pc.nearM,pc.farM,distance(pc.eyeHeight.xyz,p));
    float h=(textureLod(heightMap,vUV,0.).a*255.-128.)*(pc.eyeHeight.w/127.);
    vWorldPos=p+vNormal*(h*t);
    gl_Position=pc.vp*vec4(vWorldPos,1.);
}
