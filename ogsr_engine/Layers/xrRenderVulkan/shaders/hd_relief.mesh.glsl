#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_EXT_buffer_reference : require
layout(local_size_x=32) in;
layout(triangles,max_vertices=45,max_primitives=64) out;
layout(set=0,binding=3) uniform sampler2D heightMap;
layout(buffer_reference,std430,buffer_reference_align=4) readonly buffer Cage { uint words[]; };
layout(push_constant) uniform Relief {
    mat4 vp;
    layout(offset=76) float detail;
    layout(offset=88) Cage cage;
    vec4 eyeHeight;
} pc;
layout(location=0) out vec2 vUV[];
layout(location=1) out vec2 vDetailUV[];
layout(location=6) out vec4 vPatchShape[];
layout(location=2) out vec2 vLmapUV[];
layout(location=3) out vec3 vWorldPos[];
layout(location=4) out vec3 vNormal[];
vec2 short2(uint a) { return vec2(int(a<<16)>>16,int(a)>>16); }
// Row r has r+1 vertices and 2r+1 faces connecting it to row r+1.
// Identical edge subdivisions on all patches, including across UV islands.
void main() {
    uint lane=gl_LocalInvocationIndex;
    SetMeshOutputsEXT(45,64);
    for (uint i=lane;i<45;i+=32) {
        uint r=0;
        while ((r+1)*(r+2)/2<=i) ++r;
        uint j=i-r*(r+1)/2;
        vec3 w=vec3(8-r,r-j,j)*.125;
        precise vec3 p=vec3(0);
        vec3 n=vec3(0);
        vec2 uv=vec2(0), lm=vec2(0);
        for (uint k=0;k<3;k++) {
            uint a=24*gl_WorkGroupID.x+8*k;
            p+=w[k]*uintBitsToFloat(uvec3(pc.cage.words[a],pc.cage.words[a+1],pc.cage.words[a+2]));
            n+=w[k]*(unpackUnorm4x8(pc.cage.words[a+3]).bgr*2.-1.);
            vec2 frac=vec2(pc.cage.words[a+4]>>24,pc.cage.words[a+5]>>24)/255.;
            uv+=w[k]*(short2(pc.cage.words[a+6])+frac)/1024.;
            lm+=w[k]*short2(pc.cage.words[a+7])/32768.;
        }
        n=normalize(n);
        float h=(textureLod(heightMap,uv,0.).a*255.-128.)*(pc.eyeHeight.w/127.);
        p+=n*(h*(1.-smoothstep(1.5,6.,distance(pc.eyeHeight.xyz,p))));
        vUV[i]=uv;
        vDetailUV[i]=uv*pc.detail;
        vPatchShape[i]=vec4(1.); // Unmasked experimental cage only
        vLmapUV[i]=lm;
        vWorldPos[i]=p;
        vNormal[i]=n;
        gl_MeshVerticesEXT[i].gl_Position=pc.vp*vec4(p,1.);
    }
    for (uint i=lane;i<64;i+=32) {
        uint r=uint(sqrt(float(i)+.125));
        uint j=i-r*r, a=r*(r+1)/2+j/2, b=a+r+1;
        gl_PrimitiveTriangleIndicesEXT[i]=(j%2==0)?uvec3(a,b,b+1):uvec3(a,b+1,a+1);
    }
}
