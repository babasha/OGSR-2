#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_GOOGLE_include_directive : require
#include "detail_leaf.glsl"
#include "detail_gfx_push.glsl"
#include "detail_pose.glsl"

// One X group per folded blade or ordinary meshlet. Y is the visible
// instance supplied by the existing generator, including its GI sample.
layout(local_size_x=32) in;
layout(triangles,max_vertices=45,max_primitives=56) out;
layout(set=0,binding=2,std430) readonly buffer Pack { uint w[]; } data;
layout(set=0,binding=3,std430) readonly buffer Visible { uvec4 rows[]; } instances;
layout(location=0) out vec2 vUV[];
layout(location=1) flat out float vHemi[];
layout(location=2) out float vHeight[];
layout(location=3) flat out float vSunOcc[];
layout(location=4) out vec3 vWPos[];
layout(location=5) flat out uint vGI9[];
layout(location=6) flat out float vCoverage[];
layout(location=7) out vec4 vLeaf[];
layout(location = 9) flat out vec3 vRoot[];
layout(location=8) out vec3 vLeafContact[];

vec3 point(uint at) {
    return uintBitsToFloat(uvec3(data.w[at],data.w[at+1],data.w[at+2]));
}
vec2 codes(uint at) {
    return uintBitsToFloat(uvec2(data.w[at+3],data.w[at+4]));
}
vec3 contact(vec2 uv,mat3 basis,vec3 pos,vec3 normal) {
    if(!isLeaf(uv))return vec3(-1.,1.,0.);
    vec3 reflected=reflect(normalize(pos-L.eye_pos.xyz),normal);
    return vec3(leafContact(uv,basis,-L.sun_dir.xyz),leafContact(uv,basis,reflected),0.);
}

void main() {
    uint lane=gl_LocalInvocationIndex;
    uint table=uint(abs(pc.vConsts.z));
    uint entry=table+4u*gl_WorkGroupID.x;
    uint baseV=table+data.w[entry],baseT=table+data.w[entry+1];
    uint nv=data.w[entry+2],nt=data.w[entry+3];
    uint root=4u*(uint(pc.vConsts.w)+gl_WorkGroupID.y);
    vec4 x=uintBitsToFloat(instances.rows[root]);
    vec4 y=uintBitsToFloat(instances.rows[root+1]);
    vec4 z=uintBitsToFloat(instances.rows[root+2]);
    vec4 color=uintBitsToFloat(instances.rows[root+3]);
    mat4x3 inst=mat4x3(x.xyz,y.xyz,z.xyz,vec3(x.w,y.w,z.w));
    mat3 basis=mat3(inst);
    bool blade=nt==0u;
    float dist=distance(inst[3],L.eye_pos.xyz);
    float curve=1.-smoothstep(8.,12.,dist);
    bool refine=blade && pc.vConsts.z<0. && dist<12.;
    if(blade) { nv=refine ? 45u:24u; nt=refine ? 56u:28u; }
    SetMeshOutputsEXT(nv,nt);
    for(uint i=lane;i<nv;i+=32u) {
        uint row=i/3u;
        uint at=baseV+6u*(refine ? (row/2u)*3u+i%3u : i);
        vec3 pos=point(at);
        float height=uintBitsToFloat(data.w[at+5]);
        vec2 code=codes(at),uv=leafUV(code);
        vec4 leaf=leafFrame(code,basis);
        bool halfRow=refine && (row&1u)!=0u;
        if(halfRow) {
            // Catmull-Rom midpoint, using mirrored end knots. Interpolate
            // decoded attributes only: packed UVs include normal and AO bits.
            vec3 nextP=point(at+18u);
            vec3 prevP=row==1u ? 2.*pos-nextP : point(at-18u);
            vec3 after=row==13u ? 2.*nextP-pos : point(at+36u);
            pos=.5*(pos+nextP)+curve*(pos+nextP-prevP-after)/16.;
            height=.5*(height+uintBitsToFloat(data.w[at+23u]));
            vec2 nextUV=codes(at+18u);
            uv=.5*(uv+leafUV(nextUV));
            leaf=.5*(leaf+leafFrame(nextUV,basis));
            leaf.xyz=normalize(leaf.xyz);
        }
        vec3 base=inst*vec4(pos,1.);
        vec3 world=grassPose(base,height,(isLeaf(code) ? .38:1.)*pos.y*y.y,
            pc.wind_params,pc.wsetup_grass,pc.wind_anim,pc.wind_params.w,0);
        vec3 vis=contact(code,basis,world,leaf.xyz);
        if(halfRow)vis=.5*(vis+contact(codes(at+18u),basis,world,leaf.xyz));
        float coverage=color.b;
        if(coverage<0.) {
            uint packed=uint(-coverage)-1u;
            coverage=float(packed>>16)/255.;
            vec4 sky=vec4((uvec4(packed)>>uvec4(0,4,8,12))&15u)/15.;
            float layer=clamp((base.y-inst[3].y)*5.,0.,3.);
            int k=min(2,int(layer));
            float openSky=mix(sky[k],sky[k+1],layer-float(k));
            leaf.w*=mix(max(openSky,1./32.),1.,smoothstep(8.,12.,length(base-L.eye_pos.xyz)));
        }
        gl_MeshVerticesEXT[i].gl_Position=pc.mViewProj*vec4(world,1.);
        vUV[i]=uv; vHeight[i]=height; vHemi[i]=color.a; vSunOcc[i]=color.r;
        vRoot[i] = inst[3].xyz;
        vWPos[i]=world; vGI9[i]=instances.rows[root+3].y; vCoverage[i]=coverage;
        vLeaf[i]=leaf; vLeafContact[i]=vis;
    }
    for(uint i=lane;i<nt;i+=32u) {
        uvec3 tri;
        if(blade) {
            uint a=(i/4u)*3u+(i/2u)%2u;
            tri=a+((i&1u)==0u ? uvec3(0,1,4) : uvec3(0,4,3));
        } else {
            tri=(uvec3(data.w[baseT+i])>>uvec3(0,8,16))&255u;
        }
        gl_PrimitiveTriangleIndicesEXT[i]=tri;
    }
}
