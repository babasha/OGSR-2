#version 450
#extension GL_GOOGLE_include_directive : require
// xrRenderVulkan — detail (grass) vertex shader.
// Per-vertex (binding 0): pos + uv + height
// Per-instance (binding 1): 3 transform rows + color (sun, giPacked, tuft coverage, hemi)

layout(location = 0) in vec3  aPos;
#include "detail_leaf.glsl"
layout(location = 1) in vec2  aUV;
layout(location = 2) in float aHeight;
layout(location = 3) in vec4  aInstRow0;
layout(location = 4) in vec4  aInstRow1;
layout(location = 5) in vec4  aInstRow2;
layout(location = 6) in vec4  aInstColor;   // (sun, giPacked, tuft coverage, hemi)
// The per-tuft probe-field sample detail_generate packed into color.g — declared
// as a SECOND attribute over the same bytes (R32_UINT @ offset 52, binding 1) so
// the rgb9e5 payload is fetched as raw bits. Reading it through aInstColor.g +
// floatBitsToUint would push the bits through a FLOAT attribute fetch, where a
// payload that happens to look like NaN/denormal has no bit-preservation
// guarantee — the same class of mine as the push-constant offsets.
layout(location = 7) in uint  aGIField;

// ⭐ THE WHOLE BLOCK, from the shared header — not a hand-copied twin of
// detail.frag's. Same cure as tree_gfx_push.glsl.
#include "detail_gfx_push.glsl"   // DetailConstants (144 B) — matches DetailGfxPushConstants
#include "detail_pose.glsl"
#ifdef DETAIL_R1V
#include "shadow_math.glsl"       // nfs43: cascTap
#include "nx_sun_shadow.glsl"     // nfs43: the live sun shadow, per vertex
#define NX_WET_VERTEX
#include "nx_wet.glsl"             // v317: the wet grass, per vertex
#include "nx_fog.glsl"             // 10-10: the fog fades into the sky behind (r_fog_sky), per vertex
#endif

// ---- INTERPOLANTS: 8 components (was 13) — the same diet the crown went
// through. The two baked per-slot occluders come from the INSTANCE record, so
// they are `flat`: every vertex of a tuft carries the identical value, and
// interpolating one was a weighted average of copies of one number. The old
// vColor was a vec4 carrying ONE number in .r with .gba hard-coded; the old
// vSunLit (vec3) was pc.vSunColor.rgb * that scalar — a push constant times a
// flat float, which the fragment now rebuilds with one multiply instead of
// carrying three interpolated components for the whole shader.
layout(location = 0) out vec2  vUV;
#ifdef DETAIL_R1V
// nfs32 R1V grass (detail_r1v.vert.spv, Switch): the tuft light, the world position and the fog, per vertex.
layout(location = 1) out vec3  vLight;
layout(location = 2) out vec3 vWorld;
layout(location = 3) out vec3  vFogC;   // 10-10: the fog's share of the colour (nxFogColor x fog); vLight carries (1 - fog)
#else
layout(location = 1) flat out float vHemi;    // baked per-slot hemi occlusion (aInstColor.a)
layout(location = 2) out float vHeight;
layout(location = 3) flat out float vSunOcc;  // baked per-slot sun occlusion (aInstColor.r)
layout(location = 4) out vec3  vWPos;         // world-space position (shadow lookup)
// rgb9e5 probe-field sample, once per tuft (detail_generate). Consumed only by
// the GRASS_GI_INST fragment twin; the per-pixel twin simply leaves the output
// unread, which the interface rules allow — ONE vertex shader serves both.
layout(location = 5) flat out uint  vGI9;
layout(location = 7) out vec4 vLeaf;
layout(location = 9) flat out vec3 vRoot;
layout(location = 8) out vec3 vLeafContact;
layout(std430,set=0,binding=2) readonly buffer GrassTransport { uint w[]; } gt;

// The bake is indexed by the unbent root, never by a compacted instance ID.
// The table lives after the normal generator metadata in the same SSBO.
void applyTransport(mat4x3 inst) {
    uint start=uint(pc.vConsts.w);
    uint size=uint(gt.w.length());
    if(start+8u>=size || gt.w[start]!=0x31545247u)return;
    uvec2 cell=uvec2(ivec2(round(inst[3].xz*32.)))&65535u;
    uint key=cell.x|(cell.y<<16);
    uint count=gt.w[start+3u],lo=0u,hi=count;
    uint rows=start+8u,first=rows+4u*count;
    if(count>4096u || first>=size)return;
    while(lo<hi){
        uint mid=(lo+hi)>>1;
        if(gt.w[rows+4u*mid]<key)lo=mid+1u;
        else hi=mid;
    }
    uint row=rows+4u*lo;
    if(lo>=count || gt.w[row]!=key)return;
    if(length(unpackHalf2x16(gt.w[row+3u])-inst[0].xz)>.002)return;
    uint offset=gt.w[row+1u],index=uint(gl_VertexIndex);
    if(index>=gt.w[row+2u] || offset>=size-first || index>=size-first-offset)return;
    vec4 sample4=unpackUnorm4x8(gt.w[first+offset+index]);
    vec2 visibility=pc.vConsts.z<1.5 ? sample4.xy : sample4.zw;
    float weight=1.-smoothstep(8.,12.,distance(inst[3],L.eye_pos.xyz));
    // The indirect sky integral is independent of time. Hand direct light
    // back to the live five-cone approximation away from the baked sun.
    vec3 direction=uintBitsToFloat(uvec3(gt.w[start+4u],gt.w[start+5u],gt.w[start+6u]));
    float direct=weight*smoothstep(.995,.9999,dot(direction,-L.sun_dir.xyz));
    vLeaf.w=sign(vLeaf.w)*mix(abs(vLeaf.w),max(visibility.x,1./512.),weight);
    vLeafContact.x=mix(vLeafContact.x,visibility.y,direct);
    vLeafContact.z=direct;
}
layout(location = 6) flat out float vCoverage;
#endif

void main()
{
    // Reconstruct 3×4 instance transform (row-major rows in a column-major
    // mat4x3: 3 column-vectors + a translation column).
    mat4x3 inst = mat4x3(
        aInstRow0.xyz, aInstRow1.xyz, aInstRow2.xyz,
        vec3(aInstRow0.w, aInstRow1.w, aInstRow2.w));

    vec3 base = inst * vec4(aPos, 1.0);
    vec3 worldPos = grassPose(base, aHeight, (isLeaf(aUV) ? .38 : 1.) * aPos.y * aInstRow1.y, pc.wind_params, pc.wsetup_grass,
                             pc.wind_anim, pc.wind_params.w, 0);
    gl_Position = pc.mViewProj * vec4(worldPos, 1.0);
    vUV         = leafUV(aUV);

    // Baked per-slot scalars for the fragment: hemi occlusion is lit there with
    // the SAME sky-cube ambient the world ground uses (skyAmbientUp), so grass
    // doesn't read dark against the terrain it grows on; the sun side is
    // rebuilt in the fragment as pc.vSunColor.rgb * vSunOcc and shadowed there.
#ifdef DETAIL_R1V
    // nfs32: what detail.frag -DDETAIL_R1 computes per pixel, term for term (sun * baked sun occlusion + hemi * 1.5 *
    // openness * sky scale + flat ambient; the world position; the fog).
    {
        const float camDist = length(worldPos - L.eye_pos.xyz);
        float sunVisV = 1.0;   // nfs43: live sun shadow at the blade (puddle_geo.w > 0.5 = no maps this frame)
        if (L.puddle_geo.w < 0.5) { float cov; sunVisV = mix(1.0, nxSunShadowCov(worldPos, cov), cov); }
        vLight = pc.vSunColor.rgb * (aInstColor.r * sunVisV) + L.hemi_color.rgb * (1.5 * aInstColor.a * L.sky_params.y) + L.ambient.rgb;
        vLight *= nxWetFoliageLight(worldPos, aInstColor.a);   // v317: wet grass is a darker albedo
        vWorld = worldPos;
        // 10-10 the fog as mix(diff * light, fogColor, fog) split across the stages: the FS adds vFogC to diff * vLight
        const float fog = clamp(camDist * L.fog_params.w + L.fog_params.x, 0.0, 1.0);
        vFogC  = (fog > 0.0) ? nxFogColor(worldPos, fog) * fog : vec3(0.0);
        vLight *= 1.0 - fog;
    }
#else
    vLeaf = leafFrame(aUV,mat3(inst));
    vLeafContact = vec3(-1.,1.,0.);
    if(all(lessThanEqual(aUV,vec2(-16777216.)))) {
        vec3 reflected=reflect(normalize(worldPos-L.eye_pos.xyz),vLeaf.xyz);
        vLeafContact.x=leafContact(aUV,mat3(inst),-L.sun_dir.xyz);
        vLeafContact.y=leafContact(aUV,mat3(inst),reflected);
    }
    vHemi   = aInstColor.a;
    vSunOcc = aInstColor.r;
    vRoot = inst[3].xyz;
    vWPos   = worldPos;
    vHeight = aHeight;
    vCoverage = aInstColor.b;
    if(vCoverage<0.) {
        uint packed=uint(-vCoverage)-1u;
        vCoverage=float(packed>>16)/255.;
        vec4 sky=vec4((uvec4(packed)>>uvec4(0,4,8,12))&15u)/15.;
        float layer=clamp((base.y-inst[3].y)*5.,0.,3.);
        int i=min(2,int(layer));
        float openSky=mix(sky[i],sky[i+1],layer-float(i));
        // Preserve the broad-leaf sign even for a fully sheltered root.
        vLeaf.w*=mix(max(openSky,1./32.),1.,smoothstep(8.,12.,length(base-L.eye_pos.xyz)));
    }
    if(pc.vConsts.z>.5 && vLeafContact.x>=0. && vCoverage>=0.)applyTransport(inst);
    vGI9    = aGIField;
#endif
}
