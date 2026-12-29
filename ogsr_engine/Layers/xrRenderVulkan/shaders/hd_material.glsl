#include "hd_layers.glsl"
layout(std430, set=0, binding=5) readonly buffer HDLibrary { HDMaterial hdLibrary[]; };
#ifdef WORLD_BINDLESS
#define HD_NORMAL(m) WORLD_TEX(m.textures.y)
#define HD_ORM(m) WORLD_TEX(m.textures.z)
#define HD_HEIGHT(m) WORLD_TEX(m.textures.w)
#else
#define HD_NORMAL(m) uTexBumpN
#define HD_ORM(m) uTexDetail
#define HD_HEIGHT(m) uTexBumpX
#endif

// One signed height intersection in chart UV for base and all auxiliary maps.
// Keep explicit gradients inside the march. A flat 0.5 texel gives zero shift.
vec2 hdParallax(uint key, vec3 N, vec3 wp, vec2 uv)
{
    HDMaterial m=hdLibrary[key&255u];
    if (m.response.z<=0. || m.textures.y==0u || L.pom_params.w<=0.) return uv;
    vec3 eye=L.eye_pos.xyz-wp;
    float dist=length(eye);
    if (dist>=6.) return uv;
    vec3 V=normalize(eye)*bumpFrame(N,wp,uv);
    float metres=(key>>24u)==0u ? m.metric.x : exp2((float(key>>24u)-64.)*.125);
    float tile=metres/m.metric.x;
    vec2 ray=V.xy*(m.response.z/metres)/max(.28,V.z);
    vec2 q=uv*tile, dx=dFdx(q),dy=dFdy(q);
    float z=textureGrad(HD_HEIGHT(m),q,dx,dy).a-.5;
    float fade=1.-smoothstep(5.,6.,dist);
    if (dist>=5.) return uv+ray*(fade*z);
    float hi=.5;
    float above=hi-textureGrad(HD_HEIGHT(m),q+ray*(hi*tile),dx,dy).a+.5;
    for(int i=1;i<=5;++i) {
        float lo=.5-.2*float(i);
        float below=textureGrad(HD_HEIGHT(m),q+ray*(lo*tile),dx,dy).a-.5-lo;
        if(below>=0.) {
            float hit=mix(hi,lo,above/max(above+below,1.e-6));
            return uv+ray*mix(hit,z,smoothstep(4.,5.,dist));
        }
        hi=lo;
        above=-below;
    }
    return uv+ray*z;
}

void hdSurface(uint key, vec3 N, vec3 wp, vec2 uv, vec3 base, vec4 shape, out vec3 diffuse,
               out vec3 normal, out float rough, out vec3 f0, out bool flame)
{
    HDMaterial m=hdLibrary[key & 255u];
    flame=m.control.z!=0u;
    normal=N;
    vec3 colour=base;
    rough=m.response.x;
    float metal=m.response.y;
    if (m.textures.y!=0u) {
        float metres=exp2((float(key>>24u)-64.)/8.);
        float tile=(key>>24u)==0u ? 1. : metres/m.metric.x;
        vec2 tex=uv*tile;
        vec2 dx=dFdx(tex),dy=dFdy(tex);
        mat3 frame=bumpFrame(N,wp,uv);
        uint bits=m.control.y;
        vec4 relief=vec4(.5,0.,1.,.5);
        if (m.response.z>0. || (bits&(HD_DIRT|HD_DAMAGE|HD_MOISTURE))!=0u)
            relief=textureGrad(HD_HEIGHT(m),tex,dx,dy);
        vec4 orm=textureGrad(HD_ORM(m),tex,dx,dy);
        // Use the same reconstruction footprint as the base atlas.
        float bias=exp2(L.spot_flash.z);
        vec4 n=textureGrad(HD_NORMAL(m),tex,dx*bias,dy*bias);
        vec3 tn=n.xyz*2.-1.;
        if ((key>>24u)==0u) tn.xy*=L.bump_params.x;
        vec3 mapped=frame*tn;
        if (dot(mapped,N)>.15) normal=normalize(mapped);
        hdLayers(m,key,clamp(normal.y,0.,1.),relief,orm,shape,colour,rough,metal);
        rough=sqrt(max(.0,rough*rough+n.a));
    }
    rough=clamp(rough,.045,1.);
    f0=mix(vec3(.04),colour,metal);
    diffuse=colour*(1.-metal);
}
