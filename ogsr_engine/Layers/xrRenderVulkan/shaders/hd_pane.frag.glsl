#version 460
#extension GL_GOOGLE_include_directive : require
#ifdef RT_REFLECTIONS
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require
#endif
#include "light_ubo.glsl"
#include "world_variants.glsl"
#define VSM_GRASS_DIRECT      // the sun at the pane, not at what the screen mask shows behind it
#include "vsm_sample.glsl"
#include "cluster_lights.glsl"
#include "shadow_common.glsl"
#include "env_common.glsl"
#include "sky_halfcube.glsl"
#include "sky_ambient.glsl"
#include "ddgi_receiver.glsl"
#include "glass.glsl"
// Lamps mirrored in the panes: the highlight hook of light_shade.glsl.
#define SKINNED_PROP_LIGHT
vec3 propHighlights = vec3(0.0);
float propLampSpec(vec3 N, vec3 wp, vec3 ld)
{
    vec3 V = normalize(L.eye_pos.xyz - wp);
    return glassLampGlint(dot(N, V) < 0.0 ? -N : N, V, ld);
}
#ifdef RT_REFLECTIONS
#define LAMP_OWN_RAY          // the pane is not in the prepass depth
#include "light_atten.glsl"   // before lamp_receiver.glsl: the length of that ray
#endif
#include "light_shade.glsl"
#ifdef RT_REFLECTIONS
#define RT_SET 2
#define RT_B_TLAS 0
#define RT_B_VERTS 1
#define RT_B_MATS 2
#define RT_B_ALBEDO 3
#define RT_TEX_SET 3
#include "rt_shade.glsl"
#else
#include "reflection_screen.glsl"
#endif
layout(set=0,binding=0) uniform sampler2D depthTex;
layout(set=0,binding=1) uniform sampler2D scene;
layout(push_constant) uniform Pane { mat4 vp; vec4 optics; } pc;
layout(location=0) in vec3 wp;
layout(location=1) in vec2 fromFrame;
layout(location=2) in vec3 normal;
layout(location=3) in float paneSky;
layout(location=0) out vec4 color;

float hash2(vec2 p){
    vec3 q=fract(p.xyx*vec3(.1031,.103,.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
float cloud(vec2 p){
    vec2 f=fract(p), i=floor(p);
    f=f*f*(3.-2.*f);
    return mix(mix(hash2(i),hash2(i+vec2(1,0)),f.x),
               mix(hash2(i+vec2(0,1)),hash2(i+1.),f.x),f.y);
}
vec2 project(vec3 p){
    vec4 q=pc.vp*vec4(p,1);
    return .5+vec2(.5,-.5)*q.xy/max(.001,q.w);
}
void main(){
    vec2 res=vec2(textureSize(scene,0)),uv=gl_FragCoord.xy/res;
    vec3 I=wp-L.eye_pos.xyz;
    float dist=length(I);
    I/=dist;
    vec3 N=normalize(normal);
    // Approximate the projected width of a 10 cm fragment. Compute before
    // discard so derivatives are also defined at the contour of the glass.
    float paneFootprint=max(length(dFdx(wp)),length(dFdy(wp)));
    float farPane=smoothstep(.0018,.0046,paneFootprint);
    float z=texelFetch(depthTex,ivec2(gl_FragCoord.xy),0).r;
    bool hidden=dot(N,I)>=0. || z<=gl_FragCoord.z;
    if(glassQuadAll(hidden))discard;
    bool edge=fromFrame.x>.94;
    vec3 T=normalize(cross(abs(N.y)<.95?vec3(0,1,0):vec3(1,0,0),N));
    vec3 B=cross(N,T);
    vec2 p=vec2(dot(T,wp),dot(B,wp));
    float grain=cloud(p*740.);
    // fromFrame.y runs to the nearest bar. Where it grows upwards, that bar is the sill.
    float up=dot(vec2(dFdx(fromFrame.y),dFdy(fromFrame.y)),vec2(dFdx(wp.y),dFdy(wp.y)));
    float low=up>0. ? 1.-smoothstep(0.,.38,fromFrame.y) : 0.;
    float rim=1.-smoothstep(.002,.045,min(fromFrame.x,fromFrame.y));
    float line=abs(fract(dot(p,vec2(9.1,13.3))+.07*cloud(p*91))-.5);
    float scratch=(1.-smoothstep(.002,.022,line))*smoothstep(.62,.84,cloud(36.*p));
    GlassGrime grime=glassGrime(wp,paneFootprint,.56,low,rim);
    float dirt=edge ? .15 : max(grime.cover,.35*scratch);
    vec2 slope=vec2(cloud(p*18.),cloud(p*22.+8.))-.5;
    slope*=1.-farPane;
    float chip=edge?.11:.009;
    vec3 face=normalize(N+chip*(T*slope.x+B*slope.y));
    float cosine=clamp(dot(-I,face),0.,1.);
    float F=glassFresnel(cosine);
    vec2 lookup=uv;
    if(pc.optics.x>0.){
        // Two interfaces of a 2.7 mm slab. The exit normal differs slightly
        // on old glass. Parallel interfaces change position, not direction.
        vec3 inside=refract(I,face,1./1.5);
        vec3 exitP=wp+inside*(.0027/max(.1,-dot(inside,face)));
        vec3 exitN=normalize(face+(edge?.024:.0052)*(T*slope.y-B*slope.x));
        vec3 transmitted=refract(inside,exitN,1.5);
        float behind=clamp(L.cam_rightT.w/(z-L.cam_dir.w)-1./gl_FragCoord.w,.005,40.);
        vec2 shift=(project(exitP+transmitted*behind)-uv)*res*pc.optics.x*2.;
        shift*=min(1.,12./max(.001,length(shift)));
        vec2 candidate=uv+shift/res;
        if(dot(transmitted,transmitted)>.5 && glassSafeFootprint(depthTex,uv,gl_FragCoord.z)&&glassSafeFootprint(depthTex,candidate,gl_FragCoord.z)&&glassSafeFootprint(depthTex,(candidate+uv)*.5,gl_FragCoord.z))lookup=candidate;
    }
    vec3 background=textureLod(scene,lookup,0.).rgb;
    vec3 mirror=reflect(I,face);
    float rough=mix(.11+.3*dirt,.63,farPane);
    vec3 sky=glassSky(mirror,rough);
    // Where nothing is traced: the sky as far as this pane sees it, else the room.
    GlassLight light=glassLight(wp,N,-I,mirror,paneSky);
    if(hidden)discard;
    vec3 distant=glassEnvFromSky(mirror,sky,paneSky,light);
    vec3 refl=distant;
    vec3 sunlight=L.sun_color.rgb*glassSunVis(wp,paneSky);
    vec3 sun=normalize(-L.sun_dir.xyz);
    vec3 R=mirror;
    if(pc.optics.z>0.){
        if(!edge&&dirt<.7&&dist<42.&&farPane<1.){
#ifdef RT_REFLECTIONS
            if(pc.optics.w>.5){
                RTHit h=rtTraceClosest(wp+N*.006,R,.012,clamp(12.+8.*floor(L.shorefoam.w),20.,46.));
                if(h.hit){
                    vec3 hemi=L.ambient.rgb+skyAmbient(h.nrm);
                    refl=h.albedo*(hemi+L.sun_color.rgb*max(0.,dot(sun,h.nrm))*glassSunVis(h.pos,0.));
                }
            }
#else
            float travel;
            vec4 hit=reflectedScreen(depthTex,scene,wp+N*.006,R,15.,.04+.3*dirt,travel);
            refl=mix(distant,hit.rgb,hit.a);
#endif
        }
        if(!edge) refl=mix(refl,distant,farPane);
        float highlight=glassSunGlint(R);
        if(highlight>.001)refl+=sunlight*highlight;
    }else F=0.;
    float fog=clamp(dist*L.fog_params.w+L.fog_params.x,0.,1.);
    refl=mix(refl,L.fog_color.rgb,fog);
    vec3 tint=edge?vec3(.67,.96,.83):vec3(.984,.992,1.);
    // The two faces have distinct vertices. Visibility is sampled just
    // outside each face along its own normal by the decor loader.
    lampReceiver=LAMP_TILE;                 // without rays, as the old glass
    vec3 lamps=dynLights(wp,face);          // fills propHighlights on the way
    vec3 dust=glassFilm(grime.color,light,N,sunlight,lamps);
    dust=mix(dust,L.fog_color.rgb,fog);
    if(pc.optics.z<=0.)propHighlights=vec3(0.);
    vec3 result=mix(mix(background*tint,refl,F)+propHighlights*(1.-fog),dust,dirt);
    if(edge){
        vec3 rim=(sky+skyAmbient(N))*vec3(.68,.84,.75);
        result=mix(background*vec3(.85,.98,.94),rim,.09+.27*grain+.24*pow(1.-cosine,4.));
    }
    color=vec4(result,1);
}
