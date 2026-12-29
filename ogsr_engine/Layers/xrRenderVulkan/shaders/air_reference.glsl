// Offline single scattering in the air (r_gi_patch 11), next to the froxel volume the
// frame composites. Same medium (vol_medium.glsl); every light is traced: the sun and
// one lamp by a shadow ray from the sample, everything else by a path that leaves the
// sample along the phase function.
//
// UNITS. A surface here shines albedo * light * NdL with no 1/PI, so a sun or lamp
// colour is irradiance / PI. Air scatters irradiance * phase, hence the PI below. A
// path returns radiance and needs none.
#define VOL_SET 2
#include "vol_params.glsl"
layout(set=2,binding=1) uniform sampler2D uRainMap;
layout(set=2,binding=2) uniform sampler2D uTerrainH;
layout(set=2,binding=3) uniform sampler2D uCanopy;
layout(set=2,binding=4) uniform sampler3D uAirVolume;
#include "vol_integral.glsl"
#include "vol_medium.glsl"

// A direction to look for light in, drawn from the phase function around the view ray.
vec3 airDirection(vec3 v, float g, inout uint state)
{
    float u = referenceRandom(state);
    float c = 1.0-2.0*u;
    if (abs(g) > 1e-3) {
        float k = (1.0-g*g)/(1.0-g+2.0*g*u);
        c = clamp((1.0+g*g-k*k)/(2.0*g),-1.0,1.0);
    }
    float phi = 2.0*PI*referenceRandom(state);
    vec3 t = normalize(cross(abs(v.y)<0.95 ? vec3(0,1,0) : vec3(1,0,0),v));
    return normalize(sqrt(max(0.0,1.0-c*c))*(cos(phi)*t+sin(phi)*cross(v,t))+c*v);
}

vec4 airVolume(vec2 uv, float z)
{
    vec2 c = volIntegralCoord(z,V.zParams.x,V.zParams.z,float(textureSize(uAirVolume,0).z));
    return mix(vec4(0,0,0,1),textureLod(uAirVolume,vec3(uv,c.x),0.0),c.y);
}

void measureAir(uint id, uint start, vec2 uv)
{
    vec4 seen = texture(uDepth,uv).r < 0.9999 ? fetchPos(uv) : vec4(0,0,0,1e9);
    float far = min(seen.w,V.zParams.y), near = V.zParams.x;
    if (start == 0u) {
        pixels[id].origin = vec4(0,0,0,seen.w);   // x = lit by the sun, y = all scattering
        pixels[id].normal = vec4(0,0,0,far);
        pixels[id].lampSum = pixels[id].direct = pixels[id].plain = vec4(0);
    }
    vec4 shown = airVolume(uv,far);
    pixels[id].gather = start == 0u ? shown : mix(pixels[id].gather,shown,8.0/float(start+8u));
    if (far <= near) return;

    vec2 ndc = vec2(uv.x*2.0-1.0,1.0-2.0*uv.y);
    vec3 ray = V.camDir.xyz+V.camRightT.xyz*ndc.x+V.camTopT.xyz*ndc.y;
    vec3 v = normalize(ray);
    vec3 toSun = normalize(-V.sun_dir.xyz);
    float span = log(far/near), gB = V.fog4.y, wB = clamp(V.fog4.z,0.0,1.0);
    vec3 even = vec3(0), odd = vec3(0);
    for (uint i=0u; i<8u; ++i) {
        uint state = wrcMix(id ^ wrcMix(start+i+1u));
        float z = near*exp(span*(float(i)+referenceRandom(state))*0.125);
        vec3 p = V.camPos.xyz+ray*z;
        float ground, hGround, dust, mist;
        airDensity(p,ground,hGround,dust,mist);
        float wisp = V.fog3.x*airNoise(p);
        dust *= wisp; mist *= wisp;
        float scale = airVolume(uv,z).a*z*span*length(ray);   // transmittance / pdf
        if (dust+mist <= 0.0) continue;
        #define AIR_PHASE(c) (dust*dualLobe(c,V.fog.w,gB,wB)+mist*dualLobe(c,V.fog5.z,gB,wB))

        float lit = rtOccluded(p,toSun,0.001,ddgi.sunDir.w) ? 0.0 : canopyOcclusion(p,hGround,toSun);
        vec3 sun = ddgi.sunColor.rgb*(PI*AIR_PHASE(dot(v,toSun))*lit);
        pixels[id].origin.xy += vec2(lit,1.0)*(dust+mist)*scale*0.125;

        // One lamp out of all, by what it would give unshadowed.
        vec3 lamp = vec3(0), lampDir = vec3(0);
        float total = 0.0, lampLen = 0.0;
        for (int j=0; j<ddgi.casc.z; ++j) {
            if (V.shadowSlot[j>>2][j&3] < -1) continue;   // a torch does not light the air
            vec4 lpos = rtLight[3*j], lcol = rtLight[3*j+1], ldir = rtLight[3*j+2];
            vec3 ld; float dist, ndl;
            float att = dynLightAtten(lpos,lcol,ldir,p,vec3(0),ld,dist,ndl);
            if (att <= 0.0) continue;
            vec3 light = lcol.rgb*(PI*att*AIR_PHASE(dot(v,ld)));
            float w = dot(light,vec3(0.2126,0.7152,0.0722));
            total += w;
            if (w > 0.0 && referenceRandom(state)*total < w) {
                lamp = light/w; lampDir = ld; lampLen = lampShadowLength(dist,lcol,ldir);
            }
        }
        lamp *= total;
        if (total > 0.0 && lampLen > 0.002 && rtOccluded(p,lampDir,0.001,lampLen)) lamp = vec3(0);

        float g = referenceRandom(state)*(dust+mist) < dust ? V.fog.w : V.fog5.z;
        if (referenceRandom(state) < wB) g = gB;
        vec3 around = (dust+mist)*daylightPath(p,airDirection(v,g,state),0.001,state,true);

        sun *= scale; lamp *= scale; around *= scale;
        pixels[id].direct += vec4(sun,1);
        pixels[id].lampSum += vec4(lamp,1);
        pixels[id].plain += vec4(around,1);
        if (((start>>3u)&1u)==0u) even += sun+lamp+around; else odd += sun+lamp+around;
    }
    // Halves by dispatch, so they are independent.
    if (((start>>3u)&1u)==0u) pixels[id].evenSum += vec4(even,8);
    else pixels[id].oddSum += vec4(odd,8);
}
