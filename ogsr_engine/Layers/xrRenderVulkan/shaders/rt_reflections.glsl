#include "light_atten.glsl"
// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

#define RT_SET 2
#define RT_B_TLAS 0
#define RT_B_VERTS 1
#define RT_B_MATS 2
#define RT_B_ALBEDO 3
#define RT_TEX_SET 3
#include "rt_shade.glsl"

// Metadata in the spare channels of textured RTWorld entries only.
vec2 wetTags(RTHit h)
{
    if (!h.hit) return vec2(0);
    uint slot = rtAttributes(h.prim).x;
    vec4 tab = rtAlbedoTab[min(slot, uint(rtAlbedoTab.length()-1))];
    return tab.w >= 0.0 && tab.y >= 0.0 ? tab.yz : vec2(0);
}

#include "terrain_wet_material.glsl"
// Only query opaque ground. Negative material tags reference the terrain
// mask and four heights, other slots retain the mesh classification.
float groundType(vec3 wp, out vec4 material)
{
    material = vec4(0.40,0.24,0.045,1.0);
    rayQueryEXT q;
    rayQueryInitializeEXT(q,rtTLAS,gl_RayFlagsOpaqueEXT,0x01u,
        wp+vec3(0,0.12,0),0.01,vec3(0,-1,0),0.27);
    while (rayQueryProceedEXT(q)) {}
    if (rayQueryGetIntersectionTypeEXT(q,true)==gl_RayQueryCommittedIntersectionNoneEXT) {
        // A leaf or moving object can have an upward depth normal but no
        // solid ground at that height. Do not pool rain on its silhouette.
        material.w = 0.0;
        return 0.0;
    }
    uint tri=rtHitKey(uint(rayQueryGetIntersectionInstanceCustomIndexEXT(q,true)),
             uint(rayQueryGetIntersectionPrimitiveIndexEXT(q,true)));
    uint slot=rtAttributes(tri).x;
    vec4 tab=rtAlbedoTab[min(slot,uint(rtAlbedoTab.length()-1))];
    if (tab.w<0.0) return 0.0;
    if (tab.y>=0.0) return tab.y;
    int first=int(-tab.y)-1;
    if (first<0 || first+4>=RT_TEX_COUNT) return 0.0;
    vec2 uv=rtUVAt(tri,rayQueryGetIntersectionBarycentricsEXT(q,true));
    vec2 maskUV=terrainMaskUV(uv,wp);
    vec4 weights=textureLod(rtDiffuse[nonuniformEXT(first)],maskUV,0.0);
    float total=dot(weights,vec4(1.0));
    weights=total>0.0001 ? weights/total : vec4(1.0,0.0,0.0,0.0);
    float dist=distance(wp,L.eye_pos.xyz);
    vec4 heights=vec4(0.5);
    if (dist<18.0) {
        // No implicit derivatives inside divergent ray queries. Approximate
        // the footprint in detail space from distance and the grazing angle.
        float slope=max(abs(L.eye_pos.y-wp.y)/max(dist,0.01),0.15);
        float lod=clamp(log2(max(dist*0.8/sqrt(slope),1.0)),0.0,6.0);
        for(int i=0;i<4;++i) {
            if(weights[i]>0.0001)
                heights[i]=clamp(textureLod(rtDiffuse[nonuniformEXT(first+1+i)],
                    uv*tab.z,lod).r+L.ch_off[i],0.0,1.0);
        }
        if (L.zoff_params.y>0.005) {
            vec4 wh=weights+heights;
            float peak=max(max(wh.x,wh.y),max(wh.z,wh.w));
            vec4 b=max(wh-(peak-L.zoff_params.y),0.0)*step(vec4(0.0001),weights);
            float sum=dot(b,vec4(1));
            if(sum>1e-5) weights=mix(b/sum,weights,smoothstep(12.0,18.0,dist));
        }
    }
    material=terrainWetMaterial(weights,dot(weights,heights),dist);
    return -1.0;
}

#include "reflection_screen.glsl"

// Finite highlights of point and spot lights. Check the real path to each
// source only when the reflected lobe overlaps it.
vec3 reflectedLamps(vec3 o, vec3 d, float rough)
{
    vec3 sum = vec3(0);
    for (int i=0; i<min(int(L.counts.x),16); ++i) {
        DynLight l = L.lights[i];
        vec3 v = l.pos.xyz-o;
        float s = length(v);
        if (v.y < 0.0 || s >= l.pos.w || s < 0.12) continue;
        vec3 toLight = v/s;
        float width = 0.012 + rough*0.13 + min(0.12,0.08/s);
        float x = max(0.0,1.0-dot(d,toLight))/(width*width);
        if (x > 5.0) continue;
        vec3 ld; float dist, ndl;
        float att = dynLightAtten(l.pos, l.color, l.dir, o, vec3(0), ld, dist, ndl);
        if (att <= 0.0 || rtOccluded(o,toLight,0.025,s-0.08)) continue;
        sum += l.color.rgb * (att*exp(-x)*3.0/(1.0+rough*6.0));
    }
    return sum;
}

vec3 wetRadiance(RTHit h, vec3 sun)
{
    vec3 sky=L.ambient.rgb+L.hemi_color.rgb*(0.5+0.5*h.nrm.y);
    return rtShadeHitSky(h,sun,L.sun_color.rgb,sky,24.0) + h.albedo*wetTags(h).y*1.6;
}

// Old executables leave the reserved lane at zero. Preserve high quality.
int reflectionTier() { return L.shorefoam.w < 1.0 ? 3 : int(L.shorefoam.w); }

vec4 traceReflection(vec3 origin, vec3 dir, float rough, sampler2D depthMap,
                    sampler2D colorMap, bool screen, float contribution, out vec3 lamps)
{
    lamps = vec3(0);
    float dist = distance(origin,L.eye_pos.xyz);
    int tier = reflectionTier();
    float range = tier == 1 ? 22.0 : tier == 2 ? 30.0 : tier == 3 ? 38.0 : 54.0;
    float fade = 1.0-smoothstep(0.64*range,range,dist);
    if (fade<=0.0 || dir.y<=0.005) return vec4(0);
    float reach = min(range*0.84,range+10.0-dist);
    vec3 o = origin+vec3(0,0.035,0);
    vec3 sun = -L.sun_dir.xyz/max(length(L.sun_dir.xyz),1e-5);
    RTHit h = rtTraceClosest(o,dir,0.06,reach);
    float stop = h.hit ? h.dist : reach;
    if (tier>=3) lamps = reflectedLamps(o,dir,rough)*fade;
    // Economical tiers use the lit framebuffer for nearby detail and one
    // primary ray for off-screen geometry. No secondary sun or lamp queries.
    if (tier<=2) {
        vec4 detail = vec4(0);
        float travel;
        if (screen && tier==2 && stop>0.24)
            detail = reflectedScreen(depthMap,colorMap,o,dir,min(stop,6.0),rough,travel);
        if (!h.hit) return vec4(detail.rgb,detail.a*fade);
        vec3 sky = L.ambient.rgb + L.hemi_color.rgb*(0.5+0.5*h.nrm.y);
        vec3 lit = h.albedo*(sky + 0.22*L.sun_color.rgb*max(0.0,dot(h.nrm,sun)) + wetTags(h).y*1.6);
        float confidence = 1.0-smoothstep(0.75*reach,reach,h.dist);
        return vec4(mix(lit,detail.rgb,detail.a),max(confidence,detail.a)*fade);
    }
    vec4 ss = vec4(0);
    float hitDist=stop;
    if (screen && stop>0.24)
        ss = reflectedScreen(depthMap,colorMap,o,dir,min(stop+0.06,reach),rough,hitDist);
    // A nearer raster surface may be a moving actor. At matched depth retain
    // some RT shading, while carrying through the lit scene and emissive windows.
    float front = smoothstep(0.07,0.30,stop-hitDist);
    float bright = smoothstep(0.7,1.8,max(ss.r,max(ss.g,ss.b)));
    float mixSS = ss.a * (h.hit ? mix(0.52,1.0,max(front,bright)) : 1.0);
    if (mixSS>0.995) return vec4(ss.rgb,fade);
    vec3 rgb = vec3(0);
    float weight = 0.0;
    vec3 axis = normalize(cross(dir,abs(dir.y)<0.98 ? vec3(0,1,0) : vec3(1,0,0)));
    // Keep the primary ray and all lamp highlights. Spend extra cone
    // samples only where the result survives Fresnel, SSR and distance fade.
    float visible = contribution * fade * (1.0-mixSS);
    int rays = rough>0.10 && dist<16.0 && mixSS<0.5 && (tier==4 || visible>0.05) ? 3 : 1;
    if (tier==4 && dist<24.0 && rough>0.045 && mixSS<0.75) rays=5;
    for (int i=0;i<rays;++i) {
        RTHit tap = h;
        if (i>0) {
            vec3 tangent = i<3 ? axis : cross(dir,axis);
            vec3 side = normalize(dir+tangent*(((i&1)==1?1.0:-1.0)*rough*0.055));
            if (side.y <= 0.005) continue;
            tap = rtTraceClosest(o,side,0.06,reach);
        }
        if (!tap.hit) continue;
        float w = (rays==1 ? 1.0 : (i==0 ? 0.5 : 0.5/float(rays-1)))*(1.0-smoothstep(reach*0.75,reach,tap.dist));
        rgb += w*wetRadiance(tap,sun);
        weight += w;
    }
    rgb = mix(rgb,ss.rgb,mixSS);
    weight = mix(weight,1.0,mixSS);
    return vec4(rgb/max(weight,1e-5),weight*fade);
}

#ifndef RT_SCALAR
// Broadcast with constant IDs for devices without dynamic quad selection.
// All four operations must execute before the per-lane selection.
vec4 quadSample(vec4 value, uint src)
{
    vec4 a = subgroupQuadBroadcast(value,0u);
    vec4 b = subgroupQuadBroadcast(value,1u);
    vec4 c = subgroupQuadBroadcast(value,2u);
    vec4 d = subgroupQuadBroadcast(value,3u);
    return src==0u ? a : src==1u ? b : src==2u ? c : d;
}
#endif

// Low traces one lane per 2x2 quad, medium one per row. Never broadcast
// from a discarded lane or across unrelated surfaces at a silhouette.
vec4 reflectedScene(vec3 origin, vec3 dir, float rough, sampler2D depthMap,
                    sampler2D colorMap, bool screen, float contribution, out vec3 lamps)
{
#ifndef RT_SCALAR
    int tier = reflectionTier();
    if (tier <= 2) {
        uint lane = gl_SubgroupInvocationID & 3u;
        uint phase = 0u;
#ifdef WATER_RT_SURFACE
        phase = uint(fract(L.shorefoam.w)*4.0);
#endif
        uint src = tier==1 ? phase : (lane & 2u) | ((phase ^ (lane>>1u)) & 1u);
        uvec4 activeLanes = subgroupBallot(true);
        bool valid = subgroupBallotBitExtract(activeLanes, (gl_SubgroupInvocationID & ~3u) + src);
        vec3 pos = quadSample(vec4(origin,0),src).xyz;
        vec3 ray = quadSample(vec4(dir,0),src).xyz;
        bool reuse = valid && distance(pos,origin)<0.32 && dot(ray,dir)>0.996 && ray.y>0.005 && dir.y>0.005;
        vec4 result = vec4(0);
        vec3 light = vec3(0);
        if (lane==src || !reuse)
            result = traceReflection(origin,dir,rough,depthMap,colorMap,screen,contribution,light);
        vec4 sharedResult = quadSample(result,src);
        vec3 sharedLight = quadSample(vec4(light,0),src).rgb;
        lamps = reuse ? sharedLight : light;
        return reuse ? sharedResult : result;
    }
#endif
    return traceReflection(origin,dir,rough,depthMap,colorMap,screen,contribution,lamps);
}
