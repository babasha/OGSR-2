#version 460
#ifdef RT_REFLECTIONS
#extension GL_EXT_ray_query : require
#ifndef RT_SCALAR
#extension GL_KHR_shader_subgroup_quad : require
#extension GL_KHR_shader_subgroup_ballot : require
#endif
#extension GL_EXT_nonuniform_qualifier : require
#endif
#extension GL_GOOGLE_include_directive : require
// Rain water on the ground, drawn over the scene at render resolution. It is a part of the
// scene: the air lies over it, and a temporal upscaler resolves its edges with the rest.
// One model of water for both variants. RT_REFLECTIONS mirrors the world by rays and knows the
// material of the ground, without it the mirror is a march in the depth over average soil.
#include "wet_common.glsl"   // vNoise/puddlesMaskProc/rippleLayer/rainRipples

layout(set = 0, binding = 3) uniform sampler2D uDepth;
layout(set = 0, binding = 6) uniform sampler2D uResolved;   // the scene without water and air
#include "light_ubo.glsl"
#ifdef RT_REFLECTIONS
#include "rt_reflections.glsl"
#else
#include "reflection_screen.glsl"   // windSlope, reflectedScreen
#endif

layout(push_constant) uniform PC { vec4 p[8]; } pc;   // the block of tonemap.frag: p0.z = middle grey, p5.x = exposure

layout(location = 0) out vec4 outColor;
// Guides of Ray Reconstruction, blended over the ones of the ground (vk_pass_tonemap.cpp).
// Alpha is the share of the pixel that is water; its roughness is a blend constant.
layout(location = 1) out vec4 outRRNormalRough;
layout(location = 2) out vec4 outRRDiffAlbedo;
layout(location = 3) out vec4 outRRSpecAlbedo;

// Water depth (metres) from the flow sim, sampled at the column via rain_vp.
float waterDepthAt(vec3 wp)
{
    vec3 n = (L.rain_vp * vec4(wp, 1.0)).xyz;
    vec2 uvr = n.xy * 0.5 + 0.5; uvr.y = 1.0 - uvr.y;
    if (uvr.x < 0.0 || uvr.x > 1.0 || uvr.y < 0.0 || uvr.y > 1.0) return 0.0;
    // Blurred (5-tap) — spreads the sim's crease/seam line-pooling into smooth
    // area puddles instead of thin lines along mesh folds.
    vec2 px = 5.0 / vec2(textureSize(uWater, 0));
    return textureLod(uWater, uvr, 0.0).r * 0.4
         + (textureLod(uWater, uvr + vec2(px.x, 0.0), 0.0).r
          + textureLod(uWater, uvr - vec2(px.x, 0.0), 0.0).r
          + textureLod(uWater, uvr + vec2(0.0, px.y), 0.0).r
          + textureLod(uWater, uvr - vec2(0.0, px.y), 0.0).r) * 0.15;
}

// Binary rain-map visibility (single tap — only gates the puddle mirror).
float rainVisB(vec3 wp);
float rainVis(vec3 wp) { return rainVisB(wp); }
#include "surface_field.glsl"
// How far a point stands above the topmost surface in the rain map, in metres. 0 off the map.
float SF_LiftAt(vec3 wp)
{
    vec2 uv;
    if (!SF_MapUV(wp, uv)) return 0.0;
    return (textureLod(uRainMap, uv, 0.0).r - (L.rain_vp * vec4(wp, 1.0)).z) * SF_ZRANGE;
}
float rainVisB(vec3 wp)
{
    vec3 n = (L.rain_vp * vec4(wp, 1.0)).xyz;
    vec2 uvr = n.xy * 0.5 + 0.5;
    uvr.y = 1.0 - uvr.y;
    if (uvr.x < 0.0 || uvr.x > 1.0 || uvr.y < 0.0 || uvr.y > 1.0 || n.z <= 0.0 || n.z >= 1.0)
        return 1.0;
    return (n.z - 0.0015 <= textureLod(uRainMap, uvr, 0.0).r) ? 1.0 : 0.0;
}

void main()
{
    vec2  uv    = gl_FragCoord.xy / vec2(textureSize(uResolved, 0));
    float wet   = L.rain_params.y;
    bool  simOn = L.pom_params6.x > 0.5;
    // The constants below are tuned on the exposed picture. The meter has not run yet,
    // the average comes from the adaptation.
    float exposure = pc.p[5].x;
    float avgLum   = pc.p[0].z / exposure;
    vec3  c        = texelFetch(uResolved, ivec2(gl_FragCoord.xy), 0).rgb * exposure;
    outRRNormalRough = outRRDiffAlbedo = outRRSpecAlbedo = vec4(0.0);

    // ---- Water: volumetric depth (murk + refraction) + SSR surface mirror ----
    // The flow sim gives a per-column water DEPTH. The deeper the water the more
    // it absorbs/scatters (Beer-Lambert) → a murky bottom that reads as DEEP
    // ("knee-deep, can't see the floor"), the bottom refracted by the surface
    // ripples; the mirror lies on top by Fresnel. Without the sim the depth
    // comes from the soak, the noise and the real hollows of the ground.
    float zndc = textureLod(uDepth, uv, 0.0).r;
    if (zndc < 0.9999) {
        // Depth → world via the frustum-ray basis (SSAO scheme, verified).
        float zview = clamp(L.cam_rightT.w / (zndc - L.cam_dir.w), 0.0, 10000.0);
        vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - 2.0 * uv.y);
        vec3 ray = L.cam_dir.xyz + L.cam_rightT.xyz * ndc.x + L.cam_topT.xyz * ndc.y;
        vec3 wp  = L.eye_pos.xyz + ray * zview;

        vec3 Ng = normalize(cross(dFdx(wp), dFdy(wp)));
        // Floor puddles are BELOW the camera (we look DOWN at them). The
        // derivative normal's sign is ambiguous (don't flip it up — that put
        // water on ceilings), so gate by the VIEW ray: only surfaces we look
        // down at get water; ceilings (we look up) never do.
        float viewDownY = normalize(wp - L.eye_pos.xyz).y;   // < 0 = looking down
        float upface = smoothstep(0.72, 0.85, abs(Ng.y)) * step(viewDownY, 0.0);
#ifndef RT_REFLECTIONS
        // No ray to look for ground under a leaf. The rain map has no bushes in dry weather,
        // so a leaf stands above it. The relief of the ground stays within the margin.
        upface *= 1.0 - smoothstep(0.3, 0.5, SF_LiftAt(wp));
#endif

        // Retained rainwater follows the engine's soak/dry accumulator.
        // The flow simulation, when enabled, owns the actual water depth.
        if (upface > 0.001 && zview < 38.0 && rainVisB(wp) > 0.0) {
            vec3 V = normalize(L.eye_pos.xyz-wp);
            float basin = SF_Concavity(wp) * clamp(L.puddle_geo.x,0.0,1.0);
            float soak = clamp(wet,0.0,1.0);
            float wd = simOn ? waterDepthAt(wp) : 0.0;
            // Short vertical lookup associates the resolved pixel with the
            // renderer's material table without storing IDs in HDR alpha.
            float mat = 0.0;
            vec4 substrate = vec4(0.40,0.24,0.045,1.0);
#ifdef RT_REFLECTIONS
            if (zview<28.0 && (soak>0.03 || wd>0.001))
                mat=groundType(wp,substrate);
#endif
            // x pore absorption, y roughness, z wet sheen.
            float nearMaterial=1.0-smoothstep(20.0,28.0,zview);
            vec3 response = mix(vec3(0.40,0.24,0.045),substrate.xyz,nearMaterial);
            if (mat==1.0) response=vec3(0.72,0.38,0.022); // soil
            if (mat==2.0) response=vec3(0.22,0.19,0.060); // asphalt
            if (mat==3.0) response=vec3(0.50,0.27,0.040); // concrete
            if (mat==4.0) response=vec3(0.04,0.10,0.085); // metal
            if (mat==5.0) response=vec3(0.83,0.45,0.012); // vegetation
            if (mat>0.0) response=mix(vec3(0.40,0.24,0.045),response,nearMaterial);
            float fill=mix(1.0,mat==5.0 ? 0.0 : substrate.w,nearMaterial);
            float retained = pow(soak, mix(1.0+response.x,0.55,basin));
            // Simulation already supplies the depth. Sloped and dry
            // fragments still get the wet film but need no hollow noise.
            if (!simOn && L.pom_params7.x>=0.5 && abs(Ng.y)>0.84 && fill>0.0 && retained>0.0) {
                float mask = puddlesMaskProc(wp.xz,clamp(mix(soak,sqrt(soak),basin)*L.pom_params7.y*1.5,0.0,1.0),L.pom_params7.w);
                float slope = smoothstep(0.84,0.985,abs(Ng.y));
                // Isolated spikes in the rain depth map are not puddles. Require
                // some neighbourhood coverage even in a wheel rut.
                float catchment = smoothstep(0.30,0.74,vNoise(wp.xz*0.63+vec2(13.4,7.8)));
                float hollow = max(mask, basin*catchment*clamp(L.pom_params7.y*1.5,0.0,1.0));
                float height = retained*hollow*fill - (0.12+0.19*response.x)*(1.0-0.7*basin);
                // Compare opposite banks at rut scale. Reject a crest when
                // both sides drain downhill, not just a road on a gradient.
                if (height>0.002/0.038) {
                    vec3 x=vec3(0.78,0,0), z=vec3(0,0,0.78);
                    float center=SF_HeightAt(wp);
                    vec2 plus=vec2(SF_HeightAt(wp+x),SF_HeightAt(wp+z));
                    vec2 minus=vec2(SF_HeightAt(wp-x),SF_HeightAt(wp-z));
                    vec2 crown=center-max(plus,minus);
                    float ridge=smoothstep(0.012,0.065,max(crown.x,crown.y));
                    // Smooth drainage over several terrain triangles, so
                    // standing water cannot end on a triangle diagonal.
                    // Take the steepest way down, not the difference of the two
                    // banks: that one is zero on a crest, where nothing stands. A pool
                    // is under 4 cm deep and cannot hold beside a drop of 9.
                    vec2 lower=min(plus,minus);
                    float grade=max(center-min(lower.x,lower.y),0.0)/0.78;
                    slope=(1.0-smoothstep(0.02,0.12,grade))*smoothstep(0.78,0.92,abs(Ng.y));
#ifndef RT_REFLECTIONS
                    // A pit walled in on both axes is the inside of a bush, not ground.
                    vec2 higher=max(plus,minus);
                    slope*=1.0-smoothstep(0.25,0.45,min(higher.x,higher.y)-center);
#endif
                    float breakup=vNoise(wp.xz*3.1+vec2(7.2,2.7));
                    height=max(0.0,height-0.18*breakup)*(1.0-ridge);
                }
                wd = 0.038*max(height,0.0)*slope;
            }
            float pool = smoothstep(0.002,0.016,wd);
            float edge = upface*(1.0-smoothstep(30.0,38.0,zview));
            float film = retained*edge*(1.0-pool);
            float grazing = 1.0-clamp(V.y,0.0,1.0);
            // Damp material has diffuse darkening and a broad sky sheen only.
            c *= 1.0-film*response.x*mix(0.105,0.035,mat<0.0 ? nearMaterial : 0.0);
            c += L.hemi_color.rgb*exposure*response.z*film*grazing*grazing;
            if (pool>0.001) {
                float nearFade=1.0-smoothstep(7.0,19.0,zview);
                float rain=clamp(L.rain_params.x,0.0,1.0);
                vec2 waves=windSlope(wp.xz,L.sky_params.w,zview);
                if (rain>0.005 && nearFade>0.0) {
                    waves += rainRipples(wp.xz,L.sky_params.w)*0.10*rain*nearFade;
                    waves += rippleLayer(wp.xz*2.7+3.4,L.sky_params.w*1.9)*0.045*rain*nearFade;
                }
                // A grazing pixel spans several centimetres along the ground.
                // Fade subpixel waves before they turn into unstable ray hits.
                float footprint = 2.0 * length(L.cam_topT.xyz) * zview /
                    (float(textureSize(uDepth, 0).y) * max(V.y, 0.04));
                waves *= 1.0 - 0.85 * smoothstep(0.025, 0.13, footprint);
                waves *= pool;
                vec3 Nw=normalize(vec3(waves.x,1.0,waves.y));
                vec3 R=reflect(-V,Nw);
                float path=min(wd/max(V.y,0.08),5.0);
                float extinction=simOn ? max(L.pom_params6.y,0.01) : 0.9+response.x*2.0;
                float murk=1.0-exp(-path*extinction);
                vec3 tint=mix(vec3(0.055,0.085,0.083),vec3(0.12,0.083,0.045),response.x);
                vec3 body=tint*(0.25+0.75*avgLum*exposure);
                vec2 offset=waves*min(path,0.5)*(simOn ? L.pom_params6.z : 0.055);
                vec3 bed=textureLod(uResolved,clamp(uv+offset,vec2(0),vec2(1)),0.0).rgb*exposure;
                c=mix(c,mix(mix(c,bed,0.45),body,murk),pool*edge);
                float rough=mix(response.y,0.075,smoothstep(0.01,0.075,wd))+rain*0.06;
                float fres=0.02+0.98*pow(1.0-clamp(dot(V,Nw),0.0,1.0),5.0);
                float k=clamp(edge*pool*fres*(0.78-rough*0.42)*L.rain_params.w,0.0,0.85);
                float blend=k*smoothstep(0.012,0.035,k)*(1.0-0.28*response.x);
                outRRNormalRough = vec4(Nw, pool*edge);
                outRRDiffAlbedo  = vec4(tint, murk*pool*edge);
                outRRSpecAlbedo  = vec4(vec3(blend), pool*edge);
                if (blend>0.0 && R.y>0.005) {
                    vec3 lamps=vec3(0.0);
#ifdef RT_REFLECTIONS
                    vec4 scene=reflectedScene(wp+vec3(0,wd,0),R,rough,uDepth,uResolved,true,blend,lamps);
#else
                    float hitDist;
                    vec4 scene=reflectedScreen(uDepth,uResolved,wp+vec3(0,wd,0),R,60.0,rough,hitDist);
#endif
                    float mip=2.0+rough*5.0;
                    vec3 sky=mix(textureLod(uSky0,R,mip).rgb,textureLod(uSky1,R,mip).rgb,
                                 clamp(L.sky_params.x,0.0,1.0));
                    sky=mix(L.fog_color.rgb,sky,0.55+0.4*smoothstep(0.0,0.6,R.y));
                    vec3 reflected=mix(sky,scene.rgb,scene.a);
#if defined(RT_REFLECTIONS) && !defined(RT_SCALAR)
                    // Prefilter the reflected lobe only. Keep the bed, shoreline
                    // opacity and direct lamp highlights at the original pixel.
                    // Ballot before reading divergent lanes at pool silhouettes.
                    if (reflectionTier() >= 3) {
                        uvec4 activeLanes = subgroupBallot(true);
                        uint base = gl_SubgroupInvocationID & ~3u;
                        vec3 sum = vec3(0.0);
                        float total = 0.0;
                        vec4 sampleValue = vec4(reflected, zview);
                        for (uint i=0u; i<4u; ++i) {
                            vec4 tap = quadSample(sampleValue,i);
                            if (!subgroupBallotBitExtract(activeLanes,base+i)) continue;
                            float weight = 1.0-smoothstep(0.035,0.15,abs(tap.a-zview));
                            sum += tap.rgb * weight;
                            total += weight;
                        }
                        float blur = smoothstep(0.06,0.25,rough);
                        reflected = mix(reflected,sum/max(total,1.0),0.82*blur);
                    }
#endif
                    c=mix(c,(reflected+lamps)*exposure,blend);
                }
            }
        }
    }

    // Keep non-finite highlights out of the upscaler's history.
    c /= exposure;
    outColor = vec4(mix(clamp(c, vec3(0.0), vec3(64512.0)), vec3(0.0), isnan(c)), 1.0);
}
