// Flow follows the weather vector. Keep centimetre waves out of the far field.
vec2 windSlope(vec2 xz, float t, float dist)
{
    vec2 wind = L.counts.yz;
    vec2 p = vec2(dot(wind, xz), dot(vec2(-wind.y, wind.x), xz));
    float speed = clamp(L.counts.w, 0.0, 1.0);
    float phase = t * (1.5 + 4.0 * speed);
    vec2 waves = sin(vec2(25.0*p.x + 7.0*p.y, 14.0*p.x - 31.0*p.y) - phase*vec2(1,1.47));
    return (wind*waves.x + vec2(-wind.y, wind.x)*waves.y*0.55)
        * (0.002 + 0.009*speed) * (1.0-smoothstep(5.0, 20.0, dist));
}

// Screen depth contains animated geometry missing from the static acceleration
// structure. Reject crossings behind the first RT hit and refine thin silhouettes.
vec3 reflectedColor(sampler2D colorMap, vec2 uv, float rough, float dist)
{
    vec2 r = (0.6+rough*min(dist,8.0)*2.5)/vec2(textureSize(colorMap,0));
    vec3 col = textureLod(colorMap,uv,0.0).rgb * 0.4;
    return col + 0.15 * (textureLod(colorMap,uv+r,0.0).rgb + textureLod(colorMap,uv-r,0.0).rgb
        + textureLod(colorMap,uv+vec2(r.x,-r.y),0.0).rgb + textureLod(colorMap,uv+vec2(-r.x,r.y),0.0).rgb);
}

// A ray that goes in at a doorway ends up behind the lintel, far behind it. That is no
// miss: whatever it meets there, it is not the sky. Unless it comes out again, as behind
// a post, it takes what is seen at the edge where it went in.
vec4 reflectedScreen(sampler2D depthMap, sampler2D colorMap, vec3 o, vec3 d,
                     float limit, float rough, out float hitDist)
{
    hitDist=limit;
    float prev = 0.10;
    float t = 0.24;
    vec4 veil = vec4(0);   // where the ray went out of sight, w = 0 while it is seen
    for (int i=0; i<19; ++i) {
        t = min(t, limit);
        vec4 clip = L.scene_vp * vec4(o + t*d, 1);
        if (clip.w <= 0.0) break;
        vec3 ndc = clip.xyz / clip.w;
        vec2 uv = ndc.xy * vec2(0.5,-0.5) + 0.5;
        if (any(greaterThan(abs(uv-0.5),vec2(0.499))) || ndc.z >= 1.0) break;
        float z = textureLod(depthMap,uv,0.0).r;
        if (ndc.z > z + 0.00001) {
            if (veil.w > 0.0) { if (t >= limit) break; prev=t; t=t*1.25+0.11; continue; }
            float lo=prev, hi=t;
            vec2 seen=uv;
            for (int j=0; j<4; ++j) {
                float mid = (lo+hi)*0.5;
                vec4 q = L.scene_vp * vec4(o+mid*d,1);
                vec2 p = q.xy/q.w * vec2(0.5,-0.5)+0.5;
                float sampleZ = textureLod(depthMap,p,0.0).r;
                if (q.z/q.w > sampleZ) {
                    hi=mid; uv=p; z=sampleZ; ndc.z=q.z/q.w;
                } else { lo=mid; seen=p; }
            }
            float delta = L.cam_rightT.w/(ndc.z-L.cam_dir.w) - L.cam_rightT.w/(z-L.cam_dir.w);
            float edge = 0.5-max(abs(uv.x-0.5),abs(uv.y-0.5));
            float a = smoothstep(0.005,0.065,edge) * (1.0-smoothstep(0.08,0.32+0.025*hi,delta));
            if (hi < 0.19) break;
#ifndef RT_REFLECTIONS
            if (a < 1.0 && delta > 0.08) {
                float border = 0.5-max(abs(seen.x-0.5),abs(seen.y-0.5));
                if (lo <= prev) {   // no step of the search was in front: the last one of the march was
                    vec4 q = L.scene_vp * vec4(o+prev*d,1);
                    seen = q.xy/q.w * vec2(0.5,-0.5)+0.5;
                    border = 0.5-max(abs(seen.x-0.5),abs(seen.y-0.5));
                }
                vec3 there = reflectedColor(colorMap,seen,rough,hi);
                if (a > 0.0) return vec4(mix(there,reflectedColor(colorMap,uv,rough,hi),a),smoothstep(0.005,0.065,min(edge,border)));
                veil = vec4(there, max(smoothstep(0.005,0.065,border),1e-4));
                hitDist = hi;
                if (t >= limit) break;
                prev=t; t=t*1.25+0.11;
                continue;
            }
#endif
            if (a <= 0.0) break;
            hitDist=hi;
            return vec4(reflectedColor(colorMap,uv,rough,hi),a);
        }
        if (veil.w > 0.0) { veil = vec4(0); hitDist = limit; }   // out in the open again
        if (t >= limit) break;
        prev=t; t=t*1.25+0.11;
    }
    return veil;
}
