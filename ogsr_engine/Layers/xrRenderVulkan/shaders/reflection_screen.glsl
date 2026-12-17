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
vec4 reflectedScreen(sampler2D depthMap, sampler2D colorMap, vec3 o, vec3 d,
                     float limit, float rough, out float hitDist)
{
    hitDist=limit;
    float prev = 0.10;
    float t = 0.24;
    for (int i=0; i<19; ++i) {
        t = min(t, limit);
        vec4 clip = L.scene_vp * vec4(o + t*d, 1);
        if (clip.w <= 0.0) break;
        vec3 ndc = clip.xyz / clip.w;
        vec2 uv = ndc.xy * vec2(0.5,-0.5) + 0.5;
        if (any(greaterThan(abs(uv-0.5),vec2(0.499))) || ndc.z >= 1.0) break;
        float z = textureLod(depthMap,uv,0.0).r;
        if (ndc.z > z + 0.00001) {
            float lo=prev, hi=t;
            for (int j=0; j<4; ++j) {
                float mid = (lo+hi)*0.5;
                vec4 q = L.scene_vp * vec4(o+mid*d,1);
                vec2 p = q.xy/q.w * vec2(0.5,-0.5)+0.5;
                float sampleZ = textureLod(depthMap,p,0.0).r;
                if (q.z/q.w > sampleZ) {
                    hi=mid; uv=p; z=sampleZ; ndc.z=q.z/q.w;
                } else lo=mid;
            }
            float delta = L.cam_rightT.w/(ndc.z-L.cam_dir.w) - L.cam_rightT.w/(z-L.cam_dir.w);
            float edge = 0.5-max(abs(uv.x-0.5),abs(uv.y-0.5));
            float a = smoothstep(0.005,0.065,edge) * (1.0-smoothstep(0.08,0.32+0.025*hi,delta));
            if (a <= 0.0 || hi < 0.19) break;
            vec2 r = (0.6+rough*min(hi,8.0)*2.5)/vec2(textureSize(colorMap,0));
            vec3 col = textureLod(colorMap,uv,0.0).rgb * 0.4;
            col += 0.15 * (textureLod(colorMap,uv+r,0.0).rgb + textureLod(colorMap,uv-r,0.0).rgb
                + textureLod(colorMap,uv+vec2(r.x,-r.y),0.0).rgb + textureLod(colorMap,uv+vec2(-r.x,r.y),0.0).rgb);
            hitDist=hi;
            return vec4(col,a);
        }
        if (t >= limit) break;
        prev=t; t=t*1.25+0.11;
    }
    return vec4(0);
}
