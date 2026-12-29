float surfaceNoise(vec3 p)
{
    vec3 i = floor(p), f = fract(p);
    f = f*f*(3.0-2.0*f);
    vec4 a = dot(i,vec3(1,113,37)) + vec4(0,1,113,114);
    vec4 h = mix(fract(sin(a)*43758.5),fract(sin(a+37.0)*43758.5),f.z);
    return mix(mix(h.x,h.y,f.x),mix(h.z,h.w,f.x),f.y);
}

// Trace a short height profile in the actual UV metric. BC3 alpha 0.60..1
// leaves the whole relief opaque in shadow, picking and depth passes.
vec2 surfaceRelief(vec2 uv, vec3 wp, vec3 ng, float amplitude)
{
    vec3 eye = L.eye_pos.xyz - wp;
    float fade = 1.0 - smoothstep(1.45,4.6,length(eye));
    vec3 dx = dFdx(wp), dy = dFdy(wp);
    vec2 tx = dFdx(uv), ty = dFdy(uv);
    vec3 a = cross(dy,ng), b = cross(ng,dx);
    float det = dot(dx,a);
    if (abs(det)<1e-11 || fade<=0.0) return uv;
    vec3 V = normalize(eye);
    vec2 slope = (dot(V,a)*tx + dot(V,b)*ty)/det;
    vec2 ray = slope * (amplitude * fade / max(0.24,abs(dot(V,ng))));
    ray /= max(1.0, length(ray)*155.0);
    float last = 1.0;
    for(int i=0;i<=6;i++){
        float t = float(i)/6.0;
        float h = textureGrad(uTexDiffuse,uv-ray*t,tx,ty).a;
        float delta = clamp((1.0-h)*2.5,0.0,1.0)-t;
        if(delta<=0.0) return uv-ray*max(0.0,t+delta/(6.0*max(0.0001,last-delta)));
        last=delta;
    }
    return uv-ray;
}

// Patchy lime dust, tide marks, and grime collected along timber joints.
float surfaceWear(vec3 p,vec3 n,inout vec3 colour)
{
    float broad=surfaceNoise(p*4.5);
    float grit=surfaceNoise(p*67.0);
    float dirt=max(v_marks.x*v_marks.y,max(.72*v_marks.z,v_deposits.z)*(1.0-abs(n.y)));
    float dust=dirt*smoothstep(.34,.83,grit*.62+broad*.48)*max(n.y,0.0);
    float leak=v_deposits.w*(.32+.68*broad);
    colour*=mix(vec3(1),vec3(.64,.54,.43),max(.69*dirt,leak));
    colour=mix(colour,vec3(.28,.222,.146),dust*.48);
    return clamp(dirt*.54+dust+.27*leak,0.0,1.0);
}
