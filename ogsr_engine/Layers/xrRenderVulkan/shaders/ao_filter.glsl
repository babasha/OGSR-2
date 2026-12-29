// Shared surface guide for the half-resolution temporal pass and full-size
// reconstruction. The normal code fits in the exact integer range of FP16.
layout(set=0, binding=2) uniform sampler2D uNormal;

vec3 surfaceNormal(vec4 gb)
{
    vec3 n = gb.rgb * 2.0 - 1.0;
    if (gb.a < 0.25 || dot(n,n) < 0.05) return vec3(0.0);
    return normalize(n);
}

vec3 surfaceNormal(vec2 uv)
{
    return surfaceNormal(textureLod(uNormal, uv, 0.0));
}

float normalWeight(vec3 a, vec3 b)
{
    if (dot(a,a) < 0.5 || dot(b,b) < 0.5) return 1.0;
    return smoothstep(0.45, 0.95, dot(a,b));
}

float encodeGuide(vec3 n)
{
    if (dot(n,n) < 0.5) return -1.0;
    vec2 p = n.xy / dot(abs(n), vec3(1.0));
    if (n.z < 0.0) p = (1.0 - abs(p.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(p,vec2(0.0)));
    vec2 q = round(clamp(p * 0.5 + 0.5, 0.0, 1.0) * 31.0);
    return q.x + q.y * 32.0;
}

vec3 decodeGuide(float code)
{
    if (code < 0.0) return vec3(0.0);
    vec2 p = vec2(mod(code,32.0),floor(code/32.0)) * (2.0/31.0) - 1.0;
    vec3 n = vec3(p, 1.0 - abs(p.x) - abs(p.y));
    n.xy += mix(vec2(1.0),vec2(-1.0),greaterThanEqual(n.xy,vec2(0.0))) * max(-n.z, 0.0);
    return normalize(n);
}
