// WindClassOf marks bark and cut stumps as 1. These meshes have no
// shading normals. Recover the visible plane and perturb it only with
// local texture differences, keeping painted colour out of large slopes.
void barkResponse(vec3 wp, vec2 uv, vec3 rgb, out float direct, out float cavity)
{
    vec3 dx = dFdx(wp), dy = dFdy(wp);
    vec2 ux = dFdx(uv), uy = dFdy(uv);
    vec3 n = cross(dx,dy);
    n *= inversesqrt(max(dot(n,n), 1e-22));
    float side = dot(n, L.eye_pos.xyz-wp) < 0.0 ? -1.0 : 1.0;
    n *= side;
    float nearK = 1.0 - smoothstep(5.0, 17.0, distance(wp, L.eye_pos.xyz));
    cavity = 1.0;
    if (nearK > 0.0) {
        vec2 size = vec2(textureSize(uDiffuse,0));
        float lod = max(0.0, log2(max(1.0,max(length(ux*size), length(uy*size)))));
        vec2 stepUV = exp2(lod) / size;
        const vec3 luma = vec3(0.2126,0.7152,0.0722);
        float u0 = dot(textureLod(uDiffuse,uv-vec2(stepUV.x,0),lod).rgb,luma);
        float u1 = dot(textureLod(uDiffuse,uv+vec2(stepUV.x,0),lod).rgb,luma);
        float v0 = dot(textureLod(uDiffuse,uv-vec2(0,stepUV.y),lod).rgb,luma);
        float v1 = dot(textureLod(uDiffuse,uv+vec2(0,stepUV.y),lod).rgb,luma);
        vec3 t = cross(dy,n)*ux.x + cross(n,dx)*uy.x;
        vec3 b = cross(dy,n)*ux.y + cross(n,dx)*uy.y;
        float strength = nearK / (1.0 + 0.35*lod);
        vec3 slope = (u1-u0)*t + (v1-v0)*b;
        slope *= inversesqrt(max(max(dot(t,t),dot(b,b)),1e-22));
        n = normalize(n - 1.45 * side * strength * slope);
        float recess = (u0+u1+v0+v1)*0.25 - dot(rgb,luma);
        cavity -= strength * 0.30 * smoothstep(0.01,0.14,recess);
    }
    // A small wrap hides polygon seams in low-sided trunks.
    direct = clamp((dot(n,-L.sun_dir.xyz)+0.14)/1.14,0.0,1.0);
}
