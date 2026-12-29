#ifndef GI_LEAF_GLSL
#define GI_LEAF_GLSL

// RTWorld foliage metadata, independent of the texture's alpha cutoff.
bool giLeafMaterial(uint prim)
{
#ifdef RT_RIGID_GI
    if (rtRigid(prim)) return false;
#endif
    uint slot = rtAttributes(prim).x;
    vec4 material = rtAlbedoTab[min(slot, uint(rtAlbedoTab.length()-1))];
    return material.w >= 0.0 && material.y == 6.0;
}

bool giLeavesEnabled()
{
    return ddgi.edge.w == -3.0 || ddgi.edge.w == -6.0;
}

vec3 giLeafDirection(vec3 n, uint r)
{
    float phi = 6.28318530718 * float(r & 65535u)/65536.0;
    float u = float(r >> 16u)/65536.0;
    vec3 t = normalize(cross(abs(n.y)<0.95 ? vec3(0,1,0) : vec3(1,0,0), n));
    return normalize(sqrt(u)*(t*cos(phi)+cross(n,t)*sin(phi))+n*sqrt(1.0-u));
}

vec3 giLeafTau(vec3 rho)
{
    return min(0.5*rho, max(vec3(0.0), 0.9-rho));
}

// Only paths transmitted at the FIRST leaf belong here. Its reflected
// hemisphere is already shaded by the cache. Subsequent hits are evaluated
// locally, with no cache feedback or recursive shader calls.
vec3 giCanopy(RTHit hit, vec2 bary, uint seed, out vec3 orders)
{
    orders = vec3(0.0);
    vec3 result = vec3(0.0);
    vec3 throughput = vec3(1.0);
    uint r = wrcMix(seed ^ wrcMix(hit.prim) ^ wrcMix(wrc.ctl.y));
    float reach = max(0.5,wrc.params2.x);
    for (int depth=0; depth<3; ++depth) {
        vec3 rho = wrcHitAlbedo(hit,bary);
        vec3 tau = giLeafTau(rho);
        if (depth == 0) rho = vec3(0.0);

        // Next-event estimation on the side facing the sun. Test the
        // entire segment, including alpha-tested cards in the same crown.
        float c = dot(hit.nrm,ddgi.sunDir.xyz);
        vec3 side = c>0.0 ? hit.nrm : -hit.nrm;
        vec3 factor = c>0.0 ? rho : tau;
        vec3 value = vec3(0.0);
        if (any(greaterThan(factor,vec3(0.0))) && abs(c)>0.0 &&
            !rtOccluded(hit.pos+side*0.003,ddgi.sunDir.xyz,0.001,ddgi.sunDir.w))
            value = throughput * factor * ddgi.sunColor.rgb * abs(c);

        // Choose one cosine lobe. Divide by its probability so that both
        // reflection and transmission retain their RGB energy in expectation.
        float a = max(rho.r,max(rho.g,rho.b));
        float b = max(tau.r,max(tau.g,tau.b));
        if (a+b <= 0.0) break;
        float p = a/(a+b);
        bool front = float(wrcMix(r^0x51ed270bu)>>8u)*(1.0/16777216.0) < p;
        throughput *= (front ? rho : tau) / (front ? p : 1.0-p);
        vec3 n = front ? hit.nrm : -hit.nrm;
        vec3 d = giLeafDirection(n,r);
        vec3 origin = hit.pos+n*0.003;
        bool more = false;
        if (depth == 2) {
            if (d.y>0.0 && !rtOccluded(origin,d,0.001,reach))
                value += throughput*ddgiSkyRadiance(d);
        } else {
            vec2 uv;
            RTHit next = rtTraceGeometry(origin,d,0.001,reach,0xffu,uv);
            if (!next.hit && d.y>0.0) value += throughput*ddgiSkyRadiance(d);
            more = next.hit && next.prim != hit.prim && giLeafMaterial(next.prim);
            hit = next;
            bary = uv;
            r = wrcMix(r + 0x9e3779b9u + uint(depth));
        }
        result += value;
        orders[depth] = dot(value,vec3(0.2126,0.7152,0.0722));
        if (!more) break;
    }
    return result;
}

// The WRC cell stores reflected radiance only. Evaluate the opposite
// hemisphere at the actual leaf hit so it cannot leak onto a nearby wall.
vec3 giLeafLight(RTHit hit, vec2 bary, uint seed)
{
#ifdef RT_TEX_SET
    if (!giLeavesEnabled() || giWhiteMaterial) return vec3(0.0);
    if (!giLeafMaterial(hit.prim)) return vec3(0.0);

    if (ddgi.edge.w == -6.0) {
        vec3 orders;
        return giCanopy(hit,bary,seed,orders);
    }

    // Trial diffuse transmittance, tinted by the diffuse texture. The
    // combined reflected + transmitted fraction cannot exceed 90%.
    vec3 rho = wrcHitAlbedo(hit, bary);
    vec3 tau = giLeafTau(rho);
    vec3 n = -hit.nrm;
    vec3 origin = hit.pos + n*0.003;
    vec3 sun = vec3(0.0);
    float cosine = dot(n, ddgi.sunDir.xyz);
    if (cosine > 0.0 && !rtOccluded(origin,ddgi.sunDir.xyz,0.001,ddgi.sunDir.w))
        sun = ddgi.sunColor.rgb*cosine;

    // One cosine-weighted direction on the reverse side. Keep the alpha
    // test active on subsequent blockers, including other leaves.
    uint r = wrcMix(seed ^ wrcMix(hit.prim) ^ wrcMix(wrc.ctl.y));
    vec3 d = giLeafDirection(n,r);
    vec3 sky = vec3(0.0);
    if (d.y>0.0 && !rtOccluded(origin,d,0.001,max(0.5,wrc.params2.x)))
        sky = ddgiSkyRadiance(d);
    return tau*(sun+sky);
#else
    return vec3(0.0);
#endif
}
#endif
