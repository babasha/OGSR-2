#ifndef WRC_MATERIAL_GLSL
#define WRC_MATERIAL_GLSL

// Mode 5 uses the same 565 bits, with denser steps near black.
// The balance switch clears all cells. Only the stored reflectance is
// encoded. Pending hits and all radiance math stay in linear space.
vec3 wrcEncodeRho(vec3 rho)
{
    return ddgi.edge.w == -5.0 ? sqrt(max(rho, vec3(0.0))) : rho;
}

vec3 wrcStoredRho(uint surf)
{
    vec3 a = wrcUnpackAlb(surf);
    return ddgi.edge.w == -5.0 ? min(a*a, vec3(0.9)) : a;
}

void wrcSubmitLinear(uint idx, vec3 P, vec3 N, vec3 rho)
{
    wrcSubmit(idx, P, N, wrcEncodeRho(rho));
}

// A probe, a camera path and a neighbouring cache cell can all request
// the same patch. Evaluate reflectance at the hit with a stable up ray.
// Offset into the visible half-space to avoid starting inside thin walls.
// widen = 1, or how many times wider a patch to average.
vec3 wrcHitAlbedo(RTHit h, vec2 bary, float widen)
{
    float scale = float(ddgi.casc.w) * (1.0 / 256.0);
    if (abs(ddgi.indoor.x - 1.0) > 0.001 && ddgi.indoor.y > 0.0) {
        vec3 origin = h.pos + 0.01 * h.nrm;
        // The upward query has a 5 cm near cut. A downward face is
        // itself the roof, and would otherwise be skipped by that cut.
        float covered = h.nrm.y < -0.8 ? 1.0 : rtIndoorUp(origin, ddgi.indoor.y, vec2(0.0));
        scale *= mix(1.0, ddgi.indoor.x, covered);
    }
    // Match the minimum material mip (2) at level zero, then widen
    // the texture footprint with the cache cell, not the ray length.
    float t = wrc.params.z > 0.0 ? 2.0 * (4.0 * widen * exp2(float(wrcLevel(h.pos))) - 1.0) : h.dist;
    float saved = rtAlbedoBoost;
    rtAlbedoBoost = scale;
    vec3 rho = rtHitAlbedo(h.prim, bary, t);
    rtAlbedoBoost = saved;
    return rho;
}
vec3 wrcHitAlbedo(RTHit h, vec2 bary) { return wrcHitAlbedo(h, bary, 1.0); }
#endif
