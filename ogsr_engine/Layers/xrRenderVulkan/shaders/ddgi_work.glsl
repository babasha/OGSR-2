// Three tightly packed VkDispatchIndirectCommands (trace, blend, relocate).
// Blend X is also the active count. Probe IDs retain the original ray/atlas indexing.
// Only the irradiance blend writes the score tail. Queue and demand are
// read-only throughout all indirect dispatches.
#ifndef DDGI_WRITE_ERROR
#define DDGI_ACCESS readonly
#else
#define DDGI_ACCESS
#endif
layout(std430, set = WORK_SET, binding = 1) DDGI_ACCESS buffer DDGIWork {
    uint args[9];
    uint slots[];
} work;

int scheduledProbe(uint i)
{
    if (ddgi.classify.w == 0) return int(i);
    if (i >= work.args[3]) return ddgi.casc.y;
    // 17-bit probe ID (max 64*32*64), 13-bit guide, 2-bit ray role.
    return int(work.slots[i] & 0x1ffffu);
}

uint guideCode(uint i)
{
    if (ddgi.prevBase[4].w == 0) return 0u;
    return (work.slots[i] >> 17) & 8191u;
}

vec3 guideAxis(uint code)
{
    uint bits = (code - 1u) & 4095u;
    return ddgiOctDecode(vec2(bits & 63u, bits >> 6) * (2.0 / 63.0) - 1.0);
}

// Warp the uniform sphere by the inverse CDF of 75% uniform + 25% uniform
// within a cap of area 1/16 or 1/64 sphere. Preserve azimuth. w is uniform/pdf.
vec4 guidedRay(int r, int n, uint code)
{
    vec3 d = ddgiRayDir(r, n);
    if (code == 0u) return vec4(d, 1.0);
    vec3 axis = guideAxis(code);
    float z = clamp(dot(d, axis), -1.0, 1.0);
    float u = (z + 1.0) * 0.5;
    float ratio = code > 4096u ? 64.0 : 16.0;
    bool cap = u >= 0.75 * (1.0 - 1.0 / ratio);
    float weight = cap ? 1.0 / (0.75 + 0.25 * ratio) : 1.0 / 0.75;
    float t = cap ? 1.0 - 2.0 * (1.0 - u) * weight : 2.0 * u * weight - 1.0;
    vec3 tangent = d - z * axis;
    float scale = sqrt(max(0.0, 1.0 - t*t) / max(dot(tangent,tangent), 1e-12));
    return vec4(normalize(t * axis + tangent * scale), weight);
}

// Mirror partners trade the donor's last D rotated slots. All fixed rays
// stay in place, so relocation and the indirect dispatch sizes are unchanged.
int rayDelta(uint i)
{
    if (ddgi.prevBase[3].w == 0 || ddgi.classify.w == 0) return 0;
    uint role = work.slots[i] >> 30;
    int d = ddgi.prevBase[3].w;
    return role == 1u ? -d : (role == 2u ? d : 0);
}

int blendRayIndex(uint i, int probe, int r)
{
    if (r < ddgiBlendRays()) return probe * ddgi.dims.w + ddgiFixedRays() + r;
    int donor = scheduledProbe(work.args[3] - 1u - i);
    return donor * ddgi.dims.w + ddgiFixedRays() + r - ddgi.prevBase[3].w;
}
