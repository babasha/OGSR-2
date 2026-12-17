#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require
#define RT_SET 1
#define RT_B_TLAS 2
#define RT_B_VERTS 3
#define RT_B_MATS 4
#define RT_B_ALBEDO 5
#define RT_TEX_SET 2
#include "rt_shade.glsl"
#define AO_CONTACT
#include "ao_resolve.glsl"

layout(set=0, binding=8) uniform TemporalUBO {
    mat4 prevVP;
    vec4 eye;
    vec4 jitter;
} tu;

// Full-size prepass, including the projection jitter used to rasterize it.
vec3 cameraRay(vec2 uv)
{
    vec2 ndc = uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0) - tu.jitter.xy;
    return pc.camDir.xyz + pc.camRightT.xyz * ndc.x + pc.camTopT.xyz * ndc.y;
}

vec3 offsetTo(vec2 uv, vec3 center)
{
    float d = textureLod(uDepth, uv, 0.0).r;
    float z = clamp(pc.zp.y / (d - pc.zp.x), 0.0, 10000.0);
    return cameraRay(uv) * z - center;
}

// Stable, directed short ray. Choose the highest nearby surface above the
// receiver plane. A depth discontinuity alone cannot cast a contact shadow.
float resolveContact(vec2 uv, float z, vec3 N, float visibility, float confidence, float spread)
{
    // filterParams = distance limit, reach, compensated power, instance mask.
    // Reuse the four bilateral samples to skip flat and well-resolved regions.
    float edge = max(smoothstep(0.035, 0.16, spread), 1.0 - smoothstep(0.68, 0.91, confidence));
    float limit = pc.filterParams.x;
    if (edge <= 0.0 || z >= limit || z <= 0.0) return visibility;

    vec3 C = cameraRay(uv) * z;
    float fade = 1.0 - smoothstep(0.65 * limit, limit, length(C));
    if (fade <= 0.0) return visibility;
    vec2 px = 1.0 / vec2(textureSize(uDepth, 0));
    if (dot(N,N) < 0.5) {
        // Terrain has no normal attachment. Use the closer neighbour on
        // each axis, so the adjacent prop cannot tilt the receiver plane.
        vec3 r = offsetTo(uv + vec2(px.x, 0), C);
        vec3 l = offsetTo(uv - vec2(px.x, 0), C);
        vec3 b = offsetTo(uv + vec2(0, px.y), C);
        vec3 t = offsetTo(uv - vec2(0, px.y), C);
        vec3 dx = dot(r,r) < dot(l,l) ? r : -l;
        vec3 dy = dot(b,b) < dot(t,t) ? b : -t;
        vec3 n = cross(dy, dx);
        if (dot(n,n) < 1e-16) return visibility;
        N = normalize(n);
    }
    if (dot(N,C) > 0.0) N = -N;

    float reach = pc.filterParams.y;
    float footprint = 2.0 * pc.camTopT.w * z * px.y;
    float stepPx = clamp(round(min(0.055, reach * 0.30) / footprint), 2.0, 7.0);
    const vec2 axis[4] = vec2[4](vec2(1,0), vec2(-1,0), vec2(0,1), vec2(0,-1));
    float best = 0.0;
    vec3 target = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        vec2 tc = uv + axis[i] * (px * stepPx);
        vec3 delta = offsetTo(clamp(tc, 0.5 * px, 1.0 - 0.5 * px), C);
        float d2 = max(dot(delta, delta), 1e-8);
        float h = dot(N, delta);
        float score = smoothstep(0.15, 0.80, h * inversesqrt(d2)) *
                      smoothstep(0.004, 0.02, h) * (1.0 - smoothstep(0.01, 0.09, d2));
        if (score > best) {
            best = score;
            target = delta;
        }
    }
    // Bound the maximum change before traversing the TLAS. This rejects
    // already occluded seams and corrections smaller than one UNORM8 step.
    float floorAO = pow(1.0 - 0.93 * best, pc.filterParams.z);
    float gain = (visibility - floorAO) * edge * fade;
    if (gain < 1.0 / 255.0) return visibility;

    // Aim just inside the occluder instead of skimming its top edge.
    float bias = min(pc.zp.w, max(0.002, footprint * 0.5));
    float height = dot(target, N);
    if (height * 0.75 <= bias) return visibility;
    vec3 dir = normalize(target - N * (0.25 * height + bias));
    uint flags = pc.zp.z > 0.5 ? gl_RayFlagsCullBackFacingTrianglesEXT : gl_RayFlagsNoneEXT;
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, rtTLAS, flags, uint(pc.filterParams.w),
                          tu.eye.xyz + C + N * bias, 0.002, dir, reach);
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            uint tri = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false))
                     + uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false));
            if (rtAlphaAccept(tri, rayQueryGetIntersectionBarycentricsEXT(rq, false),
                             rayQueryGetIntersectionTEXT(rq, false)))
                rayQueryConfirmIntersectionEXT(rq);
        }
    }
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT)
        return visibility;

    float hit = rayQueryGetIntersectionTEXT(rq, true);
    float proximity = 1.0 - smoothstep(0.012, reach, hit);
    return visibility - gain * proximity;
}
