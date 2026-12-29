#version 460
#ifdef PARTICLE_LAMPS
#extension GL_EXT_ray_query : require
#endif
#extension GL_GOOGLE_include_directive : require
#include "froxel.glsl"   // exp-Z slice <-> view-Z mapping (shared with vol_inject + tonemap)
#ifdef PARTICLE_LAMPS
// Lit smoke under lamp rays. A sprite has no pixel of its own in the prepass, so no
// ray of lamp_rays.comp is for it: every corner traces the lamps that reach it.
#define ENV_SET 2
#define CLUSTER_SET 2
#include "light_ubo.glsl"
#include "cluster_lights.glsl"
#include "light_atten.glsl"
#include "lamp_tiles.glsl"
layout(set = 3, binding = 0) uniform accelerationStructureEXT scene;
layout(location = 4) out vec3 lampLight;

// Nothing solid between p and the lamp in direction ld.
bool lampReaches(ClusterLight lamp, vec3 p, vec3 ld, float dist)
{
    vec3 to = ld * dist;
    if (lampFlame(lamp.color, lamp.dir)) to.y += lamp.dir.y - 100.0;
    float end = max(0.0, length(to) - dist + lampRayLength(dist, lamp.color, lamp.dir));
    if (end <= 0.01) return true;
    // Leaves and grates are left out, as in the fog.
    rayQueryEXT q;
    rayQueryInitializeEXT(q, scene, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullNoOpaqueEXT,
                          0xff, p, 0.0, normalize(to), end);
    while (rayQueryProceedEXT(q)) {}
    return rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT;
}

// Of both faces of a sheet that looks at the camera (particle.frag.glsl).
vec3 sheetLamps(vec3 p, vec4 clip)
{
    vec2 screen = clip.xy / max(clip.w, 1e-3) * vec2(0.5, -0.5) + 0.5;
    int ci = clusterOfFragment(p, L.eye_pos.xyz, L.cam_dir.xyz, screen, vec2(1), L.cluster_params, L.cluster_params2);
    int count = int(clusterGrid[ci]);
    vec3 view = normalize(L.eye_pos.xyz - p), sum = vec3(0.0);
    for (int k = 0; k < count; ++k) {
        ClusterLight lamp = clusterLights[clusterIndex[ci * int(L.cluster_params2.w) + k]];
        vec3 ld;
        float dist, ndl;
        float a = dynLightAtten(lamp.pos, lamp.color, lamp.dir, p, view, ld, dist, ndl);
        a = a * 0.5 * abs(ndl);
        if (a * max(lamp.color.r, max(lamp.color.g, lamp.color.b)) < 1e-4) continue;
        if (lampReaches(lamp, p, ld, dist)) sum += lamp.color.rgb * a;
    }
    return sum;
}

// The torches of the push constants (at most four) that shine on this puff. The froxel
// air leaves torches out, so smoke takes them itself: torchOnSmoke in particle.frag.glsl.
// Traced halfway between the centre and the corner: a corner of a wide puff stands
// under the ground or behind a wall that the puff itself does not reach.
layout(set = 3, binding = 1) readonly buffer Quads { float quads[]; };   // FVF::LIT, 6 vertices a puff
layout(location = 5) out vec4 torchSeen;
vec4 torchesReach(vec3 corner, uint torches)
{
    vec3 centre = vec3(0.0);
    int first = gl_VertexIndex / 6 * 6;
    for (int i = first; i < first + 6; ++i) centre += vec3(quads[i * 6], quads[i * 6 + 1], quads[i * 6 + 2]) / 6.0;
    vec3 p = 0.5 * (centre + corner);
    vec4 seen = vec4(0.0);
    for (int k = 0; k < 4 && torches != 0u; ++k, torches &= torches - 1u) {
        ClusterLight lamp = clusterLights[findLSB(torches)];
        vec3 to = lamp.pos.xyz - p;
        float dist = length(to);
        // Past its range by more than the puff: no ray.
        if (dist - distance(centre, corner) >= lamp.pos.w) continue;
        if (lampReaches(lamp, p, to / max(dist, 1e-3), dist)) seen[k] = 1.0;
    }
    return seen;
}
#endif

// Particle billboard vertex shader (OGSR Vulkan).
// Vertices are FVF::LIT {vec3 pos; D3DCOLOR color; vec2 uv} built CPU-side in
// world space (PAPI particle positions). Push constant carries the combined
// view-projection (raw X-Ray row-major Fmatrix → GLSL reads it transposed, so
// `viewProj * v` matches X-Ray's `v * M`, same convention as world.vert).
//
// It also carries the froxel grid's camera basis / exp-Z params so we can map the
// vertex to its volumetric-fog froxel and forward the slice W to the fragment
// shader (Stage-0 volumetric lighting of smoke). camPosNear/camDirLogFN are only
// meaningful when the particle pass pushes them (volParams.x > 0); the rain /
// wallmark passes that share this VS push only viewProj, so the froxel W they emit
// is unused garbage — their fragment shaders never read location 2.

layout(location = 0) in vec3 inPosition;   // world-space position
layout(location = 1) in vec4 inColor;      // D3DCOLOR via B8G8R8A8_UNORM → logical RGBA
layout(location = 2) in vec2 inUV;

layout(location = 0) out vec4  fragColor;
layout(location = 1) out vec2  fragUV;
layout(location = 2) out float fragVolW;   // froxel Z slice for the volumetric light probe

layout(push_constant) uniform PushConstants {
    mat4 viewProj;
    vec4 camPosNear;    // xyz = camera world pos, w = froxel near Z
    vec4 camDirLogFN;   // xyz = camera forward (unit), w = log2(far/near)
    vec4 volParams;     // x = light-probe strength, yz = 1/extent, w = radiance clamp (fragment)
#ifdef PARTICLE_LAMPS
    uvec4 torches;      // x = which of the first 32 lamps are torches
#endif
} pc;

layout(location=3) out vec3 worldPos;
void main()
{
    gl_Position = pc.viewProj * vec4(inPosition, 1.0);
    worldPos = inPosition;
    fragColor   = inColor;
    fragUV      = inUV;
#ifdef PARTICLE_LAMPS
    lampLight   = pc.volParams.x < 0.0 ? sheetLamps(inPosition, gl_Position) : vec3(0.0);
    torchSeen   = pc.volParams.x > 0.0 && pc.volParams.w > 0.0 ? torchesReach(inPosition, pc.torches.x) : vec4(0.0);
#endif

    // exp-Z froxel slice (EXACT inverse of vol_inject's forward viewZ mapping +
    // the tonemap composite's vw = log2(zview/near)/logFN). The screen XY of the
    // froxel is reconstructed in the fragment shader from gl_FragCoord, so the VS
    // only needs the linear view depth here.
    float near  = max(pc.camPosNear.w, 1e-4);
    float viewZ = dot(inPosition - pc.camPosNear.xyz, pc.camDirLogFN.xyz);
    fragVolW    = Froxel_SliceFromViewZ(max(viewZ, near), near, max(pc.camDirLogFN.w, 1e-4));
}
