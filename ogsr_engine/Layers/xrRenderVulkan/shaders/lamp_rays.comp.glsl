#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require
// xrRenderVulkan - one shadow ray per pixel for all lamps. The estimator and
// the layout of its output are in lamp_tiles.glsl. One group is one tile.
// LAMP_KNOWN: the pass before it, which writes the v every pixel starts from.
// LAMP_EYE: instead of a tile, the space around the eye. One group, eight lamps.
layout(local_size_x = 8, local_size_y = 8) in;

#define RT_B_TLAS   0
#define RT_B_VERTS  1
#define RT_B_MATS   2
#define RT_B_ALBEDO 3
#define RT_TEX_SET  1
uint shadowFlags = gl_RayFlagsTerminateOnFirstHitEXT;
#define RT_SHADOW_FLAGS shadowFlags
float shadowBack;   // distance of the back face the last shadow ray met, 1e9 if it met a front
#define RT_SHADOW_HIT(rq) if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) \
    shadowBack = rayQueryGetIntersectionFrontFaceEXT(rq, true) ? 1e9 : rayQueryGetIntersectionTEXT(rq, true)
#include "rt_shade.glsl"

layout(set = 0, binding = 4) uniform sampler2D uDepth;
layout(set = 0, binding = 5) uniform sampler2D uNormal;
#define SAMPLE_LAMPS
#define CLUSTER_SET 0
#define CLUSTER_LIGHT_BINDING 6
#include "cluster_lights.glsl"
// Visibility of LAMP_SLOTS lamps per tile, two frames: 10 bits of mean, 6 of count.
layout(std430, set = 0, binding = 9) buffer LampHistory { uint lampHistory[]; };
layout(std140, set = 0, binding = 10) uniform LampFrame {
    vec4 camDir, camRightT, camTopT, zp, res, camPos;
    vec4 gridZ;        // slice scale, slice bias, near, how deep a drawn surface may lie under its mesh (m)
    vec4 grid;         // cluster grid, lamps per cluster
    mat4 prevVP;
    ivec4 tiles;       // tiles x, tiles y, this frame's half of lampHistory, history is valid
    vec4 noise;        // x = frame, y = lamps, zw = raster jitter, NDC
    uvec4 before[2];   // slot of each lamp in the previous frame, one byte, 255 = none
} pc;
#define RECON_JITTER pc.noise.zw
#include "gbuffer_recon.glsl"
#include "light_atten.glsl"
#include "hash_uint.glsl"
#include "lamp_tiles.glsl"

const int  HISTORY_WORDS = LAMP_SLOTS / 2;
const uint HISTORY_RAYS  = 48u;   // about three frames of a tile lit by four lamps

shared uint tileLamp[LAMP_SLOTS];   // history: mean << 8 | count
shared uint tileRays[LAMP_SLOTS];   // this frame: rays << 16 | rays that arrived

// First word of a tile in one half of lampHistory. Behind both halves: the eye.
int historyWord(ivec2 tile, int half_)
{
#ifdef LAMP_EYE
    return (2 * pc.tiles.x * pc.tiles.y + half_) * HISTORY_WORDS;
#else
    return ((half_ * pc.tiles.y + tile.y) * pc.tiles.x + tile.x) * HISTORY_WORDS;
#endif
}

void loadHistory(uint slot, ivec2 size)
{
    tileRays[slot] = 0u;
    tileLamp[slot] = 0u;
    uint was = (pc.before[slot >> 4u][(slot >> 2u) & 3u] >> (8u * (slot & 3u))) & 255u;
    if (pc.tiles.w == 0 || was >= uint(LAMP_SLOTS)) return;
    ivec2 tile = ivec2(0);
#ifndef LAMP_EYE
    // The tile's own surface, found again in the previous frame.
    ivec2 mid = min(ivec2(gl_WorkGroupID.xy) * 8 + 4, size - 1);
    vec2 uv = (vec2(mid) + 0.5) * pc.res.zw;
    vec4 clip = pc.prevVP * vec4(pc.camPos.xyz + fetchPos(uv).xyz, 1.0);
    if (clip.w <= 0.0) return;
    vec2 at = clip.xy / clip.w * vec2(0.5, -0.5) + 0.5;
    tile = ivec2(floor(at * vec2(size))) >> 3;
    if (any(lessThan(tile, ivec2(0))) || any(greaterThanEqual(tile, pc.tiles.xy))) return;
#endif
    uint pair = lampHistory[historyWord(tile, 1 - pc.tiles.z) + int(was >> 1u)];
    uint h = (was & 1u) != 0u ? pair >> 16u : pair & 0xffffu;
    tileLamp[slot] = ((h >> 6u) << 8u) | (h & 63u);
}

// What the receivers use, after its round trip through eight bits.
float knownVisibility(uint slot)
{
    uint h = slot < uint(LAMP_SLOTS) ? tileLamp[slot] : 0u;
    return (h & 255u) == 0u ? round(LAMP_UNKNOWN * 255.0) / 255.0 : round(float(h >> 8u) * (255.0 / 1023.0)) / 255.0;
}

// v as the receiver at px reads it.
float pixelVisibility(uint i, ivec2 px, ivec2 size)
{
    int first = int(pc.grid.x * pc.grid.y * pc.grid.z * pc.grid.w);
    return i < uint(LAMP_SLOTS) ? lampTileVisibility(first, int(i), px, size) : round(LAMP_UNKNOWN * 255.0) / 255.0;
}

// Spread of one ray's answer. A lamp seen by few rays is never certain.
float spread(uint slot, float known)
{
    float n = slot < uint(LAMP_SLOTS) ? float(tileLamp[slot] & 255u) : 0.0;
    float v = (known * n + 0.5) / (n + 1.0);
    return sqrt(v * (1.0 - v));
}

// Grass is in no ray scene. Its depth is: walk the first stretch of the ray, as
// long as it stays below the tips, against the blades on screen. A blade is taken as
// thick as it looks wide: a step this far behind it hits if the blade reaches half as
// far to both sides.
bool isGrass(float tag) { return tag > 0.05 && tag < 0.2; }
bool grassOccluded(vec3 from, vec3 d, float end, float jitter)
{
    const int STEPS = 16;
    const float TIPS = 0.6;   // metres: height of the sward
    end = min(end, min(TIPS / max(d.y, 0.05), 2.5));
    vec3 right = pc.camRightT.xyz / dot(pc.camRightT.xyz, pc.camRightT.xyz);
    vec3 top = pc.camTopT.xyz / dot(pc.camTopT.xyz, pc.camTopT.xyz);
    for (int i = 0; i < STEPS; ++i) {
        float s = (float(i) + jitter) / float(STEPS);
        vec3 q = from + d * (end * s * s + 0.02);
        float z = dot(q, pc.camDir.xyz);
        if (z < 0.05) return false;
        vec2 uv = (vec2(dot(q, right), dot(q, top)) / z + RECON_JITTER) * vec2(0.5, -0.5) + 0.5;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return false;
        if (!isGrass(textureLod(uNormal, uv, 0.0).a)) continue;
        float blade = pc.zp.y / (textureLod(uDepth, uv, 0.0).r - pc.zp.x);
        float behind = z - blade;
        if (behind < 0.01) continue;
        vec2 reach = 0.25 * behind / z * vec2(length(right), 0.0);
        bool wide = true;
        for (int k = -1; k <= 1 && wide; k += 2) {
            vec2 at = uv + float(k) * reach;
            float other = pc.zp.y / (textureLod(uDepth, at, 0.0).r - pc.zp.x);
            wide = isGrass(textureLod(uNormal, at, 0.0).a) && abs(other - blade) < behind;
        }
        if (wide) return true;
    }
    return false;
}

// Terrain sinks its depth into the cracks of its height map, the mesh stays flat above.
// Within that depth a back face is the receiver's own surface and casts nothing.
// Only a ray that met one is followed by others.
bool lampOccluded(vec3 o, vec3 d, float ndl, float end)
{
    float skin = min(end, pc.gridZ.w / max(ndl, 0.05));
    if (!rtOccluded(o, d, 0.01, end)) return false;
    if (shadowBack >= skin) return true;
    shadowFlags = gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullBackFacingTrianglesEXT;
    if (skin > 0.01 && rtOccluded(o, d, 0.01, skin)) return true;
    shadowFlags = gl_RayFlagsTerminateOnFirstHitEXT;
    return skin < end && rtOccluded(o, d, max(skin, 0.01), end);
}

void trace(ivec2 px, ivec2 size, int dst)
{
    clusterIndex[dst] = 0u;
    vec2 uv = (vec2(px) + 0.5) * pc.res.zw;
    if (textureLod(uDepth, uv, 0.0).r >= 0.9999) return;
    vec4 pos = fetchPos(uv);
    vec3 p = pc.camPos.xyz + pos.xyz;
    int ci = clusterOfFragment(p, pc.camPos.xyz, pc.camDir.xyz, uv, vec2(1), pc.gridZ, pc.grid);
    int count = int(clusterGrid[ci]);
    if (count == 0) return;
    float tag = textureLod(uNormal, uv, 0.0).a;
    vec3 n = isGrass(tag) ? -normalize(pos.xyz) : reconNormal(uv, pos, -normalize(pos.xyz));
    // Trees write no normal, and a leaf takes light from both sides.
    bool leaf = tag <= 0.25;

    float u = fract(52.9829189 * fract(dot(vec2(px) + 0.5, vec2(0.06711056, 0.00583715))) + pc.noise.x * 0.61803399);
    float total = 0.0, chosen = 0.0, known = 0.0;
    uint id = 0u;
    vec3 to = vec3(0.0);
    for (int k = 0; k < count; ++k) {
        uint i = clusterIndex[ci * int(pc.grid.w) + k];
        ClusterLight light = clusterLights[i];
        vec3 dir;
        float dist, ndl;
        float a = dynLightAtten(light.pos, light.color, light.dir, p, n, dir, dist, ndl);
        if (a <= 0.0 || (!leaf && ndl < -0.3)) continue;
        // The receiver's normal map may face a lamp this normal does not.
        float w = a * max(ndl, 0.05) * dot(light.color.rgb, vec3(0.2126, 0.7152, 0.0722));
        if (w <= 0.0) continue;
        float v = pixelVisibility(i, px, size);
        w *= spread(i, v);
        total += w;
        float q = w / total;
        if (u < q) { u /= q; chosen = w; id = i; to = dir * dist; known = v; }
        else u = (u - q) / (1.0 - q);
        u = clamp(u, 0.0, 0.9999999);
    }
    if (chosen == 0.0) return;
    // The point on the lamp needs numbers of its own: what is left of u still runs
    // in the stripes of its gradient, and so would the penumbra.
    uint seed = wrcMix(uint(px.x) | uint(px.y) << 16u) ^ wrcMix(uint(pc.noise.x) + 0x9e3779b9u);
    vec3 r = vec3(wrcMix(seed) & 0xffffu, wrcMix(seed + 1u) & 0xffffu, wrcMix(seed + 2u) & 0xffffu) / 65536.0;
    if (lampFlame(clusterLights[id].color, clusterLights[id].dir))
        to += lampFlamePoint(clusterLights[id].dir, r);
    // A tube is lit along its length: any point of it, not its middle.
    if (lampTubeReach(clusterLights[id].color.w) > 0.0)
        to = clusterLights[id].pos.xyz - p + clusterLights[id].dir.xyz * (2.0 * r.x - 1.0);
    // Any other lamp is a ball: a point of the disc it shows, and up to its near side.
    bool round = !lampFlame(clusterLights[id].color, clusterLights[id].dir) && lampTubeReach(clusterLights[id].color.w) <= 0.0;
    float ball = round ? max(0.0, lampRadius(clusterLights[id].color, clusterLights[id].dir)) : 0.0, near = 0.0;
    if (ball > 0.0) {
        vec3 z = to / max(length(to), 1e-4);
        vec3 x = normalize(cross(z, abs(z.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
        float a = 6.2831853 * r.y;
        to += ball * sqrt(r.x) * (cos(a) * x + sin(a) * cross(z, x));
        if (clusterLights[id].color.w <= 0.5) near = ball * (1.0 - sqrt(1.0 - r.x));   // the whole radius is off already
    }
    float dist = length(to);
    vec3 d = to / max(dist, 1e-4);
    vec3 side = leaf && dot(n, d) < 0.0 ? -n : n;
    float end = lampRayLength(dist, clusterLights[id].color, clusterLights[id].dir) + near;
    // The brim of a hood is five straight edges a few centimetres off the forehead, and its
    // shadow the same five edges, knife sharp. On a skinned model what stands this close
    // counts by its distance: the ray starts anywhere in the first centimetres.
    float from = tag > 0.75 ? 0.01 + 0.12 * r.z : 0.0;
    bool lit = end <= max(from, 0.01) || (tag > 0.75 ? !rtOccluded(p + side * 0.02, d, from, end)
                                                     : !lampOccluded(p + side * 0.02, d, dot(side, d), end));
    lit = lit && !grassOccluded(pos.xyz, d, end, r.y);
    if (id < uint(LAMP_SLOTS)) atomicAdd(tileRays[id], lit ? 0x10001u : 0x10000u);
    float residual = ((lit ? 1.0 : 0.0) - known) * (total / chosen);
    if (residual != 0.0) clusterIndex[dst] = (floatBitsToUint(residual) & 0xffffff00u) | id;
}

uint updated(uint slot)
{
    uint h = tileLamp[slot], n = min(h & 255u, HISTORY_RAYS);
    uint rays = tileRays[slot] >> 16u, hits = tileRays[slot] & 0xffffu;
    if (n + rays == 0u) return 0u;
    float v = (float(h >> 8u) / 1023.0 * float(n) + float(hits)) / float(n + rays);
    return (uint(v * 1023.0 + 0.5) << 6u) | min(n + rays, 63u);
}

#ifdef LAMP_EYE
void main()
{
    ivec2 size = ivec2(round(1.0 / pc.res.zw));
    uint me = gl_LocalInvocationIndex, lamps = gl_WorkGroupID.x * 8u, id = lamps + (me >> 3u);
    if (me < 8u) loadHistory(lamps + me, size);
    barrier();
    if (id < uint(pc.noise.y)) {
        uint seed = wrcMix(me + 64u * gl_WorkGroupID.x) ^ wrcMix(uint(pc.noise.x));
        vec3 r = vec3(wrcMix(seed) & 0xffffu, wrcMix(seed + 1u) & 0xffffu, wrcMix(seed + 2u) & 0xffffu) / 65535.0 * 2.0 - 1.0;
        // Not farther than the camera keeps from a wall.
        vec3 p = pc.camPos.xyz + 0.15 * (pc.camDir.xyz + r);
        ClusterLight light = clusterLights[id];
        vec3 d = light.pos.xyz - p;
        float dist = max(length(d), 1e-3), end = lampRayLength(dist, light.color, light.dir);
        if (dist < light.pos.w)
            atomicAdd(tileRays[id], end <= 0.01 || !rtOccluded(p, d / dist, 0.01, end) ? 0x10001u : 0x10000u);
    }
    barrier();
    int first = int(pc.grid.x * pc.grid.y * pc.grid.z * pc.grid.w);
    if (me < 2u) {
        uint i = lamps + me * 4u;
        clusterIndex[first + lampEyeWord(size) + int(i >> 2u)] =
            packUnorm4x8(vec4(knownVisibility(i), knownVisibility(i + 1u), knownVisibility(i + 2u), knownVisibility(i + 3u)));
    }
    if (me < 4u) {
        uint i = lamps + me * 2u;
        lampHistory[historyWord(ivec2(0), pc.tiles.z) + int(i >> 1u)] = updated(i) | (updated(i + 1u) << 16u);
    }
}
#elif defined(LAMP_KNOWN)
void main()
{
    ivec2 size = ivec2(round(1.0 / pc.res.zw));
    uint me = gl_LocalInvocationIndex;
    if (me < uint(LAMP_SLOTS)) loadHistory(me, size);
    barrier();
    if (me >= uint(LAMP_WORDS)) return;
    vec4 v = vec4(knownVisibility(me * 4u), knownVisibility(me * 4u + 1u),
                  knownVisibility(me * 4u + 2u), knownVisibility(me * 4u + 3u));
    int first = int(pc.grid.x * pc.grid.y * pc.grid.z * pc.grid.w);
    clusterIndex[first + lampTileWord(ivec2(gl_WorkGroupID.xy) * 8, size) + int(me)] = packUnorm4x8(v);
}
#else
void main()
{
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = ivec2(round(1.0 / pc.res.zw));
    uint me = gl_LocalInvocationIndex;
    int first = int(pc.grid.x * pc.grid.y * pc.grid.z * pc.grid.w);
    if (me < uint(LAMP_SLOTS)) loadHistory(me, size);
    barrier();
    if (all(lessThan(px, size))) trace(px, size, first + px.y * size.x + px.x);
    barrier();
    if (me < uint(HISTORY_WORDS)) {
        ivec2 tile = ivec2(gl_WorkGroupID.xy);
        lampHistory[historyWord(tile, pc.tiles.z) + int(me)] = updated(me * 2u) | (updated(me * 2u + 1u) << 16u);
    }
}
#endif
