#version 460
// GL_EXT_ray_query needs GLSL 460 — under 450 glslang does not even declare
// `rayQueryEXT` (the rest of this renderer's shaders are 450; this one has to
// be the exception, not a style slip).
#extension GL_EXT_ray_query : require
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require

// Cutout UVs, material thresholds and texture LOD match the other RT passes.
#define RT_SET 0
#define RT_B_TLAS 2
#define RT_B_VERTS 3
#define RT_B_MATS 4
#define RT_B_ALBEDO 5
#define RT_TEX_SET 1
#include "rt_shade.glsl"

layout(location = 0) out vec4 outAO;
layout(location = 1) out vec4 outIL;   // a = visibility past moving objects alone; rgb masked off, SSIL owns it

layout(set = 0, binding = 0) uniform sampler2D uDepth;    // full-res prepass depth (D32)
layout(set = 0, binding = 1) uniform sampler2D uNormal;   // normal G-buffer: rgb = worldN*0.5+0.5, a = source tag (1 skinned, 0.5 static, 0 none)

// Matches CDetailManager::UploadSlotData. Heights and corner weights
// are baked once so flat debris does not shade an entire road.
struct DetailCell { float baseY; uint density; };
layout(std430, set=0, binding=6) readonly buffer DetailGrid { DetailCell cells[]; };
layout(set=0, binding=7) uniform sampler2D uGround;

layout(push_constant) uniform PC {
    vec4 camDir;     // xyz = camera forward (unit); w = ray length (m)
    vec4 camRightT;  // xyz = right * tan(fovX/2), w = detail grid offset X
    vec4 camTopT;    // xyz = top   * tan(fovY/2), w = detail grid offset Z
    vec4 zp;         // x = proj _33, y = proj _43, z = rays per pixel, w = normal-offset bias (m)
    vec4 res;        // xy = elevation/range phases, zw = 1 / AO target size
    vec4 camPos;     // xyz = camera world position, w = RTAO cutoff distance (m)
    vec4 params;     // x = per-frame jitter phase [0,1), y = AO power, z = detail width, w = option bits,
                     // from bit 6 on the reach of the wind (CTreeManager::WindReach, cm)
    vec4 shape;      // x = distance-falloff exponent (0 = binary hit), y = 1 / consumer strength exponent
                     // z = grass strength, w = detail height
} pc;

const float PI = 3.14159265;

// Position + normal reconstruction is SHARED with the final gather
// (shaders/gbuffer_recon.glsl): both start every ray from this answer, and two
// copies would drift into looking like a bug in whichever was read second.
#include "gbuffer_recon.glsl"
#include "rest_pose.glsl"

// Interleaved-gradient noise (Jimenez) — spreads a rotation well over a pixel
// neighbourhood, which is exactly what the depth-aware blur downstream averages.
// The per-frame phase rotates it so the temporal EMA in ssao_blur averages a
// DIFFERENT ray set each frame instead of re-averaging the same one.
float ign(vec2 p)
{
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

// hash12, plain white noise, is used for the SECOND sampling dimension only: IGN's
// gradient is DIAGONAL, so driving both the azimuth and the radius from it locks
// them together and prints that diagonal straight into the AO — the corduroy
// hatching r_rtao_debug showed at 2 rays.
#include "hash12.glsl"

// van der Corput / radical inverse base 2 — stratifies the elevation across the
// ray budget, so 2 rays cover two different elevations instead of landing at the
// same one twice.
float radicalInverse(int i)
{
    return float(bitfieldReverse(uint(i))) * 2.3283064365386963e-10;
}

// Estimate local low vegetation coverage from the same painted corner
// weights and ground elevation as detail_generate. No per-blade BLAS.
float grassCoverage(vec3 p, float distanceM)
{
    if (pc.shape.z <= 0.0 || distanceM > 32.0) return 0.0;
    vec2 grid = p.xz * 0.5 + vec2(pc.camRightT.w, pc.camTopT.w);
    ivec2 dims = ivec2(pc.params.z, pc.shape.w);
    ivec2 cell = ivec2(floor(grid));
    if (any(lessThan(cell, ivec2(0))) || any(greaterThanEqual(cell, dims))) return 0.0;
    DetailCell slot = cells[cell.y * dims.x + cell.x];
    if (slot.density == 0u) return 0.0;
    float ground = textureLod(uGround, grid / vec2(dims), 0.0).r;
    if (abs(ground) >= 9000.0) return 0.0;
    // Blend the rejection of floors below painted terrain too. Empty slots
    // can have a very different baseY than their populated neighbours.
    float contact = 1.0 - smoothstep(0.05, 0.48, abs(p.y - ground));
    if (contact <= 0.0) return 0.0;
    vec2 centre = grid - 0.5;
    ivec2 first = ivec2(floor(centre));
    vec2 blend = smoothstep(0.0, 1.0, fract(centre));
    float support = 0.0;
    for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1);
        ivec2 q = clamp(first + offset, ivec2(0), dims - 1);
        vec2 w = mix(1.0 - blend, blend, vec2(offset));
        float base = cells[q.y * dims.x + q.x].baseY;
        support += w.x * w.y * smoothstep(-1.0, -0.45, ground - base);
    }
    contact *= support;
    vec2 uv = fract(grid);
    vec4 corners = unpackUnorm4x8(slot.density);
    vec2 row = mix(corners.xz, corners.yw, uv.x);
    float density = mix(row.x, row.y, uv.y);
    return density * contact * (1.0 - smoothstep(18.0, 32.0, distanceM)) * pc.shape.z;
}

// The ray origin can cross a thin object at a contact, leaving only
// rejected exit hits. Bound visibility there using the visible surface
// above the local tangent plane. Distances are in metres, including the
// depth separation, so distant silhouettes cannot shadow the background.
float contactSample(vec2 uv, vec3 C, vec3 N, float invRange2)
{
    vec3 delta = fetchPos(uv).xyz - C;
    float height = dot(N, delta);
    float d2 = max(dot(delta, delta), 1e-8);
    // Ignore sub-centimetre relief and slopes nearly parallel to the receiver.
    float horizon = max(height * inversesqrt(d2) - 0.16, 0.0);
    return horizon * smoothstep(0.005, 0.02, height) * (1.0 - smoothstep(0.08, 1.0, d2 * invRange2));
}

float contactVisibility(vec2 uv, vec4 C, vec3 N)
{
    float fade = 1.0 - smoothstep(12.0, 24.0, C.w);
    if (fade <= 0.0) return 1.0;
    float range = min(0.32, pc.camDir.w);
    float invRange2 = 1.0 / (range * range);
    vec2 size = vec2(textureSize(uDepth, 0));
    vec2 center = (floor(uv * size) + 0.5) / size;
    float radius = clamp(0.4 * range * size.y / (2.0 * C.w * length(pc.camTopT.xyz)), 4.0, 24.0);
    const vec2 axes[4] = vec2[4](vec2(1,0), vec2(0,1), vec2(0.7071), vec2(-0.7071,0.7071));
    float sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec2 farStep = axes[i] * radius / size;
        vec2 nearStep = axes[i] * max(2.0, radius * 0.25) / size;
        sum += max(contactSample(center + nearStep, C.xyz, N, invRange2), contactSample(center + farStep, C.xyz, N, invRange2));
        sum += max(contactSample(center - nearStep, C.xyz, N, invRange2), contactSample(center - farStep, C.xyz, N, invRange2));
    }
    return mix(1.0, exp2(-1.65 * sum), fade);
}

// Allocate before tracing. Deciding from a first hit would overestimate
// visibility on easy misses. The contact estimate already used to bound AO
// identifies thin occluders without another depth search or a history read.
int allocateRays(int budget, float contact, float z, bool skinned, float normalY)
{
    if (budget <= 1 || z >= 24.0) return budget;

    // Keep the distance taper. Near the camera, spend the savings from
    // open patches on animated receivers and partially covered contacts.
    // Where the contact term already clamps AO close to zero, extra rays
    // rarely affect visibility. Keep at least half the original samples.
    int stepSize = max(1, budget / 4);
    if (contact > 0.12 && (skinned || contact < 0.90))
        return min(16, budget + stepSize);
    // A vertical face can see blockers outside the screen-space footprint
    // even when the local contact test is empty. Save rays on floors only.
    if (!skinned && normalY > 0.75 && contact > 0.995 && z < 18.0)
        return budget - stepSize;
    return budget;
}

void main()
{
    vec2 uv = gl_FragCoord.xy * pc.res.zw;

    float zndc = texture(uDepth, uv).r;
    if (zndc >= 0.9999) { outAO = vec4(1.0, vec3(0.0)); outIL = vec4(vec3(0.0), 1.0); return; }   // sky / no prepass coverage

    vec4  C     = fetchPos(uv);
    vec3  cPos  = C.xyz;                 // camera-RELATIVE world position
    float zview = C.w;

    // Past the cutoff the BLAS bubble no longer covers the geometry, so a miss
    // would mean "nothing here" instead of "nothing built" — fade out first.
    float cutoff = pc.camPos.w;
    float distanceM = length(cPos);
    float fade = 1.0 - smoothstep(cutoff * 0.75, cutoff, distanceM);
    if (fade <= 0.001) { outAO = vec4(1.0, vec3(0.0)); outIL = vec4(vec3(0.0), 1.0); return; }

    vec3 viewV = -normalize(cPos);

    vec3 N = reconNormal(uv, C, viewV);

    // Collision meshes need the full safety margin. On render geometry,
    // shrink it near the camera so a 5 cm offset cannot skip small contacts.
    // Restore the full margin at distance as depth precision falls away.
    uint options = uint(pc.params.w);
    const float nearRender = (options & 4u) != 0u ? 1.0 - smoothstep(2.0, 12.0, zview) : 0.0;
    const float bias = mix(pc.zp.w, min(pc.zp.w, 0.012), nearRender);
    vec3 P = pc.camPos.xyz + cPos + N * (bias + zview * 0.002);
    float wind = float(options >> 6u) * 0.01;
    P = gatherRestPose(viewV, zview, P, texture(uNormal, uv).a, wind, (options & 1u) << 1u, bias);

    // Tangent frame for the cosine-weighted hemisphere.
    vec3 up = abs(N.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 T  = normalize(cross(up, N));
    vec3 B  = cross(N, T);

    float contact = contactVisibility(uv, C, N);
    int   rays = int(pc.zp.z);
    float midRadius = pc.camDir.w;
    if ((options & 2u) != 0u) {
        // Shorter reach preserves small contacts close up. Grow with the
        // pixel footprint, then reduce the ray budget toward the fade zone.
        float footprint = 2.0 * zview * length(pc.camTopT.xyz) * pc.res.w;
        float reach = mix(0.5, 1.0, smoothstep(0.005, 0.065, footprint));
        midRadius *= reach;
        rays = max(1, int(round(float(rays) * mix(1.0, 0.5,
            smoothstep(0.35, 0.8, distanceM / cutoff)))));
        rays = allocateRays(rays, contact, zview, texture(uNormal, uv).a > 0.875, N.y);
    }

    // Rotate azimuth, elevation and ray length independently over time.
    float rot = fract(ign(gl_FragCoord.xy) + pc.params.x);
    float rad = fract(hash12(gl_FragCoord.xy) + pc.res.x);

    // Stratify radius independently of elevation and azimuth. At four
    // samples this gives one contact, two medium and one long ray. Lower
    // budgets rotate through the same distribution over successive frames.
    float phase = fract(hash12(gl_FragCoord.yx + vec2(53.0, 19.0)) + pc.res.y);
    float shortRadius = min(0.5, midRadius * 0.4);
    float longRadius = max(midRadius, min(5.0, pc.camDir.w * 2.0));
    vec3 blocked = vec3(0.0);
    float occ = 0.0, moving = 0.0;
    const float kFall      = pc.shape.x;
    // Cull during traversal so a rejected back face cannot hide a farther
    // valid hit. Cutout and dynamic TLAS instances disable face culling.
    uint flags = (options & 16u) != 0u ? gl_RayFlagsCullBackFacingTrianglesEXT : gl_RayFlagsNoneEXT;
    uint mask = 0x01u | ((options & 1u) << 1u) | ((options & 8u) != 0u ? 0x04u : 0u);
    // The usual four-ray setting produces 3 or 5 samples here. A base-2
    // sequence leaves uneven gaps at those sizes. A stride of two visits
    // each elevation stratum exactly once for any odd count.
    bool oddStrata = (options & 2u) != 0u && (rays & 1) != 0;
    float elevationStep = 2.0 / float(rays);
    for (int i = 0; i < rays; ++i) {
        // Cosine-weighted and stratified in BOTH dimensions: azimuth by ray index
        // (2 rays = two opposite sectors), elevation by a separate sequence. The
        // old scheme stratified only the radius and rotated the azimuth by the
        // golden ratio off the SAME noise, so at 2 rays the pair could sit almost
        // on top of each other.
        float phi = 2.0 * PI * ((float(i) + rot) / float(rays));
        float u   = fract((oddStrata ? float(i) * elevationStep : radicalInverse(i)) + rad);
        float r   = sqrt(u);
        vec3  dir = normalize(T * (r * cos(phi)) + B * (r * sin(phi)) + N * sqrt(max(0.0, 1.0 - u)));

        // Only non-opaque triangles become candidates. Rejecting a hole
        // continues traversal, including surfaces behind this card.
        rayQueryEXT rq;
        float band = fract(phase + float(i) / float(rays));
        float tmax = ((options & 32u) == 0u) ? midRadius :
                     (band < 0.25 ? shortRadius : (band < 0.75 ? midRadius : longRadius));
        rayQueryInitializeEXT(rq, rtTLAS, flags, mask, P, mix(0.01, 0.003, nearRender), dir, tmax);
        while (rayQueryProceedEXT(rq)) {
            if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
                uint tri = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false))
                         + uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false));
                float t = rayQueryGetIntersectionTEXT(rq, false);
                if (rtAlphaAccept(tri, rayQueryGetIntersectionBarycentricsEXT(rq, false), t))
                    rayQueryConfirmIntersectionEXT(rq);
            }
        }
        if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
            float t = rayQueryGetIntersectionTEXT(rq, true);
            float weight = (kFall > 0.0) ? pow(clamp(1.0 - t / tmax, 0.0, 1.0), kFall) : 1.0;
            occ += weight;
            blocked += weight * dir;
            // vk_rt_dyn tags its instance. The GI rays trace the static world only.
            if (rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true) == 0xFFFFFF) moving += weight;
        }
    }

    // Cosine-weighted rays make the plain average the visibility integral itself.
    float ao = 1.0 - occ / float(rays);
    ao = min(ao, contact);
    ao *= 1.0 - grassCoverage(pc.camPos.xyz + cPos, distanceM) * smoothstep(-0.3, 0.4, N.y);
    ao = pow(clamp(ao, 0.0, 1.0), max(0.05, pc.params.y));
    ao = mix(1.0, ao, fade);
    // Rule 3: undo the consumer's strength exponent in advance (shape.y = 1/strength).
    ao = pow(ao, pc.shape.y);

    // First moment of the visible cosine lobe: the open hemisphere has
    // zero tangential moment. Subtract only the missing directions so
    // unobstructed surfaces are exactly neutral, even at one ray per pixel.
    vec3 tilt = (N * dot(blocked, N) - blocked) * (1.5 * fade / float(rays));
    outAO = vec4(ao, tilt);
    // Linear, without the consumer's exponent: ddgiAmbientAO reads it as is.
    outIL = vec4(vec3(0.0), mix(1.0, pow(1.0 - moving / float(rays), max(0.05, pc.params.y)), fade));
}
