// Same read-only tail as ddgi_schedule.comp. Keep the header and work queue
// out of the lookup; the scheduler may update those independently.
layout(std430, set = 0, binding = OPENING_BINDING) readonly buffer LevelOpenings {
    uint args[9];
    uint slots[];
} levelMap;

// Return an importance cone around a nearby aperture. The table is a
// proposal only: interior doors and obstructed openings are safe to pick.
bool openAbove(vec3 p);

// Receiver-relative aperture planes. xy = wall normal in XZ, zw = full
// dimensions. A zero height keeps the cone sampler for older tables.
struct OpeningPlanes { vec4 first; vec4 second; };
vec4 openingCone(vec3 P, vec3 N, out vec4 second, out vec2 ranges, out vec2 widths, out OpeningPlanes planes)
{
    planes = OpeningPlanes(vec4(0.0),vec4(0.0));
    ranges = widths = vec2(0.0);
    second = vec4(0.0);
    uint probes = uint(ddgi.casc.x * ddgi.casc.y);
    uint table = uint(ddgi.casc.y) + (probes + 31u)/32u + probes;
    ivec2 cell = ivec2(floor(P.xz / 8.0));
    uint bin = (uint(cell.x)*73856093u ^ uint(cell.y)*19349663u) & 4095u;
    uint first = levelMap.slots[table + bin];
    uint end = levelMap.slots[table + bin + 1u];
    vec4 cone = vec4(0.0);
    float best = 0.0, next = 0.0;
    for (uint i = first; i < end; ++i) {
        uint at = table + levelMap.slots[table+i];
        vec3 to = vec3(uintBitsToFloat(levelMap.slots[at]),
                       uintBitsToFloat(levelMap.slots[at+1u]),
                       uintBitsToFloat(levelMap.slots[at+2u])) - P;
        float d2 = dot(to,to);
        if (d2 < 0.16 || d2 > 64.0 || dot(to,N) <= 0.0) continue;
        vec3 axis = to * inversesqrt(d2);
        vec2 normal = vec2(uintBitsToFloat(levelMap.slots[at+4u]),
                           uintBitsToFloat(levelMap.slots[at+6u]));
        float facing = abs(dot(axis.xz,normal));
        float width = uintBitsToFloat(levelMap.slots[at+3u]);
        float height = (ddgi.edge.w == -1.0 || ddgi.edge.w == -4.0) ? uintBitsToFloat(levelMap.slots[at+7u])-8.0 : 0.0;
        vec4 plane = vec4(normal,width,max(height,0.0));
        float score = facing * dot(N,axis) * width*(height>0.0 ? height : width) / d2;
        if (facing < 0.25 || score <= next) continue;
        // An interior door behind a receiver can subtend a much larger
        // angle than the daylight window. Check the far side of the
        // opening, then let the actual ray test every intervening surface.
        vec3 exterior = P + to;
        exterior.xz += normal * (sign(dot(axis.xz,normal)) * 1.25);
        if (!openAbove(exterior)) {
            // A sheltered door can still see a bright room. Lower its
            // sampling priority only, never the returned radiance.
            if (ddgi.edge.w != -1.0 || height <= 0.0) continue;
            score *= 0.20;
            if (score <= next) continue;
        }
        vec4 proposal = vec4(axis, inversesqrt(1.0 + min(0.64, 0.32*width*width/d2)));
        if (score > best) {
            next = best;
            widths = vec2(width, widths.x);
            ranges = vec2(sqrt(d2), ranges.x);
            planes.second = planes.first;
            planes.first = plane;
            second = cone;
            best = score;
            cone = proposal;
        } else {
            next = score;
            widths.y = width;
            ranges.y = sqrt(d2);
            planes.second = plane;
            second = proposal;
        }
    }
    return cone;
}

// A normal shadow bias here can skip a ceiling just above the hit.
bool openAbove(vec3 p)
{
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, rtTLAS,
        gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
        0x01u, p, 0.001, vec3(0.0, 1.0, 0.0), max(8.0, ddgi.indoor.y));
    while (rayQueryProceedEXT(rq)) {}
    return rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT;
}

// Allocate samples to both openings and the full cosine hemisphere.
// Even overlapping proposals are accounted for by the mixture density.
float coneRatio(vec4 cone, vec3 d, float cosine)
{
    return cone.w > 0.0 && dot(d,cone.xyz) >= cone.w ?
        0.5 / max(1e-8, (1.0-cone.w)*cosine) : 0.0;
}

// Ratio of the uniform-area proposal to the cosine hemisphere density.
// Convert dA to solid angle at the receiver. Evaluate BOTH PDFs for
// overlapping windows, even when this ray came from the cosine sampler.
float openingRatio(vec4 cone, vec4 plane, float range, vec3 d, float cosine)
{
    if (plane.w <= 0.0) return coneRatio(cone,d,cosine);
    vec3 center = cone.xyz * range;
    float denom = dot(d.xz,plane.xy);
    if (abs(denom) < 1e-6) return 0.0;
    float t = dot(center.xz,plane.xy)/denom;
    if (t <= 0.0) return 0.0;
    vec3 delta = d*t-center;
    vec2 offset = vec2(dot(delta.xz,vec2(-plane.y,plane.x)),delta.y);
    if (any(greaterThan(abs(offset),0.5*plane.zw))) return 0.0;
    return 3.14159265*t*t/max(1e-10,plane.z*plane.w*abs(denom)*cosine);
}

// Small-angle estimate of the cosine-weighted solid angle in steradians.
// Used only to allocate work. openingRatio evaluates the exact density.
float projectedOpening(vec3 axis, vec4 plane, float range, vec3 N)
{
    return min(3.14159265, max(0.0, dot(N, axis)) * abs(dot(axis.xz, plane.xy))
               * plane.z * plane.w / max(range * range, 1e-6));
}

float openingSample(vec4 first, vec4 second, OpeningPlanes planes, vec2 ranges,
                    vec3 N, int i, int count, int aimed,
                    float rotation, float u, inout vec3 d)
{
    if (aimed == 0) return 1.0;
    int base = count - aimed;
    int b = second.w > 0.0 ? aimed/2 : 0;
    // Spend a small budget on the dominant opening when the other
    // rectangle subtends very little projected solid angle. The cosine
    // proposal still covers every direction. Use the actual counts below.
    if (b > 0 && ddgi.edge.w == -1.0 && min(planes.first.w, planes.second.w) > 0.0) {
        float p = projectedOpening(first.xyz, planes.first, ranges.x, N);
        float q = projectedOpening(second.xyz, planes.second, ranges.y, N);
        b = int(floor(float(aimed) * q / max(p + q, 1e-8) + 0.5));
    }
    int a = aimed - b;
    if (i >= base) {
        bool other = i >= base+a;
        vec4 cone = other ? second : first;
        int slot = i - base - (other ? a : 0);
        vec4 plane = other ? planes.second : planes.first;
        float x = (float(slot) + fract(rotation + (other ? 0.5 : 0.0))) / float(other ? b : a);
        if (plane.w > 0.0) {
            vec3 tangent = vec3(-plane.y,0.0,plane.x);
            vec3 center = cone.xyz * (other ? ranges.y : ranges.x);
            d = normalize(center + tangent*((x-0.5)*plane.z) + vec3(0.0,(u-0.5)*plane.w,0.0));
        } else {
            vec3 T = normalize(cross(vec3(0,1,0), cone.xyz));
            float az = 6.28318530718 * (float(slot) + rotation + (other ? 0.5 : 0.0)) / float(other ? b : a);
            float z = mix(cone.w, 1.0, u);
            d = cone.xyz*z + sqrt(max(0.0, 1.0-z*z)) *
                (cos(az)*T + sin(az)*cross(cone.xyz,T));
        }
    }
    float cosine = dot(N,d);
    if (cosine <= 0.0) return 0.0;
    return float(count) / (float(base) + float(a)*openingRatio(first,planes.first,ranges.x,d,cosine)
                          + float(b)*openingRatio(second,planes.second,ranges.y,d,cosine));
}

// Estimate undersampling at a fixed three-metre reference distance.
// Using the receiver's actual solid angle here cancelled the cosine
// integral near the sill and boosted distant patches instead.
float sparseAperture(vec2 widths, vec2 ranges)
{
    float area = dot(widths,widths);
    if (area <= 0.0) return 0.0;
    const float referenceDisc = 3.14159265 * 3.0 * 3.0;
    // RMS integration loses one power of distance for a small emitter.
    // Restore it using the two cones, weighted by aperture area.
    vec2 angular = widths / max(ranges, vec2(0.4));
    float falloff = 3.0 * sqrt(dot(angular, angular) / area);
    // Broad openings already have good cosine sampling coverage.
    float narrow = 1.0 - smoothstep(1.0, 3.4, area);
    return min(1.0, mix(1.0, falloff, narrow) * pow(referenceDisc / (referenceDisc + area), 12.0));
}

// Only count a path that clears the wall into exterior air. A roof
// alone also selects exterior walls under eaves. Keep direct sun and
// further bounces in the normal cache lookup.
bool throughOpening(vec4 first, vec4 second, vec2 ranges, vec3 d, float dist)
{
    return (first.w > 0.0 && dot(d,first.xyz) >= first.w && dist > ranges.x + 0.3)
        || (second.w > 0.0 && dot(d,second.xyz) >= second.w && dist > ranges.y + 0.3);
}

vec3 exteriorReturn(RTHit h, vec2 bary, vec3 dir)
{
    if (h.nrm.y < -0.8 || !openAbove(h.pos-dir*0.08)) return vec3(0.0);
    return rtHitAlbedo(h.prim, bary, h.dist) * ddgiSkyIrradiance(h.nrm);
}
