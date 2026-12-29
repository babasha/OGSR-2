#ifndef LIGHT_ATTEN_GLSL
#define LIGHT_ATTEN_GLSL
// xrRenderVulkan — everything about ONE dynamic point/spot light that needs no
// shadow map and no descriptor: distance falloff, spot cone, and the wrapped N·L
// narrow beams use. ONE copy.
//
// It is split out because the RT world now shades with the same lights the raster
// does (the probe rays in ddgi_trace.comp.glsl), and that shader can reach none of
// what light_shade.glsl depends on — no `L` UBO, no shadow atlases, no cluster
// SSBOs. Left un-split, the probe pass would grow its own falloff and its own cone,
// and the bounce would then disagree with the direct light it is supposed to be a
// bounce OF. Every such copy in this renderer has drifted; this one is not made.
//
// ⚠ Returns the attenuation WITHOUT N·L and hands N·L back separately, because the
// raster caller multiplies shadowing into the attenuation and only then applies the
// cosine. Folding them here would reassociate the product and shift the raster's
// last bits for no reason — the SPIR-V gate would (correctly) call that a change.

#include "shadow_math.glsl"   // lampTubeReach

// `ld`   — unit direction from the shaded point TO the light,
// `dist` — distance to it (an RT caller needs it to bound the shadow ray),
// `ndl`  — the (possibly wrapped) cosine, NOT clamped.
// Returns 0 when the point is out of range, with neutral outputs for rejected samples.
float lampProfile(float ci, float ca)
{
    float outer = ci > 0.87 ? 2.0 * ci * ci - 1.0 : ci;
    return smoothstep(outer, 1.0, ca);
}

// Trace to the near surface of the luminous volume. A percentage of
// the path length cuts through the bulb at close range and skips guards
// at a distance. Spots start at their aperture, outside the fixture.
float lampRadius(vec4 color, vec4 dir)
{
    if (color.w < -2.5) return mod(-dir.w, 32.0) * 0.001;
    return color.w > 0.5 ? color.w - 1.0 : -dir.w;
}

float lampShadowLength(float d, vec4 color, vec4 dir)
{
    // A tube assembly does not shadow itself.
    float reach = lampTubeReach(color.w);
    return max(0.0, d - (color.w > 0.5 ? 0.001 : (reach > 0.0 ? reach : max(0.0, -dir.w))));
}

// A tube lamp: the point lamp's intensity spread evenly along a segment, dir.xyz its
// half-axis. Both integrals over the segment are exact, so far away it is the point lamp.
// Its own housing is a box open to one side: a receiver sees only the part of the tube
// that clears the rim, which gives the soft edge along the tube's length and width.
// c = lamp centre - receiver. att*max(ndl,0) is the irradiance of the part above the
// receiver's horizon, ld/dist point at the tube where it comes from.
float tubeAtten(vec3 c, float window, vec3 halfAxis, vec4 lcol, vec4 ldir, vec3 N,
                inout vec3 ld, inout float dist, inout float ndl)
{
    float H = length(halfAxis);
    vec3  u = halfAxis / H;
    vec3  b1 = normalize(cross(u, abs(u.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    float code = -lcol.w - 3.0;
    float angle = mod(code, 256.0) * (6.2831853 / 256.0);
    vec3  open = b1 * cos(angle) + cross(u, b1) * sin(angle);

    float shape = -ldir.w;
    float radius = mod(shape, 32.0) * 0.001;
    float rim = mod(floor(shape / 32.0), 64.0) * 0.005;   // how far below the tube; 0 = bare
    float mid = dot(c, u);
    float s0 = -H, s1 = H, part = 1.0;                    // the visible source, along u
    if (rim > 0.0) {
        float wide = mod(floor(shape / 2048.0), 64.0) * 0.01 + 0.005;
        float gap  = floor(shape / 131072.0);
        float ends = gap < 31.0 ? H + gap * 0.01 + 0.005 : 1e4;
        float z = -dot(c, open), a = -mid, b = -dot(c, cross(u, open));
        if (z <= rim) {                                   // inside the housing, or behind its walls
            if (abs(a) > ends || abs(b) > wide) return 0.0;
        } else {
            // The ray from source s crosses the rim's plane at mix(s, a, f).
            float f = rim / z, k = max(1.0 - f, 1e-4);
            s0 = max(s0, (-ends - a * f) / k);
            s1 = min(s1, ( ends - a * f) / k);
            part = clamp((min(radius, (wide - b * f) / k) - max(-radius, (-wide - b * f) / k)) / (2.0 * radius), 0.0, 1.0);
            if (s1 <= s0 || part <= 0.0) return 0.0;
        }
    }

    vec3  h = c - u * mid;                                // receiver -> axis, perpendicular
    float a2 = dot(h, h) + radius * radius;
    float a = sqrt(a2);
    float t0 = mid + s0, t1 = mid + s1;
    float fluence = (atan(t1 / a) - atan(t0 / a)) / (2.0 * H * a);

    float m = dot(N, h), k = dot(N, u);
    float v0 = t0, v1 = t1;
    if (k > 1e-6) v0 = max(v0, -m / k);
    else if (k < -1e-6) v1 = min(v1, -m / k);
    bool lit = v1 > v0 && (abs(k) > 1e-6 || m > 0.0);
    if (!lit) { v0 = t0; v1 = t1; }
    float q0 = sqrt(a2 + v0 * v0), q1 = sqrt(a2 + v1 * v1);
    float A = (v1 / q1 - v0 / q0) / a2;                   // integral of ds/q^3
    float B = 1.0 / q0 - 1.0 / q1;                        // integral of s ds/q^3
    vec3  rep = h + u * clamp(B / max(A, 1e-6), t0, t1);
    dist = length(rep);
    ld = rep / max(dist, 1e-4);
    ndl = lit ? min((m * A + k * B) / (2.0 * H * max(fluence, 1e-6)), 1.0) : 0.0;
    float att = window * window * fluence * part;

    float cone = mod(floor(code / 256.0), 64.0);
    if (cone < 63.0) {   // the point reflector's profile below, about the open side
        float ci = cone / 64.0;
        att *= mix((1.0 - ci) * 0.25, 1.0, lampProfile(ci, dot(-ld, open)));
    }
    return att;
}

float dynLightAtten(vec4 lpos, vec4 lcol, vec4 ldir, vec3 wp, vec3 N,
                    out vec3 ld, out float dist, out float ndl)
{
    const vec3  dv = lpos.xyz - wp;
    const float r  = lpos.w;
    const float d2 = dot(dv, dv);
    ld = vec3(0.0, 1.0, 0.0); dist = 0.0; ndl = 0.0;
    if (d2 >= r * r) return 0.0;
    if (lcol.w < -2.5)
        return tubeAtten(dv, 1.0 - d2 / (r * r), ldir.xyz, lcol, ldir, N, ld, dist, ndl);

    const float d = sqrt(max(d2, 1e-6));
    ld   = dv / d;
    dist = d;

    // Inverse square with a finite core and smooth finite support.
    // Finite range as in glTF KHR_lights_punctual, but with the window
    // squared in normalized distance as for the existing mesh emitters.
    float radius = lcol.w > 0.5 ? lcol.w - 1.0 : -ldir.w;
    float window = 1.0 - d2 / (r*r);
    float att = window * window / max(d2 + radius * radius, 1e-6);
    if (lcol.w != 0.0) {
        const float ca = dot(-ld, ldir.xyz);
        // Keep the original support including spill. Smooth the shoulder,
        // with a hot axis and zero slope at cutoff.
        // A reflector uses a point shadow cube. Its stored axial intensity
        // falls back to the bare bulb outside the authored beam.
        bool reflector = lcol.w < 0.0;
        float ci = reflector ? 1.0 + lcol.w : ldir.w;
        float bare = reflector ? (1.0-ci)*0.25 : 0.0;
        att *= mix(bare, 1.0, lampProfile(ci, ca));
    }

    ndl = dot(N, ld);
    // NARROW beams: wrap the diffuse — a near-horizontal beam grazes the ground at
    // N·L ~ 0.05 and painted no light pool where it visibly lands. Wide spots
    // (flashlight 70 deg, pole lamps 120 deg) keep plain Lambert.
    if (lcol.w > 0.5 && ldir.w > 0.87) ndl = (ndl + 0.4) * (1.0 / 1.4);
    return att;
}

#endif // LIGHT_ATTEN_GLSL
