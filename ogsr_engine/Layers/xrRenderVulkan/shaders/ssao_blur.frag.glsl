#version 450
#extension GL_GOOGLE_include_directive : require
#include "ao_filter.glsl"
layout(location=2) out vec4 outDirection;
layout(set=0, binding=9) uniform sampler2D uPrevDirection;
// xrRenderVulkan — spatial and temporal resolve for half-res AO and SSIL.
//
// GTAO is computed with per-pixel spatial noise (4-phase offsets + IGN
// directions) — without a blur the raw output is visibly dithered. The 3×3
// kernel weights taps by relative view-depth difference so AO never bleeds
// across silhouette edges (a corner's darkness must not leak onto the wall
// 10 m behind it).

layout(location = 0) out vec4 outAO;   // r = AO, g = view depth (b = variance, a = history length)
layout(location = 1) out vec4 outIL;   // rgb = blurred SSIL indirect light, a = visibility past moving objects (RTAO)

layout(set = 0, binding = 0) uniform sampler2D uDepth;   // full-res scene depth
layout(set = 0, binding = 1) uniform sampler2D uAO;      // half-res raw visibility
layout(set = 0, binding = 4) uniform sampler2D uILraw;   // half-res raw SSIL
layout(set = 0, binding = 5) uniform sampler2D uMV;      // full-res motion vectors (prevUV − curUV, UV space) — legacy reprojection (r_ssao_reproj 0)
layout(set = 0, binding = 6) uniform sampler2D uAOhist;  // half-res PREV-frame final AO (r) + its view depth (g)
layout(set = 0, binding = 7) uniform sampler2D uILhist;  // half-res PREV-frame final IL (temporal history)

// Auto mode uses the current motion prepass when available and falls back
// to camera reprojection. Both use the unjittered camera matrices.
layout(set = 0, binding = 8) uniform TemporalUBO {
    mat4 prevVP;     // previous frame's view-proj, UNJITTERED (row-major Fmatrix → GLSL reads the transpose)
    vec4 eye;        // xyz = camera position
    vec4 jitter;     // xy current raster jitter, zw history jitter (D3D-NDC)
} tu;

layout(push_constant) uniform PC {
    // FULL SSAOPush layout — the C++ side pushes the same 112-byte block for
    // both the GTAO and blur pipelines, so the offsets here MUST match
    // ssao.frag (declaring only {zp, res} made zp alias camDir and res alias
    // camRightT → uv exploded past [0,1] → the whole output collapsed to one
    // clamped edge texel; that was the "AO map is uniformly flat" bug).
    vec4 camDir;     // xyz = forward for history reprojection
    vec4 camRightT;  // xyz = right * tan(fovX / 2)
    vec4 camTopT;    // xyz = up * tan(fovY / 2)
    vec4 zp;         // x = proj _33, y = proj _43
    vec4 res;        // xy = AO target size, zw = 1 / AO target size
    vec4 dbg;        // y = SSIL enabled
    vec4 temporal;   // x = EMA α (0 = off); y = jitter phase (unused here); z = reprojection mode (2 = depth+prevVP, 1 = MV target, 0 = same pixel); w = history valid
    vec4 filterParams; // RT filter, SSIL persistence, skip GTAO, valid IL history
} pc;

float viewDepth(vec2 uv)
{
    float zndc = texture(uDepth, uv).r;
    return clamp(pc.zp.y / (zndc - pc.zp.x), 0.0, 10000.0);
}

// Validate history BEFORE interpolation. A filtered depth between a moving
// boot and the ground belongs to neither. The sign of the FP16 history length
// tags skinned receivers without adding an attachment. Use the same footprint
// for the bent direction and visibility, never interpolate packed normal codes.
float gatherHistory(vec2 uv, float zPrev, vec3 N, bool skinned,
                    out vec4 history, out vec3 direction)
{
    vec2 pos = uv * pc.res.xy - 0.5;
    ivec2 base = ivec2(floor(pos));
    vec2 f = fract(pos);
    float total = 0.0;
    history = vec4(0.0);
    direction = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1);
        ivec2 q = clamp(base + offset, ivec2(0), ivec2(pc.res.xy) - 1);
        vec4 h = texelFetch(uAOhist, q, 0);
        vec4 d = texelFetch(uPrevDirection, q, 0);
        vec2 bilinear = mix(1.0 - f, f, vec2(offset));
        float dz = abs(h.g - zPrev) / max(0.1, zPrev);
        float w = bilinear.x * bilinear.y * (1.0 - smoothstep(0.006, 0.027, dz));
        w *= normalWeight(N, decodeGuide(d.w));
        if ((h.a < 0.0) != skinned) w = 0.0;
        h.a = abs(h.a);
        history += w * h;
        direction += w * d.xyz;
        total += w;
    }
    float inv = 1.0 / max(total, 1e-5);
    history *= inv;
    direction *= inv;
    return smoothstep(0.05, 0.80, total);
}

float resolveRT(inout float ao, inout float variance, inout float count,
                vec4 prev, float motion, float confidence)
{
    // A shadow can move over stationary ground. Respond to both a new
    // blocker and a departing one, even when the receiver has zero velocity.
    // Local spread allows ray noise, but old variance cannot prolong a trail.
    float sigma = sqrt(max(variance, 0.0));
    float diff = prev.r - ao;
    float excess = abs(diff) - 0.55 * sigma;
    confidence *= 1.0 - smoothstep(0.035, 0.18, excess);
    confidence *= 1.0 - 0.45 * smoothstep(1.0, 14.0, motion);
    float n = clamp(prev.a, 0.0, 32.0) * confidence;
    float limit = max(0.025, 1.5 * sigma + 0.12 * sqrt(max(prev.b, 0.0)));
    float delta = clamp(diff, -limit, limit);
    float weight = min(pc.temporal.x, n / (1.0 + n)) * confidence;
    variance = mix(variance, prev.b, weight) + weight * (1.0 - weight) * delta * delta;
    ao += weight * delta;
    count = min(n + 1.0, 32.0);
    return weight;
}

void main()
{
    vec2 uv = gl_FragCoord.xy * pc.res.zw;
    float z0 = viewDepth(uv);

    // AO: tight 3×3 (preserves contact-shadow detail).
    bool rt = pc.filterParams.x > 0.5;
    vec4 gb = textureLod(uNormal, uv, 0.0);
    vec3 N = surfaceNormal(gb);
    bool skinned = rt && gb.a > 0.875;
    vec3 tilt = vec3(0.0);
    float moment = 0.0;
    float sum = 0.0;
    float wsum = 0.0;
    float moving = 0.0, movingMin = 1.0, movingMax = 0.0;
    float aoMin = 1.0, aoMax = 0.0;   // current-frame neighbourhood bounds (temporal anti-ghost clamp)
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            vec2 o  = vec2(x, y) * pc.res.zw;
            float zi = viewDepth(uv + o);
            // Relative depth gate: ~5% depth difference ≈ weight 0.45.
            float w  = exp(-abs(zi - z0) * 16.0 / max(z0, 0.1));
            if (rt) w *= w / (1.0 + 0.35 * float(x*x + y*y));
            vec4 sampleAO = texture(uAO, uv + o);
            if (rt) {
                w *= normalWeight(N, surfaceNormal(uv + o));
                tilt += sampleAO.gba * w;
                float m = texture(uILraw, uv + o).a;
                moving += m * w;
                movingMin = min(movingMin, m); movingMax = max(movingMax, m);
            }
            float t = sampleAO.r;
            moment += t * t * w;
            sum  += t * w;
            wsum += w;
            aoMin = min(aoMin, t); aoMax = max(aoMax, t);
        }

    // SSIL uses a wider bilateral kernel for the sparse colour gather.
    bool  ilOn  = pc.dbg.y > 0.5;
    vec3  ilSum = vec3(0.0);
    float ilW   = 0.0;
    vec3  ilMin = vec3(1e9), ilMax = vec3(0.0);   // IL neighbourhood bounds (temporal anti-ghost clamp)
    if (ilOn)
        for (int y = -2; y <= 2; ++y)
            for (int x = -2; x <= 2; ++x) {
                vec2 o  = vec2(x, y) * pc.res.zw;
                float w = exp(-abs(viewDepth(uv + o) - z0) * 16.0 / max(z0, 0.1));
                vec3 il = texture(uILraw, uv + o).rgb;
                ilSum += il * w;
                ilW   += w;
                ilMin = min(ilMin, il); ilMax = max(ilMax, il);
            }

    // ±half-LSB IGN dither: the R8 target has 256 levels, and a LONG smooth
    // gradient (e.g. a straight fence's AO falloff on the ground) quantizes
    // into visible contour stripes — especially after the receivers' strength
    // pow. The dither breaks the contours into sub-pixel noise the bilinear
    // upsample averages away.
    // IGN dither constants, named to this build's provenance (mirror of
    // ogsr::sig) — identical values, just author-bound.
    const float IGN_MARIA    = 52.9829189;
    const vec2  IGN_BLUMENAU = vec2(0.06711056, 0.00583715);
    float dith = fract(IGN_MARIA * fract(dot(gl_FragCoord.xy, IGN_BLUMENAU)));
    float ao = sum / max(wsum, 1e-4) + (dith - 0.5) / 255.0;
    vec3  ilOut = ilSum / max(ilW, 1e-4);

    // ── Temporal accumulation (r_ssil_temporal) ──────────────────────────────
    // Reproject the previous frame's final AO/IL through the motion vectors and
    // EMA-blend. The gather is jittered per frame (ssao.frag), so the history is a
    // DIFFERENT realisation of the same signal → averaging removes the directional
    // banding the spatial blur alone leaves. α=0 (off) or no valid history → pure
    // spatial result, identical to before. Neighbourhood-clamping the history to
    // this frame's local min/max bounds ghosting on motion/disocclusion; an off-
    // screen reprojection falls back to the current frame.
    float alpha = pc.temporal.x;
    tilt /= max(wsum, 1e-4);
    moving /= max(wsum, 1e-4);
    float mean = sum / max(wsum, 1e-4);
    float variance = rt ? max(moment / max(wsum, 1e-4) - mean * mean, 0.0) : 0.0;
    float count = rt ? 1.0 : 0.0;
    bool useAO = alpha > 0.0 && pc.temporal.w > 0.5;
    bool useIL = ilOn && pc.filterParams.w > 0.5;
    if (useAO || useIL) {
        // The prepass and motion buffer are full resolution. Fetch the
        // exact texel used for the ray origin, not a mixture across edges.
        vec2 size = vec2(textureSize(uDepth, 0));
        vec2 sampleUV = rt ? (floor(uv * size) + 0.5) / size : uv;
        vec2 ndc = vec2(sampleUV.x * 2.0 - 1.0, 1.0 - 2.0 * sampleUV.y) - tu.jitter.xy;
        vec3  ray   = pc.camDir.xyz + pc.camRightT.xyz * ndc.x + pc.camTopT.xyz * ndc.y;
        vec4  pclip = tu.prevVP * vec4(tu.eye.xyz + ray * z0, 1.0);
        float zPrev = -1.0;             // <0 = unknown → no depth test
        vec2  prevUVrec = vec2(-1.0);   // reconstructed (static) reprojection
        if (pclip.w > 1e-4) {
            vec2 pndc = pclip.xy / pclip.w;
            prevUVrec = vec2(pndc.x * 0.5 + 0.5, 0.5 - 0.5 * pndc.y);
            zPrev     = pclip.w;   // D3D perspective: clip.w = view-space z, the quantity the history stores in .g
        }

        // MV and prevVP are jitter-free, while both AO grids follow their
        // raster projections. Keep physical motion separate from subpixel
        // jitter so a stationary camera retains its full sample budget.
        const vec2 ndcToUV = vec2(0.5, -0.5);
        vec2 motion = prevUVrec - sampleUV + tu.jitter.xy * ndcToUV;
        if (pc.temporal.z < 1.5)
            motion = textureLod(uMV, sampleUV, 0.0).rg;
        vec2 prevUV = uv + motion;
        if (rt)
            prevUV += (tu.jitter.zw - tu.jitter.xy) * ndcToUV;
        else if (pc.temporal.z > 1.5)
            prevUV = prevUVrec;
        if (zPrev > 0.0 && all(greaterThanEqual(prevUV, vec2(0.0))) && all(lessThanEqual(prevUV, vec2(1.0)))) {
            vec4 hist;
            float trust = 0.0;
            if (!useAO || !rt) {
                hist = textureLod(uAOhist, prevUV, 0.0);
                float dz = abs(hist.g - zPrev) / max(zPrev, 0.1);
                trust = 1.0 - smoothstep(0.03, 0.10, dz);
            }
            if (useAO && rt) {
                vec3 prevTilt;
                float agreement = gatherHistory(prevUV, zPrev, N, skinned, hist, prevTilt);
                // Reuse the validated coverage for indirect light. A vacated
                // contact needs faster release only if the whole current
                // neighbourhood is open, not just one noisy ray.
                trust = agreement;
                float openGround = smoothstep(0.94, 1.0, aoMin);
                agreement *= 1.0 - openGround * smoothstep(0.008, 0.055, mean - hist.r);
                float weight = resolveRT(ao, variance, count, hist, length(motion * pc.res.xy), agreement);
                tilt += weight * clamp(prevTilt - tilt, vec3(-0.35), vec3(0.35));
                moving = mix(moving, clamp(textureLod(uILhist, prevUV, 0.0).a, movingMin, movingMax), weight);
            } else if (useAO) {
                float aoRange = max(aoMax - aoMin, 0.05);
                ao = mix(ao, clamp(hist.r, aoMin - aoRange, aoMax + aoRange), alpha * trust);
            }
            if (useIL) {
                vec3 ilH = clamp(textureLod(uILhist, prevUV, 0.0).rgb, ilMin, ilMax);
                ilOut = mix(ilOut, ilH, pc.filterParams.y * trust);
            }
        }
    }

    outAO = vec4(clamp(ao, 0.0, 1.0), z0, variance, skinned ? -count : count);   // .g = view depth → next frame's disocclusion test
    outIL = vec4(ilOut, rt ? moving : 1.0);
    outDirection = vec4(tilt, encodeGuide(N));
}
