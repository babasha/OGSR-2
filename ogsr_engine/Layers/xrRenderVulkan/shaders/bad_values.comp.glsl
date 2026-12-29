#version 450
// xrRenderVulkan - GPU bad-value detector (NaN / Inf / fireflies)
// Adapted for OGSR-2 Vulkan from the concept in RayEngine (Apache-2.0),
// extended with per-kind counts, channel masks, configurable threshold,
// and workgroup shared-memory reduction to minimize global atomic contention.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D u_Input;

// Layout per slot (8 uints = 32 bytes):
//   [0] nanCount      - pixels with >= 1 NaN in masked channels
//   [1] infCount      - pixels with >= 1 Inf (and no NaN) in masked channels
//   [2] fireflyCount  - pixels with finite abs max > threshold (and no NaN/Inf)
//   [3] firstAt       - min(y * width + x) among all bad pixels (init 0xFFFFFFFF)
//   [4] mostBits      - floatBitsToUint(max finite abs value across masked channels)
//   [5] mostAt        - y * width + x of the pixel that produced mostBits
//   [6] kindsMask     - bitmask of kinds seen: 1=NaN, 2=Inf, 4=Firefly
//   [7] reserved      - 0
layout(set = 0, binding = 1, std430) buffer BadValueResults
{
    uint words[];
} u_Result;

layout(push_constant) uniform BadValuePush
{
    uint  width;
    uint  height;
    uint  slot;
    uint  channelMask; // bit0=R, bit1=G, bit2=B, bit3=A
    float threshold;   // firefly threshold (finite abs > threshold)
    uint  pad0;
    uint  pad1;
    uint  pad2;
} pc;

const uint SLOT_WORDS     = 8u;
const uint W_NAN_COUNT    = 0u;
const uint W_INF_COUNT    = 1u;
const uint W_FF_COUNT     = 2u;
const uint W_FIRST_AT     = 3u;
const uint W_MOST_BITS    = 4u;
const uint W_MOST_AT      = 5u;
const uint W_KINDS        = 6u;

const uint KIND_NAN       = 1u;
const uint KIND_INF       = 2u;
const uint KIND_FIREFLY   = 4u;

shared uint s_nanCount;
shared uint s_infCount;
shared uint s_ffCount;
shared uint s_firstAt;
shared uint s_mostBits;
shared uint s_mostAt;
shared uint s_kinds;

void main()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        s_nanCount = 0u;
        s_infCount = 0u;
        s_ffCount  = 0u;
        s_firstAt  = 0xFFFFFFFFu;
        s_mostBits = 0u;
        s_mostAt   = 0xFFFFFFFFu;
        s_kinds    = 0u;
    }
    barrier();

    const uvec2 px = gl_GlobalInvocationID.xy;
    uint mostBits = 0u;
    uint idx = 0u;
    const bool inBounds = (px.x < pc.width && px.y < pc.height);
    if (inBounds)
    {
        const vec4 v = texelFetch(u_Input, ivec2(px), 0);
        idx = px.y * pc.width + px.x;

        bool hasNan = false;
        bool hasInf = false;
        float localMost = 0.0;

        if ((pc.channelMask & 1u) != 0u)
        {
            if (isnan(v.r))      hasNan = true;
            else if (isinf(v.r)) hasInf = true;
            else                 localMost = max(localMost, abs(v.r));
        }
        if ((pc.channelMask & 2u) != 0u)
        {
            if (isnan(v.g))      hasNan = true;
            else if (isinf(v.g)) hasInf = true;
            else                 localMost = max(localMost, abs(v.g));
        }
        if ((pc.channelMask & 4u) != 0u)
        {
            if (isnan(v.b))      hasNan = true;
            else if (isinf(v.b)) hasInf = true;
            else                 localMost = max(localMost, abs(v.b));
        }
        if ((pc.channelMask & 8u) != 0u)
        {
            if (isnan(v.a))      hasNan = true;
            else if (isinf(v.a)) hasInf = true;
            else                 localMost = max(localMost, abs(v.a));
        }

        // IEEE-754 non-negative floats preserve strict ordering as uint bits.
        mostBits = floatBitsToUint(localMost);
        atomicMax(s_mostBits, mostBits);

        uint kind = 0u;
        if (hasNan)
        {
            kind = KIND_NAN;
            atomicAdd(s_nanCount, 1u);
        }
        else if (hasInf)
        {
            kind = KIND_INF;
            atomicAdd(s_infCount, 1u);
        }
        else if (localMost > pc.threshold)
        {
            kind = KIND_FIREFLY;
            atomicAdd(s_ffCount, 1u);
        }

        if (kind != 0u)
        {
            atomicOr(s_kinds, kind);
            atomicMin(s_firstAt, idx);
        }
    }

    barrier();

    // Pick the exact top-left-most pixel that achieved the workgroup peak (race-free).
    if (inBounds && mostBits == s_mostBits && mostBits > 0u)
        atomicMin(s_mostAt, idx);

    barrier();

    if (gl_LocalInvocationIndex == 0u)
    {
        const uint base = pc.slot * SLOT_WORDS;
        if (s_nanCount > 0u) atomicAdd(u_Result.words[base + W_NAN_COUNT], s_nanCount);
        if (s_infCount > 0u) atomicAdd(u_Result.words[base + W_INF_COUNT], s_infCount);
        if (s_ffCount  > 0u) atomicAdd(u_Result.words[base + W_FF_COUNT],  s_ffCount);
        if (s_kinds    > 0u)
        {
            atomicOr(u_Result.words[base + W_KINDS], s_kinds);
            atomicMin(u_Result.words[base + W_FIRST_AT], s_firstAt);
        }
        if (s_mostBits > 0u)
        {
            atomicMax(u_Result.words[base + W_MOST_BITS], s_mostBits);
            // Pack top 9 magnitude bits (exponent + 1 mantissa bit) in bits 31..23
            // with pixel index (up to 4K: 3840*2160 < 2^23) in bits 22..0 so a single
            // 32-bit atomicMax is 100% race-free across workgroups without int64 atomics.
            const uint packedPeak = ((s_mostBits >> 22u) << 23u) | (s_mostAt & 0x7FFFFFu);
            atomicMax(u_Result.words[base + W_MOST_AT], packedPeak);
        }
    }
}
