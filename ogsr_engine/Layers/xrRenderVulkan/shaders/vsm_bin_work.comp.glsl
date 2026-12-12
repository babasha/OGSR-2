#version 450
// One lane per grass type. Scan the live counts from the previous grass generation.
// offsets[t]..offsets[t+1] is a contiguous span of 64-instance groups.
layout(local_size_x=32) in;
layout(binding=0) readonly buffer Clear { uint drawClear[]; };
layout(binding=1) readonly buffer Counts { uint indirect[]; };
layout(binding=2) writeonly buffer Args { uint args[]; };
layout(push_constant) uniform Push { uint clusters, types, section; } pc;
shared uint prefix[32];
void main()
{
    uint t = gl_LocalInvocationIndex;
    uint count = t < pc.types ? min(indirect[5u*t+1u], pc.section) : 0u;
    prefix[t] = (count + 63u) / 64u;
    barrier();
    for (uint d=1u; d<32u; d*=2u) {
        uint add = t >= d ? prefix[t-d] : 0u;
        barrier();
        prefix[t] += add;
        barrier();
    }
    args[7u+t] = prefix[t];
    if (t == 0u) {
        args[0] = drawClear[1] == 0u ? 0u : pc.clusters;
        args[1] = 1u; args[2] = 1u;
        args[3] = prefix[31]; args[4] = 1u; args[5] = 1u;
        args[6] = 0u;
    }
}
