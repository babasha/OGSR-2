// Same 4x4 sample lattice for standalone and fused marking.
#define DDGI_B_CONSTS 0
#include "ddgi_common.glsl"
layout(std430, set = DDGI_SET, binding = 1) buffer Demand {
    uint args[9];
    uint slots[];
} demand;

void markReceiver(vec3 P)
{
    for (int c = 0; c < ddgi.casc.x; ++c) {
        float fade = ddgiCascadeFade(P, c);
        if (fade <= 0.0) continue;
        ivec3 cell = ivec3(floor(P / ddgiSpacing(c)));
        for (int i = 0; i < 8; ++i) {
            ivec3 corner = cell + (ivec3(i, i >> 1, i >> 2) & 1);
            if (!ddgiResident(corner, c)) continue;
            int gp = ddgiGlobalProbe(c, ddgiSlotIndex(ddgiAbsToSlot(corner)));
            atomicOr(demand.slots[ddgi.casc.y + (gp >> 5)], 1u << (gp & 31));
        }
        if (fade >= 1.0) break;
    }
}
