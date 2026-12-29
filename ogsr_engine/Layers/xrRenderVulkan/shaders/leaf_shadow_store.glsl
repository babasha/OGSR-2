#include "leaf_transmission.glsl"
// D16 + full dynamic atlas address (low 22 bits are the bucket, high 3 the tag)
// + RGB454. Collisions with other pages fail closed. Do not infer leaf identity
// from a dynamic hit alone: the same atlas contains NPCs.
void storeLeaf(vec3 color) {
    vec3 tr=leafFilter(color);
    if(max(tr.g,tr.r)<.004) return;
    uint index=uint(gl_FragCoord.y)*8192u+uint(gl_FragCoord.x);
    uvec3 c=uvec3(round(clamp(tr*3.,0.,1.)*vec3(15,31,15)));
    uint bits=(uint(round(clamp(gl_FragCoord.z,0.,1.)*65535.))<<16)
        | ((index>>22)<<13) | (c.r<<9) | (c.g<<4) | c.b;
    atomicMin(leafPages[6144u+(index&4194303u)],bits);
}
