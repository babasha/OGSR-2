// HDM2 patch shape. The three low nibbles of each T/B word carry a
// 12-bit signature and four UNORM3 weights. Preserve the high nibbles,
// both UV fractions, lightmap, normal and sky. Untagged = legacy unity.
uint hdNibbles(uvec3 b) {
    return (b.x&15u) | ((b.y&15u)<<4u) | ((b.z&15u)<<8u);
}
vec4 hdPatchWeights(uint b) {
    return vec4((uvec4(b)>>uvec4(0,3,6,9))&7u)/7.;
}
vec4 hdPatchShape(uvec3 t, uvec3 b) {
    return hdNibbles(t)==0xd52u ? hdPatchWeights(hdNibbles(b)) : vec4(1.);
}
