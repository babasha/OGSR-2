// Scanned grass only. Two exact negative 24-bit integers carry UV13,
// octahedral normal 7+7, accessibility 5 and the broad-leaf bit.
// Reserve [-16777215,-8388608] on both axes, outside normal wrapping UVs.
bool isLeaf(vec2 uv) { return all(lessThanEqual(uv,vec2(-8388608.))); }
vec2 leafUV(vec2 uv) {
    if(!isLeaf(uv)) return uv;
    return (vec2(floatBitsToUint(uv)&8191u)+.5)/vec2(8192.,16384.);
}
vec4 leafFrame(vec2 uv,mat3 basis) {
    if(!isLeaf(uv)) return vec4(0.);
    uvec2 codes=(floatBitsToUint(uv)>>13u)&1023u;
    vec2 o=vec2(codes&127u)/63.5-1.;
    vec3 n=vec3(o,1.-abs(o.x)-abs(o.y));
    n.xy-=mix(vec2(-1.),vec2(1.),greaterThanEqual(n.xy,vec2(0.)))*max(0.,-n.z);
    uint a=(codes.x>>7u)|((codes.y>>7u)<<3u);
    float access=(float(a&31u)+.5)/32.;
    return vec4(normalize(basis*n), (a&32u)!=0u ? -access:access);
}

// Optional five-direction visibility in the exponents. Mantissas carry
// the same UV, octahedral normal and sky visibility in all raster passes.
float leafContact(vec2 uv,mat3 basis,vec3 toSun) {
    uvec2 e=(floatBitsToUint(uv)>>23u)&255u;
    if(!isLeaf(uv) || any(lessThan(e,uvec2(151))) || any(greaterThan(e,uvec2(182))))return 1.;
    uint bits=(e.x-151u)|((e.y-151u)<<5u);
    vec3 d=transpose(basis)*toSun;
    vec3 openSky=vec3((bits>>(d.x>=0.?0u:2u))&3u,(bits>>(d.z>=0.?4u:6u))&3u,(bits>>8u)&3u)/3.;
    vec3 weights=d.xzy*d.xzy;
    return dot(weights,openSky)/max(dot(weights,vec3(1.)),1e-8);
}
