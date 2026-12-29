// Binding 1 is instance-rate. Four affine rows with integer data in their spare lanes.
#extension GL_EXT_buffer_reference_uvec2 : require
layout(buffer_reference, std430, buffer_reference_align=4) readonly buffer SkyBytes {uint words[];};
layout(location=6) in uvec4 hdI;
layout(location=7) in uvec4 hdJ;
layout(location=8) in uvec4 hdK;
layout(location=9) in uvec4 hdC;
mat3 hdRotation() { return mat3(uintBitsToFloat(hdI.xyz),uintBitsToFloat(hdJ.xyz),uintBitsToFloat(hdK.xyz)); }
vec3 hdPosition(vec3 p) { return hdRotation()*p+uintBitsToFloat(hdC.xyz); }
float hdSky() {
    SkyBytes bytes=SkyBytes(uvec2(hdJ.w,hdK.w));
    uint i=uint(gl_VertexIndex)-bytes.words[0];
    return float((bytes.words[1u+(i>>2u)]>>((i&3u)*8u))&255u)/255.;
}
