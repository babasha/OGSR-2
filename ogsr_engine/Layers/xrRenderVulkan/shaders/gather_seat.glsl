#ifndef GATHER_SEAT_GLSL
#define GATHER_SEAT_GLSL
// WHICH PIXEL OF ITS BLOCK A GATHER TEXEL STANDS ON.
// One texel answers for a block of up to 4x4 pixels, and it used to stand on the
// middle one always. The lit lip of a window sill is one or two pixels thick: the
// middle of a block met it in one row out of four, so the lip had its light there
// and the light of the dark wall in between, a row of white dots (26 Dec 2026).
// Where a block shows a second surface, neighbouring texels now take turns, in
// checkerboard order: one stands on the middle pixel, the next on the nearest pixel
// that faces elsewhere. Any 2x2 texels then hold both surfaces, moving or not.
// The trace and the resolve must agree on the place, so both ask here.
//
// Vertex normals are not turned towards the viewer in the G-buffer, hence abs.
// Below this the two directions are different surfaces, for the receiver as well.
const float SEAT_FACING = 0.8;

vec3 seatNormal(vec2 uv)
{
    const vec4 n = textureLod(uNormal, uv, 0.0);
    return n.a > 0.25 && dot(n.xyz - 0.5, n.xyz - 0.5) > 1e-6 ? normalize(n.xyz * 2.0 - 1.0) : vec3(0.0);
}

vec2 gatherSeat(ivec2 texel, vec2 middle)
{
    if (((texel.x + texel.y) & 1) == 0) return middle;
    const vec2  size = vec2(textureSize(uNormal, 0));
    const ivec2 n    = clamp(ivec2(size * pc.res.zw + 0.5), ivec2(1), ivec2(4));
    const ivec2 own  = ivec2(middle * size);
    const vec3  N    = seatNormal(middle);
    vec2  best = middle;
    float near = 1e9;
    for (int y = 0; y < n.y; ++y)
        for (int x = 0; x < n.x; ++x) {
            const ivec2 d = ivec2(x, y) - n / 2;
            const float far = float(d.x * d.x + d.y * d.y);
            if (far == 0.0 || far >= near) continue;
            const vec2 uv = (vec2(own + d) + 0.5) / size;
            if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) continue;
            const vec3 other = seatNormal(uv);
            if (dot(other, other) == 0.0 || abs(dot(other, N)) >= SEAT_FACING) continue;
            near = far;
            best = uv;
        }
    return best;
}
#endif
