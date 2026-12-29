#ifndef LAMP_TILES_GLSL
#define LAMP_TILES_GLSL
// Direct light of every lamp from one shadow ray per pixel (lamp_rays.comp).
//
//   light = sum L[i] * v[i]  +  L[j] * (V[j] - v[j]) / p[j]
//
// L[i] is the unshadowed light of lamp i, evaluated at the receiver this frame.
// v[i] is its visibility, remembered from earlier frames per 8x8 tile and
// blended between tiles, or their grid would show along a sharp shadow.
// j is the one lamp that got the ray, with probability p[j] and answer V[j].
// The mean is right for any v, so a stale v costs noise, never a leak. A tile
// that is wholly lit or wholly in shadow has no noise at all.
//
// Behind the cluster lists in clusterIndex, for a w x h frame:
//   w*h words              the record: (V-v)/p in the upper 24 bits, j below
//   tiles * LAMP_WORDS     v of lamps 0..LAMP_SLOTS-1, one byte each
//   LAMP_WORDS             the same around the eye, for the hands
const int LAMP_SLOTS = 32;
const int LAMP_WORDS = LAMP_SLOTS / 4;
const float LAMP_UNKNOWN = 0.5;   // v of a lamp without a slot or a history

int lampTiles(ivec2 extent) { return ((extent.x + 7) >> 3); }
int lampTileWord(ivec2 px, ivec2 extent)
{
    return extent.x * extent.y + ((px.y >> 3) * lampTiles(extent) + (px.x >> 3)) * LAMP_WORDS;
}
// Length of the shadow ray. A spot map began half a metre from the lamp, past its
// housing and the head that wears it, and so does the ray. Needs light_atten.glsl.
#ifdef LIGHT_ATTEN_GLSL
float lampRayLength(float dist, vec4 color, vec4 dir)
{
    return max(0.0, lampShadowLength(dist, color, dir) - (color.w > 0.5 ? 0.5 : 0.0));
}

// A fire shines from its whole flame: dir = radius, 100 + height of its middle above
// the light, half its height (FlameOf). Any point of it, from the light's position.
bool lampFlame(vec4 color, vec4 dir) { return color.w == 0.0 && dir.y > 50.0; }
vec3 lampFlamePoint(vec4 dir, vec3 u)
{
    float r = dir.x * sqrt(u.x), a = 6.2831853 * u.y;
    return vec3(r * cos(a), dir.y - 100.0 + dir.z * (2.0 * u.z - 1.0), r * sin(a));
}
#endif

int lampEyeWord(ivec2 extent)
{
    return extent.x * extent.y + ((extent.y + 7) >> 3) * lampTiles(extent) * LAMP_WORDS;
}

// v of lamp i < LAMP_SLOTS at pixel px. The ray and the receiver must agree on it
// to the bit. Needs clusterIndex; first = its first word behind the cluster lists.
float lampTileVisibility(int first, int i, ivec2 px, ivec2 extent)
{
    vec2 at = (vec2(px) + 0.5) / 8.0 - 0.5, f = fract(at);
    ivec2 tile = ivec2(floor(at)), last = ivec2(lampTiles(extent), (extent.y + 7) >> 3) - 1;
    precise vec4 c;
    for (int k = 0; k < 4; ++k) {
        ivec2 t = clamp(tile + ivec2(k & 1, k >> 1), ivec2(0), last);
        c[k] = float((clusterIndex[first + lampTileWord(t * 8, extent) + (i >> 2)] >> (8 * (i & 3))) & 255u) / 255.0;
    }
    precise float v = mix(mix(c.x, c.y, f.x), mix(c.z, c.w, f.x), f.y);
    return v;
}
#endif
