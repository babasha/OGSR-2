// SunTiles in vk_vsm.cpp. Each bit spans one metre in both axes.
const int sunWidth = 128;
const float sunSlope = tan(radians(0.265));
int sunWord(ivec2 p) { return p.y * (sunWidth / 32) + (p.x >> 5); }
#ifdef SUN_READ_TILES
bool possibleSunHit(vec2 xy)
{
    ivec2 p = ivec2(floor(xy - sunOrigin()));
    if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, ivec2(sunWidth)))) return true;
    return (tiles[sunWord(p)] & (1u << uint(p.x & 31))) != 0u;
}
#endif
