#ifndef XR_HASH_UINT
#define XR_HASH_UINT
uint wrcMix(uint x)
{
    // Murmur-style finaliser (Wang/xxhash constants). Cheap and, unlike a plain
    // multiply-shift, it spreads the LOW bits — which is all we use, since the
    // slot index is a mask of the bottom log2(capacity).
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
#endif
