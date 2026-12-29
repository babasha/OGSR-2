#include "hash_uint.glsl"
// Weighted reservoir of one light. Use the upper 24 bits for the uniform draw.
bool takeLamp(float weight, inout float total, uint key)
{
    total += weight;
    return (float(key >> 8u) + 0.5) / 16777216.0 * total < weight;
}
