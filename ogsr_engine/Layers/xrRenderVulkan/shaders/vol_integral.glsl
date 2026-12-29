// Integrated values end at the FAR face of each slice. Scatter and smoke
// are centre samples and must keep using Froxel_SliceFromViewZ instead.
// x: sampled W, y: blend from vacuum before the first stored endpoint.
vec2 volIntegralCoord(float z, float nearZ, float logFN, float count)
{
    float stepZ = max(logFN, 1e-4) / count;
    float layer = clamp(log2(max(z / nearZ, 1.0)) / stepZ, 0.0, count);
    // Interpolate the accumulated quantity in metres within each log slice.
    float end = floor(layer) + (exp2(fract(layer) * stepZ) - 1.0) / (exp2(stepZ) - 1.0);
    return vec2((max(1.0, end) - 0.5) / count, min(end, 1.0));
}
