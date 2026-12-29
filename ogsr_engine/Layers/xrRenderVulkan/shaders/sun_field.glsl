// First blocker in light space.
#ifdef SUN_FOG
vec2 sunOrigin() { return SUN_CLIP.fogField.yz; }
float sunPitch() { return SUN_CLIP.fogField.w; }
int sunSide() { return int(SUN_CLIP.fogField.x); }
#else
vec2 sunOrigin() { return vec2(SUN_CLIP.level[1].w, SUN_CLIP.level[2].w); }
float sunPitch() { return SUN_CLIP.level[3].w; }
int sunSide() { return int(SUN_CLIP.level[0].w); }
#endif
int sunIndex(ivec2 xy) { return xy.y * sunSide() + xy.x; }

// Four nested squares, snapped to the coarsest grid. Finer levels replace
// covered cells and keep one bilinear footprint on both sides of each seam.
vec2 sunCentre() { return sunOrigin() + float(sunSide()) * sunPitch() * 0.5; }
ivec2 sunTile(int level) { return ivec2(level & 1, level >> 1) * (sunSide() / 2); }
float sunStep(int level) { return sunPitch() * float(1 << level) * 0.25; }

#ifndef SUN_RAYS
float fieldVisibility(vec2 delta, int level, float zReceiver)
{
    vec2 p = delta / sunStep(level) + float(sunSide()) * 0.25 - 0.5;
    int i = sunIndex(sunTile(level) + ivec2(p));
    vec4 z = uintBitsToFloat(uvec4(SUN_TABLE[i], SUN_TABLE[i+1],
                                   SUN_TABLE[i+sunSide()], SUN_TABLE[i+sunSide()+1]));
    vec4 lit = step(vec4(zReceiver), z);
    vec2 w = fract(p);
    return mix(mix(lit.x, lit.y, w.x), mix(lit.z, lit.w, w.x), w.y);
}

float nearSun(vec3 lp, float biasM)
{
    if (sunSide() == 0) return 1.0;
    vec2 d = lp.xy - sunCentre();
    float extent = max(abs(d.x), abs(d.y)) / sunStep(0);
    float radius = float(sunSide()) * 0.25 - 1.0;
    int level = int(extent >= radius) + int(extent >= radius*2.0) + int(extent >= radius*4.0);
    if (extent >= radius*8.0) return 1.0;
    float v = fieldVisibility(d, level, lp.z - biasM);
    float edge = radius - extent / float(1 << level);
    if (edge < 1.0 && level < 3)
        v = mix(fieldVisibility(d, level + 1, lp.z - biasM), v, edge);
    return v;
}
#endif
