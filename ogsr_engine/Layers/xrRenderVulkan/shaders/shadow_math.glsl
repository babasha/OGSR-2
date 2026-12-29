// xrRenderVulkan - shadow sampling MATHS with no descriptor-set dependencies.
//
// Split out of shadow_common.glsl so stages that own a private descriptor set
// (vol_inject.comp reads its own `Vol` UBO + set-0 cascades, not the shared
// Lighting UBO) can share the same code instead of copying it. Everything here
// is a pure function of its arguments — no globals, no bindings — so it is safe
// to include from ANY stage at ANY set layout.
//
// Anything that touches `L` or a named sampler belongs in shadow_common.glsl.
#ifndef SHADOW_MATH_GLSL
#define SHADOW_MATH_GLSL

// Cube projection uses ShadowMap::kPointNear, including the window taps.
float pointNear = 0.01;   // near plane of the cube being read
// A tube lamp has color.w = -(3 + angle + 256 * cone + 16384 * reach in cm): the direction
// across the tube it opens to, its reflector cone (63 = none) and the size of its assembly.
// dir.w = -(tube radius mm + 32 * rim depth 5 mm + 2048 * half width cm + 131072 * end gap cm).
float lampTubeReach(float w) { return w < -2.5 ? floor((-w - 3.0) / 16384.0) * 0.01 : 0.0; }
// Its cube starts past its own tubes and housing.
void setPointNear(float w) { float reach = lampTubeReach(w); pointNear = reach > 0.0 ? reach : 0.01; }
float pointLinZ(float depth, float range)
{
    float n = pointNear;
    float f = max(range, 1.0);
    return n * f / max(f - depth * (f - n), 1e-4);
}

// One face texel for cubes. For spots taper the old 8 cm over the
// first four metres instead of detaching contact shadows near the lens.
float lampShadowRef(float z, float slope)
{
    return z - min(0.08, slope * z);
}

// Perspective depth -> LINEAR eye depth for the spot/point projections. The
// compare must happen in linear metres: a constant NDC bias is worth centimetres
// near the lamp but METRES near the far plane (light leaked through fences a few
// metres past a parked headlight). n = ComputeSpotVPFor's near plane.
float spotLinZ(float zndc, float f)
{
    const float n = 0.5;
    return n * f / max(f - zndc * (f - n), 1e-4);
}

// Bilinear-weighted PCF tap on a manual-compare map: textureGather fetches the
// 2x2 quad, each texel is COMPARED, then the binary results blend with the
// bilinear weights -> smooth gradient with no texel stair-stepping.
float cascTap(sampler2D smap, vec2 uv, float ref)
{
    vec2 sz = vec2(textureSize(smap, 0));
    vec2 t  = uv * sz - 0.5;
    vec2 f  = fract(t);
    vec4 d  = textureGather(smap, (floor(t) + 1.0) / sz, 0);  // w=(0,0) z=(1,0) x=(0,1) y=(1,1)
    vec4 c  = step(vec4(ref), d);                             // 1 = lit
    return mix(mix(c.w, c.z, f.x), mix(c.x, c.y, f.x), f.y);
}

#endif // SHADOW_MATH_GLSL
