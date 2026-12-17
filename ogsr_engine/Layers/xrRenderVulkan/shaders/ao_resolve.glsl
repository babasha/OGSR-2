#include "ao_filter.glsl"
layout(location=0) out vec4 visibility;
layout(set=0, binding=0) uniform sampler2D uDepth;
layout(set=0, binding=10) uniform sampler2D uDirection;
layout(set=0, binding=11) uniform sampler2D uResolved;
layout(push_constant) uniform PC {
    vec4 camDir, camRightT, camTopT, zp, res, dbg, temporal, filterParams;
} pc;

#ifdef AO_CONTACT
float resolveContact(vec2 uv, float z, vec3 N, float visibility, float confidence, float spread);
#endif

void main()
{
    vec2 uv = gl_FragCoord.xy / vec2(textureSize(uDepth, 0));
    vec2 pos = uv * pc.res.xy - 0.5;
    ivec2 base = ivec2(floor(pos));
    vec2 fraction = fract(pos);
    float z = clamp(pc.zp.y / (textureLod(uDepth, uv, 0.0).r - pc.zp.x), 0.0, 10000.0);
    vec3 N = surfaceNormal(uv);
    vec4 sum = vec4(0.0);
    float total = 0.0;
#ifdef AO_CONTACT
    float darkest = 1.0, lightest = 0.0;
#endif
    // Work from actual extents (including odd viewport dimensions). Reject
    // unrelated surfaces instead of bleeding dark silhouettes onto the sky.
    for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1);
        ivec2 q = clamp(base + offset, ivec2(0), ivec2(pc.res.xy) - 1);
        vec2 a = texelFetch(uResolved, q, 0).rg;
        vec4 d = texelFetch(uDirection, q, 0);
        vec2 bilinear = mix(1.0 - fraction, fraction, vec2(offset));
        float dz = abs(a.g - z) / max(0.015, z * 0.015);
        float w = bilinear.x * bilinear.y * exp2(-dz) * normalWeight(N, decodeGuide(d.a));
        sum += vec4(a.r, d.xyz) * w;
        total += w;
#ifdef AO_CONTACT
        darkest = min(darkest, a.r);
        lightest = max(lightest, a.r);
#endif
    }
    vec4 result = total > 1e-4 ? sum / total : vec4(1.0, 0.0, 0.0, 0.0);
#ifdef AO_CONTACT
    result.r = resolveContact(uv, z, N, result.r, total, lightest - darkest);
#endif
    // UNORM8 stores a signed offset with exact zero at code 128.
    visibility = vec4(result.r, (128.0 + 127.0 * clamp(result.gba * pc.dbg.z, -1.0, 1.0)) / 255.0);
}
