#version 450
// Separable 9-fetch gaussian blur for the bloom chain (R4 bloom_filter port).
// Run twice: horizontal (dir = (1,0)) then vertical (dir = (0,1)).

layout(set = 0, binding = 0) uniform sampler2D uSrc;

layout(push_constant) uniform PC {
    vec4 dir;   // xy = blur direction in texels ((1,0) or (0,1))
} pc;

layout(location = 0) out vec4 outColor;

// A bright point exposed the square cutoff of the old +/-4 kernel.
// Match its variance, sigma^2 = 2 * sum(i*i*w[i]) = 2.85405.
// Normalized exp(-i*i/(2*sigma^2)), i=-8..8. Linear filtering combines
// adjacent taps at their centroid, keeping nine reads per axis.
const vec4 weights = vec4(0.3153737181, 0.0631169588, 0.0033892460, 0.0000473539);
const vec4 offsets = vec4(1.37155087, 3.22682469, 5.12707331, 7.06736763);

void main()
{
    vec2 sz = vec2(textureSize(uSrc, 0));
    vec2 uv = gl_FragCoord.xy / sz;
    vec2 step = pc.dir.xy / sz;
    vec3 acc = texture(uSrc, uv).rgb * 0.2361454464;
    for (int i = 0; i < 4; ++i) {
        vec2 delta = step * offsets[i];
        acc += (texture(uSrc, uv + delta).rgb + texture(uSrc, uv - delta).rgb) * weights[i];
    }
    outColor = vec4(acc, 1.0);
}
