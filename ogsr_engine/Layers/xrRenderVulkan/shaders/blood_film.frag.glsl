#version 450
#extension GL_GOOGLE_include_directive : require
// Blood on a surface (vk_wallmarks.cpp), r_blood 1. A layer of an absorbing liquid over a
// pixel that is already lit:
//  * it dims what the pixel under it sends back, by Beer-Lambert, colour by colour. That light
//    carries the sun, the lamps, the bounce and every shadow already, and a thin smear lets
//    the wall show through red while a thick one is almost black;
//  * its cells scatter a small share of the same light back;
//  * while it is wet, a mirror film adds the sky and small glints.
// Out = own + destination * through (dual source blend).
#define ENV_SET 2
#define VSM_SET 2
#define CLUSTER_SET 2
#define VSM_GRASS_DIRECT
#include "light_ubo.glsl"
#include "vsm_sample.glsl"
#include "cluster_lights.glsl"
#include "shadow_common.glsl"
#include "env_common.glsl"
#include "ddgi_receiver.glsl"
#include "world_variants.glsl"
#define GLASS_BACKDROP_BINDINGS
#include "glass.glsl"            // the film is a smooth liquid: Fresnel, lamp glints and the sky as on glass
#define SKINNED_PROP_LIGHT
vec3 propHighlights = vec3(0.0);
// The film lies on a rough wall, not on a flat pane: it breaks the mirrored light into small spots.
// Only the core of the glass glint stays, its wide faint skirt would veil a mark in pale pink.
float bloodGlint(vec3 N, vec3 V, vec3 ld)
{
    float g = glassLampGlint(N, V, ld) / 6.0;       // 6 is where the glass glint is capped
    return 0.3 * g * g * g * g;
}
float propLampSpec(vec3 N, vec3 wp, vec3 ld) { return bloodGlint(N, normalize(L.eye_pos.xyz - wp), ld); }
#include "light_shade.glsl"

const float GLINT_MIN = 0.001;
layout(location = 0) in vec4 fragColor;   // r = life left, g = sky the place sees, b = how much the material soaks up,
                                          // a = a run and its number, or from 0.5 how much of the mark gets here
layout(location = 1) in vec2 fragUV;
layout(location = 3) in vec3 worldPos;

layout(set = 0, binding = 0) uniform sampler2D texSampler;

layout(location = 0, index = 0) out vec4 outOwn;
layout(location = 0, index = 1) out vec4 outThrough;

// Can any lamp near this pixel throw its light into the eye? Directions only; what it is worth and
// whether it is in shadow is left to dynLights, for the few pixels that say yes.
bool lampInFilm(vec3 N, vec3 V)
{
    if (L.cluster_params.w <= 0.5) return L.counts.x > 0.5;
    int ci  = clusterOfFragment(worldPos, L.eye_pos.xyz, L.cam_dir.xyz, gl_FragCoord.xy, L.ao_params.xy, L.cluster_params, L.cluster_params2);
    int per = int(L.cluster_params2.w), n = int(clusterGrid[ci]);
    for (int k = 0; k < n; ++k)
        if (bloodGlint(N, V, normalize(clusterLights[clusterIndex[ci * per + k]].pos.xyz - worldPos)) > GLINT_MIN) return true;
    return false;
}

// A run down a wall, on a strip with v from its start to its full length. The head goes fast at first
// and slower as the blood thickens; it is a bead, and behind it the track drains and narrows.
// Its height is that of the middle of the mark, so the two dry together and no seam shows inside.
vec4 bloodRun(vec2 uv, float number, float age)
{
    float head  = 1.0 - exp(-14.0 * age);
    float back  = head * 0.97 - uv.y;             // behind the head, share of the length
    if (back <= 0.0) return vec4(0.0);
    float bead  = exp(-pow((back - 0.03) / 0.025, 2.0));
    float mid   = 0.22 * sin(uv.y * 9.0 + number * 1.7) + 0.10 * sin(uv.y * 23.0 + number * 3.1);
    float wide  = (mix(0.55, 0.38, uv.y) + 0.20 * bead) * sqrt(clamp(back / 0.03, 0.0, 1.0));
    float x     = (uv.x * 2.0 - 1.0 - mid) / max(wide, 1e-3);
    float dome  = max(1.0 - x * x, 0.0);
    return vec4(1.0, 0.0, 0.0, dome > 0.0 ? 0.30 + 0.65 * smoothstep(0.0, 0.35, dome) : 0.0);
}

void main()
{
    float age  = 1.0 - fragColor.r;
    float soak = fragColor.b;
    // A mark on a body has the share it has spread in the whole eights of u, 1..255.
    float body = floor((fragUV.x + 4.0) / 8.0);
    vec2  uv   = vec2(fragUV.x - 8.0 * body, fragUV.y);
    float reach = clamp((fragColor.a * 255.0 - 128.0) / 127.0, 0.0, 1.0);
    vec4  t    = fragColor.a > 0.5 ? texture(texSampler, uv) : bloodRun(uv, fragColor.a * 255.0, age);

    // Made at load (BuildBloodFilm): r = height over the wall, 0 at the rim, g = how dark it was
    // painted, a = shape. The colour is never painted, it comes from the depth.
    float cover = smoothstep(0.30, 0.95, t.a);
    vec2  rim   = min(uv, 1.0 - uv);
    cover *= smoothstep(0.0, 0.03, min(rim.x, rim.y));
    // It does not melt away while you look: the last third of the life takes it off.
    cover *= smoothstep(0.0, 0.35, fragColor.r);
    float swell = t.r, deep = t.g;
    float hole  = 0.0;
    if (body > 0.5) {
        // Where the body turns away the mark ends in its own drops and tongues, not along a triangle.
        cover *= smoothstep(0.10, 0.70, reach + 2.4 * (swell - 0.5) * reach * (1.0 - reach));
        // The stain spreads from the wound, downwards first, and the thin places fill last.
        vec2  from  = (uv - 0.5) * 2.0;
        if (from.y > 0.0) from.y *= 0.7;
        float turn  = atan(from.y, from.x);          // cloth never drinks in an even circle
        float uneven = 1.0 + 0.20 * sin(2.0 * turn + 0.7) + 0.13 * sin(5.0 * turn + 9.0 * length(from)) + 0.07 * sin(13.0 * turn - 14.0 * length(from));
        float when  = 0.85 * length(from) * uneven + 0.25 * (1.0 - swell);
        float front = 1.9 * (body - 1.0) / 254.0;
        cover *= smoothstep(when, when + 0.18, front);
        // The hole the bullet left, some 8 mm with torn edges.
        float mpu = length(vec2(length(dFdx(worldPos)), length(dFdy(worldPos)))) / max(length(vec2(length(dFdx(uv)), length(dFdy(uv)))), 1e-6);
        float r   = length(uv - 0.5) * mpu, a = atan(uv.y - 0.5, uv.x - 0.5);
        float torn = 0.0040 * (1.0 + 0.18 * sin(3.0 * a + 1.0) + 0.12 * sin(7.0 * a));
        float soft = max(0.0008, 0.7 * max(length(dFdx(worldPos)), length(dFdy(worldPos))));
        hole = (1.0 - smoothstep(torn - soft, torn + soft, r)) * min(1.0, 0.005 / soft) * step(0.5, fragColor.a);
    }
    // Thin places dry first: the rim and the drops are brown while the middle is still wet.
    float dry   = smoothstep(0.05, 0.55, age * (1.0 + 1.2 * (1.0 - swell)));
    // Wet blood runs together, clear at the rim and deep in the middle; dried, it is an even crust.
    float thick = cover * mix(mix(0.30, 1.60, swell) * mix(0.5, 1.0, deep),
                              mix(0.85, 2.00, deep) * mix(0.6, 1.0, swell), dry);
    vec3 px = dFdx(worldPos), py = dFdy(worldPos);
    float hx = dFdx(swell), hy = dFdy(swell);
    if (min(rim.x, rim.y) < 0.0 || max(cover, hole) < 0.004) discard;

    // Grooves and ridges of the surface, read off the picture under the mark: a groove is darker than
    // its surroundings a few millimetres away. Blood fills it and leaves the ridge bare.
    vec2  slope = vec2(0.0);
    vec3  bare  = vec3(0.0);
    // The picture is fresh only round the marks within 6 m (vk_wallmarks.cpp).
    float near  = textureSize(uGlassScene, 0).x > 1 ? 1.0 - smoothstep(3.5, 5.0, distance(worldPos, L.eye_pos.xyz)) : 0.0;
    if (near > 0.0) {
        // Nothing under the mark: a hole or a rag cut out by the picture of the cloth. It cannot hang in the air.
        float under = L.cam_rightT.w / (texelFetch(uGlassDepth, ivec2(gl_FragCoord.xy), 0).r - L.cam_dir.w);
        if (under - 1.0 / gl_FragCoord.w > 0.05) discard;
        const vec3 lum = vec3(0.2126, 0.7152, 0.0722);
        float mpp = max(length(px), length(py));                      // metres per pixel
        float r   = clamp(0.006 / max(mpp, 1e-5), 1.0, 8.0);
        ivec2 c = ivec2(gl_FragCoord.xy), hi = textureSize(uGlassScene, 0) - 1;
        ivec2 ox = ivec2(int(r + 0.5), 0);
        float e  = 1e-4;
        bare = texelFetch(uGlassScene, c, 0).rgb;
        float m  = log2(dot(bare, lum) + e);
        float a  = log2(dot(texelFetch(uGlassScene, clamp(c - ox.xy, ivec2(0), hi), 0).rgb, lum) + e);
        float b  = log2(dot(texelFetch(uGlassScene, clamp(c + ox.xy, ivec2(0), hi), 0).rgb, lum) + e);
        float u  = log2(dot(texelFetch(uGlassScene, clamp(c - ox.yx, ivec2(0), hi), 0).rgb, lum) + e);
        float d  = log2(dot(texelFetch(uGlassScene, clamp(c + ox.yx, ivec2(0), hi), 0).rgb, lum) + e);
        // The edge of a light is a step, not a groove: only what both neighbours agree on counts.
        float groove = max(min(a, b), min(u, d)) - m, ridge = m - min(max(a, b), max(u, d));
        float seen = near * (1.0 - smoothstep(0.002, 0.006, mpp));
        thick *= 1.0 + seen * mix(1.0, 0.35, dry) * (clamp(groove, 0.0, 1.2) - 0.35 * clamp(ridge, 0.0, 1.0));
        slope = clamp(vec2(b - a, d - u), -1.0, 1.0) * (seen * 0.0006 / (2.0 * r));   // metres of height per pixel
    }

    vec3 V = normalize(L.eye_pos.xyz - worldPos);
    vec3 N = normalize(cross(px, py));
    if (dot(N, V) < 0.0) N = -N;

    // Wet and red at first, brown and dull once the water has gone and the iron has oxidised.
    // Cloth and soil draw it in and hold only so much: light comes back from the soaked threads
    // themselves, so folds and weave stay readable however much was spilt.
    const float HOLD = 0.55;
    thick = mix(thick, HOLD * (1.0 - exp(-thick / HOLD)), soak);
    vec3 through = exp(-2.0 * mix(vec3(1.45, 4.6, 4.8), vec3(2.2, 3.4, 4.2), dry) * thick);

    // The cells scatter a few percent back, soaked cloth more: its threads stay on top. The surface under
    // the mark is already lit by the sun, the lamps and the bounce, with every shadow that falls here, so
    // this is a share of its light and not a light of its own: blood is never brighter than its place.
    // Taken from the picture without marks, or many hits in one spot would multiply down to black.
    float wet   = smoothstep(0.6, 1.0, soak);
    vec3  share = mix(mix(vec3(0.045, 0.0026, 0.0022), vec3(0.0070, 0.0040, 0.0030), dry),
                      mix(vec3(0.130, 0.0060, 0.0050), vec3(0.0300, 0.0170, 0.0120), dry), wet) * (1.0 - through);
    vec3  own   = bare * (share * near);
    through    += share * (1.0 - near);
    own        *= 1.0 - hole;
    through    *= 1.0 - 0.97 * hole;

    // The film stands in beads and rims: its own surface leans where the layer gets thinner.
    float film = (1.0 - dry) * (1.0 - soak) * smoothstep(0.15, 0.6, thick);
    if (film > 0.01) {
        const float HEIGHT = 0.0012;    // metres, the deepest part of a splash
        vec3 r1 = cross(py, N), r2 = cross(N, px);
        float det = dot(px, r1);
        vec3 grad = (r1 * (hx * HEIGHT + slope.x) + r2 * (hy * HEIGHT + slope.y)) * (sign(det) / max(abs(det), 1e-12));
        // Beads smaller than the pixel would only sparkle.
        grad *= min(1.0, 0.5 / max(length(grad), 1e-6)) * (1.0 - smoothstep(0.002, 0.007, max(length(px), length(py))));
        vec3 Nf = normalize(N - grad);

        // The sky in it, where the place sees any. Seen flat, the slopes of a rough surface face the eye
        // more than its plane does: the film never turns into the even mirror that still water is.
        float F = 0.12 * film * glassFresnel(max(dot(Nf, V), 0.6));    // the ridges hide most of it
        GlassLight g;
        g.front = g.back = g.room = vec3(0.0); g.k = 0.0;
        own += glassEnv(reflect(-V, Nf), 0.35, fragColor.g, g) * F;
        through *= 1.0 - F;

        // Sun and lamps, only where the film can throw them into the eye: a small spot.
        vec3  toSun = normalize(-L.sun_dir.xyz);
        float s = bloodGlint(Nf, V, toSun);
        if (s > GLINT_MIN) {
            float vis = (L.puddle_geo.w > 0.5) ? fragColor.g
                      : (L.shadow_params.w > 0.5) ? vsmSunShadow(gl_FragCoord.xy * L.ao_params.xy) : sunShadow(worldPos + N * 0.05);
            own += L.sun_color.rgb * (film * s * vis);
        }
        if (lampInFilm(Nf, V)) {
            dynLights(worldPos, Nf);        // fills propHighlights on the way
            own += film * propHighlights;
        }
    }

    // What is under it has its share of the distance fog.
    float fog = clamp(length(worldPos - L.eye_pos.xyz) * L.fog_params.w + L.fog_params.x, 0.0, 1.0);
    outOwn     = vec4(own * (1.0 - fog), 1.0);
    outThrough = vec4(mix(through, vec3(1.0), fog), 1.0);
}
