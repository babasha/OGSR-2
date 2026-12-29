#ifndef XR_GLASS_GLSL
#define XR_GLASS_GLSL
// One thin glass for every pane and vessel: HD house panes (hd_pane.frag), level windows
// (world_frag_body.glsl) and model glass -- bottles, tumblers, lamp chimneys, cabinet and
// vehicle panes (skinned.frag). A caller supplies the surface: position, normal, curvature,
// tint and where dirt gathers. What the glass does with light, and how old it looks, is here.
//
// Needs light_ubo, vsm_sample (with VSM_GRASS_DIRECT), shadow_common, sky_ambient and
// ddgi_receiver before it.

#ifdef GLASS_BACKDROP_BINDINGS
// The opaque scene and its depth, copied right before the glass is drawn.
layout(set = ENV_SET, binding = 40) uniform sampler2D uGlassScene;
layout(set = ENV_SET, binding = 41) uniform sampler2D uGlassDepth;
#endif

const float GLASS_IOR   = 1.5;
const float GLASS_WALL  = 0.003;    // bottle and tumbler wall, metres
const float GLASS_WEDGE = 0.009;    // unevenness of hand made panes, radians

// r_glass_refr: 0 = the background is not bent, 0.5 = physical.
float glassRefrScale() { return L.bump_params.w * 2.0; }

float glassFresnel(float cosine)
{
    return 0.04 + 0.96 * pow(1.0 - clamp(cosine, 0.0, 1.0), 5.0);
}
// One wall has two faces, and light bounces between them.
float glassWallFresnel(float cosine)
{
    float F = glassFresnel(cosine);
    return 2.0 * F / (1.0 + F);
}

// Largest curvature of the surface, 1/m, from how its normal turns across the pixel.
// Zero on a flat pane, 1/radius on a bottle. Call where derivatives are defined.
float glassCurvature(vec3 N, vec3 P)
{
    vec3 px = dFdx(P), py = dFdy(P), nx = dFdx(N), ny = dFdy(N);
    float E = dot(px, px), F = dot(px, py), G = dot(py, py);
    float det = E * G - F * F;
    if (det <= 1e-6 * E * G || det <= 0.0) return 0.0;
    float e = dot(nx, px), f = 0.5 * (dot(nx, py) + dot(ny, px)), g = dot(ny, py);
    float H = 0.5 * (e * G - 2.0 * f * F + g * E) / det;
    float K = (e * g - f * f) / det;
    return min(abs(H) + sqrt(max(H * H - K, 0.0)), 100.0);
}

// How far a ray is turned away from the axis by an empty round vessel: it crosses the
// front wall and the back wall, each between an outer circle and an inner one. Almost
// nothing through the middle, a lot near the silhouette. Radians.
float glassShellBend(float cosine, float curvature, float wall)
{
    float s = sqrt(max(1.0 - cosine * cosine, 0.0));
    float inner = min(s / max(1.0 - wall * curvature, 0.05), 0.995);
    float outer = min(s, inner);
    return 2.0 * max((asin(inner) - asin(inner / GLASS_IOR)) - (asin(outer) - asin(outer / GLASS_IOR)), 0.0);
}

// Reject a bilinear footprint that reaches foreground geometry or leaves the screen.
bool glassSafeFootprint(sampler2D depthTex, vec2 uv, float z)
{
    if (any(greaterThan(abs(uv - 0.5), vec2(0.499)))) return false;
    ivec2 b = ivec2(uv * textureSize(depthTex, 0) - 0.5);
    float d = min(min(texelFetch(depthTex, b, 0).r, texelFetch(depthTex, b + ivec2(1, 0), 0).r),
                  min(texelFetch(depthTex, b + ivec2(0, 1), 0).r, texelFetch(depthTex, b + 1, 0).r));
    return d > z;
}

// The opaque scene seen through the surface, from a copy taken before the glass.
//   bend  = how the view ray is turned, radians, world space, across the ray
//   Ix/Iy = dFdx/dFdy of the unit view ray, taken where derivatives are defined
//   solid = tinted glass: the sample is needed even where the ray is not turned
// The copy knows nothing of a glass already drawn behind this one, so a shift too small to
// notice must not wipe that glass out.
// rgb = the sample; a = how far it replaces the straight background: 0 leaves it to the blend.
vec4 glassBehind(sampler2D scene, sampler2D depthTex, vec3 P, vec3 Ix, vec3 Iy, vec3 bend, bool solid)
{
    // No copy yet this session: the binding still holds the 1x1 fallback.
    if (textureSize(depthTex, 0).x <= 1 || glassRefrScale() <= 0.0) return vec4(0.0);
    vec2  res  = vec2(textureSize(scene, 0));
    float dist = length(P - L.eye_pos.xyz);
    float z    = texelFetch(depthTex, ivec2(gl_FragCoord.xy), 0).r;
    float behind = clamp(L.cam_rightT.w / (z - L.cam_dir.w) - 1.0 / gl_FragCoord.w, 0.005, 40.0);
    // The nearer the background is to the glass, the less a turned ray moves on it.
    vec3 o = bend * (glassRefrScale() * behind / (dist + behind));
    float a = dot(Ix, Ix), b = dot(Ix, Iy), c = dot(Iy, Iy), d = dot(Ix, o), e = dot(Iy, o);
    float det = a * c - b * b;
    if (det <= 0.0) return vec4(0.0);
    vec2 shift = vec2(c * d - b * e, a * e - b * d) / det;      // pixels
    shift *= min(1.0, 0.2 * res.y / max(length(shift), 1e-4));
    vec2 uv = gl_FragCoord.xy / res;
    for (int i = 0; i < 2; ++i) {
        vec2 q = uv + shift / res;
        if (glassSafeFootprint(depthTex, q, gl_FragCoord.z))
            return vec4(textureLod(scene, q, 0.0).rgb, solid ? 1.0 : smoothstep(1.5, 6.0, length(shift)));
        shift *= 0.5;
    }
    return solid ? vec4(textureLod(scene, uv, 0.0).rgb, 1.0) : vec4(0.0);
}

vec3 glassSky(vec3 R, float rough)
{
    return L.ibl_params.x > 0.004
        ? textureLod(uSkySpec, R, rough * L.ibl_params.z).rgb * (L.ibl_params.y * L.ibl_params.x)
        : skyAmbient(R);
}

// The sun at the glass itself. The screen mask holds the shadow of whatever is behind the
// pane, and the cascades are only kept up to date without the VSM, so walk the VSM pages
// from the glass's own position. A page nobody asked for: trust the sky visibility.
float glassSunVis(vec3 P, float skyAccess)
{
    if (L.puddle_geo.w > 0.5) return skyAccess;
    if (L.shadow_params.w <= 0.5) return sunShadow(P);
    vec3 lp = (vsmCE.view * vec4(P, 1.0)).xyz;
    float nearLit = nearSun(lp, 0.10);
    vec2 luv; ivec2 page;
    int lvl = vsmSelect(lp.xy, vsmCE.level, luv, page);
    if (lvl < 0) return skyAccess * nearLit;
    for (; lvl < VSM_LEVELS; ++lvl) {
        vec2 t = (lp.xy - vsmCE.level[lvl].xy) / vsmCE.level[lvl].z * float(VSM_PAGES_AXIS);
        page = clamp(ivec2(floor(t)), ivec2(0), ivec2(VSM_PAGES_AXIS - 1));
        uint slot = vsmPageTableEnv[vsmPageIndex(lvl, page)];
        if (slot >= uint(VSM_MAX_PHYS_S)) continue;
        const vec2 dim = vec2(VSM_ATLAS_W_S, VSM_ATLAS_H_S);
        const float tp = 1.0 / float(VSM_PAGE_SIZE);
        vec2  base = leafPageBase(slot, uint(VSM_ATLAS_W_S)), uv;
        float z = (lp.z - vsmCE.zparams.x - 0.10) * vsmCE.zparams.y, depth, lit = 0.0;
        for (int i = 0; i < 4; ++i) {
            vec2 o = vec2(i & 1, i >> 1) * 1.5 - 0.75;
            if (!leafDepthTap(uVsmAtlasS, base, clamp(t - vec2(page) + o * tp, vec2(0.5 * tp), vec2(1.0 - 0.5 * tp)), dim, z, uv, depth))
                lit += 0.25;
        }
        return lit * nearLit;
    }
    return skyAccess * nearLit;
}

// True where all four pixels of the 2x2 quad say so. A pixel that glassLight's trade needs
// must not be discarded before it, or its neighbours read rubbish: drop whole quads first,
// single pixels at the end.
bool glassQuadAll(bool mine)
{
    float a = mine ? 1.0 : 0.0;
    float b = a - abs(dFdxFine(a)) > 0.5 ? 1.0 : 0.0;
    return b - abs(dFdyFine(b)) > 0.5;
}

// Light arriving on the two sides of the glass (x albedo = radiance of dirt on it), and what
// the probes see along the mirrored ray. k = how much of it the probes know.
// A probe lookup is by far the dearest part of the glass, and its answer hardly changes from
// one pixel to the next. So every pixel of a 2x2 quad makes one of the three lookups and
// they trade answers through derivatives: call it where the whole quad does.
struct GlassLight { vec3 front, back, room; float k; };
GlassLight glassLight(vec3 P, vec3 N, vec3 V, vec3 R, float skyAccess)
{
    GlassLight g;
    g.front = skyAmbient(N) * skyAccess + L.ambient.rgb;
    g.back  = skyAmbient(-N) * skyAccess + L.ambient.rgb;
    g.room  = vec3(0.0);
    g.k = 0.0;
    if (L.ddgi_params.x > 0.0) {
        g.k = clamp(L.ddgi_params.x * ddgiVolumeFade(P), 0.0, 1.0);
        ivec2 at   = ivec2(gl_FragCoord.xy) & 1;
        vec3  side = at == ivec2(1, 0) ? -N : N;
        vec3  mine = ddgiSampleIrradiance(P, side, V, at == ivec2(0, 1) ? R : side);
        vec3  dx = dFdxFine(mine), left = mine - dx * float(at.x), right = left + dx;
        vec3  dl = dFdyFine(left), front = left - dl * float(at.y);
        vec3  back = right - dFdyFine(right) * float(at.y);
        g.front = mix(g.front, max(front, vec3(0.0)), g.k);
        g.back  = mix(g.back, max(back, vec3(0.0)), g.k);
        g.room  = max(front + dl, vec3(0.0));
    }
    return g;
}

// What the glass mirrors along R: the sky where the direction is open, otherwise the room
// around the surface as the probe field sees it.
//   skyAccess = the surface's own sky visibility (baked hemi, object hemi, pane sky)
vec3 glassEnvFromSky(vec3 R, vec3 sky, float skyAccess, GlassLight g)
{
    float open = clamp(skyAccess, 0.0, 1.0) * smoothstep(-0.08, 0.08, R.y);
    if (g.k <= 0.0) return sky * open;
    const vec3 lum = vec3(0.2126, 0.7152, 0.0722);
    vec3  room = g.room;
    float here = dot(room, lum);
    // The field is dim where walls and roof stand in the way; the sky can only show
    // as far as light arrives from that side.
    float seen = clamp(here / max(dot(skyAmbient(R), lum), 1e-4), 0.0, 1.0);
    // Irradiance is a blurred hemisphere. A mirror shows the bright side brighter and the
    // dark side darker, or the glass turns into even grey plastic. Its small bright spots
    // are the lamps, added apart, so the rest is held below the average.
    float ratio = here / max(0.5 * dot(g.front + g.back, lum), 1e-5);
    room *= 0.22 * clamp(ratio * ratio, 0.15, 1.0);
    return mix(sky * open, mix(room, sky, open * seen * seen), g.k);
}

vec3 glassEnv(vec3 R, float rough, float skyAccess, GlassLight g)
{
    return glassEnvFromSky(R, glassSky(R, rough), skyAccess, g);
}

// ---- Age. No glass in the Zone is clean: a pale mineral film eaten through in blotches,
// runs washed down it, specks, and black grime along the frame. Everything is a function of
// a position fixed to the object (world for level panes, bind pose for models), y up.
float glassHash(ivec3 p)
{
    uvec3 q = uvec3(p) * uvec3(1597334677u, 3812015801u, 2798796415u);
    uint n = (q.x ^ q.y ^ q.z) * 1597334677u;
    n ^= n >> 15; n *= 2246822519u; n ^= n >> 13;
    return float(n >> 8) * (1.0 / 16777215.0);
}
float glassNoise(vec3 p)
{
    vec3 c = floor(p), f = p - c;
    ivec3 i = ivec3(c);
    f = f * f * (3.0 - 2.0 * f);
    vec4 a = vec4(glassHash(i), glassHash(i + ivec3(0,1,0)), glassHash(i + ivec3(0,0,1)), glassHash(i + ivec3(0,1,1)));
    vec4 b = vec4(glassHash(i + ivec3(1,0,0)), glassHash(i + ivec3(1,1,0)), glassHash(i + ivec3(1,0,1)), glassHash(i + 1));
    a = mix(a, b, f.x);
    a.xy = mix(a.xz, a.yw, f.y);
    return mix(a.x, a.y, f.z);
}
// One octave at `freq` per metre that fades to its mean before it can shimmer.
float glassOctave(vec3 p, vec3 freq, float px)
{
    float w = 1.0 - smoothstep(0.18, 0.5, max(freq.x, freq.y) * px);
    return w <= 0.0 ? 0.5 : mix(0.5, glassNoise(p * freq), w);
}
// Round spots of dried water, about one cell in six.
float glassSpecks(vec3 p, float freq, float px)
{
    float w = 1.0 - smoothstep(0.15, 0.5, freq * px);
    if (w <= 0.0) return 0.0;
    vec3 q = p * freq, c = floor(q);
    ivec3 i = ivec3(c);
    if (glassHash(i + 91) > 0.16) return 0.0;
    vec3 o = 0.35 + 0.3 * vec3(glassHash(i + 17), glassHash(i + 43), glassHash(i + 71));
    float d = length(q - c - o);
    return w * (1.0 - smoothstep(0.18, 0.30, d));
}
const mat3 GLASS_TURN = mat3(0.36, 0.48, -0.80, -0.80, 0.60, 0.0, 0.48, 0.64, 0.60);   // hides the noise lattice
struct GlassGrime { float cover; vec3 color; };
//   G = position fixed to the object, px = metres per pixel
//   amount = how much of the surface the film holds (0.5 = half eaten through)
//   low = 1 at the bottom of the pane, rim = 1 at the frame
GlassGrime glassGrime(vec3 G, float px, float amount, float low, float rim)
{
    vec3  T     = GLASS_TURN * G;
    float blot  = glassOctave(T, vec3(52.0), px) * 0.45 + glassOctave(T, vec3(140.0), px) * 0.32
                + glassOctave(T, vec3(390.0), px) * 0.23;
    float big   = glassOctave(T, vec3(2.7), px);
    float spot = glassOctave(T + 6.7, vec3(23.0), px);
    // Tall shapes keep y upright; the round ones push them off the lattice.
    vec3  W     = vec3(0.8 * G.x - 0.6 * G.z, G.y, 0.6 * G.x + 0.8 * G.z)
                + (blot - 0.5) * vec3(0.008, 0.15, 0.008) + (spot - 0.5) * vec3(0.010, 0.25, 0.010);
    float mid   = glassOctave(W + 3.7, vec3(19.0, 4.0, 19.0), px) * 0.5 + spot * 0.5;
    float run   = glassOctave(W + 2.1, vec3(34.0, 1.3, 34.0), px) * 0.40 + glassOctave(W, vec3(90.0, 3.5, 90.0), px) * 0.35
                + glassOctave(W + 1.3, vec3(230.0, 9.0, 230.0), px) * 0.25;
    float held  = amount + 0.45 * low + 0.25 * rim + 1.3 * (big - 0.5) + 0.9 * (mid - 0.5);
    float film  = smoothstep(-0.30, 0.30, held - 0.5 - (blot - 0.5) * 2.0 - (run - 0.5) * 2.2);
    // Always glass first: even the thickest film lets more than half of the view through.
    float cover = 0.03 + 0.07 * amount + (0.21 + 0.16 * low) * film;
    cover *= 0.55 + 0.9 * blot;
    cover *= 1.0 - 0.8 * smoothstep(0.52, 0.66, run) * smoothstep(0.25, 0.50, big + 0.3 * low);     // washed runs
    cover = max(cover, 0.4 * glassSpecks(T, 190.0, px));
    float black = rim * smoothstep(0.32, 0.62, glassOctave(T + 5.3, vec3(33.0), px) + 0.25 * low);
    float mud   = glassOctave(T + 9.1, vec3(6.1), px) * 0.5 + glassOctave(T + 2.9, vec3(27.0), px) * 0.3 + blot * 0.2;
    vec3  color = mix(vec3(0.175, 0.185, 0.18), vec3(0.095, 0.075, 0.05), 0.85 * smoothstep(0.40, 0.70, mud));
    color = mix(color * (0.6 + 0.8 * blot), vec3(0.025, 0.027, 0.018), black);
    GlassGrime g;
    g.cover = clamp(mix(cover, 0.65, black) * (L.pom_params5.y / 0.55), 0.0, 0.80);   // r_glass_opacity
    g.color = color;
    return g;
}
// The film scatters the light of both sides: a window glows in its dirt from the inside.
vec3 glassFilm(vec3 color, GlassLight g, vec3 N, vec3 sun, vec3 lamps)
{
    float s = dot(N, normalize(-L.sun_dir.xyz));
    return color * (0.75 * (g.front + sun * max(s, 0.0) + lamps) + 0.30 * (g.back + sun * max(-s, 0.0)));
}

// The sun mirrored in the pane; the caller applies its shadow.
float glassSunGlint(vec3 R)
{
    return pow(max(dot(R, normalize(-L.sun_dir.xyz)), 0.0), 1536.0) * 14.0;
}

// A lamp mirrored in the glass (light_shade.glsl's prop highlight hook).
float glassLampGlint(vec3 N, vec3 V, vec3 ld)
{
    float NoL = dot(N, ld);
    if (NoL <= 0.0 || dot(V, ld) < -0.9999) return 0.0;
    vec3  H = normalize(V + ld);
    float NoH = clamp(dot(N, H), 0.0, 1.0);
    const float a2 = 0.0004;            // a lamp is a small area, not a point
    float D = a2 / (3.14159265 * pow(NoH * NoH * (a2 - 1.0) + 1.0, 2.0));
    float spec = 3.14159265 * D * glassFresnel(clamp(dot(V, H), 0.0, 1.0)) / (4.0 * max(dot(N, V), 0.1));
    return min(spec * NoL, 6.0);
}

// Colour and coverage for the ordinary alpha blend over what the target already holds.
//   mirror   = light the glass itself sends back (environment x Fresnel, glints)
//   dirtCol  = lit colour of the dirt, dirt = its coverage
//   F        = Fresnel of the walls
//   tint     = what the walls let through; behind = glassBehind()
// Clean flat glass comes out nearly invisible: the background stays in the target.
vec4 glassBlend(vec3 mirror, vec3 dirtCol, float dirt, float F, vec3 tint, vec4 behind)
{
    float keep = (1.0 - dirt) * (1.0 - F);      // share of the background that gets through
    float a    = 1.0 - keep * (1.0 - behind.a);
    vec3  rgb  = mirror * (1.0 - 0.85 * dirt) + dirtCol * (dirt * (1.0 - F)) + behind.rgb * tint * (keep * behind.a);
    a = max(a, 0.004);
    return vec4(rgb / a, a);
}

#ifdef GLASS_BACKDROP_BINDINGS
// Many window textures are painted with a frame and thick stains, opaque in alpha. Others are
// plain pictures, opaque everywhere, and their alpha says nothing. The last mip tells which.
float glassMask(float meanAlpha) { return 1.0 - smoothstep(0.93, 0.985, meanAlpha); }
// For the level's plain pictures the frame is found while they load (vk_glass_frame.h).

struct GlassSurface {
    vec3  P, N;         // world position, shading normal
    vec3  I, Ix, Iy;    // unit view ray and its screen derivatives
    float curv;         // glassCurvature()
    float px;           // metres per pixel
    vec3  G;            // position fixed to the object
    float skyAccess;
    vec4  texel;        // the surface's own texture; alpha = how dirty the artist made it
    float mask;         // glassMask() of that texture
    float frame;        // painted frame, for a texture whose own alpha does not tell
    bool  tinted;       // bottle glass, else clear
    bool  plain;        // no age: first-person glass, visors and cloaks. Only the texture.
    bool  bend;         // false where the copy of the scene does not match (first person)
};
// Level windows and model glass, for the alpha blend. lamps = diffuse light of the dynamic
// lamps on N, glints = their highlights.
vec4 glassShade(GlassSurface s, vec3 lamps, vec3 glints)
{
    vec3  V = -s.I;
    vec3  N = dot(s.N, V) < 0.0 ? -s.N : s.N;
    float NoV = clamp(dot(N, V), 0.0, 1.0);
    vec3  R = reflect(s.I, N);
    bool  vessel = s.curv > 4.0;
    float F = glassWallFresnel(NoV);
    if (vessel) F = 1.0 - (1.0 - F) * (1.0 - F);        // the far wall mirrors too

    vec3 sun = L.sun_color.rgb * glassSunVis(s.P, s.skyAccess);
    GlassLight g = glassLight(s.P, N, V, R, s.skyAccess);
    vec3 mirror = glassEnv(R, 0.06, s.skyAccess, g) * F + glints + sun * glassSunGlint(R);

    // Bottles and tumblers stand on y = 0 of their model: a thick base with dregs in it.
    float base = vessel ? (1.0 - smoothstep(0.006, 0.024, s.G.y)) * step(-0.005, s.G.y) : 0.0;
    GlassGrime dirt;
    float solid = 0.0;                                  // painted frame
    if (s.plain) {
        dirt.cover = min(s.texel.a, L.pom_params5.y);
        dirt.color = s.texel.rgb;
    } else {
        // Dust settles on shoulders; washed glass stays clearer than a window.
        float low = vessel ? max(base, 0.45 * smoothstep(0.2, 0.8, N.y)) : 0.2;
        dirt = glassGrime(s.G, s.px, (vessel ? 0.42 : 0.38) + 0.4 * (s.texel.a - 0.5) * s.mask, low, 0.0);
        if (vessel) {
            // Nobody washes a bottle here: dust lies on the shoulders, rain has dried in rings
            // and runs down the sides, silt has settled at the bottom. The patches between
            // stay clear, so it still reads as glass.
            vec3  T    = GLASS_TURN * s.G;
            float rough = glassOctave(T + 4.4, vec3(38.0), s.px) * 0.6 + glassOctave(T, vec3(150.0), s.px) * 0.4;
            float run  = glassOctave(s.G + 8.1, vec3(120.0, 7.0, 120.0), s.px);
            float silt = (1.0 - smoothstep(0.010, 0.050, s.G.y - 0.035 * (rough - 0.4))) * step(-0.005, s.G.y);
            float ring = (1.0 - smoothstep(0.0, 0.004, abs(s.G.y - 0.075 - 0.012 * (rough - 0.5)))) * smoothstep(0.35, 0.55, rough);
            float dust = smoothstep(0.40, 0.60, 0.55 * rough + 0.45 * run + 0.30 * low);
            dirt.color = mix(dirt.color * 1.25, vec3(0.15, 0.115, 0.07), max(silt, 0.6 * ring));
            dirt.cover = clamp(dirt.cover + (0.42 * dust + 0.55 * silt + 0.30 * ring) * (L.pom_params5.y / 0.55), 0.0, 0.75);
        }
        solid = mix(s.frame, smoothstep(0.85, 0.98, s.texel.a), s.mask);
        float picture = 0.7 * (1.0 - s.mask);                               // a photo of a window
        dirt.color = mix(mix(dirt.color, s.texel.rgb, 0.35), s.texel.rgb, max(solid, picture));
        dirt.cover = max(dirt.cover, max(solid, 0.45 * (1.0 - s.mask)));
    }
    // Thin walls barely colour what passes; a bottle of green glass does.
    vec3 tint = pow(s.tinted ? vec3(0.70, 0.86, 0.58) : vec3(0.975, 0.992, 0.982), vec3((1.0 + 2.0 * base) / max(NoV, 0.2)));

    vec4 behind = vec4(0.0);
    if (s.bend) {
        // Turned by the walls of a vessel, and a little by the unevenness of a flat pane.
        vec3 across = N - s.I * dot(N, s.I);
        across = dot(across, across) > 1e-8 ? normalize(across) : vec3(0.0);
        vec3 bend = across * glassShellBend(NoV, s.curv, GLASS_WALL);
        vec3 T = normalize(cross(abs(N.y) < 0.95 ? vec3(0, 1, 0) : vec3(1, 0, 0), N)), B = cross(N, T);
        vec2 q = vec2(dot(T, s.G), dot(B, s.G));
        bend += (T * sin(q.x * 23.0 + q.y * 7.0) + B * cos(q.y * 19.0 - q.x * 9.0))
              * (0.5 * GLASS_WEDGE * (1.0 - smoothstep(2.0, 8.0, s.curv)));
        behind = glassBehind(uGlassScene, uGlassDepth, s.P, s.Ix, s.Iy, bend, s.tinted);
    }
    vec3 film = glassFilm(dirt.color, g, N, sun, lamps);
    if (solid > 0.0) {
        // Painted wood and metal: lit from this side only, and no mirror.
        vec3 lit = g.front + sun * max(dot(N, normalize(-L.sun_dir.xyz)), 0.0) + lamps;
        film   = mix(film, dirt.color * lit, solid);
        mirror *= 1.0 - 0.8 * solid;
        F      *= 1.0 - 0.8 * solid;
    }
    return glassBlend(mirror, film, dirt.cover, F, tint, behind);
}
#endif
#endif
