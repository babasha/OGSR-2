// xrRenderVulkan - bare metal and glazed ceramic: one rule for level surfaces, props, doors
// and weapons (r_surface_reflect).
//
// The kind of a texture comes with its material (vk_name_traits.h). It only says what CAN be
// there; where it is, the texture's own gloss map says pixel by pixel. Rust, paint, wood and
// cloth on a metal object are coloured or have no gloss; mortar, chips and soot on tiles are
// darker than the tile in the gloss map. Those pixels keep the shading they had.
//
// #include after ddgi_receiver.glsl (gather, probes) and env_common.glsl (sky, EnvBRDFApprox).
#ifndef SURFACE_REFLECT_GLSL
#define SURFACE_REFLECT_GLSL

const uint SURFACE_METAL = 1u;
const uint SURFACE_GLAZE = 2u;

bool  mirrorGlaze  = false;
float mirrorAmount = 0.0;          // how much of this pixel is bare metal or glaze
float mirrorRough  = 1.0;
vec3  mirrorF0     = vec3(0.04);
vec3  mirrorWeight = vec3(0.0);    // the mirrored fraction of the light, for the rays
vec3  mirrorEnv    = vec3(0.0);    // and the light it was given here

#define SURF_SET       ENV_SET
#define SURF_B_TILES   43
#define SURF_B_RECORDS 44
#define SURF_ACCESS
#include "surface_record.glsl"

// colour = the texture, linear; gloss = its gloss map here; mean = the average of that map.
void surfaceMirror(uint kind, vec3 colour, float gloss, float mean,
                   inout vec3 albedo, inout float rough, inout vec3 f0, inout float spec)
{
    float m = 0.0;
    if (kind == SURFACE_GLAZE) {
        // The maps have the right picture at any brightness, so compare with their own mean.
        m = smoothstep(0.55, 0.85, gloss / max(mean, 1.0 / 255.0));
        mirrorGlaze = true;
        rough = mix(rough, 0.28, m);   // the scanned GlazedTile (hd_pbr/library.txt)
        // Colourless reflection over the untouched colour of the tile.
    } else if (kind == SURFACE_METAL) {
        vec3  c   = sqrt(max(colour, vec3(0.0)));
        float top = max(c.r, max(c.g, c.b));
        float sat = (top - min(c.r, min(c.g, c.b))) / (top + 0.15);
        m = smoothstep(0.18, 0.34, gloss) * (1.0 - smoothstep(0.22, 0.42, sat));
        // Metal mirrors in its own colour; half of the painted light stays, for the film of oxide
        // and dust that every metal here has. The gloss map is the authored strength of the
        // highlight: blued steel and black plastic differ in nothing else.
        vec3 tint = colour / max(max(colour.r, max(colour.g, colour.b)), 1e-3);
        f0 = mix(f0, clamp(max(albedo, tint * (0.02 + 0.04 * gloss)), 0.0, 0.9), m);
        albedo *= 1.0 - 0.5 * m;
        // Rolled sheet 0.55, polished steel 0.3: worldRoughness is made for plaster and wood.
        rough = mix(rough, clamp(0.62 - 0.65 * gloss, 0.26, 0.6), m);
    }
    spec = mix(spec, 1.0, m);
    mirrorAmount = m;
    mirrorRough  = rough;
    mirrorF0     = f0;
}

// A small source (lamp, torch, sun) in the surface, in units of its diffuse light: the caller
// multiplies by the same falloff, cookie and shadow. The colour of the metal is applied once,
// by surfaceTint.
float surfaceGlint(vec3 N, vec3 V, vec3 l)
{
    float nl = dot(N, l);
    if (mirrorAmount <= 0.0 || nl <= 0.0) return 0.0;
    vec3  H  = normalize(V + l);
    float nh = clamp(dot(N, H), 0.0, 1.0), lh = clamp(dot(l, H), 0.0, 1.0);
    float a  = max(mirrorRough * mirrorRough, 0.05);
    float a2 = a * a;
    // Metal is brushed and scratched: a long tail (GGX). Glaze is smooth: without the tail (Beckmann)
    // the highlight ends, or a torch would lay a white haze over the whole stove.
    float d  = nh * nh * (a2 - 1.0) + 1.0;
    float n2 = max(nh * nh, 1e-3);
    float lobe = mirrorGlaze ? exp((1.0 - 1.0 / n2) / a2) / (a2 * n2 * n2) : a2 / (d * d);
    float f0 = dot(mirrorF0, vec3(0.2126, 0.7152, 0.0722));
    float f  = f0 + (1.0 - f0) * pow(1.0 - lh, 5.0);
    return mirrorAmount * min(lobe * 0.25 / max(lh * lh, 0.1) * f, mirrorGlaze ? 1.0 : 2.0) * nl;
}
vec3 surfaceTint() { return mirrorF0 / max(dot(mirrorF0, vec3(0.2126, 0.7152, 0.0722)), 1e-4); }

// The light around the surface as it arrives along R, from what the frame already has.
//   indirect = the ambient light this pixel is shaded with (all occlusion inside)
//   probes   = view-relative geometry: it has no gather pixel of its own, ask the probes
// Scaling `indirect` by the ratio of two directions keeps every occlusion of the diffuse
// path: a dark corner has a dark reflection.
//
// This is the light that falls from a whole side, not what stands there. A smooth glaze shows
// the thing itself: a wall that returns a part of that light, and a window as the brighter
// side. Taken as is, it laid a white haze over tiles beside dark wallpaper. The lobe of metal
// is wide, and the light it takes from the diffuse part has to come back.
vec3 surfaceRoom(vec3 P, vec3 N, vec3 G, vec3 R, vec3 V, vec3 indirect, bool probes)
{
    const float wall = mirrorGlaze ? 0.22 : 1.0;      // glassEnv has the same number
    if (L.ddgi_params.x <= 0.0) return indirect * wall;
    vec3 n, r;
    if (probes) {
        n = ddgiSampleIrradiance(P, N, V, N);
        r = ddgiSampleIrradiance(P, N, V, R);
    } else if (L.ddgi_params.z > 0.0 && L.gather_params.y > 0.5) {
        float zv = dot(P - L.eye_pos.xyz, L.cam_dir.xyz);
        n = gatherUpsampleSH(gl_FragCoord.xy, zv, N, G);
        r = gatherUpsampleSH(gl_FragCoord.xy, zv, R, G);
    } else return indirect * wall;     // no direction in this preset's gather
    const vec3 lum = vec3(0.2126, 0.7152, 0.0722);
    vec3  side  = clamp(r / max(n, vec3(0.05 * dot(n, lum) + 1e-5)), 0.0, 1.6);
    float bright = dot(side, lum);
    return indirect * side * (mirrorGlaze ? wall * bright * bright : 1.0);
}

// Replaces the plain reflection of the metal/glaze share of the pixel.
//   around  = the ambient light at the surface, before any direction
//   skySeen = how much open sky the direction R sees, 0 in a room
//   sun     = sunlight that reaches the surface; lamps = the glints gathered by dynLights
//   specE   = the reflected fraction, taken off the diffuse by the caller
void surfaceReflect(vec3 N, vec3 V, vec3 room, vec3 around, float skySeen, vec3 sun, vec3 lamps,
                    inout vec3 spec, inout float specE)
{
    if (mirrorAmount <= 0.0) return;
    vec3 ab = EnvBRDFApprox(mirrorF0, mirrorRough, clamp(dot(N, V), 0.0, 1.0));
    // EnvBRDFApprox adds a white rim that a dark blued barrel does not have.
    if (!mirrorGlaze) ab = min(ab, 1.5 * mirrorF0);
    vec3 env = room;
    if (SPEC_IBL && L.ibl_params.x > 0.004 && skySeen > 0.0) {
        // Indoors the sky shows only as far as light really arrives (glassEnv).
        const vec3 lum = vec3(0.2126, 0.7152, 0.0722);
        vec3  R    = reflect(-V, N);
        float seen = clamp(dot(around, lum) / max(dot(skyAmbient(R), lum) * L.sky_params.y, 1e-4), 0.0, 1.0);
        env = mix(env, textureLod(uSkySpec, R, mirrorRough * L.ibl_params.z).rgb * L.ibl_params.y,
                  skySeen * seen * L.ibl_params.x);
    }
    vec3 mirror = ab * env;
    mirrorWeight = ab * mirrorAmount;
    mirrorEnv    = env;
    spec  = mix(spec, mirror, mirrorAmount)
          + (sun * surfaceGlint(N, V, normalize(-L.sun_dir.xyz)) + lamps) * surfaceTint();
    specE = mix(specE, clamp(dot(ab, vec3(1.0 / 3.0)), 0.0, 1.0), mirrorAmount);
}

// Asks for a ray (r_surface_rays) where the mirror can be seen: near, smooth, not lost in fog.
// Rust and dull metal keep the light above. toEye = from the surface to the eye, metres.
void surfaceAskRay(vec3 N, vec3 toEye, bool hud, float through)
{
    if (mirrorAmount <= 0.0 || surfHead.z == 0u) return;
    float z = -dot(toEye, L.cam_dir.xyz);
    vec3  w = mirrorWeight * through * (1.0 - smoothstep(16.0, 24.0, z));
    if (!mirrorGlaze) w *= 1.0 - smoothstep(0.42, 0.54, mirrorRough);
    if (max(w.r, max(w.g, w.b)) < 0.004) return;
    uvec2 px = uvec2(gl_FragCoord.xy);
    if (px.x >= surfHead.x || px.y >= surfHead.y) return;
    uint tile = px.y / SURF_TILE * surfHead.w + px.x / SURF_TILE;
    if (surfTile[tile] != surfHead.z) surfTile[tile] = surfHead.z;
    uint at   = px.y * surfHead.x + px.x;
    // The roughness is that of the highlights, wide on purpose. A person two metres from the tile
    // would melt in it, so the mirrored picture is sharper than the highlight of a lamp.
    float sharp = mirrorRough * (mirrorGlaze ? 0.55 : 0.8);
    uint word = surfWord(SurfaceRecord(N, z, sharp, mirrorGlaze, hud, w, mirrorEnv), surfHead.z);
    if (atomicMin(surfRecord[at].w, word) <= word) return;     // something nearer is there
    surfRecord[at].xyz = uvec3(surfPackNormal(N), surfPack9995(w), surfPack9995(mirrorEnv));
}
#endif
