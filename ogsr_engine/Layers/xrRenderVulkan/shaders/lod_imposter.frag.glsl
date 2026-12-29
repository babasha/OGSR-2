#version 450
#extension GL_GOOGLE_include_directive : require
// xrRenderVulkan — LOD imposter fragment shader.
// Sample the level_lods atlas, alpha-test the billboard cutout and light it as the crowns it stands for
// (tree.frag): the atlas is plain colour, level_lods_nm holds the normal under each texel and, in alpha,
// how much of the sky that texel sees past the rest of the tree.

layout(set = 0, binding = 0) uniform sampler2D uAtlas;
layout(set = 0, binding = 1) uniform sampler2D uAtlasN;

// The vertex stage's. tint.w = the crossfade band, fog_color.w = the mean group radius, the rest of tint and fog_* is free.
layout(push_constant) uniform PC {
    mat4 mViewProj;
    vec4 tint;
    vec4 fog_color;
    vec4 fog_params;
    vec4 eye_pos;
} pc;

#include "lod_dither.glsl"   // the crossfade noise -- shared with the crown mesh (tree.frag / tree_r1.frag)
#define ENV_SET 2
#define VSM_SET 2
#include "light_ubo.glsl"     // 10-10: the env set (set 2, vk_LODManager) -- L + the sky cubes for nx_fog
#define VSM_GRASS_DIRECT
#include "vsm_sample.glsl"
#include "shadow_common.glsl"
#include "sky_ambient.glsl"
#include "nx_fog.glsl"       // 10-10: the fog fades into the sky behind (r_fog_sky)
#include "leaf_transmission.glsl"
#include "foliage_light.glsl"

layout(location = 0) in vec2 vUV;
layout(location = 1) in vec4 vColor;
layout(location = 2) in vec3 vWPos;
layout(location = 3) in vec4 vGI;

layout(location = 0) out vec4 outColor;

void main()
{
    vec4 d = texture(uAtlas, vUV);
    vec4 nm = texture(uAtlasN, vUV);
    vec3 px = dFdx(vWPos), py = dFdy(vWPos);
    vec2 ux = dFdx(vUV), uy = dFdy(vUV);
    if (d.a < 0.5)
        discard;
    // nfs23: R1 crossfade as a dither (interleaved gradient noise) -- vColor.a = billboard opacity in the band
    // The crown mesh keeps exactly the complementary pixels (tree.frag / tree_r1.frag) -- same lodDither().
    if (vColor.a < 0.999) {
        if (lodDither() >= vColor.a) discard;
    }

    // The picture's own axes: along its u, up against its v, and out of it toward the eye.
    vec3 view = normalize(L.eye_pos.xyz - vWPos);
    float s = ux.x * uy.y < ux.y * uy.x ? -1.0 : 1.0;
    vec3 T = normalize((px * uy.y - py * ux.y) * s), B = normalize((py * ux.x - px * uy.x) * s);
    vec3 F = cross(T, B);
    if (dot(F, view) < 0.0) F = -F;
    vec3 m = nm.xyz * 2.0 - 1.0;
    vec3 n = dot(m, m) > 2.0 ? F : normalize(T * m.x - B * m.y - F * m.z);   // white: the level has no normals

    // tree.frag for a crown; hemi is the openness of the whole tree, nm.a that of the texel inside it.
    float hemi = vColor.r * 2.0;
    float dyn; vec3 thru;
    float sunSh = L.shadow_params.w > 0.5 ? sampleLeafShadow(vWPos, 0.0, dyn, thru) : sunShadow(vWPos);
    vec3 sun = L.sun_color.rgb * (hemi * 0.88 * sunSh) * crownSun(d.rgb, vWPos, view, n, 0.0);
    vec3 ambient = mix(skyAmbientUp() * (hemi * L.sky_params.y), vGI.rgb * mix(1.0, hemi, L.ddgi_params.y), vGI.w) * 0.75
                 + L.ambient.rgb * (1.0 - L.ddgi_params.w / max(L.ddgi_params.x, 1e-4) * vGI.w);
    vec3 col = d.rgb * (ambient * mix(0.5, 1.0, nm.a) + sun * nm.a);

    // Distance fog (R4), the one of tree.frag.
    float fog = clamp(length(vWPos - L.eye_pos.xyz) * L.fog_params.w + L.fog_params.x, 0.0, 1.0);
    // 10-10 r_fog_sky: a fogged billboard on a hill is the sky behind it, not a grey cutout popping in as the camera turns
    if (fog > 0.0) col = mix(col, (L.fog_sky.w > 0.0) ? nxFogColor(vWPos, fog) : L.fog_color.rgb, fog);

    outColor = vec4(col, 1.0);
}
