// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

#ifndef TERRAIN_WET_MATERIAL_GLSL
#define TERRAIN_WET_MATERIAL_GLSL
// Same channel order as the terrain splat and the four height textures.
// x absorption, y roughness of a thin water film, z broad sheen, w local fill.
vec4 terrainWetMaterial(vec4 weights, float height, float distanceToEye)
{
    float pores = dot(weights,vec4(0.89,0.19,0.71,0.54));
    float rough = dot(weights,vec4(0.46,0.15,0.34,0.27));
    float sheen = dot(weights,vec4(0.008,0.064,0.024,0.035));
    // Filter fine grains out before they can shimmer. The height field is
    // centred around 0.5. Raised grains break the film first as water drains.
    float relief = (1.0-smoothstep(5.0,18.0,distanceToEye)) *
                   (smoothstep(0.29,0.71,height)-0.5);
    float fill = dot(weights,vec4(0.18,1.06,0.87,0.66));
    return vec4(pores,rough+0.08*relief,sheen,fill*(1.0-0.60*relief));
}
#endif
