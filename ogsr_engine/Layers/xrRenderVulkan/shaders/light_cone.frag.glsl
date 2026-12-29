#version 450
#extension GL_GOOGLE_include_directive : require
#include "light_atten.glsl"
// Source surface only. Fog and its shadows are integrated in the froxel grid.
layout(location=0) in vec2 vUV;
layout(location=0) out vec4 outColor;
layout(set=0,binding=0) uniform sampler2D uDepth;
layout(push_constant) uniform PC {
    vec4 camPos, camDir, camRightT, camTopT;
    vec4 pos, color, dir;
} pc;
void main()
{
    vec2 xy = vec2(2.0*vUV.x-1.0, 1.0-2.0*vUV.y);
    vec3 ray = pc.camDir.xyz + pc.camRightT.xyz * xy.x + pc.camTopT.xyz * xy.y;
    vec3 delta = pc.pos.xyz - pc.camPos.xyz;
    if (pc.color.w > 0.0 && pc.color.w <= 0.5) {
        // One glowing tube: pos its centre, dir.xyz half-axis, dir.w radius, color radiance.
        vec3 axis = 2.0 * pc.dir.xyz, from = pc.dir.xyz - delta;   // segment start -> eye
        float a = dot(ray,ray), b = dot(ray,axis), c = dot(axis,axis), d = dot(ray,from), e = dot(axis,from);
        float s = clamp((a*e - b*d) / max(a*c - b*b, 1e-8), 0.0, 1.0);
        float z = max((b*s - d) / a, 0.0);                         // view depth of the closest point
        float scene = pc.camDir.w / (texture(uDepth,vUV).r-pc.camPos.w);
        float r = pc.dir.w;
        if (z <= r || z - r > scene + 0.005) discard;
        float pixel = 2.0*z*length(pc.camTopT.xyz)/float(textureSize(uDepth,0).y);
        float coverage = clamp((r - length(from + ray*z - axis*s))/pixel + 0.5, 0.0, min(1.0, 2.0*r/pixel));
        if (coverage <= 0.0) discard;
        outColor = vec4(pc.color.rgb * coverage, 1.0);
        return;
    }
    float facing = -dot(pc.dir.xyz,ray);
    if (facing <= 0.0) discard;
    float z = -dot(pc.dir.xyz,delta)/facing;
    float scene = pc.camDir.w / (texture(uDepth,vUV).r-pc.camPos.w);
    if (z <= 0.0 || z > scene) discard;
    float r = pc.camRightT.w;
    float d = length(delta-z*ray);
    float pixel = 2.0*z*length(pc.camTopT.xyz)/float(textureSize(uDepth,0).y);
    float coverage = clamp((r-d)/pixel+0.5,0.0,1.0);
    if (coverage <= 0.0) discard;
    // Match the source RGB in engine units. No inverse-area gain.
    float profile = lampProfile(pc.dir.w, -dot(normalize(delta), pc.dir.xyz));
    outColor = vec4(pc.color.rgb * (profile*coverage), 1.0);
}
