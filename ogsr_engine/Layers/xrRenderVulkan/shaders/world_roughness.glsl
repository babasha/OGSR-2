#ifndef WORLD_ROUGHNESS_GLSL
#define WORLD_ROUGHNESS_GLSL
// Material roughness. Used by BOTH the IBL/sun-spec term and the RR guide, from
// ONE definition on purpose: a guide that describes different roughness than the
// shading used is worse than no guide at all, and two copies of an expression
// this tunable would drift the first time either is touched. Walls (world_frag_body)
// and everything that moves (skinned.frag) read their gloss maps through it.
float worldRoughness(float matGloss, float glossScale)
{
    return clamp(0.85 - clamp(matGloss * glossScale, 0.0, 1.0) * 0.75, 0.1, 0.95);
}
// How much of the reflection the surface keeps. The gloss maps were authored as the strength
// of the highlight, not as its width: rubber, plaster, rust and wood have almost none, so the
// open sky must not lay a film over them; bare steel and polish keep it all. Water on top of
// the material is the caller's business.
float worldReflectance(float matGloss, float glossScale)
{
    return clamp(0.1 + 2.2 * clamp(matGloss * glossScale, 0.0, 1.0), 0.0, 1.0);
}
#endif
