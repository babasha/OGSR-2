#version 450
// Keep motion written by the depth prepass. Reconstruct the remaining pixels
// from depth before SSAO reads the field.
#define MV_PREPASS
#include "motion_vec_body.glsl"
