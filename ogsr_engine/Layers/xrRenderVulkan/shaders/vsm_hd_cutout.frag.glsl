#version 450
#extension GL_GOOGLE_include_directive : require
#define HD_SET 1
#include "hd_coverage.glsl"
void main() { coverage(); }
