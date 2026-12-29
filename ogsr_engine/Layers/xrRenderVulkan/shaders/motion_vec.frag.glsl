#version 450
// Camera motion from complete opaque depth when early resolve did not run.
// Dynamic geometry initially gets camera motion. Later draws supply object motion.
// Clear depth uses a direction at infinity so camera rotation moves the sky.

#include "motion_vec_body.glsl"
