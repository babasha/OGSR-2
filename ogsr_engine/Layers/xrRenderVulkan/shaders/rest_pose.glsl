#ifndef REST_POSE_GLSL
#define REST_POSE_GLSL
// THE WIND MOVES THE DRAWN LEAVES, BUT RAYS SEE THEIR REST POSE. A branch leaning
// away from the camera is drawn behind its own copy in the ray world. All rays from
// it then end on the back of that copy, and the crown gets black blots that stay
// for as long as the wind holds the branch there (26 Dec 2026). What is seen has
// nothing between itself and the camera, so a card found there, no farther than the
// wind can move one, is that copy: start in front of it. Surfaces with a normal tag
// do not sway. Without wind the reach is zero and nothing changes.
//
// Shared by the gather and the traced AO: both start rays from the drawn leaf.
//   wind    = CTreeManager::WindReach, metres
//   cutouts = the mask of leaf cards in the ray world, zero when they are not traced
//   bias    = how far a start stands off a surface
vec3 gatherRestPose(vec3 toCam, float z, vec3 P, float tag, float wind, uint cutouts, float bias)
{
    const float reach = min(wind, 0.5 * z);
    if (tag > 0.25 || reach <= 0.0) return P;
    vec2 bary;
    const RTHit card = rtTraceGeometry(P, toCam, 0.0, reach, cutouts, bary);
    return card.hit ? P + toCam * (card.dist + bias) : P;
}
#endif
