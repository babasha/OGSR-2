// Wolf HD. Offset U identifies the two flexible leaves. Displace in bind
// space so coincident UV seam vertices follow the same fold in every pass.
void wolfCloth(inout mat4 S, uint bb, vec3 p, float u)
{
    if (pc.boneCount != 45u || u < 32. || u > 37.1) return;
    bool bag = u >= 36.;
    if (!bag && u > 33.1) return;
    float x = abs(p.x);
    bool arm = !bag && x > .275 && p.y > 1.26;
    bool leg = !bag && p.y < 1.02;
    uint a = arm ? (p.x > 0. ? 19u : 32u) : leg ? (p.x > 0. ? 1u : 5u) : 9u;
    vec3 axis = arm ? vec3(1,0,0) : vec3(0,1,0);
    float bend = smoothstep(.025,1.35,length(mat3(bones[bb+a])*axis-mat3(bones[bb+a+1u])*axis));
    float h = arm ? x : p.y;
    vec3 r = arm ? vec3(0,p.y-1.45,p.z) : vec3(p.x,p.y*0.,p.z);
    if (leg) r.x -= sign(p.x)*.15;
    if (bag) r.z -= .20;
    r /= max(.045,length(r));
    float freePart = arm ? smoothstep(.28,.37,h)*(1.-smoothstep(.61,.70,h)) :
        leg ? smoothstep(.16,.29,h)*(1.-smoothstep(.88,1.01,h)) :
        smoothstep(1.10,1.20,h)*(1.-smoothstep(1.42,1.53,h));
    float phase = h * (bag ? 68. : 87.) + 13.*p.z + 2.*sin(18.*p.x+11.*p.y);
    float fold = sin(phase + 1.6*bend) + .32*sin(phase*1.73-bend);
    S[3].xyz += mat3(S)*r*(freePart*bend*fold*(bag ? .004 : .007));
}
