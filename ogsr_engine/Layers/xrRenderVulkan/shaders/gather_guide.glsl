// Where the light of a dark room comes from is often tiny: the housing next to
// a lamp, a strip of sun on a window reveal. A cosine ray finds such a patch
// once in many frames, and the filter then draws that one hit as a square.
// Every pixel keeps the position of one bright hit. Next frame it and its
// neighbours aim a ray there. A proposal only: every ray still traces the real
// scene, and the mixture density keeps the average unchanged.
#ifndef GATHER_GUIDE_GLSL
#define GATHER_GUIDE_GLSL

// xyz = the hit, w = its running energy and the mean light of the pixel.
layout(rgba32f, set = 0, binding = 26) uniform readonly image2D uGuide;
layout(rgba32f, set = 0, binding = 27) uniform writeonly image2D outGuide;

const int   kGuides = 12;
const float kGuideReach = 0.5;   // 1 - cos of the widest angle around a hit
const float kGuideDecay = 0.9;

float unitFloat(uint r) { return float(wrcMix(r)>>8u)*(1.0/16777216.0); }

struct Guides {
    vec4 lobe[kGuides];     // xyz = direction, w = angular core (1 - cos)
    vec3 at[kGuides];
    float energy[kGuides];
    float total;            // of energy
    float mean;
};

void storeGuide(ivec2 p, vec3 at, float energy, float mean)
{
    vec4 v = vec4(at, uintBitsToFloat(packHalf2x16(min(vec2(energy,mean),vec2(60000.0)))));
    imageStore(outGuide, p, v);
    if (replicate) {
        imageStore(outGuide, p + ivec2(1,0), v);
        imageStore(outGuide, p + ivec2(0,1), v);
        imageStore(outGuide, p + ivec2(1,1), v);
    }
}

Guides loadGuides(ivec2 px, vec3 P, vec3 N, uint seed)
{
    ivec2 size = imageSize(uGuide);
    ivec2 own = px;
    vec4 clip = pc.prevVP * vec4(P,1.0);
    if (clip.w > 0.05) own = ivec2((0.5 + vec2(0.5,-0.5)*clip.xy/clip.w) * vec2(size));
    Guides g;
    g.total = g.mean = 0.0;
    float seen = 0.0;
    for (int k = 0; k < kGuides; ++k) {
        ivec2 q = own;
        if (k > 0) {
            uint r = wrcMix(seed + uint(k));
            // Mostly near neighbours and a few far ones, so a find spreads quickly.
            float reach = k >= kGuides-1-kGuides/6 ? 24.0 : 6.0;
            q += ivec2(round((vec2(r & 65535u, r >> 16u)/65535.0*2.0-1.0)*reach));
        }
        q = clamp(q, ivec2(0), size-1);
        vec4 v = imageLoad(uGuide,q);
        vec2 e = unpackHalf2x16(floatBitsToUint(v.w));
        vec3 to = v.xyz - P;
        float d2 = max(dot(to,to),1e-4);
        vec3 axis = to*inversesqrt(d2);
        // Half a cache cell: nothing finer can be told apart.
        float core = max(0.125*0.125/d2, 0.03*0.03);
        g.lobe[k] = vec4(axis, 0.5*min(core,1.0));
        g.at[k] = v.xyz;
        g.energy[k] = e.x*smoothstep(0.0,0.05,dot(N,axis));
        g.total += g.energy[k];
        if (e.y > 0.0) { g.mean += e.y; seen += 1.0; }
    }
    g.mean /= max(seen,1.0);
    return g;
}

int pickGuide(Guides g, float pick)
{
    int k = 0;
    pick *= g.total;
    while (k < kGuides-1 && pick >= g.energy[k]) pick -= g.energy[k++];
    return k;
}

vec3 guideDirection(vec4 l, float u, float turn)
{
    float m = u*kGuideReach*l.w / (kGuideReach + l.w - u*kGuideReach);
    vec3 t = normalize(cross(abs(l.y) < 0.95 ? vec3(0,1,0) : vec3(1,0,0),l.xyz));
    float a = 6.28318530718*turn;
    return normalize(l.xyz*(1.0-m) + sqrt(max(0.0,m*(2.0-m)))*(cos(a)*t + sin(a)*cross(l.xyz,t)));
}

// Ratio of the guided density to the cosine hemisphere.
float guideRatio(Guides g, vec3 d, float cosine)
{
    float sum = 0.0;
    for (int k = 0; k < kGuides; ++k) {
        vec4 l = g.lobe[k];
        vec3 e = d - l.xyz;
        float m = 0.5*dot(e,e);   // 1 - cos without the cancellation
        if (m <= kGuideReach) sum += g.energy[k] * l.w*(kGuideReach+l.w)/(kGuideReach*(m+l.w)*(m+l.w));
    }
    return 0.5*sum/(g.total*max(cosine,1e-6));
}

#endif
