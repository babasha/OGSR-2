// Offline diffuse daylight integral at the same visible surfaces as Gather.
// Binding 11 reads resolved L0. Binding 21 is private to this dispatch.
// No probe, screen, aperture, history or radiance-cache lookup on a path.
#include "gather_capture.glsl"
layout(std430,set=0,binding=21) buffer Comparison { ReferencePixel pixels[]; };

#ifdef GI_LAMPS
vec3 reflectedLamp = vec3(0.0);
vec2 emission = vec2(0.0);
#endif

float referenceRandom(inout uint state)
{
    state += 0x9e3779b9u;
    return float(wrcMix(state)>>8u)*(1.0/16777216.0);
}

vec3 referenceDirection(vec3 n, inout uint state)
{
    vec3 t = normalize(cross(abs(n.y)<0.95 ? vec3(0,1,0) : vec3(1,0,0),n));
    float phi = 2.0*PI*referenceRandom(state);
    float u = referenceRandom(state);
    return normalize((cos(phi)*t+sin(phi)*cross(n,t))*sqrt(u)+n*sqrt(1.0-u));
}

#ifndef REF_BOUNCES
#define REF_BOUNCES 4
#endif
vec3 daylightPath(vec3 p, vec3 d, float nearT, inout uint state, bool given)
{
    vec3 n = d;
    vec3 value = vec3(0.0);
    vec3 weight = vec3(1.0);
    // REF_BOUNCES secondary surfaces (4), then one final segment to the environment.
    for (int i=0; i<=REF_BOUNCES; ++i) {
        if (i > 0 || !given) d = referenceDirection(n,state);
        vec2 uv;
        // r_gi_escape: the same reach as the renderer's continued misses.
        float reach = (int(wrc.params4.z) & 4) != 0 ? max(pc.camDir.w, wrc.params4.y) : pc.camDir.w;
        RTHit h = rtTraceGeometry(p,d,nearT,reach,0x03u,uv);
        if (!h.hit) {
            value += weight * ddgiSkyRadiance(d);
            break;
        }
        if (i == REF_BOUNCES) break;
        // Lambertian BRDF / cosine sampling PDF cancels the cosine and pi.
#ifdef GI_LAMPS
        // Sensitivity only. No emission is fed to either lighting result.
        vec4 material = rtAlbedoTab[min(rtAttributes(h.prim).x,uint(rtAlbedoTab.length()-1))];
        if (material.w >= 0.0 && material.z == 1.0) {
            float y = dot(weight,vec3(0.2126,0.7152,0.0722));
            emission.x += y;
            for (int j=0; j<ddgi.casc.z; ++j)
                if (distance(h.pos,rtLight[3*j].xyz) < 1.0) { emission.y += y; break; }
        }
#endif
        weight *= rtHitAlbedo(h.prim,uv,h.dist);
#ifdef GI_LAMPS
        // Flat list, no page mask or shadow distance cap. Start at the
        // first secondary surface, never at the camera receiver.
        vec3 lamp = weight * rtShadeLights(h.pos,h.nrm,ddgi.casc.z,1e30,0.0,-1);
        reflectedLamp += lamp;
        value += lamp;
#endif
        value += weight * ddgi.sunColor.rgb * rtDirectSun(h,ddgi.sunDir.xyz,ddgi.sunDir.w);
        n = h.nrm;
        p = h.pos + n*0.003;
        nearT = 0.001;
    }
    return value;
}

vec3 daylightPath(vec3 p, vec3 n, float nearT, uint state)
{
    return daylightPath(p,n,nearT,state,false);
}

#ifdef GI_AIR
#include "air_reference.glsl"
#endif

void referenceSurface(vec2 uv, out vec4 origin, out vec4 normal)
{
    origin = normal = vec4(0.0);
    if (texture(uDepth,uv).r >= 0.9999) return;
    vec4 c = fetchPos(uv);
    vec3 v = -normalize(c.xyz);
    vec3 n = reconNormal(uv,c,v);
    float tag = texture(uNormal,uv).a;
    bool surface = tag>0.27 && tag<0.77;
    if (surface && dot(n,v)<0.65) n = gatherSurfaceNormal(uv,c,v,n);
    float local = surface ? (1.0-smoothstep(0.12,0.42,clamp((tag-0.30)/0.45,0.0,1.0)))
                           *(1.0-smoothstep(8.0,16.0,c.w)) : 0.0;
    vec3 p = pc.camPos.xyz+c.xyz+mix(n*(pc.zp.w+c.w*0.002),
        (n+v)*(min(pc.zp.w,0.006)+c.w*0.0005),local);
    vec3 offset = abs(p-vec3(pc.res.xy,pc.camRightT.w));
    float safe = pc.camTopT.w;
    if (c.w<=0.0 || c.w>=pc.camPos.w*0.75 ||
        max(offset.x,max(offset.y,offset.z))>=safe-min(4.0,0.25*safe)) return;
    p = gatherOriginClear(v, c.w, p, n, pc.camPos.y + c.y);
    p = gatherRestPose(v, c.w, p, tag, pc.wind.x, uint(pc.params.y) & 2u, pc.zp.w);
    origin = vec4(p,NEAR);
    normal = vec4(n,c.w);
}

// Scalar version of ddgi_receiver.glsl gatherUpsample. Compare three
// depth weights on the same four taps and exactly the same visible point.
vec3 receiverKernels(vec2 uv, float z)
{
    ivec2 size = imageSize(outGather);
    vec2 t = uv*vec2(size)-0.5;
    vec2 f = fract(t);
    vec3 sum = vec3(0.0), weights = vec3(0.0);
    for (int i=0; i<4; ++i) {
        ivec2 o = ivec2(i&1,i>>1);
        vec4 tap = imageLoad(outGather,clamp(ivec2(floor(t))+o,ivec2(0),size-1));
        float base = (o.x==0 ? 1.0-f.x : f.x)*(o.y==0 ? 1.0-f.y : f.y);
        float d = abs(tap.a-z)/max(z,0.1);
        vec3 w = base * vec3(1.0,exp(-16.0*d),exp(-64.0*d));
        sum += w * dot(tap.rgb,vec3(0.2126,0.7152,0.0722));
        weights += w;
    }
    return mix(vec3(sum.x),sum/max(weights,vec3(1e-4)),greaterThan(weights,vec3(1e-4)));
}

// Match a full-resolution depth texel even on partial edge cells.
vec2 receiverUV(uint id, ivec2 px)
{
    uint seed = wrcMix(id ^ 0xab35e7b1u);
    float x = referenceRandom(seed);
    float y = referenceRandom(seed);
    vec2 extent = vec2(textureSize(uDepth,0));
    return (floor((vec2(px)+vec2(x,y))*pc.res.zw*extent)+0.5)/extent;
}

#ifndef GI_STAGES
// RL01 (r_gi_patch 7): light on a facet tilted 30 degrees away from the visible
// surface, towards +t, -t, +b and -b. A normal map asks exactly this of Gather.
// The path tracer answers with the mean radiance over the part of the tilted
// cosine lobe above the surface, so a uniform field reads the same everywhere
// and the differences are direction alone. Gather answers with the receiver's
// own reconstruction (ddgi_receiver.glsl gatherUpsampleSH, k = 1), no upsampling.
const float RELIEF_SIN = 0.5, RELIEF_COS = 0.8660254;

void reliefFrame(vec3 n, out vec3 t, out vec3 b)
{
    t = normalize(cross(abs(n.y)<0.95 ? vec3(0,1,0) : vec3(1,0,0),n));
    b = cross(n,t);
}

vec4 reliefGather(ivec2 px, vec3 n)
{
    const vec3 luma = vec3(0.2126,0.7152,0.0722);
    vec3 t, b;
    reliefFrame(n,t,b);
    ivec2 size = imageSize(outGather);
    vec3 l0 = imageLoad(outGather,px).rgb;
    vec4 value = vec4(dot(l0,luma));
    if (imageSize(outSH).y < size.y*3) return value;
    for (int c=0; c<3; ++c) {
        vec3 d = imageLoad(outSH,ivec2(px.x,px.y+c*size.y)).xyz;
        d *= min(1.0,l0[c]/max(length(d),1e-6));
        vec2 s = RELIEF_SIN*luma[c]*vec2(dot(d,t),dot(d,b));
        value += vec4(s.x,-s.x,s.y,-s.y);
    }
    return value;
}

void measureRelief(uint id, uint start, ivec2 px, vec4 from, vec3 n)
{
    vec3 t, b;
    reliefFrame(n,t,b);
    vec4 field = vec4(0.0);
    if (pc.prevVP[0].w > 7.5) {
        // RL02 (r_gi_patch 8): the same two bands, fed by the path tracer. What
        // it misses is the representation's own limit, not noise or the cache.
        for (uint i=0u; i<8u; ++i) {
            uint state = wrcMix(id ^ wrcMix(start+i+0x51ed27u));
            vec3 d = referenceDirection(n,state);
            float light = dot(daylightPath(from.xyz,d,from.w,state,true),vec3(0.2126,0.7152,0.0722));
            vec2 s = (8.0/3.0)*RELIEF_SIN*vec2(dot(d,t),dot(d,b));
            field += light*0.125*(1.0+vec4(s.x,-s.x,s.y,-s.y));
        }
    } else field = reliefGather(px,n);
    pixels[id].gather = start == 0u ? field : mix(pixels[id].gather,field,8.0/float(start+8u));
    for (uint i=0u; i<8u; ++i) {
        uint state = wrcMix(id ^ wrcMix(start+i+1u));
        // Uniform over the hemisphere: a cosine PDF would divide by the angle
        // to the surface and leave the grazing half of the lobe all noise.
        float phi = 2.0*PI*referenceRandom(state);
        float z = referenceRandom(state);
        float r = sqrt(max(0.0,1.0-z*z));
        vec2 s = RELIEF_SIN*r*vec2(cos(phi),sin(phi));
        vec4 lobe = max(vec4(0.0),RELIEF_COS*z+vec4(s.x,-s.x,s.y,-s.y));
        vec3 d = normalize(r*cos(phi)*t+r*sin(phi)*b+z*n);
        float light = dot(daylightPath(from.xyz,d,from.w,state,true),vec3(0.2126,0.7152,0.0722));
        // 2 pi / pi for the PDF and the lobe, over the lobe's visible part.
        vec4 value = lobe*(light*2.0/(0.5*(1.0+RELIEF_COS)));
        if ((i&1u)==0u) pixels[id].evenSum += value;
        else pixels[id].oddSum += value;
    }
}

// CB01 (r_gi_patch 9 with r_shade_debug 1): the colour a ray finds on the visible
// surface against the colour the frame shades it with. Game and path tracer read
// the same table, so comparing them with each other cannot show a wrong colour.
// gather = last frame's albedo view, evenSum/oddSum = ray albedo close / far mip,
// w = texture slot and alpha tag of the material.
void measureAlbedo(uint id, vec2 uv, vec4 from, vec3 n)
{
    pixels[id].gather = vec4(texture(uPrevColor,uv).rgb,0.0);
    pixels[id].evenSum = pixels[id].oddSum = vec4(0.0);
    vec2 b;
    RTHit h = rtTraceGeometry(from.xyz,-n,0.0,0.25+pixels[id].normal.w*0.02,0xFFu,b);
    if (!h.hit) return;
    vec4 tab = rtAlbedoTab[min(rtAttributes(h.prim).x,uint(rtAlbedoTab.length()-1))];
    if (rtRigid(h.prim)) tab = vec4(-2.,0.,0.,float(rtRigidRow(rtRigidBase(h.prim)+1u).x));
    pixels[id].evenSum = vec4(rtHitAlbedo(h.prim,b,0.0),tab.w<0.0 ? 0.0 : float(rtDiffuseSlot(tab)+1));
    pixels[id].oddSum = vec4(rtHitAlbedo(h.prim,b,126.0),tab.x);
}

// GP03 uses world-space virtual receivers. Each axis has eight independent streams.
float angularPath(vec3 p, vec3 d)
{
    vec2 uv;
    RTHit h = rtTraceGeometry(p,d,0.0,ddgi.sunDir.w,0xFFu,uv);
    return h.hit ? dot(0.75*ddgi.sunColor.rgb,vec3(0.2126,0.7152,0.0722))
                   * rtDirectSun(h,ddgi.sunDir.xyz,ddgi.sunDir.w) : 0.0;
}

void measureDirections(uint id, uint start)
{
    if (id >= 19440u) return;
    uint i = id/48u;
    int face = int((id/8u)%6u);
    vec3 p = mix(pc.prevVP[0].xyz,pc.prevVP[1].xyz,
                 vec3(i%9u,(i/9u)%5u,i/45u)/vec3(8,4,8));
    vec3 n = vec3(0);
    n[face/2] = face%2==0 ? 1.0 : -1.0;
    ivec3 cell = ivec3(floor(p/ddgiSpacing(0)+0.5));
    int slot = ddgiGlobalProbe(0,ddgiSlotIndex(ddgiAbsToSlot(cell)));
    vec4 st = ddgiProbeState(slot);
    bool valid = ddgiResident(cell,0) && ddgiCascadeFade(p,0)>0.0 &&
        (ddgi.fix.w==0 || (int(round(st.w))&DDGI_FLAG_BURIED)==0);
    vec3 pp = ddgiLatticePos(cell,0)+st.xyz;
    if (start==0u) {
        pixels[id].origin = vec4(p,ddgiSpacing(0));
        pixels[id].normal = vec4(pp,1);
        pixels[id].evenSum = pixels[id].oddSum = vec4(0);
    }
    if (!valid || distance(pixels[id].normal.xyz,pp)>0.001)
        pixels[id].normal.w = 0.0;
    pp = pixels[id].normal.xyz;
    vec2 size = vec2(textureSize(ddgiIrrTex,0));
    vec3 raw = textureLod(ddgiIrrTex,ddgiTileUV(slot,n,DDGI_IRR_N,size),0.0).rgb;
    vec3 y = vec3(0.2126,0.7152,0.0722);
    vec3 v = pc.camPos.xyz-p;
    v /= max(length(v),0.0001);
    vec4 field = vec4(dot(raw,y),dot(ddgiSampleIrradiance(p,vec3(0),vec3(0),n),y),
        dot(ddgiSampleIrradiance(p,n,v,n),y),dot(ddgiSampleIrradiance(p,n,vec3(0),n),y));
    pixels[id].gather = start==0u ? field : mix(pixels[id].gather,field,8.0/float(start+8u));
    for (uint j=0u; j<8u; ++j) {
        uint seed = wrcMix(id ^ wrcMix(start+j+1u));
        vec3 d = referenceDirection(n,seed);
        vec4 samplePair = vec4(angularPath(pp,d),angularPath(p,d),0,1);
        if (j%2u==0u) pixels[id].evenSum += samplePair;
        else pixels[id].oddSum += samplePair;
    }
}
#endif

void main()
{
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(outGather);
    if (any(greaterThanEqual(px,size))) return;
    uint id = uint(px.y*size.x+px.x);
    uint start = uint(pc.zp.z);
    giBalanced = true;
    giCalibrateDiffuse = false;
    giWhiteMaterial = ddgi.edge2.w == 29.0;
    rtAlbedoBoost = 1.0;
    rtAtest = vec4(0.0);
#ifndef GI_STAGES
    if (ddgi.edge2.w == 30.0) {
        measureDirections(id,start);
        return;
    }
#endif
    // GP04 (white) and GP05 (scene materials) store the three L0 receiver kernels in place of RGB.
    bool receiverMode = pc.prevVP[0].w >= 4.0 && pc.prevVP[0].w <= 6.0;
    vec2 uv = receiverMode ? receiverUV(id,px) : (vec2(px)+0.5)*pc.res.zw;
#ifdef GI_AIR
    if (start == 0u) pixels[id].evenSum = pixels[id].oddSum = vec4(0.0);
    measureAir(id,start,uv);
    return;
#endif
    if (start == 0u) {
        pixels[id].gather = imageLoad(outGather,px);
        pixels[id].evenSum = vec4(0.0);
        pixels[id].oddSum = vec4(0.0);
        referenceSurface(uv,pixels[id].origin,pixels[id].normal);
#ifdef GI_STAGES
        // One stratified full-resolution pixel per cell. Snap to the actual
        // depth texel, including when the render size is not divisible by four.
        vec2 st = receiverUV(id,px);
        referenceSurface(st,pixels[id].fullOrigin,pixels[id].fullNormal);
        vec3 kernels = receiverKernels(st,pixels[id].fullNormal.w);
        pixels[id].stages.zw = kernels.xz;
        pixels[id].fullSum = vec4(0.0,0.0,0.0,kernels.y);
#endif
    }
#ifdef GI_STAGES
    vec4 full = pixels[id].fullOrigin;
    if (full.w>0.0) {
        vec3 sum = vec3(0.0);
        for (uint i=0u;i<8u;++i) {
            uint seed = wrcMix(id ^ wrcMix(start+i+1u));
            sum += daylightPath(full.xyz,pixels[id].fullNormal.xyz,full.w,seed);
        }
        pixels[id].fullSum.xyz += sum;
    }
#else
    // Each stationary dispatch contributes eight new reference paths.
    // Give resolved L0 the same measurement interval as the path integral.
    // Do not feed this average back into the renderer's temporal history.
    if (receiverMode) {
        vec3 kernels = receiverKernels(uv,pixels[id].normal.w);
        pixels[id].gather.rgb = start == 0u ? kernels :
            mix(pixels[id].gather.rgb,kernels,8.0 / float(start + 8u));
    } else if (start > 0u && pc.prevVP[0].w < 6.5) {
        pixels[id].gather = mix(pixels[id].gather, imageLoad(outGather, px), 8.0 / float(start + 8u));
    }
#endif
    vec4 from = pixels[id].origin;
    if (from.w<=0.0) return;
    vec3 n = pixels[id].normal.xyz;
#ifndef GI_STAGES
    if (pc.prevVP[0].w > 8.5) {
        measureAlbedo(id,uv,from,n);
        return;
    }
    if (pc.prevVP[0].w > 6.5) {
        measureRelief(id,start,px,from,n);
        return;
    }
    if (ddgi.edge2.w == 3.0 || ddgi.edge2.w == 31.0 || giWhiteMaterial) {
        // GP01: isolate sunlight reflected once inside the requested world box.
        // Reuse the offline matrix lanes. Columns 0/1 hold the two bounds.
        bool patchMode = pc.prevVP[0].w > 0.5;
        if (patchMode) {
            RTHit receiver;
            receiver.nrm = n;
            receiver.pos = from.xyz;
            // Replace the duplicate view depth after each running mean update.
            pixels[id].gather.w = rtDirectSun(receiver,ddgi.sunDir.xyz,ddgi.sunDir.w)
                * dot(ddgi.sunColor.rgb,vec3(0.2126,0.7152,0.0722));
        }
        // FB01: accumulate sun and sky separately. Count every path, including
        // direct sky misses (zero reflections) and blocked secondary rays.
        vec3 sun = vec3(0.0), skyOrPatch = vec3(0.0);
        for (uint i=0u;i<8u;++i) {
            uint state = wrcMix(id ^ wrcMix(start+i+1u));
#ifdef GI_RECEIVER_SEED
            // Independent receiver reference without moving the sampled depth texel.
            if (receiverMode) state = wrcMix(state ^ uint(GI_RECEIVER_SEED));
#endif
            vec3 d = referenceDirection(n,state);
            vec2 uv;
            RTHit h = rtTraceGeometry(from.xyz,d,from.w,pc.camDir.w,0x03u,uv);
            if (!h.hit) continue;
            vec3 rho = rtHitAlbedo(h.prim,uv,h.dist);
            vec3 reflected = rho * ddgi.sunColor.rgb * rtDirectSun(h,ddgi.sunDir.xyz,ddgi.sunDir.w);
            sun += reflected;
            if (patchMode) {
                if (all(greaterThanEqual(h.pos,pc.prevVP[0].xyz)) &&
                    all(lessThanEqual(h.pos,pc.prevVP[1].xyz)))
                    skyOrPatch += reflected;
                continue;
            }
            vec3 b = referenceDirection(h.nrm,state);
            RTHit next = rtTraceGeometry(h.pos+h.nrm*0.003,b,0.001,pc.camDir.w,0x03u,uv);
            if (!next.hit) skyOrPatch += rho * ddgiSkyRadiance(b);
        }
        pixels[id].evenSum += vec4(sun,8.0);
        pixels[id].oddSum += vec4(skyOrPatch,8.0);
        return;
    }
#endif
#ifdef GI_LAMPS
    if (start == 0u) {
        pixels[id].lampSum = vec4(0);
        pixels[id].direct = vec4(rtShadeLights(from.xyz,n,ddgi.casc.z,1e30,0.0,-1),ddgi.casc.z);
        vec3 plain = vec3(0);
        for (int j=0; j<ddgi.casc.z; ++j) {
            vec3 ld;
            float dist, ndl;
            float att = dynLightAtten(rtLight[3*j],rtLight[3*j+1],rtLight[3*j+2],from.xyz,n,ld,dist,ndl);
            plain += rtLight[3*j+1].rgb * (att * max(ndl,0.0));
        }
        pixels[id].plain = vec4(plain,0);
    }
#endif
    vec3 even = vec3(0.0), odd = vec3(0.0);
    for (uint i=0u;i<8u;++i) {
        uint seed = wrcMix(id ^ wrcMix(start+i+1u));
        vec3 sampleRGB = daylightPath(from.xyz,n,from.w,seed);
        if ((i&1u)==0u) even += sampleRGB;
        else odd += sampleRGB;
    }
#ifdef GI_LAMPS
    pixels[id].lampSum += vec4(reflectedLamp,emission.x);
    pixels[id].plain.w += emission.y;
#endif
    pixels[id].evenSum += vec4(even,4.0);
    pixels[id].oddSum += vec4(odd,4.0);
}
