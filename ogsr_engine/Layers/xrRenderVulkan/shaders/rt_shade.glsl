#ifndef RT_SHADE_GLSL
#define RT_SHADE_GLSL
// xrRenderVulkan — SHADING A RAY-QUERY HIT against the camera-local BVH.
//
// RTAO only ever asked the BVH "is anything in the way", which needs nothing but
// the acceleration structure. Everything past AO — indirect light, sun shadows
// with a coloured bounce, reflections — needs the hit to be SHADEABLE: a normal,
// an albedo, and the direct light arriving there. This file is that step, kept
// separate from any pass so the probe update and the debug view use the SAME
// hit-shading code (two copies would drift, and the drift would look like a bug
// in the probes).
//
// WHERE THE ATTRIBUTES COME FROM
// ------------------------------
// The BLAS is built from a flat triangle soup with NO index buffer (see
// vk_rt_scene.cpp), so `primitiveIndex * 3` is the first of the three vertices —
// no indirection table needed. That gives the GEOMETRIC normal by cross product.
//
// Albedo is the interesting one, and it depends on WHICH WORLD the soup was cut
// from (r_rt_src). Both write the same per-triangle attribute block — four uints:
// a material slot and the three vertices' packed texcoords — so this file has one
// code path and the difference lives in the table it looks the slot up in:
//
//   COLLISION (level.cform) — no UVs and no materials in the render sense, but
//     every triangle carries a 14-bit GAME MATERIAL index (CDB::TRI::material,
//     the field next to the suppress_shadows bit the soup filter already reads).
//     The CPU turns the material library into a table of linear albedos once per
//     session, so a hit resolves to "concrete grey" or "grass green" — one albedo
//     per material CLASS, not per texel, and the texcoords are zero.
//
//   RENDER GEOMETRY (vk_rt_world) — the material slot indexes the DIFFUSE of the
//     material the surface is actually drawn with, and the texcoords are real, so
//     a hit resolves to a TEXEL. The table entry's w carries the texture slot;
//     w < 0 means "no texture behind this material, use the rgb" and is what the
//     collision path writes everywhere.
//
// ⚠ std430 LAYOUT: the vertex soup is TIGHTLY packed Fvector (12 bytes), and a
// `vec3` array in std430 has a 16-byte stride. Declaring it as vec3[] would read
// every vertex from the wrong offset and produce a plausible-looking, wrong
// mesh. It is declared as a float[] and indexed by hand for exactly that reason.
//
// Requires: GL_EXT_ray_query, #version 460, and the includer must define
// RT_B_TLAS / RT_B_VERTS / RT_B_MATS / RT_B_ALBEDO (binding numbers) before the
// #include, plus RT_SET if the set is not 0.

#ifndef RT_SET
#define RT_SET 0
#endif

layout(set = RT_SET, binding = RT_B_TLAS) uniform accelerationStructureEXT rtTLAS;

// 3 floats per vertex, 3 vertices per triangle, no index buffer.
layout(std430, set = RT_SET, binding = RT_B_VERTS)  readonly buffer RtVerts  { float rtVertF[]; };
// FOUR uints per TRIANGLE: [0] material slot, [1..3] the three vertices'
// UVs as half2 — already scaled by the gather (zero on the cform path, unread there).
layout(std430, set = RT_SET, binding = RT_B_MATS)   readonly buffer RtMats   { uint  rtAttr[]; };
// ⭐⭐⭐GI ALBEDO BOOST (r_rt_albedo). Set by the caller from ddgi.casc.w before it
// traces; 1.0 is the untouched texture and the A/B baseline.
//
// WHY A RENDERER SHOULD EVER LIE ABOUT REFLECTANCE. The multi-bounce equilibrium of
// a room is its aperture influx times 1/(1 - albedo), so the number matters far more
// indoors than the direct term ever suggests: 0.3 amplifies by 1.43, 0.55 by 2.2.
// Measured on Dark Valley 22-08, a room whose wallpaper reads ~0.3 stayed dim no
// matter how correct the aperture integral got, because there was nothing in it to
// bounce off.
//
// And 0.3 is not the wallpaper's real reflectance — it is what the ARTIST authored
// for a renderer that had no GI at all. In that pipeline light was a constant added
// on top, so diffuse maps were painted dark on purpose to keep the sum from washing
// out. Feeding those maps to a physical integrator under-reflects every interior in
// the game by roughly the same factor. This is the one honest place to correct it,
// and it stays a knob rather than a constant because the right value is a property
// of the ART, not of the renderer.
//
// ⚠ GI ONLY. The raster path samples the same textures and must NOT see this — the
// direct term is already calibrated against them.
// ⚠ The 0.9 cap below stays: a surface returning more than it received makes the
// multi-bounce feedback ring, and this knob is exactly how someone would get there.
float rtAlbedoBoost = 1.0;
#include "gi_reflectance.glsl"
bool giCalibrateDiffuse = false;
bool giWhiteMaterial = false;
bool giBalanced = false; // includes use this without depending on the DDGI UBO

// Limit the reflectance of a bounce without clipping R, G and B separately.
// A warm wall should still return warm light when the indoor gain is high.
vec3 rtBounceAlbedo(vec3 base)
{
    const vec3 a = max(base, vec3(0.0)) * rtAlbedoBoost;
    const float peak = max(a.r, max(a.g, a.b));
    return a * (0.9 / max(0.9, peak));
}

// Material slot -> (fallback linear albedo rgb, texture slot in w; w < 0 = no texture).
layout(std430, set = RT_SET, binding = RT_B_ALBEDO) readonly buffer RtAlbedo { vec4  rtAlbedoTab[]; };
// Packed part IDs and half-UV pairs are raw words, including float subnormals.
layout(std430, set = RT_SET, binding = RT_B_ALBEDO) readonly buffer RtAlbedoWords { uvec4 rtAlbedoWords[]; };

#ifdef RT_TEX_SET
// The diffuse of every material in the static world set, as one descriptor array
// (vk_rt_world). Indexed per invocation — a ray from one probe and the ray next to
// it land on different materials — so the index is NOT dynamically uniform, and
// the includer must declare GL_EXT_nonuniform_qualifier at the top of its file
// (an #extension here would land after the first tokens of the shader).
// ⚠ RT_TEX_COUNT must equal VK::RTWorld::kMaxMaterials — the array size is baked
// into the set layout, and a mismatch makes the pipeline layout incompatible.
#ifndef RT_TEX_COUNT
#define RT_TEX_COUNT 4096
#endif
layout(set = RT_TEX_SET, binding = 0) uniform sampler2D rtDiffuse[RT_TEX_COUNT];
// w of a textured row = diffuse slot + RT_TEX_COUNT * detail slot (0 = no detail).
int rtDiffuseSlot(vec4 tab) { return int(tab.w) % RT_TEX_COUNT; }
int rtDetailSlot(vec4 tab)  { return int(tab.w) / RT_TEX_COUNT; }

// The gather already turned the source's quantised texcoord into a real UV and
// packed it as a half2 — level statics quantise at 1/1024 and trees at 1/2048,
// and this side has no business knowing which it is looking at.
vec2 rtUnpackUV(uint p) { return unpackHalf2x16(p); }
#endif

struct RTHit {
    bool  hit;
    vec3  pos;      // world-space hit point
    vec3  nrm;      // geometric normal, flipped to face the incoming ray
    vec3  albedo;   // linear diffuse reflectance
    float dist;     // t along the ray (= tmax on a miss)
    // The face was hit from BEHIND, i.e. the winding says the ray came out of the
    // solid side. Only probe relocation reads this, and only as a corroborating
    // signal, because the value is only as trustworthy as the source geometry:
    // collision winding (r_rt_src 0) carries no information at all, which is why
    // the normal above is oriented against the ray rather than by the winding.
    // Render geometry (r_rt_src 1) is wound for raster backface culling and does
    // carry it. r_ddgi_reloc_back decides whether it is believed, and the
    // relocation self-audit prints the measured rate so the answer is a number
    // rather than an assumption — a rate near 50% means "no information".
    bool  back;
    // Index of the triangle hit, in the flat soup both structures were built over.
    // Probe relocation compares it against the opaque/cutout boundary
    // (VK::RTWorld::OpaqueTris, shipped in ddgi.reloc.w) to tell a WALL from a
    // LEAF CARD — 0 on a miss.
    uint  prim;
};

vec3 rtVertex(uint i)
{
    return vec3(rtVertF[i * 3u + 0u], rtVertF[i * 3u + 1u], rtVertF[i * 3u + 2u]);
}

// Local BLAS: customIndex = 0x800000 | placement. Keep RTHit at its
// original size, using bit 31 and 14:17 placement/face in the hit key.
uint rtHitKey(uint base, uint face)
{
    return (base & 0xffc000u)==0x800000u ?
        0x80000000u | ((base & 16383u)<<17u) | face : base+face;
}
uint rtLocalHeader(uint key)
{
    return uint(rtAlbedoTab[rtAlbedoTab.length()-1].x)+3u*((key>>17u)&16383u);
}
uint rtLocalRow(uint key, uint header)
{
    return uint(rtAlbedoTab[header].w)+2u*(key&131071u);
}
#include "hd_patch.glsl"
uint rtWorldSlot(uint word) { return (word&0x80000000u)!=0u ? word&0x7ffffu : word; }
#ifdef RT_RIGID_GI
// Bits 30..31 = 01. Vulkan numbers primitives locally within each geometry.
layout(buffer_reference, std430, buffer_reference_align=4) readonly buffer RigidWords { uint w[]; };
uvec4 rtRigidRow(uint i);
bool rtRigid(uint key) { return (key >> 30u) == 1u; }
// An includer with a larger table of its own (surface_rays.comp) raises the last geometry.
#ifndef RT_RIGID_LAST
#define RT_RIGID_LAST 127u
#endif
uint rtRigidBase(uint key) { return 2u*((key >> 20u)&RT_RIGID_LAST); }
uvec3 rtRigidIndices(uint key)
{
    uint row = rtRigidBase(key);
    RigidWords ib = RigidWords(rtRigidRow(row).zw);
    uvec4 meta = rtRigidRow(row+1u);
    uint first = 3u*(key&0xfffffu);
    if (meta.y!=0u) return uvec3(ib.w[first],ib.w[first+1u],ib.w[first+2u]);
    first += meta.z;
    uint a=ib.w[first>>1u], b=ib.w[(first>>1u)+1u];
    return (first&1u)==0u ? uvec3(a&65535u,a>>16u,b&65535u) : uvec3(a>>16u,b&65535u,b>>16u);
}
vec3 rtRigidP(RigidWords v, uint i)
{
    return uintBitsToFloat(uvec3(v.w[i],v.w[i+1u],v.w[i+2u]));
}
uint rtRigidUV(RigidWords v, uint i)
{
    return packHalf2x16(uintBitsToFloat(uvec2(v.w[i+7u],v.w[i+8u])));
}
#endif
uvec4 rtAttributes(uint key)
{
#ifdef RT_RIGID_GI
    if (rtRigid(key)) {
        uint row=rtRigidBase(key);
        RigidWords v=RigidWords(rtRigidRow(row).xy);
        uvec3 i=9u*rtRigidIndices(key);
        return uvec4(rtRigidRow(row+1u).x,rtRigidUV(v,i.x),rtRigidUV(v,i.y),rtRigidUV(v,i.z));
    }
#endif
    if ((key>>31u)==0u) {
        uint a=key*4u;
        return uvec4(rtWorldSlot(rtAttr[a]),rtAttr[a+1u],rtAttr[a+2u],rtAttr[a+3u]);
    }
    uint h=rtLocalHeader(key);
    uvec4 attr=rtAlbedoWords[rtLocalRow(key,h)];
    attr.x=uint(rtAlbedoTab[uint(rtAlbedoTab[h+1u].w)+(attr.x&65535u)].x);
    return attr;
}
vec4 rtShapeWeights(uint packedMask)
{
    return vec4((uvec4(packedMask)>>uvec4(0,4,8,12))&15u)/15.;
}
vec4 rtShape(uint key, vec2 bary)
{
    if ((key>>31u)==0u) {
        uint w=rtAttr[key*4u];
        return (w>>31u)!=0u ? hdPatchWeights(w>>19u) : vec4(1.);
    }
    uint row=rtLocalRow(key,rtLocalHeader(key));
    uint a=rtAlbedoWords[row].x>>16u, bc=rtAlbedoWords[row+1u].w;
    return vec4(1.)-((1.-bary.x-bary.y)*rtShapeWeights(a)
        +bary.x*rtShapeWeights(bc)+bary.y*rtShapeWeights(bc>>16u));
}
vec3 rtFaceCross(uint key)
{
#ifdef RT_RIGID_GI
    if (rtRigid(key)) {
        RigidWords v=RigidWords(rtRigidRow(rtRigidBase(key)).xy);
        uvec3 i=9u*rtRigidIndices(key);
        vec3 a=rtRigidP(v,i.x);
        return cross(rtRigidP(v,i.y)-a,rtRigidP(v,i.z)-a);
    }
#endif
    if ((key>>31u)==0u) {
        vec3 a=rtVertex(key*3u);
        return cross(rtVertex(key*3u+1u)-a,rtVertex(key*3u+2u)-a);
    }
    uint h=rtLocalHeader(key);
    vec3 n=rtAlbedoTab[rtLocalRow(key,h)+1u].xyz;
    return vec3(dot(rtAlbedoTab[h].xyz,n),dot(rtAlbedoTab[h+1u].xyz,n),dot(rtAlbedoTab[h+2u].xyz,n));
}
vec2 rtUVAt(uint tri, vec2 bary)
{
    uvec4 a=rtAttributes(tri);
    return (1.0-bary.x-bary.y)*rtUnpackUV(a.y)+bary.x*rtUnpackUV(a.z)+bary.y*rtUnpackUV(a.w);
}

#ifdef RT_TEX_SET
// ---------------------------------------------------------------------------
//  CUTOUTS — the alpha test, which is what a forest is made of.
//
//  A leaf card is a rectangle whose texture is transparent nearly everywhere.
//  Treated as solid it blocks the sun over its whole quad, and a crown becomes a
//  black box: the difference between a wood and a wall. So the RT world is built
//  as TWO structures (see RTWorld::OpaqueTris) and only the cutout one asks this.
//
//  ⚠ THE MIP MATTERS MORE HERE THAN FOR COLOUR. Coarse mips of a leaf texture
//  average their alpha toward the coverage of the card — perhaps 0.3 — and every
//  texel then fails a 0.78 reference, dissolving the crown completely. The albedo
//  fetch WANTS a coarse mip (it is after an average); this one must stay fine.
// ---------------------------------------------------------------------------
#ifdef RT_ATEST_DYN
// ---------------------------------------------------------------------------
//  PRICING THE ALPHA TEST (r_gather_atest) — a MEASUREMENT harness, compiled
//  only where the includer asks for it, so the probe pass and the world cache
//  keep their .spv byte-identical until a mode has earned its way in.
//
//  ⭐ WHAT IT IS FOR. `-foliage` in the ray profiler removes the cutout
//  structure ENTIRELY, so its -0.229 ms lumps together two different things:
//  TRAVERSING a million leaf cards, and ASKING A TEXTURE at each of them. Only
//  the second one is what opacity micromaps (or any software stand-in) would
//  remove, so building either without splitting the number first would be
//  buying a term whose size nobody has measured. These modes are that split.
//
//  x = mode  0 the exact per-texel test (today, bit-identical)
//            1 accept every candidate — cutouts turn SOLID. The floor of what
//              any alpha-test work could ever cost, and an optimistic one:
//              rays also terminate at the first card instead of passing through.
//            2 accept with a fixed probability, no texture and no UV fetch at
//              all. The honest "no fetch" number: with y set to the cards'
//              measured coverage the traversal statistics stay comparable.
//            3 coverage as a PROBABILITY, read from a coarse — hence
//              cache-resident — mip. Not just a probe: an alpha test that
//              samples instead of thresholding is unbiased at ANY mip, which is
//              exactly the property the fine-mip requirement below costs us.
//  y = the fixed coverage of mode 2.
//  z = minimum mip for the exact test (mode 0) / for mode 3's coverage read.
//  w = distance past which the cheap mode takes over; 0 = everywhere.
vec4 rtAtest = vec4(0.0, 0.35, 0.0, 0.0);

// Deterministic in the HIT POINT, deliberately: a hash that also varied per
// frame would trade the texture fetch for temporal flicker on every leaf edge,
// and the point of a stochastic test here is that the neighbouring rays of the
// same surface average it out in SPACE, where the resolve filter already works.
float rtAtestHash(uint tri, vec2 b)
{
    uvec3 p = uvec3(tri, uint(b.x * 4096.0), uint(b.y * 4096.0));
    p = p * 1664525u + 1013904223u;
    p.x += p.y * p.z;  p.y += p.z * p.x;  p.z += p.x * p.y;
    p ^= p >> 16u;
    p.x += p.y * p.z;
    return float(p.x & 0x00FFFFFFu) * (1.0 / 16777216.0);
}
#endif

bool rtAlphaAccept(uint tri, vec2 bary, float t)
{
    const uint slot = rtWorldSlot(rtAttr[tri * 4u + 0u]);
    const vec4 tab  = rtAlbedoTab[min(slot, uint(rtAlbedoTab.length() - 1))];
    if (tab.w < 0.0 || tab.x < 0.0) return true;   // no texture, or not a cutout material
#ifdef RT_ATEST_DYN
    if (rtAtest.x > 0.0 && t >= rtAtest.w) {
        if (rtAtest.x < 1.5) return true;                                  // 1: solid
        if (rtAtest.x < 2.5) return rtAtestHash(tri, bary) < rtAtest.y;    // 2: no texture at all
        // 3: the mip is coarse ON PURPOSE. Thresholding a coarse mip dissolves
        // the crown (see above); sampling one does not, because the mean alpha
        // IS the coverage the finer levels would have thresholded to.
        return rtAtestHash(tri, bary)
             < textureLod(rtDiffuse[nonuniformEXT(rtDiffuseSlot(tab))], rtUVAt(tri, bary), max(rtAtest.z, 3.0)).a;
    }
    const float lod = clamp(log2(1.0 + t * 0.25), rtAtest.z, 3.0 + rtAtest.z);
#else
#ifdef RT_ALPHA_LOD
    const float lod = RT_ALPHA_LOD;
#else
    const float lod = clamp(log2(1.0 + t * 0.25), 0.0, 3.0);
#endif
#endif
    return textureLod(rtDiffuse[nonuniformEXT(rtDiffuseSlot(tab))], rtUVAt(tri, bary), lod).a >= tab.x;
}
#endif

// Closest hit with attributes. `d` must be normalised.
//
// `mask` is ANDed with each TLAS instance's own mask, and vk_rt_scene tags the two
// structures it builds 0x01 (opaque world) and 0x02 (alpha-tested cutouts, i.e.
// essentially the forest). A consumer that cannot afford a million leaf cards can
// therefore drop them without a second BVH — 0xFF, the default, keeps everything
// and is what every caller before the final gather used.
// Defer only the committed hit's diffuse lookup. Candidate opacity must
// still be resolved during traversal, including for fixed relocation rays.
RTHit rtTraceGeometry(vec3 o, vec3 d, float tmin, float tmax, uint mask, out vec2 bary)
{
    bary = vec2(0.0);
    RTHit h;
    h.hit = false; h.dist = tmax; h.pos = o + d * tmax; h.nrm = -d; h.albedo = vec3(0.0);
    h.back = false; h.prim = 0u;

    rayQueryEXT rq;
    // NOT RayFlagsOpaque: that would force-commit the cutout structure's hits too,
    // and every leaf card would be a solid quad. Opaque geometry still commits
    // inside the traversal — only the cutout instance reaches the loop body.
    rayQueryInitializeEXT(rq, rtTLAS, gl_RayFlagsNoneEXT, mask, o, tmin, d, tmax);
    while (rayQueryProceedEXT(rq)) {
#ifdef RT_TEX_SET
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            const uint ctri = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false))
                            + uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false));
            if (rtAlphaAccept(ctri, rayQueryGetIntersectionBarycentricsEXT(rq, false),
                              rayQueryGetIntersectionTEXT(rq, false)))
                rayQueryConfirmIntersectionEXT(rq);
        }
#else
        rayQueryConfirmIntersectionEXT(rq);
#endif
    }
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT)
        return h;

    // The instance's custom index is the FIRST TRIANGLE of the structure it came
    // from, so this lands in the one flat soup both of them were built over.
    uint inst=uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq,true));
    uint face=uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq,true));
    uint prim=rtHitKey(inst,face);
#ifdef RT_RIGID_GI
    if(inst==0xffffffu)
        prim=0x40000000u | (uint(rayQueryGetIntersectionGeometryIndexEXT(rq,true))<<20u) | face;
#ifdef RT_SELF_ROW
    // The player's own body: RTDyn keeps its rows after everyone else's.
    if(inst==0xfffffeu)
        prim=0x40000000u | ((RT_SELF_ROW+uint(rayQueryGetIntersectionGeometryIndexEXT(rq,true)))<<20u) | face;
#endif
#endif
    const float t    = rayQueryGetIntersectionTEXT(rq, true);
    bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);

    // The instance is built TRIANGLE_FACING_CULL_DISABLE because collision winding
    // is not dependable, so the sign of the cross product carries no information —
    // orient against the ray instead.
    vec3  n = rtFaceCross(prim);
    float l = length(n);
    n = (l > 1e-12) ? (n / l) : -d;
    h.back = dot(n, d) > 0.0;   // before the flip: this is the only place the winding survives
    if (h.back) n = -n;

    h.hit    = true;
    h.dist   = t;
    h.pos    = o + d * t;
    h.nrm    = n;
    h.prim   = prim;
    return h;
}

#include "hd_layers.glsl"
#ifdef RT_TEX_SET
// Raster shades 2*base*detail. A detail map repeats many times inside the patch
// a ray stands for, so its mean (the last mip) is the factor to bounce with.
// Terrain blends four of them by the splat mask, as terrain_frag_albedo.glsl does.
vec3 rtDetailColour(uint prim, vec2 bary, vec2 uv, vec4 tab)
{
    const int slot = rtDetailSlot(tab);
    if (slot > 0) return 2.0 * textureLod(rtDiffuse[nonuniformEXT(slot)], vec2(0.5), 16.0).rgb;
    if (tab.y >= 0.0) return vec3(1.0);
    const int first = int(-tab.y) - 1;
    if (tab.x > -1.0 || tab.x <= -2.0 || first + 8 >= RT_TEX_COUNT) return vec3(1.0);
    const vec4 affine = rtAlbedoTab[uint((-1.0 - tab.x) * 65536.0 + 0.5)];
    if (affine.z > 0.0) {
        const vec3 a = rtVertex(prim*3u), b = rtVertex(prim*3u+1u), c = rtVertex(prim*3u+2u);
        const vec3 p = a*(1.0-bary.x-bary.y) + b*bary.x + c*bary.y;
        uv = (p.xz - affine.xy) * affine.zw;
    }
    vec4 w = textureLod(rtDiffuse[nonuniformEXT(first)], uv, 0.0);
    const float total = dot(w, vec4(1.0));
    w = total > 1e-4 ? w/total : vec4(1.0, 0.0, 0.0, 0.0);
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 4; ++i)
        if (w[i] > 0.0)
            sum += w[i] * textureLod(rtDiffuse[nonuniformEXT(first+5+i)], vec2(0.5), 16.0).rgb;
    return 2.0 * sum;
}
#endif
vec3 rtHitAlbedo(uint prim, vec2 bary, float t)
{
    if (giWhiteMaterial) return vec3(0.75);
#ifdef RT_RIGID_GI
    if (rtRigid(prim)) {
        uint tex=rtRigidRow(rtRigidBase(prim)+1u).x;
        float lod=clamp(log2(1.0+t*0.5),2.0,8.0);
        return rtBounceAlbedo(textureLod(rtDiffuse[nonuniformEXT(tex)],rtUVAt(prim,bary),lod).rgb);
    }
#endif

    const uint slot = rtAttributes(prim).x;
    const vec4 tab  = rtAlbedoTab[min(slot, uint(rtAlbedoTab.length() - 1))];
#ifdef RT_TEX_SET
    if (tab.w >= 0.0) {
        const vec2 uv = rtUVAt(prim, bary);
        // ⭐A COARSE MIP IS THE POINT, NOT A COMPROMISE. Indirect light wants the
        // AVERAGE reflectance of the patch a ray landed on, and there are no
        // derivatives here to pick a mip from — so the level rides the hit
        // distance. It also keeps far hits inside whatever mips the streamer has
        // resident, which the finest levels routinely are not.
        const float lod = clamp(log2(1.0 + t * 0.5), 2.0, 8.0);
        vec3 c = textureLod(rtDiffuse[nonuniformEXT(rtDiffuseSlot(tab))], uv, lod).rgb;
        c *= rtDetailColour(prim, bary, uv, tab);
        // Raster and RT share the image view, including its sRGB decode.
        // Negative alpha tag -2 is reserved by vk_rt_world for opaque statics.
        if (tab.x <= -3.) {
            uint start=uint(-tab.x)-3u;
            HDMaterial m;
            m.response=rtAlbedoTab[start];
            m.layers=rtAlbedoTab[start+1u];
            vec4 meta=rtAlbedoTab[start+2u];
            m.control=uvec4(0,uint(meta.x)&31u,0,0);
            m.textures=uvec4(0);
            m.metric=vec4(0);
            int first=int(meta.w);
            float mapLod=clamp(lod+log2(meta.y),1.,9.);
            vec4 orm=textureLod(rtDiffuse[nonuniformEXT(first)],uv*meta.y,mapLod);
            vec4 relief=textureLod(rtDiffuse[nonuniformEXT(first+1)],uv*meta.y,mapLod);
            vec3 n=rtFaceCross(prim);
            float up=clamp(n.y*inversesqrt(max(dot(n,n),1.e-20)),0.,1.);
            float rough=m.response.x, metal=m.response.y;
            vec3 colour=c;
            hdLayers(m,uint(meta.z)<<8u,up,relief,orm,((prim>>31u)!=0u || (uint(meta.x)&32u)!=0u) ? rtShape(prim,bary) : vec4(1.),colour,rough,metal);
            return rtBounceAlbedo(colour*(1.-metal));
        }
        if (giCalibrateDiffuse && tab.x == -2.0) return giLegacyReflectance(c);
        return rtBounceAlbedo(c);
    }
#endif
    return rtBounceAlbedo(tab.rgb);
}

RTHit rtTraceClosestMasked(vec3 o, vec3 d, float tmin, float tmax, uint mask)
{
    vec2 bary;
    RTHit h = rtTraceGeometry(o, d, tmin, tmax, mask, bary);
    if (h.hit) h.albedo = rtHitAlbedo(h.prim, bary, h.dist);
    return h;
}

RTHit rtTraceClosest(vec3 o, vec3 d, float tmin, float tmax)
{
    return rtTraceClosestMasked(o, d, tmin, tmax, 0xFFu);
}

// Any-hit visibility. Cheaper than rtTraceClosest — it stops at the first hit and
// reads no attributes — so this is what shadow and occlusion rays use.
#ifndef RT_SHADOW_FLAGS
#define RT_SHADOW_FLAGS gl_RayFlagsTerminateOnFirstHitEXT
#endif
#ifndef RT_SHADOW_HIT
#define RT_SHADOW_HIT(rq)
#endif
bool rtOccluded(vec3 o, vec3 d, float tmin, float tmax)
{
    rayQueryEXT rq;
    // Cutouts have to be tested here TOO, and this is where it costs: a shadow ray
    // through a crown asks the leaf texture whether it was actually stopped. Force
    // opacity instead and the forest floor goes uniformly black — the raster's own
    // tree shadows are alpha-tested for the same reason.
    rayQueryInitializeEXT(rq, rtTLAS, RT_SHADOW_FLAGS,
                          0xFF, o, tmin, d, tmax);
    while (rayQueryProceedEXT(rq)) {
#ifdef RT_TEX_SET
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            const uint ctri = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false))
                            + uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false));
            if (rtAlphaAccept(ctri, rayQueryGetIntersectionBarycentricsEXT(rq, false),
                              rayQueryGetIntersectionTEXT(rq, false)))
                rayQueryConfirmIntersectionEXT(rq);
        }
#else
        rayQueryConfirmIntersectionEXT(rq);
#endif
    }
    RT_SHADOW_HIT(rq);
    return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}

// ---------------------------------------------------------------------------
//  IS THERE A CEILING ABOVE THIS POINT?  (r_gi_indoor)
// ---------------------------------------------------------------------------
// The half r_rt_albedo was missing: not HOW MUCH to correct the art by, but WHERE.
// This game diffuse maps were authored for an engine with no GI, where a constant
// ambient was added on top, so they are deliberately dark (~0.25 where a real
// plaster wall is 0.5-0.6). An enclosure settles at inflow x 1/(1-albedo), so at
// 0.25 the light entering a window survives barely one bounce - the windowsill is
// lit and a metre further in there is nothing. Raising the number globally fixes
// the room and blows out the street, which is why r_rt_albedo has shipped neutral.
//
// One opaque ray, straight up, a few metres. A room has a ceiling. Open ground does
// not. A forest canopy sits far above the reach, so the woods stay bit-identical -
// which is the whole requirement: correct the house, do not touch the street.
//
// ⭐ONE RAY, NOT A CONE, AND THAT IS THE DESIGN. Every caller is already inside a
// loop of rays (a probe fires 64, a cache cell 8-32, the gather one per pixel) and
// each calls this with its OWN jitter, so the binary answers average into the true
// blocked fraction INSIDE the integral the caller was computing anyway. A cone per
// call would pay six times over for an estimate the loop gives away.
// ⚠MASK 0x01 = THE OPAQUE STRUCTURE ONLY, and RayFlagsOpaque so no alpha test runs:
// a leaf card is not a ceiling, and asking the leaf texture would turn the cheapest
// ray in the frame into one of the most expensive (see rtOccluded on why cutouts
// cost). Grass and fences are excluded for the same reason.
float rtIndoorUp(vec3 P, float reach, vec2 jitter)
{
    if (reach <= 0.0) return 0.0;
    // Up, tilted by up to ~24 degrees: a probe sitting directly under a beam would
    // read "indoors" from a plumb line alone, and one in the open under a wire would
    // too. The cap is what the loop samples.
    const float ang = 6.2831853 * jitter.x;
    const float rad = 0.45 * sqrt(clamp(jitter.y, 0.0, 1.0));
    const vec3  d   = normalize(vec3(rad * cos(ang), 1.0, rad * sin(ang)));

    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, rtTLAS,
                          gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
                          0x01u, P, 0.05, d, reach);
    while (rayQueryProceedEXT(rq)) {}
    return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT
         ? 1.0 : 0.0;
}

// Visible cosine for direct sunlight, shared by GI and the preview.
//
// ⭐NO 1/PI. The engine's direct lighting is `albedo * sun_color * NdL` with no
// physical normalisation, and a probe that integrated a DIFFERENT convention
// would come out consistently darker than the surfaces around it. Matching the
// engine matters more here than matching radiometry.
float rtDirectSun(RTHit h, vec3 toSun, float shadowRange)
{
    const float ndl = max(0.0, dot(h.nrm, toSun));
    float vis = 0.0;
    if (ndl > 0.0) {
        // Offset along the normal: the BVH is collision geometry, so the hit point
        // is only approximately on the rendered surface (same reason RTAO carries
        // r_rtao_bias), and a shadow ray starting inside a face self-shadows.
        vis = rtOccluded(h.pos + h.nrm * 0.02, toSun, 0.01, shadowRange) ? 0.0 : 1.0;
    }
    return ndl * vis;
}

// `skyAtN` is the sky radiance ALREADY EVALUATED for this hit's normal. It is a
// parameter rather than a constant times a lobe because the two callers have very
// different skies available: the debug preview carries one env colour in a push
// block, while the probe trace can evaluate the real SH9 sky in its own set — and
// the probe's answer has to agree with the analytic sky fill it replaces, or the
// swap reads as an exposure change instead of as GI.
vec3 rtShadeHitSky(RTHit h, vec3 toSun, vec3 sunColor, vec3 skyAtN, float shadowRange)
{
    return h.albedo * (sunColor * rtDirectSun(h, toSun, shadowRange) + skyAtN);
}

// Flat-sky convenience form: one colour split over a crude hemisphere lobe. What
// the preview uses, and what the probes used before they could reach the SH9 sky.
vec3 rtShadeHit(RTHit h, vec3 toSun, vec3 sunColor, vec3 skyColor, float shadowRange)
{
    if (!h.hit) return skyColor;
    const float skyAmt = 0.5 + 0.5 * h.nrm.y;   // up sees the sky, down sees the ground
    return rtShadeHitSky(h, toSun, sunColor, skyColor * skyAmt, shadowRange);
}

#ifdef RT_LIGHTS
// ---------------------------------------------------------------------------
//  DYNAMIC LIGHTS IN THE RT WORLD
//
//  Until this existed the probes knew exactly two light sources: the sun and the
//  sky. A torch, a campfire, an anomaly, a muzzle flash — none of them existed for
//  the field, so nothing they lit could ever bounce. In a game played at night with
//  a flashlight that is most of the interesting light in the frame.
//
//  ⚠ WORLD SPACE, NOT THE CLUSTER GRID. The clustered binning the raster uses is
//  tied to the view frustum, and a probe ray leaves the frustum immediately — that
//  is exactly why idTech 8 built a world-space cascaded light grid instead. We do
//  not need one: the engine collects at most a few dozen lights per frame (nearest
//  first around the camera), so a flat loop over that list beats any structure
//  built to accelerate it. Their grid exists because they bin 4000 lights.
//
//  ⭐ A SHADOW RAY REPLACES THE SHADOW MAP. The raster path has an atlas tile or a
//  cube per pooled light and nothing for the rest; here every light gets exact
//  visibility for the price of one short any-hit ray, bounded by the distance to
//  the light itself. That is the one place this path is strictly BETTER than the
//  raster it feeds.
//
//  Requires RT_B_LIGHTS (binding) and light_atten.glsl for the shared falloff.
// ---------------------------------------------------------------------------
layout(std430, set = RT_SET, binding = RT_B_LIGHTS) readonly buffer RtLights {
    vec4 rtLight[256 * 3];   // 3 vec4 per light: pos+range, colour+isSpot, dir+cos(half)
    uint rtPageMask[]; // 8 words per physical page, same ordering as the flat list
};

#include "window_light.glsl"

// Off-screen GI hits have no baked hemi or rain map. Trace vertically
// against structure only, with the same height band as windowRoof.
// Cache the result for all visible sources at this hit. A negative value
// means untested, zero skips the test for open WRC cells.
float rtWindowRoof(vec3 P, vec3 N, inout float roof)
{
    if (roof < 0.0) {
        rayQueryEXT rq;
        rayQueryInitializeEXT(rq, rtTLAS, gl_RayFlagsOpaqueEXT, 0x01u,
                              P + N * 0.003, 0.05, vec3(0,1,0), 8.0);
        while (rayQueryProceedEXT(rq)) {}
        roof = 0.0;
        if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
            float h = rayQueryGetIntersectionTEXT(rq, true);
            roof = smoothstep(0.30, 0.95, h) * (1.0 - smoothstep(5.0, 8.0, h));
        }
    }
    return roof;
}

vec3 rtShadeLights(vec3 P, vec3 N, int count, float maxRange, float roof, int page)
{
    vec3 acc = vec3(0.0);
    int next = 0, word = 0;
    uint bits = 0u;
    while (next < count) {
        int i;
        if (page < 0) {
            i = next++;
        } else {
            if (bits == 0u) {
                bits = rtPageMask[page * 8 + word];
                next = 32 * word++;
                if (bits == 0u) { next += 32; continue; }
            }
            i = next + findLSB(bits);
            bits &= bits - 1u;
            if (bits == 0u) next += 32;
        }
        const vec4 lpos = rtLight[i * 3 + 0];
        const vec4 lcol = rtLight[i * 3 + 1];
        const vec4 ldir = rtLight[i * 3 + 2];

        vec3  ld;
        float dist, ndl;
        const float att = dynLightAtten(lpos, lcol, ldir, P, N, ld, dist, ndl);
        const float w   = att * max(ndl, 0.0);
        // Cheap tests first: most lights are out of range of most hits, and every
        // one rejected here is a shadow ray not traced.
        if (w < 1e-3) continue;

        // Stop just short of the light so the ray cannot hit the fixture it comes
        // from, and never outlive the bubble: past its boundary "no hit" means
        // "nothing built", which would let a lamp shine through a wall that exists.
        float end = min(lampShadowLength(dist, lcol, ldir), maxRange);
        if (end > 0.01 && rtOccluded(P + N * 0.02, ld, 0.01, end)) continue;

        // Only a visible outdoor emitter can contribute the entry term.
        // Use the shadow ray above even for lights outside the raster pool.
        float direct = w;
        if (!giBalanced && dist <= maxRange && rtWindowRoof(P, N, roof) > 0.0 &&
            rtIndoorUp(lpos.xyz, 8.0, vec2(0.0)) < 0.5) {
            if (lcol.w > 0.5)
                direct *= 1.0 + WINDOW_SPOT_EXTRA * roof;
            else
                direct += WINDOW_POINT_EXTRA * roof * windowFalloff(dist, lpos.w) * ndl;
        }
        acc += lcol.rgb * direct;
    }
    return acc;
}
#endif  // RT_LIGHTS

#endif  // RT_SHADE_GLSL
