#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#define RT_RIGID_GI
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require   // the RT diffuse array is indexed per invocation
#extension GL_GOOGLE_include_directive : require
// ===========================================================================
//  xrRenderVulkan — WORLD RADIANCE CACHE: the shading pass. One thread per
//  ACTIVE CELL, not per ray. This is the dispatch the whole cache exists for.
// ===========================================================================
//  Every other GI pass in this renderer shades AT THE RAY: a probe ray hits a
//  wall and computes sun + shadow + lights + bounce right there, for that one
//  ray, and throws the answer away when the frame ends. A thousand rays landing
//  on the same square of concrete pay for it a thousand times.
//
//  Here the rays only left a NOTE (wrc_common's wrcQuery: "this patch was
//  wanted"), and this pass answers the notes — once per patch, and only for the
//  patches something actually asked about. idTech 8 shades ~20k cells a frame
//  this way and reuses each for several frames; that amortisation, not a cheaper
//  shading formula, is why their probes cost 0.08 ms.
//
//  ⭐ THE SHADING ITSELF IS NOT SPECIAL, AND MUST NOT BE. giShadeSurface() is
//  the very function ddgi_trace.comp calls for its own hits — shared through
//  gi_surface.glsl precisely so the cached answer and the traced one cannot
//  drift. A cell is just a hit that several rays agreed on.
//
//  ⚠ THE WORK IS BOUNDED, THE DEMAND IS NOT. Cells past r_wrc_shade_max simply
//  wait for the next frame: they keep answering "not shaded" and their callers
//  keep using the probe field. A cap that silently dropped work would be
//  invisible; the overflow counter in the control block is what makes it a
//  number instead of a shrug.
// ===========================================================================

#define RT_B_TLAS   0
#define RT_B_VERTS  1
#define RT_B_MATS   2
#define RT_B_ALBEDO 3
#define RT_TEX_SET  1     // vk_rt_world: the world diffuse array (per-texel albedo + cutout alpha)
#define RT_B_LIGHTS 9
#define RT_LIGHTS
#include "light_atten.glsl"   // dynLightAtten — the SAME falloff/cone the raster uses
#include "rt_shade.glsl"

#define DDGI_SET      0
#define DDGI_B_CONSTS 4
#define DDGI_B_IRR    7
#define DDGI_B_DEP    8
#define DDGI_SAMPLE
#include "ddgi_common.glsl"
#define DDGI_B_SKYSH   5
#define DDGI_B_SKYCUBE 6
#include "ddgi_sky.glsl"

#include "gi_surface.glsl"    // giShadeSurface — shared with the probe trace

#define WRC_SET      0
#define WRC_B_CONSTS 10
#define WRC_B_CELLS  11
#define WRC_B_LIST   12
#define WRC_B_CTRL   13
#include "wrc_common.glsl"
#include "wrc_material.glsl"
#include "gi_leaf.glsl"

layout(local_size_x = 64) in;

// Stratify azimuth and rotate the radial sequence independently on each
// re-shade. Narrow openings get better coverage at the same ray count.
// Return a cosine-weighted sample in the local tangent frame.
vec3 wrcHemisphere(int i, int count, uint seed)
{
    const vec2 jitter = vec2(seed & 65535u, seed >> 16u) * (1.0 / 65536.0);
    const float phi = 6.28318530718 * (float(i) + jitter.x) / float(count);
    const float u = fract(jitter.y + float(i) * 0.61803398875);
    return vec3(sqrt(u) * vec2(cos(phi), sin(phi)), sqrt(1.0 - u));
}

#define OPENING_BINDING 14
#include "level_openings.glsl"

// A neighbour that has not been published yet still reflects daylight.
// One cosine sample estimates visible sky / pi in irradiance units.
// Use independent randomness so this direction is not tied to the parent ray.
vec3 pendingDaylight(RTHit hit, vec3 rho, float len, uint seed)
{
    vec3 up = abs(hit.nrm.y) < 0.95 ? vec3(0,1,0) : vec3(1,0,0);
    vec3 t = normalize(cross(up, hit.nrm));
    vec3 s = wrcHemisphere(0, 1, seed);
    vec3 d = normalize(t*s.x + cross(hit.nrm,t)*s.y + hit.nrm*s.z);
    // r_gi_escape: a sky sample has to get out, not merely run out of reach.
    const float reach = giBalanced && (int(wrc.params4.z) & 1) != 0 ? max(len, wrc.params4.y) : len;
    vec3 sky = rtOccluded(hit.pos + hit.nrm*0.003, d, 0.001, reach)
        ? vec3(0.0) : ddgiSkyRadiance(d);
    return rho * (sky + ddgi.sunColor.rgb * rtDirectSun(hit, ddgi.sunDir.xyz, ddgi.sunDir.w));
}

// ReportStats divides all three sums by the covered cell count.
void wrcRecordClamp(float budget, float spend)
{
    atomicAdd(wrcCtrl.clampCovered, 1u);
    if (spend > budget) atomicAdd(wrcCtrl.clampBitten, 1u);
    atomicAdd(wrcCtrl.clampBudgetM, uint(min(budget, 16.0) * 1000.0));
    atomicAdd(wrcCtrl.clampSpendM, uint(min(spend, 16.0) * 1000.0));
}

void main()
{
    // GI-only reflectance scale (r_rt_albedo), shipped as an int x256 in the slot
    // that used to be reserved. Used only when resolving a diffuse material.
    giBalanced = ddgi.edge.w < 0.0;
    giCalibrateDiffuse = ddgi.edge.w == -2.0;
    giWhiteMaterial = ddgi.edge2.w == 8.0 || ddgi.edge2.w == 29.0;
    rtAlbedoBoost = float(ddgi.casc.w) * (1.0 / 256.0);
    const uint gid = gl_GlobalInvocationID.x;

    if (gid >= wrcCtrl.shadedLast) return;
    const uint idx = wrcList[wrc.ctl.z + gid];
    const uint resultSlot = 2u * wrc.ctl.z + gid;
    if (idx > wrc.ctl.x) return;                 // never trust an index out of a buffer

    // Evicted between the request and now (the decay sweep runs just before this
    // dispatch). Shading it would fill a slot that another key already owns.
    if (wrcCell[idx].key == 0u) return;

    const uint surf = wrcCell[idx].surf;
    RTHit h;
    h.hit    = true;
    h.pos    = vec3(wrcCell[idx].px, wrcCell[idx].py, wrcCell[idx].pz);
    h.nrm    = wrcUnpackNrm(surf);
    h.albedo = wrcStoredRho(surf);

    h.dist   = 0.0;                              // unused by the shading; a hit is a hit

    // ---- SKY VISIBILITY: the term the per-ray path cannot afford ------------
    // rtShadeHitSky hands every hit the full SH9 sky, with no occlusion test at
    // all — so a wall inside a shack is lit like open field, and the only thing
    // holding interiors down has been the baked lightmap re-applied on top
    // (r_ddgi_light_bake). Turn that off and rooms go white; it was never a
    // multiplier, it was the missing occlusion.
    //
    // ⭐⭐ THIS IS WHERE THE CACHE FIRST PAYS FOR ITSELF. A hemisphere ray per HIT
    // is out of the question — the gather alone makes ~800k of them a frame. A
    // hemisphere ray per CELL costs ~18k, because a cell is shaded roughly forty
    // times less often than it is read. The amortisation buys a term, not just
    // time, and that is a better argument for a radiance cache than the time was.
    //
    // ⚠ MEDIUM RANGE, NOT INFINITE. Past the bubble a miss means "nothing built",
    // so a long ray would report open sky through a building that exists. What
    // this measures is hemisphere occlusion over r_wrc_skyvis_len — the same
    // quantity the lightmap's hemi channel carries, which is exactly the point.
    // ⭐⭐ THE RAY CARRIES A COLOUR BACK, NOT A VOTE. Counting escapes and scaling
    // the hemisphere average by the fraction is what made a room with one window
    // come out black: the fraction is tiny AND the direction is discarded, so the
    // bright square of sky in the opening is averaged into the same dim number as
    // a cell facing a wall. Accumulating ddgiSkyRadiance along the directions that
    // actually escape costs one texture tap per miss — the ray is traced either
    // way — and the result IS the integral, aperture and all. See gi_surface.glsl.
    vec3 skyIrr;
    // How much of the hemisphere integral actually carries bounced light. Lives out
    // here because the field-bounce term below has to be faded by exactly this much.
    float bounceApplied = 0.0;
    float roof = -1.0;
    const int svRays = int(wrc.ctl2.w);
    // r_wrc_field_clamp state (sky_field mode only). fieldK < 0 = the field term
    // stays inside giShadeSurface exactly as before; >= 0 = it was sampled out
    // here (fieldIrr) and the ceiling is already folded into fieldK.
    // Debug-only tail. One writer per dirty cell. The gather reads this
    // after the shade/publish barrier. Cells using the probe field cannot
    // distinguish sky from previous bounces and carry an unknown marker.
    uint plane = 3u * wrc.ctl.z + idx;
    bool split = plane < uint(wrcList.length());
    vec3 firstSky = vec3(0.0);
    vec3 coveredReturn = vec3(0.0);
    float fieldK   = -1.0;
    vec3  fieldIrr = vec3(0.0);
    // Diagnostic mode (r_wrc_field_clamp < 0): see the note inside the branch.
    const bool diag = wrc.params2.w < 0.0;
    vec3 diagOut = vec3(0.0);
    if (wrc.params2.z > 0.5) {
        // ---- r_wrc_sky_field: THE CELL ROLLS NO RAYS AT ALL --------------------
        // idTech 8's cell shading, verbatim: direct lights + previous frame's
        // irradiance volumes, nothing else. The aperture integral lives in ONE
        // place — the probes, whose 64 rays x 0.95 hysteresis make ~2500 effective
        // samples against ~38 for the loop below (8 rays x 0.35 EMA), and whose
        // answer is read TRILINEARLY — so two neighbouring cells cannot disagree
        // the way two independent 8-ray estimates do. The world-anchored
        // bright/dark cell pattern indoors IS that disagreement; this branch
        // removes its source instead of averaging it harder.
        //   skyIrr = 0: the field already carries the sky seen through the
        //   aperture (a probe ray that escapes samples ddgiSkyRadiance), so any
        //   sky term added here would be counted twice.
        //   bounceApplied stays 0: the field read in giShadeSurface
        //   (ddgi.params.w) stops being an optional feedback and becomes THE
        //   ambient. r_ddgi_bounce keeps its meaning — 0 still cuts the loop.
        skyIrr = vec3(0.0);

        // ---- MODE 2 (r_wrc_sky_field 2): CACHE-TO-CACHE BOUNCE ----------------
        // The clamp below asks "may the field be this bright HERE?" — mode 2
        // stops asking the field anything. A covered cell's ambient IS its own
        // hemisphere: the sky its rays see through the openings plus what the
        // neighbour cells they land on already radiate (the same wrcQuery chain
        // every gather ray walks). Dark rooms bounce off dark rooms, and the
        // coarse lattice — whose 4-8 m probes stand in the open, "the lights are
        // on in that house" — never enters the chain at all. Open-sky cells (the
        // cover gate fails) keep the field read: outdoors the field is right,
        // trilinear, and noise-free, which is everything mode 1 was chosen for.
        const bool cacheBounce = wrc.params2.z > 1.5;

        // ---- r_wrc_field_clamp: AN ENERGY CEILING ON THAT FIELD READ ----------
        // The field is trilinear and smooth — and, past the fine cascades' reach
        // (~15 m), WRONG about interiors: a distant room reads the 4-8 m lattice
        // whose probes stand in the open, so "the lights are on in that house".
        // Measured 27-08 on one and the same interior wall: 0.081 from inside
        // (cascade 0) against 0.889 from 25 m away (cascade 2 -> 3). This does
        // not fix the lattice; it bounds what the cell may TAKE from it by what
        // its own hemisphere says actually gets in:
        //
        //   budget = clampK x lum( sky along the rays that escape
        //                        + already-shaded neighbour cells on the rays
        //                          that hit, i.e. light arriving by bounce )
        //
        // ⚠ NO FIELD FALLBACK IN THE BUDGET (the `lat` term of the MC branch
        // below): the field is the very quantity being clamped, and letting it
        // into the budget would launder the brightness the ceiling exists to
        // bound. An unshaded neighbour contributes zero — conservative for the
        // first moments while the cache warms, then honest: brightness can only
        // enter a room traceably, from the sky through its openings or from a
        // neighbour patch that already accounted for its own.
        //
        // ⭐ A CEILING, NOT A MULTIPLIER — and that distinction is what keeps the
        // skyvis dirt buried (the world-anchored bright/dark cell pattern that
        // made sky_field the default, see above). Outdoors and near windows the
        // budget exceeds the spend and the 8-ray noise touches NOTHING; the
        // ceiling only bites where the field is far above the measured
        // injection, and there the result is dark-on-dark. Steady state in an
        // enclosure is bounded by injected/(1-albedo); with the boosted albedo
        // near its 0.9 cap that is ~2x injection — the default clampK.
        // Legacy sky clamp uses opaque rays under solid cover only.
        // Balanced bounce also integrates open cells. Include alpha-tested
        // blockers here as in Gather. Leaf transmission remains opt-in.
        // A NEGATIVE k is the DIAGNOSTIC MODE: the ceiling is computed with |k|,
        // but the cell stores its own budget breakdown instead of radiance —
        // R = the sky part of the injection, G = the shaded-neighbour part,
        // B = 1 when the cover gate passed (0 = the hemisphere never ran).
        // [VK GIprobe]'s "WRC cell" line then prints one cell's verdict under the
        // crosshair. The frame looks wrong while it is on — every reader gets the
        // breakdown as colour — which is exactly why it is a mode and not a stat.
        const float clampK = abs(wrc.params2.w);
        // Mode 2 needs the hemisphere regardless of the clamp: it is not a meter
        // there, it is the ambient itself — and it must run even with the field
        // bounce at zero (ddgi.params.w), because the field is not what feeds it.
        if (svRays > 0 && (cacheBounce || (clampK > 0.0 && ddgi.params.w > 0.0))) {
            const bool audit = (int(wrc.params4.z) & 8) != 0;
            if (audit) atomicAdd(wrcCtrl.clampSeen, 1u);
            // The cached point is an RT triangle hit. A centimetre-scale push
            // can cross the return wall or window lining at an inside corner.
            const vec3  ro = h.pos + h.nrm * 0.003;
            const float len = max(wrc.params2.x, 0.5);
            const vec2  jc = vec2(fract(float(idx) * 0.3183098862), fract(float(idx) * 0.8660254038));
            // In balanced mode the upward test selects aperture guidance only.
            // Outdoor ground and reveals need the same sky integral as the floor.
            const bool covered = rtIndoorUp(ro, max(len, 4.0), jc) > 0.5;
            const bool daylight = giBalanced && cacheBounce;
            if (covered || daylight) {
                if (!covered) roof = 0.0;
                uint rnd = wrcMix(idx ^ wrcMix(wrc.ctl.y));
                const vec3 up = abs(h.nrm.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
                const vec3 T  = normalize(cross(up, h.nrm));
                const vec3 B  = cross(h.nrm, T);
                const float bounceW = clamp(wrc.params2.y, 0.0, 1.0);
                vec3 injSky = vec3(0.0);
                vec3 injNb  = vec3(0.0);
                OpeningPlanes planes = OpeningPlanes(vec4(0.0),vec4(0.0));
                vec4 cone = vec4(0.0);
                bool windows = cacheBounce && wrc.params3.y > 0.0 && ddgi.prevBase[4].w == 3;
                vec4 second = vec4(0.0);
                vec3 windowEnergy = vec3(0.0), skyEnergy = vec3(0.0);
                vec2 ranges = vec2(0.0), widths = vec2(0.0);
                bool guide = giBalanced ? covered && cacheBounce && ddgi.prevBase[4].w == 3 : windows;
                if (guide && wrc.params3.w > 0.0 && svRays >= 2)
                    cone = openingCone(ro, h.nrm, second, ranges, widths, planes);
                float sparse = windows ? sparseAperture(widths, ranges) : 0.0;
                int aimed = cone.w > 0.0 ? min(svRays/2, max(1,int(wrc.params3.w * 1.5))) : 0;
                for (int i = 0; i < svRays; ++i) {
                    const vec3 local = wrcHemisphere(i, svRays-aimed, rnd);
                    vec3 d = normalize(T * local.x + B * local.y + h.nrm * local.z);
                    float weight = openingSample(cone, second, planes, ranges, h.nrm, i, svRays, aimed,
                        float(rnd & 65535u)/65536.0, local.z*local.z, d);
                    if (weight <= 0.0) continue;
                    vec2 bary;
                    const uint smask = (daylight || giLeavesEnabled()) ? 0x03u : 0x01u;
                    RTHit hs = rtTraceGeometry(ro, d, 0.001, len, smask, bary);
                    // Out of reach is not open sky (r_gi_escape): continue the ray.
                    if (!hs.hit && giBalanced && (int(wrc.params4.z) & 1) != 0 && wrc.params4.y > len) {
                        vec2 fb;
                        RTHit far = rtTraceGeometry(ro, d, len, wrc.params4.y, smask, fb);
                        if (far.hit) { hs = far; bary = fb; }
                    }
                    bool through = windows && throughOpening(cone,second,ranges,d,hs.dist);
                    if (!hs.hit) {
                        vec3 sky = ddgiSkyRadiance(d);
                        if (windows && d.y > 0.0) {
                            if (through) {
                                windowEnergy += sky * sky * weight;
                                if (split) skyEnergy += sky * sky * weight;
                            }
                            sky *= 1.0 + (through ? 1.0-sparse : 1.0) * wrc.params3.y;
                        }
                        injSky += sky * weight;
                        continue;
                    }
                    if (through && bounceW > 0.0) {
                        vec3 reflected = exteriorReturn(hs,bary,d) * bounceW;
                        windowEnergy += reflected * reflected * weight;
                    }
                    // The query also REGISTERS the neighbour cell, and that is
                    // what makes the budget converge room-by-room inward from
                    // the openings — one re-shade interval per hop.
                    vec3 cached; uint ckey;
                    uint updateIdx;
                    const float cw = wrcQuery(hs.pos, hs.nrm, cached, ckey, updateIdx);
                    vec3 rho = vec3(0.0);
                    bool pending = daylight && cw < 1.0 && bounceW > 0.0;
                    if (pending || updateIdx != WRC_NO_UPDATE) rho = wrcHitAlbedo(hs, bary);
                    if (updateIdx != WRC_NO_UPDATE)
                        wrcSubmitLinear(updateIdx, hs.pos, hs.nrm, rho);
                    vec3 incoming = cached * cw;
                    if (pending)
                        incoming += (1.0 - cw) * pendingDaylight(hs, rho, len, wrcMix(rnd + uint(i)));
                    if (giLeavesEnabled() && bounceW > 0.0)
                        incoming += giLeafLight(hs,bary,rnd ^ wrcMix(uint(i)));
                    injNb += incoming * (bounceW * weight);
                }
                injSky *= 1.0 / float(svRays);
                injNb  *= 1.0 / float(svRays);

                const vec3 lw = vec3(0.2126, 0.7152, 0.0722);
                if (cacheBounce) {
                    vec3 directSky = injSky + sqrt(windowEnergy / float(svRays)) * (sparse * wrc.params3.y);
                    if (split)
                        firstSky = injSky + sqrt(skyEnergy / float(svRays)) * (sparse * wrc.params3.y);
                    // The neighbour already owns its source material. Reflect once here,
                    // preserving RGB ratios even for bright, saturated textures. Limit only
                    // recursive transport, independently of sky exposure and time of day.
                    float peak = max(h.albedo.r, max(h.albedo.g, h.albedo.b));
                    vec3 feedback = giBalanced ? h.albedo : h.albedo * (0.8 / max(peak, 0.8));
                    coveredReturn = h.albedo * directSky + feedback * injNb;
                    fieldK = 0.0;   // fieldIrr stays 0: the field term below is a no-op
                    // Only the audit needs the field estimate in cache mode.
                    if (audit && covered) {
                        float spend = 0.0;
                        if (ddgi.params.w > 0.0)
                            spend = dot(ddgiSampleIrradiance(h.pos, h.nrm, h.nrm), lw) * ddgi.params.w;
                        wrcRecordClamp(dot(directSky + injNb, lw), spend);
                    }
                } else {
                    fieldIrr = ddgiSampleIrradiance(h.pos, h.nrm, h.nrm);
                    const float spend  = dot(fieldIrr, lw) * ddgi.params.w;
                    // ⚠ k SCALES THE SKY TERM ONLY. k models the multi-bounce gain an
                    // enclosure applies to PRIMARY injection (1/(1-albedo)); a shaded
                    // neighbour's radiance is already the equilibrium value with that
                    // gain inside it. Multiplying the neighbours by k too was measured
                    // (28-08, diag mode on the test wall: sky 0.0-0.14, neighbours
                    // 0.0-0.24, gate 1.0) to hold a SELF-SUSTAINING bright fixpoint:
                    // interior cells at 0.6 fed each other budgets of ~0.6x2 >= the
                    // field spend, so nothing ever got cut. With the neighbours at
                    // weight 1 the loop gain drops below unity and the bright
                    // equilibrium collapses; the dark (honest) one is what remains.
                    const float budget = dot(injSky, lw) * clampK + dot(injNb, lw);
                    fieldK = ddgi.params.w;
                    if (spend > budget)
                        fieldK *= budget / max(spend, 1e-6);
                    if (audit) wrcRecordClamp(budget, spend);
                }
                diagOut = vec3(dot(injSky, lw), dot(injNb, lw), 1.0);
            } else {
                // Reuse the existing open-sky rejection on exterior cells.
                roof = 0.0;
            }
        }
    } else if (svRays > 0) {
        // Cheap decorrelation: the cell index mixed with the frame. Per-cell rather
        // than per-thread so a cell varies its directions between RE-SHADES, which
        // is what lets the EMA below converge instead of re-averaging one fixed set.
        uint rnd = wrcMix(idx ^ wrcMix(wrc.ctl.y));
        const vec3 up = abs(h.nrm.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        const vec3 T  = normalize(cross(up, h.nrm));
        const vec3 B  = cross(h.nrm, T);
        const vec3 o  = h.pos + h.nrm * 0.02;
        const float len = max(wrc.params2.x, 0.5);
        // r_wrc_bounce: what a ray that HITS is worth. Zero is the binary
        // occluder this started as; above zero the ray asks the cache what that
        // surface is radiating, which is the ONLY way the sunlit yard five metres
        // outside the window stops counting as a wall. See the note in
        // vk_console_min.cpp over ps_r_wrc_bounce.
        const float bounceW = clamp(wrc.params2.y, 0.0, 1.0);
        bounceApplied = bounceW;
        vec3 sum = vec3(0.0);
        for (int i = 0; i < svRays; ++i) {
            const vec3 local = wrcHemisphere(i, svRays, rnd);
            const vec3 d = normalize(T * local.x + B * local.y + h.nrm * local.z);
            if (bounceW <= 0.0) {
                // Any-hit: cheaper, and all the binary term ever needed.
                if (!rtOccluded(o, d, 0.01, len)) sum += ddgiSkyRadiance(d);
                continue;
            }
            // Closest-hit, because a hit now has to be IDENTIFIED, not just detected.
            vec2 bary;
            const RTHit hs = rtTraceGeometry(o, d, 0.01, len, 0xFFu, bary);
            if (!hs.hit) { sum += ddgiSkyRadiance(d); continue; }

            // ⚠ THE SAME CHAIN THE GATHER USES, AND DELIBERATELY SO. `lattice` is the
            // probe field's answer for that patch; the cache overrides it where it has
            // one. Spelling it differently here would make the second bounce disagree
            // with the first about how bright the world is, and the disagreement would
            // read as an exposure shift the moment this knob moved off zero.
            vec3 cached; uint ckey;
            uint updateIdx;
            const float cw = wrcQuery(hs.pos, hs.nrm, cached, ckey, updateIdx);
            vec3 albedo = vec3(0.0);
            if (cw < 1.0 || updateIdx != WRC_NO_UPDATE)
                albedo = wrcHitAlbedo(hs, bary);
            if (updateIdx != WRC_NO_UPDATE)
                wrcSubmitLinear(updateIdx, hs.pos, hs.nrm, albedo);
            if (cw >= 1.0) {
                sum += cached * bounceW;
            } else {
                const vec3 lat = albedo * ddgiSampleIrradiance(hs.pos, hs.nrm, -d);
                sum += mix(lat, cached, cw) * bounceW;
            }
        }
        // Cosine-weighted sampling => (1/N)*sum(L) estimates E/pi, which is exactly
        // what shIrradianceC (and therefore ddgiSkyIrradiance) returns. So a UNIFORM
        // sky with open/N directions clear reproduces the old `irradiance * skyVis`
        // product; everything this changes is the case where the sky is not uniform
        // across the visible directions — which is every aperture.
        skyIrr = sum * (1.0 / float(svRays));
    } else {
        skyIrr = ddgiSkyIrradiance(h.nrm);
    }

    // The hemisphere above already carries the bounced light for the fraction of it
    // that was integrated, so the field-bounce term is faded out by exactly that much
    // — replace, do not add. See the fieldBounce note in gi_surface.glsl.
    // Diagnostic mode: the breakdown replaces the radiance, raw — no EMA, no
    // firefly clamp — so what the dump prints is THIS shade's measurement, not a
    // history of several. See the diag note above.
    if (diag && wrc.params2.z > 0.5) {
        wrcList[resultSlot] = wrcPackRad(diagOut);
        return;
    }

    vec3 r, reflectedSun, first = vec3(0.0);
    if (fieldK >= 0.0) {
        // The clamp path: the SAME term giShadeSurface would add (same lookup,
        // same V = h.nrm), sampled out here so the ceiling can be applied to it.
        // With r_wrc_field_clamp at 0 fieldK stays -1 and the else below is the
        // old arithmetic bit for bit.
        r = giShadeSurface(h, h.nrm, skyIrr, 0.0, roof, reflectedSun);
        if (split) first = r + h.albedo * firstSky;
        r += coveredReturn + h.albedo * fieldIrr * fieldK;
    } else {
        r = giShadeSurface(h, h.nrm, skyIrr, ddgi.params.w * (1.0 - bounceApplied), roof, reflectedSun);
    }
    // In normal play the plane holds the cell's reflected sun for Gather's
    // near-field replacement (r_gather_near_sun). Same clamp and EMA.
    const bool sunPlane = split && (ddgi.edge2.w == 31.0 || (ddgi.edge2.w == 0.0 && wrc.params4.x > 0.0));
    if (sunPlane) {
        // GP06 follows the same clamp and EMA as total cell radiance.
        first = reflectedSun;
    }

    // Mode 2 reads cells FROM cells, so one poisoned answer would be re-inhaled
    // by every neighbour's bounce ray and the EMA would never let go — the
    // latched-loop class (SSIL/NaN). RGB9E5 cannot HOLD a NaN, but PACKING one
    // produces finite garbage at any brightness, so the guard has to run before
    // the pack, not after. Dropping the store just re-queues the cell:
    // `shaded` keeps saying "no answer yet" and readers keep falling back.
    if (any(isnan(r)) || any(isinf(r))) {
        wrcList[wrc.ctl.z + gid] = WRC_NO_UPDATE;
        return;
    }

    // The same clamp the probe rays apply, for the same reason and then some: a
    // firefly in a probe lives for the ~30 frames of its hysteresis, but a firefly
    // in a CELL is read by every ray that lands there until the cell is re-shaded,
    // so it would be a bright dot fixed to a place in the world.
    const float m = max(max(r.r, r.g), r.b);
    if (m > ddgi.params.z) {
        r *= ddgi.params.z / m;
        if (split) first *= ddgi.params.z / m;
    }

    // Blend against what the cell already held. A cell is re-shaded every few
    // frames, and its two neighbours in time can differ by a shadow edge sweeping
    // across it — the EMA is what turns that into a fade instead of a flicker.
    // A cell shaded for the FIRST time takes the new value whole: blending it
    // against the zero it was cleared to would print a dark patch that takes
    // several re-shades to disappear.
    //
    // ⭐ ASYMMETRIC (r_wrc_ema_up, params3.x): brightening moves at a fraction of
    // the darkening rate. 📏Measured 28-08 (diag mode, the canonical wall's
    // level-2 cell from 34 m): the 8-ray hemisphere catches the aperture with
    // 0..4 rays, so the sky term arrives QUANTISED in steps of sky/8
    // (0.00/0.14/0.28/0.42/0.56) and a symmetric EMA rides that shot noise up as
    // readily as down — the cell breathed 0.10-0.27 where the fine-level answer
    // is 0.08, and the receiver's field ceiling (r_gather_field_clamp) inherited
    // the inflation: "the windows still glow from 50 m". Slowing only the upward
    // moves parks the cell near the LOW quantile — the honest side for an
    // enclosure, where overshoot is exactly what prints "the lights are on".
    // Steady inputs (open sky, direct sun, the trilinear field read) have no
    // such quantisation and only feel a slower ramp on GENUINE brightening
    // (a lamp lit, a door opened) — a few re-shade intervals instead of one.
    // 1 = symmetric, the old arithmetic bit-exact.
    const uint sh = wrcCell[idx].shaded;
    if (sh != 0u) {
        const vec3  old = wrcUnpackRad(wrcCell[idx].rad);
        float w = clamp(wrc.params.w, 0.02, 1.0);
        const vec3 lw = vec3(0.2126, 0.7152, 0.0722);
        // ⚠⚠ COARSE LEVELS ONLY (06-09). Measured in the canonical Cordon room, one
        // run, same wall: with the asymmetry on every level the NEAR room sat at
        // cell 0.008-0.014 / field 0.02 / wall 0.003; r_wrc_ema_up 1 lifted it to
        // cell 0.05-0.08 / field 0.06 / wall 0.016 - x3-5 on the whole interior.
        // The low-quantile parking that cures "the lights are on from 50 m" is a
        // x4 darkening bias up close, where the 8-ray aperture lottery is the
        // SAME shot noise but the receiver reads the cell directly. Level 0-1
        // (inside ~25 m) stays symmetric; the distant-room cure keeps level >= 2.
        // The level alone moved that 25 m: a 6.25 cm base cell starts level 2 at
        // 12.5 m, and the Agroprom tunnel past it came out 35% under path tracing
        // (15 Dec 2026). Test the distance too.
        const bool distant = wrcLevel(h.pos) >= 2 && distance(h.pos, wrc.camPos.xyz) >= 25.0;
        if (dot(r, lw) > dot(old, lw) && distant) w *= clamp(wrc.params3.x, 0.01, 1.0);
        // Only accelerate a material change in radiance during a lighting
        // transition. Keep low-amplitude sampling noise on the normal EMA.
        if (!distant && wrc.params3.z > 0.0) {
            float change = dot(abs(r - old), lw) / max(dot(r + old, lw), 0.025);
            float fresh = 0.72 + 0.14 * max(0.0, wrc.params3.z - 1.0);
            w = mix(w, max(w, fresh), min(wrc.params3.z, 1.0) * smoothstep(0.10, 0.40, change));
        }
        if (split && wrcList[plane] != 0xffffffffu)
            first = mix(wrcUnpackRad(wrcList[plane]), first, w);
        r = mix(old, r, w);
    }

    // The publish dispatch commits all results after neighbour reads finish.
    if (split)
        wrcList[plane] = (sunPlane || (ddgi.edge2.w != 0.0 && wrc.params2.z > 1.5 && fieldK == 0.0)) ? wrcPackRad(first) : 0xffffffffu;
    wrcList[resultSlot] = wrcPackRad(r);
}
