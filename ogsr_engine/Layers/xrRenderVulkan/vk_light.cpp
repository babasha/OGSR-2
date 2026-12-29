// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

// xrRenderVulkan — dynamic light registry. See vk_light.h.
#include "stdafx.h"
// After the PCH include: MSVC /Yu drops everything above it.
extern int ps_r_light_cap;    // r_light_cap (vk_console_min.cpp) -- global, so declared outside the VK namespaces
extern int ps_r_shadow_lite;  // r_shadow_lite: no point-light shadow cubes
#include "vk_render_view.h"
#include "vk_light.h"
#include "vk_ddgi.h"
#include "../../xr_3da/fixture_state.h"
extern float ps_r_ddgi_light;
#include "vk_pass_gather.h"
#include "vk_Visual.h"
#include "vk_pass_world.h"
#include "vk_Particles.h"
#include "vk_gpu_particles.h"
#include "../../xrParticles/psystem.h"
#include "../../xr_3da/fmesh.h"
#include <cmath>
#include "vk_world_material.h"
#include "vk_world_gpu.h"
#include "vk_TreeManager.h"       // ReadbackRanges
extern int ps_r_ddgi_lights;
#include "shaders/flame_pulse.glsl"
#include "vk_color_space.h"        // ColorSpace::LinearizeRGB — authored light colours are sRGB
#include "../../xr_3da/device.h"   // RV().frameIndex (per-frame idempotence)
#include "vk_lamp_rays.h"
#include "../../xr_3da/IGame_Level.h" // g_pGameLevel->ObjectSpace (static collision: the sector of a point)

#include <algorithm>

extern int   ps_r_light_debug; // r_light_debug — log the collected light set every ~2 s
extern int   ps_r_spot_pool;   // r_spot_pool — active spot-shadow tiles (1..kMaxShadowSpots)
extern int   ps_r_flash_shadow; // r_flash_shadow — 0 = flashlights take no spot tile
extern int   ps_r_point_pool;  // r_point_pool — active point-shadow cubes (1..kMaxShadowPoints)
extern float ps_r_point_boost; // r_point_boost — campfire glow intensity × (volumetric points)
extern float ps_r_point_range; // r_point_range — campfire light reach × (volumetric points)

namespace VK {

namespace {
    // All vkLight instances ever created and not yet destroyed (active or not).
    // Game code holds them via ref_light (refcounted) — the destructor
    // unregisters. Count is tens, not thousands; O(n) scans are fine.
    xr_vector<vkLight*> s_registry;

    // Lights farther than (range + this) from the eye can't visibly contribute.
    constexpr float kCullDistance = 120.f;

    // Point lights only get the shadow budget when reasonably close/big — the
    // torch's tiny companion omni or far lamps shouldn't steal it from a fire.
    constexpr float kPointShadowMaxDist = 30.f;
    using FixtureState::kLampSlope;
    constexpr float kPointShadowMinRange = 3.f;
}

// The registry is touched from the game thread (create/destroy), the extract (CollectFrame) and, for the
// SynthCones backing lights, from the record pass: one lock, held only for the scan/insert/erase.
static std::mutex s_registryMx;
static std::atomic<u32> s_nextUid{1};

vkLight::vkLight()
{
    uid = s_nextUid.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> g(s_registryMx);
    s_registry.push_back(this);
}
// Under s_glowMx. Glows go with their effect, flames with their light.
static std::mutex s_glowMx;
static std::unordered_map<const void*, Lights::Glow> s_glows;   // by particle effect
struct Flame { float shape[3]; };
static std::unordered_map<const void*, Flame> s_flames;         // by light, KeyOf

vkLight::~vkLight()
{
    {
        std::lock_guard<std::mutex> g(s_glowMx);
        if (const auto it = s_flames.find(Lights::KeyOf(this)); it != s_flames.end()) s_flames.erase(it);
    }
    std::lock_guard<std::mutex> g(s_registryMx);
    auto it = std::find(s_registry.begin(), s_registry.end(), this);
    if (it != s_registry.end()) s_registry.erase(it);
}

// Called under RegistryMutex for both level and model emitters.
void vkLight::SetEmitter(const SkinEmitter& src, const Fmatrix& xf)
{
    xf.transform_tiny(pos, src.center);
    active = shadow = true;
    flame = src.flame;
    emitterRadius = src.radius;
    xf.transform_dir(emitterFace, src.face);
    emitterFace.normalize_safe();
    const auto& rgb = src.intensity;
    color.set(rgb.x, rgb.y, rgb.z, 1.f);
    range = sqrtf(std::max({rgb.x, rgb.y, rgb.z}) / (flame ? 0.0005f : 0.25f));
}

namespace Lights {

// A lamp lights the terrain only from the sector of the ground above it. X-Ray already
// splits a level into sectors -- every collision triangle carries one (on Cordon the
// village basement, Sidorovich's bunker and each house room are their own; outdoors is
// one big sector) -- and the stock engine finds the sector of a point by the triangle
// straight under it. So: the triangle under the lamp against the topmost one above it.
// Different sectors = the lamp is enclosed under the ground (a basement under the
// village) and never reaches the surface. Nothing above = open sky, nothing under =
// open air: both reach. Static geometry only -- immutable after load, and RayPick
// gives every call its own collider, so any thread may ask.
static bool LampReachesTerrain(const Fvector& p, u32& below, u32& above)
{
    below = above = u32(-1);
    if (!g_pGameLevel) return true;
    CObjectSpace& os = g_pGameLevel->ObjectSpace;
    const CDB::TRI* tris = os.GetStaticTris();
    if (!tris) return true;
    constexpr float kProbe = 200.f;   // m; the level's whole height range
    const Fvector down{ 0.f, -1.f, 0.f };
    collide::rq_result R;
    if (!os.RayPick(p, down, kProbe, collide::rqtStatic, R, nullptr) || R.O || R.element < 0) return true;
    below = tris[R.element].sector;
    const Fvector top{ p.x, p.y + kProbe, p.z };
    if (!os.RayPick(top, down, kProbe, collide::rqtStatic, R, nullptr) || R.O || R.element < 0) return true;
    above = tris[R.element].sector;
    return above == below;
}

// ---- Tube lamps -------------------------------------------------------------
// A fluorescent tube is level geometry: a self-lit shader marks one, and other static
// meshes draw the same texels of the same texture with an ordinary shader. A point lamp
// standing among such tubes shines from their whole length.
namespace {
    xr_vector<Tube> s_tubes;   // built at level load, read-only afterwards

    struct TubeMesh {
        vkFVisual* visual;
        xr_vector<Fvector> p;
        xr_vector<float>   uv;    // two per vertex
        xr_vector<u16>     idx;
    };
    struct TubeShape { Tube tube; float length, width; };
    struct TubeLook { const char* texture; float lo[2], hi[2]; float length, width; };

    // Connected pieces (welded to 1 mm) of the triangles in `tris`.
    xr_vector<xr_vector<u16>> Pieces(const TubeMesh& m, const xr_vector<u16>& tris)
    {
        xr_map<u64, u32> weld;
        xr_vector<u32> parent(m.p.size()), id(m.p.size());
        for (u32 v = 0; v < m.p.size(); ++v) {
            const Fvector& p = m.p[v];
            const u64 key = vkEmitterPositionKey(p);
            id[v] = weld.emplace(key, v).first->second;
            parent[v] = v;
        }
        const auto root = [&](u32 v) { while (parent[v] != v) v = parent[v] = parent[parent[v]]; return v; };
        for (size_t t = 0; t + 2 < tris.size(); t += 3) {
            parent[root(id[tris[t]])] = root(id[tris[t + 1]]);
            parent[root(id[tris[t + 1]])] = root(id[tris[t + 2]]);
        }
        xr_map<u32, u32> slot;
        xr_vector<xr_vector<u16>> out;
        for (size_t t = 0; t + 2 < tris.size(); t += 3) {
            const auto it = slot.emplace(root(id[tris[t]]), u32(out.size()));
            if (it.second) out.emplace_back();
            for (int k = 0; k < 3; ++k) out[it.first->second].push_back(tris[t + k]);
        }
        return out;
    }

    // The long axis of a piece and its two cross sizes; true for a thin closed rod.
    bool Rod(const TubeMesh& m, const xr_vector<u16>& piece, TubeShape& out)
    {
        Fvector mean{0, 0, 0};
        for (u16 v : piece) mean.add(m.p[v]);
        mean.div(float(piece.size()));
        float c[3][3] = {};
        for (u16 v : piece) {
            Fvector d; d.sub(m.p[v], mean);
            const float e[3] = {d.x, d.y, d.z};
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) c[i][j] += e[i] * e[j];
        }
        Fvector axis{0.577f, 0.578f, 0.577f};
        for (int it = 0; it < 24; ++it) {
            Fvector n{c[0][0]*axis.x + c[0][1]*axis.y + c[0][2]*axis.z,
                      c[1][0]*axis.x + c[1][1]*axis.y + c[1][2]*axis.z,
                      c[2][0]*axis.x + c[2][1]*axis.y + c[2][2]*axis.z};
            if (n.magnitude() < 1e-12f) return false;
            axis.normalize(n);
        }
        Fvector e1, e2;
        e1.crossproduct(axis, _abs(axis.y) < 0.9f ? Fvector{0, 1, 0} : Fvector{1, 0, 0}).normalize();
        e2.crossproduct(axis, e1);
        float xx = 0, yy = 0, xy = 0;
        for (u16 v : piece) {
            Fvector d; d.sub(m.p[v], mean);
            const float x = d.dotproduct(e1), y = d.dotproduct(e2);
            xx += x * x; yy += y * y; xy += x * y;
        }
        const float turn = 0.5f * atan2f(2.f * xy, xx - yy);
        Fvector side[3];
        side[0] = axis;
        side[1].mul(e1, cosf(turn)).mad(e2, sinf(turn));
        side[2].mul(e1, -sinf(turn)).mad(e2, cosf(turn));
        float size[3], mid[3];
        for (int k = 0; k < 3; ++k) {
            float lo = flt_max, hi = -flt_max;
            for (u16 v : piece) { const float t = m.p[v].dotproduct(side[k]); lo = _min(lo, t); hi = _max(hi, t); }
            size[k] = hi - lo; mid[k] = 0.5f * (hi + lo);
        }
        const float wide = _max(size[1], size[2]), thin = _min(size[1], size[2]);
        if (size[0] < 5.f * wide || thin < 0.3f * wide || wide > 0.2f || thin < 0.005f) return false;
        out.tube.centre.mul(side[0], mid[0]).mad(side[1], mid[1]).mad(side[2], mid[2]);
        out.tube.axis = axis;
        out.tube.half = 0.5f * size[0];
        out.tube.radius = 0.5f * thin;
        out.length = size[0];
        out.width = wide;
        return true;
    }

    // Positions, texture coordinates and drawn indices of level statics, in one readback.
    bool ReadMeshes(const xr_vector<vkFVisual*>& visuals, xr_vector<TubeMesh>& meshes, size_t& bytes)
    {
        xr_vector<RbRange> ranges;
        bytes = 0;
        for (vkFVisual* v : visuals) {
            u32 first, count;
            WorldGPU::DrawnSlice(v, first, count);
            const auto& g = v->m_mesh;
            meshes.push_back({v, {}, {}, {}});
            meshes.back().idx.resize(count);
            ranges.push_back({g.p_rm_Vertices->GetHandle(), VkDeviceSize(g.vBase) * g.vStride, VkDeviceSize(g.vCount) * g.vStride, bytes});
            bytes += size_t(g.vCount) * g.vStride;
            ranges.push_back({g.p_rm_Indices->GetHandle(), VkDeviceSize(first) * 2, VkDeviceSize(count) * 2, bytes});
            bytes += size_t(count) * 2;
        }
        xr_vector<u8> blob;
        if (!ReadbackRanges(ranges, bytes, blob)) return false;

        for (size_t i = 0; i < meshes.size(); ++i) {
            TubeMesh& m = meshes[i];
            const auto& g = m.visual->m_mesh;
            const u8* vertex = blob.data() + ranges[2 * i].dst;
            m.p.resize(g.vCount);
            m.uv.resize(size_t(g.vCount) * 2);
            for (u32 v = 0; v < g.vCount; ++v, vertex += g.vStride) {
                memcpy(&m.p[v], vertex, sizeof(Fvector));
                s16 tc[2];
                memcpy(tc, vertex + g.tcOffset, sizeof(tc));
                m.uv[2 * v] = tc[0] / 1024.f;        // level statics: short2, 1/1024
                m.uv[2 * v + 1] = tc[1] / 1024.f;
            }
            memcpy(m.idx.data(), blob.data() + ranges[2 * i + 1].dst, m.idx.size() * 2);
            for (u16& k : m.idx) if (k >= g.vCount) k = 0;
        }
        return true;
    }

    // Nearest hit of a ray with the triangles (three corners each), or `limit`.
    float CastRay(const xr_vector<Fvector>& tris, const Fvector& from, const Fvector& dir, float limit)
    {
        for (size_t i = 0; i + 2 < tris.size(); i += 3) {
            Fvector e1, e2, p, s, q;
            e1.sub(tris[i + 1], tris[i]); e2.sub(tris[i + 2], tris[i]);
            p.crossproduct(dir, e2);
            const float det = e1.dotproduct(p);
            if (_abs(det) < 1e-12f) continue;
            s.sub(from, tris[i]);
            const float u = s.dotproduct(p) / det;
            if (u < 0.f || u > 1.f) continue;
            q.crossproduct(s, e1);
            const float v = dir.dotproduct(q) / det;
            if (v < 0.f || u + v > 1.f) continue;
            const float t = e2.dotproduct(q) / det;
            if (t > 0.f && t < limit) limit = t;
        }
        return limit;
    }

    // The housing around a tube: walls on both sides that end somewhere towards the open one.
    void FindHousing(Tube& t, const xr_vector<Fvector>& tris)
    {
        constexpr float kFar = 0.6f;
        const auto cast = [&](const Fvector& from, const Fvector& dir) { return CastRay(tris, from, dir, kFar); };
        Fvector e1, e2, open{0, 0, 0};
        e1.crossproduct(t.axis, _abs(t.axis.y) < 0.9f ? Fvector{0, 1, 0} : Fvector{1, 0, 0}).normalize();
        e2.crossproduct(t.axis, e1);
        for (u32 k = 0; k < 64; ++k) {
            const float angle = PI_MUL_2 * k / 64.f;
            Fvector dir; dir.mul(e1, cosf(angle)).mad(e2, sinf(angle));
            if (cast(t.centre, dir) >= kFar) open.add(dir);
        }
        if (open.magnitude() < 1.f) return;
        open.normalize();
        Fvector side; side.crossproduct(t.axis, open).normalize();

        float depth = flt_max, wide = 0.f;
        for (float sign : {1.f, -1.f}) {
            float lat = -1.f, dep = 0.f;
            int degree = 0;
            for (; degree < 80; ++degree) {
                const float angle = deg2rad(float(degree));
                Fvector dir; dir.mul(side, sign * cosf(angle)).mad(open, sinf(angle));
                const float hit = cast(t.centre, dir);
                // the wall ends where the ray escapes or jumps to something farther
                if (hit >= kFar || (lat >= 0.f && _abs(hit * cosf(angle) - lat) > 0.03f)) break;
                lat = hit * cosf(angle); dep = hit * sinf(angle);
            }
            if (lat < 0.f || degree >= 80) return;
            depth = _min(depth, dep);
            wide += 0.5f * lat;
        }
        if (depth <= t.radius) return;

        // end walls, just inside the rim; a trough with open ends keeps the largest gap
        float ends = 0.f;
        bool openEnd = false;
        Fvector from; from.mad(t.centre, open, 0.7f * depth);
        for (float sign : {1.f, -1.f}) {
            Fvector dir; dir.mul(t.axis, sign);
            const float limit = t.half + 0.35f, hit = CastRay(tris, from, dir, limit);
            openEnd |= hit >= limit;
            ends += 0.5f * hit;
        }
        t.open = open;
        t.depth = depth;
        t.wide = wide;
        t.gap = openEnd ? 0.31f : std::clamp(ends - t.half, 0.f, 0.30f);
    }

    bool NearTube(const Fvector& p, const Tube& t)
    {
        Fvector d; d.sub(p, t.centre);
        const float along = d.dotproduct(t.axis);
        d.mad(t.axis, -along);
        return _abs(along) <= 0.25f && d.magnitude() <= 0.25f;
    }

    // The tubes a lamp at p stands among.
    u32 LampTubes(const Fvector& p, u16 (&out)[kMaxLampTubes])
    {
        u32 n = 0;
        for (u32 i = 0; i < s_tubes.size() && n < kMaxLampTubes; ++i) {
            if (NearTube(p, s_tubes[i])) out[n++] = u16(i);
        }
        return n;
    }
}

const Tube& GetTube(u32 index) { return s_tubes[index]; }

float TubeReach(float colorW)
{
    return colorW < -2.5f ? floorf((-colorW - 3.f) / 16384.f) * 0.01f : 0.f;
}
float TubeBare(float colorW)
{
    const float cone = fmodf(floorf((-colorW - 3.f) / 256.f), 64.f);
    return cone < 63.f ? (1.f - cone / 64.f) * 0.25f : 1.f;
}

static xr_vector<vkLight*> s_panels;

void ClearPanels()
{
    for (auto*& light : s_panels) xr_delete(light);
    s_panels.clear();
}

void BuildTubes()
{
    ClearPanels();
    s_tubes.clear();
    const auto usable = [](const vkFVisual* v) {
        const auto& g = v->m_mesh;
        return v->m_pWorldMaterial && g.p_rm_Vertices && g.p_rm_Indices && g.iType == VK_INDEX_TYPE_UINT16 &&
            g.vCount && g.vStride >= g.tcOffset + 4;
    };
    xr_vector<shared_str> textures;
    for (vkFVisual* v : WorldGPU::LeafVisuals())
        if (v->m_bSelfLit && usable(v)) textures.push_back(v->m_pWorldMaterial->name);
    if (textures.empty()) return;

    xr_vector<vkFVisual*> textured;
    for (vkFVisual* v : WorldGPU::LeafVisuals())
        if (usable(v) && std::find(textures.begin(), textures.end(), v->m_pWorldMaterial->name) != textures.end()) textured.push_back(v);
    xr_vector<TubeMesh> meshes;
    size_t bytes = 0;
    if (!ReadMeshes(textured, meshes, bytes)) return;

    // 1) the self-lit rods; each tells what a luminous texel of its texture looks like.
    xr_vector<TubeLook> looks;
    for (const TubeMesh& m : meshes) {
        if (!m.visual->m_bSelfLit) continue;
        xr_vector<vkFVisual::EmitterVertex> vertices(m.p.size());
        for (size_t i = 0; i < m.p.size(); ++i)
            vertices[i] = {m.p[i], m.uv[2*i], m.uv[2*i+1]};
        Fmatrix world;
        world.identity();
        for (const auto& piece : Pieces(m, m.idx)) {
            TubeShape shape;
            const bool rod = Rod(m, piece, shape);
            m.visual->MeasureEmission(vertices, piece);
            if (m.visual->emitters) {
                for (const auto& src : *m.visual->emitters) {
                    auto* light = xr_new<vkLight>();
                    s_panels.push_back(light);
                    std::lock_guard<std::mutex> guard(s_registryMx);
                    light->SetEmitter(src, world);
                    if (rod) {
                        light->levelTube = u32(s_tubes.size()) + 1;
                        light->pos = shape.tube.centre;
                    }
                }
                m.visual->emitters.reset();
            }
            if (!rod) continue;
            TubeLook look{m.visual->m_pWorldMaterial->name.c_str(), {flt_max, flt_max}, {-flt_max, -flt_max}, shape.length, shape.width};
            for (u16 v : piece)
                for (int k = 0; k < 2; ++k) {
                    look.lo[k] = _min(look.lo[k], m.uv[2 * v + k]);
                    look.hi[k] = _max(look.hi[k], m.uv[2 * v + k]);
                }
            looks.push_back(look);
            s_tubes.push_back(shape.tube);
        }
    }
    const u32 selfLit = u32(s_tubes.size());

    // 2) the same rods drawn with an ordinary shader: same texels, same size.
    for (const TubeLook& look : looks)
        for (const TubeMesh& m : meshes) {
            if (m.visual->m_bSelfLit || xr_strcmp(m.visual->m_pWorldMaterial->name.c_str(), look.texture)) continue;
            xr_vector<u16> same;
            for (size_t t = 0; t + 2 < m.idx.size(); t += 3) {
                bool inside = true;
                for (int j = 0; j < 3; ++j)
                    for (int k = 0; k < 2; ++k) {
                        const float x = m.uv[2 * m.idx[t + j] + k];
                        inside &= x > look.lo[k] - 0.004f && x < look.hi[k] + 0.004f;
                    }
                if (inside) same.insert(same.end(), m.idx.begin() + t, m.idx.begin() + t + 3);
            }
            for (const auto& piece : Pieces(m, same)) {
                TubeShape shape;
                if (!Rod(m, piece, shape) || shape.length < 0.8f * look.length || shape.length > 1.25f * look.length ||
                    shape.width < 0.6f * look.width || shape.width > 1.6f * look.width) continue;
                bool known = false;
                for (const Tube& t : s_tubes) known |= t.centre.distance_to_sqr(shape.tube.centre) < 0.02f * 0.02f;
                if (!known) s_tubes.push_back(shape.tube);
            }
        }
    // 3) the housings, from whatever opaque statics stand around the tubes.
    constexpr float kAround = 0.7f;
    const auto reaches = [](const Fvector& lo, const Fvector& hi, const Tube& t) {
        Fvector near_{std::clamp(t.centre.x, lo.x, hi.x), std::clamp(t.centre.y, lo.y, hi.y), std::clamp(t.centre.z, lo.z, hi.z)};
        return near_.distance_to(t.centre) < t.half + kAround;
    };
    xr_vector<vkFVisual*> around;
    for (vkFVisual* v : WorldGPU::LeafVisuals()) {
        // glass, glows, light planes and water (alpha ref -2 and below) stop no light
        if (!usable(v) || v->m_bSelfLit || v->m_fAlphaRef < -1.5f) continue;
        for (const Tube& t : s_tubes)
            if (reaches(v->vis.box.min, v->vis.box.max, t)) { around.push_back(v); break; }
    }
    xr_vector<TubeMesh> walls;
    size_t wallBytes = 0;
    u32 housed = 0;
    if (ReadMeshes(around, walls, wallBytes)) {
        for (Tube& t : s_tubes) {
            xr_vector<Fvector> tris;
            const auto isTube = [&](const Fvector& p) {
                for (const Tube& other : s_tubes) {
                    Fvector d; d.sub(p, other.centre);
                    d.mad(other.axis, -std::clamp(d.dotproduct(other.axis), -other.half, other.half));
                    if (d.magnitude() < other.radius + 0.006f) return true;
                }
                return false;
            };
            for (const TubeMesh& m : walls)
                for (size_t k = 0; k + 2 < m.idx.size(); k += 3) {
                    const Fvector& a = m.p[m.idx[k]];
                    const Fvector& b = m.p[m.idx[k + 1]];
                    const Fvector& c = m.p[m.idx[k + 2]];
                    Fvector lo = a, hi = a;
                    lo.min(b); lo.min(c); hi.max(b); hi.max(c);
                    if (!reaches(lo, hi, t) || (isTube(a) && isTube(b) && isTube(c))) continue;
                    tris.push_back(a); tris.push_back(b); tris.push_back(c);
                }
            FindHousing(t, tris);
            housed += t.depth > 0.f;
        }
    }
    Msg("[VK Light] lamp tubes: %u self-lit, %u more of the same look, %u in a housing (%u meshes read, %u KB)",
        selfLit, u32(s_tubes.size()) - selfLit, housed, u32(meshes.size() + walls.size()), u32((bytes + wallBytes) >> 10));
    if (ps_r_light_debug)
        for (const Tube& t : s_tubes)
            Msg("[VK Light] tube at (%.3f,%.3f,%.3f) axis (%.2f,%.2f,%.2f) length %.3f radius %.4f; rim %.3f wide %.3f gap %.3f open (%.2f,%.2f,%.2f)",
                t.centre.x, t.centre.y, t.centre.z, t.axis.x, t.axis.y, t.axis.z, 2.f * t.half, t.radius,
                t.depth, t.wide, t.gap, t.open.x, t.open.y, t.open.z);
}

static bool duplicatesFixture(vkLight& candidate, bool& nearFixture)
{
    if (candidate.particle) {
        // Use the same neighbourhood as FlameOf, including the spawn point of a moving spray.
        for (const auto* real : s_registry) {
            if (!real->active || real->particle || real->range < 0.05f) continue;
            if (real->type != IRender_Light::POINT && real->type != IRender_Light::SPOT) continue;
            if (real->pos.distance_to_sqr(candidate.pos) <= 1.f ||
                real->pos.distance_to_sqr(candidate.particleOrigin) <= 1.f) return true;
        }
        return false;
    }
    const bool panel = candidate.emitterRadius > 0.f && !candidate.flame;
    if (!candidate.synthBeam && !panel) return false;
    // An old aim cannot be compared with the spot's current one: keep the last verdict.
    const bool keep = candidate.ownedBySpot && !candidate.freshAim;
    candidate.freshAim = false;
    for (const auto* real : s_registry) {
        // Keep the old window near an offset bulb even if its pivot misses the glass.
        if (panel && !real->emitterRadius && !real->synthBeam && !real->flashlight &&
            (real->type == IRender_Light::POINT || real->type == IRender_Light::SPOT) &&
            real->pos.distance_to_sqr(candidate.pos) <= 1.f) nearFixture = true;
        // A lens whose effective reach contains a spot is part of its
        // fixture. Do not add another local light for the luminous glass.
        if (panel) {
            if (!real->emitterRadius && real->type == IRender_Light::POINT) {
                if (candidate.levelTube && NearTube(real->pos, s_tubes[candidate.levelTube - 1])) return true;
                if (real->active && real->range >= 0.05f &&
                    real->pos.distance_to_sqr(candidate.pos) <= candidate.emitterRadius * candidate.emitterRadius) return true;
            }
            if (real->active && real->type == IRender_Light::SPOT &&
                real->pos.distance_to_sqr(candidate.pos) < candidate.range*candidate.range) return true;
            continue;
        }
        if (!real->active || real->synthBeam || real->flashlight ||
            real->type != IRender_Light::SPOT || real->range < 0.05f) continue;
        if (real->pos.distance_to_sqr(candidate.pos) < 9.f &&
            (keep || real->dir.dotproduct(candidate.dir) > cosf(real->cone * 0.5f))) {
            candidate.ownedBySpot = true;
            return true;
        }
    }
    if (!keep) candidate.ownedBySpot = false;
    return false;
}

// The flame a fire's light stands in, as a disc swept upwards: radius, height of its
// middle above the light, half its height. Follows the particles over about a second.

static bool FlameOf(const void* light, const Fvector& pos, float (&out)[3])
{
    std::lock_guard<std::mutex> lock(s_glowMx);
    Glow sum;
    Fvector square{};
    {
        // A still picture beside moving flames is their halo.
        bool burns = false;
        for (const auto& kv : s_glows) burns |= kv.second.burns && kv.second.mean.distance_to_sqr(pos) <= 1.f;
        for (const auto& kv : s_glows) {
            const Glow& g = kv.second;
            if (g.mean.distance_to_sqr(pos) > 1.f || g.burns != burns) continue;   // another fire
            sum.weight += g.weight;
            sum.mean.mad(g.mean, g.weight);
            for (int k = 0; k < 3; ++k) square[k] += g.weight * (g.var[k] + g.mean[k] * g.mean[k]);
        }
    }
    auto it = s_flames.find(light);
    if (sum.weight > 0.f) {
        sum.mean.div(sum.weight);
        for (int k = 0; k < 3; ++k) sum.var[k] = _max(0.f, square[k] / sum.weight - sum.mean[k] * sum.mean[k]);
        // The even disc and segment of the same spread.
        const float now[3] = { sqrtf(2.f * (sum.var.x + sum.var.z)), sum.mean.y - pos.y, sqrtf(3.f * sum.var.y) };
        if (it == s_flames.end()) it = s_flames.emplace(light, Flame{ { now[0], now[1], now[2] } }).first;
        else {
            const float k = 1.f - expf(-RV().fTimeDelta);
            for (int i = 0; i < 3; ++i) it->second.shape[i] += (now[i] - it->second.shape[i]) * k;
        }
    }
    if (it == s_flames.end()) return false;   // its particles were never seen
    for (int i = 0; i < 3; ++i) out[i] = it->second.shape[i];
    return true;
}

const FrameLights& CollectFrame(const Fvector& eye)
{
    // One set per frame slot (two-slot pipeline): extract of frame N+1 builds its own while record of frame N still reads
    // frame N's. RV() resolves by role, so the tag below is the tag of THIS role's frame.
    struct SlotLights { FrameLights f; u32 tag = u32(-1); };
    static RT::PerSlot<SlotLights> s_slots;
    SlotLights& sl = s_slots.cur();
    FrameLights& s_frame = sl.f;
    if (sl.tag == RV().frameIndex) return s_frame;   // already built this frame
    sl.tag = RV().frameIndex;
    s_frame = FrameLights{};
    std::lock_guard<std::mutex> registryLock(s_registryMx);
    static thread_local vkLight* srcL[kMaxClusterLights];   // live pointers, used ONLY while this function builds the copy

    struct Cand { vkLight* l; float d2; bool reflector; float relevance; bool nearFixture = false; };
    static thread_local xr_vector<Cand> cands;   // scratch
    cands.clear();

    const bool rays = LampRays::Active();   // no lamp has a map: a ray shadows every one
    const bool sectorCull = !rays && (!DDGI::Enabled() || !GatherPass::SampleLamps());
    const bool bounce = DDGI::Enabled() && ps_r_ddgi_light > 0.f && ps_r_ddgi_lights > 0;
    // Lock order: registry -> fixture state. Fixture setters never enter the registry.
    std::unique_lock<std::mutex> fillLock(FixtureState::guard);
    for (vkLight* l : s_registry)
    {
        if (!l->active || (bounce && FixtureState::fills.count(l))) continue;
        if (l->type != IRender_Light::POINT && l->type != IRender_Light::SPOT
            && l->type != IRender_Light::OMNIPART) continue;
        if (l->emitterRadius > 0.f) {
            // Cull subpixel emitters by their projected range.
            if (eye.distance_to(l->pos) > l->emitterRadius * float(RV().dwHeight)) continue;
        } else if (l->range < 0.05f) continue;
        const float cull = l->range + kCullDistance;
        const float d2 = eye.distance_to_sqr(l->pos);
        if (d2 > cull * cull) continue;
        // Rank by incident power and the projected portion facing the camera.
        // A source behind the eye can still light a receiver in front of it.
        float rgb[] = {l->color.r, l->color.g, l->color.b};
        if (!l->emitterRadius) ColorSpace::LinearizeRGB(rgb);
        const float power = (rgb[0]*0.2126f + rgb[1]*0.7152f + rgb[2]*0.0722f) *
            (l->emitterRadius ? 1.f : l->range * kLampSlope);
        Fvector delta; delta.sub(l->pos, eye);
        const float front = delta.dotproduct(RV().vCameraDirection);
        const float coverage = 1.f + front / sqrtf(d2 + l->range*l->range);
        const float radius = _max(l->emitterRadius, 0.05f);
        bool nearFixture = false;
        if (duplicatesFixture(*l, nearFixture)) continue;
        cands.push_back({ l, d2, FixtureState::reflectors.count(l) != 0,
            power * coverage / (d2 + radius*radius), nearFixture });
    }

    fillLock.unlock();
    // Only the leading kMaxLights reach all receivers and the shadow pools.
    auto byContribution = [](const Cand& a, const Cand& b) {
        // Keep indicators last. Shadow casters need a chance at the UBO prefix.
        const bool smallA = a.l->emitterRadius > 0.f && !a.l->flame && !a.l->shadow;
        const bool smallB = b.l->emitterRadius > 0.f && !b.l->flame && !b.l->shadow;
        return smallA != smallB ? !smallA : a.relevance > b.relevance;
    };
    if (cands.size() > kMaxClusterLights) {
        std::partial_sort(cands.begin(), cands.begin() + kMaxClusterLights, cands.end(), byContribution);
        cands.resize(kMaxClusterLights);
    } else {
        std::sort(cands.begin(), cands.end(), byContribution);
    }

    // r_light_cap: ONE cap for shading and shadows (both read this list). Before, the Switch capped only what the
    // shader read, and Pass_SunShadow kept rendering spot/point shadow maps for lights nobody shaded (1.5 ms, v66).
    // A flashlight always survives the cap -- it is the light a dark room is played with.
    {
        const size_t cap = size_t(ps_r_light_cap < 0 ? 0 : ps_r_light_cap);
        if (cands.size() > cap) {
            std::stable_partition(cands.begin(), cands.end(), [](const Cand& c) { return c.l->flashlight; });
            size_t keep = cap;
            for (size_t i = 0; i < cands.size() && cands[i].l->flashlight; ++i)
                if (keep < i + 1) keep = i + 1;
            if (cands.size() > keep) cands.resize(keep);
        }
    }

    // Fill the GPU array + pick the shadow budget: a POOL of up to
    // kMaxShadowSpots spots (each gets its own atlas tile) + 1 point cube.
    // Spots compete only when the game flagged them shadow=true (flashlight,
    // synth beams) — a random lamp shouldn't cost a map.
    struct SpotCand { int gi; float eff; bool reachesView = false; };
    SpotCand spotCands[kMaxClusterLights];
    u32      nSpotCands = 0;
    SpotCand pointCands[kMaxClusterLights];   // shadow-flagged points
    u32      nPointCands = 0;

    // POINT range deadband (hysteresis). Campfires animate l->range by ±~0.5 m
    // every frame (flicker). But gpu[].pos[3] is the ONE range shared by shading,
    // fog AND the shadow cube — the cube's far plane + the receiver's depth
    // linearization both key off it. That per-frame jitter forced the cube's
    // cached STATIC faces to re-raster EVERY frame (the static/dynamic split never
    // cached — [VK PointPool] static=1 every frame). Freeze the range inside a 1 m
    // band per light: the visible flicker is colour/intensity (l->color, untouched),
    // not the exact reach, so a frozen radius is imperceptible and the static cube
    // now caches. Keyed by light identity across frames; slot reclaimed by age.
    struct RangeHold { const void* owner = nullptr; float range = 0.f; u32 seen = 0; };
    static RangeHold s_pointRangeHold[kMaxClusterLights];
    const u32 rhFrame = RV().frameIndex;
    auto stablePointRange = [&](const void* owner, float raw) -> float {
        RangeHold* free_ = nullptr; RangeHold* oldest = &s_pointRangeHold[0];
        for (auto& h : s_pointRangeHold) {
            if (h.owner == owner) {
                if (_abs(raw - h.range) > 1.0f) h.range = raw;   // snap only on a real reach change
                h.seen = rhFrame; return h.range;
            }
            if (!h.owner && !free_) free_ = &h;
            if (h.seen < oldest->seen) oldest = &h;
        }
        RangeHold* slot = free_ ? free_ : oldest;               // claim free, else evict LRU
        slot->owner = owner; slot->range = raw; slot->seen = rhFrame;
        return raw;
    };

    for (const Cand& c : cands)
    {
        vkLight* l = c.l;
        const u32 i = s_frame.count++;
        s_frame.volFlag[i]   = l->volumetric ? 1 : 0;
        s_frame.synthFlag[i] = l->synthBeam  ? 1 : 0;
        s_frame.flashFlag[i] = l->flashlight ? 1 : 0;
        srcL[i]              = l;
        s_frame.src[i]       = KeyOf(l);
        s_frame.srcPos[i]    = l->pos;
        s_frame.srcDir[i]    = l->dir;
        s_frame.srcRange[i]  = l->range;
        s_frame.srcCone[i]   = l->cone;
        if (l->type == IRender_Light::SPOT) s_frame.srcTexture[i] = l->texture;
        // Sector test for the lights the UBO carries (the terrain mask is 16 bits wide,
        // like the shadow assignments). Re-asked only after the lamp moved 0.5 m.
        if (i < kMaxLights || sectorCull) {
            if (l->terrainAt.distance_to_sqr(l->pos) > 0.25f) {
                u32 below, above;
                const bool was = l->reachesTerrain;
                l->terrainAt      = l->pos;
                l->reachesTerrain = LampReachesTerrain(l->pos, below, above);
                l->sectorBelow = below; l->sectorAbove = above;
                if (was && !l->reachesTerrain && !l->flashlight)
                    Msg("[VK Light] lamp at (%.1f,%.1f,%.1f) stands in sector %u under sector %u: kept off the terrain",
                        l->pos.x, l->pos.y, l->pos.z, below, above);
            }
            if (i < kMaxLights && !l->reachesTerrain) s_frame.offTerrainMask |= 1u << i;
        }
        GpuLight& g = s_frame.gpu[i];
        // Campfire/brazier tuning: volumetric-flagged POINT lights get the glow +
        // reach multipliers (r_point_boost / r_point_range). Stored into gpu[]
        // so shading, fog AND the shadow cube (which reads gpu[].pos[3]) agree.
        const bool  fire     = (l->type == IRender_Light::POINT) && l->volumetric && l->virtualRadius <= 0.f;
        const float rangeMul = fire ? ps_r_point_range : 1.f;
        const float boost    = fire ? ps_r_point_boost : 1.f;
        // Deadband the POINT reach so a flickering campfire's shadow cube can cache
        // its statics (see s_pointRangeHold). Spots keep their exact range.
        float range3 = l->range * rangeMul;
        // Change support only after selection. Keep the old rank, fixture tests and cube budget.
        if (l->emitterRadius > 0.f && !l->flame && !c.nearFixture) {
            // One lux at the peak channel before windowing (MeasureIslands: 246 cd/unit).
            const float peak = std::max({l->color.r, l->color.g, l->color.b});
            range3 = _max(range3, _min(kCullDistance, sqrtf(peak * 246.f)));
            s_frame.srcRange[i] = range3;
        }
        if (!l->emitterRadius && l->type == IRender_Light::POINT) range3 = stablePointRange(KeyOf(l), range3);
        g.pos[0] = l->pos.x; g.pos[1] = l->pos.y; g.pos[2] = l->pos.z; g.pos[3] = range3;
        // Light colours are authored by eye in item configs / ALife spawn data
        // (torch color_r2, lamp colour, headlights…), i.e. sRGB. Decode here — this is
        // the single collection point feeding BOTH the ≤16-light UBO copy and the
        // clustered SSBO, so one conversion covers every dynamic light in the frame.
        // boost is applied AFTER the decode: it is a radiance scale.
        g.color[0] = l->color.r; g.color[1] = l->color.g; g.color[2] = l->color.b;
        if (!l->emitterRadius) ColorSpace::LinearizeRGB(g.color);
        if (l->flame) {
            const float t = fmodf(RV().fTimeGlobal,6283.185f);
            const float pulse = flamePulse(t);
            for (int channel=0; channel<3; ++channel) g.color[channel]*=pulse;
        }
        // Aperture colour is independent of directional gain.
        for (int c = 0; c < 3; ++c) s_frame.sourceColor[i][c] = g.color[c];
        // Integral of smoothstep over the cone is pi*(1-outer).
        // Fixed unit range slope, shadowed lamps: 5% trimmed log mean of old/unit/R = 0.05214/m.
        constexpr float fluxPerMetre = kLampSlope;
        const float ci = cosf(l->cone * 0.5f);
        const float outer = ci > 0.87f ? 2.f * ci * ci - 1.f : ci;
        const float gain = (c.reflector || l->type == IRender_Light::SPOT) ? 4.f / _max(1e-6f, 1.f - outer) : 1.f;
        // Fires stand in the open, so the same fit runs over the ground 1-3 m
        // away. The result is close to the 200 cd of a real camp fire.
        // A hearth carries the same authored light. In a room under other
        // sectors it takes the slope of the lamps it burns next to.
        const float firePerMetre = l->reachesTerrain ? 0.16f : fluxPerMetre;
        const float intensity = l->emitterRadius > 0.f ? 1.f : boost * (fire ? firePerMetre : fluxPerMetre) * range3 * gain;
        for (int channel = 0; channel < 3; ++channel) g.color[channel] *= intensity;
        const float radius = l->emitterRadius > 0.f ? l->emitterRadius :
            (l->virtualRadius > 0.f ? l->virtualRadius : 0.05f);
        g.color[3] = (l->type == IRender_Light::SPOT) ? 1.f + radius : (c.reflector ? ci - 1.f : 0.f); // negative: reflector, cosine minus one
        Fvector d = l->dir;
        if (d.magnitude() < 1e-5f) d.set(0.f, -1.f, 0.f);
        d.normalize();
        g.dir[0] = d.x; g.dir[1] = d.y; g.dir[2] = d.z;
        g.dir[3] = l->type == IRender_Light::SPOT ? cosf(l->cone * 0.5f) : -radius;
        // A point lamp among luminous tubes shines from their length (light_atten.glsl).
        if (l->type == IRender_Light::POINT && (!l->emitterRadius || l->levelTube) && !s_tubes.empty()) {
            u16 found[kMaxLampTubes];
            u32 n = LampTubes(l->pos, found);
            if (l->levelTube) {
                // This emitter owns one rod, even in a bank of adjacent tubes.
                found[0] = u16(l->levelTube - 1);
                n = 1;
            }
            // A reflector throws its light across the tubes, or this is not their lamp.
            if (n && c.reflector && _abs(d.dotproduct(s_tubes[found[0]].axis)) > 0.3f) n = 0;
            if (n) {
                // One tube of the fixture burns: the level's own luminous one where it
                // has one (those come first in s_tubes). The others are dead glass.
                const Tube& lit = s_tubes[found[0]];
                const Fvector axis = lit.axis;
                float reach = 0.f;
                for (u32 k = 0; k < n; ++k) {
                    const Tube& t = s_tubes[found[k]];
                    Fvector off; off.sub(t.centre, lit.centre);
                    off.mad(t.axis, -off.dotproduct(t.axis));
                    reach = _max(reach, off.magnitude() + t.radius);
                }
                reach += 0.02f;
                s_frame.tube[i] = u16(found[0] + 1);
                // The light stands where the burning tube is, not at the fixture's middle.
                g.pos[0] = lit.centre.x; g.pos[1] = lit.centre.y; g.pos[2] = lit.centre.z;
                s_frame.srcPos[i] = lit.centre;
                Fvector open = lit.open;
                const float depth = lit.depth;
                if (depth > 0.f) reach = _max(reach, _max(lit.wide, depth));   // shadows start outside the housing
                else open.mad(d, axis, -d.dotproduct(axis));
                // Packed as lampTubeReach (shadow_math.glsl) reads it.
                Fvector b1, b2, ref;
                ref.set(_abs(axis.y) < 0.9f ? 0.f : 1.f, _abs(axis.y) < 0.9f ? 1.f : 0.f, 0.f);
                b1.crossproduct(axis, ref).normalize();
                b2.crossproduct(axis, b1);
                const float turns = atan2f(open.dotproduct(b2), open.dotproduct(b1)) / PI_MUL_2;
                const u32 angle = u32(iFloor(turns * 256.f + 256.5f)) & 255u;
                const u32 cone = c.reflector ? u32(std::clamp(iFloor(ci * 64.f + 0.5f), 0, 62)) : 63u;
                const auto step = [](float value, float unit, int top) { return u32(std::clamp(iFloor(value / unit + 0.5f), 0, top)); };
                g.color[3] = -float(3u + angle + 256u * cone + 16384u * _max(step(reach, 0.01f, 63), 1u));
                g.dir[0] = axis.x * lit.half; g.dir[1] = axis.y * lit.half; g.dir[2] = axis.z * lit.half;
                g.dir[3] = -float(_max(step(lit.radius, 0.001f, 31), 1u) + 32u * step(depth, 0.005f, 63) +
                    2048u * step(lit.wide + 0.004f, 0.01f, 63) + 131072u * step(lit.gap + 0.004f, 0.01f, 31));
            }
        }

        // Unmapped panel: use the existing hemisphere profile without reserving a tile.
        if (sectorCull && l->range < kPointShadowMinRange && !c.nearFixture &&
            g.color[3] == 0.f && l->emitterFace.square_magnitude() > 0.f) {
            const auto& face = l->emitterFace;
            g.dir[0] = face.x; g.dir[1] = face.y; g.dir[2] = face.z; g.dir[3] = 0.f;
            g.color[3] = 1.f + radius;
        }

        if (l->type == IRender_Light::SPOT)
        {
            if (!l->shadow || i >= kMaxLights) continue;   // same limit as the cubes below
            if (l->flashlight && !ps_r_flash_shadow) continue;
            // Contribution sorting can pull powerful distant beams into
            // the constant-buffer prefix. Keep the old nearest-light budget
            // for spot tiles without changing the point pool or the SSBO.
            unsigned ahead = 0;
            for (const Cand& other : cands) {
                if (other.d2 >= c.d2 || (other.l->emitterRadius && !other.l->flame)) continue;
                // A headlamp used two entries (spot and omni). Removing its
                // GI fill must not admit another distant moving shadow tile.
                ahead += (bounce && other.l->flashlight && other.l->type == IRender_Light::SPOT) ? 2u : 1u;
                if (ahead >= kMaxLights) break;
            }
            if (ahead >= kMaxLights) continue;
            const float eff = c.d2 * (l->cone < deg2rad(60.f) ? 0.25f : 1.f);
            spotCands[nSpotCands++] = { int(i), eff };
        }
        else
        {
            // Points compete for a pool cube only when the game flagged them
            // shadow=true (campfires) — like spots, no fallback for random lamps.
            if (!l->shadow || i >= kMaxLights) continue;   // receivers map only these to a cube
            if (l->range < kPointShadowMinRange && !l->flame) continue;
            if (c.d2 > kPointShadowMaxDist * kPointShadowMaxDist) continue;
            if (ps_r_shadow_lite) continue;
            // A visible reflector needs its own cube for the housing. Fade its
            // priority from axial gain at screen centre to unity at the side.
            float priority = 1.f;
            if (c.reflector && c.d2 > 0.f) {
                Fvector delta;
                delta.sub(l->pos, eye);
                const float front = _max(0.f, delta.dotproduct(RV().vCameraDirection));
                priority += (gain - 1.f) * front * front / c.d2;
            }
            // Keep the incumbent within a third of a stop. Animated colour
            // still reaches shading unchanged; an open path still wins first.
            if (l->cubeFrame + 1u == RV().frameIndex)
                priority *= 1.25992105f; // 2^(1/3)
            pointCands[nPointCands++] = { int(i), -c.relevance * priority };
        }
    }
    // Pool = the best kMaxShadowSpots candidates (r_spot_pool can shrink it).
    std::sort(spotCands, spotCands + nSpotCands,
              [](const SpotCand& a, const SpotCand& b) { return a.eff < b.eff; });
    const u32 poolCap = u32(std::clamp(ps_r_spot_pool, 1, int(kMaxShadowSpots)));
    s_frame.poolCount = (nSpotCands < poolCap) ? nSpotCands : poolCap;
    for (u32 k = 0; k < s_frame.poolCount; ++k)
        s_frame.poolGi[k] = spotCands[k].gi;
    // Cookie pick: the pooled spot with a projection texture (flashlight beam
    // pattern); plain poolGi[0] otherwise. Receivers gate the cookie on this.
    s_frame.spotIdx = (s_frame.poolCount > 0) ? s_frame.poolGi[0] : -1;
    for (u32 k = 0; k < s_frame.poolCount; ++k) {
        const vkLight* l = srcL[s_frame.poolGi[k]];
        if (l->texture.size()) { s_frame.spotIdx = s_frame.poolGi[k]; break; }
    }
    if (s_frame.spotIdx >= 0) {
        const vkLight* l = srcL[s_frame.spotIdx];
        s_frame.spotPos = l->pos; s_frame.spotDir = l->dir;
        if (s_frame.spotDir.magnitude() < 1e-5f) s_frame.spotDir.set(0.f, -1.f, 0.f);
        s_frame.spotDir.normalize();
        s_frame.spotRange = l->range; s_frame.spotCone = l->cone;
        s_frame.spotTexture = l->texture;
    }
    const u32 poolCapP = u32(std::clamp(ps_r_point_pool, 1, int(kMaxShadowPoints)));
    // In a contested pool, favour lamps with a clear path to the visible
    // part of the view axis. A wall can separate rooms in the SAME sector.
    // This only ranks cubes: off-axis lights still compete for spare slots.
    if (nPointCands > poolCapP && !rays && g_pGameLevel) {
        auto& space = g_pGameLevel->ObjectSpace;
        const Fvector& axis = RV().vCameraDirection;
        collide::rq_result hit;
        const float end = space.RayPick(eye, axis, kPointShadowMaxDist, collide::rqtStatic, hit, nullptr)
            ? hit.range : kPointShadowMaxDist;
        for (u32 k = 0; k < nPointCands; ++k) {
            auto& cand = pointCands[k];
            const auto& light = *srcL[cand.gi];
            Fvector ray, receiver;
            ray.sub(light.pos, eye);
            receiver.mad(eye, axis, std::clamp(ray.dotproduct(axis), 0.f, end));
            ray.sub(light.pos, receiver);
            const float len = ray.magnitude();
            if (len >= light.range) continue;
            if (len > EPS_L) ray.div(len);
            cand.reachesView = len <= EPS_L || !space.RayPick(receiver, ray, len, collide::rqtStatic, hit, nullptr);
        }
    }
    std::sort(pointCands, pointCands + nPointCands, [](const SpotCand& a, const SpotCand& b) {
        return a.reachesView != b.reachesView ? a.reachesView : a.eff < b.eff;
    });
    s_frame.poolCountP = (nPointCands < poolCapP) ? nPointCands : poolCapP;
    for (u32 k = 0; k < s_frame.poolCountP; ++k)
    {
        s_frame.poolGiP[k] = pointCands[k].gi;
        srcL[pointCands[k].gi]->cubeFrame = RV().frameIndex;
    }
    // Legacy single-pick alias = the nearest pooled point (fog/receiver fallbacks).
    if (s_frame.poolCountP > 0) {
        s_frame.pointIdx = s_frame.poolGiP[0];
        const vkLight* l = srcL[s_frame.pointIdx];
        s_frame.pointPos = l->pos; s_frame.pointRange = l->range;
    } else {
        s_frame.pointIdx = -1;
    }

    if (rays) s_frame.poolCount = s_frame.poolCountP = 0;
    // A bare point lamp has no direction: a fire's rays and the air round it read its flame there (lampFlame).
    for (u32 i = 0; i < s_frame.count; ++i) {
        const vkLight* l = srcL[i];
        float shape[3] = { l->emitterRadius, 0.f, l->emitterRadius };   // a candle: measured from its mesh
        if (l->type != IRender_Light::POINT || s_frame.gpu[i].color[3] != 0.f) continue;
        if (!l->flame && (!l->volumetric || l->virtualRadius > 0.f || l->emitterRadius > 0.f ||
            !FlameOf(s_frame.src[i], l->pos, shape))) continue;
        float* dir = s_frame.gpu[i].dir;
        dir[0] = shape[0]; dir[1] = 100.f + shape[1]; dir[2] = shape[2];
    }

    // An unmapped light of another room would shine through the wall. Keep it
    // while it reaches something on screen. The lamp itself may be out of sight:
    // seen from the doorway, a corridor is lit by a lamp round the corner.
    if (sectorCull && g_pGameLevel) {
        u32 sector, above;
        LampReachesTerrain(eye, sector, above);
        if (sector != u32(-1)) {
            bool mapped[kMaxClusterLights] = {};
            for (u32 k = 0; k < s_frame.poolCount; ++k) mapped[s_frame.poolGi[k]] = true;
            for (u32 k = 0; k < s_frame.poolCountP; ++k) mapped[s_frame.poolGiP[k]] = true;

            auto& space = g_pGameLevel->ObjectSpace;
            collide::rq_result hit;
            // A few screen points per frame, new ones every frame (R2 sequence).
            constexpr u32 kPoints = 8;
            Fvector points[kPoints];
            u32 pointCount = 0;
            const float tanX = 1.f / RV().mProject._11, tanY = 1.f / RV().mProject._22;
            for (u32 k = 0; k < kPoints; ++k) {
                const double n = double((rhFrame * kPoints + k) & 0xFFFFFu);
                const float x = float(fmod(n * 0.7548776662466927, 1.0)) * 2.f - 1.f;
                const float y = float(fmod(n * 0.5698402909980532, 1.0)) * 2.f - 1.f;
                Fvector ray = RV().vCameraDirection;
                ray.mad(RV().vCameraRight, x * tanX).mad(RV().vCameraTop, y * tanY).normalize();
                if (space.RayPick(eye, ray, kCullDistance, collide::rqtStatic, hit, nullptr))
                    points[pointCount++].mad(eye, ray, hit.range - 0.03f);
            }

            constexpr u32   kHoldMs  = 1500;   // long enough for the points to cover the screen
            constexpr float kFadeSec = 0.25f;
            const u32   now  = RV().dwTimeContinual;
            const float step = _min(RV().fTimeDeltaReal / kFadeSec, 1.f);
            for (u32 i = 0; i < s_frame.count; ++i) {
                vkLight& l = *cands[i].l;
                if (mapped[i] || l.sectorBelow == u32(-1) || l.sectorBelow == sector) {
                    l.reachedAt = now; l.shown = 1.f;
                    continue;
                }
                const float reach = s_frame.gpu[i].pos[3];
                for (u32 k = 0; k < pointCount; ++k) {
                    Fvector ray; ray.sub(l.pos, points[k]);
                    const float distance = ray.magnitude();
                    if (distance >= reach) continue;
                    // Stop short of the housing, which the collision mesh may contain.
                    const float len = distance - 0.25f;
                    if (len <= EPS_L || !space.RayPick(points[k], ray.div(distance), len, collide::rqtStatic, hit, nullptr)) {
                        l.reachedAt = now;
                        break;
                    }
                }
                const bool on = l.reachedAt && now - l.reachedAt < kHoldMs;
                l.shown = std::clamp(l.shown + (on ? step : -step), 0.f, 1.f);
                for (int c = 0; c < 3; ++c) s_frame.gpu[i].color[c] *= l.shown;
            }
        }
    }

    // r_light_debug 1: dump the whole registry + the collected set every ~2 s.
    // Diagnoses "a lamp in R4 doesn't light here" — if the light is absent from
    // the REGISTRY the game never created/activated it (game-side); if it's in
    // the registry but not collected, look at the cull; if collected, shading-side.
    if (ps_r_light_debug) {
        static u32 s_lastLog = 0;
        if (RV().dwTimeGlobal - s_lastLog > 2000) {
            s_lastLog = RV().dwTimeGlobal;
            Msg("[VK Light] registry=%zu collected=%u (eye %.0f,%.0f,%.0f) spotPool=%u cookie=%d pointPool=%u",
                s_registry.size(), s_frame.count, eye.x, eye.y, eye.z, s_frame.poolCount, s_frame.spotIdx, s_frame.poolCountP);
            if (s_frame.spotIdx >= 0)
                Msg("[VK Light] cookie pick: pos=(%.0f,%.0f,%.0f) dir=(%.2f,%.2f,%.2f) range=%.1f cone=%.0f tex=%s",
                    s_frame.spotPos.x, s_frame.spotPos.y, s_frame.spotPos.z,
                    s_frame.spotDir.x, s_frame.spotDir.y, s_frame.spotDir.z,
                    s_frame.spotRange, rad2deg(s_frame.spotCone),
                    s_frame.spotTexture.c_str() ? s_frame.spotTexture.c_str() : "-");
            for (u32 i = 0; i < s_frame.count; ++i) {
                const auto* l = srcL[i];
                if (l->emitterRadius > 0.f)
                    Msg("[VK Light] emitter slot=%u pos=(%.3f,%.3f,%.3f) radius=%.4f rankR=%.3f gpuR=%.3f tube=%u",
                        i, l->pos.x, l->pos.y, l->pos.z, l->emitterRadius, l->range, s_frame.gpu[i].pos[3], unsigned(s_frame.tube[i]));
            }
            u32 li = 0;
            for (vkLight* l : s_registry) {
                const float d = eye.distance_to(l->pos);
                Msg("[VK Light]  #%u %s%s%s type=%u pos=(%.0f,%.0f,%.0f) d=%.0f range=%.1f sector %d under %d%s cone=%.0f deg dir=(%.2f,%.2f,%.2f) rgb=(%.2f,%.2f,%.2f) tex=%s",
                    li++, l->active ? "ON " : "off", l->shadow ? "+sh" : "   ", l->volumetric ? "+v" : "  ", l->type,
                    l->pos.x, l->pos.y, l->pos.z, d, l->range, int(l->sectorBelow), int(l->sectorAbove),
                    l->reachesTerrain ? "" : " OFF-TERRAIN", rad2deg(l->cone),
                    l->dir.x, l->dir.y, l->dir.z,
                    l->color.r, l->color.g, l->color.b, l->texture.c_str() ? l->texture.c_str() : "-");
            }
        }
    }
    return s_frame;
}

std::mutex& RegistryMutex() { return s_registryMx; }

void SetGlow(const void* effect, const Glow& glow)
{
    std::lock_guard<std::mutex> lock(s_glowMx);
    if (glow.weight > 0.f) s_glows[effect] = glow;
    else s_glows.erase(effect);
}

// One owner per submitted PED or PGD, including all per-particle children.
struct ParticleLamp { vkLight* light = nullptr; u32 frame = 0; };
static std::mutex s_ownerMx;
static std::unordered_map<const void*, ParticleLamp> s_owners;

void RetireParticle(const void* owner)
{
    std::lock_guard<std::mutex> guard(s_ownerMx);
    if (auto it = s_owners.find(owner); it != s_owners.end()) {
        xr_delete(it->second.light);
        s_owners.erase(it);
    }
}

// The particle workers have joined. Use SetGlow's world moments and the live CPU tint.
static void RefreshParticleLights()
{
    std::lock_guard<std::mutex> guard(s_ownerMx);
    xr_vector<vkCParticleEffect*> leaves;
    for (const auto& d : DynamicVisuals()) {
        if (!d.vis) continue;
        const u32 type = d.vis->Type;
        if (type != MT_PARTICLE_EFFECT && type != MT_PARTICLE_GROUP) continue;
        if (auto it = s_owners.find(d.vis); it != s_owners.end() && it->second.frame == RV().frameIndex) continue;
        leaves.clear();
        static_cast<vkParticleVisual*>(d.vis)->CollectEffects(leaves);
        Fvector origin{}, anchor{}, offset{}, rgb{};
        float weight = 0.f, spread = 0.f;
        for (auto* e : leaves) {
            if (!e || !e->m_Glows || !e->IsPlaying() || e->GetHudMode()) continue;
            if (e->m_GpuProgram >= 0 && GPUParticles::Enabled()) continue;
            Glow g;
            {
                std::lock_guard<std::mutex> lock(s_glowMx);
                const auto it = s_glows.find(e);
                if (it == s_glows.end()) continue;
                g = it->second;
            }
            PAPI::Particle* particles = nullptr;
            u32 count = 0;
            PAPI::ParticleManager()->GetParticles(e->GetHandleEffect(), particles, count);
            if (!particles || !count) continue;
            if (!weight) {
                anchor = g.mean;
                origin = type == MT_PARTICLE_GROUP ? static_cast<vkCParticleGroup*>(d.vis)->m_InitialPosition :
                    (e->m_RT_Flags.is(vkCParticleEffect::flRT_XFORM) ? e->m_XFORM.c : e->m_InitialPosition);
            }
            Fvector delta;
            delta.sub(g.mean, anchor);
            offset.mad(delta, g.weight);
            spread += g.weight * (g.var.x + g.var.y + g.var.z + delta.square_magnitude());
            weight += g.weight;
            for (u32 i = 0; i < count; ++i) {
                const auto& p = particles[i];
                Fvector color{p.colorR, p.colorG, p.colorB};
                ColorSpace::LinearizeFast(color.x, color.y, color.z);
                rgb.mad(color, e->m_SpriteShape.light * _abs(p.size.x * p.size.y) * p.colorA);
            }
        }
        const float peak = std::max({rgb.x, rgb.y, rgb.z});
        if (!(weight > 0.f && peak > 0.f) || !std::isfinite(peak) || !std::isfinite(spread)) continue;
        offset.div(weight);
        // Match a uniform disc's second moment, with a floor from the bright area.
        const float r2 = 2.f * (spread / weight - offset.square_magnitude());
        auto& owner = s_owners[d.vis];
        owner.frame = RV().frameIndex;
        if (!owner.light) owner.light = xr_new<vkLight>();
        std::lock_guard<std::mutex> lock(s_registryMx);
        auto& light = *owner.light;
        light.particle = light.active = light.shadow = true;
        light.pos.add(anchor, offset);
        light.particleOrigin = origin;
        light.emitterRadius = sqrtf(_max(r2, weight / PI));
        light.color.set(rgb.x, rgb.y, rgb.z, 1.f);
        light.range = sqrtf(peak / 0.25f);   // panel cutoff
    }
    for (auto it = s_owners.begin(); it != s_owners.end();) {
        if (it->second.frame == RV().frameIndex) { ++it; continue; }
        xr_delete(it->second.light);
        it = s_owners.erase(it);
    }
}

void Extract()
{
    RefreshParticleLights();
    (void)CollectFrame(RV().vCameraPosition);
}

}  // namespace Lights
}  // namespace VK
