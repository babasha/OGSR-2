// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

// xrRenderVulkan — static wallmarks. See vk_wallmarks.h. The geometry build
// (BuildMatrix / RecurseTri / the box query + adjacency walk) is a line-for-
// line port of CWallmarksEngine; rendering replaces RCache streaming with a
// per-frame host-visible vertex ring drawn through the particle pass's
// PBM_BLEND pipeline (FVF::LIT vertices, same layout, same texture cache).

#include "stdafx.h"
#include "vk_render_view.h"
#include "vk_wallmarks.h"
#include "../../xrCore/load_prof.h" // [rt prof]: wm.static / wm.skel
#include "vk_Particles.h"          // EParticleBlendMode (PBM_BLEND)
#include "vk_pass_particles.h"     // ParticlePass::GetPipeline/GetLayout/GetTextureSet
#include "vk_glass_backdrop.h"   // the picture under the blood
#include "vk_buffer.h"
#include "../../xrCore/pinned_worker.h"   // the runs are built off the frame
#include "vk_command_buffer.h"     // CommandManager.GetCurrentFrame() / FRAMES_IN_FLIGHT
#include "HW_Vulkan.h"
#include "vk_env_light.h"          // EnvLight::GetCurrentSet -- blood is lit

#include "../xrRender/FVF.h"
#include "../../xrCDB/xrXRC.h"     // xrXRC box query (pulls xrCDB.h: TRI/Collector)
#include "../../xrCDB/Frustum.h"   // CFrustum / sPoly clipper
#include "../../xr_3da/device.h"   // Device.vCameraPosition / fTimeDelta
#include "../../xr_3da/GameMtlLib.h"   // what soaks blood up
#include "../../xr_3da/IGame_Level.h"  // g_pGameLevel->ObjectSpace (static model)

#include <algorithm>

// Console knobs (vk_console_min.cpp — same vars the DX renderers use).
extern float ps_r__WallmarkTTL;    // seconds, default 60
extern float ps_r__ssaDISCARD;     // screen-space-area discard (we clip at /4 like R4)

// Skeleton wallmark bridges (vk_SkeletonCustom.cpp — blood decals on NPCs,
// queued per frame by CKinematics::CalculateWallmarks; the Fill call CPU-skins
// the decal's faces against the current pose into FVF::LIT verts).
extern u32  VK_SkelWM_Count();
extern const char* VK_SkelWM_Texture(u32 i);
extern u32  VK_SkelWM_VCount(u32 i);
extern void VK_SkelWM_Fill(u32 i, FVF::LIT*& V);
extern void VK_SkelWM_EndFrame();
extern float VK_SkelWM_Sky(u32 i);
extern float VK_SkelWM_Soak(u32 i);
float VK_SkelWM_Age(u32 i);
extern int   ps_r_blood_runs;
extern int  ps_r_blood;
extern float TraceDecorSky(const Fvector& point, bool serial);   // CRender_Vulkan.cpp

namespace VK {
namespace Wallmarks {

namespace {

constexpr u32 kFramesInFlight = CVulkanCommandManager::FRAMES_IN_FLIGHT;
constexpr u32 kVtxStride      = sizeof(float) * 3 + sizeof(u32) + sizeof(float) * 2;  // FVF::LIT, 24
constexpr VkDeviceSize kRingBytes = 4 * 1024 * 1024;            // ~175k verts/frame: a mark on a dense head is 20k
constexpr u32 kRingVerts = (u32)(kRingBytes / kVtxStride);

// Z-fighting: R4 shifts the projection matrix (proj._43 -= WallmarkSHIFT). On
// the VK path Device.mProject is IDENTITY (lesson: never read it), so instead
// the wallmark VERTICES are pushed off the surface along its normal at build
// time — same visual result, no matrix surgery.
constexpr float kNormalShift = 0.003f;   // 3 mm

struct static_wallmark
{
    Fsphere             bounds;
    xr_vector<FVF::LIT> verts;
    float               ttl;
    u8                  sky = 255, soak = 0;   // blood: the open sky over the place, how much the material drinks
    u8                  shape = 255;           // blood: 255 = the picture, below 100 = a run, and its number
    bool                runs = false;          // blood on a wall: its runs are still to be made
    Fmatrix             place{};               // picture (-1..1) -> world, while `runs`
    Fvector             normal{};
    float               size = 0.f;
};

struct wm_slot
{
    shared_str                  texture;
    xr_vector<static_wallmark*> items;
};

xrCriticalSection            s_lock;      // guards the slots and the pool (bullets/physics add off-thread)
xr_vector<wm_slot*>          s_slots;
xr_vector<static_wallmark*>  s_pool;

// Build scratch (serialized by s_buildLock — mirrors R4's single queue consumer). Building a mark (the level triangles
// around the hit + clipping) used to run under s_lock, which the render thread's Render() also takes; now only the insert
// into a slot does. (08-10: the "Wallmarks 6-13 ms" render-thread spike was NOT this but the lazy pipelines -- Prewarm.)
xrCriticalSection            s_buildLock;
Fvector        sml_normal;
CFrustum       sml_clipper;
sPoly          sml_poly_dest;
sPoly          sml_poly_src;
CDB::Collector sml_collector;
xr_vector<u32> sml_adjacency;

PinnedWorker*  s_runs = nullptr;   // builds the runs of blood; reads the level, so Clear() waits for it
CVulkanBuffer  s_Ring[kFramesInFlight];
bool           s_RingInit = false;

static_wallmark* wm_allocate()
{
    static_wallmark* W;
    if (s_pool.empty())
        W = xr_new<static_wallmark>();
    else { W = s_pool.back(); s_pool.pop_back(); }
    W->ttl = ps_r__WallmarkTTL;
    W->shape = 255; W->runs = false;
    W->verts.clear();
    return W;
}

void wm_destroy(static_wallmark* W) { s_pool.push_back(W); }

void EnsureRings()
{
    if (s_RingInit) return;
    for (u32 i = 0; i < kFramesInFlight; ++i)
        s_Ring[i].Create(kRingBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST);
    s_RingInit = true;
}

bool IsBlood(const char* tex) { return strstr(tex, "blood") != nullptr; }

u32 BloodColor(float life, u8 sky, u8 soak, u8 shape = 255) { return color_rgba(iFloor(clampr(life, 0.f, 1.f) * 255.f), sky, soak, shape); }

wm_slot* FindOrAppendSlot(const shared_str& tex)
{
    for (wm_slot* s : s_slots)
        if (s->texture == tex)
            return s;
    wm_slot* s = xr_new<wm_slot>();
    s->texture = tex;
    s_slots.push_back(s);
    return s;
}

// R4 CWallmarksEngine::BuildMatrix — ortho projection basis at the hit point.
void BuildMatrix(Fmatrix& mView, const float invsz, const Fvector& from)
{
    Fmatrix mScale;
    Fvector at, up, right, y;
    at.sub(from, sml_normal);
    y.set(0, 1, 0);
    if (_abs(sml_normal.y) > .99f)
        y.set(1, 0, 0);
    right.crossproduct(y, sml_normal);
    up.crossproduct(sml_normal, right);
    mView.build_camera(from, at, up);
    mScale.scale(invsz, invsz, invsz);
    mView.mulA_43(mScale);
}

// R4 CWallmarksEngine::RecurseTri — clip the collected triangles against the
// projection frustum, fan-triangulate, project UVs, flood-fill via adjacency.
void RecurseTri(const u32 t, Fmatrix& mView, static_wallmark& W)
{
    CDB::TRI* T = sml_collector.getT() + t;
    if (T->dummy)
        return;
    T->dummy = 0xffffffff;

    const u32* v_ids = T->verts;
    const Fvector* v_data = sml_collector.getV();
    sml_poly_src.clear();
    sml_poly_src.push_back(v_data[v_ids[0]]);
    sml_poly_src.push_back(v_data[v_ids[1]]);
    sml_poly_src.push_back(v_data[v_ids[2]]);
    sml_poly_dest.clear();

    sPoly* P = sml_clipper.ClipPoly(sml_poly_src, sml_poly_dest);

    if (P)
    {
        FVF::LIT V0, V1, V2;
        Fvector UV;

        mView.transform_tiny(UV, (*P)[0]);
        V0.set((*P)[0], 0, (1 + UV.x) * .5f, (1 - UV.y) * .5f);
        mView.transform_tiny(UV, (*P)[1]);
        V1.set((*P)[1], 0, (1 + UV.x) * .5f, (1 - UV.y) * .5f);

        for (u32 i = 2; i < P->size(); i++)
        {
            mView.transform_tiny(UV, (*P)[i]);
            V2.set((*P)[i], 0, (1 + UV.x) * .5f, (1 - UV.y) * .5f);
            W.verts.push_back(V0);
            W.verts.push_back(V1);
            W.verts.push_back(V2);
            V1 = V2;
        }

        for (u32 i = 0; i < 3; i++)
        {
            const u32 adj = sml_adjacency[3 * t + i];
            if (0xffffffff == adj)
                continue;
            CDB::TRI* SML = sml_collector.getT() + adj;
            v_ids = SML->verts;

            Fvector test_normal;
            test_normal.mknormal(v_data[v_ids[0]], v_data[v_ids[1]], v_data[v_ids[2]]);
            const float cosa = test_normal.dotproduct(sml_normal);
            if (cosa < 0.034899f)   // cos(88°) — stop at hard creases
                continue;
            RecurseTri(adj, mView, W);
        }
    }
}

}  // namespace

float Soak(u16 material, float unknown)
{
    const SGameMtl* m = material == GAMEMTL_NONE_IDX ? nullptr : GMLib.GetMaterialByIdx(material);
    const char* name = m ? m->m_Name.c_str() : nullptr;
    if (!name || strstr(name, "default") || strstr(name, "creatures") || strstr(name, "body")) return unknown;
    static const struct { const char* part; float soak; } kSoak[] = {
        { "cloth", 1.f },
        { "earth", 1.f }, { "dirt", 1.f }, { "sand", 1.f }, { "gravel", 1.f }, { "grass", 1.f }, { "bush", 1.f },
        { "wood", 0.6f }, { "tree", 0.8f }, { "brick", 0.4f }, { "stucco", 0.4f }, { "concrete", 0.25f }, { "asphalt", 0.25f }, { "shifer", 0.25f },
    };
    for (const auto& k : kSoak) if (strstr(name, k.part)) return k.soak;
    return 0.f;
}

void AddStatic(const char* texture, const Fvector& P, float size, CDB::TRI* pTri, const Fvector* pVerts)
{
    if (!texture || !texture[0] || !pTri || !pVerts || size < EPS_L) return;
    if (!g_pGameLevel) return;
    // R4 optimization cheat: no wallmarks farther than 100 m from the viewer.
    if (P.distance_to_sqr(Device.vCameraPosition) > _sqr(100.f)) return;

    // The mark is built into a local one under s_buildLock; s_lock only for the pool and the slot insert below.
    static_wallmark built;
    s_buildLock.Enter();

    // Query the level triangles around the hit, build adjacency (R4
    // add_static_wallmark_internal, processed inline instead of queued).
    Fbox bb_query;
    Fvector bbc, bbd;
    bb_query.set(P, P);
    bb_query.grow(size * 2.5f);
    bb_query.get_CD(bbc, bbd);

    xrXRC xrc;
    xrc.box_query(CDB::OPT_FULL_TEST, g_pGameLevel->ObjectSpace.GetStaticModel(), bbc, bbd);
    const u32 triCount = (u32)xrc.r_count();
    if (0 == triCount) { s_buildLock.Leave(); return; }

    CDB::TRI* tris = g_pGameLevel->ObjectSpace.GetStaticTris();
    sml_collector.clear();
    sml_collector.add_face_packed_D(pVerts[pTri->verts[0]], pVerts[pTri->verts[1]], pVerts[pTri->verts[2]], 0);
    for (u32 t = 0; t < triCount; t++)
    {
        CDB::TRI* T = tris + xrc.r_begin()[t].id;
        if (T == pTri)
            continue;
        sml_collector.add_face_packed_D(pVerts[T->verts[0]], pVerts[T->verts[1]], pVerts[T->verts[2]], 0);
    }
    sml_collector.calc_adjacency(sml_adjacency);

    Fvector N;
    N.mknormal(pVerts[pTri->verts[0]], pVerts[pTri->verts[1]], pVerts[pTri->verts[2]]);
    sml_normal.set(N);

    // 3D ortho-frustum (randomly rolled like R4's mRot)
    Fmatrix mView, mRot;
    BuildMatrix(mView, 1 / size, P);
    mRot.rotateZ(::Random.randF(deg2rad(-20.f), deg2rad(20.f)));
    mView.mulA_43(mRot);
    sml_clipper.CreateFromMatrix(mView, FRUSTUM_P_LRTB);

    RecurseTri(0, mView, built);

    if (built.verts.size() < 3)
    {
        s_buildLock.Leave();
        return;
    }

    // Push off the surface to kill z-fighting (see kNormalShift note above).
    for (auto& v : built.verts)
        v.p.mad(v.p, sml_normal, kNormalShift);
    const Fvector normal = sml_normal;
    s_buildLock.Leave();   // the scratch (sml_*) is free again; `built` is ours
    if (IsBlood(texture))
    {
        Fvector over; over.mad(P, normal, 0.1f);
        built.sky  = u8(iFloor(TraceDecorSky(over, false) * 255.f));
        built.soak = u8(iFloor(Soak(pTri->material, 0.25f) * 255.f));
        // Enough blood on something steep, and not all of it drunk at once: it will run.
        built.runs = ps_r_blood_runs && _abs(normal.y) < 0.6f && size > 0.2f && built.soak < 200;
        built.place.invert(mView); built.normal = normal; built.size = size;
    }

    Fbox bb;
    bb.invalidate();
    for (const auto& v : built.verts)
        bb.modify(const_cast<Fvector&>(v.p));

    s_lock.Enter();
    static_wallmark* W = wm_allocate();
    W->verts.swap(built.verts);
    W->sky = built.sky; W->soak = built.soak;
    W->runs = built.runs; W->place = built.place; W->normal = built.normal; W->size = built.size;
    bb.getsphere(W->bounds.P, W->bounds.R);

    // Same-spot replace (don't stack identical decals), else register new.
    wm_slot* slot = FindOrAppendSlot(texture);
    for (auto& existing : slot->items)
    {
        if (existing->bounds.P.similar(W->bounds.P, 0.02f))
        {
            wm_destroy(existing);
            existing = W;
            s_lock.Leave();
            return;
        }
    }
    slot->items.push_back(W);

    s_lock.Leave();
}

// One thin strip down the wall from a deep place of the mark.
static void AddRun(const shared_str& texture, const Fvector& from, const static_wallmark& mark, float length, float half, u8 number)
{
    CObjectSpace& space = g_pGameLevel->ObjectSpace;
    Fvector eye, in; eye.mad(from, mark.normal, 0.05f); in.invert(mark.normal);
    collide::rq_result hit;
    if (!space.RayPick(eye, in, 0.15f, collide::rqtStatic, hit, nullptr)) return;
    if (_abs(hit.range - 0.05f) > 0.01f) return;   // another surface: a window frame before the wall has no mark on it
    const Fvector* pVerts = space.GetStaticVerts();
    CDB::TRI* tris = space.GetStaticTris();
    const CDB::TRI* seed = tris + hit.element;

    Fvector down{ 0.f, -1.f, 0.f }; down.mad(mark.normal, mark.normal.y); down.normalize();   // gravity along the wall
    Fvector mid; mid.mad(from, down, length * 0.5f);

    static_wallmark built;
    s_buildLock.Enter();
    xrXRC xrc;
    Fvector ext; ext.set(length * 0.6f, length * 0.6f, length * 0.6f);
    xrc.box_query(CDB::OPT_FULL_TEST, space.GetStaticModel(), mid, ext);
    sml_collector.clear();
    sml_collector.add_face_packed_D(pVerts[seed->verts[0]], pVerts[seed->verts[1]], pVerts[seed->verts[2]], 0);
    for (u32 t = 0; t < (u32)xrc.r_count(); ++t)
        if (const CDB::TRI* T = tris + xrc.r_begin()[t].id; T != seed)
            sml_collector.add_face_packed_D(pVerts[T->verts[0]], pVerts[T->verts[1]], pVerts[T->verts[2]], 0);
    sml_collector.calc_adjacency(sml_adjacency);
    sml_normal.set(mark.normal);
    Fmatrix view, scale;
    Fvector at, up; at.sub(mid, mark.normal); up.invert(down);
    view.build_camera(mid, at, up);
    scale.scale(1.f / half, 2.f / length, 1.f);
    view.mulA_43(scale);
    sml_clipper.CreateFromMatrix(view, FRUSTUM_P_LRTB);
    RecurseTri(0, view, built);
    s_buildLock.Leave();
    if (built.verts.size() < 3) return;

    Fbox bb; bb.invalidate();
    for (auto& v : built.verts) { v.p.mad(v.p, mark.normal, kNormalShift + 0.0005f); bb.modify(v.p); }
    s_lock.Enter();
    static_wallmark* W = wm_allocate();
    W->verts.swap(built.verts);
    W->ttl = mark.ttl; W->sky = mark.sky; W->soak = mark.soak; W->shape = number;
    bb.getsphere(W->bounds.P, W->bounds.R);
    FindOrAppendSlot(texture)->items.push_back(W);
    s_lock.Leave();
}

// The runs of a mark, off the frame. False: the picture's deep places are not known yet.
static bool MakeRuns(const char* texture, const static_wallmark& mark)
{
    xr_vector<Fvector2> dense;
    if (!ParticlePass::GetBloodDense(texture, dense)) return false;
    static_wallmark m;
    m.ttl = mark.ttl; m.sky = mark.sky; m.soak = mark.soak; m.normal = mark.normal; m.size = mark.size; m.place = mark.place;
    if (!s_runs) s_runs = new PinnedWorker(2, 0x3B);
    s_runs->Run([m, dense = std::move(dense), tex = shared_str(texture)]() mutable {
        const u32 want = 1 + ::Random.randI(0, 3);
        xr_vector<Fvector> taken;
        for (u32 tries = 0; tries < 12 && taken.size() < want && !dense.empty(); ++tries) {
            const Fvector2 uv = dense[::Random.randI(0, int(dense.size()))];
            Fvector p; m.place.transform_tiny(p, Fvector{ uv.x * 2.f - 1.f, 1.f - uv.y * 2.f, 0.f });
            bool apart = true;
            for (const Fvector& t : taken) apart &= _sqr(t.x - p.x) + _sqr(t.z - p.z) > _sqr(0.18f * m.size);
            if (!apart) continue;
            taken.push_back(p);
            AddRun(tex, p, m, _min(m.size * ::Random.randF(0.8f, 1.8f), 0.9f), ::Random.randF(0.009f, 0.015f), u8(::Random.randI(0, 100)));
        }
    });
    return true;
}

void Render(FrameContext& ctx)
{
    const u32 skelCount = VK_SkelWM_Count();
    bool empty = false;
    if (!skelCount) {
        std::lock_guard<xrCriticalSection> guard(s_lock);
        empty = s_slots.empty();
    }
    if (ctx.cmd == VK_NULL_HANDLE || !ctx.viewProj || !ParticlePass::Ready() || empty) {
        VK_SkelWM_EndFrame();   // drop this frame's queued skeleton marks regardless
        return;
    }

    VkPipeline pipe = ParticlePass::GetWallmarkPipeline();
    VkPipelineLayout layout = ParticlePass::GetLayout();
    const VkDescriptorSet env = EnvLight::GetCurrentSet();
    const VkPipeline film = ps_r_blood && env ? ParticlePass::GetBloodFilmPipeline() : VK_NULL_HANDLE;
    if (pipe == VK_NULL_HANDLE || layout == VK_NULL_HANDLE) { VK_SkelWM_EndFrame(); return; }

    EnsureRings();   // (normally done by Prewarm at level load)
    CVulkanBuffer& ring = s_Ring[CommandManager.GetCurrentFrame()];
    if (!ring.IsValid()) { VK_SkelWM_EndFrame(); return; }
    u8* base = (u8*)ring.Map();
    if (!base) { VK_SkelWM_EndFrame(); return; }

    CFrustum view;
    Fmatrix vp = *ctx.viewProj;   // CreateFromMatrix takes a non-const ref
    view.CreateFromMatrix(vp, FRUSTUM_P_LRTB | FRUSTUM_P_FAR);
    // R4 ssaCLIP = r_ssaDISCARD/4 where r_ssaDISCARD = sqr(ps_r__ssaDISCARD) /
    // SCREEN AREA (r2_R_calculate.cpp:395) ≈ 3e-6 — NOT the raw console value
    // (3.5; using it raw culled every mark beyond ~10 cm: "дырок нет").
    const float screenArea = float(ctx.extent.width) * float(ctx.extent.height);
    const float ssaCLIP = (_sqr(ps_r__ssaDISCARD) / std::max(screenArea, 1.f)) / 4.f;

    // Collect this frame's vertices per slot (under the lock), then draw.
    struct DrawChunk { shared_str tex; u32 first; u32 count; };
    static xr_vector<DrawChunk> s_chunks;
    s_chunks.clear();
    u32 vtxUsed = 0;
    // The part of the screen under the marks that are near enough to show the grooves they fill.
    Fvector2 nearMin{ 1.f, 1.f }, nearMax{ -1.f, -1.f };
    auto underBlood = [&](const Fvector& p) {
        const Fmatrix& m = *ctx.viewProj;
        const float w = p.x * m._14 + p.y * m._24 + p.z * m._34 + m._44;
        if (w < 0.05f) { nearMin.set(-1.f, -1.f); nearMax.set(1.f, 1.f); return; }   // reaches behind the eye
        const float x = (p.x * m._11 + p.y * m._21 + p.z * m._31 + m._41) / w, y = (p.x * m._12 + p.y * m._22 + p.z * m._32 + m._42) / w;
        nearMin.set(_min(nearMin.x, x), _min(nearMin.y, y)); nearMax.set(_max(nearMax.x, x), _max(nearMax.y, y));
    };

    LoadProf::Push("wm.static");   // [rt prof] parts: Wallmarks 5-13 ms once or twice a firefight, unsplit (08-10)
    s_lock.Enter();
    for (wm_slot* slot : s_slots)
    {
        const u32 slotFirst = vtxUsed;
        const bool blood = film && IsBlood(slot->texture.c_str());
        for (auto it = slot->items.begin(); it != slot->items.end();)
        {
            static_wallmark* W = *it;
            if (view.testSphere_dirty(W->bounds.P, W->bounds.R))
            {
                const float dst = RV().vCameraPosition.distance_to_sqr(W->bounds.P);
                const float ssa = W->bounds.R * W->bounds.R / dst;
                if (ssa >= ssaCLIP && vtxUsed + W->verts.size() <= kRingVerts)
                {
                    // Fade with remaining ttl (R4 renders 1-ttl/TTL through an
                    // inverse-alpha blender — straight alpha here, same look).
                    float a = W->ttl / ps_r__WallmarkTTL;
                    int aC = iFloor(a * 255.f);
                    clamp(aC, 0, 255);
                    const bool readsWall = blood && dst < _sqr(6.f);
                    if (blood && W->runs && MakeRuns(slot->texture.c_str(), *W)) W->runs = false;
                    const u32 C = blood ? BloodColor(a, W->sky, W->soak, W->shape) : color_rgba(255, 255, 255, aC);
                    FVF::LIT* dst_v = (FVF::LIT*)(base + (size_t)vtxUsed * kVtxStride);
                    for (const auto& v : W->verts)
                    {
                        dst_v->p = v.p;
                        if (readsWall) underBlood(v.p);
                        dst_v->color = C;
                        dst_v->t = v.t;
                        ++dst_v;
                    }
                    vtxUsed += (u32)W->verts.size();
                }
                W->ttl -= 0.1f * RV().fTimeDelta;   // visible marks fade much slower (R4)
            }
            else
                W->ttl -= RV().fTimeDelta;

            if (W->ttl <= EPS)
            {
                wm_destroy(W);
                it = slot->items.erase(it);
            }
            else
                ++it;
        }
        if (vtxUsed > slotFirst)
            s_chunks.push_back({ slot->texture, slotFirst, vtxUsed - slotFirst });
    }
    s_lock.Leave();

    // Skeleton wallmarks (blood on NPCs): CPU-skin each queued mark's faces
    // against the CURRENT pose into the ring (one chunk per mark — counts are
    // small and bounded by TTL). Already frustum-tested by CalculateWallmarks.
    LoadProf::Pop();
    LoadProf::Push("wm.skel");   // blood on NPCs: CPU-skinned against the current pose
    for (u32 i = 0; i < skelCount; ++i)
    {
        const u32 vc = VK_SkelWM_VCount(i);
        if (!vc || vtxUsed + vc > kRingVerts) continue;
        const char* tex = VK_SkelWM_Texture(i);
        if (!tex) continue;
        static xr_vector<FVF::LIT> s_mark;   // looked at below: the ring itself is slow to read back
        s_mark.resize(vc);
        FVF::LIT* cursor = s_mark.data();
        FVF::LIT* const mark = cursor;
        VK_SkelWM_Fill(i, cursor);
        if (film && IsBlood(tex))
        {
            const float life = float(color_get_A(mark->color)) / 178.f;   // RenderWallmark: alpha = life * 178
            const u32 C = BloodColor(life, u8(iFloor(clampr(VK_SkelWM_Sky(i), 0.f, 1.f) * 255.f)), u8(iFloor(VK_SkelWM_Soak(i) * 255.f)));
            // It comes out of the wound: a hole at once, then the stain spreads from it and stops.
            const float grown = 1.f - expf(-VK_SkelWM_Age(i) / 5.f);
            const float carry = 8.f * float(1 + iFloor(grown * 254.f));   // blood_film.frag: whole eights in u
            for (FVF::LIT* v = mark; v < cursor; ++v) {
                v->color = (C & 0x00FFFFFFu) | (u32(128 + color_get_R(v->color) / 2) << 24);
                v->t.x += carry;
            }
            if (mark->p.distance_to_sqr(Device.vCameraPosition) < _sqr(6.f))
                for (const FVF::LIT* v = mark; v < cursor; ++v) underBlood(v->p);
        }
        else
            for (FVF::LIT* v = mark; v < cursor; ++v)
                v->color = color_rgba(255, 255, 255, color_get_A(v->color) * color_get_R(v->color) / 255);
        CopyMemory(base + (size_t)vtxUsed * kVtxStride, mark, vc * sizeof(FVF::LIT));
        s_chunks.push_back({ shared_str(tex), vtxUsed, vc });
        vtxUsed += vc;
        static bool s_diagSkel = false;
        if (!s_diagSkel) { s_diagSkel = true; Msg("[VK Wallmarks] first SKELETON mark drawn: tex='%s' verts=%u", tex, vc); }
    }
    VK_SkelWM_EndFrame();
    LoadProf::Pop();

    if (s_chunks.empty()) { ring.Unmap(); return; }

    // The blood gathers in the grooves of what it lies on, and the only place that knows them is the picture
    // under it. The glass keeps a copy of the scene; refresh it there.
    clamp(nearMin.x, -1.f, 1.f); clamp(nearMin.y, -1.f, 1.f); clamp(nearMax.x, -1.f, 1.f); clamp(nearMax.y, -1.f, 1.f);
    if (film && nearMax.x > nearMin.x && nearMax.y > nearMin.y)
    {
        const s32 w = s32(ctx.extent.width), h = s32(ctx.extent.height), rim = 10;   // the shader looks 8 pixels aside
        const s32 x0 = _max(0, iFloor((0.5f + 0.5f * nearMin.x) * w) - rim), x1 = _min(w, iCeil((0.5f + 0.5f * nearMax.x) * w) + rim);
        const s32 y0 = _max(0, iFloor((0.5f - 0.5f * nearMax.y) * h) - rim), y1 = _min(h, iCeil((0.5f - 0.5f * nearMin.y) * h) + rim);
        const VkRect2D part{ { x0, y0 }, { u32(x1 - x0), u32(y1 - y0) } };
        GlassBackdrop::Capture(ctx, &part);
    }

    // Render over the scene: colour LOAD + depth LOAD (test, no write) — the
    // same contract as the particle pass.
    VK::BeginOverlayRendering(ctx.cmd, ctx, VK_ATTACHMENT_STORE_OP_NONE);

    // ⚠ VERTEX|FRAGMENT, not VERTEX alone. The particle layout declares its range over
    // BOTH stages, and a push must name EVERY stage of every range it overlaps — a
    // subset is invalid (VUID-vkCmdPushConstants-offset-01796). Only reproduces in
    // weather that actually draws, which is why it hid until a rainy validation run.
    vkCmdPushConstants(ctx.cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0, sizeof(Fmatrix), ctx.viewProj);
    VkBuffer vbuf = ring.GetHandle();
    VkDeviceSize voff = 0;
    vkCmdBindVertexBuffers(ctx.cmd, 0, 1, &vbuf, &voff);

    // Generic decals = MODULATE2X (R4 parity); blood = its own alpha-blend
    // shader (readable red on dark clothing — modulate went near-black there).
    VkPipeline bloodPipe = film ? film : ParticlePass::GetBloodWallmarkPipeline();
    if (film) vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 1, &env, 0, nullptr);
    VkPipeline lastPipe  = VK_NULL_HANDLE;
    u32 nDraw = 0;
    for (const DrawChunk& ch : s_chunks)
    {
        const bool blood = IsBlood(ch.tex.c_str());
        VkPipeline want = blood ? bloodPipe : pipe;
        VkDescriptorSet set = VK_NULL_HANDLE;
        bool pending = false;
        if (blood && film) {
            string_path layer;
            xr_sprintf(layer, "film:%s", ch.tex.c_str());
            set = ParticlePass::GetTextureSetAsync(layer, &pending);   // a first use loads behind the frame
            if (pending || !set) continue;
        }
        else set = ParticlePass::GetTextureSetAsync(ch.tex.c_str(), nullptr);
        if (set == VK_NULL_HANDLE) continue;   // missing decal texture
        if (!want || (want != lastPipe && !ParticlePass::BindOverlayInputs(ctx.cmd, want, *ctx.viewProj))) continue;
        if (want != lastPipe) { vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, want); lastPipe = want; }
        vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
        vkCmdDraw(ctx.cmd, ch.count, 1, ch.first, 0);
        ++nDraw;
    }

    vkCmdEndRendering(ctx.cmd);
    ring.Flush();
    ring.Unmap();

    static bool s_diag = false;
    if (!s_diag && nDraw) { s_diag = true; Msg("[VK Wallmarks] first frame drawn: slots=%u verts=%u", nDraw, vtxUsed); }
}

// 📏08-10-2026 Switch v250/v258: [rt prof] "Wallmarks 9.4 ms" on the SAME frame (3197) of every firefight run = the first
// bullet hole: the decal + blood fragment shaders read from the SD and two graphics pipelines built on the render thread,
// plus the vertex rings. The rain pipelines are lazy the same way (the first rain). All of it here, behind the load screen.
void Prewarm()
{
    if (!ParticlePass::Ready()) return;
    const u64 t0 = CPU::QPC();
    ParticlePass::GetWallmarkPipeline();
    ParticlePass::GetBloodWallmarkPipeline();
    ParticlePass::GetBloodFilmPipeline();
    ParticlePass::GetRainPipeline();
    ParticlePass::GetRainDropPipeline();
    EnsureRings();
    Msg("[VK Wallmarks] prewarmed decal/blood/rain pipelines + rings in %.1f ms",
        1000.0 * double(CPU::QPC() - t0) / double(CPU::QPCFreq()));
}

void Clear()
{
    if (s_runs) s_runs->Wait();
    s_lock.Enter();
    for (wm_slot* slot : s_slots)
    {
        for (auto* W : slot->items)
            wm_destroy(W);
        xr_delete(slot);
    }
    s_slots.clear();
    s_lock.Leave();
}

void Destroy()
{
    Clear();
    s_lock.Enter();
    for (auto*& W : s_pool)
        xr_delete(W);
    s_pool.clear();
    if (s_RingInit)
    {
        for (u32 i = 0; i < kFramesInFlight; ++i)
            s_Ring[i].Destroy();
        s_RingInit = false;
    }
    s_lock.Leave();
}

}  // namespace Wallmarks
}  // namespace VK
