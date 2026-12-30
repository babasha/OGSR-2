// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

#include "stdafx.h"
#include "vk_water_fill.h"
#include "CRender_Vulkan.h"
#include "vk_Visual.h"
#include "vk_buffer.h"
#include "vk_barriers.h"
#include "vk_command_buffer.h"
#include "vk_render_queue.h"
#include "vk_render_view.h"
#include "vk_world_material.h"
#include "HW_Vulkan.h"
#include "../../xr_3da/IGame_Level.h"
#include "../../xr_3da/GameMtlLib.h"
#include <array>
#include <cmath>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace VK::WaterFill {
namespace {

constexpr float kCell    = 0.5f;      // m
constexpr float kBelow   = 0.02f;     // under the surface, clear of the sheet's own collision
constexpr float kBed     = 4.f;       // the ground under a flooded place is no deeper than this
constexpr int   kBankCells  = 8;      // how far under a flat bank the sheet goes on,
constexpr float kBankHeight = 0.7f;   // and up to what height of it: the swash stays below
constexpr float kMaxArea = 2500.f;    // m2: more than that is a valley, not a gap by the bank

struct P2 { float x, z; };
using Poly = xr_vector<P2>;
struct Tri { P2 p[3]; float y; u32 sheet; };
struct Sheet { vkFVisual* vis; xr_vector<u8> vertices; };
struct Extension { vkFVisual* vis; Fsphere bounds; };
xr_vector<Extension> s_extensions;

float Area(const Poly& p)
{
    float a = 0.f;
    for (size_t i = 0; i < p.size(); ++i) {
        const P2 &u = p[i], &v = p[(i + 1) % p.size()];
        a += u.x * v.z - v.x * u.z;
    }
    return std::abs(a) * 0.5f;
}

// The part of a convex polygon on one side of the line a-b.
Poly Clip(const Poly& in, const P2& a, const P2& b, float side)
{
    Poly out;
    const auto dist = [&](const P2& p) { return side * ((b.x - a.x) * (p.z - a.z) - (b.z - a.z) * (p.x - a.x)); };
    for (size_t i = 0; i < in.size(); ++i) {
        const P2 &p = in[i], &q = in[(i + 1) % in.size()];
        const float dp = dist(p), dq = dist(q);
        if (dp >= 0.f) out.push_back(p);
        if ((dp > 0.f && dq < 0.f) || (dp < 0.f && dq > 0.f)) {
            const float t = dp / (dp - dq);
            out.push_back({ p.x + (q.x - p.x) * t, p.z + (q.z - p.z) * t });
        }
    }
    return out;
}

// What the triangle leaves of the pieces. Every piece stays convex.
void Subtract(xr_vector<Poly>& pieces, const Tri& t)
{
    const float turn = (t.p[1].x - t.p[0].x) * (t.p[2].z - t.p[0].z) - (t.p[1].z - t.p[0].z) * (t.p[2].x - t.p[0].x);
    if (std::abs(turn) < 1e-6f) return;
    const float in = turn > 0.f ? 1.f : -1.f;
    xr_vector<Poly> left;
    for (Poly& piece : pieces) {
        Poly rest = std::move(piece);
        for (int e = 0; e < 3 && rest.size() >= 3; ++e) {
            Poly out = Clip(rest, t.p[e], t.p[(e + 1) % 3], -in);
            if (out.size() >= 3 && Area(out) > 1e-5f) left.push_back(std::move(out));
            rest = Clip(rest, t.p[e], t.p[(e + 1) % 3], in);
        }
    }
    pieces.swap(left);
}

// The ground by the collision model. Things one walks through are not ground.
struct Ground
{
    const CDB::MODEL* model;
    const Fvector* verts;
    const CDB::TRI* tris;
    CDB::COLLIDER query;

    bool Nearest(const Fvector& from, const Fvector& dir, float range, float& dist, float& facing)
    {
        query.r_clear();
        query.ray_query(0, model, from, dir, range);
        dist = range;
        bool found = false;
        for (auto* r = query.r_begin(); r != query.r_end(); ++r) {
            if (r->range > dist) continue;
            const CDB::TRI& t = tris[r->id];
            const SGameMtl* m = GMLib.GetMaterialByIdx(u16(t.material));
            if (m && m->Flags.test(SGameMtl::flPassable | SGameMtl::flLiquid)) continue;
            Fvector a, b, n;
            a.sub(verts[t.verts[1]], verts[t.verts[0]]);
            b.sub(verts[t.verts[2]], verts[t.verts[0]]);
            n.crossproduct(a, b);
            dist = r->range;
            facing = n.y;
            found = true;
        }
        return found;
    }
    // Under water once the water gets here: the ground is below the level and the point is not inside a bank.
    bool Below(float x, float y, float z)
    {
        const Fvector p{ x, y - kBelow, z };
        float dist, facing;
        if (!Nearest(p, Fvector{ 0.f, -1.f, 0.f }, kBed, dist, facing)) return false;
        return !Nearest(p, Fvector{ 0.f, 1.f, 0.f }, 60.f, dist, facing) || facing <= 0.f;
    }
    bool Open(const P2& a, const P2& b, float y)
    {
        Fvector d{ b.x - a.x, 0.f, b.z - a.z };
        const float len = d.magnitude();
        if (len < 1e-3f) return true;
        d.div(len);
        float dist, facing;
        return !Nearest(Fvector{ a.x, y - kBelow, a.z }, d, len, dist, facing);
    }
};

bool ReadVertices(xr_vector<Sheet>& sheets, xr_vector<xr_vector<u32>>& indices)
{
    VkDeviceSize total = 0;
    for (const Sheet& s : sheets) {
        const auto& m = s.vis->m_mesh;
        total += VkDeviceSize(m.vCount) * m.vStride + VkDeviceSize(m.iCount) * (m.iType == VK_INDEX_TYPE_UINT16 ? 2 : 4) + 8;
    }
    CommandManager.FlushUploadsAndWait();
    CVulkanBuffer host;
    host.Create(total, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST, false, false, true);
    if (!host.IsValid()) return false;
    VkCommandBuffer cmd = VulkanHW.BeginSingleTimeCommands();
    if (cmd == VK_NULL_HANDLE) { host.Destroy(); return false; }
    VkDeviceSize at = 0;
    for (const Sheet& s : sheets) {
        const auto& m = s.vis->m_mesh;
        const u32 is = m.iType == VK_INDEX_TYPE_UINT16 ? 2 : 4;
        VkBufferCopy v{ VkDeviceSize(m.vBase) * m.vStride, at, VkDeviceSize(m.vCount) * m.vStride };
        vkCmdCopyBuffer(cmd, m.p_rm_Vertices->GetHandle(), host.GetHandle(), 1, &v);
        at += v.size;
        VkBufferCopy i{ VkDeviceSize(m.iBase) * is, at, VkDeviceSize(m.iCount) * is };
        vkCmdCopyBuffer(cmd, m.p_rm_Indices->GetHandle(), host.GetHandle(), 1, &i);
        at += (i.size + 7) & ~VkDeviceSize(3);
    }
    MemBarrier(cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
    VulkanHW.EndSingleTimeCommands(cmd);   // waits
    const u8* p = static_cast<const u8*>(host.Map());
    if (!p) { host.Destroy(); return false; }
    host.Invalidate();
    at = 0;
    for (size_t k = 0; k < sheets.size(); ++k) {
        const auto& m = sheets[k].vis->m_mesh;
        const size_t vb = size_t(m.vCount) * m.vStride;
        sheets[k].vertices.assign(p + at, p + at + vb);
        at += vb;
        indices[k].resize(m.iCount);
        const bool wide = m.iType != VK_INDEX_TYPE_UINT16;
        for (u32 i = 0; i < m.iCount; ++i)
            indices[k][i] = wide ? reinterpret_cast<const u32*>(p + at)[i] : reinterpret_cast<const u16*>(p + at)[i];
        at += (VkDeviceSize(m.iCount) * (wide ? 4 : 2) + 7) & ~VkDeviceSize(3);
    }
    host.Unmap();
    host.Destroy();
    return true;
}

// One sheet more, a neighbour of `sheet` in everything but its shape.
void Emit(const Sheet& sheet, const xr_vector<Poly>& polys, float y)
{
    u32 nv = 0, ni = 0;
    for (const Poly& p : polys) { nv += u32(p.size()); ni += u32(p.size() - 2) * 3; }
    if (!ni) return;
    const auto& src = sheet.vis->m_mesh;
    xr_vector<u8> vertices(size_t(nv) * src.vStride);
    xr_vector<u32> indices;
    indices.reserve(ni);
    Fbox box;
    box.invalidate();
    u32 v = 0;
    for (const Poly& p : polys) {
        for (size_t i = 0; i < p.size(); ++i) {
            u8* to = vertices.data() + size_t(v + i) * src.vStride;
            memcpy(to, sheet.vertices.data(), src.vStride);   // normal and the rest: a sheet is flat
            const Fvector pos{ p[i].x, y, p[i].z };
            memcpy(to, &pos, sizeof(pos));
            box.modify(pos);
            if (i >= 2) { indices.push_back(v); indices.push_back(v + u32(i) - 1); indices.push_back(v + u32(i)); }
        }
        v += u32(p.size());
    }
    auto* vb = xr_new<CVulkanBuffer>();
    auto* ib = xr_new<CVulkanBuffer>();
    vb->Create(vertices.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    ib->Create(indices.size() * 4, VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    if (!vb->IsValid() || !ib->IsValid()) {
        vb->Destroy(); ib->Destroy();
        xr_delete(vb); xr_delete(ib);
        return;
    }
    vb->Upload(vertices.data(), vertices.size());
    ib->Upload(indices.data(), indices.size() * 4);

    auto* fv = xr_new<vkFVisual>();
    fv->m_pWorldMaterial = sheet.vis->m_pWorldMaterial;
    fv->vis = sheet.vis->vis;   // the box gives the fetch: the waves have to meet at the seam
    auto& m = fv->m_mesh;
    m.p_rm_Vertices = vb; m.vCount = nv; m.vStride = src.vStride; m.tcOffset = src.tcOffset;
    m.p_rm_Indices = ib; m.iCount = u32(indices.size()); m.iType = VK_INDEX_TYPE_UINT32;
    m.dwPrimitives = m.iCount / 3;
    m.bOwnsBuffers = false;     // Clear() owns them
    Extension e{ fv, {} };
    box.getsphere(e.bounds.P, e.bounds.R);
    s_extensions.push_back(e);
}

struct Stats { u32 places = 0, open = 0; float area = 0.f, largest = 0.f; };

void FillLevel(const xr_vector<Sheet>& sheets, const xr_vector<Tri>& tris, Ground& ground, Stats& stats)
{
    const float y = tris.front().y;
    const auto key = [](int x, int z) { return (u64(u32(x)) << 32) | u32(z); };
    const auto cellOf = [](float v) { return int(std::floor(v / kCell)); };
    // The triangles over each bin of 16 cells. A sheet can be a kilometre wide: only its rim is walked.
    constexpr int kBin = 16;
    const auto binOf = [](int c) { return c >= 0 ? c / kBin : -((kBin - 1 - c) / kBin); };
    std::unordered_map<u64, xr_vector<u32>> bins;
    struct Edge { P2 a, b; u32 uses; };
    std::map<std::array<int, 4>, Edge> edges;
    for (u32 i = 0; i < tris.size(); ++i) {
        const Tri& t = tris[i];
        const float lx = _min(t.p[0].x, _min(t.p[1].x, t.p[2].x)), hx = _max(t.p[0].x, _max(t.p[1].x, t.p[2].x));
        const float lz = _min(t.p[0].z, _min(t.p[1].z, t.p[2].z)), hz = _max(t.p[0].z, _max(t.p[1].z, t.p[2].z));
        for (int z = binOf(cellOf(lz)); z <= binOf(cellOf(hz)); ++z)
            for (int x = binOf(cellOf(lx)); x <= binOf(cellOf(hx)); ++x) bins[key(x, z)].push_back(i);
        for (int e = 0; e < 3; ++e) {
            const P2 &p = t.p[e], &q = t.p[(e + 1) % 3];
            std::array<int, 4> k{ int(std::lround(p.x * 100.f)), int(std::lround(p.z * 100.f)), int(std::lround(q.x * 100.f)), int(std::lround(q.z * 100.f)) };
            if (std::make_pair(k[0], k[1]) > std::make_pair(k[2], k[3])) { std::swap(k[0], k[2]); std::swap(k[1], k[3]); }
            ++edges.try_emplace(k, Edge{ p, q, 0u }).first->second.uses;
        }
    }
    std::vector<std::pair<int, int>> rim;
    std::unordered_set<u64> listed;
    for (const auto& [k, e] : edges) {
        if (e.uses != 1) continue;
        const float len = std::hypot(e.b.x - e.a.x, e.b.z - e.a.z);
        const int steps = _max(1, int(std::ceil(len / (0.5f * kCell))));
        for (int s = 0; s <= steps; ++s) {
            const float f = float(s) / steps;
            const int x = cellOf(e.a.x + (e.b.x - e.a.x) * f), z = cellOf(e.a.z + (e.b.z - e.a.z) * f);
            if (listed.insert(key(x, z)).second) rim.emplace_back(x, z);
        }
    }

    struct Cell { xr_vector<Poly> free; P2 at{}; u32 sheet = ~0u; int state = 0; };   // 0 new, 1 dry or covered, 2 under water, 3 part of an open place
    std::unordered_map<u64, Cell> cells;
    const auto visit = [&](int x, int z) -> Cell& {
        auto [it, fresh] = cells.try_emplace(key(x, z));
        Cell& c = it->second;
        if (!fresh) return c;
        c.at = { (x + 0.5f) * kCell, (z + 0.5f) * kCell };
        c.free.push_back({ { x * kCell, z * kCell }, { (x + 1) * kCell, z * kCell }, { (x + 1) * kCell, (z + 1) * kCell }, { x * kCell, (z + 1) * kCell } });
        if (const auto bin = bins.find(key(binOf(x), binOf(z))); bin != bins.end())
            for (u32 i : bin->second) {
                const Tri& t = tris[i];
                if (_max(t.p[0].x, _max(t.p[1].x, t.p[2].x)) <= x * kCell || _min(t.p[0].x, _min(t.p[1].x, t.p[2].x)) >= (x + 1) * kCell
                    || _max(t.p[0].z, _max(t.p[1].z, t.p[2].z)) <= z * kCell || _min(t.p[0].z, _min(t.p[1].z, t.p[2].z)) >= (z + 1) * kCell) continue;
                if (c.free.empty()) break;
                const float before = c.free.size() == 1 ? Area(c.free[0]) : -1.f;
                Subtract(c.free, t);
                if (before < 0.f || c.free.size() != 1 || Area(c.free[0]) < before - 1e-5f) c.sheet = t.sheet;
            }
        if (c.sheet != ~0u) {
            const Poly* most = nullptr;
            float area = 0.f, best = 0.f;
            for (const Poly& p : c.free) { const float a = Area(p); area += a; if (a > best) { best = a; most = &p; } }
            if (area < 0.01f * kCell * kCell) { c.free.clear(); c.state = 1; return c; }
            P2 mid{ 0.f, 0.f };
            for (const P2& p : *most) { mid.x += p.x; mid.z += p.z; }
            c.at = { mid.x / most->size(), mid.z / most->size() };
        }
        if (!ground.Below(c.at.x, y, c.at.z)) c.state = 1;
        return c;
    };

    constexpr int nx[4] = { 1, -1, 0, 0 }, nz[4] = { 0, 0, 1, -1 };
    std::map<u32, xr_vector<Poly>> out;
    for (const auto& [sx, sz] : rim) {
        Cell& seed = visit(sx, sz);
        if (seed.state != 0 || seed.sheet == ~0u) continue;
        const u32 sheet = seed.sheet;
        xr_vector<std::pair<int, int>> place;
        place.push_back({ sx, sz });
        seed.state = 2;
        float area = 0.f;
        bool open = false;   // too large, or runs into a place that is: a valley, not a gap
        for (size_t i = 0; i < place.size() && !open; ++i) {
            const auto [x, z] = place[i];
            const P2 from = cells[key(x, z)].at;
            for (const Poly& p : cells[key(x, z)].free) area += Area(p);
            if (area > kMaxArea) { open = true; break; }
            for (int k = 0; k < 4; ++k) {
                Cell& next = visit(x + nx[k], z + nz[k]);
                if (next.state != 0 && next.state != 3) continue;
                if (!ground.Open(from, next.at, y)) continue;
                if (next.state == 3) { open = true; break; }
                next.state = 2;
                place.push_back({ x + nx[k], z + nz[k] });
            }
        }
        if (open) {
            for (const auto& [x, z] : place) cells[key(x, z)].state = 3;
            ++stats.open;
            continue;
        }
        if (area < 0.05f) continue;
        ++stats.places;
        stats.area += area;
        stats.largest = _max(stats.largest, area);
        // On under the bank to where no wave gets, so the shore is the ground's own line.
        size_t from = 0;
        for (int step = 0; step < kBankCells; ++step) {
            const size_t end = place.size();
            for (size_t i = from; i < end; ++i) {
                const auto [x, z] = place[i];
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dx = -1; dx <= 1; ++dx) {
                        Cell& bank = visit(x + dx, z + dz);
                        if (bank.state != 1 || bank.free.empty()) continue;
                        // A bank rises over the water; behind a wall the ground is low again.
                        const Fvector p{ bank.at.x, y - kBelow, bank.at.z };
                        float dist, facing;
                        if (!ground.Nearest(p, Fvector{ 0.f, 1.f, 0.f }, kBankHeight, dist, facing) || facing <= 0.f) continue;
                        bank.state = 2;
                        place.push_back({ x + dx, z + dz });
                    }
            }
            from = end;
        }
        auto& polys = out[sheet];
        for (const auto& [x, z] : place)
            for (Poly& p : cells[key(x, z)].free) polys.push_back(std::move(p));
    }
    for (const auto& [sheet, polys] : out) Emit(sheets[sheet], polys, y);
}

}  // namespace

void Build()
{
    Clear();
    if (!g_pGameLevel) return;
    auto* model = g_pGameLevel->ObjectSpace.GetStaticModel();
    if (!model || !model->get_tris() || !model->get_verts()) return;
    CTimer timer;
    timer.Start();

    xr_vector<Sheet> sheets;
    for (IRenderVisual* iv : RImplementation.Visuals) {
        auto* v = static_cast<vkRender_Visual*>(iv);
        if (!v || (v->Type != MT_NORMAL && v->Type != MT_PROGRESSIVE)) continue;
        auto* fv = static_cast<vkFVisual*>(v);
        const auto& m = fv->m_mesh;
        if (!fv->m_pWorldMaterial || !fv->m_pWorldMaterial->isWater || !m.IsValid() || !m.p_rm_Indices || m.vStride != 32 || m.iCount < 3) continue;
        sheets.push_back({ fv, {} });
    }
    if (sheets.empty()) return;
    xr_vector<xr_vector<u32>> indices(sheets.size());
    if (!ReadVertices(sheets, indices)) { Msg("![VK WaterFill] cannot read the sheets back"); return; }

    // Level water only: a slope or a fall ends where it ends.
    std::map<int, xr_vector<Tri>> levels;
    for (u32 s = 0; s < sheets.size(); ++s) {
        const auto& m = sheets[s].vis->m_mesh;
        const auto pos = [&](u32 i) { Fvector p; memcpy(&p, sheets[s].vertices.data() + size_t(i) * m.vStride, sizeof(p)); return p; };
        for (size_t i = 0; i + 2 < indices[s].size(); i += 3) {
            const u32 a = indices[s][i], b = indices[s][i + 1], c = indices[s][i + 2];
            if (a >= m.vCount || b >= m.vCount || c >= m.vCount) continue;
            const Fvector p = pos(a), q = pos(b), r = pos(c);
            if (_max(p.y, _max(q.y, r.y)) - _min(p.y, _min(q.y, r.y)) > 0.02f) continue;
            levels[int(std::lround(p.y * 20.f))].push_back({ { { p.x, p.z }, { q.x, q.z }, { r.x, r.z } }, p.y, s });
        }
    }
    Ground ground{ model, model->get_verts(), model->get_tris(), {} };
    Stats stats;
    for (const auto& [level, tris] : levels) FillLevel(sheets, tris, ground, stats);
    CommandManager.FlushUploadsAndWait();
    Msg("[VK WaterFill] %u sheets on %u levels: %u gaps by the bank filled, %.0f m2 (largest %.0f), %u open ones left, %u draws, %.0f ms",
        u32(sheets.size()), u32(levels.size()), stats.places, stats.area, stats.largest, stats.open, u32(s_extensions.size()), timer.GetElapsed_sec() * 1000.f);
}

void Submit()
{
    for (const Extension& e : s_extensions) {
        if (!ViewFrustum().testSphere_dirty(e.bounds.P, e.bounds.R)) continue;
        DrawItem it;
        it.vis = e.vis;
        it.xform.identity();
        it.lateWater = true;
        g_RenderQueue.Push(it);
    }
}

void Clear()
{
    for (Extension& e : s_extensions) {
        auto& m = e.vis->m_mesh;
        if (m.p_rm_Vertices) { m.p_rm_Vertices->Destroy(); xr_delete(m.p_rm_Vertices); }
        if (m.p_rm_Indices)  { m.p_rm_Indices->Destroy();  xr_delete(m.p_rm_Indices); }
        xr_delete(e.vis);
    }
    s_extensions.clear();
}

}  // namespace VK::WaterFill
