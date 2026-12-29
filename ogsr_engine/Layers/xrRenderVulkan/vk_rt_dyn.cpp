// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).
//
// xrRenderVulkan — per-frame dynamic BLAS/TLAS over the pre-skinning pool. See vk_rt_dyn.h.
#include "stdafx.h"
#include "vk_render_view.h"
#include "vk_rt_dyn.h"
#include "vk_rt_world.h"
#include "vk_lamp_rays.h"
#include "vk_ddgi.h"
#include "vk_surface_rays.h"
#include <atomic>
#include <unordered_map>
#include "vk_rt_scene.h"           // RTScene::Fns / StaticInstances / Ready / Supported
#include "vk_pass_skinned.h"       // Skinned_PreSkinRtLeaves / Skinned_PreSkinPoolAddress
#include "vk_buffer.h"
#include "vk_barriers.h"           // VK::MemoryBarrier
#include "vk_profiler.h"           // VK::Prof zones
#include "vk_command_buffer.h"     // CommandManager.GetCurrentFrame()
#include "HW_Vulkan.h"
#include "../../xr_3da/device.h"   // RV().frameIndex

extern int ps_r_ssao_enable;
extern int ps_r_ssao_debug;
extern int ps_r_rt_dyn;
extern int ps_r_rtao;
extern int ps_r_preskin;

namespace VK { namespace RTDyn {

namespace {

constexpr u32 kFramesInFlight = CVulkanCommandManager::FRAMES_IN_FLIGHT;
// One geometry per leaf; a scene with more skeleton leaves than this on screen
// keeps the first ones (the list is in upload order — world skeletons first).
constexpr u32 kMaxLeaves = 2048;

std::atomic<u64> s_indexEpoch{1};

struct Slot {
    xr_vector<PreSkinRtLeaf> topology;
    u64 indexEpoch = 0;
    u32 updates = 0;
    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    CVulkanBuffer blasBuf;    // BLAS backing store (grows with hysteresis, never shrinks)
    CVulkanBuffer tlasBuf;    // TLAS backing store
    CVulkanBuffer instBuf;    // host-visible static and dynamic instances, plus alignment
    xr_vector<VkAccelerationStructureInstanceKHR> instances;
    CVulkanBuffer scratch;    // build scratch, one region — BLAS then TLAS, barrier between
    VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    VkDeviceSize blasCap = 0;  // size the BLAS object was created with
    VkDeviceSize tlasCap = 0;
    u32 tris = 0;
    CVulkanBuffer selfBuf, selfScratch, rows;   // the player's body, and the rows of everyone
    VkAccelerationStructureKHR self = VK_NULL_HANDLE;
    VkDeviceSize selfCap = 0;
    xr_vector<PreSkinRtLeaf> selfTopology;
    VkAccelerationStructureBuildSizesInfoKHR selfSizes{};
    u64 selfEpoch = 0;
    u32 selfUpdates = 0;
    xr_vector<VkAccelerationStructureInstanceKHR> around;   // GI: the static world its TLAS was built with
    u32 aroundGen = 0;
};
// Only the host-written instance needs a copy for each frame in flight.
Slot s_liveSun, s_retiredSun[kFramesInFlight];
CVulkanBuffer s_sunInst[kFramesInFlight];
Slot s_slot[kFramesInFlight], s_gi[kFramesInFlight];
u64 s_giFrame = ~0ull;
VkAccelerationStructureKHR s_giTLAS = VK_NULL_HANDLE;
u32  s_cur   = ~0u;
u64  s_frame = ~0ull;
bool s_ready = false;
u32  s_gen   = 0;
u32  s_leaves = 0, s_tris = 0;
float s_blasMB = 0.f;

// Scratch lists, reused frame to frame.
xr_vector<VkAccelerationStructureGeometryKHR>       s_geo;
xr_vector<VkAccelerationStructureBuildRangeInfoKHR> s_range;
xr_vector<u32>                                      s_prim;

VkDeviceSize AlignUp(VkDeviceSize v, VkDeviceSize a) { return (v + a - 1) & ~(a - 1); }

// An acceleration structure may be built into an object created LARGER than the
// build needs, so the object is kept until it has to grow — a per-frame create
// would be cheap, but not free, and the size only moves when the visible set does.
bool EnsureAS(VkAccelerationStructureKHR& as, CVulkanBuffer& buf, VkDeviceSize& cap,
              VkDeviceSize need, VkAccelerationStructureTypeKHR type, bool compact = false)
{
    const RTScene::ASFns& F = RTScene::Fns();
    if (as != VK_NULL_HANDLE && cap >= need) return true;
    if (as != VK_NULL_HANDLE) { F.destroy(VulkanHW.m_Device, as, nullptr); as = VK_NULL_HANDLE; }
    const VkDeviceSize alloc = _max<VkDeviceSize>(need + need / (compact ? 8 : 2) + 4096, 4096);
    if (!EnsureBuffer(buf, alloc, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, true)) return false;
    VkAccelerationStructureCreateInfoKHR ci = {};
    ci.sType  = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    ci.buffer = buf.GetHandle();
    ci.size   = alloc;
    ci.type   = type;
    if (F.create(VulkanHW.m_Device, &ci, nullptr, &as) != VK_SUCCESS) { as = VK_NULL_HANDLE; return false; }
    cap = alloc;
    return true;
}

void DestroySlot(Slot& s)
{
    const RTScene::ASFns& F = RTScene::Fns();
    if (s.blas != VK_NULL_HANDLE && F.destroy) { F.destroy(VulkanHW.m_Device, s.blas, nullptr); s.blas = VK_NULL_HANDLE; }
    if (s.tlas != VK_NULL_HANDLE && F.destroy) { F.destroy(VulkanHW.m_Device, s.tlas, nullptr); s.tlas = VK_NULL_HANDLE; }
    s.blasBuf.Destroy(); s.tlasBuf.Destroy(); s.instBuf.Destroy(); s.scratch.Destroy();
    if (s.self != VK_NULL_HANDLE && F.destroy) { F.destroy(VulkanHW.m_Device, s.self, nullptr); s.self = VK_NULL_HANDLE; }
    s.selfBuf.Destroy(); s.selfScratch.Destroy(); s.rows.Destroy();
    s.blasCap = s.tlasCap = s.selfCap = 0;
    s.tris = 0;
    s.topology.clear();
    s.selfTopology.clear();
}

void RetireSun(u32 slot, bool releaseScratch)
{
    auto& src = s_liveSun;
    auto& dst = s_retiredSun[slot];
    dst.blas = src.blas; src.blas = VK_NULL_HANDLE;
    dst.tlas = src.tlas; src.tlas = VK_NULL_HANDLE;
    dst.blasBuf.AdoptFrom(src.blasBuf);
    dst.tlasBuf.AdoptFrom(src.tlasBuf);
    if (releaseScratch) dst.scratch.AdoptFrom(src.scratch);
    src.blasCap = src.tlasCap = 0;
    src.topology.clear();
}
}   // anon namespace

void BeginSunFrame(bool enabled)
{
    const u32 slot = CommandManager.GetCurrentFrame() % kFramesInFlight;
    DestroySlot(s_retiredSun[slot]);
    if (!enabled) {
        s_sunInst[slot].Destroy();
        RetireSun(slot, true);
    }
}

void InvalidateIndexCache() { s_indexEpoch.fetch_add(1, std::memory_order_relaxed); }

static bool ForAO()
{
    return ps_r_ssao_enable && ps_r_ssao_debug <= 1 && ps_r_rt_dyn != 0 && ps_r_rtao != 0 && ps_r_preskin != 0 && RTScene::Supported();
}

bool Wanted()
{
    return ForAO() || ((LampRays::Active() || SurfaceRays::BodyReach() > 0.f) && ps_r_rt_dyn != 0 && ps_r_preskin != 0);
}

bool WantedByGI()
{
    return ps_r_rt_dyn != 0 && ps_r_preskin != 0 && DDGI::Enabled();
}

bool                       Ready()      { return s_ready && s_frame == (u64)RV().frameIndex && s_cur != ~0u; }
VkAccelerationStructureKHR TLAS()       { return Ready() ? s_slot[s_cur].tlas : VK_NULL_HANDLE; }
u32                        TriCount()   { return Ready() ? s_slot[s_cur].tris : 0; }
u32                        Generation() { return s_gen; }
static u64 s_rowsFrame = ~0ull;
VkBuffer                   Rows()       { return Ready() && s_rowsFrame == s_frame ? s_slot[s_cur].rows.GetHandle() : VK_NULL_HANDLE; }

static VkAccelerationStructureGeometryKHR LeafGeometry(const PreSkinRtLeaf& L, VkDeviceAddress pool)
{
    VkAccelerationStructureGeometryKHR g = {};
    g.sType        = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    g.flags        = VK_GEOMETRY_OPAQUE_BIT_KHR;   // AO wants a surface, not an alpha test
    g.geometry.triangles.sType        = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    g.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    g.geometry.triangles.vertexData.deviceAddress = pool + VkDeviceSize(L.poolFirst) * 36u;   // vertHW_1W: position first
    g.geometry.triangles.vertexStride = 36;
    g.geometry.triangles.maxVertex    = _max(1u, L.vertCount) - 1;
    g.geometry.triangles.indexType    = L.iType;
    g.geometry.triangles.indexData.deviceAddress = L.ibAddr;
    return g;
}

static void WriteRows(Slot& s, const xr_vector<PreSkinRtLeaf>& leaves, const xr_vector<PreSkinRtLeaf>& self, VkDeviceAddress pool)
{
    EnsureBuffer(s.rows, kRows * sizeof(GILeaf), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    auto* rows = static_cast<GILeaf*>(s.rows.Map());
    if (!rows) return;
    static std::unordered_map<const void*, u32> hints;   // material -> its place in the texture array
    const auto fill = [&](GILeaf* to, const xr_vector<PreSkinRtLeaf>& from, u32 most) {
        for (u32 i = 0; i < from.size() && i < most; ++i) {
            const auto& L = from[i];
            const u32 tex = L.material ? RTWorld::DynamicTexture(L.material, hints[L.material]) : ~0u;
            to[i] = { pool + 36ull * L.poolFirst, L.ibAddr & ~3ull, tex == ~0u ? 0u : tex,
                      u32(L.iType == VK_INDEX_TYPE_UINT32), u32((L.ibAddr >> 1) & 1), u32(tex == ~0u) };
        }
    };
    if (hints.size() > 4096) hints.clear();
    fill(rows, leaves, kSelfRow);
    fill(rows + kSelfRow, self, kRows - kSelfRow);
    s.rows.Flush();
    s.rows.Unmap();
    s_rowsFrame = s_frame;
}

// Whether a tree built for one leaf can be refitted to the other.
static bool SameLeaf(const PreSkinRtLeaf& was, const PreSkinRtLeaf& now)
{
    return was.ibAddr == now.ibAddr && was.iType == now.iType &&
           was.indexCount == now.indexCount && was.vertCount == now.vertCount &&
           was.hidden[0] == now.hidden[0] && was.hidden[1] == now.hidden[1] &&   // a refit may not wake or put to sleep a triangle
           was.owner == now.owner;   // two men with the same rifle: a refit across them ruins the tree
}

// The player's body, a few parts of its own instance. Returns its address, 0 = none.
static VkDeviceAddress BuildSelf(VkCommandBuffer cmd, Slot& s, const xr_vector<PreSkinRtLeaf>& self, VkDeviceAddress pool)
{
    const RTScene::ASFns& F = RTScene::Fns();
    const u32 n = _min((u32)self.size(), kRows - kSelfRow);
    if (!n) return 0;
    s_geo.resize(n); s_range.resize(n); s_prim.resize(n);
    for (u32 i = 0; i < n; ++i) {
        s_geo[i]   = LeafGeometry(self[i], pool);
        s_prim[i]  = self[i].indexCount / 3;
        s_range[i] = { s_prim[i], 0, 0, 0 };
    }
    const u64 epoch = s_indexEpoch.load(std::memory_order_relaxed);
    bool refit = s.self && s.selfEpoch == epoch && s.selfTopology.size() == n && s.selfUpdates < 60;
    for (u32 i = 0; i < n && refit; ++i) refit = SameLeaf(s.selfTopology[i], self[i]);
    VkAccelerationStructureBuildGeometryInfoKHR bi = {};
    bi.sType         = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bi.type          = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bi.flags         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
                       VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    bi.mode          = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bi.geometryCount = n;
    bi.pGeometries   = s_geo.data();
    VkAccelerationStructureBuildSizesInfoKHR sz = {};
    sz.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    if (refit) sz = s.selfSizes;
    else {
        s.selfTopology.clear();
        F.sizes(VulkanHW.m_Device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, s_prim.data(), &sz);
    }
    const u32 align = _max(256u, RTScene::ScratchAlign());
    if (!EnsureAS(s.self, s.selfBuf, s.selfCap, sz.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) ||
        !EnsureBuffer(s.selfScratch, AlignUp(_max(sz.buildScratchSize, sz.updateScratchSize), align) + align, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)) return 0;
    if (refit) {
        bi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
        bi.srcAccelerationStructure = s.self;
        ++s.selfUpdates;
    } else {
        s.selfTopology.assign(self.begin(), self.begin() + n);
        s.selfEpoch = epoch;
        s.selfSizes = sz;
        s.selfUpdates = 0;
    }
    bi.dstAccelerationStructure  = s.self;
    bi.scratchData.deviceAddress = AlignUp(s.selfScratch.GetDeviceAddress(), align);
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = s_range.data();
    F.cmdBuild(cmd, 1, &bi, &pRange);
    VkAccelerationStructureDeviceAddressInfoKHR ai = {};
    ai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    ai.accelerationStructure = s.self;
    return F.address(VulkanHW.m_Device, &ai);
}

// Same builder, separate in-flight storage. AO still sees all actors.
// GI needs only the opaque subset, even for shadow rays with mask 1.
template<bool GI, bool Sun = false>
static void Build(VkCommandBuffer cmd, const xr_vector<PreSkinRtLeaf>& leaves, const xr_vector<PreSkinRtLeaf>* self = nullptr, VkAccelerationStructureKHR* result = nullptr)
{
    const RTScene::ASFns& F = RTScene::Fns();
    const VkDeviceAddress pool = Skinned_PreSkinPoolAddress();
    if (leaves.empty() || (!Sun && pool == 0)) return;   // nothing dynamic: consumers keep the static TLAS

    const u32 n = _min((u32)leaves.size(), self ? kSelfRow : kMaxLeaves);
    const u32 slot = CommandManager.GetCurrentFrame() % kFramesInFlight;
    Slot& s = Sun ? s_liveSun : GI ? s_gi[slot] : s_slot[slot];
    // Only positions may change. Match immutable index streams in geometry
    // order, including the submesh offset in ibAddr. Periodically rebuild to
    // restore traversal quality when actors move apart.
    const u64 epoch = s_indexEpoch.load(std::memory_order_relaxed);
    bool refit = s.blas && s.indexEpoch == epoch && s.topology.size() == n && s.updates < 60;
    s_geo.resize(n); s_range.resize(n); s_prim.resize(n);
    u32 tris = 0;
    bool still = GI;   // nothing moved since this slot was built
    for (u32 i = 0; i < n; ++i) {
        const PreSkinRtLeaf& L = leaves[i];
        refit = refit && SameLeaf(s.topology[i], L);
        still = still && refit && s.topology[i].pose == L.pose;
        VkAccelerationStructureGeometryKHR& g = s_geo[i];
        g = LeafGeometry(L, pool);
        if constexpr (Sun) {
            if (L.iType == VK_INDEX_TYPE_NONE_KHR) {
                g.flags = 0; // leaf alpha test, primitive index addresses the gather
                g.geometry.triangles.vertexData.deviceAddress = L.ibAddr;
                g.geometry.triangles.vertexStride = 12;
                g.geometry.triangles.indexData.deviceAddress = 0;
            }
        }
        s_prim[i]  = L.indexCount / 3;
        s_range[i] = { s_prim[i], 0, 0, 0 };
        tris += s_prim[i];
    }
    if (!tris) return;

    // ---- BLAS sizes ------------------------------------------------------
    VkAccelerationStructureBuildGeometryInfoKHR bi = {};
    bi.sType         = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bi.type          = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bi.flags         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
                       VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    bi.mode          = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bi.geometryCount = n;
    bi.pGeometries   = s_geo.data();
    VkAccelerationStructureBuildSizesInfoKHR sz = {};
    sz.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    if (refit) sz = s.sizes;
    else {
        s.topology.clear(); // a failed reallocation must never allow a stale refit
        F.sizes(VulkanHW.m_Device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, s_prim.data(), &sz);
    }

    // ---- TLAS sizes (static instances + this one) -------------------------
    auto& inst = s.instances;
    inst.resize(RTScene::StaticCapacity() + 2);
    u32 nInst = Sun ? 0u : RTScene::StaticInstances(inst.data());
    if constexpr (GI) {
        // Doors stand still nearly always: keep the tree while they and the world around them do.
        if (still && s.tlas && s.aroundGen == RTScene::Generation() && s.around.size() == nInst &&
            !memcmp(s.around.data(), inst.data(), nInst * sizeof(inst[0]))) {
            s_giTLAS = s.tlas;
            return;
        }
        s.around.clear();
    }

    VkAccelerationStructureGeometryKHR tgeo = {};
    tgeo.sType        = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    tgeo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tgeo.flags        = VK_GEOMETRY_OPAQUE_BIT_KHR;
    tgeo.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    VkAccelerationStructureBuildGeometryInfoKHR tbi = {};
    tbi.sType         = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    tbi.type          = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tbi.flags         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    tbi.mode          = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    tbi.geometryCount = 1;
    tbi.pGeometries   = &tgeo;
    const u32 nInstTotal = nInst + 1 + (self && !self->empty() ? 1 : 0);
    VkAccelerationStructureBuildSizesInfoKHR tsz = {};
    tsz.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    F.sizes(VulkanHW.m_Device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tbi, &nInstTotal, &tsz);

    const u32 align = _max(256u, RTScene::ScratchAlign());
    const VkDeviceSize scratchNeed = AlignUp(_max(_max(sz.buildScratchSize, sz.updateScratchSize), tsz.buildScratchSize), align) + align;
    // Keep old builds alive through this slot's fence, including a grow following a refit.
    if constexpr (Sun) {
        if (s.scratch.GetSize() < scratchNeed) s_retiredSun[slot].scratch.AdoptFrom(s.scratch);
        if (s.blas && (s.blasCap < sz.accelerationStructureSize || s.tlasCap < tsz.accelerationStructureSize)) {
            RetireSun(slot, false);
            refit = false;
        }
    }
    CVulkanBuffer& instance = Sun ? s_sunInst[slot] : s.instBuf;
    const bool ok =
        EnsureAS(s.blas, s.blasBuf, s.blasCap, sz.accelerationStructureSize,  VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, Sun) &&
        EnsureAS(s.tlas, s.tlasBuf, s.tlasCap, tsz.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) &&
        EnsureBuffer(s.scratch, Sun && !s.scratch.IsValid() ? scratchNeed + scratchNeed / 8 : scratchNeed, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true) &&
        EnsureBuffer(instance, nInstTotal * sizeof(VkAccelerationStructureInstanceKHR) + 16,
                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, false);
    if (!ok) {
        static bool s_said = false;
        if (!s_said) { s_said = true; Msg("![VK RTDyn] AS alloc failed — dynamics stay out of the BVH"); }
        return;
    }

    const int zone = VK::Prof::ZoneBegin(cmd, Sun ? "Sun/Build" : GI ? "RT/BuildGI" : "RT/BuildDyn");

    // The pool was written by the PreSkin compute pass; its own barrier only
    // covered vertex-attribute reads. Build-input reads happen at the AS-build
    // stage as SHADER_READ.
    VK::MemoryBarrier(cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT);

    const VkDeviceSize scratchAddr = AlignUp(s.scratch.GetDeviceAddress(), align);
    if (refit) {
        bi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
        bi.srcAccelerationStructure = s.blas;
        ++s.updates;
    } else {
        s.topology.assign(leaves.begin(), leaves.begin() + n);
        s.indexEpoch = epoch;
        s.sizes = sz;
        s.updates = 0;
    }
    if constexpr (GI) for (u32 i = 0; i < n; ++i) s.topology[i].pose = leaves[i].pose;
    bi.dstAccelerationStructure  = s.blas;
    bi.scratchData.deviceAddress = scratchAddr;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = s_range.data();
    F.cmdBuild(cmd, 1, &bi, &pRange);
    VkDeviceAddress body = 0;
    if (self && !self->empty()) {
        const int own = VK::Prof::ZoneBegin(cmd, "RT/BuildSelf");
        body = BuildSelf(cmd, s, *self, pool);
        VK::Prof::ZoneEnd(cmd, own);
    }
    if (self) WriteRows(s, leaves, *self, pool);

    // TLAS reads the BLAS and reuses the scratch → READ|WRITE (same lesson as vk_rt_scene, 20-08).
    VK::MemoryBarrier(cmd,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);

    // The dynamic instance: identity (the pool is world-space), mask 0x04, and a
    // custom index no static triangle can have — rtao.frag reads it to skip the
    // back-face rule, whose winding guarantee holds for the render world only.
    {
        VkAccelerationStructureDeviceAddressInfoKHR ai = {};
        ai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        ai.accelerationStructure = s.blas;
        VkAccelerationStructureInstanceKHR& d = inst[nInst];
        d = {};
        d.transform.matrix[0][0] = 1.f; d.transform.matrix[1][1] = 1.f; d.transform.matrix[2][2] = 1.f;
        d.instanceCustomIndex = Sun ? 0u : 0xFFFFFFu;
        d.mask  = GI ? 1u : 4u;
        d.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        d.accelerationStructureReference = F.address(VulkanHW.m_Device, &ai);
        ++nInst;
        if (body) {
            VkAccelerationStructureInstanceKHR& b = inst[nInst++];
            b = d;
            b.instanceCustomIndex = 0xFFFFFEu;
            b.mask = 8u;
            b.accelerationStructureReference = body;
        }
    }
    // Instance data must sit on a 16-byte address (VUID 03715 — the static path's
    // buffer came out 8-aligned once); write at the aligned offset inside the buffer.
    const VkDeviceAddress instBase    = instance.GetDeviceAddress();
    const VkDeviceAddress instAligned = AlignUp(instBase, 16);
    {
        u8* dst = (u8*)instance.Map();
        if (!dst) { VK::Prof::ZoneEnd(cmd, zone); return; }
        memcpy(dst + (instAligned - instBase), inst.data(), nInst * sizeof(VkAccelerationStructureInstanceKHR));
        instance.Flush();
        instance.Unmap();
    }
    tgeo.geometry.instances.data.deviceAddress = instAligned;
    tbi.dstAccelerationStructure  = s.tlas;
    tbi.scratchData.deviceAddress = scratchAddr;
    VkAccelerationStructureBuildRangeInfoKHR trange = { nInst, 0, 0, 0 };
    const VkAccelerationStructureBuildRangeInfoKHR* pTRange = &trange;
    F.cmdBuild(cmd, 1, &tbi, &pTRange);

    VK::MemoryBarrier(cmd,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    VK::Prof::ZoneEnd(cmd, zone);

    if constexpr (Sun) { *result = s.tlas; return; }
    s.tris   = tris;
    if constexpr (GI) {
        s_giTLAS = s.tlas;
        s.around.assign(inst.begin(), inst.begin() + nInst - 1);   // without its own instance
        s.aroundGen = RTScene::Generation();
        static bool first = true;
        if (first) Msg("[GI rigid] leaves=%u tris=%u BLAS=%llu TLAS=%llu scratch=%llu", n, tris,
            (unsigned long long)s.blasCap, (unsigned long long)s.tlasCap, (unsigned long long)scratchNeed);
        first = false;
        return;
    }
    s_cur    = slot;
    s_ready  = true;
    s_leaves = n;
    s_tris   = tris;
    s_blasMB = float(sz.accelerationStructureSize) / (1024.f * 1024.f);
    ++s_gen;

    static bool s_first = false;
    if (!s_first) {
        s_first = true;
        Msg("[VK RTDyn] first build: %u leaves, %u tris | blas %.2f MB (obj %.2f) tlas %u KB scratch %.2f MB | %u static instance(s)",
            n, tris, s_blasMB, float(s.blasCap) / (1024.f * 1024.f), u32(tsz.accelerationStructureSize / 1024),
            float(scratchNeed) / (1024.f * 1024.f), nInst - 1);
    }
    static u32 frames = 0, refits = 0;
    ++frames;
    if (refit) ++refits;
    if (frames == 300) {
        Msg("[VK RTDyn] leaves=%u tris=%u blas=%.2f MB refits=%u/%u", n, tris, s_blasMB, refits, frames);
        frames = refits = 0;
    }
}

VkAccelerationStructureKHR BuildSun(VkCommandBuffer cmd, xr_vector<PreSkinRtLeaf>& leaves, VkDeviceAddress trees, u32 tris)
{
    if (!leaves.empty() && !Skinned_PreSkinPoolAddress()) return VK_NULL_HANDLE;
    if (tris) {
        PreSkinRtLeaf forest{};
        forest.iType = VK_INDEX_TYPE_NONE_KHR;
        forest.ibAddr = trees;
        forest.indexCount = forest.vertCount = tris * 3;
        leaves.push_back(forest);
    }
    if (leaves.size() > kMaxLeaves) return VK_NULL_HANDLE;
    VkAccelerationStructureKHR result{};
    Build<false, true>(cmd, leaves, nullptr, &result);
    return result;
}

void Update(VkCommandBuffer cmd)
{
    // SSAOPass::Execute runs twice a frame (home pass + the Stage D clone); the
    // structure is per frame, so the second call finds it already built.
    if (s_frame == (u64)RV().frameIndex) return;
    s_frame = (u64)RV().frameIndex;
    s_ready = false;

    if (!Wanted() || !RTScene::Ready()) return;
    const RTScene::ASFns& F = RTScene::Fns();
    if (!F.create || !F.cmdBuild) return;

    static xr_vector<PreSkinRtLeaf> leaves;
    leaves.clear();
    for (const auto& leaf : Skinned_PreSkinRtLeaves())
        if (!leaf.giOnly) leaves.push_back(leaf);
    Build<false>(cmd, leaves, SurfaceRays::Active() ? &Skinned_PreSkinRtSelf() : nullptr);
}

VkAccelerationStructureKHR GITLAS()
{
    return s_giFrame == (u64)RV().frameIndex && s_giTLAS ? s_giTLAS : RTScene::TLAS();
}

void UpdateGI(VkCommandBuffer cmd, GILeaf* rows)
{
    s_giFrame = (u64)RV().frameIndex;
    s_giTLAS = VK_NULL_HANDLE;
    if (!WantedByGI() || !RTScene::Ready() || !RTScene::Fns().cmdBuild || !RTScene::Fns().create) return;
    static xr_vector<PreSkinRtLeaf> selected, found;
    selected.clear();
    found.clear();
    const auto pool = Skinned_PreSkinPoolAddress();
    if (!pool) return;
    for (const auto& leaf : Skinned_PreSkinRtLeaves())
        if (leaf.giMaterial && leaf.indexCount / 3 < (1u << 20)) found.push_back(leaf);
    float least = 0.f;
    if (found.size() > MaxGILeaves) {   // no room for all: the ones that look largest
        static xr_vector<float> sizes;
        sizes.clear();
        for (const auto& leaf : found) sizes.push_back(leaf.giSize);
        std::nth_element(sizes.begin(), sizes.begin() + MaxGILeaves - 1, sizes.end(), std::greater<float>());
        least = sizes[MaxGILeaves - 1];
    }
    for (const auto& leaf : found) {
        if (leaf.giSize < least) continue;
        const u32 tex = RTWorld::DynamicTexture(leaf.giMaterial);
        if (tex == ~0u) continue;
        rows[selected.size()] = {pool + 36ull * leaf.poolFirst, leaf.ibAddr & ~3ull,
            tex, u32(leaf.iType == VK_INDEX_TYPE_UINT32), u32((leaf.ibAddr >> 1) & 1), 0};
        selected.push_back(leaf);
        if (selected.size() == MaxGILeaves) break;
    }
    Build<true>(cmd, selected);
}

void Destroy()
{
    if (VulkanHW.m_Device == VK_NULL_HANDLE) return;
    DestroySlot(s_liveSun);
    for (u32 i = 0; i < kFramesInFlight; ++i) { s_sunInst[i].Destroy(); DestroySlot(s_retiredSun[i]); DestroySlot(s_slot[i]); DestroySlot(s_gi[i]); }
    s_giTLAS = VK_NULL_HANDLE;
    s_cur = ~0u; s_ready = false;
}

void OnLevelUnload()
{
    s_giTLAS = VK_NULL_HANDLE;
    InvalidateIndexCache();
    s_ready = false;
    s_cur   = ~0u;
}

}}  // namespace VK::RTDyn
