#version 450
#extension GL_GOOGLE_include_directive : require
// GPU-driven world forward culling. One invocation per cullable ENTRY — a whole
// static mesh or, when r_cluster split it, one ~128-tri cluster of it (the shader
// doesn't distinguish; a cluster is just a small mesh) — sphere vs the camera's
// 6 frustum planes → atomically append a VkDrawIndexedIndirectCommand into the
// entry's material-group region. Regions are exact prefix sums (groupBase[g]),
// not uniform maxGroupMesh strides: clusters skew group sizes far too much.
// Mirrors world geometry being world-space (no transform): the draw needs only
// indexCount/firstIndex/vertexOffset. Single dispatch routes all groups via the
// per-entry group index (no per-group dispatch).
layout(local_size_x = 256) in;

#include "cluster_meta.glsl"   // struct Meta — matches VK::WorldGPU::GpuMeshMeta
#include "draw_cmd.glsl"       // struct Cmd — matches VkDrawIndexedIndirectCommand

layout(set = 0, binding = 0) readonly buffer Metas  { Meta metas[]; };
layout(set = 0, binding = 1)          buffer Cmds   { Cmd  cmds[];  };
layout(set = 0, binding = 2)          buffer Count  { uint counts[]; };
layout(set = 0, binding = 3) readonly buffer Bases  { uint groupBase[]; };   // per-group cmd-region base
// ---- Stage B page streaming (vk_cluster_stream) ----
// streamBits: 2 bits/entry packed 16-per-u32 — bit0 drawable (page + whole
// cohort resident), bit1 streaming leaf (children not fully resident: draw me
// even when the cut wants finer, and request the missing pages).
// pageSlotBase: per-page PAIRS — [2p] firstIndex base (ib_first is page-local),
// [2p+1] firstVertex base in stride units (slice 2: repacked entries carry
// page-local first_vertex; raw/identity pages keep base 0 = absolute).
layout(set = 0, binding = 4) readonly buffer SBits   { uint streamBits[]; };
layout(set = 0, binding = 5) readonly buffer SBase   { uint pageSlotBase[]; };
layout(set = 0, binding = 6)          buffer SReq    { uint reqCount; uint reqItems[]; };
layout(set = 0, binding = 7)          buffer STouch  { uint touched[]; };   // page bitset (LRU feedback)
const uint kReqCap = 4096u;   // = ClusterStream kMaxRequests

layout(push_constant) uniform PC {
    vec4 planes[6];
    vec4 cameraPos;      // .xyz world camera (LOD projection)
    vec4 viewDir;        // .xyz normalized camera forward (view-Z LOD projection)
    vec4 lodParams;      // x = pxScale/thresholdPx, y = min distance clamp
    uint numGroups;
    float ssaCull;       // SSA cull: 2·pxScale/r_ssa_px, 0 = off (was unused0)
    uint total;          // number of cullable entries
    uint _pad;
} pc;

#include "world_cull_common.glsl"   // projErr + emitDrawCmd — the prepass and color culls MUST agree

#include "world_cull_scan.glsl"
