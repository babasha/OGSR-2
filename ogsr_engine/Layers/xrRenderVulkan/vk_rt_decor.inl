// Model-space acceleration structures live for one level across both TLAS slots.
// Both RT sources share local faces across placements. CFORM uses its
// own slot zero fallback in the collision material table.
struct LocalAS
{
    CVulkanBuffer vertices, storage, scratch;
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VkDeviceAddress address = 0, compactAddress = 0;
    CVulkanBuffer compactStorage;
    VkAccelerationStructureKHR compact = VK_NULL_HANDLE;
    VkQueryPool sizeQuery = VK_NULL_HANDLE;
    u64 built = 0, retire = 0;
    u32 owner = 0;
    bool inputsLive = false;
    std::vector<std::vector<std::uint16_t>> order;
};
static std::map<size_t, LocalAS> localAS;
struct LocalDraw
{
    size_t placement;
};
static std::vector<LocalDraw> pending;
static bool decorDirty = false;
static bool decorPending = false;
static void ClearDecorAS()
{
    for (auto &kv : localAS)
    {
        auto &b = kv.second;
        if (b.handle)
            pfnDestroyAS(VulkanHW.m_Device, b.handle, nullptr);
        if (b.compact) pfnDestroyAS(VulkanHW.m_Device,b.compact,nullptr);
        if (b.sizeQuery) vkDestroyQueryPool(VulkanHW.m_Device,b.sizeQuery,nullptr);
        b.compactStorage.Destroy();
        b.storage.Destroy();
        b.scratch.Destroy();
        b.vertices.Destroy();
    }
    decorDirty=decorPending=false;
    localAS.clear();
    pending.clear();
}
// Poll only after the build frame has retired. The compact copy becomes
// visible through the next TLAS publication. Its predecessor must survive
// all frames tracing the previous TLAS, including the dynamic combined one.
static void CompactDecor(VkCommandBuffer cmd)
{
    if (!decorPending) return;
    decorPending=false;
    auto device=VulkanHW.m_Device;
    auto copy=(PFN_vkCmdCopyAccelerationStructureKHR)vkGetDeviceProcAddr(device,"vkCmdCopyAccelerationStructureKHR");
    u64 live=0;
    for(auto& h:HDDecor::houseMemory) h.blas=0;
    for(auto& [key,b]:localAS) {
        if(!b.address) continue;

        if(b.inputsLive && s_frame>b.built+kFramesInFlight) {
            b.vertices.Destroy();
            b.scratch.Destroy();
            b.inputsLive=false;
            if(b.sizeQuery) {
                VkDeviceSize bytes=0;
                const auto result=vkGetQueryPoolResults(device,b.sizeQuery,0,1,sizeof(bytes),&bytes,sizeof(bytes),VK_QUERY_RESULT_64_BIT);
                if(result==VK_NOT_READY) { b.inputsLive=true; decorPending=true; continue; }
                vkDestroyQueryPool(device,b.sizeQuery,nullptr);
                b.sizeQuery=VK_NULL_HANDLE;
                if(result==VK_SUCCESS && copy && bytes && bytes<b.storage.GetSize() &&
                    EnsureBuffer(b.compactStorage,bytes,VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,true)) {
                    VkAccelerationStructureCreateInfoKHR ci={};
                    ci.sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
                    ci.type=VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                    ci.buffer=b.compactStorage.GetHandle();
                    ci.size=bytes;
                    if(pfnCreateAS(device,&ci,nullptr,&b.compact)==VK_SUCCESS) {
                        VkAccelerationStructureDeviceAddressInfoKHR ai={};
                        ai.sType=VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
                        ai.accelerationStructure=b.compact;
                        b.compactAddress=pfnGetASAddr(device,&ai);
                        if(b.compactAddress) {
                            VkCopyAccelerationStructureInfoKHR c={};
                            c.sType=VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
                            c.src=b.handle; c.dst=b.compact; c.mode=VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
                            copy(cmd,&c);
                            decorDirty=true;
                        }
                    }
                    if(!b.compactAddress) {
                        if(b.compact) pfnDestroyAS(device,b.compact,nullptr);
                        b.compact=VK_NULL_HANDLE; b.compactStorage.Destroy();
                        Msg("! [HD RT] compact allocation failed, retaining original BLAS");
                    }
                }
            }
        }
        if(b.compactAddress && b.handle) {
            if(!b.retire && !decorDirty) b.retire=s_frame+kFramesInFlight+1;
            if(b.retire && s_frame>=b.retire) {
                pfnDestroyAS(device,b.handle,nullptr);
                b.handle=VK_NULL_HANDLE; b.storage.Destroy();
            }
        }
        decorPending |= b.inputsLive || (b.compactAddress && b.handle);
        const auto bytes=(b.handle ? b.storage.GetSize():0)+(b.compact ? b.compactStorage.GetSize():0);
        HDDecor::Owner(b.owner).blas+=bytes;
        live+=bytes;
    }
    if(decorDirty)
        VK::MemoryBarrier(cmd,VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                          VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    if(decorDirty || !decorPending) Msg("[HD RT] compaction live_AS=%llu",(unsigned long long)live);
    if(!decorPending) Msg("[HD RT] resident_BLAS=%llu models=%u scratch=0",(unsigned long long)live,u32(localAS.size()));
}
static void SelectDecor(Slot &slot)
{
    slot.hiddenGroups=InstanceGPU::HiddenGroups();
    slot.local.clear();
    slot.localTris = 0;
    pending.clear();
    if (!ps_r_hd_rt_instances)
        return;
    const auto &places = HDDecor::Placements();
    for (size_t j = 0; j < places.size(); ++j)
    {
        const auto &obj = places[j];
        const auto &mesh = HDDecor::LevelScene().meshes[obj.model];
        // Only the explicit QA mask can remove an HD instance. The
        // moving scene volume limits world geometry, not local BLAS.
        if (slot.hiddenGroups & obj.streamBit) continue;
        size_t tris = 0;
        for (const auto &p : mesh.parts)
            if (HDDecor::OpaqueRT(p.surface.id))
                tris += p.indices.size() / 3;
        if (!tris)
            continue;
        pending.push_back({j});
        slot.localTris += u32(tris);
    }
}
static bool BuildLocal(VkCommandBuffer cmd, LocalAS &b, const HDDecor::Mesh &mesh, const HDDecor::Mesh &source)
{
    if (b.address)
        return true;
    std::vector<HDDecor::Vec3> pos;
    b.order.resize(mesh.parts.size());
    for (size_t k = 0; k < mesh.parts.size(); ++k)
    {
        const auto &p = mesh.parts[k];
        if (!HDDecor::OpaqueRT(p.surface.id)) continue;
        b.order[k] = HDDecor::RayOrder(p, source.parts[k]);
        for (auto i : b.order[k]) pos.push_back(p.vertices[i].position);
    }
    const u32 count = u32(pos.size() / 3);
    const size_t bytes = pos.size() * sizeof(pos[0]);
    if (!count ||
        !EnsureBuffer(b.vertices, bytes, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, false) ||
        !WriteHost(b.vertices, pos.data(), bytes))
        return false;
    VkAccelerationStructureGeometryKHR geo = {};
    geo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geo.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    auto &tri = geo.geometry.triangles;
    tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    tri.vertexData.deviceAddress = b.vertices.GetDeviceAddress();
    tri.vertexStride = sizeof(pos[0]);
    tri.maxVertex = u32(pos.size() - 1);
    tri.indexType = VK_INDEX_TYPE_NONE_KHR;
    VkAccelerationStructureBuildGeometryInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    info.geometryCount = 1;
    info.pGeometries = &geo;
    VkAccelerationStructureBuildSizesInfoKHR sizes = {};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    pfnGetSizes(VulkanHW.m_Device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &count, &sizes);
    if (!EnsureBuffer(b.storage, sizes.accelerationStructureSize,
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, true) ||
        !EnsureBuffer(b.scratch, sizes.buildScratchSize + s_scratchAlign, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true))
        return false;
    VkAccelerationStructureCreateInfoKHR ci = {};
    ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    ci.type = info.type;
    ci.buffer = b.storage.GetHandle();
    ci.size = sizes.accelerationStructureSize;
    if (pfnCreateAS(VulkanHW.m_Device, &ci, nullptr, &b.handle) != VK_SUCCESS)
        return false;
    VkAccelerationStructureDeviceAddressInfoKHR ai = {};
    ai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    ai.accelerationStructure = b.handle;
    b.address = pfnGetASAddr(VulkanHW.m_Device, &ai);
    if (!b.address)
    {
        pfnDestroyAS(VulkanHW.m_Device, b.handle, nullptr);
        b.handle = VK_NULL_HANDLE;
        return false;
    }
    info.dstAccelerationStructure = b.handle;
    info.scratchData.deviceAddress = AlignUp(b.scratch.GetDeviceAddress(), s_scratchAlign);
    VkAccelerationStructureBuildRangeInfoKHR range = {count, 0, 0, 0};
    const auto *ranges = &range;
    pfnCmdBuild(cmd, 1, &info, &ranges);
    b.built=s_frame;
    b.inputsLive=decorPending=true;
    const auto query=(PFN_vkCmdWriteAccelerationStructuresPropertiesKHR)vkGetDeviceProcAddr(VulkanHW.m_Device,"vkCmdWriteAccelerationStructuresPropertiesKHR");
    VkQueryPoolCreateInfo qi={};
    qi.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qi.queryCount=1; qi.queryType=VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
    if(query && vkCreateQueryPool(VulkanHW.m_Device,&qi,nullptr,&b.sizeQuery)==VK_SUCCESS) {
        vkCmdResetQueryPool(cmd,b.sizeQuery,0,1);
        VK::MemoryBarrier(cmd,VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                          VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
        query(cmd,1,&b.handle,qi.queryType,b.sizeQuery,0);
    } else Msg("! [HD RT] no compact size query for %s",mesh.path.c_str());
    Msg("[hddecor] local BLAS %s tris=%u bytes=%llu", mesh.path.c_str(), count, (unsigned long long)ci.size);
    return true;
}
static bool BuildDecor(VkCommandBuffer cmd, Slot &slot)
{
    for (const auto &draw : pending)
    {
        const auto &obj = HDDecor::Placements()[draw.placement];
        const auto &mesh = HDDecor::LevelScene().meshes[obj.model];
        auto &b = localAS[obj.model];
        if(!b.address) b.owner=obj.streamBit;
        if (!BuildLocal(cmd, b, mesh, HDDecor::LevelScene().meshes[obj.source]))
            return false;
        VkAccelerationStructureInstanceKHR entry = {};
        Fmatrix m, tilt;
        m.rotateY(deg2rad(obj.rotation[1]));
        m.mulB_43(tilt.rotateX(deg2rad(obj.rotation[0])));
        m.mulB_43(tilt.rotateZ(deg2rad(obj.rotation[2])));
        for (int j = 0; j < 3; ++j)
        {
            for (int k = 0; k < 3; ++k)
                entry.transform.matrix[j][k] = m.m[k][j];
            entry.transform.matrix[j][3] = obj.position[j];
        }
        entry.instanceCustomIndex = 0x800000u | u32(draw.placement);
        entry.mask = 1;
        entry.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        entry.accelerationStructureReference = b.compactAddress ? b.compactAddress : b.address;
        slot.local.push_back(entry);
    }
    if(decorPending) {
        u64 inputs=0, storage=0, scratch=0;
        for(const auto& pair:localAS) {
            const auto& b=pair.second;
            if(b.inputsLive) { inputs+=b.vertices.GetSize(); scratch+=b.scratch.GetSize(); }
            if(b.handle) storage+=b.storage.GetSize();
            if(b.compact) storage+=b.compactStorage.GetSize();
        }
        Msg("[HD RT] build AS=%llu scratch=%llu inputs=%llu",(unsigned long long)storage,
            (unsigned long long)scratch,(unsigned long long)inputs);
    }
    Msg("[hddecor] RT instances=%u unique_BLAS=%u shared_tris=%u world=%u",u32(slot.local.size()),u32(localAS.size()),slot.localTris,slot.tris);
    return true;
}
