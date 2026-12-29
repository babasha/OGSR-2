// Second source of rigid instances. Ownership follows level load/unload,
// independent of the editor's DynamicVisuals and transform refresh.
namespace {
struct HDRow
{
    Fvector i; u32 surface;
    Fvector j; u32 skyLo;
    Fvector k; u32 skyHi;
    Fvector c; u32 material;
};
static_assert(sizeof(HDRow)==64);
struct HDSource
{
    const vkFVisual* leaf;
    HDRow row;
    u32 lod = 0, streamingGroup = 0;
};
struct HDLevelState {
    float sphere[4], threshold[4];
    u32 history[4]={~0u,0,0,0};
};
struct HDLevelBands {
    u32 start[4]{},size[4]{};
    u32 commandBase=0,rowBase=0,capacity=0,count=1;
};
static_assert(sizeof(HDLevelState)==48 && sizeof(HDLevelBands)==48);
struct HDMesh
{
    HDLevelBands bands;
    u32 vertex=0, first=0;
    u32 count = 0;
    std::map<WorldMaterial*,std::vector<HDSource>> groups;
};
std::map<std::pair<size_t,u32>, HDMesh> models;
xr_vector<Group> hdGroups;
CVulkanBuffer hdSky, hdRows, hdVB, hdIB;
std::vector<HDDecor::Vertex> verticesHD;
std::vector<uint16_t> indicesHD;
bool perObject=false, allBindless=false;
unsigned hdReported=0;
std::vector<u32> skyWords;
std::vector<u32> streamBits;
std::vector<HDRow> shadowRows;
u32 opaqueBatches=0, hdPomBegin[2]={};
u32 streamMask=0, hiddenMask=0;
std::map<VkBuffer,bool> hdBuffers;
}

struct HDBatch {u32 row,batch,first,count;};
struct HDJob {u32 group,base,local,firstJob; HDBatch batch; u32 firstIndex,baseVertex,material,reserved;};
static_assert(sizeof(HDJob)==48);
static std::map<const vkFVisual*, HDBatch> hdIndex;
static std::vector<HDJob> hdJobs;
static std::map<size_t,HDDecor::Levels> hdLevels;
static std::map<const HDDecor::Instance*,u32> hdLevelIds;
static std::vector<HDLevelState> hdStates;
static std::vector<HDLevelBands> hdBands;
static std::vector<u32> hdSelection;
static CVulkanBuffer hdStateBuffer,hdBandBuffer;
static VkPipeline hdSelect;
struct HDSample {
    CVulkanBuffer buffer[2];
    unsigned pending=0, frame=0;
};
static HDSample hdSamples[CVulkanSync::FRAMES_IN_FLIGHT];
static bool hdStats=false;
static u32 hdLodFrame=~0u;
static std::vector<u32> hdCommandLevels; // diagnostic readback only
static u32 hdCommandCount=0,hdVisibleCount=0;

static void ReadLevels(size_t index,const HDDecor::Mesh& mesh)
{
    if (!ps_r_hd_screen_lod || ps_r_hd_instances!=1 || hdLevels.count(index)) return;
    auto& dst=hdLevels[index];
    auto read=[&](const char* ext,HDDecor::Bytes& bytes) {
        string_path file;
        if (!FS.exist(file,fsgame::game_meshes,mesh.path.c_str(),ext)) return false;
        IReader* in=FS.r_open(file);
        if (!in) return false;
        if (in->length() && in->length()<=HDDecor::MaxMesh) {
            bytes.resize(in->length());
            in->r(bytes.data(),bytes.size());
        }
        FS.r_close(in);
        return true;
    };
    HDDecor::Bytes lod,ogf;
    if (!read(".hdlod",lod)) return;
    if (!read(".ogf",ogf) || !HDDecor::ParseLevels(lod,ogf,mesh,dst))
        Msg("! [HD LOD] %s invalid sidecar or stale source, using original",mesh.path.c_str());
}

static VkDescriptorSetLayout hdSetLayout;
static VkPipelineLayout hdLayout;
static VkPipeline hdCompact;
static VkDescriptorPool hdPool;
static VkDescriptorSet hdSets[2];
static CVulkanBuffer hdJobBuffer, hdCommands[2], hdVisible[2];

static void ReleasePackResources()
{
    const auto device=VulkanHW.m_Device;
    if (hdCompact) vkDestroyPipeline(device,hdCompact,nullptr);
    if (hdLayout) vkDestroyPipelineLayout(device,hdLayout,nullptr);
    if (hdPool) vkDestroyDescriptorPool(device,hdPool,nullptr);
    if (hdSetLayout) vkDestroyDescriptorSetLayout(device,hdSetLayout,nullptr);
    hdCompact=VK_NULL_HANDLE;
    hdLayout=VK_NULL_HANDLE;
    hdPool=VK_NULL_HANDLE;
    hdSetLayout=VK_NULL_HANDLE;
    if (hdSelect) vkDestroyPipeline(device,hdSelect,nullptr);
    hdSelect=VK_NULL_HANDLE;
    hdCommandLevels.clear();
    hdLodFrame=~0u;
    hdStats=false;
    for (auto& slot:hdSamples) {
        slot.pending=0;
        for (auto& buf:slot.buffer) buf.Destroy();
    }
    hdStateBuffer.Destroy();
    hdBandBuffer.Destroy();
    hdJobBuffer.Destroy();
    for(u32 i=0;i<2;++i) {hdVisible[i].Destroy();hdCommands[i].Destroy();}
}

void ReleaseHDLists()
{
    ReleasePackResources();
    hdJobs.clear();
    hiddenMask=0;
    allBindless=false;
    hdReported=0;
}

void RegisterHDEntry(const vkFVisual* leaf, u32 group, u32 base, u32 entry, u32 material)
{
    const auto index=hdIndex.find(leaf);
    if(index==hdIndex.end()) return;

    const u32 local=entry-base;
    auto b=index->second;
    const auto& mesh=hdGroups[b.batch];
    if (perObject) b.batch=b.first=b.row;
    hdJobs.push_back({group,base,local,u32(hdJobs.size())-local,b,mesh.firstIndex,mesh.baseVertex,material,hdSelection[b.row]});
}

void BindHDLists(VkBuffer countsA, VkBuffer commandsA, VkBuffer countsB, VkBuffer commandsB)
{
    if (hdJobs.empty() && hdIndex.empty()) return;
    const auto fallback=[](const char* reason) {
        Msg("! [InstanceGPU HD] %s jobs=%zu rows=%zu groups=%zu, fallback to direct draws without camera culling",
            reason,hdJobs.size(),hdIndex.size(),hdGroups.size());
    };
    if (hdJobs.size()!=hdIndex.size()) return fallback("WorldGPU registration mismatch");
    if (!countsA || !commandsA || !countsB || !commandsB) return fallback("missing WorldGPU lists");
    allBindless=std::all_of(hdJobs.begin(),hdJobs.end(),[](const HDJob& j){return j.material!=~0u;});
    // Cascades and VSM index the original placement, not the camera stream.
    if (allBindless && !shadowRows.empty()) {
        for (const auto& j:hdJobs) shadowRows[j.batch.row].material=j.material;
        hdRows.Upload(shadowRows.data(),shadowRows.size()*sizeof(HDRow));
    }
    char option[2]{};
    hdStats=GetEnvironmentVariableA("XROS_HD_LOD_STATS",option,2)==1 && option[0]=='1';
    // Jobs always retain their full-detail offsets. A failed LOD setup can
    // therefore retry with the ordinary shader without rebuilding WorldGPU.
    auto createPack=[&](bool useLod) -> const char* {
        auto cs=g_ShaderManager->Load(useLod ? "instance_pack_lod.comp.spv" : "instance_pack.comp.spv");
        if(!cs) return "instance_pack shader";
        constexpr auto sb=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        hdSetLayout=useLod ? VK::MakeSetLayout({sb,sb,sb,sb,sb,sb,sb,sb},VK_SHADER_STAGE_COMPUTE_BIT,"InstanceGPU.PackLOD")
            : VK::MakeSetLayout({sb,sb,sb,sb,sb,sb},VK_SHADER_STAGE_COMPUTE_BIT,"InstanceGPU.Pack");
        if(!hdSetLayout) return "descriptor layout";
        hdLayout=VK::MakePipelineLayout({hdSetLayout},useLod?32:0);
        if(!hdLayout) return "pipeline layout";
        if (useLod) {
            auto shader=g_ShaderManager->Load("instance_lod.comp.spv");
            if (!shader) return "missing screen LOD shader";
            hdSelect=VK::CreateComputePipeline(shader,hdLayout,"InstanceGPU.LOD");
            if (!hdSelect) return "LOD pipeline";
            auto send=[](CVulkanBuffer& buf,const auto& src) {
                const auto n=src.size()*sizeof(src[0]);
                buf.Create(n,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,true);
                if (!buf.GetHandle()) return false;
                buf.Upload(src.data(),n);
                return true;
            };
            if (!send(hdStateBuffer,hdStates) || !send(hdBandBuffer,hdBands)) return "LOD data";
        }
        VkDescriptorPoolSize size{sb,16};
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets=2;pool.poolSizeCount=1;pool.pPoolSizes=&size;
        if(vkCreateDescriptorPool(VulkanHW.m_Device,&pool,nullptr,&hdPool)!=VK_SUCCESS) return "descriptor pool";
        const auto bytes=hdJobs.size()*sizeof(HDJob);
        hdJobBuffer.Create(bytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,true);
        if (!hdJobBuffer.GetHandle()) return "job buffer";
        hdJobBuffer.Upload(hdJobs.data(),bytes);
        for(u32 i=0;i<2;++i)
        {
            if(!VK::AllocSets(hdPool,hdSetLayout,1,&hdSets[i],"InstanceGPU.Pack")) return "descriptor allocation";
            hdVisible[i].Create(useLod ? hdVisibleCount*sizeof(HDRow) : hdRows.GetSize(),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,true);
            hdCommands[i].Create((perObject ? hdJobs.size() : useLod ? hdCommandCount : hdGroups.size())*sizeof(VkDrawIndexedIndirectCommand),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,true);
            if (!hdVisible[i].GetHandle() || !hdCommands[i].GetHandle()) return "visibility buffers";
            if(useLod) VK::DescriptorWriter(hdSets[i]).StorageBuffer(6,hdStateBuffer.GetHandle())
                .StorageBuffer(7,hdBandBuffer.GetHandle()).Flush();
            VK::DescriptorWriter(hdSets[i]).StorageBuffer(0,hdJobBuffer.GetHandle())
                .StorageBuffer(1,i?countsB:countsA).StorageBuffer(2,i?commandsB:commandsA)
                .StorageBuffer(3,hdRows.GetHandle()).StorageBuffer(4,hdVisible[i].GetHandle())
                .StorageBuffer(5,hdCommands[i].GetHandle()).Flush();
        }
        if (hdStats && useLod)
            for (const auto& band:hdBands)
                for (u32 lod=0;lod<band.count;++lod) hdCommandLevels.push_back(lod);
        if (hdStats) for (auto& slot:hdSamples) for (auto& buf:slot.buffer) {
            buf.Create(hdCommands[0].GetSize(),VK_BUFFER_USAGE_TRANSFER_DST_BIT,VMA_MEMORY_USAGE_GPU_TO_CPU);
            if (!buf.IsValid()) hdStats=false;
        }
        hdCompact=VK::CreateComputePipeline(cs,hdLayout,"InstanceGPU.Pack");
        if (!hdCompact) return "compute pipeline";
        return nullptr;
    };
    const bool useLod=!hdStates.empty() && !perObject;
    auto error=createPack(useLod);
    if (error && useLod) {
        Msg("! [HD LOD] %s failed, retrying instance_pack at full detail",error);
        ReleasePackResources();
        error=createPack(false);
    }
    if (error) {
        ReleasePackResources();
        return fallback(error);
    }
    if (hdSelect)
        Msg("[HD LOD] placements=%zu rows=%zu groups=%zu slots=%u visible=%u",
            hdStates.size(),hdSelection.size(),hdBands.size(),hdCommandCount,hdVisibleCount);
    Msg("[InstanceGPU HD] WorldGPU entries=%zu batches=%zu compact=%d",hdJobs.size(),hdGroups.size(),int(hdCompact!=VK_NULL_HANDLE));
}

u32 HiddenGroups() { return hiddenMask; }

// Called on the render thread, after the current slot fence, before culling.
// Source placement, lighting and mesh remain resident. The indirect prefixes
// are the free space for live rows. PackHD allocates from them afresh for
// every phase, so removing rows never moves or frees in-flight geometry.
void BeginFrame(VkCommandBuffer cmd)
{
    recordedEditorSlot=false;
    // Optional benchmark readback, only after this frame slot's fence.
    if (hdStats && hdCompact) {
        auto& slot=hdSamples[CommandManager.GetCurrentFrame()];
        unsigned tri=0,n[4]{};
        for (unsigned p=0;p<2;++p) if (slot.pending&(1u<<p)) {
            auto& buf=slot.buffer[p];
            auto* items=static_cast<const VkDrawIndexedIndirectCommand*>(buf.Map());
            if (!items) continue;
            vmaInvalidateAllocation(VulkanHW.m_Allocator,buf.GetAllocation(),0,VK_WHOLE_SIZE);
            for (size_t k=0;k<buf.GetSize()/sizeof(*items);++k) {
                n[hdCommandLevels.empty() ? 0 : hdCommandLevels[k]]+=items[k].instanceCount;
                tri+=items[k].instanceCount*(items[k].indexCount/3);
            }
            buf.Unmap();
        }
        if (slot.pending) Msg("[HD LOD stats] frame=%u tri=%u rows=%u,%u,%u,%u",slot.frame,tri,n[0],n[1],n[2],n[3]);
        slot.pending=0;
    }
    if(!shadowRows.empty()) WorldGPU::CurrentBindless();
    const u32 requested=streamMask & u32(ps_r_hd_hidden_groups);
    const u32 changed=requested^hiddenMask;
    if (!changed || !hdCompact || !WorldGPU::MetaBuffer()) return;
    const auto meta=WorldGPU::MetaBuffer();
    MemBarrier(cmd,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT);
    u32 added=0,removed=0;
    for(const auto& j:hdJobs) {
        const auto bit=streamBits[j.batch.row];
        if(!(changed&bit)) continue;
        const u32 n=(requested&bit) ? 0u : j.batch.count;
        if(n) ++added; else ++removed;
        // World culling, cascades and VSM read the same metadata. Sky
        // addresses, light data and shadow transform indices stay stable.
        const auto offset=VkDeviceSize(j.base+j.local)*sizeof(WorldGPU::GpuMeshMeta)+
            offsetof(WorldGPU::GpuMeshMeta,index_count);
        vkCmdUpdateBuffer(cmd,meta,offset,sizeof(n),&n);
    }
    MemBarrier(cmd,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    hiddenMask=requested;
    VSM::InvalidateCache();
    Msg("[InstanceGPU HD] active mask change hidden=%u add=%u remove=%u",requested,added,removed);
}

void PackHD(VkCommandBuffer cmd,u32 index)
{
    if(!hdCompact) return;
    MemBarrier(cmd,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT|VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
        VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_VERTEX_INPUT_BIT|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkCmdFillBuffer(cmd,hdCommands[index].GetHandle(),0,VK_WHOLE_SIZE,0);
    MemBarrier(cmd,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    if (hdSelect && hdLodFrame!=RV().frameIndex) {
        // Shared history: order previous A/B pack reads before this frame's
        // update (WAR), and make the previous selection visible (RAW).
        MemBarrier(cmd,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,
                   VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        hdLodFrame=RV().frameIndex;
        const auto eye=RV().vCameraPosition,dir=RV().vCameraDirection;
        const float density=ps_r_hd_detail==1 ? .55f : ps_r_hd_detail==3 ? 1.65f : 1.f;
        const float scale=density*float(VK::LodScreenHeight())/tanf(deg2rad(RV().fFOV)*.5f);
        const float camera[]={eye.x,eye.y,eye.z,0,dir.x,dir.y,dir.z,scale};
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,hdSelect);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,hdLayout,0,1,&hdSets[index],0,nullptr);
        vkCmdPushConstants(cmd,hdLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(camera),camera);
        vkCmdDispatch(cmd,(u32(hdStates.size())+63)/64,1,1);
        MemBarrier(cmd,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,hdCompact);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,hdLayout,0,1,&hdSets[index],0,nullptr);
    vkCmdDispatch(cmd,(u32(hdJobs.size())+63)/64,1,1);
    if (hdStats) {
        auto& slot=hdSamples[CommandManager.GetCurrentFrame()];
        MemBarrier(cmd,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferCopy copy{0,0,hdCommands[index].GetSize()};
        vkCmdCopyBuffer(cmd,hdCommands[index].GetHandle(),slot.buffer[index].GetHandle(),1,&copy);
        MemBarrier(cmd,VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT,VK_ACCESS_HOST_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT);
        slot.pending|=1u<<index;
        slot.frame=RV().frameIndex;
    }
    MemBarrier(cmd,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT|VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_VERTEX_INPUT_BIT|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
}

void ClearHD()
{
    ReleaseHDLists();
    hdIndex.clear();
    hdLevels.clear(); hdLevelIds.clear();
    hdStates.clear(); hdBands.clear(); hdSelection.clear();
    hdCommandCount=hdVisibleCount=0;
    // UploadHD returns early on an empty level. Its POM split offsets
    // belong to the old group array, just like the opaque batch count.
    shadowRows.clear(); opaqueBatches=0;
    hdPomBegin[0]=hdPomBegin[1]=0;
    streamBits.clear(); streamMask=0;
    hdVB.Destroy(); hdIB.Destroy();
    indicesHD.clear(); verticesHD.clear();
    hdGroups.clear();
    hdBuffers.clear();
    models.clear();
    skyWords.clear();
    hdSky.Destroy();
    hdRows.Destroy();
}

VkBuffer HDTransforms() {return hdRows.GetHandle();}
u32 HDRowIndex(const vkFVisual* fv)
{
    auto it=hdIndex.find(fv);
    return it==hdIndex.end() ? 0u : it->second.row;
}
bool HDGeometry(VkBuffer vb)
{
    return hdBuffers.count(vb)!=0;
}

void AddHD(vkFVisual* leaf, const HDDecor::Instance& inst, u32 index, const HDDecor::Part& prepared, WorldMaterial* mat, u32 surface)
{
    const auto& original=HDDecor::LevelScene().meshes[inst.meshIndex];
    ReadLevels(inst.meshIndex,original);
    const auto profile=hdLevels.find(inst.meshIndex);
    const auto* levels=profile!=hdLevels.end() && profile->second.pixels[0]>0.f ? &profile->second : nullptr;
    auto& mesh = models[{inst.meshIndex,index}];
    if (!mesh.count)
    {
        auto part = HDDecor::LevelScene().meshes[inst.meshIndex].parts[index];
        // Packed UVs have already been rebased by Prepare. Positions and
        // normals must remain in model space. VLIT reads UV at offset 28.
        for (size_t i=0; i<part.vertices.size(); ++i)
        {
            auto& vertex = part.vertices[i];
            memcpy(vertex.lightmap,prepared.vertices[i].lightmap,sizeof(vertex.lightmap));
            memcpy(vertex.uv,prepared.vertices[i].uv,sizeof(vertex.uv)); // VLIT shape masks
        }
        mesh.vertex=u32(verticesHD.size());
        mesh.first=u32(indicesHD.size());
        verticesHD.insert(verticesHD.end(),part.vertices.begin(),part.vertices.end());
        indicesHD.insert(indicesHD.end(),part.indices.begin(),part.indices.end());
        mesh.count=u32(part.indices.size());
        if (levels) for (u32 j=1;j<4;++j) {
            const auto& ids=levels->parts[index][j-1];
            mesh.bands.start[j]=u32(indicesHD.size());
            mesh.bands.size[j]=u32(ids.size());
            indicesHD.insert(indicesHD.end(),ids.begin(),ids.end());
        }
        HDDecor::Owner(inst.streamBit).raster+=part.vertices.size()*sizeof(HDDecor::Vertex)+
            (indicesHD.size()-mesh.first)*sizeof(uint16_t);
    }
    HDDecor::Owner(inst.streamBit).sky+=4+((prepared.vertices.size()+3)/4)*4;
    // Leaves carry world bounds but borrow a single local VB/IB per model part.
    // Not registered in the level pools, so CompactPools cannot move them.
    auto& draw=leaf->m_mesh;
    draw.bOwnsBuffers=false;
    draw.p_rm_Vertices=&hdVB;
    draw.p_rm_Indices=&hdIB;
    draw.vStride=sizeof(HDDecor::Vertex);
    draw.tcOffset=28;
    draw.iType=VK_INDEX_TYPE_UINT16;
    draw.vBase=mesh.vertex; draw.iBase=mesh.first;
    draw.vCount=u32(prepared.vertices.size());
    draw.iCount=mesh.count;
    draw.dwPrimitives=mesh.count/3;
    leaf->m_pWorldMaterial=mat;
    leaf->vis.box.invalidate();
    for (const auto& vertex:prepared.vertices)
        leaf->vis.box.modify(Fvector().set(vertex.position[0],vertex.position[1],vertex.position[2]));
    leaf->vis.box.getsphere(leaf->vis.sphere.P,leaf->vis.sphere.R);

    auto& src = mesh.groups[mat].emplace_back();
    src.leaf=leaf;
    src.streamingGroup=inst.streamBit;
    Fmatrix m, tilt;
    m.rotateY(deg2rad(inst.rotation[1]));
    m.mulB_43(tilt.rotateX(deg2rad(inst.rotation[0])));
    m.mulB_43(tilt.rotateZ(deg2rad(inst.rotation[2])));
    auto& row=src.row;
    row.i=m.i; row.j=m.j; row.k=m.k;
    row.c.set(inst.position[0],inst.position[1],inst.position[2]);
    if (levels) {
        auto& id=hdLevelIds[&inst];
        if (!id) {
            auto& st=hdStates.emplace_back();
            float sq=0;
            for (unsigned j=0;j<3;++j) {
                const float half=(original.high[j]-original.low[j])*.5f;
                sq+=half*half;
                st.sphere[j]=inst.position[j];
            }
            for (unsigned j=0;j<3;++j) {
                const float mid=(original.high[j]+original.low[j])*.5f;
                const auto axis=j==0 ? row.i : j==1 ? row.j : row.k;
                st.sphere[0]+=axis.x*mid; st.sphere[1]+=axis.y*mid; st.sphere[2]+=axis.z*mid;
            }
            st.sphere[3]=sqrtf(sq);
            memcpy(st.threshold,levels->pixels.data(),sizeof(st.threshold));
            id=u32(hdStates.size());
        }
        src.lod=id;
    }
    row.surface=surface;
    row.skyLo=u32(skyWords.size());
    skyWords.push_back(mesh.vertex); // base for pool-relative gl_VertexIndex
    const auto start=skyWords.size();
    skyWords.resize(start+(prepared.vertices.size()+3)/4,0);
    for (size_t i=0;i<prepared.vertices.size();++i)
        skyWords[start+i/4]|=(prepared.vertices[i].normal>>24)<<(8*(i%4));
}

void UploadHD()
{
    if (models.empty()) return;
    perObject=ps_r_hd_instances==2;
    hdLevels.clear(); hdLevelIds.clear();
    const auto upload=[](CVulkanBuffer& dst,auto& src,VkBufferUsageFlags usage){
        const size_t bytes=src.size()*sizeof(src[0]);
        dst.Create(bytes,usage|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,true);
        dst.Upload(src.data(),bytes);
        src.clear();
        src.shrink_to_fit();
    };
    upload(hdVB,verticesHD,VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    upload(hdIB,indicesHD,VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    hdBuffers[hdVB.GetHandle()]=true;
    const auto skySize=skyWords.size()*4;
    hdSky.Create(skySize,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT|
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,true);
    hdSky.Upload(skyWords.data(),skySize);
    const auto address=hdSky.GetDeviceAddress();
    std::vector<u32>().swap(skyWords);
    std::vector<HDRow> rows;
    size_t bytes=hdVB.GetSize()+hdIB.GetSize();
    // Split only color draws by POM. Depth and normals span both ranges.
    for (int cut=0;cut<2;++cut)
    for (int pom=0;pom<2;++pom)
    {
        if (pom) hdPomBegin[cut]=u32(hdGroups.size());
        for (auto& pair: models)
        {
            auto& mesh=pair.second;

            for (auto& batch: mesh.groups)
            {
                if ((batch.first->alphaRef>=0.f) != bool(cut)) continue;
                if (bool(pom) != (!batch.first->hdMaterial && batch.first->tessellated)) continue;
                if(!cut) ++opaqueBatches;
                Group group{};
                group.vb=hdVB.GetHandle();
                group.firstIndex=mesh.first;
                group.baseVertex=mesh.vertex;
                group.ib=hdIB.GetHandle();
                group.iType=VK_INDEX_TYPE_UINT16;
                group.stride=32;
                group.tcOffset=28;
                group.mat=batch.first;
                group.entryOffset=u32(rows.size());
                group.entryCount=u32(batch.second.size());
                group.indexCount=mesh.count;
                if (!hdStates.empty()) {
                    auto& band=hdBands.emplace_back(mesh.bands);
                    band.commandBase=hdCommandCount;
                    band.rowBase=hdVisibleCount;
                    band.capacity=group.entryCount;
                    while (band.count<4 && band.size[band.count]) ++band.count;
                    hdCommandCount+=band.count;
                    hdVisibleCount+=band.capacity*band.count;
                }
                for (const auto& src: batch.second)
                {
                    auto row=src.row;
                    hdSelection.push_back(src.lod);
                    streamBits.push_back(src.streamingGroup);
                    streamMask|=src.streamingGroup;
                    auto ptr=address+4ull*row.skyLo;
                    row.skyLo=u32(ptr); row.skyHi=u32(ptr>>32);
                    hdIndex[src.leaf]={u32(rows.size()),u32(hdGroups.size()),group.entryOffset,mesh.count};
                    rows.push_back(row);
                }
                hdGroups.push_back(group);
            }
        }
    }
    const auto size=rows.size()*sizeof(HDRow);
    hdRows.Create(size,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_VERTEX_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,true);
    hdRows.Upload(rows.data(),size);
    if (opaqueBatches<hdGroups.size()) shadowRows=rows;
    Msg("[InstanceGPU HD] models=%zu batches=%zu rows=%zu geometry=%zu sky=%zu records=%zu",
        models.size(),hdGroups.size(),rows.size(),bytes,skySize,size);
}

static void DrawRange(VkCommandBuffer cmd, const Fmatrix& vp, HDPass pass, u32 set, bool mv,
                      VkDescriptorSet env, bool prepass, VkDescriptorSet bindless, u32 firstGroup, u32 endGroup, bool cut)
{
    if (firstGroup==endGroup || (!hdCompact && pass==HDPass::Depth && set==1)) return;
    const bool color=pass==HDPass::Color;
    const bool depth=pass==HDPass::Depth;
    if (cut && !color) bindless=WorldGPU::CurrentBindless();
    const bool bl=(color || cut) && bindless && allBindless && hdCompact;
    const bool needsSet=color || cut;
    const bool multi=hdCompact && (!needsSet || bl);
    const u32 rangeBegin=hdGroups[firstGroup].entryOffset;
    const u32 rangeEnd=hdGroups[endGroup-1].entryOffset+hdGroups[endGroup-1].entryCount;
    const auto firstCommand=[](u32 group) {
        if (!hdSelect) return group;
        return group==hdBands.size() ? hdCommandCount : hdBands[group].commandBase;
    };
    const u32 commands=perObject && hdCompact ? rangeEnd-rangeBegin : firstCommand(endGroup)-firstCommand(firstGroup);
    const unsigned passBit=(color?4u:(depth?1u:2u))<<(cut?3u:0u);
    if (!(hdReported&passBit)) {
        Msg("[InstanceGPU HD] %s commands=%zu calls=%zu per phase bindless=%d pooled=1 cutout=%d",
            color?"color":(depth?"depth":"normal"),
            size_t(commands),multi ? size_t(1) : size_t(endGroup-firstGroup),int(bl),int(cut));
        hdReported|=passBit;
    }
    const auto layout=cut && !color ? (bl ? PipelineCache::GetNormalBindlessLayout() : PipelineCache::GetNormalATLayout()) :
        bl ? PipelineCache::GetLayoutBindless() : color ? PipelineCache::GetLayout() :
        depth ? PipelineCache::GetDepthLayout() : PipelineCache::GetNormalLayout();
    VkPipeline pipe;
    if (color)
    {
        PipelineCache::Key key{};
        key.vs=PipelineCache::HDVS();
        key.fs=PipelineCache::HDFS();
        key.bindless=bl; key.instanced=true; key.depthTest=true; key.noZWrite=prepass;
        key.specMask=firstGroup>=hdPomBegin[cut] ? PipelineCache::WS_POM : 0;
        key.stride=32; key.tcOffset=28;
        pipe=PipelineCache::Get(key);
    }
    else if(cut) pipe=PipelineCache::HDCutout(!depth,mv,bl);
    else pipe=depth ? PipelineCache::HDDepth(mv) : PipelineCache::HDNormal();
    if (!pipe || !layout) return;
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipe);
    if (color) vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,layout,1,1,&env,0,nullptr);
    else vkCmdPushConstants(cmd,layout,cut ? (VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT) :
                            VK_SHADER_STAGE_VERTEX_BIT,0,sizeof(vp),&vp);
    if(bl) vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,layout,0,1,&bindless,0,nullptr);
    for (u32 k=firstGroup;k<endGroup;++k)
    {
        const Group& group=hdGroups[k];
        if (!bl && needsSet) vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,layout,0,1,&group.mat->set,0,nullptr);
        if (color)
        {
            auto* mat=group.mat;

            struct Push { Fmatrix vp; float uv[2]; float alpha,detail,hemi; float pad[8]; u32 stream,material; };
            Push pc{vp,{1.f/1024,1.f/1024},mat->alphaRef,mat->detailScale,1.f,{},mat->streamID,mat->hdMaterial};

            static_assert(sizeof(pc)==124);
            vkCmdPushConstants(cmd,layout,PipelineCache::GetPushStages(),0,sizeof(pc),&pc);
        }
        vkCmdBindIndexBuffer(cmd,group.ib,0,group.iType);
        const auto first=perObject ? group.entryOffset : firstCommand(k);
        const auto offset=first*sizeof(VkDrawIndexedIndirectCommand);
        const auto count=multi ? commands : perObject ? group.entryCount : firstCommand(k+1)-first;
        for(u32 i=0;i<2;++i)
        {
            if(hdCompact ? (set!=2 && i!=set) : i!=0) continue;
            VkBuffer buffers[]={group.vb,hdCompact ? hdVisible[i].GetHandle() : hdRows.GetHandle()};
            VkDeviceSize offsets[]={0,0};
            vkCmdBindVertexBuffers(cmd,0,2,buffers,offsets);
            if(hdCompact)
                vkCmdDrawIndexedIndirect(cmd,hdCommands[i].GetHandle(),offset,count,sizeof(VkDrawIndexedIndirectCommand));
            else
                vkCmdDrawIndexed(cmd,group.indexCount,group.entryCount,group.firstIndex,group.baseVertex,group.entryOffset);
        }
        if (multi) break;
    }
}

void DrawHD(VkCommandBuffer cmd, const Fmatrix& vp, HDPass pass, u32 set, bool mv, VkDescriptorSet env, bool prepass, VkDescriptorSet bindless)
{
    if (hdGroups.empty()) return;
    for (int cut=0;cut<2;++cut) {
        const u32 first=cut ? opaqueBatches : 0;
        const u32 end=cut ? u32(hdGroups.size()) : opaqueBatches;
        const u32 split=pass==HDPass::Color ? hdPomBegin[cut] : end;
        DrawRange(cmd,vp,pass,set,mv,env,prepass,bindless,first,split,cut!=0);
        DrawRange(cmd,vp,pass,set,mv,env,prepass,bindless,split,end,cut!=0);
    }
}
