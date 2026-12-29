// Static, world-space HD panes. The old glass list remains intact on failure.
// Draw a near pane over the resolved result of any farther panes. Only the
// nearest overlapping bounds may dispatch rays. No late particle distortion.
namespace HDPane {
static ReflectionPass rt;
static std::atomic<bool> building{false}; // a worker owns rt's pipe and failed flag
static VkDescriptorSetLayout desc{};
static VkDescriptorPool pool{};
static VkDescriptorSet sets[ReflectionPass::count]{};
static VkPipelineLayout base{};
static VkPipeline pipe{};
static VkImage snapshot{};
static VkImageView view{};
static VmaAllocation alloc{};
static VkExtent2D extent{};
static VkSampler sampler{};
static bool first;
struct Push { Fmatrix vp; float strength,opacity,reflection,trace; };
constexpr VkShaderStageFlags stages=VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT;

void releaseImage()
{
    if(view) vkDestroyImageView(VulkanHW.m_Device,view,nullptr);
    if(snapshot) VK::Vram::DestroyImage(VulkanHW.m_Allocator,snapshot,alloc);
    view={}; snapshot={}; alloc={};
}
void destroy()
{
    if(building.load())PipelineCache::StopBuilds();
    releaseImage();
    rt.Destroy();
    auto dev=VulkanHW.m_Device;
    if(pipe) vkDestroyPipeline(dev,pipe,nullptr);
    if(base) vkDestroyPipelineLayout(dev,base,nullptr);
    if(pool) vkDestroyDescriptorPool(dev,pool,nullptr);
    if(desc) vkDestroyDescriptorSetLayout(dev,desc,nullptr);
    if(sampler) vkDestroySampler(dev,sampler,nullptr);
    pipe={};base={};pool={};desc={};sampler={};
}
VkPipeline make(VkPipelineLayout layout,VkShaderModule frag)
{
    auto vert=g_ShaderManager->Load("hd_pane.vert.spv");
    if(!vert||!frag) return {};
    return GfxPipelineBuilder(layout).Vert(vert).Frag(frag)
        .Binding(0,32).Attr(0,0,VK_FORMAT_R32G32B32_SFLOAT,0)
        .Attr(1,0,VK_FORMAT_R16G16_SSCALED,28)
        .Attr(2,0,VK_FORMAT_R8G8B8A8_UNORM,12)
        .Depth(false,false).Color(SceneColor::Format()).Build("HD Pane");
}
bool prepare(VkExtent2D size)
{
    if(!base){
        const auto tex=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        if(!MakeDescriptorSets({tex,tex},ReflectionPass::count,desc,pool,sets,VK_SHADER_STAGE_FRAGMENT_BIT,"HDPane"))return false;
        VkDescriptorSetLayout layouts[]={desc,EnvLight::GetSetLayout()};
        rt.push={stages,0,sizeof(Push)};
        VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        ci.setLayoutCount=2;ci.pSetLayouts=layouts;ci.pushConstantRangeCount=1;ci.pPushConstantRanges=&rt.push;
        if(vkCreatePipelineLayout(VulkanHW.m_Device,&ci,nullptr,&base)!=VK_SUCCESS)return false;
        pipe=make(base,g_ShaderManager->Load("hd_pane.frag.spv"));
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter=si.minFilter=VK_FILTER_LINEAR;
        si.addressModeU=si.addressModeV=si.addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if(vkCreateSampler(VulkanHW.m_Device,&si,nullptr,&sampler)!=VK_SUCCESS)return false;
    }
    if(!pipe||!sampler)return false;
    if(view&&size.width==extent.width&&size.height==extent.height)return true;
    releaseImage(); extent=size; first=true;
    if(!CreateImage2D(SceneColor::Format(),size,VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_SAMPLED_BIT,snapshot,alloc,"HDGlassCopy"))return false;
    view=CreateImageView(snapshot,SceneColor::Format());
    return view!=VK_NULL_HANDLE;
}
struct Pane { vkFVisual* vis; float distance; VkRect2D box; u32 layer=0; bool nearest=true; };
VkRect2D bounds(const Fbox& b,const FrameContext& ctx)
{
    int w=int(ctx.extent.width), h=int(ctx.extent.height);
    int x0=w,x1=0,y0=h,y1=0;
    for(int j=0;j<8;j++){
        Fvector p; p.set(j&1?b.max.x:b.min.x,j&2?b.max.y:b.min.y,j&4?b.max.z:b.min.z);
        Fvector4 q; ctx.viewProj->transform(q,p);
        if(q.w<=.01f)return {{0,0},ctx.extent};
        // Fmatrix::transform(Fvector4&, const Fvector&) returns NDC
        // and preserves clip w separately. Dividing again leaves stale
        // texels at the edges of the snapshot, especially on distant panes.
        int x=int(w*(.5f+.5f*q.x)),y=int(h*(.5f-.5f*q.y));
        x0=std::min(x0,x-18);x1=std::max(x1,x+18);
        y0=std::min(y0,y-18);y1=std::max(y1,y+18);
    }
    x0=std::max(x0,0);y0=std::max(y0,0);
    return {{x0,y0},{u32(std::max(0,std::min(x1,w)-x0)),u32(std::max(0,std::min(y1,h)-y0))}};
}
bool overlaps(VkRect2D a,VkRect2D b)
{
    return a.offset.x<b.offset.x+int(b.extent.width)&&b.offset.x<a.offset.x+int(a.extent.width)&&
           a.offset.y<b.offset.y+int(b.extent.height)&&b.offset.y<a.offset.y+int(a.extent.height);
}
void copy(FrameContext& ctx,const xr_vector<VkImageCopy>& regions)
{
    auto cmd=ctx.cmd;
    g_FrameGraph.Color().Require(cmd,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,VK_PIPELINE_STAGE_2_TRANSFER_BIT,VK_ACCESS_2_TRANSFER_READ_BIT);
    ImageBarrier(cmd,snapshot,first?VK_IMAGE_LAYOUT_UNDEFINED:VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    first=false;
    vkCmdCopyImage(cmd,ctx.colorImage,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,snapshot,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,u32(regions.size()),regions.data());
    ImageBarrier(cmd,snapshot,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    g_FrameGraph.Color().Require(cmd,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT|VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
}
} // HDPane

namespace GlassBackdrop {
static VkImage color{}, depth{};
static VmaAllocation colorAlloc{}, depthAlloc{};
static VkImageView colorView{}, depthView{};
static VkSampler linear{}, point{};
static VkExtent2D size{};
static u32 generation = 0;

static VkImageAspectFlags depthAspect(VkFormat f)
{
    return VK_IMAGE_ASPECT_DEPTH_BIT |
        (f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
}
static void release()
{
    if (colorView) vkDestroyImageView(VulkanHW.m_Device, colorView, nullptr);
    if (depthView) vkDestroyImageView(VulkanHW.m_Device, depthView, nullptr);
    if (color) VK::Vram::DestroyImage(VulkanHW.m_Allocator, color, colorAlloc);
    if (depth) VK::Vram::DestroyImage(VulkanHW.m_Allocator, depth, depthAlloc);
    colorView = depthView = {}; color = depth = {}; colorAlloc = depthAlloc = {}; size = {};
}
void Destroy()
{
    release();
    if (linear) vkDestroySampler(VulkanHW.m_Device, linear, nullptr);
    if (point) vkDestroySampler(VulkanHW.m_Device, point, nullptr);
    linear = point = {};
}
u32 Generation() { return generation; }
void Prepare(VkCommandBuffer cmd)
{
    const VkExtent2D want = Swapchain.m_DepthExtent;
    if (cmd == VK_NULL_HANDLE || !want.width || !want.height) return;
    if (colorView && want.width == size.width && want.height == size.height) return;
    if (colorView && VK_DeviceWaitIdleLocked() != VK_SUCCESS) return;   // render size changed
    release();
    if (!linear) {
        VkSamplerCreateInfo si{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkCreateSampler(VulkanHW.m_Device, &si, nullptr, &linear) != VK_SUCCESS) return;
        si.magFilter = si.minFilter = VK_FILTER_NEAREST;
        if (vkCreateSampler(VulkanHW.m_Device, &si, nullptr, &point) != VK_SUCCESS) return;
    }
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkFormat depthFormat = Swapchain.GetDepthFormat();
    if (!CreateImage2D(SceneColor::Format(), want, usage, color, colorAlloc, "GlassScene") ||
        !CreateImage2D(depthFormat, want, usage, depth, depthAlloc, "GlassDepth")) { release(); return; }
    colorView = CreateImageView(color, SceneColor::Format());
    depthView = CreateImageView(depth, depthFormat, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT);
    if (!colorView || !depthView) { release(); return; }
    size = want;
    ++generation;
    // Empty until the first capture, but already in the layout the set declares.
    ImageBarrier(cmd, color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    ImageBarrier(cmd, depth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, depthAspect(depthFormat));
    const VkClearColorValue black{};
    const VkClearDepthStencilValue farZ{ 1.f, 0 };
    const VkImageSubresourceRange colorRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    const VkImageSubresourceRange depthRange{ depthAspect(depthFormat), 0, 1, 0, 1 };
    vkCmdClearColorImage(cmd, color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &colorRange);
    vkCmdClearDepthStencilImage(cmd, depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &farZ, 1, &depthRange);
    ImageBarrier(cmd, color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    ImageBarrier(cmd, depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, depthAspect(depthFormat));
}
bool Views(VkImageView& scene, VkImageView& sceneDepth, VkSampler& sceneSampler, VkSampler& depthSampler)
{
    if (!colorView || !depthView) return false;
    scene = colorView; sceneDepth = depthView; sceneSampler = linear; depthSampler = point;
    return true;
}
void Capture(FrameContext& ctx, const VkRect2D* part)
{
    if (!colorView || !ctx.colorImage || ctx.extent.width != size.width || ctx.extent.height != size.height) return;
    auto cmd = ctx.cmd;
    const VkImageAspectFlags aspect = depthAspect(Swapchain.GetDepthFormat());
    g_FrameGraph.Color().Require(cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    g_FrameGraph.Depth().Require(cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    ImageBarrier(cmd, color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    ImageBarrier(cmd, depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, aspect);
    VkImageCopy c{};
    c.srcSubresource = c.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    const VkRect2D r = part ? *part : VkRect2D{ { 0, 0 }, size };
    c.srcOffset = c.dstOffset = { r.offset.x, r.offset.y, 0 };
    c.extent = { r.extent.width, r.extent.height, 1 };
    vkCmdCopyImage(cmd, ctx.colorImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    c.srcSubresource.aspectMask = c.dstSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    vkCmdCopyImage(cmd, Swapchain.m_DepthImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    ImageBarrier(cmd, color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    ImageBarrier(cmd, depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, aspect);
    g_FrameGraph.Color().Require(cmd, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
    SceneDepthToAttachment(cmd);
}
} // namespace GlassBackdrop

void DrawHDPanes(FrameContext& ctx)
{
    using namespace HDPane;
    if(!ps_r_hd_glass||!ctx.viewProj||!EnvLight::GetCurrentSet())return;
    auto& list=g_RenderQueue.MutableGlassItems();
    auto eligible=[](const DrawItem& it){
        auto* m=it.vis?it.vis->m_pWorldMaterial:nullptr;
        return m&&m->isGlass&&m->hdStatic&&it.vis->Type==MT_NORMAL;
    };
    xr_vector<Pane> panes;
    for(auto& it:list)if(eligible(it)){
        auto* fv=static_cast<vkFVisual*>(it.vis);
        auto& mesh=fv->m_mesh;
        if(!mesh.p_rm_Vertices||!mesh.p_rm_Indices||mesh.vStride!=32||mesh.tcOffset!=28)return;
        if(std::any_of(panes.begin(),panes.end(),[&](const Pane& a){return a.vis==fv;}))continue;
        auto box=bounds(fv->vis.box,ctx);
        if(box.extent.width&&box.extent.height)panes.push_back({fv,RV().vCameraPosition.distance_to_sqr(fv->vis.sphere.P),box});
    }
    if(panes.empty())return;
    static bool warned=false;
    if(!prepare(ctx.extent)){
        if(!warned)Msg("! [HD glass] resource failure, using legacy blend");
        warned=true;destroy();return;
    }
    list.erase(std::remove_if(list.begin(),list.end(),eligible),list.end());
    std::sort(panes.begin(),panes.end(),[](auto& a,auto& b){return a.distance>b.distance;});
    auto cmd=ctx.cmd;
    const int zone=Prof::ZoneBegin(cmd,"World/HDGlass");
    SceneDepthToSampled(cmd);
    const auto set=sets[CommandManager.GetCurrentFrame()%ReflectionPass::count];
    DescriptorWriter(set).ImageSampler(0,Swapchain.m_DepthView,ShadowMap::GetSampler()).ImageSampler(1,view,sampler).Flush();
    // The screen-space pane draws until the tracing one is built.
    bool rays=ps_r_hd_glass==2&&ps_r_hd_glass_reflect&&!building.load()&&rt.Prepare(cmd,desc,EnvLight::GetSetLayout(),"hd_pane_rt.frag.spv","hd_pane_rt.frag.spv");
    if(rays&&!rt.pipes[0]){
        PipelineCache::RequestBuild(building,[]{
            rt.pipes[0]=make(rt.layout,rt.fs);
            rt.failed=!rt.pipes[0];
        });
        rays=!building.load()&&!rt.failed;
    }
    static int last=-1;
    if(last!=int(rays)){
        Msg("[HD glass] panes=%u rt=%d refraction=%.3f opacity=%.3f reflect=%d",u32(panes.size()),int(rays),ps_r_glass_refr,ps_r_glass_opacity,ps_r_hd_glass_reflect);
        last=int(rays);
    }
    const VkDescriptorSet binds[]={set,EnvLight::GetCurrentSet()};
    auto layout=rays?rt.layout:base;
    // Assign disjoint padded footprints to the same snapshot. Preserve
    // painter order for every overlapping pair, including transitive chains.
    u32 layers=1;
    for(size_t i=0;i<panes.size();++i){
        auto& pane=panes[i];
        for(size_t j=0;j<i;++j)if(overlaps(pane.box,panes[j].box)){
            pane.layer=std::max(pane.layer,panes[j].layer+1u);
            panes[j].nearest=false;
        }
        layers=std::max(layers,pane.layer+1u);
    }
    static u32 lastCount=0,lastLayers=0;
    static const bool audit=GetEnvironmentVariableA("XROS_HD_MAPS",nullptr,0)>1;
    if(audit&&(lastCount!=panes.size()||lastLayers!=layers)){
        lastCount=u32(panes.size()); lastLayers=layers;
        Msg("[HD panes] count=%u snapshots=%u",lastCount,layers);
    }
    xr_vector<VkImageCopy> regions;
    regions.reserve(panes.size());
    for(u32 layer=0;layer<layers;++layer){
        regions.clear();
        const bool full=!layer&&!rays&&ps_r_hd_glass_reflect;
        for(const auto& pane:panes)if(pane.layer==layer){
            const auto box=full?VkRect2D{{0,0},ctx.extent}:pane.box;
            VkImageCopy c{};
            c.srcSubresource=c.dstSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
            c.srcOffset=c.dstOffset={box.offset.x,box.offset.y,0};
            c.extent={box.extent.width,box.extent.height,1};
            regions.push_back(c);
            if(full)break; // screen reflection can leave a pane's footprint
        }
        HDPane::copy(ctx,regions);
        RenderingBuilder(ctx.extent).Color(ctx.colorView).BeginFlipped(cmd);
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,rays?rt.pipes[0]:HDPane::pipe);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,layout,0,2,binds,0,nullptr);
        for(const auto& pane:panes)if(pane.layer==layer){
            auto& mesh=pane.vis->m_mesh;
            Push pc{*ctx.viewProj,ps_r_glass_refr,ps_r_glass_opacity,float(ps_r_hd_glass_reflect),pane.nearest?1.f:0.f};
            vkCmdPushConstants(cmd,layout,stages,0,sizeof(pc),&pc);
            VkDeviceSize offset=0;
            auto vb=mesh.p_rm_Vertices->GetHandle();
            vkCmdBindVertexBuffers(cmd,0,1,&vb,&offset);
            vkCmdBindIndexBuffer(cmd,mesh.p_rm_Indices->GetHandle(),0,mesh.iType);
            vkCmdDrawIndexed(cmd,mesh.iCount,1,mesh.iBase,s32(mesh.vBase),0);
        }
        vkCmdEndRendering(cmd);
    }
    // Legacy and skinned glass in the same registered pass still depth-test.
    SceneDepthToAttachment(cmd);
    Prof::ZoneEnd(cmd,zone);
}