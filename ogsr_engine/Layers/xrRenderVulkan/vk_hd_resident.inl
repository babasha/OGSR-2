// Admission runs before resolving any mask or suppressing any level.decor row.
// Slots are charged to their first owner. A rejected owner commits no keys.
static u64 hdTextureAllowance;
static size_t FaceCount(const Mesh& m)
{
    size_t n=0;
    for(const auto& p:m.parts) n+=p.indices.size()/3;
    return n;
}
static size_t ProxyFromLevels(size_t id)
{
    const auto& src=levelScene.meshes.at(id);
    const size_t faces=FaceCount(src);
    if(faces<=300) return id;
    Levels chain;
    string_path file;
    if(FS.exist(file,fsgame::game_meshes,src.path.c_str(),".hdlod")) {
        Bytes raw,lod;
        IReader* f=FS.r_open(file);
        if(f) {
            if(f->length() && f->length()<=MaxMesh) {
                lod.resize(f->length());
                f->r(lod.data(),lod.size());
            }
            FS.r_close(f);
        }
        if(!lod.empty() && ReadLevelMesh(src.path.c_str(),raw) && ParseLevels(lod,raw,src,chain)) {
            // Use the most detailed certified band meeting the target. The
            // exporter's silhouette checks apply, screen thresholds do not.
            for(unsigned band=0;band<3;++band) {
                size_t tris=0;
                for(const auto& p:chain.parts) tris+=p[band].size()/3;
                if(!tris || tris*10>faces*3) continue;
                Mesh candidate=src;
                bool valid=true;
                for(size_t k=0;k<candidate.parts.size();++k) {
                    auto& part=candidate.parts[k];
                    part.indices=chain.parts[k][band];
                    Vec3 lo=src.high,hi=src.low;
                    for(auto idx:part.indices) for(int d=0;d<3;++d) {
                        const float x=part.vertices[idx].position[d];
                        lo[d]=_min(lo[d],x); hi[d]=_max(hi[d],x);
                    }
                    for(const auto& vert:part.vertices) for(int d=0;d<3;++d) {
                        const float eps=d==1 ? .002f : .01f;
                        if(vert.position[d]<lo[d]-eps || vert.position[d]>hi[d]+eps) valid=false;
                    }
                }
                if(!valid) continue;
                Msg("[HD proxy] %s %u -> %u band=%u",src.path.c_str(),u32(faces),u32(tris),band+1);
                levelScene.meshes.push_back(std::move(candidate));
                return levelScene.meshes.size()-1;
            }
        }
    }
    Msg("[HD proxy] %s full=%u (no valid <=30%% band preserving bounds)",src.path.c_str(),u32(faces));
    return id;
}

static void PlanResidency()
{
    const u64 budget=u64(ps_r_hd_budget_mb)*1000000;
    // Keep one tenth free at peak. All windows share a single HDR snapshot.
    const u64 limit=budget-budget/10;
    const auto size=SceneColor::Extent();
    const u64 snapshot=u64(size.width)*size.height*
        (SceneColor::Format()==VK_FORMAT_B10G11R11_UFLOAT_PACK32 ? 4 : 8);
    bool panes=false;
    u64 used=0, pinned=0;
    std::map<size_t,size_t> proxies;
    std::map<u32,std::vector<Instance*>> groups;
    for(auto& i:levelScene.instances) {
        if(i.mode==Placement::Disabled) continue;
        groups[i.streamBit].push_back(&i);
        if(i.mode!=Placement::Add || !i.rayTracing || !i.proxy.empty() ||
           (i.category!=Category::Furniture && i.category!=Category::Props)) continue;
        auto [it,first]=proxies.emplace(i.meshIndex,i.meshIndex);
        if(first) it->second=ProxyFromLevels(i.meshIndex);
        i.proxyIndex=it->second;
    }
    std::set<size_t> raster,ray;
    std::set<std::string> textures;
    // All local models currently build in one submission, across houses.
    // During compaction inputs have retired but both AS copies still exist.
    u64 localBuild=0, localCopy=0, peak=0, worldBytes=0, compactBytes=0;
    for(const auto& [bit,items]:groups) {
        auto vb=raster, rt=ray;
        bool glass=panes;
        auto keys=textures;
        u64 geometry=0,world=0,compact=0,table=0,build=0,copy=0;
        auto texture=[&](const Instance& instance, std::string name, u32 tag) {
            if(name.empty()) return;
            const auto original=name;
            for(auto& c:name) c=c=='\\' ? '/' : char(std::tolower((unsigned char)c));
            keys.insert(name);
            auto row=WorldMaterialCache::ResolveHD(instance.material,name,tag,instance.id);
            auto stem=WorldMaterialCache::HDMapStem(row);
            if(!stem.empty()) for(auto suffix:{"_n","_orm","_h"}) keys.insert(stem+suffix);
            else {
                auto bump=WorldMaterialCache::HDLegacyBump(original);
                if(!bump.empty()) keys.insert(bump);
            }
        };
        for(auto* item:items) {
            const auto& i=*item;
            if(!i.mask.empty() && i.meshIndex==size_t(-1)) {
                // Embedded patches have no scene mesh. Count the retained
                // donor too, before touching its visibility or collision mask.
                string_path path;
                if(FS.exist(path,fsgame::level,i.mask.c_str(),".hdmask")) {
                    IReader* reader=FS.r_open(path);
                    Bytes data;
                    if(reader) {
                        if(reader->length() && reader->length()<=MaxMesh) {
                            data.resize(reader->length());
                            reader->r(data.data(),data.size());
                        }
                        FS.r_close(reader);
                    }
                    std::vector<Mask::Cut> cuts;
                    if(!data.empty() && Mask::Decode(data,false,cuts)) for(const auto& cut:cuts) {
                        geometry+=(cut.vertices+cut.centers.size())*sizeof(Vertex)+cut.triangles*6ull;
                        u64 n=cut.triangles+2*cut.centers.size();
                        for(const auto& batch:cut.batches) {
                            geometry+=batch.mesh.vertices.size()*sizeof(Vertex)+batch.mesh.indices.size()*2;
                            n+=batch.mesh.indices.size()/3;
                            texture(i,batch.texture,0);
                        }
                        world+=n*160; table+=n*104;
                    }
                }
                continue;
            }
            const bool object=i.mode==Placement::Add && (i.category==Category::Furniture || i.category==Category::Props);
            if(i.meshIndex>=levelScene.meshes.size()) continue;
            const auto& mesh=levelScene.meshes[i.meshIndex];
            const bool first=!object || ps_r_hd_instances==0 || vb.insert(i.meshIndex).second;
            for(const auto& p:mesh.parts) {
                if(first) geometry+=p.vertices.size()*sizeof(Vertex)+p.indices.size()*2ull*(object && ps_r_hd_screen_lod ? 4:1);
                geometry+=p.vertices.size()+1024;
                glass |= p.shader=="models\\hd_glass";
                texture(i,p.texture,p.surface.id);
            }
            if(!i.rayTracing) continue;
            if(object) {
                const auto model=i.proxyIndex;
                if(rt.insert(model).second) {
                    auto n=FaceCount(levelScene.meshes.at(model));
                    // Budget 32 B/tri for the compact object (pilot ~17 B)
                    // plus small-AS overhead. Only the excess is transient.
                    compact+=n*32+4096;
                    build+=n*(80+36+24-32)+8192;
                    copy+=n*80+4096;
                    table+=n*32;
                }
                table+=mesh.parts.size()*80+64;
            } else if(i.category!=Category::Clutter) {
                const u64 n=FaceCount(mesh);
                world+=n*2*80; table+=n*2*52;
            }
        }
        // World-space inserts use two rolling *uncompacted* RTWorld
        // slots, not LocalAS. Never apply the local compression ratio there.
        const u64 tail=(keys.size()-textures.size())*131072ull;
        const u64 nextPeak=_max(localBuild+build,localCopy+copy);
        const u64 blas=world+compact;
        const u64 charge=(glass&&!panes?snapshot:0)+geometry+blas+table+tail+(nextPeak-peak);
        if(used+charge>limit) {
            for(auto* item:items) item->mode=Placement::Disabled;
            Msg("! [HD budget] group=%08x items=%u needs=%llu left=%llu retaining original",bit,u32(items.size()),
                (unsigned long long)charge,(unsigned long long)(limit-used));
            continue;
        }
        panes=glass; used+=charge; pinned+=tail;
        textures.swap(keys);
        worldBytes+=world; compactBytes+=compact;
        localBuild+=build; localCopy+=copy; peak=nextPeak;
        raster.swap(vb); ray.swap(rt);
        Msg("[HD budget] group=%08x items=%u raster_reserve=%llu blas_reserve=%llu table=%llu mip_reserve=%llu",
            bit,u32(items.size()),(unsigned long long)geometry,(unsigned long long)blas,(unsigned long long)table,(unsigned long long)tail);
    }
    if(panes) Msg("[HD budget] shared glass=%llu headroom=%llu",(unsigned long long)snapshot,(unsigned long long)(budget-limit));
    hdTextureAllowance=limit-used+pinned;
    if(!groups.empty()) Msg("[HD budget] unique_maps=%u world_slots=%llu compact=%llu transient_peak=%llu",
        u32(textures.size()),(unsigned long long)worldBytes,(unsigned long long)compactBytes,(unsigned long long)peak);
    Msg("[HD budget] limit=%llu reserved=%llu free=%llu",(unsigned long long)limit,(unsigned long long)used,
        (unsigned long long)(limit-used));
}
