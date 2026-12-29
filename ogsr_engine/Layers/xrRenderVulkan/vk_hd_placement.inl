// Temporary CPU mirrors are populated only for levels requesting a donor.
static double mirrorMs = 0;
static std::vector<RTPlacement> placements;
const std::vector<RTPlacement> &Placements()
{
    return placements;
}
bool streetActive = false;
static bool needDonors = false, needVertexLit = false;
static std::map<CVulkanBuffer *, Bytes> mirrors;
static std::vector<const Instance *> installed;
static u32 stamp = 0;
static std::vector<Mask::Region> regions;
const std::vector<Mask::Region>& Mask::Regions() { return regions; }
u32 GeometryStamp()
{
    return stamp;
}
static void Reset()
{
    InstanceGPU::ClearHD();
    mirrors.clear();
    installed.clear();
    regions.clear();
    placements.clear();
    streetActive = false;
    needDonors = needVertexLit = false;
    mirrorMs = 0;
    stamp = 0;
}
static bool Duplicate(const char *mesh, const Fvector &p, float pitch, float yaw, float roll)
{
    for (auto i : installed)
    {
        const auto &name = i->legacyMesh.empty() ? levelScene.meshes[i->meshIndex].path : i->legacyMesh;
        if (!_stricmp(name.c_str(), mesh) && std::abs(i->position[0] - p.x) < .001f &&
            std::abs(i->position[1] - p.y) < .001f && std::abs(i->position[2] - p.z) < .001f &&
            i->rotation == Vec3{pitch, yaw, roll})
            return true;
    }
    return false;
}
template <class T> static bool Slice(CVulkanBuffer *b, u32 first, u32 count, std::vector<T> &out)
{
    auto it = mirrors.find(b);
    if (it == mirrors.end() || !count || size_t(first) + count > it->second.size() / sizeof(T))
        return false;
    out.resize(count);
    memcpy(out.data(), it->second.data() + size_t(first) * sizeof(T), size_t(count) * sizeof(T));
    return true;
}

static void Publish(CRender &renderer, vkFVisual &leaf, const Part &part, WorldMaterial *material, bool lightmapped)
{
    Owner(0).raster+=part.vertices.size()*sizeof(Vertex)+part.indices.size()*sizeof(uint16_t);
    WorldMaterialCache::AccountHD(material,0);
    auto &mesh = leaf.m_mesh;
    const auto flags =
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    auto upload = [&](const auto &data, VkBufferUsageFlags usage) {
        auto *b = xr_new<CVulkanBuffer>();
        const auto bytes = data.size() * sizeof(data[0]);
        b->Create(bytes, flags | usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
        b->Upload(data.data(), bytes);
        stamp = crc32(data.data(), u32(bytes)) ^ (stamp * 16777619u);
        return b;
    };
    // nVB/nIB own these allocations through CompactPools and level_Unload.
    mesh.bOwnsBuffers = false;
    mesh.p_rm_Vertices = upload(part.vertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    mesh.p_rm_Indices = upload(part.indices, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    if (reliefMeshEnabled && material && lightmapped && material->hdMaterial)
        WorldMaterialCache::RegisterReliefMesh(material->hdMaterial,part.vertices.data(),part.indices.data(),u32(part.indices.size()));
    mesh.vStride = sizeof(Vertex);
    mesh.tcOffset = lightmapped ? 24 : 28;
    mesh.iType = VK_INDEX_TYPE_UINT16;
    mesh.vBase = mesh.iBase = 0;
    mesh.vCount = u32(part.vertices.size());
    mesh.iCount = u32(part.indices.size());
    mesh.dwPrimitives = mesh.iCount / 3;
    if (auto* pg = dynamic_cast<vkFProgressive*>(&leaf))
    {
        // The slide windows index the old mesh. The new one has a single level.
        pg->sw_count = 1;
        pg->sw_offsets[0] = 0;
        pg->sw_counts[0] = mesh.iCount;
        pg->last_lod = 0;
    }
    g_BufferPool->RegisterVertexBuffer(u32(renderer.nVB.size()), mesh.p_rm_Vertices, mesh.vStride, mesh.tcOffset);
    g_BufferPool->RegisterIndexBuffer(u32(renderer.nIB.size()), mesh.p_rm_Indices, mesh.iType);
    renderer.nVB.push_back(mesh.p_rm_Vertices);
    renderer.nVB_Strides.push_back(mesh.vStride);
    renderer.nIB.push_back(mesh.p_rm_Indices);
    leaf.m_pWorldMaterial = material;
    leaf.vis.box.invalidate();
    for (const auto &v : part.vertices)
        leaf.vis.box.modify(Fvector().set(v.position[0], v.position[1], v.position[2]));
    leaf.vis.box.getsphere(leaf.vis.sphere.P, leaf.vis.sphere.R);
}

// Visual-only terrain replacement before pool compaction, cluster and RT builds.
// Commit all matching leaves together. Neither CFORM nor level.geom is written.
static void InstallStreet(CRender& r)
{
    string_path name;
    if (!FS.exist(name, fsgame::level, "level.street.mesh")) return;
    IReader* file=FS.r_open(name);
    if (!file) return;
    Bytes bytes;
    if (file->length()<=MaxMesh) {
        bytes.resize(file->length());
        if (!bytes.empty()) file->r(bytes.data(),bytes.size());
    }
    FS.r_close(file);
    struct Change { vkFVisual* leaf; Part part; };
    std::vector<Change> pending;
    size_t offset=0;
    auto read=[&](void* dst,size_t size) {
        if (size>bytes.size()-offset) return false;
        memcpy(dst,bytes.data()+offset,size);
        offset+=size;
        return true;
    };
    auto validate=[&]() {
        u32 header[2];
        if (!read(header,sizeof(header)) || header[0]!=0x31525453 || !header[1] || header[1]>128) return false;
        for (u32 i=0;i<header[1];++i) {
            u32 id,nv,ni;
            u64 expected;
            if (!read(&id,4)||!read(&expected,8)||!read(&nv,4)||!read(&ni,4)||
                id>=r.Visuals.size()||!nv||nv>65535||!ni||ni>393216||ni%3) return false;
            auto* leaf=dynamic_cast<vkFVisual*>(r.Visuals[id]);
            if (!leaf||leaf->Type!=MT_NORMAL||!leaf->m_pWorldMaterial||!leaf->m_pWorldMaterial->isTerrain) return false;
            for (auto& p:pending) if (p.leaf==leaf) return false;
            auto& m=leaf->m_mesh;
            Part mesh;
            if (m.vStride!=32 || m.iType!=VK_INDEX_TYPE_UINT16 || m.m_fast || m.bOwnsBuffers ||
                !Slice(m.p_rm_Vertices,m.vBase,m.vCount,mesh.vertices) ||
                !Slice(m.p_rm_Indices,m.iBase,m.iCount,mesh.indices)) return false;
            u64 hash=14695981039346656037ull;
            auto feed=[&](const auto& data) {
                auto* ptr=reinterpret_cast<const u8*>(data.data());
                for(size_t j=0;j<data.size()*sizeof(data[0]);++j)
                    hash=(hash^ptr[j])*1099511628211ull;
            };
            feed(mesh.vertices); feed(mesh.indices);
            if (expected!=hash) return false;
            mesh.vertices.resize(nv); mesh.indices.resize(ni);
            if (!read(mesh.vertices.data(),32ull*nv)||!read(mesh.indices.data(),2ull*ni)) return false;
            for (auto k:mesh.indices) if(k>=nv) return false;
            for(auto& vert:mesh.vertices) for(float f:vert.position) if (!std::isfinite(f)) return false;
            pending.push_back({leaf,std::move(mesh)});
        }
        return offset==bytes.size();
    };
    if (!validate()) { Msg("! [Street] incompatible terrain patch, retaining original ground"); return; }
    for(auto& p:pending) {
        Publish(r,*p.leaf,p.part,p.leaf->m_pWorldMaterial,true);
        Msg("[Street] published terrain %u vertices %u tris",u32(p.part.vertices.size()),u32(p.part.indices.size()/3));
    }
    streetActive=true;
}

struct Segment
{
    vkFVisual* leaf = nullptr;
    Mask::Cut cut;
    Part source, rebuilt;
    std::vector<WorldMaterial*> materials;
    WorldMaterial* material = nullptr;
};
struct Plan
{
    const Instance *instance;
    vkFVisual *leaf = nullptr;
    Part donor;
    bool conflict = false;
    std::vector<Segment> segments;
    Mesh prepared;
    bool ready = false;
};

// A stable metres-per-UV measure over the whole chart. Taking a ratio
// of integrated areas avoids per-triangle phase jumps on curved cloth.
static u32 Density(const Part& mesh)
{
    double area = 0., uvArea = 0.;
    for (size_t i=0; i+2<mesh.indices.size(); i+=3)
    {
        const auto& a = mesh.vertices[mesh.indices[i]];
        const auto& b = mesh.vertices[mesh.indices[i+1]];
        const auto& c = mesh.vertices[mesh.indices[i+2]];
        double sum = 0.;
        for (int k=0;k<3;++k)
        {
            const int l=(k+1)%3;
            double v=(b.position[k]-a.position[k])*(c.position[l]-a.position[l])-
                     (c.position[k]-a.position[k])*(b.position[l]-a.position[l]);
            sum += v*v;
        }
        area += std::sqrt(sum);
        uvArea += std::abs(double(b.uv[0]-a.uv[0])*(c.uv[1]-a.uv[1])-
                           double(b.uv[1]-a.uv[1])*(c.uv[0]-a.uv[0])) / (1024.*1024.);
    }
    double metres = area>0 && uvArea>0 ? std::sqrt(area/uvArea) : 1.;
    return u32(std::clamp(std::lround(64.+8.*std::log2(metres)),1L,127L))<<24;
}

static bool ResolveMask(CRender &r, Plan &plan)
{
    const auto& i = *plan.instance;
    const bool external = i.meshIndex != size_t(-1);
    string_path file;
    if (!FS.exist(file, fsgame::level, i.mask.c_str(), ".hdmask")) return false;
    IReader* reader = FS.r_open(file);
    if (!reader) return false;
    Bytes data;
    if (reader->length() && reader->length() <= MaxMesh)
    {
        data.resize(reader->length());
        reader->r(data.data(), data.size());
    }
    FS.r_close(reader);
    std::vector<Mask::Cut> cuts;
    if (!Mask::Decode(data,external,cuts)) return false;
    for (auto& cut : cuts)
    {
        Segment seg;
        for (auto *visual : r.Visuals)
        {
            auto *leaf = dynamic_cast<vkFVisual *>(visual);
            if (!leaf || leaf->Type != MT_NORMAL || leaf->shader_id >= r.Shaders.size()) continue;
            auto &m = leaf->m_mesh;
            auto *sh = r.Shaders[leaf->shader_id];
            if (!sh || m.vCount != cut.vertices || m.iCount != 3ull*cut.triangles ||
                m.vStride != sizeof(Vertex) || m.tcOffset != 24 || m.iType != VK_INDEX_TYPE_UINT16 ||
                !sh->m_TexDiffuse.size() || !sh->m_TexLmap.size()) continue;
            Part src;
            if (!Slice(m.p_rm_Vertices,m.vBase,m.vCount,src.vertices) ||
                !Slice(m.p_rm_Indices,m.iBase,m.iCount,src.indices)) continue;
            const char *tex=sh->m_TexDiffuse.c_str(), *lm=sh->m_TexLmap.c_str();
            const auto hash=Mask::Fingerprint(tex,lm,src);
            if (hash != cut.hash) continue;
            if (seg.leaf || m.m_fast || m.bOwnsBuffers ||
                !Mask::Apply(cut,src,hash,seg.rebuilt)) return false;
            seg.leaf=leaf;
            seg.source=std::move(src);
            if (external)
            {
                if (_stricmp(tex,i.target.texture.c_str()) || _stricmp(lm,i.target.lightmap.c_str())) return false;
                plan.leaf=leaf;
                plan.donor=seg.source;
            }
            else
            {
                const auto* mat=leaf->m_pWorldMaterial;
                if (!mat || mat->alphaRef >= 0.f || mat->isTerrain || mat->isWmark) return false;
                seg.material=WorldMaterialCache::GetOrCreate(tex,lm,-1.f,false,nullptr,true,0,false);
                if (!seg.material || seg.material==WorldMaterialCache::GetDefault()) return false;
                for (auto& batch:cut.batches)
                {
                    if (batch.texture.empty()) continue;
                    auto* surface=WorldMaterialCache::GetOrCreate(batch.texture.c_str(),lm,-1.f,false,nullptr,true,
                        WorldMaterialCache::ResolveHD(i.material,batch.texture,0,i.id) | Density(batch.mesh),false);
                    if (!surface || surface==WorldMaterialCache::GetDefault()) return false;
                    seg.materials.push_back(surface);
                }
                if (seg.rebuilt.indices.empty() && seg.materials.empty()) return false;
            }
        }
        if (!seg.leaf) return false;
        seg.cut=std::move(cut);
        plan.segments.push_back(std::move(seg));
    }
    return true;
}

static void RecordCut(const Part& src, const Part& result, const Mask::Cut* cut)
{
    auto& region=regions.emplace_back();
    if (cut)
        for (auto j : cut->ids) region.original.push_back(Mask::Face(src,j));
    else
        for (size_t j=0; j<src.indices.size()/3; ++j) region.original.push_back(Mask::Face(src,j));
    for (size_t j=0; j<result.indices.size()/3; ++j)
    {
        auto f=Mask::Face(result,j);
        if (!cut || result.indices[3*j+2]>=src.vertices.size()) region.replacement.push_back(f);
    }
}
static bool Resolve(CRender &r, Plan &plan)
{
    const auto &i = *plan.instance;
    if (i.mode == Placement::Add || i.mode == Placement::Overlay)
        return true;
    if (!i.mask.empty())
    {
        if (ResolveMask(r,plan)) return true;
        Msg("! [hddecor] %s mask %s missing, invalid, ambiguous or geometry hash mismatch. Original retained",
            i.id.c_str(),i.mask.c_str());
        return false;
    }
    const bool vertexLit = i.target.VertexLit();
    for (auto *visual : r.Visuals)
    {
        auto *leaf = dynamic_cast<vkFVisual *>(visual);
        if (!leaf || leaf->shader_id >= r.Shaders.size())
            continue;
        auto *sh = r.Shaders[leaf->shader_id];
        auto &m = leaf->m_mesh;
        u32 first = m.iBase, count = m.iCount;
        if (vertexLit && leaf->Type == MT_PROGRESSIVE)
        {
            // Only the finest slide window is ever drawn.
            const auto *pg = static_cast<const vkFProgressive *>(leaf);
            if (!pg->sw_count || !pg->sw_offsets || !pg->sw_counts)
                continue;
            first += pg->sw_offsets[0];
            count = pg->sw_counts[0];
        }
        else if (leaf->Type != MT_NORMAL)
            continue;
        if (!sh || !sh->m_TexDiffuse.size() || (sh->m_TexLmap.size() == 0) != vertexLit ||
            _stricmp(sh->m_TexDiffuse.c_str(), i.target.texture.c_str()) ||
            (!vertexLit && _stricmp(sh->m_TexLmap.c_str(), i.target.lightmap.c_str())) ||
            m.vStride != sizeof(Vertex) || m.tcOffset != (vertexLit ? 28u : 24u) || m.iType != VK_INDEX_TYPE_UINT16)
            continue;
        Part candidate;
        if (!Slice(m.p_rm_Vertices, m.vBase, m.vCount, candidate.vertices) ||
            !Slice(m.p_rm_Indices, first, count, candidate.indices) || !Matches(i.target, candidate))
            continue;
        if (plan.leaf)
        {
            Msg("! [hddecor] %s ambiguous donor, retaining originals", i.id.c_str());
            return false;
        }
        if (m.m_fast || m.bOwnsBuffers)
        {
            Msg("! [hddecor] %s unsupported fast/private donor", i.id.c_str());
            return false;
        }
        plan.leaf = leaf;
        plan.donor = std::move(candidate);
    }
    if (!plan.leaf)
        Msg("! [hddecor] %s no matching %s, retaining original", i.id.c_str(),
            vertexLit ? "vertex-lit mesh" : "lightmapped plane");
    return plan.leaf != nullptr;
}
// Shared across instances during Install only. Reject samples across CFORM
// walls instead of interpolating outdoor visibility onto the room side.
struct DecorSkyGrid
{
    std::map<std::array<int, 3>, float> probes;

    bool serial = false;
    float Sample(const Fvector &p)
    {
        constexpr float step = .16f;
        const float x = p.x / step, y = p.y / step, z = p.z / step;
        const int ix = int(floorf(x)), iy = int(floorf(y)), iz = int(floorf(z));
        const float fx = x - ix, fy = y - iy, fz = z - iz;
        float sum = 0, total = 0;
        for (int i = 0; i < 8; ++i)
        {
            const float weight = (i & 1 ? fx : 1 - fx) * (i & 2 ? fy : 1 - fy) * (i & 4 ? fz : 1 - fz);
            if (weight <= 0.f)
                continue;
            const std::array<int, 3> key{ix + (i & 1), iy + ((i >> 1) & 1), iz + (i >> 2)};
            Fvector q;
            q.set(key[0] * step, key[1] * step, key[2] * step);
            if (DecorSkyBlocked(p, q, serial))
                continue;
            auto [it, inserted] = probes.try_emplace(key);
            if (inserted)
                it->second = TraceDecorSky(q, serial);
            sum += weight * it->second;
            total += weight;
        }
        return total > 0.f ? sum / total : TraceDecorSky(p, serial);
    }
};

static void Install(CRender &r)
{
    size_t probeCount = 0;
    u32 sharedRows = 0;
    float skyMs = 0.f, materialMs = 0.f;
    CTimer phase;
    CTimer timer;
    timer.Start();
    size_t mirrorBytes = 0, donorBytes = 0;
    for (const auto &item : mirrors)
        mirrorBytes += item.second.capacity();
    std::vector<Plan> plans;
    std::map<vkFVisual*, size_t> owners;
    for (const auto &i : levelScene.instances)
    {
        if (i.mode == Placement::Disabled)
            continue;
        Plan plan{&i, nullptr, {}, false};
        if (!Resolve(r, plan))
            continue;
        // Track the first plan per leaf, including all segments of a conflicting plan.
        const auto claim = [&](vkFVisual* leaf) {
            if (!leaf) return;
            auto [it, inserted] = owners.emplace(leaf, plans.size());
            if (!inserted && it->second != plans.size())
                plans[it->second].conflict = plan.conflict = true;
        };
        claim(plan.leaf);
        for (const auto& seg : plan.segments) claim(seg.leaf);
        donorBytes +=
            plan.donor.vertices.capacity() * sizeof(Vertex) + plan.donor.indices.capacity() * sizeof(std::uint16_t);
        plans.push_back(std::move(plan));
    }
    owners.clear();
    const float resolveMs = timer.GetElapsed_ms_total();
    if (needDonors)
        Msg("[hddecor] mirror_bytes=%llu selected_bytes=%llu mirror_ms=%.3f resolve_ms=%.3f visuals=%u",
            (unsigned long long)mirrorBytes, (unsigned long long)donorBytes, mirrorMs, resolveMs,
            u32(r.Visuals.size()));
    mirrors.clear();
    // Bound temporary transformed meshes. Only independent vertex lighting
    // is parallel. Publication, material allocation and stamps stay ordered.
    const bool verify = GetEnvironmentVariableA("XROS_VERIFY_HD_SKY", nullptr, 0)>1;
    DecorSkyGrid reference;
    reference.serial = true;
    size_t compared = 0, mismatch = 0;
    const auto sample = [](DecorSkyGrid& sky, const Vertex& v) {
        Fvector p;
        p.set(v.position[0], v.position[1], v.position[2]);
        p.x += .012f * (float((v.normal >> 16) & 255) / 127.5f - 1.f);
        p.y += .012f * (float((v.normal >> 8) & 255) / 127.5f - 1.f);
        p.z += .012f * (float(v.normal & 255) / 127.5f - 1.f);
        const u32 hemi = u32(sky.Sample(p) * 255.f + .5f);
        return hemi;
    };
    constexpr size_t batchSize = 96;
    const size_t workers = std::min<size_t>(12,std::max(1u,std::thread::hardware_concurrency()));
    // Each worker owns its cache. Probe counts include coincident grid nodes across workers.
    std::vector<DecorSkyGrid> grids(workers);
    for (size_t base=0; base<plans.size(); base+=batchSize) {
        auto first=plans.begin()+base;
        auto last=plans.begin()+std::min(plans.size(),base+batchSize);
        for (auto it=first;it!=last;++it) {
            if(it->conflict || (!it->segments.empty() && !it->leaf)) continue;
            const auto& i=*it->instance;
            it->ready=Prepare(i,levelScene.meshes[i.meshIndex],it->leaf ? &it->donor : nullptr,it->prepared);
        }
        phase.Start();
        std::atomic<size_t> next{0};
        const auto run=[&](size_t w) {
            for (;;) {
                const size_t n=next.fetch_add(1,std::memory_order_relaxed);
                if(n>=size_t(last-first)) return;
                auto& item=first[n];
                if(!item.ready) continue;
                for(auto& part:item.prepared.parts)
                    for(auto& vertex:part.vertices)
                        vertex.normal=(vertex.normal&0xffffffu)|(sample(grids[w],vertex)<<24);
            }
        };
        std::vector<std::thread> pool;
        for(size_t w=1;w<std::min(workers,size_t(last-first));++w) pool.emplace_back(run,w);
        run(0);
        for(auto& worker:pool) worker.join();
        skyMs+=phase.GetElapsed_sec()*1000.f;
        if(verify) for(auto it=first;it!=last;++it) if(it->ready)
            for(auto& part:it->prepared.parts) for(auto& vertex:part.vertices) {
                ++compared;
                mismatch+=sample(reference,vertex)!=(vertex.normal>>24);
            }
        for (auto itPlan=first;itPlan!=last;++itPlan)
        {
            auto& plan=*itPlan;
            const auto &i = *plan.instance;
            if (plan.conflict)
            {
                Msg("! [hddecor] %s duplicate target, retaining original", i.id.c_str());
                continue;
            }
            if (!plan.segments.empty() && !plan.leaf)
            {
                for (auto& seg : plan.segments)
                {
                    RecordCut(seg.source,seg.rebuilt,&seg.cut);
                    bool used = !seg.rebuilt.indices.empty();
                    if (used) Publish(r,*seg.leaf,seg.rebuilt,seg.material,true);
                    size_t index=0;
                    for (auto& batch:seg.cut.batches)
                    {
                        if (batch.texture.empty()) continue;
                        auto* leaf=used ? xr_new<vkFVisual>() : seg.leaf;
                        Publish(r,*leaf,batch.mesh,seg.materials[index++],true);
                        if (used) r.Visuals.push_back(leaf);
                        used=true;
                        for (size_t j=0;j<batch.mesh.indices.size()/3;++j)
                            regions.back().replacement.push_back(Mask::Face(batch.mesh,j));
                    }
                    Msg("[hddecor] %s mask replaced=%u retained=%u inserted=%u stamp=%08x", i.id.c_str(),
                        u32(seg.cut.ids.size()),seg.cut.triangles-u32(seg.cut.ids.size()),u32(regions.back().replacement.size()),stamp);
                }
                if (!i.legacyMesh.empty()) installed.push_back(&i);
                continue;
            }
            auto& prepared = plan.prepared;
            if (!plan.ready)
            {
                Msg("! [hddecor] %s incompatible profile, flags or projected coverage, skipped", i.id.c_str());
                continue;
            }
            const bool lightmapped = plan.leaf && !i.target.VertexLit();
            const bool object =
                i.mode == Placement::Add && (i.category == Category::Furniture || i.category == Category::Props);
            const bool omit = object || !i.rayTracing || i.category == Category::Clutter;
            // Use the same cutout classification and threshold as vk_shader / vk_Visual.
            // Opaque and cutout parts occupy separate indirect ranges.
            const auto cutout = [](const Part& part) {
                std::string shader = part.shader;
                for (auto& c : shader)
                    if (c >= 'A' && c <= 'Z') c = char(c + ('a' - 'A'));
                return shader.find("aref") != std::string::npos ||
                       shader.find("alpha") != std::string::npos ||
                       shader.find("trans") != std::string::npos;
            };
            const bool needsAT = object && std::any_of(prepared.parts.begin(), prepared.parts.end(), cutout);

            // The static VSM page word leaves 19 bits for the instance index.
            // Spill whole placements to the original baked path before overflow.
            const bool shared = object && ps_r_hd_instances && ps_r_gpu_world &&
                                prepared.parts.size() <= (1u<<19)-sharedRows;
            std::vector<u32> surfaces;
            std::vector<WorldMaterial *> materials;
            for (auto &part : prepared.parts)
            {
                const bool glass = part.shader == "models\\hd_glass";
                const u32 id = glass ? 0u : (i.mode == Placement::Overlay ? WorldMaterial::OverlayKey : 0u) |
                               WorldMaterialCache::ResolveHD(i.material, part.texture, part.surface.id, i.id) | Density(part);
                phase.Start();
                u32 surface = 0;
                auto *mat =
                    WorldMaterialCache::GetOrCreate(part.texture.c_str(), lightmapped ? i.target.lightmap.c_str() : nullptr,
                                                    glass ? -2.f : (needsAT && cutout(part) ? 200.f / 255.f : -1.f), glass, nullptr, true, id, omit, shared ? &surface : nullptr);
                if (!mat || mat == WorldMaterialCache::GetDefault() || !mat->tex)
                    break;
                materialMs += phase.GetElapsed_sec()*1000.f;
                phase.Start();
                if (shared) surfaces.push_back(mat->hdMaterial ? surface : 0);
                WorldMaterialCache::AccountHD(mat,i.streamBit);
                materials.push_back(mat);
                // Every vertex gets a real fallback for normal-only passes. Parts without a
                // lightmapped donor use the vertex-lit layout throughout.
                for (auto &v : part.vertices)
                {
                    if (!lightmapped)
                    {
                        // Vertex-lit: COLOR at 24 (no baked point lights), TEXCOORD0 at 28.
                        // Non-library shaders interpret COLOR as baked light.
                        const u32 mask=mat->hdMaterial ? std::uint16_t(v.lightmap[0]) : 0u;
                        const u32 bgra=17u*(((mask&15u)<<16)|((mask&240u)<<4)|
                                              ((mask>>8)&15u)|((mask>>12)<<24));
                        memcpy(v.lightmap, v.uv, sizeof(v.uv));
                        memcpy(v.uv, &bgra, sizeof(bgra));

                    }
                }

            }

            if (materials.size() != prepared.parts.size())
            {
                Msg("! [hddecor] %s missing material, skipped", i.id.c_str());
                continue;
            }
            if (shared) sharedRows += u32(materials.size());
            for (size_t n = 0; n < materials.size(); ++n)
            {
                // The first part takes over the donor leaf, further materials get their own.
                const bool reuse = plan.leaf && !n;
                auto *leaf = reuse ? plan.leaf : xr_new<vkFVisual>();
                if (shared) InstanceGPU::AddHD(leaf,i,u32(n),prepared.parts[n],materials[n],surfaces[n]);
                if (reuse) RecordCut(plan.donor,prepared.parts[n],nullptr);
                else if (plan.leaf)
                    for (size_t j=0;j<prepared.parts[n].indices.size()/3;++j)
                        regions.back().replacement.push_back(Mask::Face(prepared.parts[n],j));
                if (!shared) Publish(r, *leaf, prepared.parts[n], materials[n], lightmapped);
                else
                {
                    const auto& part=prepared.parts[n];
                    stamp=crc32(part.vertices.data(),u32(part.vertices.size()*sizeof(Vertex)))^(stamp*16777619u);
                    stamp=crc32(part.indices.data(),u32(part.indices.size()*sizeof(std::uint16_t)))^(stamp*16777619u);
                }
                if (!reuse)
                    r.Visuals.push_back(leaf);
                Msg("[hddecor] %s %s triangles=%u material=%u bump=%d stamp=%08x", i.id.c_str(),
                    plan.leaf ? "REPLACE" : (i.mode == Placement::Overlay ? "OVERLAY" : "ADD"), leaf->m_mesh.dwPrimitives, materials[n]->hdMaterial,
                    int(materials[n]->hasBumpN), stamp);
            }
            if (object && i.rayTracing)
            {
                RTPlacement placement{i.proxyIndex==size_t(-1) ? i.meshIndex : i.proxyIndex, i.meshIndex, i.position, i.rotation, {}};
                placement.streamBit=shared ? i.streamBit : 0;
                placement.surfaces = std::move(surfaces);
                placement.materials.assign(materials.begin(), materials.end());
                Msg("[hddecor] RT placement %s model=%u position=%.3f,%.3f,%.3f yaw=%.1f", i.id.c_str(),
                    u32(placement.model), i.position[0], i.position[1], i.position[2], i.rotation[1]);
                placements.push_back(std::move(placement));
            }
            installed.push_back(&i);
        }
        for(auto it=first;it!=last;++it) it->prepared=Mesh{};
    }
    if(!plans.empty()) TextureStreamer::Instance().FitHD(hdTextureAllowance);
    InstanceGPU::UploadHD();
    for(auto& grid:grids) probeCount+=grid.probes.size();
    if(verify) Msg("[HD sky] original bytes=%llu mismatches=%llu", (unsigned long long)compared, (unsigned long long)mismatch);
    if (probeCount)
        Msg("[hddecor] sky_probes=%u install_ms=%.3f sky_ms=%.3f materials_ms=%.3f", u32(probeCount), timer.GetElapsed_sec() * 1000.f, skyMs, materialMs);
}
