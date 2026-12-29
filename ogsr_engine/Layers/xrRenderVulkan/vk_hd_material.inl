// Indexed by the low byte of hdMaterial. Zero means ordinary X-Ray shading.
// Texture indices are relative to the draw's descriptor block. ORM.a stores wear.
struct alignas(16) HDMaterialGPU
{
    u32 baseColor, normal, orm, height;
    u32 wearMask, layers, emissive, reserved;
    float roughness, metalness, heightScale, dirtAmount;
    float wear, dust, moisture, damage;
    float metres, pad[3];
};
static_assert(sizeof(HDMaterialGPU) == 80);
static HDMaterialGPU hdRows[256]{};
static std::string hdStems[256], hdSources[256];
static std::map<std::string, u32> hdLookup;
static CVulkanBuffer hdTable;
float ReliefAmplitude(u32 key);
// One experimental patch per unique row. Duplicates fall back to the original cage.
static std::map<u32,CVulkanBuffer> reliefBuffers;
void RegisterReliefMesh(u32 id,const void* vertices,const u16* indices,u32 count)
{
    if (!ReliefAmplitude(id) || !count || count%3 || count/3>65535) return;
    if (reliefBuffers.count(id)) { reliefBuffers[id].Destroy(); return; }
    std::vector<u32> data(4+size_t(count)*8);
    data[0]=count/3; data[1]=data[2]=1;
    for (u32 i=0;i<count;++i)
        memcpy(data.data()+4+8*i,static_cast<const unsigned char*>(vertices)+32*indices[i],32);
    auto& buf=reliefBuffers[id];
    buf.Create(data.size()*4,VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,true);
    if (buf.IsValid()) {
        buf.Upload(data.data(),data.size()*4);
        Msg("[HD relief] mesh cage row=%u groups=%u triangles=%u bytes=%u",id&255u,count/3,count/3*64,u32(data.size()*4));
    }
}
VkBuffer ReliefCommands(u32 id,VkDeviceAddress& address)
{
    auto it=reliefBuffers.find(id);
    if (it==reliefBuffers.end() || !it->second.IsValid()) return VK_NULL_HANDLE;
    address=it->second.GetDeviceAddress()+16;
    return it->second.GetHandle();
}
// Only an explicit experimental library row can opt in. Ordinary heightScale
// is a UV parallax parameter and is never interpreted as signed displacement.
static float reliefAmplitude[256]{};
float ReliefAmplitude(u32 key) { return reliefAmplitude[key & 255u]; }

static std::string MaterialKey(std::string s)
{
    for (char& ch : s)
        ch = ch == '\\' ? '/' : char(std::tolower((unsigned char)ch));
    return s;
}

static bool ReadLibrary()
{
    hdLookup.clear();
    std::fill_n(reliefAmplitude,256,0.f);
    for (auto& source : hdSources) source.clear();
    std::fill_n(hdRows, 256, HDMaterialGPU{});
    IReader* f = FS.r_open("$game_textures$", "hd_pbr\\library.txt");
    if (f)
    {
        std::string input((const char*)f->pointer(), f->length());
        FS.r_close(f);
        std::istringstream lines(input);
        std::string line;
        u32 count = 0;
        while (std::getline(lines, line))
        {
            std::istringstream row(line);
            std::string name, tex, target;
            if (!(row >> name) || name[0] == '#') continue;
            if (name == "@")
            {
                if (row >> tex >> target)
                {
                    auto it = hdLookup.find(MaterialKey(target));
                    if (it != hdLookup.end()) { hdLookup[MaterialKey(tex)] = it->second; continue; }
                }
                Msg("! [HDMaterial] invalid alias %s", line.c_str());
                continue;
            }
            HDMaterialGPU r{};
            if (!(row >> tex >> r.metres >> r.roughness >> r.metalness >> r.heightScale >> r.dirtAmount >>
                  r.wear >> r.dust >> r.moisture >> r.damage >> r.layers) ||
                count >= 255 || !(r.metres > 0) || r.layers > 31 || r.metalness < 0 || r.metalness > 1 ||
                name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") != std::string::npos ||
                hdLookup.count(MaterialKey(name)))
            {
                Msg("! [HDMaterial] malformed or duplicate %s", line.c_str());
                continue;
            }
            std::string extra;
            float scale=0.f;
            if ((row >> extra) && extra=="trial_relief") {
                if (!(row >> scale) || !(scale>0 && scale<=.02f) || tex=="-" || r.heightScale!=0.f) {
                    Msg("! [HDMaterial] invalid trial relief %s", name.c_str());
                    continue;
                }
                if (reliefMeshRequested && !reliefMeshEnabled) {
                    // Same single UV offset as A. The cage stays flat in every pass.
                    r.heightScale=2.f*scale;
                    Msg("[HD relief] mesh unavailable, UV fallback A: %s",name.c_str());
                } else reliefAmplitude[count+1]=scale;
            }
            r.reserved = (extra=="patch_shape");
            if (r.reserved) row >> extra;
            r.pad[0] = extra=="exterior" ? 1.f : 0.f;
            r.emissive = MaterialKey(name) == "flame";
            r.baseColor = 0;
            if (tex != "-")
            {
                r.normal = 4; r.orm = r.wearMask = 1; r.height = 3;
                hdSources[count + 1] = MaterialKey(tex);
                hdLookup[hdSources[count + 1]] = count + 1;
                hdStems[count + 1] = "hd_pbr\\" + MaterialKey(name);
            }
            hdLookup[MaterialKey(name)] = ++count;
            hdRows[count] = r;
        }
        Msg("[HDMaterial] loaded %u profiles, %u bytes", count, unsigned(sizeof hdRows));
    }
    hdTable.Create(sizeof hdRows, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST);
    if (!hdTable.IsValid()) return false;
    hdTable.Upload(hdRows, sizeof hdRows);
    return true;
}

VkBuffer HDTable() { return hdTable.GetHandle(); }

std::string HDMapStem(u32 key)
{
    return hdRows[key&255u].normal ? MaterialKey(hdStems[key&255u]) : std::string{};
}

u32 ResolveHD(const std::string& request, const std::string& tex, u32 tag, const std::string& instance)
{
    auto it = hdLookup.end();
    if (!request.empty()) it = hdLookup.find(MaterialKey(request));
    else
    {
        // Emitting and transparent islands can use the same base atlas as metal.
        if (tag != 6 && tag != 7 && tag != 8) it = hdLookup.find(MaterialKey(tex));
        if (it == hdLookup.end() && tag) it = hdLookup.find("tag"+std::to_string(tag));
    }
    if (it == hdLookup.end())
    {
        Msg("! [HDMaterial] no profile '%s' for %s, using original", request.c_str(), tex.c_str());
        return 0;
    }
    u32 seed = 2166136261u;
    for (unsigned char c : instance) seed = (seed ^ c) * 16777619u;
    return it->second | ((seed & 0xffffu) << 8);
}

bool RayMaterial(u32 key, Fvector4& response, Fvector4& layers, Fvector4& meta)
{
    const auto& m = hdRows[key & 255u];
    if (!m.normal) return false;
    response.set(m.roughness,m.metalness,m.heightScale,m.dirtAmount);
    layers.set(m.wear,m.dust,m.moisture,m.damage);
    meta.set(float(m.layers | (m.reserved<<5)),(key>>24) ? std::exp2((float(key>>24)-64.f)/8.f)/m.metres : 1.f,float((key>>8)&65535u),0.f);
    return true;
}
