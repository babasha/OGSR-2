// Standalone CPU decoder. Keep this translation unit independent of Vulkan and the VFS.
#include "vk_hd_decor.h"
#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <span>
#include <stdexcept>

namespace VK::HDDecor
{
namespace
{
using View = std::string_view;
using Block = std::span<const std::uint8_t>;
using U32 = std::uint32_t;
static_assert(std::endian::native == std::endian::little);

void require(bool ok, const char *reason)
{
    if (!ok)
        throw std::runtime_error(reason);
}

struct Reader
{
    Block data;
    Block take(std::size_t n)
    {
        require(n <= data.size(), "truncated OGF");
        auto b = data.first(n);
        data = data.subspan(n);
        return b;
    }
    template <class T> T get()
    {
        T v;
        std::memcpy(&v, take(sizeof(T)).data(), sizeof(T));
        return v;
    }
    std::string stringZ()
    {
        auto end = std::find(data.begin(), data.end(), 0);
        require(end != data.end() && end - data.begin() < 256, "bad OGF string");
        auto str = take(end - data.begin() + 1);
        return {reinterpret_cast<const char *>(str.data()), str.size() - 1};
    }
    Block chunk(U32 &id)
    {
        id = get<U32>();
        require(!(id & 0x80000000u), "compressed OGF chunk unsupported");
        return take(get<U32>());
    }
};

// OGF v4, see xr_3da/fmesh.h. Only standalone, inline geometry is accepted.
struct Chunks
{
    std::array<Block, 25> items{};
    Block shape{};
    unsigned type;
    explicit Chunks(Block data)
    {
        Reader r{data};
        while (!r.data.empty())
        {
            U32 id;
            auto b = r.chunk(id);
            if (id == 0x31534448u) { // HDS1: four inverted UNORM4 masks per vertex
                require(shape.empty() && !b.empty(), "invalid shape masks");
                shape=b;
                continue;
            }
            require(id && id < items.size() && !b.empty() && items[id].empty(), "invalid OGF chunk");
            require(id != 14 && id != 15 && id != 19 && id != 24, "motion data in static mesh");
            require(id != 7 && id != 8 && id != 10 && id != 20 && id != 21, "external OGF buffers");
            items[id] = b;
        }
        require(items[1].size() == 44 && items[1][0] == 4, "expected OGF v4");
        type = items[1][1];
    }
};

bool finite(float f)
{
    return (std::bit_cast<U32>(f) & 0x7f800000u) != 0x7f800000u;
}

U32 pack(Vec3 v, U32 alpha)
{
    // Match vk_Visual.h::vk_q_N (floor, including zero -> 127).
    auto q = [](float x) { return U32(std::clamp(std::floor((x + 1.f) * 127.5f), 0.f, 255.f)); };
    return (alpha << 24) | (q(v[0]) << 16) | (q(v[1]) << 8) | q(v[2]);
}

using D3 = std::array<double, 3>;
D3 wide(Vec3 v)
{
    return {v[0], v[1], v[2]};
}
D3 add(D3 a, D3 b)
{
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
D3 mul(D3 a, double k)
{
    return {a[0] * k, a[1] * k, a[2] * k};
}
D3 sub(D3 a, D3 b)
{
    return add(a, mul(b, -1));
}
double dot(D3 a, D3 b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
D3 cross(D3 a, D3 b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
Vec3 narrow(D3 v)
{
    return {float(v[0]), float(v[1]), float(v[2])};
}
D3 unit(D3 a)
{
    const double n = dot(a, a);
    require(n > 1e-30, "invalid basis vector");
    return mul(a, 1 / std::sqrt(n));
}

void validateBind(Reader &ik)
{
    require(ik.get<U32>() == 1, "unsupported IK version");
    ik.stringZ();
    ik.take(188); // SBoneShape and SJointIKData v1
    const auto r = ik.get<Vec3>(), p = ik.get<Vec3>();
    ik.take(16); // mass and centre
    for (unsigned j = 0; j < 3; ++j)
        require(finite(r[j]) && finite(p[j]), "invalid bind transform");
}

U32 validateSkeleton(const Chunks &root)
{
    Reader bones{root.items[13]}, ik{root.items[16]};
    const auto count = bones.get<U32>();
    require(count && count <= 256, "invalid bone count");
    std::map<std::string, U32> ids;
    std::vector<std::string> parents(count);
    unsigned roots = 0;
    for (U32 i = 0; i < count; ++i)
    {
        auto name = bones.stringZ();
        require(!name.empty() && ids.emplace(name, i).second, "invalid bone name");
        parents[i] = bones.stringZ();
        roots += parents[i].empty();
        bones.take(60);
        validateBind(ik);
    }
    require(roots == 1 && bones.data.empty() && ik.data.empty(), "invalid skeleton");
    std::vector<unsigned> state(count);
    auto resolve = [&](auto &&self, U32 i) -> void {
        if (state[i] == 2)
            return;
        require(!state[i], "bone cycle");
        state[i] = 1;
        if (!parents[i].empty())
        {
            auto it = ids.find(parents[i]);
            require(it != ids.end(), "missing parent");
            self(self, it->second);
        }
        state[i] = 2;
    };
    for (U32 i = 0; i < count; ++i)
        resolve(resolve, i);
    return count;
}

struct Frame
{
    D3 n, t{}, b{};
    double u, v;
};

void generateBasis(Part &part, std::vector<Frame> &frames)
{
    for (size_t i = 0; i < part.indices.size(); i += 3)
    {
        auto ids = part.indices.data() + i;
        const auto &a = frames[ids[0]], &b = frames[ids[1]], &c = frames[ids[2]];
        const auto p = wide(part.vertices[ids[0]].position);
        const auto e = sub(wide(part.vertices[ids[1]].position), p), f = sub(wide(part.vertices[ids[2]].position), p);
        const double det = (b.u - a.u) * (c.v - a.v) - (c.u - a.u) * (b.v - a.v);
        if (std::abs(det) < 1e-16)
            continue;
        const auto t = mul(sub(mul(e, c.v - a.v), mul(f, b.v - a.v)), 1 / det);
        const auto bin = mul(sub(mul(f, b.u - a.u), mul(e, c.u - a.u)), 1 / det);
        for (int j = 0; j < 3; ++j)
        {
            auto &dst = frames[ids[j]];
            dst.t = add(dst.t, t);
            dst.b = add(dst.b, bin);
        }
    }
    for (size_t i = 0; i < frames.size(); ++i)
    {
        auto &dst = part.vertices[i];
        const auto &src = frames[i];
        const auto n = unit(src.n);
        auto t = sub(src.t, mul(n, dot(n, src.t)));
        // Unreferenced vertices and collapsed UVs still need a finite orthonormal frame.
        if (dot(t, t) <= 1e-20 * std::max(1., dot(src.t, src.t)))
            t = cross(n, std::abs(n[0]) < .8 ? D3{1, 0, 0} : D3{0, 1, 0});
        t = unit(t);
        auto b = cross(n, t);
        if (dot(b, src.b) < 0)
            b = mul(b, -1);
        dst.normal = pack(narrow(n), 0);
        dst.tangent = pack(narrow(t), dst.tangent >> 24);
        dst.binormal = pack(narrow(b), dst.binormal >> 24);
    }
}

void decodePart(const Chunks &c, Mesh &mesh, U32 boneCount)
{
    const bool rigid = boneCount != 0;
    const bool progressive = c.type == (rigid ? 4 : 2);
    require(progressive || c.type == (rigid ? 5 : 0), "unsupported leaf type");
    require((progressive || c.items[6].empty()) && c.items[9].empty() && c.items[13].empty(), "expected static leaf");
    Part part;
    Reader tex{c.items[2]}, vb{c.items[3]}, ib{c.items[4]};
    part.texture = tex.stringZ();
    part.shader = tex.stringZ();
    require(!part.texture.empty() && !part.shader.empty(), "empty OGF material");
    const auto fmt = vb.get<U32>(), count = vb.get<U32>();
    // 1W: XYZ N T B UV matrix. Static D3DFVF_XYZ | NORMAL | TEX1: XYZ N UV.
    require(fmt == (rigid ? 0x12071980u : 0x112u), "unsupported vertex declaration");
    require(count && count <= 65536 && vb.data.size() == count * (rigid ? 60u : 32u), "invalid vertex count");
    require(c.shape.empty() || c.shape.size()==count*2u, "HDS1 vertex count");
    Reader masks{c.shape};
    const auto n = ib.get<U32>();
    require(n && n % 3 == 0 && ib.data.size() == std::size_t(n) * 2, "invalid index count");
    // Progressive OGF index buffers contain overlapping LOD windows. Use
    // only the first (full detail), never draw the concatenated index pool.
    U32 first = 0, used = n;
    if (progressive)
    {
        Reader sw{c.items[6]};
        sw.take(16);
        auto windows = sw.get<U32>();
        require(windows && sw.data.size() == std::size_t(windows) * 8, "invalid OGF slide windows");
        first = sw.get<U32>();
        used = U32(sw.get<std::uint16_t>()) * 3;
        auto active = sw.get<std::uint16_t>();
        require(used && first <= n && used <= n - first && active <= count, "invalid first OGF window");
    }
    part.indices.resize(used);
    std::memcpy(part.indices.data(), ib.data.data() + std::size_t(first) * 2, std::size_t(used) * 2);
    for (auto i : part.indices)
        require(i < count, "index outside vertex buffer");

    // Rebase once per material, never per vertex (would break interpolation).
    std::array<float, 2> lo{}, hi{};
    Reader scan = vb;
    for (U32 i = 0; i < count; ++i)
    {
        scan.take(rigid ? 48 : 24);
        bool movingDust = rigid;
        for (unsigned j = 0; j < 2; ++j)
        {
            float f = scan.get<float>();
            require(finite(f) && std::abs(f) < 65536.f, "invalid UV");
            // The legacy vertex shader uses this UV range for moving dust.
            movingDust &= std::abs(f - (j ? 104.f : -96.f)) < 1.f;
            lo[j] = i ? std::min(lo[j], f) : f;
            hi[j] = i ? std::max(hi[j], f) : f;
        }
        require(!movingDust, "vertex-animated dust");
        if (rigid)
            require(scan.get<U32>() < boneCount, "invalid bone index");
    }
    for (unsigned j = 0; j < 2; ++j)
        if (lo[j] < -32 || hi[j] >= 32)
            part.uvOrigin[j] = int(std::floor((lo[j] + hi[j]) * .5f));

    // Resolve OGF tile tags once per part, before losing the integer UV origin.
    // Only claim a tag when the complete UV island lies in the reserved range.
    const int tag = int(std::floor((lo[1] + hi[1]) / 16.f + .5f)) - 8;
    const int row = (tag + 8) * 8;
    auto inside = [&](int x, int dx, int dy) {
        return lo[0] > x - dx && hi[0] < x + dx && lo[1] > row - dy && hi[1] < row + dy;
    };
    if (tag >= 1 && tag <= 8 && inside(-64, 8, 2))
        part.surface = {"prop", unsigned(tag), {-64, row}};
    else if (tag >= 1 && tag <= 5 && inside(-96, 3, 3))
        part.surface = {"atlas", unsigned(tag), {-96, row}};
    else if (((tag >= 1 && tag <= 5) || (tag >= 9 && tag <= 13)) && inside(-112, 3, 3))
        part.surface = {"relief", unsigned(tag), {-112, row}};
    part.vertices.reserve(count);
    std::vector<Frame> frames(rigid ? 0 : count);
    for (U32 i = 0; i < count; ++i)
    {
        Vertex v{};
        v.position = vb.get<Vec3>();
        Vec3 normal = vb.get<Vec3>(), t{}, b{};
        if (rigid)
        {
            t = vb.get<Vec3>();
            b = vb.get<Vec3>();
        }
        U32 frac[2];
        for (unsigned j = 0; j < 2; ++j)
        {
            const float coord = vb.get<float>();
            if (!rigid)
                (j ? frames[i].v : frames[i].u) = coord;
            const float scaled = (coord - part.uvOrigin[j]) * 1024.f;
            require(scaled >= -32768 && scaled < 32768, "UV span exceeds world format");
            v.uv[j] = std::int16_t(std::floor(scaled));
            frac[j] = U32(std::round((scaled - v.uv[j]) * 255.f));
        }
        if (rigid)
        {
            // 1W stores position and TBN in model space. At rest B * inverse(B)
            // is identity for every bone. Preserve the original floats exactly.
            vb.take(sizeof(U32)); // index already checked in the UV scan
        }
        else
            frames[i].n = wide(normal);
        for (unsigned j = 0; j < 3; ++j)
        {
            const float f = v.position[j];
            require(finite(f) && finite(normal[j]) && finite(t[j]) && finite(b[j]), "invalid vertex");
            if (!i && mesh.parts.empty())
                mesh.low[j] = mesh.high[j] = f;
            mesh.low[j] = std::min(mesh.low[j], f);
            mesh.high[j] = std::max(mesh.high[j], f);
        }

        v.normal = pack(normal, 0);
        v.tangent = pack(t, frac[0]);
        v.binormal = pack(b, frac[1]);
        // The second UV slot is unused until donor projection / VLIT repack.
        if (!c.shape.empty()) v.lightmap[0]=masks.get<std::int16_t>();
        part.vertices.push_back(v);
    }
    if (!rigid)
        generateBasis(part, frames);
    mesh.parts.push_back(std::move(part));
}

Mesh decode(const std::string &path, Block bytes)
{
    Mesh mesh;
    mesh.path = path;
    Chunks root(bytes);
    if (root.type == 0 || root.type == 2)
        decodePart(root, mesh, 0);
    else
    {
        const bool rigid = root.type == 10;
        require(rigid || root.type == 1, "animated or unsupported OGF root");
        const auto bones = rigid ? validateSkeleton(root) : 0;
        Reader children{root.items[9]};
        while (!children.data.empty())
        {
            U32 id;
            auto child = children.chunk(id);
            require(id == mesh.parts.size() && id < 4096, "invalid child sequence");
            decodePart(Chunks(child), mesh, bones);
        }
    }
    require(!mesh.parts.empty(), "empty mesh");
    return mesh;
}

View trim(View s)
{
    auto a = s.find_first_not_of(" \t\r");
    if (a == View::npos)
        return {};
    return s.substr(a, s.find_last_not_of(" \t\r") - a + 1);
}

bool identifier(View s)
{
    return !s.empty() && s.size() <= 120 &&
           s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == View::npos;
}

std::string canonical(View value)
{
    std::string path(value);
    for (char &c : path)
    {
        if (c == '/')
            c = '\\';
        if (c >= 'A' && c <= 'Z')
            c += 'a' - 'A';
    }
    if (path.ends_with(".ogf"))
        path.resize(path.size() - 4);
    require(path.size() <= 120, "mesh path too long");
    View rest(path);
    for (;;)
    {
        auto slash = rest.find('\\');
        require(identifier(rest.substr(0, slash)), "invalid relative mesh path");
        if (slash == View::npos)
            break;
        rest.remove_prefix(slash + 1);
    }
    return path;
}

Vec3 triple(View value)
{
    Vec3 p{};
    for (int j = 0; j < 3; ++j)
    {
        auto comma = value.find(',');
        require((comma == View::npos) == (j == 2), "expected three components");
        auto token = trim(value.substr(0, comma));
        require(!token.empty(), "empty component");
        auto end = token.data() + token.size();
        auto result = std::from_chars(token.data(), end, p[j]);
        require(result.ec == std::errc{} && result.ptr == end && finite(p[j]), "invalid component");
        if (j != 2)
            value.remove_prefix(comma + 1);
    }
    return p;
}

struct Section
{
    std::size_t line = 0;
    Instance instance;
    std::string path;
    std::set<View> keys;
    bool bad = false;

    void field(View key, View value)
    {
        require(keys.insert(key).second, "duplicate property");
        if (key == "mesh")
            path = canonical(value);
        else if (key == "position")
            instance.position = triple(value);
        else if (key == "rotation")
            instance.rotation = triple(value);
        else if (key == "cast_shadow" || key == "ray_tracing")
        {
            require(value == "true" || value == "false", "expected true or false");
            (key == "cast_shadow" ? instance.castShadow : instance.rayTracing) = value == "true";
        }
        else if (key == "category")
        {
            constexpr View names[] = {"structural", "architectural", "furniture", "props", "clutter"};
            auto it = std::find(std::begin(names), std::end(names), value);
            require(it != std::end(names), "unknown category");
            instance.category = Category(it - std::begin(names));
        }
        else if (key == "mode")
        {
            require(value == "ADD" || value == "REPLACE" || value == "OVERLAY", "expected ADD, OVERLAY or REPLACE");
            instance.mode = value == "ADD" ? Placement::Add : value == "OVERLAY" ? Placement::Overlay : Placement::Replace;
        }
        else if (key == "rt_proxy")
            instance.proxy = canonical(value);
        else if (key == "legacy_mesh")
            instance.legacyMesh = canonical(value);
        else if (key == "mask")
            instance.mask = canonical(value);
        else if (key == "overlay_point")
            instance.overlayPoint = triple(value);
        else if (key == "overlay_normal")
            instance.overlayNormal = triple(value);
        else if (key == "target_texture")
            instance.target.texture = canonical(value);
        else if (key == "target_lightmap")
            instance.target.lightmap = value;
        else if (key == "target_min")
            instance.target.low = triple(value);
        else if (key == "target_max")
            instance.target.high = triple(value);
        else if (key == "tolerance")
        {
            auto &f = instance.target.tolerance;
            auto end = value.data() + value.size();
            auto res = std::from_chars(value.data(), end, f);
            require(res.ec == std::errc{} && res.ptr == end && finite(f) && f > 0 && f <= .1f, "invalid tolerance");
        }
        else if (key == "stream_group")
        {
            unsigned group = 0;
            const auto end = value.data()+value.size();
            auto res=std::from_chars(value.data(),end,group);
            require(res.ec==std::errc{} && res.ptr==end && group>=1 && group<=31,"stream_group must be 1..31");
            instance.streamBit=1u<<(group-1);
        }
        else if (key == "material" || key == "lod_group")
        {
            require(identifier(value), "invalid material or LOD name");
            (key == "material" ? instance.material : instance.lodGroup) = value;
        }
        else
            require(false, "unknown property");
    }
};
} // namespace

bool Matches(const Target &t, const Part &part)
{
    if (part.vertices.empty() || part.indices.empty() || part.indices.size() % 3)
        return false;
    Vec3 lo = part.vertices.front().position, hi = lo;
    for (auto i : part.indices)
    {
        if (i >= part.vertices.size())
            return false;
        const auto &p = part.vertices[i].position;
        for (unsigned j = 0; j < 3; ++j)
        {
            if (!finite(p[j]))
                return false;
            lo[j] = std::min(lo[j], p[j]);
            hi[j] = std::max(hi[j], p[j]);
        }
    }
    for (unsigned j = 0; j < 3; ++j)
        if (std::abs(lo[j] - t.low[j]) > t.tolerance || std::abs(hi[j] - t.high[j]) > t.tolerance)
            return false;
    return true;
}
static bool Project(const Part &src, Vertex &v, unsigned axis)
{
    for (size_t j = 0; j < src.indices.size(); j += 3)
    {
        const auto &a = src.vertices[src.indices[j]], &b = src.vertices[src.indices[j + 1]],
                   &c = src.vertices[src.indices[j + 2]];
        const auto ab = sub(wide(b.position), wide(a.position)), ac = sub(wide(c.position), wide(a.position)),
                   ap = sub(wide(v.position), wide(a.position));
        const double det = cross(ab, ac)[axis];
        if (std::abs(det) < 1e-10)
            continue;
        double u = cross(ap, ac)[axis] / det, w = cross(ab, ap)[axis] / det;
        if (std::min({u, w, 1 - u - w}) < 0)
        {
            // Rounded seams at world coordinates. Limit drift in metres, not barycentrics.
            u = std::clamp(u, 0., 1.);
            w = std::clamp(w, 0., 1. - u);
            auto delta = sub(ap, add(mul(ab, u), mul(ac, w)));
            delta[axis] = 0;
            if (dot(delta, delta) > 1e-8)
                continue;
        }
        for (unsigned k = 0; k < 2; ++k)
            v.lightmap[k] = std::int16_t(std::clamp(
                std::round(a.lightmap[k] * (1 - u - w) + b.lightmap[k] * u + c.lightmap[k] * w), -32768., 32767.));
        return true;
    }
    return false;
}
bool Prepare(const Instance &inst, const Mesh &src, const Part *donor, Mesh &out)
{
    // Authored thin glass uses the engine's late blend pass only. Never
    // let a pane silently enter the opaque indirect or RT instance lists.
    bool glass=false;
    for(const auto& part:src.parts) glass |= part.shader=="models\\hd_glass";
    if(glass && (inst.mode!=Placement::Add || inst.category!=Category::Clutter ||
                 inst.castShadow || inst.rayTracing || src.parts.size()!=1))
        return false;
    if ((!inst.castShadow && inst.mode != Placement::Overlay && !glass) || inst.mode == Placement::Disabled ||
        (inst.mode == Placement::Replace) != bool(donor))
        return false;
    const auto axis = inst.target.axis;
    const bool projected = donor && !inst.target.VertexLit();
    if (donor && !Matches(inst.target, *donor))
        return false;
    if (projected && src.parts.size() != 1)
        return false;
    auto rotate = [&](Vec3 p) {
        for (unsigned j : {2u, 0u, 1u})
        {
            const float angle = inst.rotation[j] * .01745329252f;
            unsigned a = (j + 1) % 3, b = (j + 2) % 3;
            float x = p[a], y = p[b];
            p[a] = x * std::cos(angle) - y * std::sin(angle);
            p[b] = x * std::sin(angle) + y * std::cos(angle);
        }
        return p;
    };
    Mesh next = src;
    for (auto &part : next.parts)
    {
        for (auto &v : part.vertices)
        {
            if (inst.rotation != Vec3{})
            {
                v.position = rotate(v.position);
                for (auto *q : {&v.normal, &v.tangent, &v.binormal})
                {
                    Vec3 xyz{};
                    for (int j = 0; j < 3; ++j)
                        xyz[j] = float((*q >> (16 - j * 8)) & 255) / 127.5f - 1.f;
                    *q = pack(rotate(xyz), *q >> 24);
                }
            }
            for (unsigned j = 0; j < 3; ++j)
                v.position[j] += inst.position[j];
            if (part.surface.id)
                for (unsigned j = 0; j < 2; ++j)
                {
                    const auto uv = int(v.uv[j]) + 1024LL * (part.uvOrigin[j] - part.surface.tile[j]);
                    if (projected && (uv < 0 || uv > (j ? 2048 : 1024)))
                        return false;
                    v.uv[j] = std::int16_t(uv);
                }
            if (inst.mode == Placement::Overlay)
            {
                double gap = dot(sub(wide(v.position), wide(inst.overlayPoint)), wide(inst.overlayNormal));
                if (!(gap >= .002 && gap < .2)) return false;
            }
            if (projected && !Project(*donor, v, axis))
                return false;
        }
        if (part.surface.id)
            part.uvOrigin = {};
        if (projected)
        {
            if (!Matches(inst.target, part))
                return false;
            auto area = [&](const Part &p) {
                double sum = 0;
                for (size_t j = 0; j < p.indices.size(); j += 3)
                {
                    auto pos = [&](size_t n) { return wide(p.vertices[p.indices[j + n]].position); };
                    sum += std::abs(cross(sub(pos(1), pos(0)), sub(pos(2), pos(0)))[axis]);
                }
                return sum * .5;
            };
            double original = area(*donor);
            if (original <= 0 || std::abs(area(part) - original) > original * .0005)
                return false;
            for (auto vertex : donor->vertices)
                if (!Project(part, vertex, axis))
                    return false;
        }
    }
    out = std::move(next);
    return true;
}

// A welded RT proxy can carry the normal of a different face at a hard
// edge. Look up incident normals on the original mesh and use the most
// parallel one at each corner. Keep both BLAS and hit UVs in this order.
std::vector<std::uint16_t> RayOrder(const Part &proxy, const Part &source)
{
    auto order = proxy.indices;
    auto normal = [](const Vertex &v) {
        auto c = [&](int shift) { return (double((v.normal >> shift) & 255) - 127.) / 127.; };
        return D3{c(16), c(8), c(0)};
    };
    std::map<Vec3, std::vector<D3>> incident;
    if (&proxy != &source)
        for (const auto &v : source.vertices)
            incident[v.position].push_back(normal(v));
    for (size_t i = 0; i < order.size(); i += 3)
    {
        auto vertex = [&](int k) -> const Vertex & { return proxy.vertices[order[i+k]]; };
        const auto a = wide(vertex(0).position);
        const auto n = cross(sub(wide(vertex(1).position), a), sub(wide(vertex(2).position), a));
        double vote = 0;
        for (int k = 0; k < 3; ++k)
        {
            const auto &v = vertex(k);
            double best = dot(n, normal(v));
            const auto it = incident.find(v.position);
            if (it != incident.end())
                for (const auto &candidate : it->second)
                {
                    const auto d = dot(n, candidate);
                    if (std::abs(d) > std::abs(best)) best = d;
                }
            vote += best;
        }
        if (vote < 0) std::swap(order[i+1], order[i+2]);
    }
    return order;
}

// Only fixed legacy atlas/relief meshes. Loose props, particles, glass
// and cutouts cannot use the opaque local BLAS contract.
bool DecodeArchitecture(const char *name, const Bytes &bytes, Mesh &out)
{
    try
    {
        auto mesh = decode(name, bytes);
        for (const auto &part : mesh.parts)
        {
            const int tile = part.surface.tile[0];
            if ((tile != -96 && tile != -112) || part.shader != "models\\model")
                return false;
        }
        out = std::move(mesh);
        return true;
    }
    catch (const std::runtime_error &)
    {
        return false;
    }
}

Scene Load(View text, ReadMesh read, Warning warn)
{
    Scene scene;
    if (text.size() > MaxManifest)
    {
        warn(0, "manifest too large");
        return scene;
    }
    if (text.starts_with("\xef\xbb\xbf"))
        text.remove_prefix(3);
    std::set<std::string> ids;
    std::map<std::string, std::size_t> cache;
    Section sec;
    auto reject = [&](std::size_t line, const char *reason) {
        if (!sec.bad)
        {
            ++scene.rejected;
            warn(line, reason);
        }
        sec.bad = true;
    };
    auto finish = [&] {
        if (!sec.line || sec.bad)
            return;
        try
        {
            auto &i = sec.instance;
            require(i.mask.empty() || i.mode == Placement::Replace, "mask requires REPLACE");
            require(!ids.count(i.id), "duplicate instance id");
            if (!i.mask.empty() && sec.path.empty())
            {
                require(i.rayTracing && i.castShadow && i.proxy.empty() && i.material.empty() &&
                            (!i.legacyMesh.empty() || (!sec.keys.count("position") && !sec.keys.count("rotation"))), "invalid embedded mask options");
                i.meshIndex = size_t(-1);
                ids.insert(i.id);
                scene.instances.push_back(std::move(i));
                return;
            }
            if (i.mode == Placement::Overlay)
            {
                auto n = wide(i.overlayNormal);
                require(sec.keys.count("overlay_point") && std::abs(dot(n,n)-1.) < .0001, "invalid overlay plane");
                i.rayTracing = i.castShadow = false;
            }
            require(!sec.path.empty() && sec.keys.count("position"), "missing mesh or position");
            require(!sec.instance.streamBit || (sec.instance.mode == Placement::Add &&
                (sec.instance.category == Category::Furniture || sec.instance.category == Category::Props)),
                "stream_group requires an ADD prop or furniture");
            if (sec.instance.mode == Placement::Replace)
            {
                auto &t = sec.instance.target;
                require(!t.texture.empty() && (!t.VertexLit() || i.mask.empty()) &&
                            sec.keys.count("target_min") && sec.keys.count("target_max"),
                        "incomplete REPLACE target");
                unsigned axes = 0;
                for (unsigned j = 0; j < 3; ++j)
                {
                    require(t.high[j] >= t.low[j], "reversed target");
                    if (t.high[j] == t.low[j])
                    {
                        ++axes;
                        t.axis = j;
                    }
                }
                require(t.VertexLit() || axes == 1, "expected axis aligned plane");
            }
            require(!ids.count(sec.instance.id), "duplicate instance id");
            auto loadMesh = [&](const std::string &path) {
                constexpr auto failed = std::size_t(-1);
                auto [it, first] = cache.emplace(path, failed);
                if (first)
                {
                    Bytes bytes;
                    require(read(path.c_str(), bytes), "missing or unreadable mesh");
                    require(bytes.size() <= MaxMesh, "mesh too large");
                    auto mesh = decode(path, bytes);
                    it->second = scene.meshes.size();
                    scene.meshes.push_back(std::move(mesh));
                }
                require(it->second != failed, "previously rejected mesh");
                return it->second;
            };
            i.meshIndex = loadMesh(sec.path);
            require(i.mode != Placement::Replace || i.rayTracing, "REPLACE requires an exact RT surface");
            if (!i.proxy.empty())
            {
                require(i.mode == Placement::Add &&
                            (i.category == Category::Furniture || i.category == Category::Props),
                        "rt_proxy requires ADD furniture or props");
                i.proxyIndex = loadMesh(i.proxy);
                const auto &a = scene.meshes[i.meshIndex], &b = scene.meshes[i.proxyIndex];
                require(a.parts.size() == b.parts.size(), "proxy part count");
                for (size_t j = 0; j < a.parts.size(); ++j)
                    require(a.parts[j].texture == b.parts[j].texture && a.parts[j].surface.id == b.parts[j].surface.id,
                            "proxy material mismatch");
            }
            ids.insert(sec.instance.id);
            scene.instances.push_back(std::move(sec.instance));
        }
        catch (const std::runtime_error &e)
        {
            reject(sec.line, e.what());
        }
    };
    for (std::size_t line = 1; !text.empty(); ++line)
    {
        auto nl = text.find('\n');
        auto row = text.substr(0, nl);
        text.remove_prefix(nl == View::npos ? text.size() : nl + 1);
        row = trim(row.substr(0, row.find(';')));
        if (row.empty())
            continue;
        if (row.front() == '[')
        {
            finish();
            sec = {};
            sec.line = line;
            if (row.back() != ']' || !identifier(row.substr(1, row.size() - 2)))
                reject(line, "invalid section name");
            else
                sec.instance.id = row.substr(1, row.size() - 2);
            continue;
        }
        if (sec.bad)
            continue;
        auto split = row.find('=');
        if (!sec.line || split == View::npos)
        {
            reject(line, "expected [section] or key=value");
            continue;
        }
        try
        {
            sec.field(trim(row.substr(0, split)), trim(row.substr(split + 1)));
        }
        catch (const std::runtime_error &e)
        {
            reject(line, e.what());
        }
    }
    finish();
    return scene;
}
} // namespace VK::HDDecor
