#pragma once
#include "vk_hd_decor.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>
#include <span>

namespace VK::HDDecor::Mask
{
using U32 = std::uint32_t;
using U64 = std::uint64_t;

inline U64 Hash(const void* data, size_t size, U64 h = 14695981039346656037ull)
{
    auto* bytes = static_cast<const std::uint8_t*>(data);
    while (size--) h = (h ^ *bytes++) * 1099511628211ull;
    return h;
}

inline U64 Fingerprint(const char* texture, const char* lmap, const Part& part)
{
    U64 h = Hash(texture, std::strlen(texture) + 1);
    h = Hash(lmap, std::strlen(lmap) + 1, h);
    h = Hash(part.vertices.data(), part.vertices.size() * sizeof(Vertex), h);
    return Hash(part.indices.data(), part.indices.size() * sizeof(std::uint16_t), h);
}

struct Batch
{
    std::string texture;
    Part mesh;
};

struct Cut
{
    U64 hash{};
    U32 vertices{}, triangles{};
    std::vector<U32> ids;
    std::vector<Vertex> centers;
    std::vector<Batch> batches;
};

struct Reader
{
    std::span<const std::uint8_t> bytes;
    template<class T> bool read(T& value)
    {
        if (bytes.size() < sizeof(T)) return false;
        std::memcpy(&value, bytes.data(), sizeof(T));
        bytes = bytes.subspan(sizeof(T));
        return true;
    }
};

inline bool Decode(const Bytes& data, bool external, std::vector<Cut>& result)
{
    Reader r{data};
    U32 magic, count, kind;
    if (!r.read(magic) || (magic != 0x314d4448 && (magic != 0x324d4448 || external)) || !r.read(count) || !count || count > 4096 ||
        !r.read(kind) || kind != U32(external) || (external && count != 1)) return false;
    std::vector<Cut> pending(count);
    std::set<U64> keys;
    for (auto& c : pending)
    {
        U32 n;
        if (!r.read(c.hash) || !keys.insert(c.hash).second || !r.read(c.vertices) ||
            !r.read(c.triangles) || !r.read(n) || !n || n > c.triangles || n > 65535 ||
            c.vertices > 65535 || (external ? n != c.triangles : (magic == 0x314d4448 && c.vertices + n > 65535))) return false;
        for (U32 j = 0; j < n; ++j)
        {
            U32 id;
            if (!r.read(id) || id >= c.triangles || (j && id <= c.ids.back())) return false;
            c.ids.push_back(id);
            if (!external && magic == 0x314d4448 && !r.read(c.centers.emplace_back())) return false;
        }
        if (magic == 0x324d4448)
        {
            U32 groups;
            if (!r.read(groups) || !groups || groups > 256) return false;
            for (U32 g=0; g<groups; ++g)
            {
                auto& batch=c.batches.emplace_back();
                U32 length, nv, ni;
                if (!r.read(length) || length > 240 || length > r.bytes.size()) return false;
                batch.texture.assign(reinterpret_cast<const char*>(r.bytes.data()),length);
                r.bytes=r.bytes.subspan(length);
                if (batch.texture.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-.\\") != std::string::npos ||
                    batch.texture.find("..") != std::string::npos || !r.read(nv) || !nv || nv>65535 ||
                    !r.read(ni) || !ni || ni%3 || size_t(nv)*32 + size_t(ni)*2 > r.bytes.size()) return false;
                auto& part=batch.mesh;
                part.vertices.resize(nv);
                part.indices.resize(ni);
                for (auto& v:part.vertices)
                {
                    if (!r.read(v)) return false;
                    for (auto x:v.position) if (!std::isfinite(x)) return false;
                }
                for (auto& i:part.indices) if (!r.read(i) || i>=nv) return false;
            }
        }
    }
    U64 checksum;
    if (!r.read(checksum) || !r.bytes.empty() || Hash(data.data(), data.size()-8) != checksum) return false;
    result.swap(pending);
    return true;
}

using Tri = std::array<Vec3,3>;
inline Tri Face(const Part& p, size_t i)
{
    return {p.vertices[p.indices[3*i]].position, p.vertices[p.indices[3*i+1]].position,
            p.vertices[p.indices[3*i+2]].position};
}
struct Region
{
    std::vector<Tri> original, replacement;
};
const std::vector<Region>& Regions();

inline Vec3 Sub(Vec3 a, Vec3 b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
inline Vec3 Cross(Vec3 a, Vec3 b)
{
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
inline float Dot(Vec3 a, Vec3 b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
inline Vec3 Normal(const Tri& t) { return Cross(Sub(t[1],t[0]),Sub(t[2],t[0])); }

inline bool Overlap(const Cut& a, const Cut& b)
{
    if (a.hash != b.hash) return false;
    for (auto i : a.ids)
        if (std::binary_search(b.ids.begin(), b.ids.end(), i)) return true;
    return false;
}

// Only references change on the retained triangles. The packed original
// vertices (including the fractional UV bytes and both lmap channels) survive.
inline bool Apply(const Cut& c, const Part& src, U64 hash, Part& out)
{
    if (hash != c.hash || c.vertices != src.vertices.size() || 3ull*c.triangles != src.indices.size() ||
        c.ids.empty() || c.ids.back() >= c.triangles ||
        (!c.centers.empty() && c.centers.size() != c.ids.size()) ||
        src.vertices.size() + c.centers.size() > 65535) return false;
    for (auto i : src.indices)
        if (i >= c.vertices) return false;
    Part next = src;
    next.indices.clear();
    size_t j = 0;
    for (U32 i=0; i<c.triangles; ++i)
    {
        const auto first = src.indices.begin() + 3*i;
        if (j == c.ids.size() || c.ids[j] != i)
        {
            next.indices.insert(next.indices.end(), first, first+3);
            continue;
        }
        const auto face = Face(src,i);
        const auto n = Normal(face);
        const float len2 = Dot(n,n);
        if (!(len2 > 1e-16f) || !std::isfinite(len2)) return false;
        if (!c.centers.empty())
        {
            const auto& v = c.centers[j];
            auto mid = std::uint16_t(next.vertices.size());
            next.vertices.push_back(v);
            for (unsigned k=0; k<3; ++k)
            {
                // Reject inverted, degenerate and displaced exterior seams.
                auto area = Dot(n,Normal({face[k],face[(k+1)%3],v.position})) / len2;
                if (!(area > .001f && area < .999f) ||
                    !(std::abs(Dot(n,Sub(v.position,face[0]))) < .05f*std::sqrt(len2))) return false;
                next.indices.insert(next.indices.end(), {first[k],first[(k+1)%3],mid});
            }
        }
        ++j;
    }
    if (j != c.ids.size()) return false;
    for (const auto& batch:c.batches)
    {
        for (size_t f=0; f<batch.mesh.indices.size()/3; ++f)
        {
            const auto n=Normal(Face(batch.mesh,f));
            if (!(Dot(n,n)>0.f) || !std::isfinite(Dot(n,n))) return false;
        }
        if (!batch.texture.empty()) continue;
        const auto offset=next.vertices.size();
        if (offset+batch.mesh.vertices.size()>65535) return false;
        next.vertices.insert(next.vertices.end(), batch.mesh.vertices.begin(),batch.mesh.vertices.end());
        for (auto idx:batch.mesh.indices) next.indices.push_back(std::uint16_t(offset+idx));
    }
    out = std::move(next);
    return true;
}

// Subtract a coplanar triangle from the tracing copy of CFORM. Keep
// outside pieces at each clipping plane, discard only the final interior.
inline void Subtract(const Tri& src, const Tri& cut, std::vector<Tri>& dst)
{
    Vec3 n=Normal(cut);
    float len=std::sqrt(Dot(n,n));
    for(auto& x:n) x/=len;
    for(auto p:src)
        if(std::abs(Dot(Sub(p,cut[0]),n))>.003f) {dst.push_back(src);return;}
    std::array<Vec3,8> poly{src[0],src[1],src[2]};
    size_t count=3, start=dst.size();
    for(unsigned j=0;j<3;++j)
    {
        const auto axis=Cross(n,Sub(cut[(j+1)%3],cut[j]));
        std::array<Vec3,8> keep{}, outside{};
        size_t in=0,out=0;
        for(size_t i=0;i<count;++i)
        {
            auto a=poly[i], b=poly[(i+1)%count];
            float x=Dot(axis,Sub(a,cut[j])), y=Dot(axis,Sub(b,cut[j]));
            if (x>=0) keep[in++]=a;
            if (x<=0) outside[out++]=a;
            if ((x<0 && y>0)||(x>0 && y<0))
            {
                for(unsigned k=0;k<3;++k) a[k]+=(b[k]-a[k])*(x/(x-y));
                outside[out++]=keep[in++]=a;
            }
        }
        if (in<3) {dst.resize(start);dst.push_back(src);return;}
        for(size_t i=2;i<out;++i)
        {
            Tri tri{outside[0],outside[i-1],outside[i]};
            const auto normal=Normal(tri);
            if (Dot(normal,normal)>1e-16f) dst.push_back(tri);
        }
        poly=keep;
        count=in;
    }
}
}
