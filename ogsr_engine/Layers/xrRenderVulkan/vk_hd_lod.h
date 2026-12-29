#pragma once
#include "vk_hd_decor.h"
#include <cmath>
#include <cstring>
#include <span>

namespace VK::HDDecor {
struct Levels {
    std::array<float,4> pixels{};
    using Bands=std::array<std::vector<std::uint16_t>,3>;
    std::vector<Bands> parts;
};
using LodBlock=std::span<const std::uint8_t>;
inline std::uint32_t LodCRC(LodBlock data) {
    static constexpr auto table=[] {
        std::array<std::uint32_t,256> out{};
        for (unsigned n=0;n<256;++n) {
            unsigned v=n;
            for (unsigned j=0;j<8;++j) v=(v>>1)^((v&1)?0xedb88320u:0);
            out[n]=v;
        }
        return out;
    }();
    unsigned crc=~0u;
    for (auto byte:data) crc=(crc>>8)^table[(crc^byte)&255];
    return ~crc;
}

// Publish only complete, source-matched chains. An absent or corrupt sidecar
// cannot invalidate the full geometry, the original sky stream or its RT proxy.
inline bool ParseLevels(LodBlock bytes,LodBlock source,const Mesh& mesh,Levels& result) {
    if (bytes.size()<36 || bytes.size()>MaxMesh || memcmp(bytes.data(),"HDI1",4)) return false;
    std::uint32_t check;
    memcpy(&check,bytes.data()+bytes.size()-4,4);
    bytes=bytes.first(bytes.size()-4);
    if (LodCRC(bytes)!=check) return false;
    auto next=[&]() {
        std::uint32_t value=0;
        if (bytes.size()>=4) {memcpy(&value,bytes.data(),4); bytes=bytes.subspan(4);}
        return value;
    };
    next();
    if (next()!=LodCRC(source) || next()!=mesh.parts.size()) return false;
    const unsigned count=next();
    if (!count || count>4) return false;
    Levels tmp;
    memcpy(tmp.pixels.data(),bytes.data(),16);
    bytes=bytes.subspan(16);
    for (unsigned j=0;j<4;++j) {
        float t=tmp.pixels[j];
        if (!std::isfinite(t) || t<0 || (j>=count && t!=0) || (j && j<count && t>=tmp.pixels[j-1])) return false;
    }
    for (const auto& part:mesh.parts) {
        if (bytes.size()<8 || next()!=part.vertices.size() || next()!=part.indices.size()) return false;
        auto& bands=tmp.parts.emplace_back();
        for (unsigned j=1;j<count;++j) {
            const unsigned n=next();
            if (!n || n%3 || n>part.indices.size() || n>bytes.size()/2) return false;
            auto& indices=bands[j-1];
            indices.resize(n);
            memcpy(indices.data(),bytes.data(),2*n);
            bytes=bytes.subspan(2*n);
            for (auto id:indices) if (id>=part.vertices.size()) return false;
        }
    }
    if (!bytes.empty()) return false;
    result=std::move(tmp);
    return true;
}
} // namespace VK::HDDecor
