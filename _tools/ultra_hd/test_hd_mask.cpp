// Standalone CPU checks. Compile with C++20 and vk_hd_decor.cpp.
#include "vk_hd_mask.h"
#include <cassert>
#include <iostream>
using namespace VK::HDDecor;

int main()
{
    using namespace Mask;
    Part src;
    src.vertices.resize(4);
    src.vertices[0].position = {0,0,0};
    src.vertices[1].position = {1,0,0};
    src.vertices[2].position = {1,1,1};
    src.vertices[3].position = {0,1,1};
    src.vertices[2].lightmap[1] = -321;
    src.vertices[3].uv[0] = 512;
    src.indices = {0,1,2,2,3,0};
    const auto hash = Fingerprint("wall","lm",src);
    Cut c{hash,4,2,{0},{}};
    Vertex center{};
    center.position = {.66f,.33f,.33f};
    c.centers.push_back(center);
    Part output;
    assert(Apply(c,src,hash,output));
    assert(output.indices.size()==12 && output.vertices.size()==5);
    assert(!std::memcmp(output.vertices.data(),src.vertices.data(),4*sizeof(Vertex)));
    assert(std::equal(output.indices.end()-3,output.indices.end(),src.indices.begin()+3));
    auto changed = src;
    ++changed.vertices[3].uv[0];
    assert(!Apply(c,changed,Fingerprint("wall","lm",changed),output));
    assert(Overlap(c,c));
    Cut other{hash,4,2,{1},{}};
    assert(!Overlap(c,other));
    Cut all{hash,4,2,{0,1},{}};
    assert(Overlap(all,other));
    assert(Apply(all,src,hash,output) && output.indices.empty());
    auto broken=src;
    broken.indices[1]=0;
    assert(!Apply(c,broken,hash,output));
    c.centers[0].position=src.vertices[0].position;
    assert(!Apply(c,src,hash,output));
    Bytes raw;
    auto append=[&](auto item) {
        auto p=reinterpret_cast<const std::uint8_t*>(&item);
        raw.insert(raw.end(),p,p+sizeof(item));
    };
    append(0x314d4448u);append(1u);append(1u);append(hash);
    append(4u);append(2u);append(2u);append(0u);append(1u);
    append(Hash(raw.data(),raw.size()));
    std::vector<Cut> decoded;
    assert(Decode(raw,true,decoded) && decoded.size()==1);
    raw[16]^=1;
    assert(!Decode(raw,true,decoded));
    raw.pop_back();
    assert(!Decode(raw,true,decoded));
    raw.clear();
    append(0x324d4448u); append(1u); append(0u); append(hash);
    append(4u); append(2u); append(1u); append(0u);
    append(1u); append(0u); append(3u); append(3u);
    for (unsigned i=0;i<3;++i) append(src.vertices[i]);
    for (std::uint16_t i=0;i<3;++i) append(i);
    append(Hash(raw.data(),raw.size()));
    assert(Decode(raw,false,decoded));
    assert(!Decode(raw,true,decoded));
    assert(Apply(decoded.front(),src,hash,output));
    assert(output.indices==std::vector<std::uint16_t>({2,3,0,4,5,6}));
    assert(!std::memcmp(src.vertices.data(),output.vertices.data(),4*sizeof(Vertex)));
    assert(!Apply(decoded.front(),src,hash^1,output));
    raw.back()^=1;
    assert(!Decode(raw,false,decoded));
    std::vector<Tri> remain;
    Subtract(Face(src,0),Face(src,0),remain);
    assert(remain.empty());
    Tri clip=Face(src,0);
    clip[1]={.5f,0,0};
    Subtract(Face(src,0),clip,remain);
    float area=0;
    for (auto& f:remain) area+=std::sqrt(Dot(Normal(f),Normal(f)));
    assert(std::abs(area-std::sqrt(.5f))<1e-5f);
    Instance overlay;
    overlay.mode=Placement::Overlay;
    overlay.castShadow=false;
    overlay.overlayNormal={0,0,1};
    Mesh mesh,prepared;
    mesh.parts.push_back(src);
    assert(!Prepare(overlay,mesh,nullptr,prepared));
    for(auto& v:mesh.parts[0].vertices) v.position[2]=.005f;
    assert(Prepare(overlay,mesh,nullptr,prepared));
    std::cout<<"PASS partial, inclined, unchanged remainder, hash, overlap, empty, degenerate, checksum, truncation, CFORM clip, overlay\n";
}
