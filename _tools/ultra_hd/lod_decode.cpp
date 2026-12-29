// Standalone exporter. Compile only this TU so the offline decoder is the game's decoder.
#include "../../ogsr_engine/Layers/xrRenderVulkan/vk_hd_decor.cpp"
#include <fstream>
#include <iostream>
int main(int argc,char** argv) try {
    if (argc!=3) return 2;
    std::ifstream input(argv[1],std::ios::binary);
    if (!input) return 3;
    VK::HDDecor::Bytes bytes(std::istreambuf_iterator<char>(input),{});
    const auto mesh=VK::HDDecor::decode(argv[1],bytes);
    std::ofstream out(argv[2],std::ios::binary);
    for (const auto& p:mesh.parts) {
        unsigned counts[]={unsigned(p.vertices.size()),unsigned(p.indices.size())};
        out.write((const char*)counts,sizeof(counts));
        out.write((const char*)p.vertices.data(),counts[0]*32);
        out.write((const char*)p.indices.data(),counts[1]*2);
    }
    out.close();
    return out?0:4;
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
