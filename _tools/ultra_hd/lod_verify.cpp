// Build as a standalone C++20 tool. Check the runtime reader and report a
// sampled bidirectional surface distance, separately for each material part.
#include "../../ogsr_engine/Layers/xrRenderVulkan/vk_hd_decor.cpp"
#include "../../ogsr_engine/Layers/xrRenderVulkan/vk_hd_lod.h"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <numeric>

namespace {
using P = std::array<double,3>;
using Face = std::array<P,3>;
using Faces = std::vector<Face>;
using VK::HDDecor::Bytes;

P operator+(P a,P b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
P operator-(P a,P b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
P operator*(P a,double t) { return {a[0]*t,a[1]*t,a[2]*t}; }
double dot(P a,P b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
double sq(P a) { return dot(a,a); }

double distance2(P p,const Face& f) {
    P x=f[1]-f[0],y=f[2]-f[0],r=p-f[0];
    const double xx=sq(x),yy=sq(y),xy=dot(x,y),det=xx*yy-xy*xy;
    if (det>0) {
        const double u=(dot(r,x)*yy-dot(r,y)*xy)/det;
        const double v=(dot(r,y)*xx-dot(r,x)*xy)/det;
        if (u>=0 && v>=0 && u+v<=1) return sq(r-x*u-y*v);
    }
    double best=sq(r);
    for (int i=0;i<3;++i) {
        const P d=f[(i+1)%3]-f[i],w=p-f[i];
        if (sq(d)>0) best=std::min(best,sq(w-d*std::clamp(dot(w,d)/sq(d),0.,1.)));
    }
    return best;
}

struct Index {
    struct Node { P lo,hi; size_t start,end,left=0,right=0; };
    Faces faces;
    std::vector<Node> nodes;

    size_t build(size_t a,size_t b) {
        Node n{faces[a][0],faces[a][0],a,b};
        for (auto i=a;i<b;++i) for (P p:faces[i]) for (int k=0;k<3;++k) {
            n.lo[k]=std::min(n.lo[k],p[k]);
            n.hi[k]=std::max(n.hi[k],p[k]);
        }
        if (b-a>8) {
            const P span=n.hi-n.lo;
            const auto axis=std::max_element(span.begin(),span.end())-span.begin();
            const auto mid=(a+b)/2;
            auto center=[axis](const Face& f){return f[0][axis]+f[1][axis]+f[2][axis];};
            std::nth_element(faces.begin()+a,faces.begin()+mid,faces.begin()+b,
                [&](const Face& f,const Face& g){return center(f)<center(g);});
            n.left=build(a,mid);
            n.right=build(mid,b);
        }
        nodes.push_back(n);
        return nodes.size()-1;
    }
    Index(const VK::HDDecor::Part& part,const std::vector<uint16_t>& ids) {
        if (ids.empty() || ids.size()%3) throw std::runtime_error("empty or partial triangle");
        for (size_t i=0;i<ids.size();i+=3) {
            Face f;
            for (int j=0;j<3;++j) {
                auto p=part.vertices.at(ids[i+j]).position;
                f[j]={p[0],p[1],p[2]};
            }
            faces.push_back(f);
        }
        build(0,faces.size());
    }
    double lower(P p,size_t id) const {
        const auto& n=nodes[id];
        P q;
        for (int i=0;i<3;++i) q[i]=std::clamp(p[i],n.lo[i],n.hi[i]);
        return sq(q-p);
    }
    double nearest(P p,size_t id,double best) const {
        const auto& n=nodes[id];
        if (!n.right) {
            for (size_t i=n.start;i<n.end;++i) best=std::min(best,distance2(p,faces[i]));
        } else {
            auto a=n.left,b=n.right;
            if (lower(p,b)<lower(p,a)) std::swap(a,b);
            if (lower(p,a)<best) best=nearest(p,a,best);
            if (lower(p,b)<best) best=nearest(p,b,best);
        }
        return best;
    }
    double sample(const Index& src) const {
        double worst=0;
        for (const auto& f:src.faces) {
            for (int i=0;i<3;++i) {
                worst=std::max(worst,nearest(f[i],nodes.size()-1,1e100));
                worst=std::max(worst,nearest((f[i]+f[(i+1)%3])*.5,nodes.size()-1,1e100));
            }
            worst=std::max(worst,nearest((f[0]+f[1]+f[2])*(1./3),nodes.size()-1,1e100));
        }
        return std::sqrt(worst);
    }
};
Bytes readFile(const char* name) {
    std::ifstream in(name,std::ios::binary);
    if (!in) throw std::runtime_error(name);
    return Bytes(std::istreambuf_iterator<char>(in),{});
}
}

int main(int argc,char** argv) try {
    if (argc!=3) return 2;
    auto src=readFile(argv[1]),file=readFile(argv[2]);
    auto mesh=VK::HDDecor::decode(argv[1],src);
    VK::HDDecor::Levels levels;
    if (!VK::HDDecor::ParseLevels(file,src,mesh,levels)) throw std::runtime_error("invalid sidecar");
    double size=0;
    for (int j=0;j<3;++j) size+=std::pow(mesh.high[j]-mesh.low[j],2.);
    size=std::sqrt(size);
    if (!(size>0)) return 3;
    for (unsigned l=0;l<3 && !levels.parts.at(0)[l].empty();++l) {
        double a=0,b=0;
        for (size_t i=0;i<mesh.parts.size();++i) {
            const auto& p=mesh.parts[i];
            const auto& ids=levels.parts[i][l];
            if (ids==p.indices) continue;
            Index full(p,p.indices),low(p,ids);
            a=std::max(a,low.sample(full));
            b=std::max(b,full.sample(low));
        }
        // At the return threshold this level can occupy 110% of nominal diameter.
        std::cout<<l+1<<','<<100*a<<','<<100*b<<','<<1.10*levels.pixels[l]*std::max(a,b)/size<<'\n';
    }
    return 0;
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
