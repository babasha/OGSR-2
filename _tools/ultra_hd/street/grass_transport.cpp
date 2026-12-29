// Standalone CPU baker. Build on the bench: cl /O2 /openmp /EHsc /LD grass_transport.cpp
// The volume and triangle reference use the same geometry, directions and ranges.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
#include <cstdint>
namespace {
struct P {
    float x,y,z;
    float operator[](int i) const { return i==0?x:i==1?y:z; }
    P operator+(P a) const {return {x+a.x,y+a.y,z+a.z};}
    P operator-(P a) const {return {x-a.x,y-a.y,z-a.z};}
    P operator*(float k) const {return {x*k,y*k,z*k};}
};
P cross(P a,P b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
float dot(P a,P b){return a.x*b.x+a.y*b.y+a.z*b.z;}
P unit(P a){return a*(1.f/sqrtf(dot(a,a)));}
struct Vertex {P p; float u,v,atlas;};
struct Face {int a,b,c;};
struct Box {
    P lo{1e6f,1e6f,1e6f},hi{-1e6f,-1e6f,-1e6f};
    void add(P a){
        lo={std::min(lo.x,a.x),std::min(lo.y,a.y),std::min(lo.z,a.z)};
        hi={std::max(hi.x,a.x),std::max(hi.y,a.y),std::max(hi.z,a.z)};
    }
    bool intersects(P o,P inv,float limit) const {
        float start=.001f;
        for(int i=0;i<3;++i){
            float a=(lo[i]-o[i])*inv[i],b=(hi[i]-o[i])*inv[i];
            start=std::max(start,std::min(a,b));limit=std::min(limit,std::max(a,b));
        }
        return start<=limit;
    }
};
struct Node:Box {int begin,end,right;};
struct Scene {
    const Vertex* v;
    const uint8_t* alpha;
    std::vector<Face> faces;
    std::vector<Node> nodes;
    bool covered(Face f,float b,float c) const {
        const auto &p=v[f.a], &q=v[f.b], &r=v[f.c];
        const int x=int(2048*(p.u*(1-b-c)+q.u*b+r.u*c));
        const int y=int(2048*(p.v*(1-b-c)+q.v*b+r.v*c));
        return alpha[(int(p.atlas)*2048+y)*2048+x]>=57; // RT preset alpha ref .22
    }
    int build(int first,int end){
        int index=int(nodes.size());
        Node n{};
        for(int j=first;j<end;++j){
            Face f=faces[j]; n.add(v[f.a].p);n.add(v[f.b].p);n.add(v[f.c].p);
        }
        n.begin=first;n.end=end;nodes.push_back(n);
        if(end-first>6){
            P extent=n.hi-n.lo;
            int axis=extent.x>extent.y?0:1;if(extent.z>extent[axis])axis=2;
            int mid=(first+end)/2;
            auto sum=[&](Face t){return v[t.a].p[axis]+v[t.b].p[axis]+v[t.c].p[axis];};
            std::nth_element(faces.begin()+first,faces.begin()+mid,faces.begin()+end,
                [&](Face a,Face b){return sum(a)<sum(b);});
            build(first,mid);
            int right=build(mid,end);nodes[index].right=right;
        }
        return index;
    }
    bool blocked(int k,P o,P d,P inv,float limit) const {
        const Node& n=nodes[k];
        if(!n.intersects(o,inv,limit))return false;
        if(n.right)return blocked(k+1,o,d,inv,limit)||blocked(n.right,o,d,inv,limit);
        for(int i=n.begin;i<n.end;++i){
            Face f=faces[i];
            P a=v[f.a].p,e=v[f.b].p-a,g=v[f.c].p-a,h=cross(d,g);
            float det=dot(e,h); if(fabsf(det)<1e-12f)continue;
            P s=o-a;
            float b=dot(s,h)/det;if(b<0||b>1)continue;
            P q=cross(s,e);float c=dot(d,q)/det;if(c<0||b+c>1)continue;
            float t=dot(g,q)/det;
            if(t>.001f&&t<limit&&covered(f,b,c))return true;
        }
        return false;
    }
};

// Projected leaf area per cell. Retain the second moment of orientation,
// so edge-on leaves occlude less. X,Y,Z are metres throughout the baker.
struct Cell {
    float area,xx,yy,zz,xy,xz,yz;
    void add(P n,float a){
        area+=a;xx+=a*n.x*n.x;yy+=a*n.y*n.y;zz+=a*n.z*n.z;
        xy+=a*n.x*n.y;xz+=a*n.x*n.z;yz+=a*n.y*n.z;
    }
    float projected(P d)const{
        float m=xx*d.x*d.x+yy*d.y*d.y+zz*d.z*d.z+2*(xy*d.x*d.y+xz*d.x*d.z+yz*d.y*d.z);
        return sqrtf(std::max(0.f,m*area));
    }
};
struct Volume {
    static constexpr float step=.02f;
    P base;
    int nx,ny,nz;
    std::vector<Cell> cells;
    int index(P p) const {
        P q=(p-base)*(1.f/step);
        if(q.x<0||q.y<0||q.z<0||q.x>=nx||q.y>=ny||q.z>=nz)return -1;
        return int(q.x)+nx*(int(q.z)+nz*int(q.y));
    }
    bool fill(const Scene& s){
        base=s.nodes[0].lo-P{step,step,step};
        P size=(s.nodes[0].hi-base)*(1.f/step);
        nx=int(size.x)+2;ny=int(size.y)+2;nz=int(size.z)+2;
        if(nx<=0||ny<=0||nz<=0||double(nx)*ny*nz>12000000)return false;
        cells.resize(nx*ny*nz);
        for(auto f:s.faces){
            P a=s.v[f.a].p,e=s.v[f.b].p-a,g=s.v[f.c].p-a,n=cross(e,g);
            float area=.5f*sqrtf(dot(n,n));if(area<1e-12f)continue;
            n=n*(.5f/area);
            // Equal-area strata, including narrow and long triangles.
            int count=1+int(2.f*sqrtf(std::max({dot(e,e),dot(g,g),dot(e-g,e-g)}))/step);
            // Wide leaves need area coverage too, not just samples along the longest edge.
            count=std::max(count,int(ceilf(8.f*area/(step*step))));
            for(int j=0;j<count;++j){
                float u=sqrtf((j+.5f)/count),b=u*fmodf(.5f+j*.61803399f,1.f),c=u-b;
                if(!s.covered(f,b,c))continue;
                int at=index(a+e*b+g*c);
                if(at>=0)cells[at].add(n,area/count);
            }
        }
        return true;
    }
    float visibility(P o,P d,float limit) const {
        // Skip the originating half cell. Midpoint quadrature of optical depth.
        float tau=0;
        for(float t=.75f*step;t<limit;t+=.5f*step){
            int i=index(o+d*t);if(i<0)continue;
            if(cells[i].area>0)tau+=cells[i].projected(d)*(.5f/(step*step));
            if(tau>7.f)return 0;
        }
        return expf(-tau);
    }
};
}
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
extern "C" API int transport(int nv,int nf,const Vertex* vertices,const Face* faces,
    const uint8_t* alpha,const P* sun,uint8_t* output){
    if(nv<1||nf<1)return 1;
    for(int i=0;i<nv;i++){
        const auto& v=vertices[i];
        if(!(v.atlas>=0&&v.atlas<6&&v.u>=0&&v.u<1&&v.v>=0&&v.v<1&&dot(v.p,v.p)<1e8f))return 1;
    }
    for(int i=0;i<nf;i++) {
        const auto& f=faces[i];
        if(std::min({f.a,f.b,f.c})<0 || std::max({f.a,f.b,f.c})>=nv)return 1;
    }
    Scene scene{vertices,alpha};
    scene.faces.assign(faces,faces+nf);scene.build(0,nf);
    Volume vol;if(!vol.fill(scene))return 2;
    constexpr int sky=32,disc=5;
    P dirs[sky+disc];
    P side=unit(cross(*sun,{1,0,0})),up=cross(side,*sun);
    for(int i=0;i<sky+disc;++i){
        float phi=(i+.5f)*2.39996323f;
        if(i<sky){
            float y=sqrtf((i+.5f)/sky),r=sqrtf(1-y*y);
            dirs[i]={r*cosf(phi),y,r*sinf(phi)};
        }else{
            float r=.00465f*sqrtf((i-sky+.5f)/disc);
            dirs[i]=unit(*sun+(side*cosf(phi)+up*sinf(phi))*r);
        }
    }
    #pragma omp parallel for schedule(dynamic,128) num_threads(6)
    for(int j=0;j<nv;j++){
        P o=vertices[j].p;
        float sums[4]={};
        for(int i=0;i<sky+disc;++i){
            P d=dirs[i],inv={1/d.x,1/d.y,1/d.z};
            // VSM handles the rest of the direct path; sky includes nearby clumps.
            int k=i<sky?0:1;float limit=k?.15f:1.1f;
            sums[k]+=vol.visibility(o,d,limit);
            sums[k+2]+=!scene.blocked(0,o,d,inv,limit);
        }
        for(int a=0;a<4;a++)output[4*j+a]=uint8_t(.5f+255*sums[a]/(a%2?disc:sky));
    }
    return 0;
}
