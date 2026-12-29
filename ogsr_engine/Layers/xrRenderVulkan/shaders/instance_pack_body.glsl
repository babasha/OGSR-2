#extension GL_GOOGLE_include_directive : require
#include "draw_cmd.glsl"
layout(local_size_x=64) in;
// Reuse the world's A/B cut, including late retests. Each source group has
// an exact prefix-sum range, so this scans only HD slots, never level entries.
struct Job { uvec4 source; uvec4 batch; uvec4 mesh; };
struct Row { uvec4 i,j,k,c; };
layout(std430,binding=0) readonly buffer Jobs { Job job[]; };
layout(std430,binding=1) readonly buffer Counts { uint counts[]; };
layout(std430,binding=2) readonly buffer Visible { Cmd cmd[]; };
layout(std430,binding=3) readonly buffer Instances { Row src[]; };
layout(std430,binding=4) writeonly buffer OutputRows { Row dst[]; };
layout(std430,binding=5) buffer Draws { Cmd draws[]; };
#ifdef SCREEN_LOD
struct State { vec4 sphere; vec4 threshold; uvec4 history; };
struct Bands { uvec4 start; uvec4 size; uvec4 span; };
layout(std430,binding=6) readonly buffer Selection { State item[]; };
layout(std430,binding=7) readonly buffer Indices { Bands ranges[]; };
#endif
void main()
{
    uint i=gl_GlobalInvocationID.x;
    if(i>=job.length()) return;
    uvec4 s=job[i].source; // WorldGPU group, first entry, local slot, first job
    if(s.z>=counts[s.x] || cmd[s.y+s.z].indexCount==0u) return;
    uint entry=cmd[s.y+s.z].firstInstance & 0xfffffu;
    Job selected=job[s.w+entry-s.y];
    uvec4 b=selected.batch; // source row, batch, first instance, indices
#ifdef SCREEN_LOD
    uint lod=selected.mesh.w==0u ? 0u : item[selected.mesh.w-1u].history.x;
    if (lod>=4u) return;
    Bands bands=ranges[b.y];
    if (lod!=0u) {
        if (bands.size[lod]==0u) return;
        selected.mesh.x=bands.start[lod];
        b.w=bands.size[lod];
    }
    b.y=bands.span.x+lod;
    b.z=bands.span.y+lod*bands.span.z;
#endif
    uint k=atomicAdd(draws[b.y].instanceCount,1u);
    if(k==0u) {
        draws[b.y].indexCount=b.w;
        draws[b.y].firstIndex=selected.mesh.x;
        draws[b.y].vertexOffset=int(selected.mesh.y);
        draws[b.y].firstInstance=b.z;
    }
    Row r=src[b.x];
    r.c.w=selected.mesh.z;
    dst[b.z+k]=r;
}
