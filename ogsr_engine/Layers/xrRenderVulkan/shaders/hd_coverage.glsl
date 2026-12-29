#ifdef WORLD_BINDLESS
#extension GL_EXT_nonuniform_qualifier : require
layout(set=HD_SET,binding=0) uniform sampler2D textures[];
#define HD_DIFFUSE textures[nonuniformEXT(material*5u)]
#else
layout(set=HD_SET,binding=0) uniform sampler2D HD_DIFFUSE;
#endif
layout(location=0) in vec2 vUV;
layout(location=1) flat in uint material;
void coverage()
{
    // OGF def_aref threshold used by the colour pipeline.
    if (texture(HD_DIFFUSE,vUV).a < 200./255.) discard;
}
