#version 450
layout(location=2) in vec2 lmap;
layout(location=3) in vec3 p;
layout(location=4) in vec3 referenceN;
layout(set=0,binding=2) uniform sampler2D sky;
layout(location=0) out vec4 result;
void main(){
    vec3 n=normalize(cross(dFdx(p),dFdy(p)));
    if(dot(n,referenceN)<0.) n=-n;
    float hemi=dot(texture(sky,lmap).rgb,vec3(1./3.));
    result=vec4(.5+.5*n,.30+.45*clamp(hemi,0.,1.));
}
