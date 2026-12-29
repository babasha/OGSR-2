// Thin-sheet approximation. Pigment & optical thickness from the leaf itself.
// Reflected front diffuse and transmitted back diffuse share incident sunlight.
vec3 leafFilter(vec3 color) {
    float peak=max(max(color.r,color.g),color.b);
    vec3 pigment=color/max(peak,.001);
    float green=smoothstep(.03,.32,pigment.g-pigment.b);
    return mix(vec3(.08,.056,.035), vec3(.14,.31,.095)*sqrt(pigment),green)
         * sqrt(peak/(peak+.12));
}

vec3 thinScatter(vec3 color,float nl,float back,float snow) {
    float wrap=clamp((.24-nl)/1.24,0.,1.);
    float forward=pow(clamp(back,0.,1.),4.);
    return leafFilter(color)*wrap*(.27+.73*forward)*(1.-clamp(snow,0.,1.));
}
