// Layered rigid surface profiles 9..13:
// 9 planks, 10 wainscot, 11 wallpaper + trim atlas, 12 linen, 13 zinc.
// Diffuse alpha = BC3 height (.60..1), bump R = gloss, A/B/G = normal.
// Coverage uses both these texture masks and baked vertex masks.
struct SurfaceLayer {
    vec3 colour;
    vec3 normal;
    float rough;
    float metal;
    float reflectance;
    float height;
};

// Alpha is GGX slope roughness. Mix there instead of mixing shininess.
// Height only biases partial coverage, preserving fully bare/covered areas.
void layOver(inout SurfaceLayer a, SurfaceLayer b, float coverage, float relief)
{
    float c = clamp(coverage, 0.0, 1.0);
    float w = clamp(c + c*(1.0-c)*(b.height-a.height)*relief, 0.0, 1.0);
    a.colour = mix(a.colour,b.colour,w);
    a.normal = normalize(mix(a.normal,b.normal,w));
    a.rough = sqrt(mix(a.rough*a.rough,b.rough*b.rough,w));
    a.metal = mix(a.metal,b.metal,w);
    a.reflectance = mix(a.reflectance,b.reflectance,w);
    a.height = mix(a.height,b.height,w);
}

vec3 surfaceNormal(mat3 frame,vec4 texel,float scale)
{
    vec3 n = texel.wzy*2.0-1.0;
    if(n.z < .04) return frame[2];
    return normalize(frame*vec3(n.xy*scale,max(.39,n.z)));
}

// The upper half retains the original BC3 normal/gloss mip blocks.
// Wrap before scaling and take gradients before fract to avoid mip seams.
vec4 surfaceBump(vec2 st, bool atlas)
{
    vec2 dx = dFdx(st), dy = dFdy(st);
    if (!atlas) return texture(uTexBumpN,st,L.spot_flash.z);
    vec2 scale = vec2(1,.5)*exp2(L.spot_flash.z);
    return textureGrad(uTexBumpN,vec2(st.x,clamp(fract(st.y),.012,.988)*.5),
                       dx*scale,dy*scale);
}

SurfaceLayer surfaceStack(int id, vec3 p, vec3 ng, vec2 uv, vec4 albedo)
{
    ivec2 dims = textureSize(uTexBumpN,0);
    bool atlas = id==9 && dims.y==2*dims.x;
    vec4 bump = surfaceBump(uv,atlas);
    // A second, differently scaled sample supplies independent fine normals.
    vec4 fine = surfaceBump(uv*3.73+vec2(.11,.27),atlas);
    mat3 frame = bumpFrame(ng,v_wpos,uv);
    vec3 fibre = surfaceNormal(frame,bump,.87);
    vec3 powder = surfaceNormal(frame,fine,.43);
    float h = clamp((albedo.a-.60)*2.5,0.0,1.0);
    float gloss = bump.r;
    float broad = surfaceNoise(p*3.28);
    float mottling = surfaceNoise(p*19.7);
    float aa = 1.0-smoothstep(.004,.018,length(fwidth(p)));
    float grain = mix(.5,surfaceNoise(p*137.0),aa);
    float spots = .42*broad+.32*mottling+.26*grain;
    float cavity = 1.0-smoothstep(.25,.63,h);
    float above = max(ng.y,0.0);
    float edge = v_marks.x;
    float foot = v_marks.y;
    float joint = v_marks.z;
    float floorContact = v_deposits.x;
    float contact = max(joint,foot*(1.0-above));
    float damp = foot*edge;
    float dust = .08;
    vec3 src = albedo.rgb;
    SurfaceLayer m = SurfaceLayer(src,fibre,.78-.24*gloss,0.,.037,h);
    if(id==9 || id==10) {
        bool floorBoard = id==9;
        float seam = 1.0-smoothstep(.045,.14,min(fract(uv.x*8.),1.0-fract(uv.x*8.)));
        float traffic = floorBoard ? v_marks.w : 0.;
        // Exposed dry fibres below remnants of finish and worn paint.
        m.colour *= vec3(1.04,.996,.925);
        m.rough = .84-.08*gloss;
        float remnant = smoothstep(.37,.67,spots+.18*(h-.5)-.12*seam-.14*traffic);
        vec3 coat = floorBoard ? src*vec3(.83,.80,.76) :
            mix(src*vec3(.83,.89,.85),vec3(.30,.289,.242),.28);
        layOver(m,SurfaceLayer(coat,normalize(ng+fibre),.53-.14*gloss,0.,.048,.67),
                remnant*(floorBoard?.77:.87),1.45);
        if(floorBoard) {
            float burnish = traffic*smoothstep(.39,.80,h+.18*grain);
            layOver(m,SurfaceLayer(src*vec3(1.045,1.01,.965),normalize(ng+fibre),.42,0.,.041,h),burnish*.61,.6);
            // Optional projected debris mask. A stores protected coverage.
            vec4 trace = vec4(0.);
            if (atlas && pc.projection.x != 0.) {
                vec2 floorUV = p.xz * pc.projection.xy + pc.projection.zw;
                trace = texture(uTexBumpN,floorUV);
                float loose = max(trace.r,max(trace.g,trace.b));
                float clump = smoothstep(.24,.82,.48*grain+.32*mottling+.2*broad+.23*cavity);
                floorContact = max(trace.a,loose*(.36+.54*clump));
                vec3 earth = mix(vec3(.135,.095,.064),vec3(.19,.134,.058),trace.b);
                layOver(m,SurfaceLayer(earth,powder,.96,0.,.029,.43),
                         loose*(.13+.54*clump),1.45);
                float chips = trace.r*smoothstep(.50,.84,.61*grain+.39*mottling+.17*cavity);
                layOver(m,SurfaceLayer(vec3(.54,.486,.385),powder,.94,0.,.033,.64),
                         .72*chips,1.35);
                // The occupied area collects less powder than its outer lip.
                m.rough = mix(m.rough,.93,trace.a*.68);
            }
            contact = max(edge*.76,floorContact);
            if (pc.projection.x != 0.) damp = max(damp,.55*v_deposits.y);
            else m.colour *= mix(vec3(1.), vec3(.61,.61,.61), v_deposits.y);
            dust = (.10+.49*edge+.39*floorContact+.26*seam-.22*traffic)
                  *(1.-.86*trace.a);
        } else {
            contact = max(contact,.47*seam);
            damp = max(foot*.79,joint*.4);
            dust = .11+.46*joint+.32*above;
        }
    } else if(id==11) {
        // Lower atlas strip is painted frame stock, never wallpaper.
        if(uv.y>.76) {
            float chips = smoothstep(.34,.63,.45*spots+.36*cavity+.36*(1.-src.g));
            m.colour = src*vec3(1.06,1.04,.995);
            m.rough = .48+.10*(1.-gloss);
            layOver(m,SurfaceLayer(src*vec3(.73,.565,.40),normalize(fibre+.38*(powder-ng)),.84,0.,.035,.34),chips,1.);
            dust = .10+.48*above;
        } else {
            m.rough = .90;
            m.normal = normalize(ng+fibre);
            float fade = smoothstep(.48,.73,spots+.1*cavity);
            layOver(m,SurfaceLayer(mix(src,vec3(.32,.268,.18),.28),powder,.96,0.,.031,.43),fade*.65,1.);
            float streak = surfaceNoise(p*vec3(21.,1.2,21.));
            damp = max(joint*.77,v_deposits.w*streak);
            dust = .04+.23*joint;
        }
    } else if(id==12) {
        // Flatten yarns down the centre, preserve the raised weave at folds.
        float crushed = v_marks.w*(.34+.60*spots);
        // Warped selvedges, crossed yarn bundles and faded woven borders.
        float hem = min(uv.y,1.-uv.y);
        float band = abs(hem-.087+.002*sin(uv.x*37.));
        float line = 1.-smoothstep(.005,.010,min(band,abs(band-.027)));
        vec2 thread = uv*vec2(76.,58.)+vec2(.22*sin(uv.y*51.),.16*sin(uv.x*47.));
        float lint = sin(6.283185*thread.x)*cos(6.283185*thread.y);
        float detail = 1.-smoothstep(.21,.58,max(fwidth(thread.x),fwidth(thread.y)));
        float nap = .5+.5*lint*detail;
        src *= vec3(1.12,1.115,1.105)*(.76+.39*nap+.17*(mottling-.5));
        src *= mix(vec3(1),vec3(.76,.52,.41),line*.79);
        m.colour = src;
        m.normal = normalize(fibre+(powder-ng)*(.14+.36*nap));
        m.rough = .96; m.reflectance = .026;
        layOver(m,SurfaceLayer(src*vec3(.77,.74,.71),normalize(ng+fibre),.77,0.,.03,h),crushed,0.);
        contact = v_deposits.x;
        dust = .18+.46*cavity;
        damp = .15*contact;
    } else {
        // The zinc atlas stores exposed plating in gloss; iron oxide is dielectric.
        float oxide = smoothstep(.12,.41,.52-gloss+.52*(src.r-src.b)+.09*(grain-.5));
        m.metal = .92;
        m.rough = .41-.16*gloss;
        m.colour = mix(src,vec3(.66,.695,.715),.40);
        // Chalky zinc carbonate covers most of an old pail except rubbed ridges.
        float bloom = smoothstep(.10,.62,spots+.23*cavity-.14*h);
        layOver(m,SurfaceLayer(mix(src,vec3(.60,.63,.62),.24),powder,.78,0.,.038,.55),bloom,1.);
        layOver(m,SurfaceLayer(src*vec3(1.07,.91,.78),normalize(fibre+.49*(powder-ng)),.88,0.,.041,.62),oxide,1.3);
        contact = 1.-smoothstep(.01,.073,p.y);
        dust = .04+.38*above;
        damp = contact*.58;
    }
    // Deposits gather in recesses; underlying damp darkens and smooths the surface.
    float soil = contact*smoothstep(.23,.78,spots+.22*cavity);
    layOver(m,SurfaceLayer(src*vec3(.48,.395,.29),powder,.94,0.,.032,.47),soil*.86,1.1);
    float moisture = damp*smoothstep(.22,.74,spots+.16*cavity);
    layOver(m,SurfaceLayer(m.colour*vec3(.61,.645,.66),normalize(2.*ng+m.normal),.31,0.,.026,.56),moisture*.73,.8);
    float chalk = max(0.,dust)*smoothstep(.33,.85,.6*grain+.4*mottling+.22*cavity)*(1.-moisture);
    layOver(m,SurfaceLayer(vec3(.353,.303,.233)*(.74+.44*grain),powder,.97,0.,.03,.58),chalk*.84,1.7);
    return m;
}
