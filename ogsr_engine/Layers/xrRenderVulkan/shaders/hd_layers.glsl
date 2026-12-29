// HDR colour is linear. The base atlas keeps the model's original UVs.
// All secondary maps tile in metres relative to the same local UV chart.
struct HDMaterial {
    uvec4 textures;    // base, normal, ORM, relief
    uvec4 control;     // wear (ORM alpha), enabled layers, emissive, reserved
    vec4 response;     // roughness, metalness, height metres, dirt
    vec4 layers;       // wear, dust, moisture, damage
    vec4 metric;       // metres per repeat
};
const uint HD_WEAR=1u, HD_DUST=2u, HD_DIRT=4u, HD_MOISTURE=8u, HD_DAMAGE=16u;

// Shared between the forward pass and diffuse ray hits. The caller chooses
// the footprint, the oriented normal and the mip level.
void hdLayers(HDMaterial m, uint key, float up, vec4 relief, vec4 orm, vec4 shape,
              inout vec3 colour, inout float rough, inout float metal)
{
    uint bits=m.control.y;
        float seed=float((key>>8u)&65535u)/65535.;
        float pit=1.-orm.r;
        rough+=orm.g-.5;
        metal*=orm.b;
        if ((bits&HD_WEAR)!=0u) {
            float w=shape.x*m.layers.x*orm.a*smoothstep(.28,.82,relief.x);
            colour=mix(colour,mix(vec3(.32,.26,.18),vec3(.46),metal),w);
            rough=mix(rough,.49,w);
        }
        if ((bits&HD_DUST)!=0u) {
            float dust=shape.z*m.layers.y*up*up*mix(.55,1.,seed)*(.55+.45*orm.a);
            colour=mix(colour,vec3(.24,.205,.16),dust);
            metal*=1.-dust;
            rough=mix(rough,.94,dust);
        }
        if ((bits&HD_DIRT)!=0u) {
            float dirt=shape.y*m.response.w*clamp(pit+.6*(1.-relief.w),0.,1.);
            colour=mix(colour,vec3(.055,.038,.021),dirt);
            metal*=1.-dirt;
            rough=mix(rough,.91,dirt);
        }
        if ((bits&HD_MOISTURE)!=0u) {
            float wet=shape.w*m.layers.z*(.3+.7*up)*(1.-relief.w)*(.65+.35*seed);
            colour*=1.-.28*wet*(1.-metal);
            rough=mix(rough,.16,wet);
        }
        if ((bits&HD_DAMAGE)!=0u) {
            float chip=shape.x*m.layers.w*orm.a*(1.-smoothstep(.2,.48,relief.x));
            colour=mix(colour,vec3(.14,.09,.05),chip);
            metal*=1.-chip;
            rough=mix(rough,.85,chip);
        }
}
