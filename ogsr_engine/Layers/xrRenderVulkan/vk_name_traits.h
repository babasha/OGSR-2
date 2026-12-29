#pragma once
// xrRenderVulkan — what the renderer reads off an asset's NAME, in one place.
// Each owner asks once while it loads and keeps the bits; nothing here runs per
// frame. Plain C strings only, so the rules can be checked outside the game.
#include <cstdint>
#include <cstring>
#include <string>

namespace VK { namespace NameTraits {

// Diffuse texture name -> WorldMaterial::nameTraits.
enum Texture : uint16_t
{
    TexMetal      = 1,   // wet response of ray hits; vk_rt_world picks the first
    TexAsphalt    = 2,   // that applies, in this order, and puts a terrain
    TexConcrete   = 4,   // material's own channel between vegetation and soil
    TexVegetation = 8,
    TexSoil       = 16,
    TexGlow       = 32,  // self-lit surface for rays
    TexCloth      = 64,  // character gear atlas whose bump map is read for folds
    TexCharacter  = 128, // everything under act\: skin, cloth and leather of people
    TexBareMetal  = 256, // metal that is not named so; like TexMetal, bare only where the gloss map says so
    TexGlaze      = 512, // glazed ceramic; its gloss map tells the glaze from mortar and chips
    TexNoMetal    = 1024, // named or filed as metal, but the smooth part of the map is something else
};

// Model name -> vkRender_Visual::m_nameTraits.
enum Model : uint8_t
{
    ModelWolf = 16,
    ModelCharacter = 1,  // under actors or monsters
    ModelHud       = 2,
    ModelWeapon    = 4,  // under dynamics\weapons
};

struct Tag { const char* text; uint16_t trait; };

// Substrings of a texture name, any case (written here in lower case). A bare
// "road" says nothing about the material: rail tracks, curbs and a guard rail
// carry it too, so those are listed by what is painted on them.
inline constexpr Tag kTextureTags[] = {
    { "metal", TexMetal }, { "mtl_", TexMetal }, { "iron", TexMetal },
    { "roadborder1", TexMetal }, { "roadborder_2", TexMetal },   // the guard rail; other curbs are concrete
    { "asph", TexAsphalt }, { "asfalt", TexAsphalt }, { "grnd_road", TexAsphalt }, { "create_road", TexAsphalt },
    { "beton", TexConcrete }, { "concrete", TexConcrete }, { "brick", TexConcrete }, { "plita", TexConcrete },
    { "roadblock", TexConcrete }, { "roadborder", TexConcrete },
    { "grass", TexVegetation }, { "leaves", TexVegetation },
    { "mud", TexSoil }, { "ground", TexSoil }, { "grnd", TexSoil }, { "earth", TexSoil },
    { "window_light", TexGlow }, { "windows_light", TexGlow }, { "lamp_light", TexGlow },
    { "glow", TexGlow }, { "light_window", TexGlow },
    { "wpn\\", TexBareMetal },
};

// Glazed tiles and sanitary ware, one whole texture name per line. The game material cannot
// say it: flooring_tile is also paving slabs and rough stone. Every one was looked at and has
// a gloss map with the glaze in it.
inline constexpr const char* kGlazedTextures[] = {
    "crete\\crete_walls_tualgr",      // village stoves
    "crete\\crete_walls_tualgr04",    // village stoves
    "crete\\crete_walls_tualgr03",
    "crete\\crete_walls_tual",
    "crete\\crete_walls_tual_a",
    "crete\\crete_plitka_qllab",
    "crete\\crete_plitka_iov_01",
    "crete\\crete_plitka_1",
    "crete\\crete_plitka1",
    "ston\\ston_plitka_iov_wall_01",
    "ston\\ston_plitka_iov_green",
    "ston\\ston_plitka_pink_iov",
    "prop\\prop_unitaz_old",
    "prop\\prop_umivalnik_01",
};

// Bare metal by the game material of the level or of the model, under a name that does not say
// it. Painted metal stays out: the gloss map shows smooth paint, not the metal under it.
inline constexpr const char* kBareMetalTextures[] = {
    "door\\door_trader", "door\\door_tsidor", "item\\item_energy", "item\\item_pivo",
    "prop\\prop_bidon", "prop\\prop_electroengine_new", "prop\\prop_grate_01", "prop\\prop_tubedetails1",
};

// Concrete with a metal name, and weapon parts whose plastic is as smooth and grey as steel.
inline constexpr const char* kNoMetalTextures[] = {
    "mtl\\mtl_gar_pod_01", "mtl\\mtl_rusted_02",
    "wpn\\fort17", "wpn\\glock17_frame", "wpn\\p90_base", "wpn\\p90_mag", "wpn\\p90_scope",
    "wpn\\wpn_anpeq16a", "wpn\\wpn_laserassault", "wpn\\wpn_mag_5x45_30rnd_black",
    "wpn\\wpn_mag_5x45_45rnd_black", "wpn\\wpn_mag_5x45_60rnd", "wpn\\wpn_mag_saiga12_5rnd",
    "wpn\\wpn_pistolgrip_ar15", "wpn\\wpn_saiga12_foregrip", "wpn\\wpn_saiga12_stock",
    "wpn\\wpn_stec_apb", "wpn\\wpn_stock_ar15", "wpn\\wpn_svu", "wpn\\wpn_svu_upgrade",
};

// act\act_<atlas>[digits and _]. Only known cloth atlases: act also contains
// eyes, masks, weapons and mutants. Any case.
inline constexpr const char* kClothAtlases[] = {
    "backpacks", "ryukzak", "body_stalker", "green_stalker", "muzika", "bandi", "stalker",
    "snaryaga", "sviter", "green_spetruha",
};

inline uint16_t OfTexture(const char* name)
{
    uint16_t traits = 0;
    std::string low(name);
    _strlwr(low.data());
    for (const Tag& tag : kTextureTags)
        if (strstr(low.c_str(), tag.text)) traits |= tag.trait;
    for (const char* glazed : kGlazedTextures)
        if (low == glazed) traits |= TexGlaze;
    for (const char* bare : kBareMetalTextures)
        if (low == bare) traits |= TexBareMetal;
    for (const char* other : kNoMetalTextures)
        if (low == other) traits |= TexNoMetal;
    if (_strnicmp(name, "act\\", 4) == 0 || _strnicmp(name, "act/", 4) == 0)
        traits |= TexCharacter;
    if (_strnicmp(name, "act\\act_", 8) == 0)
    {
        const char* id = name + 8;
        for (const char* atlas : kClothAtlases)
        {
            const size_t len = strlen(atlas);
            if (_strnicmp(id, atlas, len) == 0 && id[len + strspn(id + len, "0123456789_")] == 0)
                traits |= TexCloth;
        }
    }
    return traits;
}

inline uint8_t OfModel(const char* name)
{
    uint8_t traits = 0;
    // Ignores case and leading slashes.
    std::string low(name);
    _strlwr(low.data());
    const char* path = low.c_str();
    while (*path == '\\' || *path == '/') ++path;
    if (!strncmp(path, "actors", 6) || !strncmp(path, "monsters", 8)) traits |= ModelCharacter;
    if (low == "actors\\unic\\npc_wolf" || low == "actors\\unic\\npc_wolf.ogf" ||
        low == "actors/unic/npc_wolf" || low == "actors/unic/npc_wolf.ogf") traits |= ModelWolf;
    if (strstr(path, "hud")) traits |= ModelHud;
    if (strstr(path, "dynamics\\weapons\\") || strstr(path, "dynamics/weapons/")) traits |= ModelWeapon;
    return traits;
}

// Is a model leaf with this OGF shader an additive unlit part (sight marks, lamp
// faces)? `selflight_det*` is NOT one of these: despite the name its main pass is
// a plain `deffer_model_flat` with bump+detail (see the stock .s script), so it is
// an ordinary opaque material -- the first-person body uses it, and shading it
// additively turned the player's legs into a ghost. Only the bare
// `selflight`/`selflightl` lamp shaders want the additive treatment. Any case.
inline bool IsEmissiveShader(const char* shader)
{
    std::string low(shader);
    _strlwr(low.data());
    const auto has = [&low](const char* tag) { return low.find(tag) != std::string::npos; };
    return has("reddot") || has("collimator") || has("holo") || (has("selflight") && !has("_det"));
}

}} // namespace VK::NameTraits
