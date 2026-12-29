#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace VK
{
struct WorldMaterial;
}
namespace VK::HDDecor
{
using Vec3 = std::array<float, 3>;
using Bytes = std::vector<std::uint8_t>;

// World stride 32. No baked lighting yet. N/T/B are BGRA in memory.
// The low UV fractions live in tangent and binormal alpha (world_vert_body).
struct Vertex
{
    Vec3 position;
    std::uint32_t normal, tangent, binormal;
    std::int16_t uv[2], lightmap[2];
};
static_assert(sizeof(Vertex) == 32);

struct HDMaterial
{
    const char *name;
    std::uint32_t id;
    std::array<int, 2> tile;
};
// OGF import tags only. GPU rows are resolved independently from library.txt.
enum ImportTag : unsigned { Untagged = 0, LampGlass = 6, Flame = 7, LabelGlass = 8 };
inline bool OpaqueRT(unsigned tag) { return tag != LampGlass && tag != Flame; }
struct Part
{
    HDMaterial surface{"untagged", Untagged, {}};
    std::string texture, shader;
    std::array<int, 2> uvOrigin{}; // add back after decoding packed UV, including PBR tags
    std::vector<Vertex> vertices;
    std::vector<std::uint16_t> indices;
};

struct Mesh
{
    std::string path;
    Vec3 low{}, high{};
    std::vector<Part> parts;
};

enum class Category
{
    Structural,
    Architectural,
    Furniture,
    Props,
    Clutter
};
enum class Placement
{
    Disabled,
    Add,
    Overlay,
    Replace
};
struct Target
{
    // No lightmap names vertex-lit level geometry. It has no chart to project
    // onto, so the leaf is replaced whole and may have any shape.
    bool VertexLit() const { return lightmap.empty(); }
    std::string texture, lightmap;
    Vec3 low{}, high{};
    float tolerance = .005f;
    unsigned axis = 1;
};
struct Instance
{
    Placement mode = Placement::Disabled;
    Target target;
    std::string mask;
    Vec3 overlayPoint{}, overlayNormal{};
    std::string legacyMesh, proxy;
    std::size_t proxyIndex = std::size_t(-1);
    std::string id, material, lodGroup;
    std::size_t meshIndex = 0;
    Vec3 position{}, rotation{}; // XYZ metres, XYZ degrees, compose Y * X * Z
    Category category = Category::Props;
    std::uint32_t streamBit = 0; // group 1..31, zero means always resident
    bool castShadow = true, rayTracing = true;
};


bool Matches(const Target &, const Part &);
bool Prepare(const Instance &, const Mesh &, const Part *, Mesh &);

struct Scene
{
    std::vector<Mesh> meshes;
    std::vector<Instance> instances;
    std::size_t rejected = 0;
};

constexpr std::size_t MaxManifest = 4u << 20;
constexpr std::size_t MaxMesh = 64u << 20;
using ReadMesh = bool (*)(const char *path, Bytes &bytes);
using Warning = void (*)(std::size_t line, const char *reason);
bool DecodeArchitecture(const char *name, const Bytes &bytes, Mesh &out);
Scene Load(std::string_view text, ReadMesh read, Warning warn);
std::uint32_t GeometryStamp();
// Published only after raster material validation. The RT builder consumes these
// immutable model-local meshes independently of the camera's raster cut.
std::vector<std::uint16_t> RayOrder(const Part &proxy, const Part &source);
// First-owner accounting: a shared allocation is charged once. Slot zero
// holds ungrouped objects, structural replacements and the table footer.
struct HouseBytes {
    std::uint64_t raster=0, sky=0, blas=0, hits=0;
};
inline std::array<HouseBytes,32> houseMemory{};
inline HouseBytes& Owner(std::uint32_t mask)
{
    unsigned n=0;
    while(mask) { mask>>=1; ++n; }
    return houseMemory[n];
}

struct RTPlacement
{
    std::size_t model, source;
    Vec3 position, rotation;
    std::vector<const WorldMaterial *> materials;
    std::vector<std::uint32_t> surfaces;
    std::uint32_t streamBit = 0;
};
const std::vector<RTPlacement> &Placements();
const Scene &LevelScene(); // renderer-owned until level_Unload
} // namespace VK::HDDecor
