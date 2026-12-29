// Run from the repository root. See docs/HD-Static-Decor.md.
#include "vk_hd_decor.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <span>

using namespace VK::HDDecor;
namespace
{
std::map<std::string, Bytes> fixtures;
std::map<std::string, int> reads;
int warnings;
bool readMesh(const char *name, Bytes &bytes)
{
    ++reads[name];
    auto it = fixtures.find(name);
    if (it == fixtures.end())
        return false;
    bytes = it->second;
    return true;
}
void warning(std::size_t line, const char *msg)
{
    ++warnings;
    std::cout << line << " " << msg << '\n';
}
template <class T> void put(Bytes &b, T v)
{
    auto p = reinterpret_cast<const std::uint8_t *>(&v);
    b.insert(b.end(), p, p + sizeof(v));
}
void chunk(Bytes &b, unsigned id, const Bytes &data)
{
    put(b, id);
    put(b, unsigned(data.size()));
    b.insert(b.end(), data.begin(), data.end());
}
Bytes triangle(bool collapsed = false)
{
    Bytes file, vb, ib, head(44);
    head[0] = 4;
    chunk(file, 1, head);
    chunk(file, 2, {'t', 0, 's', 0});
    put(vb, 0x112u);
    put(vb, 3u);
    put(ib, 3u);
    for (int i = 0; i < 3; ++i)
    {
        put(vb, Vec3{float(i == 2), 0, float(i == 1)});
        put(vb, Vec3{0, 1, 0});
        put(vb, -.21345f + float(!collapsed && i == 2));
        put(vb, 1.1253f + float(!collapsed && i == 1));
        put(ib, std::uint16_t(i));
    }
    chunk(file, 3, vb);
    chunk(file, 4, ib);
    return file;
}
std::string readText(const std::filesystem::path &path)
{
    std::ifstream in(path, std::ios::binary);
    assert(in);
    return {std::istreambuf_iterator<char>(in), {}};
}
float uv(const Part &p, const Vertex &v, int i)
{
    const auto a = (i ? v.binormal : v.tangent) >> 24;
    return p.uvOrigin[i] + (v.uv[i] + a / 255.f) / 1024.f;
}

using Span = std::span<const std::uint8_t>;
unsigned word(Span buf)
{
    assert(buf.size() >= 4);
    unsigned value;
    std::memcpy(&value, buf.data(), 4);
    return value;
}
Span findChunk(Span buf, unsigned id)
{
    while (!buf.empty())
    {
        const auto size = word(buf.subspan(4));
        assert(size <= buf.size() - 8);
        if (word(buf) == id)
            return buf.subspan(8, size);
        buf = buf.subspan(8 + size);
    }
    assert(false);
    return {};
}
void verifyRest(const std::string &name, const Mesh &mesh, const Bytes &src)
{
    assert(word(findChunk(src, 13)) > 1);
    const auto children = findChunk(src, 9);
    size_t total = 0;
    for (unsigned i = 0; i < mesh.parts.size(); ++i)
    {
        const auto vb = findChunk(findChunk(children, i), 3);
        const auto &vertices = mesh.parts[i].vertices;
        assert(word(vb) == 0x12071980 && word(vb.subspan(4)) == vertices.size());
        for (size_t j = 0; j < vertices.size(); ++j)
        {
            Vec3 original;
            std::memcpy(&original, vb.data() + 8 + j * 60, sizeof(original));
            assert(std::memcmp(&vertices[j].position, &original, sizeof(original)) == 0);
            const unsigned basis[] = {vertices[j].normal, vertices[j].tangent, vertices[j].binormal};
            for (unsigned axis = 0; axis < 3; ++axis)
            {
                Vec3 source;
                std::memcpy(&source, vb.data() + 8 + j * 60 + (1 + axis) * sizeof(Vec3), sizeof(source));
                for (unsigned k = 0; k < 3; ++k)
                {
                    const unsigned channel = (basis[axis] >> (16 - 8 * k)) & 255;
                    assert(std::abs((channel / 127.5f - 1.f) - source[k]) < .008f);
                }
            }
            ++total;
        }
    }
    std::cout << name << " rest vertices " << total << '\n';
}
} // namespace
int main(int argc, char **argv)
{
    const std::filesystem::path root = "mod_overrides/gunslinger/gamedata/meshes/cordon_hd";
    for (auto key : {"refuge_planks", "refuge_cot", "porch_motes"})
    {
        auto src = readText(root / (std::string(key) + ".ogf"));
        fixtures[std::string("cordon_hd\\") + key] = Bytes(src.begin(), src.end());
    }
    auto floor = readText("_tools/ultra_hd/refuge.hddecor");
    auto scene = Load("\xef\xbb\xbf" + floor + R"(
[second]
mesh=CORDON_HD/refuge_planks.OGF
position=1.25, -2, 7 ; example
rotation=0,90,0
cast_shadow=false
ray_tracing=false
[bed]
mesh=cordon_hd/refuge_cot
position=1,2,3
)",
                      readMesh, warning);
    assert(!warnings && !scene.rejected && scene.meshes.size() == 2 && scene.instances.size() == 3);
    assert(reads.at("cordon_hd\\refuge_planks") == 1);
    auto &first = scene.instances.front();
    assert(first.category == Category::Structural && first.castShadow && first.rayTracing);
    assert(first.meshIndex == 0 && first.position[0] == -169.27f && first.lodGroup == "interior_floor");
    auto &second = scene.instances[1];
    assert(second.meshIndex == 0 && !second.castShadow && !second.rayTracing && second.rotation[1] == 90);
    auto &mesh = scene.meshes.front();
    assert(mesh.parts.size() == 3 && mesh.low[0] < -2.9f && mesh.high[0] > 2.9f);
    std::size_t n = 0;
    for (auto &part : mesh.parts)
        n += part.indices.size();
    assert(n == 616 * 3);
    auto &part = mesh.parts.front();
    assert(part.texture == "cordon_hd\\porch_floor" && part.shader == "models\\model");
    assert(part.vertices.size() == 672);
    const auto &corner = part.vertices.front();
    assert(std::abs(corner.position[0] + 2.952f) < .00001f);
    assert(std::abs(uv(part, corner, 0) + 111.995468f) < .00001f);
    assert(std::abs(uv(part, corner, 1) - 137.494980f) < .00001f);
    assert((corner.normal & 255) == 127 && (corner.binormal & 255) == 0);
    assert(((corner.tangent >> 16) & 255) == 184);
    for (auto &v : part.vertices)
        assert(std::abs(uv(part, v, 0) + 112) < 3 && std::abs(uv(part, v, 1) - 136) < 3);
    if (argc >= 2)
    {
        const auto data = readText(argv[1]);
        Part donor;
        donor.vertices.resize(14);
        donor.indices.resize(36);
        assert(data.size() == 14 * 32 + 36 * 2);
        std::memcpy(donor.vertices.data(), data.data(), 14 * 32);
        std::memcpy(donor.indices.data(), data.data() + 14 * 32, 36 * 2);
        for (auto name : {"refuge_boards", "refuge_trim"})
        {
            auto bytes = readText(std::filesystem::path(argv[1]).parent_path() / (std::string(name) + ".ogf"));
            fixtures[std::string("cordon_hd\\") + name] = Bytes(bytes.begin(), bytes.end());
        }
        auto pilot = Load(readText("_tools/ultra_hd/refuge-static.hddecor"), readMesh, warning);
        assert(pilot.instances.size() == 2);
        auto replacement = pilot.instances.at(0);
        auto addition = pilot.instances.at(1);
        Mesh result;
        assert(Prepare(addition, pilot.meshes.at(1), nullptr, result) && result.parts.size() == 2);
        assert(!Prepare(addition, pilot.meshes.at(1), &donor, result));
        assert(Prepare(replacement, pilot.meshes.at(0), &donor, result));
        const auto &planks = result.parts[0];
        assert(planks.vertices.size() == 804 && planks.indices.size() == 402 * 3);
        assert(std::abs(uv(planks, planks.vertices[0], 0) - .004532f) < .00001f);
        for (const auto &v : planks.vertices)
        {
            assert(v.lightmap[0] >= 4767 && v.lightmap[0] <= 4768);
            assert(v.lightmap[1] >= 4223 && v.lightmap[1] <= 4224);
        }
        auto footprint = [](const auto &vertices, const auto &indices) {
            double area = 0;
            for (size_t j = 0; j < indices.size(); j += 3)
            {
                const auto &a = vertices[indices[j]].position;
                const auto &b = vertices[indices[j + 1]].position;
                const auto &c = vertices[indices[j + 2]].position;
                const double twice = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]);
                assert(twice > 0);
                area += twice * .5;
            }
            return area;
        };
        assert(std::abs(footprint(planks.vertices, planks.indices) - footprint(donor.vertices, donor.indices)) < .003);
        auto wrongProfile = pilot.meshes[0];
        wrongProfile.parts[0].uvOrigin[1] += 8;
        assert(!Prepare(replacement, wrongProfile, &donor, result));
        assert(!Prepare(first, pilot.meshes[0], &donor, result));
        auto shifted = replacement;
        shifted.target.low[1] += 1;
        shifted.target.high[1] += 1;
        assert(!Prepare(shifted, pilot.meshes[0], &donor, result));
        auto moved = donor;
        for (auto &v : moved.vertices)
            v.position[1] += 1;
        shifted.position[1] += 1;
        assert(Prepare(shifted, pilot.meshes[0], &moved, result));
        donor.indices[0] = 14;
        assert(!Prepare(replacement, pilot.meshes[0], &donor, result));
        std::cout << "Refuge donor and worn boards OK\n";
    }
    auto &valid = fixtures["ok"] = triangle();
    auto &truncated = fixtures["short"] = valid;
    truncated.pop_back();
    auto &bad = fixtures["index"] = valid;
    bad.back() = 255;
    auto &animated = fixtures["animated"] = valid;
    animated[9] = 3;
    auto &nan = fixtures["nan"] = valid;
    const unsigned invalid = 0x7fc00000;
    std::memcpy(nan.data() + 80, &invalid, 4);
    auto &motion = fixtures["motion"] = valid;
    chunk(motion, 19, {1});
    std::string cases = R"(
[bad_path]
mesh=../missing
position=1,2,3
[missing_pos]
mesh=ok
[bad_pose]
position=0,nan,0
mesh=ok
[bad_field]
mesh=ok
position=1,2,3
rotation=1,2,3,4
[dup]
mesh=ok
position=0,0,0
position=1,1,1
[wrong]
mesh=ok
position=0,0,0
cast_shadow=maybe
)";
    int expected = 6;
    for (auto name : {"cordon_hd/porch_motes", "missing", "short", "index", "animated", "nan", "motion"})
    {
        cases += "[bad" + std::to_string(expected++) + "]\nmesh=" + name + "\nposition=0,0,0\n";
    }
    cases += "[valid]\r\nmesh=ok\r\nposition=1,2,3\r\n[valid]\nmesh=ok\nposition=2,3,4";
    scene = Load(cases, readMesh, warning);
    assert(scene.rejected == unsigned(expected + 1) && int(scene.rejected) == warnings);
    assert(scene.instances.size() == 1 && scene.meshes.size() == 1 && scene.instances[0].id == "valid");
    auto &test = scene.meshes[0].parts[0];
    assert(test.vertices[0].normal == 0x007fff7fu && test.indices.size() == 3);
    assert(std::abs(uv(test, test.vertices[0], 0) + .21345f) < .000002f);
    for (auto &vertex : test.vertices)
    {
        assert((vertex.tangent & 0xffffff) == 0xff7f7f && (vertex.binormal & 0xffffff) == 0x7f7fff);
        assert(std::abs(uv(test, vertex, 1) - 1.1253f - float(&vertex == test.vertices.data() + 1)) < .000002f);
    }
    // Tilt the U edge out of the tangent plane. The V edge is unchanged.
    auto &sloped = fixtures["sloped"] = triangle();
    const auto coords = findChunk(sloped, 3);
    const float rise = 0.5f;
    std::memcpy(sloped.data() + size_t(coords.data() - sloped.data()) + 8 + 2 * 32 + 4, &rise, 4);
    scene = Load("[slope]\nmesh=sloped\nposition=0,0,0", readMesh, warning);
    assert(scene.instances.size() == 1);
    for (const auto &vertex : scene.meshes[0].parts[0].vertices)
    {
        assert((vertex.tangent & 0xffffff) == 0xff7f7f);
        assert((vertex.binormal & 0xffffff) == 0x7f7fff);
    }
    fixtures["flat"] = triangle(true);
    scene = Load("[flat]\nmesh=flat\nposition=0,0,0", readMesh, warning);
    assert(scene.instances.size() == 1);
    for (auto &vertex : scene.meshes[0].parts[0].vertices)
        assert((vertex.tangent & 0xffffff) == 0x7f7f00 && (vertex.binormal & 0xffffff) == 0x007f7f);
    scene = Load("", readMesh, warning);
    assert(scene.meshes.empty() && scene.instances.empty() && !scene.rejected);
    // An unrelated vertical triangle, second in the manifest and sharing an ADD mesh.
    auto placements = Load(R"(
[stand]
mode=ADD
mesh=ok
position=0,0,0
rotation=0,90,0
[panel]
mode=REPLACE
mesh=ok
position=0,0,4
target_min=0,0,4
target_max=1,1,4
target_texture=wood/panel
target_lightmap=lmap#3_2
[incomplete]
mode=REPLACE
mesh=ok
position=1,0,0
)",
                           readMesh, warning);
    assert(placements.instances.size() == 2 && placements.meshes.size() == 1 && placements.rejected == 1);
    auto local = placements.meshes.front();
    auto &face = local.parts.front();
    face.vertices.at(0).position = {0, 0, 0};
    face.vertices.at(1).position = {1, 0, 0};
    face.vertices.at(2).position = {0, 1, 0};
    Mesh transformed;
    assert(Prepare(placements.instances[0], local, nullptr, transformed));
    assert(std::abs(transformed.parts[0].vertices[1].position[2] + 1) < .00001f);
    auto panel = face;
    for (auto &vertex : panel.vertices)
        vertex.position[2] = 4;
    panel.vertices[1].lightmap[0] = 1000;
    panel.vertices[2].lightmap[1] = 2000;
    face.vertices.push_back(face.vertices[0]);
    face.vertices.back().position = {.25f, .25f, 0};
    face.indices = {0, 1, 3, 1, 2, 3, 2, 0, 3};
    assert(Prepare(placements.instances[1], local, &panel, transformed));
    auto &lm = transformed.parts[0].vertices.back().lightmap;
    assert(lm[0] == 250 && lm[1] == 500);
    face.indices.resize(6);
    assert(!Prepare(placements.instances[1], local, &panel, transformed));
    std::cout << "Independent ADD and vertical REPLACE OK\n";
    // A vertex-lit leaf has no lightmap to project. Any shape and any number of parts may replace it.
    auto whole = Load(R"(
[rifle]
mode=REPLACE
mesh=ok
position=0,0,4
target_min=0,0,4
target_max=1,1,5
target_texture=wpn/rifle
[masked]
mode=REPLACE
mesh=ok
mask=cut
position=0,0,4
target_min=0,0,4
target_max=1,1,5
target_texture=wpn/rifle
)",
                      readMesh, warning);
    assert(whole.instances.size() == 1 && whole.rejected == 1 && whole.instances[0].target.VertexLit());
    auto solid = panel;
    solid.vertices.at(2).position[2] = 5;
    auto pair = placements.meshes.front();
    pair.parts.push_back(pair.parts.front());
    assert(Prepare(whole.instances[0], pair, &solid, transformed) && transformed.parts.size() == 2);
    assert(transformed.parts[1].vertices[0].position[2] == pair.parts[1].vertices[0].position[2] + 4);
    assert(!Prepare(whole.instances[0], pair, &panel, transformed)); // another leaf of the same texture
    assert(!Prepare(whole.instances[0], pair, nullptr, transformed));
    assert(!Prepare(placements.instances[1], pair, &panel, transformed)); // lightmapped planes keep one part
    std::cout << "Vertex-lit REPLACE OK\n";
    if (argc == 3)
    {
        const std::filesystem::path dir = argv[2];
        for (const auto &entry : std::filesystem::directory_iterator(dir))
            if (entry.path().extension() == ".ogf")
            {
                auto data = readText(entry.path());
                fixtures[std::string("cordon_hd\\") + entry.path().stem().string()] = Bytes(data.begin(), data.end());
            }
        for (auto name : {"refuge_desk", "oil_lamp", "kitchen_krujka", "refuge_throw", "stul_wood_01",
                          "taburet_wood_01", "teapot_1"})
        {
            auto data = readText(root / (std::string(name) + ".ogf"));
            fixtures[std::string("cordon_hd\\") + name] = Bytes(data.begin(), data.end());
        }
        const auto manifest = readText(dir / "room.hddecor");
        const bool extended = manifest.find("[refuge_gear_0]") != std::string::npos;
        if (extended)
            for (auto name : {"refuge_gear", "refuge_logs", "refuge_patch", "refuge_litter", "refuge_stove"})
            {
                auto data = readText(root / (std::string(name) + ".ogf"));
                fixtures[std::string("cordon_hd\\") + name] = Bytes(data.begin(), data.end());
            }
        // The stock radio lives in the game archives. Its load is checked in the game log.
        std::string testScene = manifest;
        if (auto start = testScene.find("[priemnik_gorizont_0]"); start != std::string::npos)
            testScene.erase(start, testScene.find('[', start + 1) - start);
        auto decor = Load(testScene, readMesh, warning);
        const bool masked = manifest.find("[window_corner]") != std::string::npos;
        const bool embedded = testScene.find("mask = corner") != std::string::npos;
        assert(decor.rejected == 0 && decor.instances.size() == (masked ? (embedded ? 20u : 21u) : extended ? 19u : 12u));
        if (masked)
        {
            size_t overlays = 0, replacements = 0;
            for (const auto& inst : decor.instances)
            {
                if (inst.mode == Placement::Overlay)
                {
                    Mesh temp;
                    assert(!inst.castShadow && !inst.rayTracing);
                    assert(Prepare(inst, decor.meshes.at(inst.meshIndex), nullptr, temp));
                    ++overlays;
                }
                if (inst.mode == Placement::Replace)
                {
                    assert(!inst.mask.empty() && inst.rayTracing);
                    ++replacements;
                }
            }
            assert(overlays == 1 && replacements == 3);
        }
        std::set<size_t> proxies;
        size_t count = 0, triangles = 0;
        std::set<unsigned> surfaces;
        for (const auto &inst : decor.instances)
        {
            if (inst.mode == Placement::Add)
            {
                const auto &model = decor.meshes.at(inst.meshIndex);
                Mesh prepared;
                assert(Prepare(inst, model, nullptr, prepared));
                // Rigid motion must not shift the local texture chart or wear seed.
                {
                    Instance moved = inst;
                    moved.position[0] += 50.f;
                    moved.rotation[1] += 90.f;
                    Mesh other;
                    assert(Prepare(moved, decor.meshes.at(inst.meshIndex), nullptr, other));
                    assert(other.parts.size() == prepared.parts.size() && inst.id == moved.id);
                    for (size_t k = 0; k < prepared.parts.size(); ++k)
                    {
                        const auto& a = prepared.parts[k];
                        const auto& b = other.parts[k];
                        assert(a.surface.id == b.surface.id && a.texture == b.texture);
                        assert(a.vertices.size() == b.vertices.size());
                        for (size_t vi = 0; vi < a.vertices.size(); ++vi)
                            for (int j = 0; j < 2; ++j)
                                assert(uv(a, a.vertices[vi], j) == uv(b, b.vertices[vi], j));
                    }
                }
                for (const auto &surface : prepared.parts)
                {
                    surfaces.insert(surface.surface.id);
                    if (surface.surface.id == Flame)
                    {
                        assert(!OpaqueRT(surface.surface.id));
                        for (const auto &v : surface.vertices)
                            assert(uv(surface, v, 1) >= -.001f && uv(surface, v, 1) <= 1.001f);
                    }
                }
            }
            if (inst.proxy.empty())
                continue;
            proxies.insert(inst.proxyIndex);
            const auto &lod = decor.meshes.at(inst.proxyIndex);
            assert(lod.path == inst.proxy && inst.meshIndex != inst.proxyIndex);
            const auto &full = decor.meshes.at(inst.meshIndex);
            unsigned reversed = 0;
            for (size_t k = 0; k < lod.parts.size(); ++k)
            {
                const auto &chunk = lod.parts[k];
                triangles += chunk.indices.size() / 3;
                const auto ordered = RayOrder(chunk,full.parts[k]);
                assert(ordered.size()==chunk.indices.size());
                auto corrected = chunk;
                corrected.indices = ordered;
                assert(RayOrder(corrected,full.parts[k])==ordered);
                for (size_t idx = 0; idx < ordered.size(); idx += 3)
                {
                    assert(ordered[idx]==chunk.indices[idx]);
                    if (ordered[idx+1]!=chunk.indices[idx+1])
                    {
                        assert(ordered[idx+1]==chunk.indices[idx+2] && ordered[idx+2]==chunk.indices[idx+1]);
                        ++reversed;
                    }
                }
            }
            std::cout << "RT winding " << inst.proxy << " reversed=" << reversed << "\n";
            ++count;
        }
        assert(count == 10 && proxies.size() == 8 && triangles > 0);
        for (unsigned id : {1u, 2u, 3u, 4u, 7u, 12u, 13u})
            assert(surfaces.count(id));
        assert(!OpaqueRT(LampGlass) && OpaqueRT(3));
        std::cout << "RT proxies " << proxies.size() << " for " << count << " instances, " << triangles
                  << " triangles\n";
    }
    // The motes are a single rigid bone on disk, but skinned.vert animates them.
    std::set<std::string> furniture{"butilka_1",      "oil_lamp",     "teapot_1",       "kitchen_krujka",
                                    "stol_obedenniy", "stul_wood_01", "taburet_wood_01"};
    std::size_t accepted = 0, rejected = 0;
    for (const auto &entry : std::filesystem::directory_iterator(root))
    {
        if (entry.path().extension() != ".ogf")
            continue;
        auto key = entry.path().stem().string();
        auto src = readText(entry.path());
        fixtures["asset"] = Bytes(src.begin(), src.end());
        auto probe = Load("[probe]\nmesh=asset\nposition=0,0,0", readMesh, warning);
        if (probe.instances.empty())
        {
            ++rejected;
            std::cout << "Skipped " << key << '\n';
        }
        else
            ++accepted;
        if (furniture.erase(key))
        {
            assert(probe.instances.size() == 1);
            verifyRest(key, probe.meshes.front(), fixtures["asset"]);
            if (key == "teapot_1")
            {
                auto &bytes = fixtures["asset"];
                const auto vb = findChunk(findChunk(findChunk(bytes, 9), 0), 3);
                const size_t bone = size_t(vb.data() - bytes.data()) + 8 + 56;
                const auto saved = bytes[bone];
                bytes[bone] = 255;
                assert(Load("[bad]\nmesh=asset\nposition=0,0,0", readMesh, warning).rejected == 1);
                bytes[bone] = saved;
                const auto ik = findChunk(bytes, 16);
                const auto offset = size_t(ik.data() - bytes.data()) + 4 +
                                    std::strlen(reinterpret_cast<const char *>(ik.data() + 4)) + 1 + 188;
                std::memcpy(bytes.data() + offset, &invalid, 4);
                assert(Load("[bad]\nmesh=asset\nposition=0,0,0", readMesh, warning).rejected == 1);
            }
        }
        if (key == "porch_motes")
            assert(probe.rejected == 1 && probe.meshes.empty());
        if (key == "refuge_planks" || key == "refuge_cot")
            assert(probe.instances.size() == 1);
    }
    assert(furniture.empty());
    std::cout << accepted << " accepted, " << rejected << " skipped\n";
    std::cout << "HD static decor tests passed\n";
}
