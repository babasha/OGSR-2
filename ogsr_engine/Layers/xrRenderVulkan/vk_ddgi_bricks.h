#pragma once
#include <cmath>

// Direct mapped cache. A virtual block at world lattice coordinate B owns
// physical slot B mod (dimensions/4). Every lookup also checks the full tag.
namespace VK::DDGI {
struct BrickPool {
    static constexpr int capacity = 128;
    struct Tag { int cell[3], flags; };
    Tag tags[capacity]{};
    unsigned char pending[capacity]{}; // bit 0 geometry, bit 1 light
    unsigned char quiet[capacity]{};
    unsigned lightRefresh = 0;
    int width = 0, height = 0, cursor = 0;
    float step = 0;
    unsigned events = 0, refreshed = 0, replaced = 0, visits = 0;

    int count() const { return width * height * width; }
    int index(int x, int y, int z) const {
        return ((x % width + width) % width) + width *
            (((y % height + height) % height) + height * ((z % width + width) % width));
    }

    // Hit ownership uses the nearest lattice point, including half a cell
    // beyond each outer probe. A sphere enclosing a spot cone is conservative.
    bool intersectsLight(int i, const float pos[4]) const {
        float d2 = 0.f;
        for (int a = 0; a < 3; ++a) {
            float d = std::abs(pos[a] - (tags[i].cell[a] + 1.5f) * step) - 2.f * step;
            if (d > 0.f) d2 += d*d;
        }
        float radius = pos[3] + 0.001f * step;
        return d2 <= radius * radius;
    }

    void invalidateLight(const float pos[4], const float color[4], const float dir[4]) {
        for (int i = 0; i < count(); ++i) {
            if ((pending[i] & 2) || !intersectsLight(i, pos)) continue;
            if (color[3] > 0.5f && dir[3] > 0.f) {
                // Bound the page by its circumsphere. Include the double-angle
                // spill used by narrow spots in light_atten.glsl.
                const float cosine = dir[3] > 0.87f ? 2.f*dir[3]*dir[3] - 1.f : dir[3];
                const float radius = 3.465f * step;
                float axial = 0.f, d2 = 0.f;
                for (int a = 0; a < 3; ++a) {
                    float d = (tags[i].cell[a] + 1.5f)*step - pos[a];
                    axial += dir[a]*d;
                    d2 += d*d;
                }
                if (axial + radius < cosine * (std::sqrt(d2) - radius)) continue;
            }
            pending[i] |= 2;
        }
    }

    void invalidate(float x, float y, float z, float radius) {
        if (!width) return;
        ++events;
        const float p[] = {x,y,z};
        for (int i = 0; i < count(); ++i) {
            float d2 = 0.f;
            for (int a = 0; a < 3; ++a) {
                float d = std::abs(p[a] - (tags[i].cell[a] + 1.5f) * step) - 1.5f * step;
                if (d > 0.f) d2 += d*d;
            }
            // Include a one-cell interpolation halo.
            if (d2 <= (radius + step)*(radius + step)) pending[i] |= 1;
        }
    }

    void place(int nx, int ny, float spacing, float x, float y, float z, float dx, float dz, bool throttle = false) {
        const bool cold = !width;
        width = nx / 4;
        height = ny / 4;
        step = spacing;
        x /= step; y /= step; z /= step;
        // Score the nearest representatives of each congruence class. Keep
        // near-camera coverage, favour the street ahead and resist small pans.
        auto nearest = [](float pos, int b, int dim) {
            return 4*b + dim * int(std::floor((pos - 1.5f - 4*b) / dim + 0.5f));
        };
        for (int i = 0; i < count(); ++i) {
            Tag& old = tags[i];
            const int bx = nearest(x, i % width, nx);
            // A small camera bob across the half-period boundary would
            // otherwise evict an entire horizontal slice on every crossing.
            const int by = !cold && std::abs(old.cell[1] + 1.5f - y) <= 0.5f * ny + 0.75f
                ? old.cell[1] : nearest(y, (i / width) % height, ny);
            const int bz = nearest(z, i / (width * height), nx);
            float best = 1e30f;
            Tag winner{};
            for (int u = -1; u <= 1; ++u) for (int v = -1; v <= 1; ++v) {
                const int px = bx + nx*u, pz = bz + nx*v;
                const float rx = px + 1.5f - x, rz = pz + 1.5f - z;
                const float forward = rx*dx + rz*dz;
                float cost = rx*rx + rz*rz;
                if (forward > 0.f) cost -= 0.86f * forward * forward;
                if (!cold && old.cell[0] == px && old.cell[2] == pz) cost *= 0.78f;
                if (cost < best) {
                    best = cost;
                    winner = {{px,by,pz},0};
                }
            }
            if (cold || old.cell[0] != winner.cell[0] || old.cell[1] != by || old.cell[2] != winner.cell[2]) {
                winner.flags = 1;
                pending[i] = 0;
                quiet[i] = 0;
                ++replaced;
            }
            old = winner;
        }
        for (int i = 0; i < count(); ++i) {
            Tag& t = tags[i];
            for (int face = 0; face < 6; ++face) {
                int b[] = {t.cell[0]/4, t.cell[1]/4, t.cell[2]/4};
                b[face/2] += (face & 1) ? 1 : -1;
                const Tag& n = tags[index(b[0], b[1], b[2])];
                if (n.cell[0] != b[0]*4 || n.cell[1] != b[1]*4 || n.cell[2] != b[2]*4)
                    t.flags |= 4 << face;
            }
        }
        // At most two forced blocks per visit. Don't lose unserved changes
        // or let one continuously moving caster starve the other blocks.
        for (int j = 0, left = 2; j < count() && left; ++j) {
            int i = cursor;
            cursor = (cursor + 1) % count();
            if (!pending[i]) continue;
            if (pending[i] & 2) ++lightRefresh;
            pending[i] = 0;
            tags[i].flags |= 2;
            ++refreshed;
            --left;
        }
        for (int i = 0; i < count(); ++i) {
            if (pending[i] || (tags[i].flags & 3)) quiet[i] = 0;
            else if (quiet[i] < 16) ++quiet[i];
            else if (throttle) tags[i].flags |= 256;
        }
        ++visits;
    }
};
} // namespace VK::DDGI
