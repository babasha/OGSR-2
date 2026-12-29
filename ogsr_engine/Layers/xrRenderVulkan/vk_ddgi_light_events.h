#pragma once
#include <cmath>
#include <unordered_map>

// Compare against the last *reported* values, so slow motion accumulates.
// FrameLights::src is a stable UID token, not a dereferenceable light.
namespace VK::DDGI {
struct LightEvents {
    using Light = Lights::GpuLight;
    struct Entry { Light light; bool seen; };
    std::unordered_map<const void*, Entry> previous;
    unsigned added = 0, changed = 0, removed = 0;

    static bool different(const Light& a, const Light& b) {
        if (a.color[3] != b.color[3] || std::abs(a.pos[3] - b.pos[3]) >= 0.2f) return true;
        float travel = 0.f, turn = 0.f;
        for (int j = 0; j < 3; ++j) {
            float p = a.pos[j] - b.pos[j], d = a.dir[j] - b.dir[j];
            travel += p*p;
            turn += d*d;
            float delta = std::abs(a.color[j] - b.color[j]);
            if (delta > 0.005f + 0.06f * (a.color[j] + b.color[j])) return true;
        }
        return travel >= 0.2f * 0.2f || (a.color[3] > 0.5f &&
            (turn >= 0.05f * 0.05f || std::abs(a.dir[3] - b.dir[3]) >= 0.002f ||
             (a.dir[3] > 0.87f) != (b.dir[3] > 0.87f)));
    }

    template<class Notify>
    void update(const Lights::FrameLights* frame, unsigned count, Notify notify) {
        for (unsigned i = 0; i < count; ++i) {
            const auto& light = frame->gpu[i];
            auto result = previous.try_emplace(frame->src[i], Entry{light, true});
            auto& entry = result.first->second;
            entry.seen = true;
            if (result.second) {
                ++added;
            } else {
                if (!different(entry.light, light)) continue;
                ++changed;
                notify(entry.light, false);
                entry.light = light;
            }
            notify(light, result.second);
        }
        // Includes cap reductions and switching the entire light list off.
        for (auto it = previous.begin(); it != previous.end();) {
            if (!it->second.seen) {
                notify(it->second.light, true);
                ++removed;
                it = previous.erase(it);
            } else {
                it->second.seen = false;
                ++it;
            }
        }
    }
};
} // namespace VK::DDGI
