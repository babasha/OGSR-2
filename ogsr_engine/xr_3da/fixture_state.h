#pragma once
#include <mutex>
#include <unordered_set>
#include <unordered_map>

class IRenderVisual;
class IRender_Light;

// Simulation publishes the effective switch state, including surge flicker.
// Render extraction copies it before handing the frame to the render thread.
namespace FixtureState {
// Fixed unit range slope, shadowed lamps: 5% trimmed log mean of old/unit/R.
inline constexpr float kLampSlope = 0.052f;
enum class State { Unbound, Off, On };
inline std::mutex guard;
struct Sample { State state; Fcolor tint; float range = 0; Fvector local{}; u32 bone = u32(-1); float radius = 0; };
inline std::unordered_map<const IRenderVisual*, Sample> fixtures;
inline std::unordered_set<const IRender_Light*> fills;

// A reflector replaces the cone geometrically but retains its axial intensity.
inline std::unordered_set<const IRender_Light*> reflectors;
inline void MarkReflector(const IRender_Light* light, bool add)
{
    if (!light) return;
    std::lock_guard<std::mutex> lock(guard);
    if (add) reflectors.insert(light);
    else reflectors.erase(light);
}

// Tag the legacy ambient companion so indirect lighting can replace it.
inline void MarkFill(const IRender_Light* light, bool add)
{
    if (!light) return;
    std::lock_guard<std::mutex> lock(guard);
    if (add) fills.insert(light);
    else fills.erase(light);
}

inline void Set(const IRenderVisual* visual, State state, Fcolor tint = {}, float range = 0)
{
    if (!visual) return;
    std::lock_guard<std::mutex> lock(guard);
    if (state == State::Unbound) fixtures.erase(visual);
    else {
        auto& sample = fixtures[visual];
        sample.state = state;
        sample.tint = tint;
        sample.range = range;
    }
}

// Bind-space data only. No light setters or registry calls under guard.
inline void Remember(const IRenderVisual* visual, Fvector local, u32 bone, float radius)
{
    std::lock_guard<std::mutex> lock(guard);
    auto it = fixtures.find(visual);
    if (it == fixtures.end() || radius <= it->second.radius) return;
    it->second.local = local;
    it->second.bone = bone;
    it->second.radius = radius;
}

inline bool Center(const IRenderVisual* visual, Fvector& local, u32& bone)
{
    std::lock_guard<std::mutex> lock(guard);
    auto it = fixtures.find(visual);
    if (it == fixtures.end() || !it->second.radius) return false;
    local = it->second.local;
    bone = it->second.bone;
    return true;
}

inline State Get(const IRenderVisual* visual, Fcolor& tint, float* range = nullptr)
{
    std::lock_guard<std::mutex> lock(guard);
    auto it = fixtures.find(visual);
    if (it == fixtures.end()) return State::Unbound;
    tint = it->second.tint;
    if (range) *range = it->second.range;
    return it->second.state;
}
}
