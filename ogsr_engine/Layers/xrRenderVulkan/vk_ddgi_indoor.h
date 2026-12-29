#pragma once

// One extra, half-spacing level in front of the ordinary DDGI ladder.
// Entering/exiting a building never renumbers or moves the ordinary levels.
namespace VK { namespace DDGI {
struct IndoorLevel
{
    bool requested = false;
    bool measured = false;
    float dwell = 0.f;
    float weight = 0.f;
    unsigned phase = 0;

    // Negative enclosure means the prepare pass has no sample for this frame.
    void advance(bool force, float enclosure, float seconds)
    {
        const float dt = seconds > 0.f ? (seconds < 0.1f ? seconds : 0.1f) : 0.f;
        if (force) {
            requested = true;
            dwell = 0.f;
        } else if (enclosure >= 0.f) {
            // Four of five overhead rays to enter, at most two to leave.
            const bool change = requested ? enclosure <= 0.4f : enclosure >= 0.8f;
            dwell = change ? dwell + dt : 0.f;
            if (dwell >= (requested ? 0.35f : 0.12f)) {
                requested = !requested;
                dwell = 0.f;
            }
        }
        if (requested && measured) {
            weight += dt / 0.30f;
            if (weight > 1.f) weight = 1.f;
        } else if (!requested) {
            weight -= dt / 0.30f;
            if (weight <= 0.f) {
                weight = 0.f;
                measured = false;
                phase = 0;
            }
        }
    }

    bool active() const { return requested || weight > 0.f; }

    // Interleave with the original scheduler. Its own tick advances only when
    // it actually gets a turn, so toggling the extra level cannot skip a shell.
    bool takeTurn(unsigned ordinaryCount, bool nearFirst, bool parentReady)
    {
        if (!active() || !parentReady) return false;
        const unsigned period = nearFirst && ordinaryCount > 1 ? 3u : ordinaryCount + 1u;
        const bool take = phase == 0;
        phase = (phase + 1) % period;
        return take;
    }
};
}} // namespace VK::DDGI
