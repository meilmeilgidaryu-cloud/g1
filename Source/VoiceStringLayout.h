#pragma once
#include "PianoScale.h"
#include <cstdint>

namespace g1::physics {
inline constexpr std::uint32_t maximumVoiceSlots = 256;
inline constexpr std::uint32_t stringsPerVoiceSlot = 3;
inline constexpr std::uint32_t maximumStringLanes = maximumVoiceSlots * stringsPerVoiceSlot;

struct VoiceStringLayout {
    std::uint16_t firstStringLane{};
    std::uint8_t activeStringCount{};
};

// Each voice owns a stable three-lane reservation in the 768-lane GPU state.
// The instrument mensura selects whether one, two, or three lanes are active.
inline bool makeVoiceStringLayout(std::uint32_t voiceSlot, int midiNote,
                                  VoiceStringLayout& out) noexcept {
    const auto* scale = findPianoScale(midiNote);
    if (voiceSlot >= maximumVoiceSlots || scale == nullptr ||
        scale->stringsPerNote == 0 || scale->stringsPerNote > stringsPerVoiceSlot)
        return false;
    out.firstStringLane = static_cast<std::uint16_t>(voiceSlot * stringsPerVoiceSlot);
    out.activeStringCount = scale->stringsPerNote;
    return true;
}
}
