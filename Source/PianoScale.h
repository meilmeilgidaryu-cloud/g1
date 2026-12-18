#pragma once
#include <array>
#include <cstdint>

namespace g1::physics {
struct PianoScaleEntry {
    float frequencyHz;
    float speakingLengthMm;
    float hammerDistanceMm;
    float nominalTensionN;
    std::uint8_t stringsPerNote;
    float linearDensityGramsPerMetre;
    float steelCoreDiameterMm;
};
struct StringScaleDerived {
    float waveSpeedMetresPerSecond;
    float characteristicImpedanceNsPerMetre;
    std::uint32_t roundTripDelaySamples;
};
inline constexpr int firstMidiNote = 21;
inline constexpr int lastMidiNote = 108;
inline constexpr std::size_t noteCount = 88;

// Estonia-Minion 163 cm grand mensura, transcribed from Stulov's published
// table. Instrument-specific design data; not a universal piano scale.
const std::array<PianoScaleEntry, noteCount>& pianoScale() noexcept;
const PianoScaleEntry* findPianoScale(int midiNote) noexcept;
// Derives wave speed, impedance and round-trip delay only. No damping or
// reflection coefficients are fabricated where measurements are unavailable.
bool deriveStringScale(int midiNote, double sampleRate, StringScaleDerived& out) noexcept;
}
