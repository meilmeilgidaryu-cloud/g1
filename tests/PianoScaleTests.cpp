#include "PianoScale.h"
#include "VoiceStringLayout.h"
#include "MidiEventQueue.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>

int main() {
    using namespace g1::physics;
    const auto& table = pianoScale();
    if (table.size() != 88) return 1;
    float previousFrequency = 0.0f;
    constexpr double rates[] = {44100.0, 48000.0, 96000.0};
    for (int note = firstMidiNote; note <= lastMidiNote; ++note) {
        const auto* entry = findPianoScale(note);
        if (!entry) return 2;
        if (!(std::isfinite(entry->frequencyHz) && entry->frequencyHz > previousFrequency &&
              std::isfinite(entry->speakingLengthMm) && entry->speakingLengthMm > 0.0f &&
              std::isfinite(entry->nominalTensionN) && entry->nominalTensionN > 0.0f &&
              std::isfinite(entry->linearDensityGramsPerMetre) &&
              entry->linearDensityGramsPerMetre > 0.0f &&
              entry->stringsPerNote >= 1 && entry->stringsPerNote <= 3)) return 3;
        previousFrequency = entry->frequencyHz;
        const double expectedFrequency = 440.0 * std::pow(2.0, (note - 69) / 12.0);
        if (std::abs(static_cast<double>(entry->frequencyHz) - expectedFrequency) / expectedFrequency > 0.002)
            return 9;
        if (!(std::isfinite(entry->hammerDistanceMm) && entry->hammerDistanceMm > 0.0f &&
              std::isfinite(entry->steelCoreDiameterMm) && entry->steelCoreDiameterMm > 0.0f)) return 10;
        const std::uint8_t expectedCourses = note <= 30 ? 1 : (note <= 49 ? 2 : 3);
        if (entry->stringsPerNote != expectedCourses) { std::cerr << "Course-count mismatch at MIDI " << note << ": got " << static_cast<int>(entry->stringsPerNote) << ", expected " << static_cast<int>(expectedCourses) << '\\n'; return 11; }
        for (double rate : rates) {
            StringScaleDerived derived{};
            if (!deriveStringScale(note, rate, derived)) return 4;
            if (!(std::isfinite(derived.waveSpeedMetresPerSecond) &&
                  derived.waveSpeedMetresPerSecond > 0.0f &&
                  std::isfinite(derived.characteristicImpedanceNsPerMetre) &&
                  derived.characteristicImpedanceNsPerMetre > 0.0f &&
                  derived.oneWayDelaySamples >= 1 &&
                  derived.oneWayDelaySamples <= 4096)) return 5;
            const double idealOneWayDelay = rate /
                (2.0 * static_cast<double>(entry->frequencyHz));
            const double renderedFundamental = rate /
                (2.0 * static_cast<double>(derived.oneWayDelaySamples));
            const double quantizationBound = 0.55 / idealOneWayDelay;
            if (std::abs(renderedFundamental - entry->frequencyHz) /
                entry->frequencyHz > quantizationBound + 0.002) return 21;
        }
    }
    if (findPianoScale(firstMidiNote - 1) || findPianoScale(lastMidiNote + 1)) return 6;
    for (std::uint32_t slot = 0; slot < maximumVoiceSlots; ++slot) {
        for (int note = firstMidiNote; note <= lastMidiNote; ++note) {
            VoiceStringLayout layout{};
            if (!makeVoiceStringLayout(slot, note, layout)) return 12;
            if (layout.firstStringLane != slot * stringsPerVoiceSlot ||
                layout.activeStringCount != findPianoScale(note)->stringsPerNote ||
                layout.firstStringLane + layout.activeStringCount > maximumStringLanes) return 13;
        }
    }
    VoiceStringLayout invalidLayout{};
    if (makeVoiceStringLayout(maximumVoiceSlots, 60, invalidLayout) ||
        makeVoiceStringLayout(0, 20, invalidLayout) ||
        makeVoiceStringLayout(0, 109, invalidLayout)) return 14;
    StringScaleDerived invalid{};
    if (deriveStringScale(60, 192000.0, invalid)) return 7;
    if (deriveStringScale(20, 48000.0, invalid)) return 8;

    // Fixed-capacity SPSC MIDI transport: empty, full, FIFO, and slot reuse.
    {
        auto queue = std::make_unique<g1::audio::RealtimeMidiQueue>();
        g1::audio::MidiEvent event{};
        if (queue->tryPop(event)) return 15;
        for (std::size_t i = 0; i < g1::audio::midiQueueCapacity; ++i) {
            g1::audio::MidiEvent pushed{};
            pushed.sampleOffset = static_cast<std::uint32_t>(i);
            pushed.note = static_cast<std::uint8_t>(i % 128);
            if (!queue->tryPush(pushed)) return 16;
        }
        if (queue->tryPush({})) return 17;
        for (std::size_t i = 0; i < g1::audio::midiQueueCapacity; ++i) {
            if (!queue->tryPop(event) || event.sampleOffset != i ||
                event.note != static_cast<std::uint8_t>(i % 128)) return 18;
        }
        if (queue->tryPop(event)) return 19;
        for (std::uint32_t i = 0; i < 3u * g1::audio::midiQueueCapacity; ++i) {
            g1::audio::MidiEvent pushed{};
            pushed.sampleOffset = i;
            if (!queue->tryPush(pushed) || !queue->tryPop(event) ||
                event.sampleOffset != i) return 20;
        }
    }
    std::cout << "Validated MIDI queue and 88 notes at 44.1/48/96 kHz; rejected 192 kHz and out-of-range MIDI.\n";
    return 0;
}
