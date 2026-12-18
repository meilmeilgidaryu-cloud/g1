#pragma once
#include "MidiEventQueue.h"
#include "VoiceStringLayout.h"
#include "GpuPianoState.h"
#include <JuceHeader.h>
#include <array>
#include <atomic>
#include <cstdint>
#include <cmath>

// Dedicated non-audio thread owns the model-side MIDI state. The audio
// callback remains the sole producer of the SPSC queue.
class G1GpuModelWorker final : private juce::Thread
{
public:
    explicit G1GpuModelWorker(g1::audio::RealtimeMidiQueue& source)
        : juce::Thread("g1 CUDA model worker"), queue(source)
    {
        startThread(juce::Thread::Priority::high);
    }

    ~G1GpuModelWorker() override
    {
        stopAndJoin();
    }

    // Must be called before CUDA state teardown: the worker may be inside a
    // lane-configuration call while the processor is being destroyed.
    void stopAndJoin() noexcept
    {
        stopThread(-1);
    }

    std::uint32_t activeVoiceCount() const noexcept
    {
        return activeVoices.load(std::memory_order_relaxed);
    }

    std::uint64_t consumedEventCount() const noexcept
    {
        return consumedEvents.load(std::memory_order_relaxed);
    }

    void setSampleRate(double value) noexcept
    {
        if (std::isfinite(value) && value >= 44100.0 && value <= 96000.0)
            sampleRate.store(value, std::memory_order_relaxed);
    }

private:
    struct Voice {
        std::uint8_t note{};
        std::uint8_t channel{};
        float velocity{};
        std::uint16_t firstStringLane{};
        std::uint8_t activeStringCount{};
        bool active{};
        bool keyDown{};
    };

    void run() override
    {
        g1::audio::MidiEvent event{};
        while (!threadShouldExit()) {
            bool consumedAny = false;
            while (queue.tryPop(event)) {
                apply(event);
                consumedEvents.fetch_add(1, std::memory_order_relaxed);
                consumedAny = true;
            }
            if (!consumedAny)
                wait(1);
        }
    }

    void apply(const g1::audio::MidiEvent& event) noexcept
    {
        using g1::audio::MidiEventType;
        const auto type = static_cast<MidiEventType>(event.type);
        const auto channel = event.channel;
        if (channel == 0 || channel > sustain.size())
            return;

        if (type == MidiEventType::noteOn) {
            Voice* target = nullptr;
            for (auto& voice : voices)
                if (!voice.active) { target = &voice; break; }
            if (target == nullptr) {
                for (auto& voice : voices)
                    if (!voice.keyDown) { target = &voice; break; }
            }
            if (target == nullptr)
                target = &voices[0];

            const auto slot = static_cast<std::uint32_t>(target - voices.data());
            // Configure the note's three reserved GPU string lanes on this worker thread.
            // The audio callback never enters CUDA or takes the model-state mutex.
            if (g1::engine::queryState().allocated)
                g1::engine::configureVoiceStringLanes(slot, static_cast<int>(event.note),
                    sampleRate.load(std::memory_order_relaxed));
            g1::physics::VoiceStringLayout layout{};
            if (!g1::physics::makeVoiceStringLayout(slot, static_cast<int>(event.note), layout)) {
                *target = {};
            } else {
                *target = {event.note, channel, event.value, layout.firstStringLane,
                           layout.activeStringCount, true, true};
            }
        } else if (type == MidiEventType::noteOff) {
            for (auto& voice : voices) {
                if (voice.active && voice.keyDown && voice.channel == channel &&
                    voice.note == event.note) {
                    voice.keyDown = false;
                    if (!sustain[channel - 1])
                        voice.active = false;
                    break;
                }
            }
        } else if (type == MidiEventType::sustain) {
            const auto index = static_cast<std::size_t>(channel - 1);
            const bool wasDown = sustain[index];
            sustain[index] = event.value >= 0.5f;
            if (wasDown && !sustain[index])
                for (auto& voice : voices)
                    if (voice.active && voice.channel == channel && !voice.keyDown)
                        voice.active = false;
        } else if (type == MidiEventType::allNotesOff) {
            for (auto& voice : voices)
                if (voice.active && voice.channel == channel) {
                    voice.keyDown = false;
                    if (!sustain[channel - 1])
                        voice.active = false;
                }
        } else if (type == MidiEventType::allSoundOff) {
            for (auto& voice : voices)
                if (voice.active && voice.channel == channel)
                    voice = {};
        }

        std::uint32_t count = 0;
        for (const auto& voice : voices)
            count += voice.active ? 1u : 0u;
        activeVoices.store(count, std::memory_order_relaxed);
    }

    g1::audio::RealtimeMidiQueue& queue;
    std::array<Voice, 256> voices{};
    std::array<bool, 16> sustain{};
    std::atomic<double> sampleRate{96000.0};
    std::atomic<std::uint32_t> activeVoices{0};
    std::atomic<std::uint64_t> consumedEvents{0};
};
