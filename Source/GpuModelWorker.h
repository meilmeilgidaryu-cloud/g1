#pragma once
#include "MidiEventQueue.h"
#include "VoiceStringLayout.h"
#include "GpuPianoState.h"
#include "G1SessionLog.h"
#include <JuceHeader.h>
#include <array>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>
#include <chrono>

// Dedicated non-audio thread owns the model-side MIDI state. The audio
// callback remains the sole producer of the SPSC queue.
class G1GpuModelWorker final : private juce::Thread
{
public:
    explicit G1GpuModelWorker(g1::audio::RealtimeMidiQueue& source)
        : juce::Thread("g1 CUDA model worker"),
          compressionFrames(static_cast<std::size_t>(g1::engine::maximumRenderBlockFrames) *
                            g1::engine::maximumVoices * g1::engine::stringsPerVoice, 0.0f),
          velocityFrames(compressionFrames.size(), 0.0f),
          outputFrames(g1::engine::maximumRenderBlockFrames, 0.0f),
          blockEvents(g1::audio::midiQueueCapacity),
          queue(source)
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
        G1SessionLog::write("Worker stop requested");
        stopThread(-1);
        G1SessionLog::write("Worker thread joined");
    }

    std::uint32_t activeVoiceCount() const noexcept
    {
        return activeVoices.load(std::memory_order_relaxed);
    }

    std::uint64_t consumedEventCount() const noexcept
    {
        return consumedEvents.load(std::memory_order_relaxed);
    }

    std::uint64_t renderedBlockCount() const noexcept
    {
        return renderedBlocks.load(std::memory_order_relaxed);
    }
    std::uint64_t audioUnderrunFrameCount() const noexcept
    {
        return underrunFrames.load(std::memory_order_relaxed);
    }
    std::uint64_t renderFailureCount() const noexcept
    {
        return renderFailures.load(std::memory_order_relaxed);
    }
    std::uint64_t outputOverflowCount() const noexcept
    {
        return outputOverflows.load(std::memory_order_relaxed);
    }

    int readAudio(float* destination, int frames) noexcept
    {
        if (destination == nullptr || frames <= 0) return 0;
        const auto read = audioRead.load(std::memory_order_relaxed);
        const auto write = audioWrite.load(std::memory_order_acquire);
        const auto available = static_cast<std::uint32_t>(write - read);
        const auto count = juce::jmin(static_cast<std::uint32_t>(frames), available);
        for (std::uint32_t i = 0; i < count; ++i)
            destination[i] = audioSamples[(read + i) & (audioCapacity - 1u)];
        audioRead.store(read + count, std::memory_order_release);
        if (count < static_cast<std::uint32_t>(frames))
            underrunFrames.fetch_add(static_cast<std::uint32_t>(frames) - count,
                                      std::memory_order_relaxed);
        return static_cast<int>(count);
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
        bool hammerActive{};
        bool releasing{};
        float hammerPeak{};
        std::uint32_t hammerAge{};
        std::uint32_t releaseAge{};
    };

    static constexpr std::uint32_t audioCapacity = 65536u;
    std::array<float, audioCapacity> audioSamples{};
    alignas(64) std::atomic<std::uint64_t> audioWrite{0};
    alignas(64) std::atomic<std::uint64_t> audioRead{0};
    std::atomic<std::uint64_t> renderedBlocks{0};
    std::atomic<std::uint64_t> underrunFrames{0};
    std::atomic<std::uint64_t> renderFailures{0};
    std::atomic<std::uint64_t> outputOverflows{0};
    std::atomic<std::uint64_t> renderCommands{0}, eventsPerBlock{0};
    std::atomic<std::uint64_t> noteOnSeen{0}, noteOnConfigured{0}, noteOnRejected{0};
    std::atomic<std::uint64_t> noteOffSeen{0}, invalidChannels{0};
    std::atomic<std::uint64_t> gpuUnavailableBlocks{0}, zeroInputBlocks{0}, nonZeroInputBlocks{0};
    std::atomic<std::uint32_t> maxCompressionBits{0}, maxVelocityBits{0};
    std::atomic<std::uint64_t> lastDiagnosticBlock{0};
    std::atomic<std::uint64_t> lastRenderMicros{0}, maxRenderMicros{0};

    bool writeAudio(const float* source, std::uint32_t frames) noexcept
    {
        const auto write = audioWrite.load(std::memory_order_relaxed);
        const auto read = audioRead.load(std::memory_order_acquire);
        if (frames > audioCapacity - static_cast<std::uint32_t>(write - read))
            return false;
        for (std::uint32_t i = 0; i < frames; ++i)
            audioSamples[(write + i) & (audioCapacity - 1u)] = source[i];
        audioWrite.store(write + frames, std::memory_order_release);
        return true;
    }

    void renderBlock(const g1::audio::MidiEvent* events, std::uint32_t eventCount,
                     std::uint32_t frames) noexcept
    {
        if (frames == 0 || frames > g1::engine::maximumRenderBlockFrames) return;
        // MIDI may arrive before the user initializes the CUDA backend.
        // Do not issue a doomed render or count it as a synthesis failure.
        const auto commandNumber = renderCommands.fetch_add(1, std::memory_order_relaxed) + 1u;
        const bool collectDiagnostics = (commandNumber % 128u) == 0u;
        eventsPerBlock.fetch_add(eventCount, std::memory_order_relaxed);
        for (std::uint32_t i = 0; i < eventCount; ++i) {
            const auto t = static_cast<g1::audio::MidiEventType>(events[i].type);
            if (t == g1::audio::MidiEventType::noteOn) noteOnSeen.fetch_add(1, std::memory_order_relaxed);
            if (t == g1::audio::MidiEventType::noteOff) noteOffSeen.fetch_add(1, std::memory_order_relaxed);
        }
        if (!g1::engine::queryState().allocated) {
            const auto count = gpuUnavailableBlocks.fetch_add(1, std::memory_order_relaxed) + 1;
            if (count == 1 || (count % 64u) == 0u)
                G1SessionLog::write("DIAG_GPU_STATE_UNAVAILABLE blocks=" + juce::String(static_cast<juce::int64>(count))
                    + " queuedNoteOn=" + juce::String(static_cast<juce::int64>(noteOnSeen.load()))
                    + " queuedEvents=" + juce::String(static_cast<juce::int64>(eventsPerBlock.load())));
            return;
        }
        constexpr std::uint32_t lanes = g1::engine::maximumVoices * g1::engine::stringsPerVoice;
        const auto activeElements = static_cast<std::size_t>(frames) * lanes;
        std::fill_n(compressionFrames.data(), activeElements, 0.0f);
        std::fill_n(velocityFrames.data(), activeElements, 0.0f);
        std::fill_n(outputFrames.data(), frames, 0.0f);
        const float sr = static_cast<float>(sampleRate.load(std::memory_order_relaxed));
        float blockMaxCompression = 0.0f, blockMaxVelocity = 0.0f;
        std::uint32_t eventIndex = 0;
        constexpr std::uint32_t maximumReleaseFrames = 12u * 96000u;
        for (std::uint32_t frame = 0; frame < frames; ++frame) {
            while (eventIndex < eventCount && events[eventIndex].sampleOffset <= frame) {
                apply(events[eventIndex]);
                ++eventIndex;
            }
            for (const auto& voice : voices) {
                if (!voice.active || !voice.hammerActive) continue;
                constexpr float attackSeconds = 0.00035f;
                constexpr float releaseSeconds = 0.0025f;
                const float t = static_cast<float>(voice.hammerAge) / sr;
                if (t >= 0.015f) continue;
                // A hammer strike must have a rising compression phase before
                // release. Starting at peak compression with negative velocity
                // made the Kelvin-Voigt term oppose the spring force immediately,
                // often clamping the contact force to zero.
                const float attack = std::exp(-t / attackSeconds);
                const float release = std::exp(-t / releaseSeconds);
                const float compressionShape = (1.0f - attack) * release;
                const float x = voice.hammerPeak * compressionShape;
                const float v = voice.hammerPeak * release *
                    (attack / attackSeconds - (1.0f - attack) / releaseSeconds);
                for (std::uint32_t string = 0; string < voice.activeStringCount; ++string) {
                    const auto lane = static_cast<std::uint32_t>(voice.firstStringLane) + string;
                    const auto index = static_cast<std::size_t>(frame) * lanes + lane;
                    compressionFrames[index] = x;
                    velocityFrames[index] = v;
                    blockMaxCompression = std::max(blockMaxCompression, std::abs(x));
                    blockMaxVelocity = std::max(blockMaxVelocity, std::abs(v));
                }
            }
            for (auto& voice : voices) {
                if (voice.hammerActive && voice.hammerAge < 0xffffffffu)
                    ++voice.hammerAge;
                if (voice.active && voice.releasing) {
                    if (voice.releaseAge < maximumReleaseFrames)
                        ++voice.releaseAge;
                    if (voice.releaseAge >= static_cast<std::uint32_t>(12.0f * sr))
                        voice = {};
                }
            }
        }
        while (eventIndex < eventCount) apply(events[eventIndex++]);
        // Release-tail expiry can deactivate voices without another MIDI event.
        // Keep pickup normalization tied to the actual sounding voice count.
        std::uint32_t actualActiveVoices = 0;
        for (const auto& voice : voices) actualActiveVoices += voice.active ? 1u : 0u;
        activeVoices.store(actualActiveVoices, std::memory_order_relaxed);
        auto updateMax = [](std::atomic<std::uint32_t>& dst, float value) {
            std::uint32_t bits = 0; std::memcpy(&bits, &value, sizeof(bits));
            auto old = dst.load(std::memory_order_relaxed);
            while (old < bits && !dst.compare_exchange_weak(old, bits, std::memory_order_relaxed)) {}
        };
        updateMax(maxCompressionBits, blockMaxCompression);
        updateMax(maxVelocityBits, blockMaxVelocity);
        if (blockMaxCompression > 0.0f || blockMaxVelocity > 0.0f) nonZeroInputBlocks.fetch_add(1, std::memory_order_relaxed);
        else zeroInputBlocks.fetch_add(1, std::memory_order_relaxed);
        g1::engine::RenderDiagnostics renderDiagnostics{};
        const auto soundingVoiceCount = std::max(1u, activeVoices.load(std::memory_order_relaxed));
        const float outputNormalization = 1.0f / std::sqrt(
            static_cast<float>(soundingVoiceCount * g1::engine::stringsPerVoice));
        const auto renderStart = std::chrono::steady_clock::now();
        if (!g1::engine::queryState().allocated ||
            !g1::engine::renderCoupledBlock(compressionFrames.data(), velocityFrames.data(),
                                            outputFrames.data(), frames, 1.0f / sr, outputNormalization,
                                            collectDiagnostics ? &renderDiagnostics : nullptr)) {
            const auto failures = renderFailures.fetch_add(1, std::memory_order_relaxed) + 1;
            G1SessionLog::write("CUDA render failed; failureCount=" + juce::String(static_cast<juce::int64>(failures)));
            return;
        }
        const auto renderEnd = std::chrono::steady_clock::now();
        const auto renderMicros = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(renderEnd - renderStart).count());
        lastRenderMicros.store(renderMicros, std::memory_order_relaxed);
        auto previousMaxMicros = maxRenderMicros.load(std::memory_order_relaxed);
        while (previousMaxMicros < renderMicros && !maxRenderMicros.compare_exchange_weak(previousMaxMicros, renderMicros, std::memory_order_relaxed)) {}
        float peak = 0.0f;
        double sumSquares = 0.0;
        std::uint32_t nonFinite = 0;
        for (std::uint32_t i = 0; i < frames; ++i) {
            const float sample = outputFrames[i];
            if (!std::isfinite(sample)) { ++nonFinite; continue; }
            peak = std::max(peak, std::abs(sample));
            sumSquares += static_cast<double>(sample) * sample;
        }
        const auto nextBlock = renderedBlocks.load(std::memory_order_relaxed) + 1;
        if (collectDiagnostics || nonFinite != 0u) {
            const double rms = std::sqrt(sumSquares / static_cast<double>(frames));
            G1SessionLog::write("CUDA audio block=" + juce::String(static_cast<juce::int64>(nextBlock))
                + " frames=" + juce::String(frames) + " peak=" + juce::String(peak, 9)
                + " rms=" + juce::String(rms, 9) + " nonFinite=" + juce::String(nonFinite)
                + (collectDiagnostics
                    ? " contactForceMax=" + juce::String(renderDiagnostics.maxHammerContactForce, 9)
                      + " pickupMax=" + juce::String(renderDiagnostics.maxStringPickup, 12)
                      + " bridgeReactionMax=" + juce::String(renderDiagnostics.maxBridgeReactionForce, 9)
                      + " boardDisplacementMax=" + juce::String(renderDiagnostics.maxSoundboardDisplacement, 12)
                      + " h2dUs=" + juce::String(renderDiagnostics.hostToDeviceMicros, 1)
                      + " kernelUs=" + juce::String(renderDiagnostics.kernelMicros, 1)
                      + " d2hUs=" + juce::String(renderDiagnostics.deviceToHostMicros, 1)
                    : juce::String())
                + " activeVoices=" + juce::String(activeVoices.load(std::memory_order_relaxed)));
        }
        // Do not publish stale audio after the host has begun tearing down
        // the processor; the consumer may already have stopped draining the ring.
        if (!threadShouldExit()) {
            if (writeAudio(outputFrames.data(), frames))
                renderedBlocks.fetch_add(1, std::memory_order_relaxed);
            else {
                const auto overflows = outputOverflows.fetch_add(1, std::memory_order_relaxed) + 1;
                G1SessionLog::write("Audio output ring overflow; count=" + juce::String(static_cast<juce::int64>(overflows)));
            }
        }
        const auto blockNumber = renderedBlocks.load(std::memory_order_relaxed);
        auto previous = lastDiagnosticBlock.load(std::memory_order_relaxed);
        if (blockNumber >= previous + 128u && lastDiagnosticBlock.compare_exchange_strong(previous, blockNumber, std::memory_order_relaxed)) {
            const auto state = g1::engine::queryState();
            float maxC = 0.0f, maxV = 0.0f;
            const auto cb = maxCompressionBits.load(std::memory_order_relaxed), vb = maxVelocityBits.load(std::memory_order_relaxed);
            std::memcpy(&maxC, &cb, sizeof(maxC)); std::memcpy(&maxV, &vb, sizeof(maxV));
            G1SessionLog::write("DIAG_SUMMARY blocks=" + juce::String(static_cast<juce::int64>(blockNumber))
                + " renderCommands=" + juce::String(static_cast<juce::int64>(renderCommands.load()))
                + " events=" + juce::String(static_cast<juce::int64>(eventsPerBlock.load()))
                + " noteOnSeen=" + juce::String(static_cast<juce::int64>(noteOnSeen.load()))
                + " noteOnConfigured=" + juce::String(static_cast<juce::int64>(noteOnConfigured.load()))
                + " noteOnRejected=" + juce::String(static_cast<juce::int64>(noteOnRejected.load()))
                + " noteOff=" + juce::String(static_cast<juce::int64>(noteOffSeen.load()))
                + " invalidChannels=" + juce::String(static_cast<juce::int64>(invalidChannels.load()))
                + " gpuUnavailableBlocks=" + juce::String(static_cast<juce::int64>(gpuUnavailableBlocks.load()))
                + " activeVoices=" + juce::String(activeVoices.load())
                + " zeroInputBlocks=" + juce::String(static_cast<juce::int64>(zeroInputBlocks.load()))
                + " nonZeroInputBlocks=" + juce::String(static_cast<juce::int64>(nonZeroInputBlocks.load()))
                + " maxCompression=" + juce::String(maxC, 12) + " maxVelocity=" + juce::String(maxV, 12)
                + " renderFailures=" + juce::String(static_cast<juce::int64>(renderFailures.load()))
                + " outputOverflows=" + juce::String(static_cast<juce::int64>(outputOverflows.load()))
                + " underrunFrames=" + juce::String(static_cast<juce::int64>(underrunFrames.load()))
                + " renderUsLast=" + juce::String(static_cast<juce::int64>(lastRenderMicros.load()))
                + " renderUsMax=" + juce::String(static_cast<juce::int64>(maxRenderMicros.load()))
                + " renderBudgetUs=" + juce::String(static_cast<juce::int64>(1000000.0 * 480.0 / sampleRate.load()))
                + " outputBufferedFrames=" + juce::String(static_cast<juce::int64>(audioWrite.load(std::memory_order_relaxed) - audioRead.load(std::memory_order_relaxed)))
                + " stateAllocated=" + juce::String(state.allocated ? 1 : 0)
                + " stateBytes=" + juce::String(static_cast<juce::int64>(state.bytes))
                + " voices=" + juce::String(state.voices) + " stringsPerVoice=" + juce::String(state.stringsPerVoice)
                + " soundboardModes=" + juce::String(state.soundboardModes));
        }
    }

    void run() override
    {
        G1SessionLog::write("CUDA model worker thread started");
        g1::audio::MidiEvent event{};
        std::uint32_t eventCount = 0;
        while (!threadShouldExit()) {
            bool consumedAny = false;
            while (queue.tryPop(event)) {
                consumedAny = true;
                if (static_cast<g1::audio::MidiEventType>(event.type) ==
                    g1::audio::MidiEventType::renderBlock) {
                    renderBlock(blockEvents.data(), eventCount, event.frameCount);
                    eventCount = 0;
                    continue;
                }
                if (eventCount < blockEvents.size()) blockEvents[eventCount++] = event;
                consumedEvents.fetch_add(1, std::memory_order_relaxed);
            }
            if (!consumedAny) wait(1);
        }
        G1SessionLog::write("CUDA model worker thread exiting");
    }

    void apply(const g1::audio::MidiEvent& event) noexcept
    {
        using g1::audio::MidiEventType;
        const auto type = static_cast<MidiEventType>(event.type);
        const auto channel = event.channel;
        if (channel == 0 || channel > sustain.size()) { invalidChannels.fetch_add(1, std::memory_order_relaxed); return; }

        if (type == MidiEventType::noteOn) {
            Voice* target = nullptr;
            for (auto& voice : voices)
                if (!voice.active) { target = &voice; break; }
            if (target == nullptr) {
                // Reclaim the oldest release tail before stealing a held key.
                for (auto& voice : voices)
                    if (voice.releasing &&
                        (target == nullptr || voice.releaseAge > target->releaseAge))
                        target = &voice;
            }
            if (target == nullptr)
                target = &voices[0];

            const auto slot = static_cast<std::uint32_t>(target - voices.data());
            // Configure the note's three reserved GPU string lanes on this worker thread.
            // The audio callback never enters CUDA or takes the model-state mutex.
            // A voice must not become active unless its physical string lanes
            // were configured successfully on the CUDA worker thread.
            if (!g1::engine::queryState().allocated ||
                !g1::engine::configureVoiceStringLanes(slot, static_cast<int>(event.note),
                    sampleRate.load(std::memory_order_relaxed))) {
                noteOnRejected.fetch_add(1, std::memory_order_relaxed);
                *target = {};
                return;
            }
            g1::physics::VoiceStringLayout layout{};
            if (!g1::physics::makeVoiceStringLayout(slot, static_cast<int>(event.note), layout)) {
                noteOnRejected.fetch_add(1, std::memory_order_relaxed);
                *target = {};
            } else {
                noteOnConfigured.fetch_add(1, std::memory_order_relaxed);
                *target = {};
                target->note = event.note;
                target->channel = channel;
                target->velocity = event.value;
                target->firstStringLane = layout.firstStringLane;
                target->activeStringCount = layout.activeStringCount;
                target->active = true;
                target->keyDown = true;
                target->hammerActive = true;
                target->hammerPeak = 0.00045f * event.value;
            }
        } else if (type == MidiEventType::noteOff) {
            for (auto& voice : voices) {
                if (voice.active && voice.keyDown && voice.channel == channel &&
                    voice.note == event.note) {
                    voice.keyDown = false;
                    if (!sustain[channel - 1]) {
                        voice.releasing = true;
                        voice.releaseAge = 0;
                        voice.hammerActive = false;
                    }
                    break;
                }
            }
        } else if (type == MidiEventType::sustain) {
            const auto index = static_cast<std::size_t>(channel - 1);
            const bool wasDown = sustain[index];
            sustain[index] = event.value >= 0.5f;
            if (wasDown && !sustain[index])
                for (auto& voice : voices)
                    if (voice.active && voice.channel == channel && !voice.keyDown) {
                        voice.releasing = true;
                        voice.releaseAge = 0;
                        voice.hammerActive = false;
                    }
        } else if (type == MidiEventType::allNotesOff) {
            for (auto& voice : voices)
                if (voice.active && voice.channel == channel) {
                    voice.keyDown = false;
                    if (!sustain[channel - 1]) {
                        voice.releasing = true;
                        voice.releaseAge = 0;
                        voice.hammerActive = false;
                    }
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

    // Allocated once before the worker thread starts; renderBlock performs no
    // per-block heap allocations for its CUDA input/output staging buffers.
    std::vector<float> compressionFrames;
    std::vector<float> velocityFrames;
    std::vector<float> outputFrames;
    std::vector<g1::audio::MidiEvent> blockEvents;
    g1::audio::RealtimeMidiQueue& queue;
    std::array<Voice, 256> voices{};
    std::array<bool, 16> sustain{};
    std::atomic<double> sampleRate{96000.0};
    std::atomic<std::uint32_t> activeVoices{0};
    std::atomic<std::uint64_t> consumedEvents{0};
};
