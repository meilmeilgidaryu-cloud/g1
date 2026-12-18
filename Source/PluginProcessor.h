#pragma once
#include <JuceHeader.h>
#include <array>
#include <cstdint>
#include "VoiceStringLayout.h"
#include "MidiEventQueue.h"
#include "GpuModelWorker.h"
#include <atomic>
#include <memory>

class G1AudioProcessor final : public juce::AudioProcessor
{
public:
    G1AudioProcessor();
    ~G1AudioProcessor() override;
    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return JucePlugin_Name; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 12.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return "Default"; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock&) override;
    void setStateInformation(const void*, int) override;
    bool& gpuResourcesAcquiredState() noexcept { return gpuResourcesAcquired; }
    juce::MidiKeyboardState& midiKeyboardState() noexcept { return keyboardState; }
    double currentSampleRateForGpu() const noexcept { return currentSampleRate; }
    std::uint64_t renderedBlockCount() const noexcept { return modelWorker.renderedBlockCount(); }
    std::uint64_t audioUnderrunFrameCount() const noexcept { return modelWorker.audioUnderrunFrameCount(); }
    std::uint64_t renderFailureCount() const noexcept { return modelWorker.renderFailureCount(); }
    std::uint64_t outputOverflowCount() const noexcept { return modelWorker.outputOverflowCount(); }
    std::uint32_t activeModelVoiceCount() const noexcept { return modelWorker.activeVoiceCount(); }
    std::uint64_t hostMidiEventCount() const noexcept { return hostMidiEvents.load(std::memory_order_relaxed); }
    std::uint64_t hostMidiNoteOnCount() const noexcept { return hostMidiNoteOns.load(std::memory_order_relaxed); }
    std::uint64_t hostMidiNoteOffCount() const noexcept { return hostMidiNoteOffs.load(std::memory_order_relaxed); }
    std::uint64_t hostQueueFailureCount() const noexcept { return hostQueuePushFailures.load(std::memory_order_relaxed); }
    std::uint64_t hostProcessBlockCount() const noexcept { return hostProcessBlocks.load(std::memory_order_relaxed); }
private:
    // Internal audio and model state: FP32 only.
    double currentSampleRate = 96000.0;
    int maximumBlockSize = 0;
    bool gpuResourcesAcquired = false;
    juce::MidiKeyboardState keyboardState;

    // Fixed-size MIDI bookkeeping: no allocation or locking in processBlock.
    struct VoiceSlot {
        int note = -1;
        int channel = 0;
        float velocity = 0.0f;
        std::uint64_t age = 0;
        bool active = false;
        bool keyDown = false;
        std::uint16_t firstStringLane = 0;
        std::uint8_t activeStringCount = 0;
    };
    std::array<VoiceSlot, 256> voiceSlots{};
    std::array<bool, 16> sustainPedal{};
    std::uint64_t voiceAge = 0;
    void handleMidiMessage(const juce::MidiMessage& message) noexcept;
    // Keep the 65,536-event transport off the processor's stack; the
    // queue remains fixed-capacity and allocation-free during audio callbacks.
    std::unique_ptr<g1::audio::RealtimeMidiQueue> modelMidiQueue;
    G1GpuModelWorker modelWorker;
    std::atomic<std::uint64_t> droppedModelMidiEvents{0};
    std::atomic<std::uint64_t> hostMidiEvents{0};
    std::atomic<std::uint64_t> hostMidiNoteOns{0};
    std::atomic<std::uint64_t> hostMidiNoteOffs{0};
    std::atomic<std::uint64_t> hostQueuePushFailures{0};
    std::atomic<std::uint64_t> hostProcessBlocks{0};
    void enqueueModelMidiEvent(const juce::MidiMessage& message, std::uint32_t sampleOffset) noexcept;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(G1AudioProcessor)
};
