#pragma once
#include <JuceHeader.h>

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
private:
    // Internal audio and model state: FP32 only.
    double currentSampleRate = 96000.0;
    int maximumBlockSize = 0;
    bool gpuResourcesAcquired = false;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(G1AudioProcessor)
};
