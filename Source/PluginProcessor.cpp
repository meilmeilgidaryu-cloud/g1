#include "PluginProcessor.h"

G1AudioProcessor::G1AudioProcessor()
  : AudioProcessor(BusesProperties().withOutput("Output", juce::AudioChannelSet::stereo(), true)) {}

void G1AudioProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    currentSampleRate = sampleRate;
    maximumBlockSize = samplesPerBlock;
}
void G1AudioProcessor::releaseResources()
{
    // CUDA context/VRAM will be released by explicit engine deactivation.
}
void G1AudioProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi)
{
    juce::ScopedNoDenormals noDenormals;
    juce::ignoreUnused(midi, currentSampleRate, maximumBlockSize);
    // Intentional silent scaffold. No oscillator/sample placeholder is presented as a piano.
    buffer.clear();
}
juce::AudioProcessorEditor* G1AudioProcessor::createEditor()
{
    return new juce::GenericAudioProcessorEditor(*this);
}
void G1AudioProcessor::getStateInformation(juce::MemoryBlock& dest) { dest.reset(); }
void G1AudioProcessor::setStateInformation(const void* data, int size) { juce::ignoreUnused(data, size); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new G1AudioProcessor(); }
