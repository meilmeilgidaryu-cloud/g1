#include "PluginProcessor.h"
#include "GpuBackend.h"

namespace {
class G1AudioProcessorEditor final : public juce::AudioProcessorEditor
{
public:
    explicit G1AudioProcessorEditor(G1AudioProcessor& processor)
        : juce::AudioProcessorEditor(processor)
    {
        setSize(480, 190);
        title.setText("g1 Physical Piano — GPU backend", juce::dontSendNotification);
        title.setJustificationType(juce::Justification::centredLeft);
        addAndMakeVisible(title);
        budgetSelector.addItem("256 MiB", 256);\n        budgetSelector.addItem("512 MiB", 512);\n        budgetSelector.addItem("768 MiB (default)", 768);\n        budgetSelector.addItem("1024 MiB", 1024);\n        budgetSelector.addItem("1536 MiB (maximum)", 1536);\n        budgetSelector.setSelectedId(static_cast<int>(g1::gpu::defaultBudgetMiB));\n        addAndMakeVisible(budgetSelector);\n        initializeButton.setButtonText("Initialize GPU");
        initializeButton.onClick = [this] { initializeGpu(); };
        addAndMakeVisible(initializeButton);
        status.setText("GPU is not initialized. No CUDA context or VRAM is used yet.",
                       juce::dontSendNotification);
        status.setJustificationType(juce::Justification::centredLeft);
        status.setColour(juce::Label::textColourId, juce::Colours::lightgrey);
        addAndMakeVisible(status);
    }

    void paint(juce::Graphics& g) override { g.fillAll(getLookAndFeel().findColour(juce::ResizableWindow::backgroundColourId)); }
    void resized() override
    {
        auto area = getLocalBounds().reduced(16);
        title.setBounds(area.removeFromTop(28));
        area.removeFromTop(12);
        initializeButton.setBounds(area.removeFromTop(32).removeFromLeft(150));
        area.removeFromTop(10);
        status.setBounds(area.removeFromTop(42));
    }

private:
    void initializeGpu()
    {
#if G1_HAS_CUDA
        const auto result = g1::gpu::initialize(static_cast<std::uint32_t>(budgetSelector.getSelectedId()));
        if (result != g1::gpu::Status::ready)
        {
            status.setText("GPU initialization failed. Check CUDA runtime, SM 6.1 device, and free VRAM.",
                           juce::dontSendNotification);
            return;
        }
        const auto device = g1::gpu::queryDevice();
        status.setText(juce::String::formatted(
            "CUDA ready — SM %u.%u | g1 budget %.0f MiB | free VRAM %.0f MiB. Piano renderer is not yet connected.",
            device.computeMajor, device.computeMinor,
            device.budgetBytes / (1024.0 * 1024.0),
            device.freeBytes / (1024.0 * 1024.0)), juce::dontSendNotification);
#else
        status.setText("This build has no CUDA backend.", juce::dontSendNotification);
#endif
    }

    juce::Label title, status;
    juce::TextButton initializeButton;
};
} // namespace

G1AudioProcessor::G1AudioProcessor()
  : AudioProcessor(BusesProperties().withOutput("Output", juce::AudioChannelSet::stereo(), true)) {}

void G1AudioProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    currentSampleRate = sampleRate;
    maximumBlockSize = samplesPerBlock;
}
void G1AudioProcessor::releaseResources()
{
    // GPU initialization is user-controlled; do not reset a host-shared CUDA context.
}
void G1AudioProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi)
{
    juce::ScopedNoDenormals noDenormals;
    juce::ignoreUnused(midi, currentSampleRate, maximumBlockSize);
    // Keep output explicitly silent until the physical-model renderer is implemented.
    buffer.clear();
}
juce::AudioProcessorEditor* G1AudioProcessor::createEditor()
{
    return new G1AudioProcessorEditor(*this);
}
void G1AudioProcessor::getStateInformation(juce::MemoryBlock& dest) { dest.reset(); }
void G1AudioProcessor::setStateInformation(const void* data, int size) { juce::ignoreUnused(data, size); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new G1AudioProcessor(); }
