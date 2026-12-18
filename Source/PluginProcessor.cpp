#include "PluginProcessor.h"
#include "GpuBackend.h"
#include "GpuPianoState.h"

namespace {
class G1AudioProcessorEditor final : public juce::AudioProcessorEditor
{
public:
    explicit G1AudioProcessorEditor(G1AudioProcessor& processor)
        : juce::AudioProcessorEditor(processor), owner(processor)
    {
        setSize(480, 190);
        title.setText("g1 Physical Piano - GPU backend", juce::dontSendNotification);
        title.setJustificationType(juce::Justification::centredLeft);
        addAndMakeVisible(title);

        budgetSelector.addItem("256 MiB", 256);
        budgetSelector.addItem("512 MiB", 512);
        budgetSelector.addItem("768 MiB (default)", 768);
        budgetSelector.addItem("1024 MiB", 1024);
        budgetSelector.addItem("1536 MiB (maximum)", 1536);
        budgetSelector.setSelectedId(static_cast<int>(g1::gpu::defaultBudgetMiB));
        addAndMakeVisible(budgetSelector);

        initializeButton.setButtonText("Initialize GPU");
        initializeButton.onClick = [this] { initializeGpu(); };
        addAndMakeVisible(initializeButton);

        status.setText("GPU is not initialized. CUDA context and VRAM remain unused.",
                       juce::dontSendNotification);
        status.setJustificationType(juce::Justification::centredLeft);
        status.setColour(juce::Label::textColourId, juce::Colours::lightgrey);
        addAndMakeVisible(status);
    }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(getLookAndFeel().findColour(juce::ResizableWindow::backgroundColourId));
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced(16);
        title.setBounds(area.removeFromTop(28));
        area.removeFromTop(10);
        budgetSelector.setBounds(area.removeFromTop(30).removeFromLeft(220));
        area.removeFromTop(8);
        initializeButton.setBounds(area.removeFromTop(32).removeFromLeft(160));
        area.removeFromTop(8);
        status.setBounds(area.removeFromTop(48));
    }

private:
    void initializeGpu()
    {
        if (owner.gpuResourcesAcquiredState()) {
            status.setText("GPU resources are already acquired by this plugin instance.", juce::dontSendNotification);
            return;
        }
#if G1_HAS_CUDA
        const auto selectedBudget = static_cast<std::uint32_t>(budgetSelector.getSelectedId());
        const auto result = g1::gpu::initialize(selectedBudget);
        if (result != g1::gpu::Status::ready)
        {
            status.setText("GPU initialization failed. Check CUDA runtime, SM 6.1 device, and free VRAM.",
                           juce::dontSendNotification);
            return;
        }

        if (!g1::engine::initializeDeviceState()) {
            g1::gpu::shutdown();
            status.setText("CUDA ready, but piano state allocation failed within the VRAM budget.", juce::dontSendNotification);
            return;
        }
        owner.gpuResourcesAcquiredState() = true;
        const auto device = g1::gpu::queryDevice();
        const auto engine = g1::engine::queryState();
        status.setText(juce::String::formatted(
            "CUDA SM %u.%u | %.0f MiB budget | %.1f MiB reserved. %u voices, shared %u-mode soundboard state allocated; renderer not connected.",
            device.computeMajor, device.computeMinor,
            static_cast<double>(device.budgetBytes) / (1024.0 * 1024.0),
            static_cast<double>(device.reservedBytes) / (1024.0 * 1024.0),
            engine.voices, engine.soundboardModes), juce::dontSendNotification);
#else
        status.setText("This build has no CUDA backend.", juce::dontSendNotification);
#endif
    }

    G1AudioProcessor& owner;
    juce::Label title, status;
    juce::ComboBox budgetSelector;
    juce::TextButton initializeButton;
};
} // namespace

G1AudioProcessor::~G1AudioProcessor()
{
#if G1_HAS_CUDA
    if (gpuResourcesAcquired) {
        g1::engine::shutdownDeviceState();
        g1::gpu::shutdown();
    }
#endif
}

G1AudioProcessor::G1AudioProcessor()
    : AudioProcessor(BusesProperties().withOutput("Output", juce::AudioChannelSet::stereo(), true))
{
}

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
