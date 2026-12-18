#include "PluginProcessor.h"
#include "GpuBackend.h"
#include "GpuPianoState.h"
#include "G1SessionLog.h"

namespace {
class G1AudioProcessorEditor final : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit G1AudioProcessorEditor(G1AudioProcessor& processor)
        : juce::AudioProcessorEditor(processor), owner(processor), keyboard(owner.midiKeyboardState(), juce::MidiKeyboardComponent::horizontalKeyboard)
    {
        setSize(760, 300);
        title.setText("g1 Physical Piano - GPU backend", juce::dontSendNotification);
        title.setJustificationType(juce::Justification::centredLeft);
        addAndMakeVisible(title);

        budgetSelector.addItem("256 MiB", 256);
        budgetSelector.addItem("512 MiB", 512);
        budgetSelector.addItem("768 MiB (maximum)", 768);
        budgetSelector.setSelectedId(static_cast<int>(g1::gpu::defaultBudgetMiB));
        addAndMakeVisible(budgetSelector);

        initializeButton.setButtonText("Initialize GPU");
        initializeButton.onClick = [this] { initializeGpu(); };
        addAndMakeVisible(initializeButton);

        keyboard.setAvailableRange(21, 108);
        keyboard.setKeyWidth(16.0f);
        addAndMakeVisible(keyboard);
        diagnostics.setText("MIDI 0 | rendered 0 | underrun 0 | CUDA failures 0", juce::dontSendNotification);
        diagnostics.setJustificationType(juce::Justification::centredLeft);
        addAndMakeVisible(diagnostics);
        startTimerHz(4);
        G1SessionLog::write("Editor opened; session log: " + G1SessionLog::path());

        status.setText("GPU is not initialized. CUDA context and VRAM remain unused.",
                       juce::dontSendNotification);
        status.setJustificationType(juce::Justification::centredLeft);
        status.setColour(juce::Label::textColourId, juce::Colours::lightgrey);
        addAndMakeVisible(status);
    }

    ~G1AudioProcessorEditor() override { stopTimer(); }

    void timerCallback() override
    {
        diagnostics.setText(juce::String::formatted("GPU voices %u | rendered blocks %llu | underrun frames %llu | render failures %llu | output overflows %llu",
            owner.activeModelVoiceCount(),
            static_cast<unsigned long long>(owner.renderedBlockCount()),
            static_cast<unsigned long long>(owner.audioUnderrunFrameCount()),
            static_cast<unsigned long long>(owner.renderFailureCount()),
            static_cast<unsigned long long>(owner.outputOverflowCount())), juce::dontSendNotification);
        if ((++diagnosticTicks % 4) == 0) {
            G1SessionLog::write(diagnostics.getText()
                + " | HOST_DIAG midiEvents=" + juce::String(static_cast<juce::int64>(owner.hostMidiEventCount()))
                + " noteOn=" + juce::String(static_cast<juce::int64>(owner.hostMidiNoteOnCount()))
                + " noteOff=" + juce::String(static_cast<juce::int64>(owner.hostMidiNoteOffCount()))
                + " queuePushFailures=" + juce::String(static_cast<juce::int64>(owner.hostQueueFailureCount()))
                + " processBlocks=" + juce::String(static_cast<juce::int64>(owner.hostProcessBlockCount())));
        }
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
        status.setBounds(area.removeFromTop(42));
        area.removeFromTop(6);
        diagnostics.setBounds(area.removeFromTop(24));
        area.removeFromTop(8);
        keyboard.setBounds(area.removeFromTop(100));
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
            G1SessionLog::write("GPU initialization failed; status=" + juce::String(static_cast<int>(result)));
            status.setText("GPU initialization failed. Check CUDA runtime, SM 6.1 device, and free VRAM.",
                           juce::dontSendNotification);
            return;
        }

        if (!g1::engine::initializeDeviceState()) {
            g1::gpu::shutdown();
            G1SessionLog::write("CUDA initialized but piano device-state allocation failed");
            status.setText("CUDA ready, but piano state allocation failed within the VRAM budget.", juce::dontSendNotification);
            return;
        }
        if (!g1::engine::initializeAnalyticalCalibration(owner.currentSampleRateForGpu())) {
            g1::engine::shutdownDeviceState();
            g1::gpu::shutdown();
            G1SessionLog::write("Analytical string/soundboard initialization failed");
            status.setText("GPU memory allocated, but analytical string/soundboard initialization failed.", juce::dontSendNotification);
            return;
        }
        owner.gpuResourcesAcquiredState() = true;
        G1SessionLog::write("GPU initialized successfully");
        const auto device = g1::gpu::queryDevice();
        const auto engine = g1::engine::queryState();
        status.setText(juce::String::formatted(
            "CUDA SM %u.%u | %.0f MiB budget | %.1f MiB reserved. %u voices, shared %u-mode soundboard; GPU render worker active (one-block latency).",
            device.computeMajor, device.computeMinor,
            static_cast<double>(device.budgetBytes) / (1024.0 * 1024.0),
            static_cast<double>(device.reservedBytes) / (1024.0 * 1024.0),
            engine.voices, engine.soundboardModes), juce::dontSendNotification);
#else
        status.setText("This build has no CUDA backend.", juce::dontSendNotification);
#endif
    }

    unsigned diagnosticTicks = 0;
    G1AudioProcessor& owner;
    juce::Label title, status, diagnostics;
    juce::ComboBox budgetSelector;
    juce::MidiKeyboardComponent keyboard;
    juce::TextButton initializeButton;
};
} // namespace

G1AudioProcessor::~G1AudioProcessor()
{
    G1SessionLog::write("Processor destructor entered; stopping CUDA model worker");
    modelWorker.stopAndJoin();
    G1SessionLog::write("CUDA model worker stopped");
#if G1_HAS_CUDA
    if (gpuResourcesAcquired) {
        G1SessionLog::write("CUDA device-state shutdown begin");
        g1::engine::shutdownDeviceState();
        G1SessionLog::write("CUDA device-state shutdown complete; CUDA runtime shutdown begin");
        g1::gpu::shutdown();
        G1SessionLog::write("CUDA runtime shutdown complete");
    }
#endif
}

G1AudioProcessor::G1AudioProcessor()
    : AudioProcessor(BusesProperties().withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      modelMidiQueue(std::make_unique<g1::audio::RealtimeMidiQueue>()),
      modelWorker(*modelMidiQueue)
{
    G1SessionLog::write("Audio processor constructed");
}

void G1AudioProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    G1SessionLog::write("prepareToPlay sampleRate=" + juce::String(sampleRate, 1) + " blockSize=" + juce::String(samplesPerBlock));
    currentSampleRate = sampleRate;
    maximumBlockSize = samplesPerBlock;
    modelWorker.setSampleRate(sampleRate);
}

void G1AudioProcessor::releaseResources()
{
    // GPU initialization is user-controlled; do not reset a host-shared CUDA context.
}

void G1AudioProcessor::handleMidiMessage(const juce::MidiMessage& message) noexcept
{
    const int channel = juce::jlimit(1, 16, message.getChannel());
    const auto channelIndex = static_cast<std::size_t>(channel - 1);

    if (message.isController() && message.getControllerNumber() == 64) {
        const bool pressed = message.getControllerValue() >= 64;
        const bool wasPressed = sustainPedal[channelIndex];
        sustainPedal[channelIndex] = pressed;
        if (wasPressed && !pressed) {
            for (auto& voice : voiceSlots)
                if (voice.active && voice.channel == channel && !voice.keyDown)
                    voice.active = false;
        }
        return;
    }

    if (message.isAllSoundOff()) {
        for (auto& voice : voiceSlots)
            if (voice.active && voice.channel == channel)
                voice = {};
        return;
    }

    if (message.isAllNotesOff()) {
        for (auto& voice : voiceSlots) {
            if (voice.active && voice.channel == channel) {
                voice.keyDown = false;
                if (!sustainPedal[channelIndex])
                    voice.active = false;
            }
        }
        return;
    }

    if (message.isNoteOn()) {
        g1::physics::VoiceStringLayout stringLayout{};
        if (!g1::physics::makeVoiceStringLayout(0, message.getNoteNumber(), stringLayout))
            return;
        VoiceSlot* selected = nullptr;
        // Prefer an unused slot, then the oldest released/sustained slot,
        // and only then steal the oldest physically held note.
        for (auto& voice : voiceSlots) {
            if (!voice.active) { selected = &voice; break; }
        }
        if (selected == nullptr) {
            for (auto& voice : voiceSlots) {
                if (!voice.keyDown && (selected == nullptr || voice.age < selected->age))
                    selected = &voice;
            }
        }
        if (selected == nullptr) {
            for (auto& voice : voiceSlots)
                if (selected == nullptr || voice.age < selected->age)
                    selected = &voice;
        }
        if (selected != nullptr) {
            const auto slotIndex = static_cast<std::uint32_t>(selected - voiceSlots.data());
            if (!g1::physics::makeVoiceStringLayout(slotIndex, message.getNoteNumber(), stringLayout))
                return;
            selected->firstStringLane = stringLayout.firstStringLane;
            selected->activeStringCount = stringLayout.activeStringCount;
            selected->note = message.getNoteNumber();
            selected->channel = channel;
            selected->velocity = message.getFloatVelocity();
            selected->age = ++voiceAge;
            selected->active = true;
            selected->keyDown = true;
        }
        return;
    }

    if (message.isNoteOff()) {
        VoiceSlot* oldestMatch = nullptr;
        for (auto& voice : voiceSlots) {
            if (voice.active && voice.keyDown && voice.channel == channel &&
                voice.note == message.getNoteNumber() &&
                (oldestMatch == nullptr || voice.age < oldestMatch->age))
                oldestMatch = &voice;
        }
        if (oldestMatch != nullptr) {
            oldestMatch->keyDown = false;
            if (!sustainPedal[channelIndex])
                oldestMatch->active = false;
        }
    }
}

void G1AudioProcessor::enqueueModelMidiEvent(const juce::MidiMessage& message,
                                                    std::uint32_t sampleOffset) noexcept
{
    using g1::audio::MidiEvent;
    using g1::audio::MidiEventType;
    MidiEvent event{};
    event.sampleOffset = sampleOffset;
    event.channel = static_cast<std::uint8_t>(juce::jlimit(1, 16, message.getChannel()));

    if (message.isNoteOn()) {
        event.type = static_cast<std::uint8_t>(MidiEventType::noteOn);
        event.note = static_cast<std::uint8_t>(message.getNoteNumber());
        event.value = message.getFloatVelocity();
    } else if (message.isNoteOff()) {
        event.type = static_cast<std::uint8_t>(MidiEventType::noteOff);
        event.note = static_cast<std::uint8_t>(message.getNoteNumber());
    } else if (message.isController() && message.getControllerNumber() == 64) {
        event.type = static_cast<std::uint8_t>(MidiEventType::sustain);
        event.value = message.getControllerValue() >= 64 ? 1.0f : 0.0f;
    } else if (message.isAllNotesOff()) {
        event.type = static_cast<std::uint8_t>(MidiEventType::allNotesOff);
    } else if (message.isAllSoundOff()) {
        event.type = static_cast<std::uint8_t>(MidiEventType::allSoundOff);
    } else {
        return;
    }

    hostMidiEvents.fetch_add(1, std::memory_order_relaxed);
    if (message.isNoteOn()) hostMidiNoteOns.fetch_add(1, std::memory_order_relaxed);
    if (message.isNoteOff()) hostMidiNoteOffs.fetch_add(1, std::memory_order_relaxed);
    if (!modelMidiQueue->tryPush(event)) {
        droppedModelMidiEvents.fetch_add(1, std::memory_order_relaxed);
        hostQueuePushFailures.fetch_add(1, std::memory_order_relaxed);
    }
}

void G1AudioProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi)
{
    juce::ScopedNoDenormals noDenormals;
    const auto hostBlockNumber = hostProcessBlocks.fetch_add(1, std::memory_order_relaxed) + 1u;
    juce::ignoreUnused(currentSampleRate, maximumBlockSize);
    if (buffer.getNumSamples() > 0)
        keyboardState.processNextMidiBuffer(midi, 0, buffer.getNumSamples(), true);

    // Drain previously rendered audio in bounded chunks. Hosts may supply
    // blocks larger than the CUDA worker's staging capacity.
    buffer.clear();
    constexpr int maxWorkerFrames = 2048;
    std::array<float, maxWorkerFrames> rendered{};
    const int totalFrames = buffer.getNumSamples();
    int workerFramesRead = 0;
    for (int blockOffset = 0; blockOffset < totalFrames; blockOffset += maxWorkerFrames) {
        const int chunkFrames = juce::jmin(maxWorkerFrames, totalFrames - blockOffset);
        const int available = modelWorker.readAudio(rendered.data(), chunkFrames);
        workerFramesRead += available;
        for (int channel = 0; channel < buffer.getNumChannels(); ++channel)
            if (available > 0)
                buffer.copyFrom(channel, blockOffset, rendered.data(), available);
    }

    // Verify the signal after it has crossed the model-worker audio ring and
    // entered JUCE's actual host output buffer. This separates synth silence
    // from a downstream routing/device problem.
    if ((hostBlockNumber % 128u) == 0u && totalFrames > 0) {
        float hostPeak = 0.0f;
        double hostSumSquares = 0.0;
        std::uint64_t hostSampleCount = 0;
        for (int channel = 0; channel < buffer.getNumChannels(); ++channel) {
            const auto* channelData = buffer.getReadPointer(channel);
            for (int sample = 0; sample < totalFrames; ++sample) {
                const float value = channelData[sample];
                hostPeak = juce::jmax(hostPeak, std::abs(value));
                hostSumSquares += static_cast<double>(value) * value;
                ++hostSampleCount;
            }
        }
        const double hostRms = hostSampleCount > 0
            ? std::sqrt(hostSumSquares / static_cast<double>(hostSampleCount)) : 0.0;
        G1SessionLog::write("HOST_AUDIO_OUTPUT block=" + juce::String(static_cast<juce::int64>(hostBlockNumber))
            + " channels=" + juce::String(buffer.getNumChannels())
            + " frames=" + juce::String(totalFrames)
            + " workerFramesRead=" + juce::String(workerFramesRead)
            + " peak=" + juce::String(hostPeak, 9)
            + " rms=" + juce::String(hostRms, 9));
    }

    // Preserve MIDI sample timing while splitting arbitrarily large host
    // blocks into worker-sized render commands.
    if (totalFrames > 0) {
        auto midiIterator = midi.begin();
        const auto midiEnd = midi.end();
        for (int blockOffset = 0; blockOffset < totalFrames; blockOffset += maxWorkerFrames) {
            const int chunkFrames = juce::jmin(maxWorkerFrames, totalFrames - blockOffset);
            const int chunkEnd = blockOffset + chunkFrames;
            while (midiIterator != midiEnd) {
                const auto metadata = *midiIterator;
                const int eventPosition = juce::jlimit(0, totalFrames - 1, metadata.samplePosition);
                if (eventPosition >= chunkEnd)
                    break;

                const auto& message = metadata.getMessage();
                enqueueModelMidiEvent(message, static_cast<std::uint32_t>(eventPosition - blockOffset));
                ++midiIterator;
            }

            g1::audio::MidiEvent boundary{};
            boundary.type = static_cast<std::uint8_t>(g1::audio::MidiEventType::renderBlock);
            boundary.frameCount = static_cast<std::uint32_t>(chunkFrames);
            if (!modelMidiQueue->tryPush(boundary))
                droppedModelMidiEvents.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // Keep the lightweight UI/state bookkeeping independent of worker chunking.
    for (const auto metadata : midi)
        handleMidiMessage(metadata.getMessage());
}

juce::AudioProcessorEditor* G1AudioProcessor::createEditor()
{
    return new G1AudioProcessorEditor(*this);
}

void G1AudioProcessor::getStateInformation(juce::MemoryBlock& dest) { dest.reset(); }
void G1AudioProcessor::setStateInformation(const void* data, int size) { juce::ignoreUnused(data, size); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new G1AudioProcessor(); }
