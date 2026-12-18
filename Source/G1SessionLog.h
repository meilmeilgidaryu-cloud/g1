#pragma once
#include <JuceHeader.h>
#include <memory>
#include <mutex>

class G1SessionLog final
{
public:
    static void write(const juce::String& message) noexcept
    {
        try
        {
            auto& self = instance();
            const std::lock_guard<std::mutex> lock(self.mutex);
            if (self.stream == nullptr)
                self.openLog();

            if (self.stream != nullptr)
            {
                self.stream->writeText(juce::Time::getCurrentTime().toISO8601(true)
                                           + " | " + message, true, false, "\n");
                self.stream->flush();
            }
        }
        catch (...)
        {
            // Diagnostics must never terminate audio or shutdown code.
        }
    }

    static juce::String path()
    {
        auto& self = instance();
        const std::lock_guard<std::mutex> lock(self.mutex);
        return self.file.getFullPathName();
    }

private:
    void openLog()
    {
        // Standalone: beside the g1 executable.
        // VST3: beside the host executable, because the plugin is loaded
        // into the host process and has no independent executable.
        const auto executable = juce::File::getSpecialLocation(juce::File::currentExecutableFile);
        const auto directory = executable.getParentDirectory();
        if (!directory.isDirectory())
            return;

        const auto stamp = juce::Time::getCurrentTime().formatted("%Y%m%d-%H%M%S");
        file = directory.getChildFile("g1-session-" + stamp + ".log");
        stream = std::make_unique<juce::FileOutputStream>(file);
        if (stream == nullptr || !stream->openedOk())
        {
            stream.reset();
            file = {};
            return;
        }

        stream->writeText("g1 session log | " + juce::SystemStats::getOperatingSystemName()
                              + " | " + juce::Time::getCurrentTime().toISO8601(true)
                              + " | path=" + file.getFullPathName(), true, false, "\n");
        stream->flush();
    }

    static G1SessionLog& instance()
    {
        static auto* logger = new G1SessionLog();
        return *logger;
    }

    std::mutex mutex;
    juce::File file;
    std::unique_ptr<juce::FileOutputStream> stream;
};
