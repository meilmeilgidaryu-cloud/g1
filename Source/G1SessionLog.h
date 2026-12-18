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
        const auto stamp = juce::Time::getCurrentTime().formatted("%Y%m%d-%H%M%S");
        const juce::File candidates[] = {
            juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
                .getChildFile("g1").getChildFile("logs"),
            juce::File::getSpecialLocation(juce::File::tempDirectory)
                .getChildFile("g1-logs"),
            juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                .getChildFile("g1").getChildFile("logs")
        };

        for (const auto& directory : candidates)
        {
            const auto createResult = directory.createDirectory();
            if (createResult.failed() && !directory.isDirectory())
                continue;

            const auto candidate = directory.getChildFile("g1-session-" + stamp + ".log");
            auto output = std::make_unique<juce::FileOutputStream>(candidate);
            if (output == nullptr || !output->openedOk())
                continue;

            file = candidate;
            stream = std::move(output);
            stream->writeText("g1 session log | " + juce::SystemStats::getOperatingSystemName()
                                  + " | " + juce::Time::getCurrentTime().toISO8601(true)
                                  + " | path=" + file.getFullPathName(), true, false, "\n");
            stream->flush();
            return;
        }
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
