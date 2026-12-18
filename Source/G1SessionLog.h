#pragma once
#include <JuceHeader.h>
#include <memory>
#include <mutex>

class G1SessionLog final
{
public:
    static void write(const juce::String& message) noexcept
    {
        auto& self = instance();
        const std::lock_guard<std::mutex> lock(self.mutex);
        if (self.stream == nullptr)
        {
            auto directory = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
                                 .getChildFile("g1").getChildFile("logs");
            if (!directory.createDirectory().wasOk()) return;
            const auto stamp = juce::Time::getCurrentTime().formatted("%Y%m%d-%H%M%S");
            self.file = directory.getChildFile("g1-session-" + stamp + ".log");
            self.stream = std::make_unique<juce::FileOutputStream>(self.file);
            if (self.stream == nullptr || !self.stream->openedOk()) { self.stream.reset(); return; }
            self.stream->writeText("g1 session log | " + juce::SystemStats::getOperatingSystemName()
                                   + " | " + juce::Time::getCurrentTime().toISO8601(true), true, false, "\n");
            self.stream->flush();
        }
        self.stream->writeText(juce::Time::getCurrentTime().toISO8601(true) + " | " + message,
                               true, false, "\n");
        self.stream->flush();
    }
    static juce::String path()
    {
        auto& self = instance();
        const std::lock_guard<std::mutex> lock(self.mutex);
        return self.file.getFullPathName();
    }
private:
    static G1SessionLog& instance() { static auto* logger = new G1SessionLog(); return *logger; }
    std::mutex mutex;
    juce::File file;
    std::unique_ptr<juce::FileOutputStream> stream;
};
