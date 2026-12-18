#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace g1::audio {

// Single-producer/single-consumer transport. The audio callback is the sole
// producer; a dedicated model worker is the sole consumer. No locks,
// allocations, waits, or CUDA calls occur in push/pop.
enum class MidiEventType : std::uint8_t {
    noteOn,
    noteOff,
    sustain,
    allNotesOff,
    allSoundOff,
    renderBlock
};

struct MidiEvent {
    std::uint32_t sampleOffset{};
    std::uint8_t type{};
    std::uint8_t channel{};
    std::uint8_t note{};
    std::uint8_t reserved{};
    float value{};
    std::uint32_t frameCount{};
};
static_assert(std::is_trivially_copyable_v<MidiEvent>);

template <std::size_t Capacity>
class SpscMidiQueue final {
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0,
                  "SPSC queue capacity must be a power of two");
public:
    bool tryPush(const MidiEvent& event) noexcept {
        const auto write = writeIndex.load(std::memory_order_relaxed);
        const auto read = readIndex.load(std::memory_order_acquire);
        if (write - read >= Capacity)
            return false;
        entries[write & (Capacity - 1)] = event;
        writeIndex.store(write + 1, std::memory_order_release);
        return true;
    }

    bool tryPop(MidiEvent& event) noexcept {
        const auto read = readIndex.load(std::memory_order_relaxed);
        const auto write = writeIndex.load(std::memory_order_acquire);
        if (read == write)
            return false;
        event = entries[read & (Capacity - 1)];
        readIndex.store(read + 1, std::memory_order_release);
        return true;
    }

    static constexpr std::size_t capacity() noexcept { return Capacity; }

private:
    alignas(64) std::array<MidiEvent, Capacity> entries{};
    alignas(64) std::atomic<std::uint64_t> writeIndex{0};
    alignas(64) std::atomic<std::uint64_t> readIndex{0};
};

inline constexpr std::size_t midiQueueCapacity = 65536;
using RealtimeMidiQueue = SpscMidiQueue<midiQueueCapacity>;

} // namespace g1::audio
