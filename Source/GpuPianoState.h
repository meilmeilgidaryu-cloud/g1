#pragma once
#include <cstdint>
namespace g1::engine {
struct StateInfo { bool allocated{}; std::uint64_t bytes{}; std::uint32_t voices{}, stringsPerVoice{}, soundboardModes{}; };
bool initializeDeviceState() noexcept;
void shutdownDeviceState() noexcept;
StateInfo queryState() noexcept;
}
