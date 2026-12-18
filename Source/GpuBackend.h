#pragma once
#include <cstdint>

namespace g1::gpu {
enum class Status : std::uint32_t { unavailable, ready, error };

struct DeviceInfo {
    Status status{Status::unavailable};
    std::uint64_t freeBytes{}, totalBytes{}, budgetBytes{}, reservedBytes{};
    std::uint32_t computeMajor{}, computeMinor{};
};

// Call only from an explicit user Load/Initialize action, never processBlock.
Status initialize(std::uint32_t budgetMiB) noexcept;
void shutdown() noexcept;
DeviceInfo queryDevice() noexcept;

// Real g1-owned CUDA allocation path. Allocations are rejected before cudaMalloc
// if they would exceed the configured budget. Free with freeDeviceBytes().
bool allocateDeviceBytes(void** pointer, std::uint64_t bytes) noexcept;
void freeDeviceBytes(void* pointer) noexcept;

// Optional reservation accounting for future non-allocation resources.
bool tryReserveBytes(std::uint64_t bytes) noexcept;
void releaseReservedBytes(std::uint64_t bytes) noexcept;

constexpr std::uint32_t defaultBudgetMiB = 1536;
constexpr std::uint32_t maximumBudgetMiB = 1536;
constexpr std::uint32_t maximumVoices = 768;
static_assert(sizeof(float) == 4, "FP32 storage is mandatory");
}
