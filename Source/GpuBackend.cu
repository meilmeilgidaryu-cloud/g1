#include "GpuBackend.h"
#include <cuda_runtime.h>
#include <mutex>

namespace {
std::mutex lifecycleMutex;
bool initialized = false;
std::uint64_t budgetBytes = 0;
std::uint64_t reservedBytes = 0;
}

namespace g1::gpu {
Status initialize(std::uint32_t budgetMiB) noexcept {
    if (budgetMiB < 64 || budgetMiB > maximumBudgetMiB) return Status::error;
    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    const auto requestedBudget = static_cast<std::uint64_t>(budgetMiB) * 1024u * 1024u;
    if (initialized) return requestedBudget == budgetBytes ? Status::ready : Status::error;

    // First CUDA context creation is deferred until explicit activation.
    if (cudaFree(nullptr) != cudaSuccess) return Status::error;
    int device = 0;
    cudaDeviceProp prop{};
    std::size_t freeBytes = 0, totalBytes = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess ||
        cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess)
        return Status::error;

    // Baseline target: GTX 1050 Pascal SM 6.1. Do not activate if the
    // requested g1 budget cannot currently fit in free device memory.
    if (prop.major != 6 || prop.minor != 1 || requestedBudget > freeBytes)
        return Status::error;

    budgetBytes = requestedBudget;
    reservedBytes = 0;
    initialized = true;
    return Status::ready;
}

void shutdown() noexcept {
    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    if (!initialized) return;
    // The engine must free all its CUDA allocations before shutdown.
    // Never cudaDeviceReset(): the host may share this CUDA context.
    initialized = false;
    budgetBytes = 0;
    reservedBytes = 0;
}

bool tryReserveBytes(std::uint64_t bytes) noexcept {
    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    if (!initialized || bytes == 0 || bytes > budgetBytes - reservedBytes)
        return false;
    reservedBytes += bytes;
    return true;
}

void releaseReservedBytes(std::uint64_t bytes) noexcept {
    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    reservedBytes = bytes >= reservedBytes ? 0 : reservedBytes - bytes;
}

DeviceInfo queryDevice() noexcept {
    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    DeviceInfo out{};
    if (!initialized) return out;
    std::size_t freeBytes = 0, totalBytes = 0;
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        out.status = Status::error;
        return out;
    }
    out.status = Status::ready;
    out.freeBytes = freeBytes;
    out.totalBytes = totalBytes;
    out.budgetBytes = budgetBytes;
    out.reservedBytes = reservedBytes;
    out.computeMajor = static_cast<std::uint32_t>(prop.major);
    out.computeMinor = static_cast<std::uint32_t>(prop.minor);
    return out;
}
}