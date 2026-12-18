#include "GpuBackend.h"
#include <cuda_runtime.h>
#include <mutex>

namespace {
std::mutex lifecycleMutex;
bool initialized = false;
}

namespace g1::gpu {
Status initialize(std::uint32_t budgetMiB) noexcept {
    if (budgetMiB < 64 || budgetMiB > maximumBudgetMiB) return Status::error;
    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    if (initialized) return Status::ready;

    // First CUDA context creation is deferred until explicit activation.
    if (cudaFree(nullptr) != cudaSuccess) return Status::error;

    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess)
        return Status::error;

    // This baseline intentionally targets GTX 1050 Pascal SM 6.1.
    if (prop.major != 6 || prop.minor != 1) return Status::error;

    initialized = true;
    return Status::ready;
}

void shutdown() noexcept {
    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    if (!initialized) return;

    // Do not call cudaDeviceReset(): CUDA contexts may be shared with other
    // plug-in instances or host applications. Release only g1-owned resources
    // here when the engine gains explicit allocations.
    initialized = false;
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
    out.computeMajor = static_cast<std::uint32_t>(prop.major);
    out.computeMinor = static_cast<std::uint32_t>(prop.minor);
    return out;
}
}
