#include "GpuBackend.h"
#include <cuda_runtime.h>
#include <mutex>
#include <unordered_map>

namespace {
std::mutex lifecycleMutex;
bool initialized = false;
std::uint32_t clientCount = 0;
std::uint64_t budgetBytes = 0;
std::uint64_t reservedBytes = 0;
std::unordered_map<void*, std::uint64_t> ownedAllocations;
}

namespace g1::gpu {
Status initialize(std::uint32_t budgetMiB) noexcept
{
    if (budgetMiB < 64 || budgetMiB > maximumBudgetMiB)
        return Status::error;

    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    const auto requestedBudget = static_cast<std::uint64_t>(budgetMiB) * 1024u * 1024u;
    if (initialized) {
        if (requestedBudget != budgetBytes) return Status::error;
        ++clientCount;
        return Status::ready;
    }

    // First CUDA context creation is deferred until explicit activation.
    if (cudaFree(nullptr) != cudaSuccess)
        return Status::error;

    int device = 0;
    cudaDeviceProp prop{};
    std::size_t freeBytes = 0, totalBytes = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess ||
        cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess)
        return Status::error;

    // GTX 1050 target: Pascal SM 6.1. Do not activate if the selected
    // budget cannot currently fit in free device memory.
    if (prop.major != 6 || prop.minor != 1 || requestedBudget > freeBytes)
        return Status::error;

    budgetBytes = requestedBudget;
    reservedBytes = 0;
    ownedAllocations.clear();
    initialized = true;
    clientCount = 1;
    return Status::ready;
}

void shutdown() noexcept
{
    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    if (!initialized)
        return;
    if (clientCount > 1) { --clientCount; return; }
    clientCount = 0;

    // Free only allocations owned by g1; never reset a host-shared CUDA context.
    for (const auto& allocation : ownedAllocations)
        cudaFree(allocation.first);
    ownedAllocations.clear();
    initialized = false;
    budgetBytes = 0;
    reservedBytes = 0;
}

bool allocateDeviceBytes(void** pointer, std::uint64_t bytes) noexcept
{
    if (pointer == nullptr)
        return false;
    *pointer = nullptr;
    if (bytes == 0)
        return false;

    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    if (!initialized || bytes > budgetBytes - reservedBytes)
        return false;

    void* allocation = nullptr;
    if (cudaMalloc(&allocation, static_cast<std::size_t>(bytes)) != cudaSuccess)
        return false;

    try {
        ownedAllocations.emplace(allocation, bytes);
    } catch (...) {
        cudaFree(allocation);
        return false;
    }

    reservedBytes += bytes;
    *pointer = allocation;
    return true;
}

void freeDeviceBytes(void* pointer) noexcept
{
    if (pointer == nullptr)
        return;

    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    const auto it = ownedAllocations.find(pointer);
    if (it == ownedAllocations.end())
        return;

    const auto bytes = it->second;
    if (cudaFree(pointer) == cudaSuccess) {
        reservedBytes = bytes >= reservedBytes ? 0 : reservedBytes - bytes;
        ownedAllocations.erase(it);
    }
}

bool tryReserveBytes(std::uint64_t bytes) noexcept
{
    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    if (!initialized || bytes == 0 || bytes > budgetBytes - reservedBytes)
        return false;
    reservedBytes += bytes;
    return true;
}

void releaseReservedBytes(std::uint64_t bytes) noexcept
{
    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    reservedBytes = bytes >= reservedBytes ? 0 : reservedBytes - bytes;
}

DeviceInfo queryDevice() noexcept
{
    const std::lock_guard<std::mutex> lock(lifecycleMutex);
    DeviceInfo out{};
    if (!initialized)
        return out;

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
