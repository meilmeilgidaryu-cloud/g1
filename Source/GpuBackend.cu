#include "GpuBackend.h"
#include <cuda_runtime.h>
namespace { bool initialized = false; }
namespace g1::gpu {
Status initialize(std::uint32_t budgetMiB) noexcept {
    if (budgetMiB < 64 || budgetMiB > maximumBudgetMiB) return Status::error;
    if (initialized) return Status::ready;
    // First CUDA context creation is deferred until explicit activation.
    if (cudaFree(nullptr) != cudaSuccess) return Status::error;
    int device = 0; cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&prop, device) != cudaSuccess)
        return Status::error;
    // This baseline intentionally targets GTX 1050 Pascal SM 6.1.
    if (prop.major != 6 || prop.minor != 1) return Status::error;
    initialized = true;
    return Status::ready;
}
void shutdown() noexcept {
    if (initialized) { cudaDeviceSynchronize(); cudaDeviceReset(); initialized = false; }
}
DeviceInfo queryDevice() noexcept {
    DeviceInfo out{};
    if (!initialized) return out;
    std::size_t freeBytes=0, totalBytes=0; int device=0; cudaDeviceProp prop{};
    if (cudaGetDevice(&device)!=cudaSuccess || cudaMemGetInfo(&freeBytes,&totalBytes)!=cudaSuccess
        || cudaGetDeviceProperties(&prop,device)!=cudaSuccess) { out.status=Status::error; return out; }
    out.status=Status::ready; out.freeBytes=freeBytes; out.totalBytes=totalBytes;
    out.computeMajor=prop.major; out.computeMinor=prop.minor; return out;
}
}
