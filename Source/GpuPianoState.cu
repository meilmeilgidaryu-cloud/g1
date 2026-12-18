#include "GpuPianoState.h"
#include "GpuBackend.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>
namespace {
constexpr std::uint32_t voices=g1::gpu::maximumVoices, stringsPerVoice=3, delaySamples=4096, modes=96;
constexpr std::uint64_t stringCount=static_cast<std::uint64_t>(voices)*stringsPerVoice;
constexpr std::uint64_t waveSamples=stringCount*delaySamples;
constexpr std::uint64_t floatCount=waveSamples*2u+stringCount*4u+modes*2u;
constexpr std::uint64_t allocationBytes=floatCount*sizeof(float);
struct DeviceLayout { float *forward,*backward,*hammerCompression,*hammerVelocity,*bridgePosition,*bridgeVelocity,*soundboardPosition,*soundboardVelocity; };
std::mutex stateMutex; void* stateBlock=nullptr; std::uint64_t stateBytes=0; DeviceLayout layout{};
}
namespace g1::engine {
bool initializeDeviceState() noexcept {
 const std::lock_guard<std::mutex> lock(stateMutex); if(stateBlock) return true;
 void* memory=nullptr; if(!gpu::allocateDeviceBytes(&memory,allocationBytes)) return false;
 if(cudaMemset(memory,0,static_cast<std::size_t>(allocationBytes))!=cudaSuccess){gpu::freeDeviceBytes(memory);return false;}
 auto* p=static_cast<float*>(memory);
 layout.forward=p;p+=waveSamples; layout.backward=p;p+=waveSamples;
 layout.hammerCompression=p;p+=stringCount; layout.hammerVelocity=p;p+=stringCount;
 layout.bridgePosition=p;p+=stringCount; layout.bridgeVelocity=p;p+=stringCount;
 layout.soundboardPosition=p;p+=modes; layout.soundboardVelocity=p;
 stateBlock=memory;stateBytes=allocationBytes;return true;
}
void shutdownDeviceState() noexcept { const std::lock_guard<std::mutex> lock(stateMutex); if(stateBlock)gpu::freeDeviceBytes(stateBlock);stateBlock=nullptr;stateBytes=0;layout={}; }
StateInfo queryState() noexcept { const std::lock_guard<std::mutex> lock(stateMutex);return {stateBlock!=nullptr,stateBytes,voices,stringsPerVoice,modes}; }
}
