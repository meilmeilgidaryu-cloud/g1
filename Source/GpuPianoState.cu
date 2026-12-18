#include "GpuPianoState.h"
#include "GpuBackend.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <mutex>
namespace {
constexpr std::uint32_t voices=g1::engine::maximumVoices;
constexpr std::uint32_t stringsPerVoice=g1::engine::stringsPerVoice;
constexpr std::uint32_t stringCount=voices*stringsPerVoice;
constexpr std::uint32_t delaySamples=4096;
constexpr std::uint32_t modes=g1::engine::sharedSoundboardModes;
constexpr std::uint64_t waveSamples=static_cast<std::uint64_t>(stringCount)*delaySamples;
constexpr std::uint64_t couplingCount=static_cast<std::uint64_t>(modes)*stringCount;
constexpr std::uint64_t floatCount=waveSamples*2u + static_cast<std::uint64_t>(stringCount)*10u
    + static_cast<std::uint64_t>(modes)*5u + couplingCount;
constexpr std::uint64_t allocationBytes=floatCount*sizeof(float) + static_cast<std::uint64_t>(stringCount)*2u*sizeof(std::uint32_t);
struct DeviceLayout {
 float *forward,*backward,*hammerCompression,*hammerVelocity,*bridgePosition,*bridgeVelocity,*bridgeForce;\n float *hammerReflection,*bridgeReflection,*hammerExcitation,*bridgeExcitation,*pickupOutput,*bridgeShape;\n std::uint32_t *delayLength,*cursor;
 float *soundboardPosition,*soundboardVelocity,*modeOmega,*modeDamping,*modeMass;
};
std::mutex stateMutex;
void* stateBlock=nullptr;
std::uint64_t stateBytes=0;
DeviceLayout layout{};
bool calibrated=false;
bool stringsCalibrated=false;
std::uint32_t stateUsers=0;

__global__ void stepWaveguidesKernel(float* forward,float* backward,
 const std::uint32_t* delayLength,std::uint32_t* cursor,
 const float* hammerReflection,const float* bridgeReflection,
 const float* hammerExcitation,const float* bridgeExcitation,float* pickup)
{
 const unsigned s=blockIdx.x*blockDim.x+threadIdx.x;
 if(s>=stringCount) return;
 const std::uint32_t index=cursor[s];
 const std::uint64_t base=static_cast<std::uint64_t>(s)*delaySamples;
 const float towardBridge=forward[base+index];
 const float towardHammer=backward[base+index];
 pickup[s]=towardBridge+towardHammer;
 forward[base+index]=hammerReflection[s]*towardHammer+hammerExcitation[s];
 backward[base+index]=bridgeReflection[s]*towardBridge+bridgeExcitation[s];
 const std::uint32_t next=index+1u;
 cursor[s]=(next>=delayLength[s])?0u:next;
}
__global__ void advanceModesKernel(const float* forces,const float* shape,const float* omega,
 const float* damping,const float* mass,float* position,float* velocity,float dt)
{
 const unsigned m=blockIdx.x*blockDim.x+threadIdx.x;
 if(m>=modes) return;
 float generalizedForce=0.0f;
 for(unsigned s=0;s<stringCount;++s) generalizedForce += shape[static_cast<std::uint64_t>(m)*stringCount+s]*forces[s];
 const float acceleration=(generalizedForce-damping[m]*velocity[m]-omega[m]*omega[m]*position[m])/mass[m];
 velocity[m] += dt*acceleration;
 position[m] += dt*velocity[m];
}
__global__ void projectBoardToBridgeKernel(const float* shape,const float* modePosition,float* displacement)
{
 const unsigned s=blockIdx.x*blockDim.x+threadIdx.x;
 if(s>=stringCount) return;
 float value=0.0f;
 for(unsigned m=0;m<modes;++m) value += shape[static_cast<std::uint64_t>(m)*stringCount+s]*modePosition[m];
 displacement[s]=value;
}
}
namespace g1::engine {
bool initializeDeviceState() noexcept {
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(stateBlock) { ++stateUsers; return true; }
 void* memory=nullptr;
 if(!gpu::allocateDeviceBytes(&memory,allocationBytes)) return false;
 if(cudaMemset(memory,0,static_cast<std::size_t>(allocationBytes))!=cudaSuccess){gpu::freeDeviceBytes(memory);return false;}
 auto* p=static_cast<float*>(memory);
 layout.forward=p;p+=waveSamples;
 layout.backward=p;p+=waveSamples;
 layout.hammerCompression=p;p+=stringCount;
 layout.hammerVelocity=p;p+=stringCount;
 layout.bridgePosition=p;p+=stringCount;
 layout.bridgeVelocity=p;p+=stringCount;
 layout.bridgeForce=p;p+=stringCount;
 layout.hammerReflection=p;p+=stringCount;
 layout.bridgeReflection=p;p+=stringCount;
 layout.hammerExcitation=p;p+=stringCount;
 layout.bridgeExcitation=p;p+=stringCount;
 layout.pickupOutput=p;p+=stringCount;
 layout.soundboardPosition=p;p+=modes;
 layout.soundboardVelocity=p;p+=modes;
 layout.modeOmega=p;p+=modes;
 layout.modeDamping=p;p+=modes;
 layout.modeMass=p;p+=modes;
 layout.bridgeShape=p;
 auto* integers=reinterpret_cast<std::uint32_t*>(static_cast<unsigned char*>(memory)+floatCount*sizeof(float));
 layout.delayLength=integers;
 layout.cursor=integers+stringCount;
 stateBlock=memory;stateBytes=allocationBytes;calibrated=false;stringsCalibrated=false;stateUsers=1;
 return true;
}
void shutdownDeviceState() noexcept {
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock) return;
 if(stateUsers>1) { --stateUsers; return; }
 stateUsers=0;
 gpu::freeDeviceBytes(stateBlock);
 stateBlock=nullptr;stateBytes=0;layout={};calibrated=false;stringsCalibrated=false;
}
StateInfo queryState() noexcept {
 const std::lock_guard<std::mutex> lock(stateMutex);
 return {stateBlock!=nullptr,stateBytes,voices,stringsPerVoice,modes};
}
bool uploadSoundboardCalibration(const SoundboardCalibration& c) noexcept {
 if(!c.omegaRadPerSecond||!c.dampingPerSecond||!c.modalMassKg||!c.bridgeShape) return false;
 for(unsigned m=0;m<modes;++m)
  if(!std::isfinite(c.omegaRadPerSecond[m])||c.omegaRadPerSecond[m]<=0.0f||
     !std::isfinite(c.dampingPerSecond[m])||c.dampingPerSecond[m]<0.0f||
     !std::isfinite(c.modalMassKg[m])||c.modalMassKg[m]<=0.0f) return false;
 for(std::uint64_t i=0;i<couplingCount;++i) if(!std::isfinite(c.bridgeShape[i])) return false;
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock) return false;
 calibrated=false;
 if(cudaMemcpy(layout.modeOmega,c.omegaRadPerSecond,modes*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.modeDamping,c.dampingPerSecond,modes*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.modeMass,c.modalMassKg,modes*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.bridgeShape,c.bridgeShape,couplingCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess)
    return false;
 calibrated=true;
 return true;
}
bool uploadStringCalibration(const StringCalibration& c) noexcept {
 if(!c.delaySamples||!c.hammerReflection||!c.bridgeReflection) return false;
 for(unsigned s=0;s<stringCount;++s)
  if(c.delaySamples[s]==0u||c.delaySamples[s]>delaySamples||
     !std::isfinite(c.hammerReflection[s])||std::abs(c.hammerReflection[s])>1.0f||
     !std::isfinite(c.bridgeReflection[s])||std::abs(c.bridgeReflection[s])>1.0f) return false;
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock) return false;
 stringsCalibrated=false;
 if(cudaMemcpy(layout.delayLength,c.delaySamples,stringCount*sizeof(std::uint32_t),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemset(layout.cursor,0,stringCount*sizeof(std::uint32_t))!=cudaSuccess||
    cudaMemcpy(layout.hammerReflection,c.hammerReflection,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.bridgeReflection,c.bridgeReflection,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess)
    return false;
 stringsCalibrated=true;
 return true;
}
bool stepStringWaveguides(const float* hammer,const float* bridge,float* output) noexcept {
 if(!hammer||!bridge||!output) return false;
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock||!stringsCalibrated) return false;
 if(cudaMemcpy(layout.hammerExcitation,hammer,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.bridgeExcitation,bridge,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess) return false;
 stepWaveguidesKernel<<<(stringCount+127)/128,128>>>(layout.forward,layout.backward,
   layout.delayLength,layout.cursor,layout.hammerReflection,layout.bridgeReflection,
   layout.hammerExcitation,layout.bridgeExcitation,layout.pickupOutput);
 if(cudaGetLastError()!=cudaSuccess) return false;
 return cudaMemcpy(output,layout.pickupOutput,stringCount*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess;
}
bool advanceSharedSoundboard(const float* forces,float* displacements,float dt) noexcept {
 if(!forces||!displacements||!std::isfinite(dt)||dt<=0.0f) return false;
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock||!calibrated) return false;
 if(cudaMemcpy(layout.bridgeForce,forces,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess) return false;
 advanceModesKernel<<<1,128>>>(layout.bridgeForce,layout.bridgeShape,layout.modeOmega,
   layout.modeDamping,layout.modeMass,layout.soundboardPosition,layout.soundboardVelocity,dt);
 if(cudaGetLastError()!=cudaSuccess) return false;
 projectBoardToBridgeKernel<<<(stringCount+127)/128,128>>>(layout.bridgeShape,layout.soundboardPosition,layout.bridgePosition);
 if(cudaGetLastError()!=cudaSuccess) return false;
 return cudaMemcpy(displacements,layout.bridgePosition,stringCount*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess;
}
}
