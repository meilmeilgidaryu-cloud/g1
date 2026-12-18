#include "GpuPianoState.h"
#include "GpuBackend.h"
#include "PianoScale.h"
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <cmath>
#include <mutex>
#include <vector>
#include <algorithm>
#include <array>
#include <chrono>
namespace {
constexpr std::uint32_t voices=g1::engine::maximumVoices;
constexpr std::uint32_t stringsPerVoice=g1::engine::stringsPerVoice;
constexpr std::uint32_t stringCount=voices*stringsPerVoice;
constexpr std::uint32_t delaySamples=4096;
constexpr std::uint32_t maximumRenderBlockFrames=2048;
constexpr std::uint32_t modes=g1::engine::sharedSoundboardModes;
constexpr std::uint32_t maximumRenderGridBlocks=32u;
constexpr std::uint32_t renderThreadsPerBlock=128u;
// SI string displacement is converted to normalized PCM using a fixed virtual
// bridge-pickup reference: 0.5 mm peak displacement corresponds to 0 dBFS.
constexpr float displacementToPcmScale=2000.0f;
__constant__ unsigned int soundboardModeM[modes];
__constant__ unsigned int soundboardModeN[modes];
constexpr std::uint64_t waveSamples=static_cast<std::uint64_t>(stringCount)*delaySamples;
constexpr std::uint64_t couplingCount=static_cast<std::uint64_t>(modes)*stringCount;
constexpr std::uint64_t floatCount=waveSamples*2u + static_cast<std::uint64_t>(stringCount)*26u
    + static_cast<std::uint64_t>(modes)*5u + couplingCount
    + static_cast<std::uint64_t>(stringCount)*maximumRenderBlockFrames*2u
    + maximumRenderBlockFrames + maximumRenderGridBlocks
    + static_cast<std::uint64_t>(modes)*maximumRenderGridBlocks;
constexpr std::uint64_t allocationBytes=floatCount*sizeof(float) + static_cast<std::uint64_t>(stringCount)*2u*sizeof(std::uint32_t);
struct DeviceLayout {
 float *forward,*backward,*hammerCompression,*hammerVelocity,*bridgePosition,*bridgeVelocity,*bridgeForce;
 float *hammerReflection,*bridgeReflection,*hammerExcitation,*bridgeExcitation,*pickupOutput,*bridgeShape;
 float *hammerK1,*hammerK3,*hammerC0,*hammerKMaxwell1,*hammerTau1,*hammerQ1,*hammerKMaxwell2,*hammerTau2,*hammerQ2;
 float *hammerDecay1,*hammerDecay2;
 float *hammerCompressionInput,*hammerVelocityInput,*hammerContactForce;
 float *bridgeImpedance,*bridgeIncidentPrevious;
 std::uint32_t *delayLength,*cursor;
 float *soundboardPosition,*soundboardVelocity,*modeOmega,*modeDamping,*modeMass;
 float *renderCompressionFrames,*renderVelocityFrames,*renderOutput,*renderBlockSums,*modeForcePartials;
};
std::mutex stateMutex;
void* stateBlock=nullptr;
std::uint64_t stateBytes=0;
DeviceLayout layout{};
bool calibrated=false;
bool stringsCalibrated=false;
bool hammerCalibrated=false;
float cachedRenderDecayDt=0.0f;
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
__global__ void stepCoupledWaveguidesKernel(float* forward,float* backward,
 const std::uint32_t* delayLength,std::uint32_t* cursor,
 const float* hammerReflection,const float* bridgeReflection,
 const float* hammerExcitation,const float* bridgePosition,const float* bridgeVelocity,
 const float* bridgeImpedance,float* previousIncident,float* bridgeForce,float* pickup,float dt)
{
 const unsigned s=blockIdx.x*blockDim.x+threadIdx.x;
 if(s>=stringCount) return;
 const std::uint32_t index=cursor[s];
 const std::uint64_t base=static_cast<std::uint64_t>(s)*delaySamples;
 const float incident=forward[base+index];
 const float reflected=backward[base+index];
 const float incidentVelocity=(incident-previousIncident[s])/dt;
 previousIncident[s]=incident;
 pickup[s]=incident+reflected;
 const float reflection=bridgeReflection[s];
 // Displacement-wave boundary: y_out = R*y_in + (1-R)*y_bridge.
 // Reciprocal reaction force is (1-R)*Z*(v_in-v_bridge).
 backward[base+index]=reflection*incident+(1.0f-reflection)*bridgePosition[s];
 forward[base+index]=hammerReflection[s]*reflected+hammerExcitation[s];
 bridgeForce[s]=(1.0f-reflection)*bridgeImpedance[s]*(incidentVelocity-bridgeVelocity[s]);
 const std::uint32_t next=index+1u;
 cursor[s]=(next>=delayLength[s])?0u:next;
}
__global__ void stepHammerContactKernel(const float* compression,const float* velocity,
 const float* k1,const float* k3,const float* c0,const float* km1,const float* tau1,float* q1,
 const float* km2,const float* tau2,float* q2,float* force,float dt)
{
 const unsigned s=blockIdx.x*blockDim.x+threadIdx.x;
 if(s>=stringCount) return;
 const float x=compression[s], v=velocity[s];
 const float a1=expf(-dt/tau1[s]), a2=expf(-dt/tau2[s]);
 q1[s]=a1*q1[s]+km1[s]*tau1[s]*(1.0f-a1)*v;
 q2[s]=a2*q2[s]+km2[s]*tau2[s]*(1.0f-a2)*v;
 // Felt cannot pull the hammer after separation: retain Maxwell memory, but
 // enforce unilateral contact so unloading never creates tensile force.
 const float trial=k1[s]*x+k3[s]*x*x*x+c0[s]*v+q1[s]+q2[s];
 force[s]=fmaxf(0.0f,trial);
}
__global__ void updateHammerDecayKernel(const float* tau1,const float* tau2,
 float* decay1,float* decay2,float dt)
{
 const unsigned s=blockIdx.x*blockDim.x+threadIdx.x;
 if(s>=stringCount) return;
 decay1[s]=expf(-dt/tau1[s]);
 decay2[s]=expf(-dt/tau2[s]);
}
__global__ void convertHammerForceToWaveKernel(const float* contactForce,
 const float* bridgeImpedance,float* displacementExcitation,float dt)
{
 const unsigned s=blockIdx.x*blockDim.x+threadIdx.x;
 if(s>=stringCount) return;
 // For two outgoing transverse waves, endpoint force = 2*Z*velocity.
 // Integrate that boundary velocity over this step to obtain displacement amplitude.
 displacementExcitation[s]=contactForce[s]*dt/(2.0f*bridgeImpedance[s]);
}
__global__ void stepHammerAndCoupledWaveguidesKernel(
 const float* compression,const float* compressionVelocity,
 float* q1,float* q2,const float* k1,const float* k3,const float* c0,
 const float* km1,const float* tau1,const float* km2,const float* tau2,
 const float* bridgeImpedance,const float* hammerReflection,const float* bridgeReflection,
 const float* bridgePosition,const float* bridgeVelocity,float* previousIncident,
 float* forward,float* backward,const std::uint32_t* delayLength,std::uint32_t* cursor,
 float* bridgeForce,float* pickup,float dt)
{
 const unsigned s=blockIdx.x*blockDim.x+threadIdx.x;
 if(s>=stringCount) return;
 const float x=compression[s], v=compressionVelocity[s];
 const float a1=expf(-dt/tau1[s]), a2=expf(-dt/tau2[s]);
 q1[s]=a1*q1[s]+km1[s]*tau1[s]*(1.0f-a1)*v;
 q2[s]=a2*q2[s]+km2[s]*tau2[s]*(1.0f-a2)*v;
 const float contact=fmaxf(0.0f,k1[s]*x+k3[s]*x*x*x+c0[s]*v+q1[s]+q2[s]);
 const float excitation=contact*dt/(2.0f*bridgeImpedance[s]);
 const std::uint32_t index=cursor[s];
 const std::uint64_t base=static_cast<std::uint64_t>(s)*delaySamples;
 const float incident=forward[base+index];
 const float reflected=backward[base+index];
 const float incidentVelocity=(incident-previousIncident[s])/dt;
 previousIncident[s]=incident;
 pickup[s]=incident+reflected;
 const float reflection=bridgeReflection[s];
 backward[base+index]=reflection*incident+(1.0f-reflection)*bridgePosition[s];
 forward[base+index]=hammerReflection[s]*reflected+excitation;
 bridgeForce[s]=(1.0f-reflection)*bridgeImpedance[s]*(incidentVelocity-bridgeVelocity[s]);
 const std::uint32_t next=index+1u;
 cursor[s]=(next>=delayLength[s])?0u:next;
}
struct RenderKernelParams {
 const float* compressionFrames; const float* velocityFrames;
 float* q1; float* q2; const float* decay1; const float* decay2; const float* k1; const float* k3; const float* c0;
 const float* km1; const float* tau1; const float* km2; const float* tau2;
 const float* bridgeImpedance; const float* hammerReflection; const float* bridgeReflection;
 float* bridgePosition; float* bridgeVelocity; float* previousIncident;
 float* forward; float* backward; const std::uint32_t* delayLength; std::uint32_t* cursor;
 float* bridgeForce; float* contactForceDiagnostic; float* pickup;
 const float* shape; const float* omega; const float* damping; const float* mass;
 float* modePosition; float* modeVelocity; float* output; float* blockSums; float* modeForcePartials;
 std::uint32_t frameCount; std::uint32_t gridBlocks; float dt; float outputNormalization;
};

__global__ void renderCoupledBlockKernel(RenderKernelParams p)
{
 cooperative_groups::grid_group grid=cooperative_groups::this_grid();
 const unsigned globalThread=blockIdx.x*blockDim.x+threadIdx.x;
 const unsigned totalThreads=gridDim.x*blockDim.x;
 __shared__ float reduction[renderThreadsPerBlock];
 for(unsigned lane=globalThread;lane<stringCount;lane+=totalThreads)
   p.contactForceDiagnostic[lane]=0.0f;
 grid.sync();
 for(std::uint32_t frame=0;frame<p.frameCount;++frame) {
   for(unsigned lane=globalThread;lane<stringCount;lane+=totalThreads) {
     const std::uint64_t inputOffset=static_cast<std::uint64_t>(frame)*stringCount+lane;
     const float x=p.compressionFrames[inputOffset],v=p.velocityFrames[inputOffset];
     const float a1=p.decay1[lane],a2=p.decay2[lane];
     p.q1[lane]=a1*p.q1[lane]+p.km1[lane]*p.tau1[lane]*(1.0f-a1)*v;
     p.q2[lane]=a2*p.q2[lane]+p.km2[lane]*p.tau2[lane]*(1.0f-a2)*v;
     const float contact=fmaxf(0.0f,p.k1[lane]*x+p.k3[lane]*x*x*x+p.c0[lane]*v+p.q1[lane]+p.q2[lane]);
     p.contactForceDiagnostic[lane]=fmaxf(p.contactForceDiagnostic[lane],contact);
     const float excitation=contact*p.dt/(2.0f*p.bridgeImpedance[lane]);
     const std::uint32_t index=p.cursor[lane];
     const std::uint64_t base=static_cast<std::uint64_t>(lane)*delaySamples;
     const float incident=p.forward[base+index],reflected=p.backward[base+index];
     const float incidentVelocity=(incident-p.previousIncident[lane])/p.dt;
     p.previousIncident[lane]=incident;
     p.pickup[lane]=incident+reflected;
     const float reflection=p.bridgeReflection[lane];
     p.backward[base+index]=reflection*incident+(1.0f-reflection)*p.bridgePosition[lane];
     p.forward[base+index]=p.hammerReflection[lane]*reflected+excitation;
     p.bridgeForce[lane]=(1.0f-reflection)*p.bridgeImpedance[lane]*(incidentVelocity-p.bridgeVelocity[lane]);
     const std::uint32_t next=index+1u;
     p.cursor[lane]=(next>=p.delayLength[lane])?0u:next;
   }
   grid.sync();
   // Three warps per CTA process three independent modal coordinates.
   // A warp performs its own 32-lane reduction; this avoids 96 CTA-wide
   // barriers per audio frame in the previous implementation.
   const unsigned warp=threadIdx.x>>5u;
   const unsigned warpLane=threadIdx.x&31u;
   if(warp<3u) {
     // Distribute every mode across the resident grid. Each CTA contributes
     // only its disjoint string-lane partition; the 3 warps cover all 96 modes
     // in a loop so low-SM GPUs do not silently leave most modes uncomputed.
     for(unsigned m=warp;m<modes;m+=3u) {
       float partial=0.0f;
       for(unsigned lane=blockIdx.x*32u+warpLane;lane<stringCount;lane+=gridDim.x*32u)
         partial+=p.shape[static_cast<std::uint64_t>(m)*stringCount+lane]*p.bridgeForce[lane];
       for(unsigned offset=16u;offset>0u;offset>>=1u)
         partial+=__shfl_down_sync(0xffffffffu,partial,offset);
       if(warpLane==0u)
         p.modeForcePartials[static_cast<std::uint64_t>(blockIdx.x)*modes+m]=partial;
     }
   }
   grid.sync();
   if(globalThread<modes) {
     const unsigned m=globalThread;
     float generalizedForce=0.0f;
     for(unsigned block=0;block<p.gridBlocks;++block)
       generalizedForce+=p.modeForcePartials[static_cast<std::uint64_t>(block)*modes+m];
     const float w=p.omega[m],alpha=0.5f*p.damping[m],w2=w*w,q=w2-alpha*alpha;
     const float equilibrium=generalizedForce/(p.mass[m]*w2);
     const float y=p.modePosition[m]-equilibrium,mv=p.modeVelocity[m];
     float A,B,C,D;
     if(q>1.0e-12f) {
       const float beta=sqrtf(q),phase=beta*p.dt,decay=expf(-alpha*p.dt);
       const float S=decay*sinf(phase)/beta,T=decay*cosf(phase);
       A=T+alpha*S;B=S;C=-w2*S;D=T-alpha*S;
     } else if(q< -1.0e-12f) {
       const float gamma=sqrtf(-q),e1=expf((-alpha+gamma)*p.dt),e2=expf((-alpha-gamma)*p.dt);
       B=(e1-e2)/(2.0f*gamma);
       A=0.5f*((1.0f+alpha/gamma)*e1+(1.0f-alpha/gamma)*e2);
       D=0.5f*((1.0f-alpha/gamma)*e1+(1.0f+alpha/gamma)*e2);
       C=-w2*B;
     } else {
       const float decay=expf(-alpha*p.dt);
       B=p.dt*decay;A=decay*(1.0f+alpha*p.dt);C=-w2*B;D=decay*(1.0f-alpha*p.dt);
     }
     p.modePosition[m]=equilibrium+A*y+B*mv;
     p.modeVelocity[m]=C*y+D*mv;
   }
   grid.sync();
   float localSum=0.0f;
   for(unsigned lane=globalThread;lane<stringCount;lane+=totalThreads) {
     float boardPosition=0.0f,boardVelocity=0.0f;
     for(unsigned m=0;m<modes;++m) {
       const float coupling=p.shape[static_cast<std::uint64_t>(m)*stringCount+lane];
       boardPosition+=coupling*p.modePosition[m];
       boardVelocity+=coupling*p.modeVelocity[m];
     }
     p.bridgePosition[lane]=boardPosition;
     p.bridgeVelocity[lane]=boardVelocity;
     localSum+=p.pickup[lane];
   }
   reduction[threadIdx.x]=localSum;
   __syncthreads();
   for(unsigned stride=blockDim.x/2u;stride>0u;stride>>=1u) {
     if(threadIdx.x<stride) reduction[threadIdx.x]+=reduction[threadIdx.x+stride];
     __syncthreads();
   }
   if(threadIdx.x==0u) p.blockSums[blockIdx.x]=reduction[0];
   grid.sync();
   if(globalThread==0u) {
     float sum=0.0f;
     for(unsigned block=0;block<p.gridBlocks;++block) sum+=p.blockSums[block];
     p.output[frame]=sum*p.outputNormalization*displacementToPcmScale;
   }
   // Output publication is independent of the next frame's physical state.
   // The next iteration's string-to-board barrier orders all shared state.
 }
}
__global__ void configureVoiceLanesKernel(
 float* forward,float* backward,float* bridgeShape,std::uint32_t* delayLength,std::uint32_t* cursor,
 float* hammerReflection,float* bridgeReflection,float* bridgeImpedance,
 float* hammerK1,float* hammerK3,float* hammerC0,
 float* hammerKMaxwell1,float* hammerTau1,float* hammerKMaxwell2,float* hammerTau2,
 float* hammerQ1,float* hammerQ2,float* bridgeIncidentPrevious,
 std::uint32_t firstLane,std::uint32_t delay,int midiNote,float h,float b,float z,
 float k1,float k3,float c0,float km1,float tau1,float km2,float tau2)
{
 const std::uint32_t string=threadIdx.x;
 if(string>=stringsPerVoice) return;
 const std::uint32_t lane=firstLane+string;
 // Modal bridge coordinates follow the actual MIDI pitch, not the allocator slot.
 const float x=(static_cast<float>(midiNote-21)+0.5f)/88.0f;
 const float y=0.43f+0.07f*static_cast<float>(string);
 for(unsigned mode=0;mode<modes;++mode) {
   const float sx=sinf(3.14159265358979323846f*static_cast<float>(soundboardModeM[mode])*x);
   const float sy=sinf(3.14159265358979323846f*static_cast<float>(soundboardModeN[mode])*y);
   bridgeShape[static_cast<std::uint64_t>(mode)*stringCount+lane]=0.025f*sx*sy;
 }
 delayLength[lane]=delay;
 cursor[lane]=0u;
 hammerReflection[lane]=h;
 bridgeReflection[lane]=b;
 bridgeImpedance[lane]=z;
 hammerK1[lane]=k1; hammerK3[lane]=k3; hammerC0[lane]=c0;
 hammerKMaxwell1[lane]=km1; hammerTau1[lane]=tau1;
 hammerKMaxwell2[lane]=km2; hammerTau2[lane]=tau2;
 hammerQ1[lane]=0.0f; hammerQ2[lane]=0.0f;
 bridgeIncidentPrevious[lane]=0.0f;
 const std::uint64_t base=static_cast<std::uint64_t>(lane)*delaySamples;
 for(std::uint32_t i=0;i<delaySamples;++i) {
   forward[base+i]=0.0f;
   backward[base+i]=0.0f;
 }
}
__global__ void advanceModesKernel(const float* forces,const float* shape,const float* omega,
 const float* damping,const float* mass,float* position,float* velocity,float dt)
{
 const unsigned m=blockIdx.x*blockDim.x+threadIdx.x;
 if(m>=modes) return;
 float generalizedForce=0.0f;
 for(unsigned s=0;s<stringCount;++s) generalizedForce += shape[static_cast<std::uint64_t>(m)*stringCount+s]*forces[s];
 // Exact zero-order-hold state transition for the damped modal oscillator.
 // Unlike explicit Euler, this remains stable for under-, critical-, and
 // over-damped modes at large dt (provided the calibrated parameters are valid).
 const float w=omega[m];
 const float alpha=0.5f*damping[m];
 const float w2=w*w;
 const float q=w2-alpha*alpha;
 const float equilibrium=generalizedForce/(mass[m]*w2);
 const float y=position[m]-equilibrium;
 const float v=velocity[m];
 float A, B, C, D;
 if(q>1.0e-12f) {
   const float beta=sqrtf(q);
   const float phase=beta*dt;
   const float decay=expf(-alpha*dt);
   const float S=decay*sinf(phase)/beta;
   const float T=decay*cosf(phase);
   A=T+alpha*S; B=S; C=-w2*S; D=T-alpha*S;
 } else if(q< -1.0e-12f) {
   // Root form avoids cosh/sinh overflow multiplied by an underflowing decay.
   const float gamma=sqrtf(-q);
   const float r1=(-alpha+gamma)*dt;
   const float r2=(-alpha-gamma)*dt;
   const float e1=expf(r1), e2=expf(r2);
   B=(e1-e2)/(2.0f*gamma);
   A=0.5f*((1.0f+alpha/gamma)*e1+(1.0f-alpha/gamma)*e2);
   D=0.5f*((1.0f-alpha/gamma)*e1+(1.0f+alpha/gamma)*e2);
   C=-w2*B;
 } else {
   const float decay=expf(-alpha*dt);
   B=dt*decay;
   A=decay*(1.0f+alpha*dt);
   C=-w2*B;
   D=decay*(1.0f-alpha*dt);
 }
 position[m]=equilibrium+A*y+B*v;
 velocity[m]=C*y+D*v;
}
__global__ void mixPickupFrameKernel(const float* pickup,float* output)
{
 if(blockIdx.x==0 && threadIdx.x==0) {
   float sum=0.0f;
   for(unsigned s=0;s<stringCount;++s) sum+=pickup[s];
   output[0]=sum*rsqrtf(static_cast<float>(stringCount));
 }
}
__global__ void projectBoardToBridgeKernel(
 const float* shape,const float* modePosition,const float* modeVelocity,
 float* displacement,float* velocity)
{
 const unsigned s=blockIdx.x*blockDim.x+threadIdx.x;
 if(s>=stringCount) return;
 float boardPosition=0.0f, boardVelocity=0.0f;
 for(unsigned m=0;m<modes;++m) {
   const float coupling=shape[static_cast<std::uint64_t>(m)*stringCount+s];
   boardPosition+=coupling*modePosition[m];
   boardVelocity+=coupling*modeVelocity[m];
 }
 displacement[s]=boardPosition;
 velocity[s]=boardVelocity;
}
__global__ void projectBoardAndMixKernel(
 const float* shape,const float* modePosition,const float* modeVelocity,
 float* displacement,float* velocity,const float* pickup,float* output)
{
 const unsigned s=threadIdx.x;
 if(s>=stringCount) return;
 float boardPosition=0.0f, boardVelocity=0.0f;
 for(unsigned m=0;m<modes;++m) {
   const float coupling=shape[static_cast<std::uint64_t>(m)*stringCount+s];
   boardPosition+=coupling*modePosition[m];
   boardVelocity+=coupling*modeVelocity[m];
 }
 displacement[s]=boardPosition;
 velocity[s]=boardVelocity;
 __shared__ float reduction[stringCount];
 reduction[s]=pickup[s];
 __syncthreads();
 unsigned active=stringCount;
 while(active>1u) {
   const unsigned half=(active+1u)/2u;
   if(s<active/2u) reduction[s]+=reduction[s+half];
   __syncthreads();
   active=half;
 }
 if(s==0u) output[0]=reduction[0]*rsqrtf(static_cast<float>(stringCount));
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
 layout.bridgeShape=p;p+=couplingCount;
 layout.hammerK1=p;p+=stringCount; layout.hammerK3=p;p+=stringCount;
 layout.hammerC0=p;p+=stringCount; layout.hammerKMaxwell1=p;p+=stringCount;
 layout.hammerTau1=p;p+=stringCount; layout.hammerQ1=p;p+=stringCount;
 layout.hammerKMaxwell2=p;p+=stringCount; layout.hammerTau2=p;p+=stringCount;
 layout.hammerQ2=p;p+=stringCount; layout.hammerDecay1=p;p+=stringCount; layout.hammerDecay2=p;p+=stringCount; layout.hammerCompressionInput=p;p+=stringCount;
 layout.hammerVelocityInput=p;p+=stringCount; layout.hammerContactForce=p;p+=stringCount;
 layout.bridgeImpedance=p;p+=stringCount; layout.bridgeIncidentPrevious=p;p+=stringCount;
 layout.renderCompressionFrames=p;p+=static_cast<std::uint64_t>(stringCount)*maximumRenderBlockFrames;
 layout.renderVelocityFrames=p;p+=static_cast<std::uint64_t>(stringCount)*maximumRenderBlockFrames;
 layout.renderOutput=p;p+=maximumRenderBlockFrames;
 layout.renderBlockSums=p;p+=maximumRenderGridBlocks;
 layout.modeForcePartials=p;
 auto* integers=reinterpret_cast<std::uint32_t*>(static_cast<unsigned char*>(memory)+floatCount*sizeof(float));
 layout.delayLength=integers;
 layout.cursor=integers+stringCount;
 stateBlock=memory;stateBytes=allocationBytes;calibrated=false;stringsCalibrated=false;hammerCalibrated=false;stateUsers=1;
 return true;
}
bool initializeAnalyticalCalibration(double sampleRate) noexcept {
 if(!std::isfinite(sampleRate)||sampleRate<44100.0||sampleRate>96000.0) return false;
 if(!queryState().allocated) return false;
 std::vector<std::uint32_t> delays(stringCount);
 std::vector<float> hammerR(stringCount), bridgeR(stringCount), impedance(stringCount);
 std::vector<float> k1(stringCount), k3(stringCount), c0(stringCount), km1(stringCount), tau1(stringCount), km2(stringCount), tau2(stringCount);
 // The 96 modes use the simply-supported rectangular-plate modal relation.
 // Geometry, loss factor, modal mass and bridge projection are declared analytical
 // starting estimates only; none are presented as measured instrument data.
 struct Mode { float frequency; unsigned m,n; };
 std::vector<Mode> candidates;
 for(unsigned m=1;m<=20;++m) for(unsigned n=1;n<=20;++n) {
   const double ratio=std::sqrt((static_cast<double>(m*m)+1.44*static_cast<double>(n*n))/2.44);
   candidates.push_back({static_cast<float>(72.0*ratio),m,n});
 }
 std::sort(candidates.begin(),candidates.end(),[](const Mode& a,const Mode& b){return a.frequency<b.frequency;});
 std::array<float,modes> omega{}, damping{}, mass{};
 std::array<unsigned int,modes> analyticalModeM{}, analyticalModeN{};
 std::vector<float> shape(couplingCount);
 for(unsigned mode=0;mode<modes;++mode) {
   const auto& item=candidates[mode];
   analyticalModeM[mode]=item.m;
   analyticalModeN[mode]=item.n;
   omega[mode]=6.2831853071795864769f*item.frequency;
   damping[mode]=2.0f*0.008f*omega[mode]+0.35f;
   mass[mode]=0.32f+0.0015f*item.frequency;
   for(unsigned slot=0;slot<voices;++slot) {
     const int note=21+static_cast<int>(slot%88u);
     const float x=(static_cast<float>(note-21)+0.5f)/88.0f;
     for(unsigned string=0;string<stringsPerVoice;++string) {
       const unsigned lane=slot*stringsPerVoice+string;
       const float y=0.43f+0.07f*static_cast<float>(string);
       const float sx=sinf(3.14159265358979323846f*static_cast<float>(item.m)*x);
       const float sy=sinf(3.14159265358979323846f*static_cast<float>(item.n)*y);
       shape[static_cast<std::uint64_t>(mode)*stringCount+lane]=0.025f*sx*sy;
     }
   }
 }
 constexpr float effectiveHammerMassKg=0.008f;
 constexpr float dampingRatioEstimate=0.35f;
 for(unsigned slot=0;slot<voices;++slot) {
   const int note=21+static_cast<int>(slot%88u);
   const auto* entry=g1::physics::findPianoScale(note);
   g1::physics::StringScaleDerived derived{};
   if(!entry||!g1::physics::deriveStringScale(note,sampleRate,derived)) return false;
   const float targetT60=std::clamp(3.0f*sqrtf(440.0f/entry->frequencyHz),1.0f,7.0f);
   const float cycleLogLoss=6.90775527898f/(entry->frequencyHz*targetT60);
   const float hammerReflectionEstimate=expf(-0.35f*cycleLogLoss);
   const float bridgeReflectionEstimate=expf(-0.65f*cycleLogLoss);
   const float omegaString=6.2831853071795864769f*entry->frequencyHz;
   const float stiffness=omegaString*omegaString*effectiveHammerMassKg;
   const float cubic=0.15f*stiffness/(0.001f*0.001f);
   const float dampingValue=2.0f*dampingRatioEstimate*sqrtf(stiffness*effectiveHammerMassKg);
   for(unsigned string=0;string<stringsPerVoice;++string) {
     const unsigned lane=slot*stringsPerVoice+string;
     delays[lane]=derived.oneWayDelaySamples;
     hammerR[lane]=hammerReflectionEstimate;
     bridgeR[lane]=bridgeReflectionEstimate;
     impedance[lane]=derived.characteristicImpedanceNsPerMetre;
     k1[lane]=stiffness; k3[lane]=cubic; c0[lane]=dampingValue;
     km1[lane]=0.25f*stiffness; tau1[lane]=0.002f;
     km2[lane]=0.10f*stiffness; tau2[lane]=0.012f;
   }
 }
 const SoundboardCalibration board{omega.data(),damping.data(),mass.data(),shape.data()};
 const StringCalibration strings{delays.data(),hammerR.data(),bridgeR.data(),impedance.data()};
 const HammerCalibration hammer{k1.data(),k3.data(),c0.data(),km1.data(),tau1.data(),km2.data(),tau2.data()};
 if(!uploadSoundboardCalibration(board)||!uploadStringCalibration(strings)||!uploadHammerCalibration(hammer)) return false;
 return cudaMemcpyToSymbol(soundboardModeM,analyticalModeM.data(),sizeof(analyticalModeM))==cudaSuccess &&
        cudaMemcpyToSymbol(soundboardModeN,analyticalModeN.data(),sizeof(analyticalModeN))==cudaSuccess;
}
void shutdownDeviceState() noexcept {
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock) return;
 if(stateUsers>1) { --stateUsers; return; }
 stateUsers=0;
 gpu::freeDeviceBytes(stateBlock);
 stateBlock=nullptr;stateBytes=0;layout={};calibrated=false;stringsCalibrated=false;hammerCalibrated=false;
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
 if(!c.delaySamples||!c.hammerReflection||!c.bridgeReflection||!c.bridgeImpedanceNsPerM) return false;
 for(unsigned s=0;s<stringCount;++s)
  if(c.delaySamples[s]==0u||c.delaySamples[s]>delaySamples||
     !std::isfinite(c.hammerReflection[s])||std::abs(c.hammerReflection[s])>1.0f||
     !std::isfinite(c.bridgeReflection[s])||std::abs(c.bridgeReflection[s])>1.0f||
     !std::isfinite(c.bridgeImpedanceNsPerM[s])||c.bridgeImpedanceNsPerM[s]<=0.0f) return false;
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock) return false;
 stringsCalibrated=false;
 if(cudaMemcpy(layout.delayLength,c.delaySamples,stringCount*sizeof(std::uint32_t),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemset(layout.cursor,0,stringCount*sizeof(std::uint32_t))!=cudaSuccess||
    cudaMemcpy(layout.hammerReflection,c.hammerReflection,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.bridgeReflection,c.bridgeReflection,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.bridgeImpedance,c.bridgeImpedanceNsPerM,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemset(layout.bridgeIncidentPrevious,0,stringCount*sizeof(float))!=cudaSuccess)
    return false;
 stringsCalibrated=true;
 return true;
}
bool configureVoiceStringLanes(std::uint32_t voiceSlot, int midiNote, double sampleRate) noexcept {
 if(voiceSlot>=voices) return false;
 g1::physics::StringScaleDerived derived{};
 const auto* scale=g1::physics::findPianoScale(midiNote);
 if(!scale||!g1::physics::deriveStringScale(midiNote,sampleRate,derived)) return false;
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock) return false;
 const float targetT60=std::clamp(3.0f*sqrtf(440.0f/scale->frequencyHz),1.0f,7.0f);
 const float cycleLogLoss=6.90775527898f/(scale->frequencyHz*targetT60);
 const float hammerReflectionEstimate=expf(-0.35f*cycleLogLoss);
 const float bridgeReflectionEstimate=expf(-0.65f*cycleLogLoss);
 constexpr float effectiveHammerMassKg=0.008f;
 constexpr float dampingRatioEstimate=0.35f;
 constexpr float referenceCompressionMetres=0.001f;
 const float omega=6.2831853071795864769f*scale->frequencyHz;
 const float stiffness=omega*omega*effectiveHammerMassKg;
 const float cubic=0.15f*stiffness/(referenceCompressionMetres*referenceCompressionMetres);
 const float damping=2.0f*dampingRatioEstimate*sqrtf(stiffness*effectiveHammerMassKg);
 const std::uint32_t first=voiceSlot*stringsPerVoice;
 configureVoiceLanesKernel<<<1,stringsPerVoice>>>(
  layout.forward,layout.backward,layout.bridgeShape,layout.delayLength,layout.cursor,
  layout.hammerReflection,layout.bridgeReflection,layout.bridgeImpedance,
  layout.hammerK1,layout.hammerK3,layout.hammerC0,
  layout.hammerKMaxwell1,layout.hammerTau1,layout.hammerKMaxwell2,layout.hammerTau2,
  layout.hammerQ1,layout.hammerQ2,layout.bridgeIncidentPrevious,
  first,derived.oneWayDelaySamples,midiNote,hammerReflectionEstimate,bridgeReflectionEstimate,
  derived.characteristicImpedanceNsPerMetre,stiffness,cubic,damping,
  0.25f*stiffness,0.002f,0.10f*stiffness,0.012f);
 return cudaGetLastError()==cudaSuccess;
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
bool uploadHammerCalibration(const HammerCalibration& c) noexcept {
 if(!c.linearStiffnessNPerM||!c.cubicStiffnessNPerM3||!c.instantaneousDampingNsPerM||
    !c.maxwellStiffness1NPerM||!c.maxwellRelaxation1Seconds||
    !c.maxwellStiffness2NPerM||!c.maxwellRelaxation2Seconds) return false;
 for(unsigned s=0;s<stringCount;++s)
  if(!std::isfinite(c.linearStiffnessNPerM[s])||c.linearStiffnessNPerM[s]<=0.0f||
     !std::isfinite(c.cubicStiffnessNPerM3[s])||c.cubicStiffnessNPerM3[s]<0.0f||
     !std::isfinite(c.instantaneousDampingNsPerM[s])||c.instantaneousDampingNsPerM[s]<0.0f||
     !std::isfinite(c.maxwellStiffness1NPerM[s])||c.maxwellStiffness1NPerM[s]<0.0f||
     !std::isfinite(c.maxwellRelaxation1Seconds[s])||c.maxwellRelaxation1Seconds[s]<=0.0f||
     !std::isfinite(c.maxwellStiffness2NPerM[s])||c.maxwellStiffness2NPerM[s]<0.0f||
     !std::isfinite(c.maxwellRelaxation2Seconds[s])||c.maxwellRelaxation2Seconds[s]<=0.0f) return false;
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock) return false;
 hammerCalibrated=false;
 if(cudaMemcpy(layout.hammerK1,c.linearStiffnessNPerM,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.hammerK3,c.cubicStiffnessNPerM3,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.hammerC0,c.instantaneousDampingNsPerM,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.hammerKMaxwell1,c.maxwellStiffness1NPerM,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.hammerTau1,c.maxwellRelaxation1Seconds,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.hammerKMaxwell2,c.maxwellStiffness2NPerM,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.hammerTau2,c.maxwellRelaxation2Seconds,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemset(layout.hammerQ1,0,stringCount*sizeof(float))!=cudaSuccess||
    cudaMemset(layout.hammerQ2,0,stringCount*sizeof(float))!=cudaSuccess) return false;
 hammerCalibrated=true;
 cachedRenderDecayDt=0.0f;
 return true;
}
bool stepHammerContact(const float* compression,const float* velocity,float* output,float dt) noexcept {
 if(!compression||!velocity||!output||!std::isfinite(dt)||dt<=0.0f) return false;
 for(unsigned s=0;s<stringCount;++s)
  if(!std::isfinite(compression[s])||compression[s]<0.0f||!std::isfinite(velocity[s])) return false;
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock||!hammerCalibrated) return false;
 if(cudaMemcpy(layout.hammerCompressionInput,compression,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.hammerVelocityInput,velocity,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess) return false;
 stepHammerContactKernel<<<(stringCount+127)/128,128>>>(layout.hammerCompressionInput,layout.hammerVelocityInput,
  layout.hammerK1,layout.hammerK3,layout.hammerC0,layout.hammerKMaxwell1,layout.hammerTau1,layout.hammerQ1,
  layout.hammerKMaxwell2,layout.hammerTau2,layout.hammerQ2,layout.hammerContactForce,dt);
 if(cudaGetLastError()!=cudaSuccess) return false;
 return cudaMemcpy(output,layout.hammerContactForce,stringCount*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess;
}
bool stepCoupledWaveguides(const float* hammerExcitation, float* bridgeTravelingWave, float dtSeconds) noexcept {
 if(!hammerExcitation||!bridgeTravelingWave||!std::isfinite(dtSeconds)||dtSeconds<=0.0f) return false;
 for(unsigned s=0;s<stringCount;++s) if(!std::isfinite(hammerExcitation[s])) return false;
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock||!stringsCalibrated||!calibrated) return false;
 if(cudaMemcpy(layout.hammerExcitation,hammerExcitation,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess) return false;
 stepCoupledWaveguidesKernel<<<(stringCount+127)/128,128>>>(layout.forward,layout.backward,
  layout.delayLength,layout.cursor,layout.hammerReflection,layout.bridgeReflection,
  layout.hammerExcitation,layout.bridgePosition,layout.bridgeVelocity,layout.bridgeImpedance,
  layout.bridgeIncidentPrevious,layout.bridgeForce,layout.pickupOutput,dtSeconds);
 if(cudaGetLastError()!=cudaSuccess) return false;
 advanceModesKernel<<<1,128>>>(layout.bridgeForce,layout.bridgeShape,layout.modeOmega,
  layout.modeDamping,layout.modeMass,layout.soundboardPosition,layout.soundboardVelocity,dtSeconds);
 if(cudaGetLastError()!=cudaSuccess) return false;
 projectBoardToBridgeKernel<<<(stringCount+127)/128,128>>>(layout.bridgeShape,
  layout.soundboardPosition,layout.soundboardVelocity,layout.bridgePosition,layout.bridgeVelocity);
 if(cudaGetLastError()!=cudaSuccess) return false;
 return cudaMemcpy(bridgeTravelingWave,layout.pickupOutput,stringCount*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess;
}
bool stepHammerCoupledWaveguides(const float* compression,const float* compressionVelocity,
                                 float* bridgeTravelingWave,float dtSeconds) noexcept {
 if(!compression||!compressionVelocity||!bridgeTravelingWave||
    !std::isfinite(dtSeconds)||dtSeconds<=0.0f) return false;
 for(unsigned s=0;s<stringCount;++s)
  if(!std::isfinite(compression[s])||compression[s]<0.0f||
     !std::isfinite(compressionVelocity[s])) return false;
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock||!stringsCalibrated||!calibrated||!hammerCalibrated) return false;
 if(cudaMemcpy(layout.hammerCompressionInput,compression,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.hammerVelocityInput,compressionVelocity,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess) return false;
 stepHammerContactKernel<<<(stringCount+127)/128,128>>>(layout.hammerCompressionInput,layout.hammerVelocityInput,
  layout.hammerK1,layout.hammerK3,layout.hammerC0,layout.hammerKMaxwell1,layout.hammerTau1,layout.hammerQ1,
  layout.hammerKMaxwell2,layout.hammerTau2,layout.hammerQ2,layout.hammerContactForce,dtSeconds);
 if(cudaGetLastError()!=cudaSuccess) return false;
 convertHammerForceToWaveKernel<<<(stringCount+127)/128,128>>>(layout.hammerContactForce,
  layout.bridgeImpedance,layout.hammerExcitation,dtSeconds);
 if(cudaGetLastError()!=cudaSuccess) return false;
 stepCoupledWaveguidesKernel<<<(stringCount+127)/128,128>>>(layout.forward,layout.backward,
  layout.delayLength,layout.cursor,layout.hammerReflection,layout.bridgeReflection,
  layout.hammerExcitation,layout.bridgePosition,layout.bridgeVelocity,layout.bridgeImpedance,
  layout.bridgeIncidentPrevious,layout.bridgeForce,layout.pickupOutput,dtSeconds);
 if(cudaGetLastError()!=cudaSuccess) return false;
 advanceModesKernel<<<1,128>>>(layout.bridgeForce,layout.bridgeShape,layout.modeOmega,
  layout.modeDamping,layout.modeMass,layout.soundboardPosition,layout.soundboardVelocity,dtSeconds);
 if(cudaGetLastError()!=cudaSuccess) return false;
 projectBoardToBridgeKernel<<<(stringCount+127)/128,128>>>(layout.bridgeShape,
  layout.soundboardPosition,layout.soundboardVelocity,layout.bridgePosition,layout.bridgeVelocity);
 if(cudaGetLastError()!=cudaSuccess) return false;
 return cudaMemcpy(bridgeTravelingWave,layout.pickupOutput,stringCount*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess;
}
bool renderCoupledBlock(const float* compressionFrames,const float* velocityFrames,
                        float* monoOutput,std::uint32_t frameCount,float dtSeconds,
                        float outputNormalization,RenderDiagnostics* diagnostics) noexcept {
 if(!compressionFrames||!velocityFrames||!monoOutput||frameCount==0u||
    frameCount>maximumRenderBlockFrames||!std::isfinite(dtSeconds)||dtSeconds<=0.0f||
    !std::isfinite(outputNormalization)||outputNormalization<=0.0f)
   return false;
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock||!stringsCalibrated||!calibrated||!hammerCalibrated) return false;
 const auto inputBytes=static_cast<std::size_t>(frameCount)*stringCount*sizeof(float);
 if(cachedRenderDecayDt!=dtSeconds) {
   updateHammerDecayKernel<<<(stringCount+127)/128,128>>>(layout.hammerTau1,layout.hammerTau2,
     layout.hammerDecay1,layout.hammerDecay2,dtSeconds);
   if(cudaGetLastError()!=cudaSuccess) return false;
   cachedRenderDecayDt=dtSeconds;
 }
 const auto uploadStart=std::chrono::steady_clock::now();
 if(cudaMemcpy(layout.renderCompressionFrames,compressionFrames,inputBytes,cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.renderVelocityFrames,velocityFrames,inputBytes,cudaMemcpyHostToDevice)!=cudaSuccess)
   return false;
 const auto uploadEnd=std::chrono::steady_clock::now();
 cudaEvent_t kernelStartEvent=nullptr,kernelEndEvent=nullptr;
 if(diagnostics!=nullptr && (cudaEventCreate(&kernelStartEvent)!=cudaSuccess ||
                              cudaEventCreate(&kernelEndEvent)!=cudaSuccess)) {
   if(kernelStartEvent) cudaEventDestroy(kernelStartEvent);
   if(kernelEndEvent) cudaEventDestroy(kernelEndEvent);
   return false;
 }
 int device=0,cooperative=0,multiprocessors=0,activeBlocksPerSm=0;
 if(cudaGetDevice(&device)!=cudaSuccess ||
    cudaDeviceGetAttribute(&cooperative,cudaDevAttrCooperativeLaunch,device)!=cudaSuccess ||
    cudaDeviceGetAttribute(&multiprocessors,cudaDevAttrMultiProcessorCount,device)!=cudaSuccess ||
    cooperative==0 || multiprocessors<=0 ||
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&activeBlocksPerSm,
      renderCoupledBlockKernel,renderThreadsPerBlock,0)!=cudaSuccess ||
    activeBlocksPerSm<=0) return false;
 // Cooperative grids must be resident in full. Size the persistent grid from
 // the kernel's measured occupancy, not merely one CTA per SM.
 const auto residentBlocks=static_cast<std::uint32_t>(multiprocessors*activeBlocksPerSm);
 const std::uint32_t gridBlocks=std::min(residentBlocks,maximumRenderGridBlocks);
 RenderKernelParams params{
   layout.renderCompressionFrames,layout.renderVelocityFrames,
   layout.hammerQ1,layout.hammerQ2,layout.hammerDecay1,layout.hammerDecay2,layout.hammerK1,layout.hammerK3,layout.hammerC0,
   layout.hammerKMaxwell1,layout.hammerTau1,layout.hammerKMaxwell2,layout.hammerTau2,
   layout.bridgeImpedance,layout.hammerReflection,layout.bridgeReflection,
   layout.bridgePosition,layout.bridgeVelocity,layout.bridgeIncidentPrevious,
   layout.forward,layout.backward,layout.delayLength,layout.cursor,
   layout.bridgeForce,layout.hammerContactForce,layout.pickupOutput,layout.bridgeShape,
   layout.modeOmega,layout.modeDamping,layout.modeMass,layout.soundboardPosition,
   layout.soundboardVelocity,layout.renderOutput,layout.renderBlockSums,layout.modeForcePartials,frameCount,gridBlocks,dtSeconds,outputNormalization
 };
 void* kernelArgs[]={&params};
 if(diagnostics!=nullptr && cudaEventRecord(kernelStartEvent,nullptr)!=cudaSuccess) {
   cudaEventDestroy(kernelStartEvent); cudaEventDestroy(kernelEndEvent); return false;
 }
 if(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(renderCoupledBlockKernel),
      dim3(gridBlocks),dim3(renderThreadsPerBlock),kernelArgs,0,nullptr)!=cudaSuccess) {
   if(kernelStartEvent) cudaEventDestroy(kernelStartEvent);
   if(kernelEndEvent) cudaEventDestroy(kernelEndEvent);
   return false;
 }
 if(diagnostics!=nullptr && cudaEventRecord(kernelEndEvent,nullptr)!=cudaSuccess) {
   cudaEventDestroy(kernelStartEvent); cudaEventDestroy(kernelEndEvent); return false;
 }
 // One persistent block advances all 768 strings and the shared 96-mode board
 // across the entire audio block, avoiding thousands of per-sample launches.
 if (diagnostics != nullptr) {
   std::array<float,stringCount> contact{}, pickup{}, reaction{};
   std::array<float,modes> board{};
   if (cudaMemcpy(contact.data(),layout.hammerContactForce,stringCount*sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess ||
       cudaMemcpy(pickup.data(),layout.pickupOutput,stringCount*sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess ||
       cudaMemcpy(reaction.data(),layout.bridgeForce,stringCount*sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess ||
       cudaMemcpy(board.data(),layout.soundboardPosition,modes*sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess)
     return false;
   diagnostics->maxHammerContactForce=0.0f;
   diagnostics->maxStringPickup=0.0f;
   diagnostics->maxBridgeReactionForce=0.0f;
   diagnostics->maxSoundboardDisplacement=0.0f;
   for (const auto value : contact) diagnostics->maxHammerContactForce=std::max(diagnostics->maxHammerContactForce,std::abs(value));
   for (const auto value : pickup) diagnostics->maxStringPickup=std::max(diagnostics->maxStringPickup,std::abs(value));
   for (const auto value : reaction) diagnostics->maxBridgeReactionForce=std::max(diagnostics->maxBridgeReactionForce,std::abs(value));
   for (const auto value : board) diagnostics->maxSoundboardDisplacement=std::max(diagnostics->maxSoundboardDisplacement,std::abs(value));
 }
 const auto downloadStart=std::chrono::steady_clock::now();
 const bool outputCopied=cudaMemcpy(monoOutput,layout.renderOutput,
   static_cast<std::size_t>(frameCount)*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess;
 const auto downloadEnd=std::chrono::steady_clock::now();
 if(diagnostics!=nullptr) {
   float kernelMs=0.0f;
   const bool timingOk=outputCopied && cudaEventElapsedTime(&kernelMs,kernelStartEvent,kernelEndEvent)==cudaSuccess;
   diagnostics->hostToDeviceMicros=static_cast<float>(std::chrono::duration_cast<std::chrono::microseconds>(uploadEnd-uploadStart).count());
   diagnostics->kernelMicros=timingOk ? kernelMs*1000.0f : -1.0f;
   diagnostics->deviceToHostMicros=static_cast<float>(std::chrono::duration_cast<std::chrono::microseconds>(downloadEnd-downloadStart).count());
   cudaEventDestroy(kernelStartEvent); cudaEventDestroy(kernelEndEvent);
   if(!timingOk) return false;
 }
 return outputCopied;
}
bool advanceSharedSoundboard(const float* forces,float* displacements,float dt) noexcept {
 if(!forces||!displacements||!std::isfinite(dt)||dt<=0.0f) return false;
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock||!calibrated) return false;
 if(cudaMemcpy(layout.bridgeForce,forces,stringCount*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess) return false;
 advanceModesKernel<<<1,128>>>(layout.bridgeForce,layout.bridgeShape,layout.modeOmega,
   layout.modeDamping,layout.modeMass,layout.soundboardPosition,layout.soundboardVelocity,dt);
 if(cudaGetLastError()!=cudaSuccess) return false;
 projectBoardToBridgeKernel<<<(stringCount+127)/128,128>>>(layout.bridgeShape,layout.soundboardPosition,layout.soundboardVelocity,layout.bridgePosition,layout.bridgeVelocity);
 if(cudaGetLastError()!=cudaSuccess) return false;
 return cudaMemcpy(displacements,layout.bridgePosition,stringCount*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess;
}
}
