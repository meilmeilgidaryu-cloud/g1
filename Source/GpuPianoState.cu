#include "GpuPianoState.h"
#include "GpuBackend.h"
#include "PianoScale.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <mutex>
#include <vector>
#include <algorithm>
#include <array>
namespace {
constexpr std::uint32_t voices=g1::engine::maximumVoices;
constexpr std::uint32_t stringsPerVoice=g1::engine::stringsPerVoice;
constexpr std::uint32_t stringCount=voices*stringsPerVoice;
constexpr std::uint32_t delaySamples=4096;
constexpr std::uint32_t maximumRenderBlockFrames=2048;
constexpr std::uint32_t modes=g1::engine::sharedSoundboardModes;
constexpr std::uint64_t waveSamples=static_cast<std::uint64_t>(stringCount)*delaySamples;
constexpr std::uint64_t couplingCount=static_cast<std::uint64_t>(modes)*stringCount;
constexpr std::uint64_t floatCount=waveSamples*2u + static_cast<std::uint64_t>(stringCount)*24u
    + static_cast<std::uint64_t>(modes)*5u + couplingCount
    + static_cast<std::uint64_t>(stringCount)*maximumRenderBlockFrames*2u
    + maximumRenderBlockFrames;
constexpr std::uint64_t allocationBytes=floatCount*sizeof(float) + static_cast<std::uint64_t>(stringCount)*2u*sizeof(std::uint32_t);
struct DeviceLayout {
 float *forward,*backward,*hammerCompression,*hammerVelocity,*bridgePosition,*bridgeVelocity,*bridgeForce;
 float *hammerReflection,*bridgeReflection,*hammerExcitation,*bridgeExcitation,*pickupOutput,*bridgeShape;
 float *hammerK1,*hammerK3,*hammerC0,*hammerKMaxwell1,*hammerTau1,*hammerQ1,*hammerKMaxwell2,*hammerTau2,*hammerQ2;
 float *hammerCompressionInput,*hammerVelocityInput,*hammerContactForce;
 float *bridgeImpedance,*bridgeIncidentPrevious;
 std::uint32_t *delayLength,*cursor;
 float *soundboardPosition,*soundboardVelocity,*modeOmega,*modeDamping,*modeMass;
 float *renderCompressionFrames,*renderVelocityFrames,*renderOutput;
};
std::mutex stateMutex;
void* stateBlock=nullptr;
std::uint64_t stateBytes=0;
DeviceLayout layout{};
bool calibrated=false;
bool stringsCalibrated=false;
bool hammerCalibrated=false;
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
__global__ void renderCoupledBlockKernel(
 const float* compressionFrames,const float* velocityFrames,
 float* q1,float* q2,const float* k1,const float* k3,const float* c0,
 const float* km1,const float* tau1,const float* km2,const float* tau2,
 const float* bridgeImpedance,const float* hammerReflection,const float* bridgeReflection,
 float* bridgePosition,float* bridgeVelocity,float* previousIncident,
 float* forward,float* backward,const std::uint32_t* delayLength,std::uint32_t* cursor,
 float* bridgeForce,float* contactForceDiagnostic,float* pickup,const float* shape,const float* omega,
 const float* damping,const float* mass,float* modePosition,float* modeVelocity,
 float* output,std::uint32_t frameCount,float dt)
{
 const unsigned s=threadIdx.x;
 __shared__ float reduction[stringCount];
 float maximumContactForce=0.0f;
 for(std::uint32_t frame=0;frame<frameCount;++frame) {
   const std::uint64_t inputOffset=static_cast<std::uint64_t>(frame)*stringCount+s;
   const float x=compressionFrames[inputOffset], v=velocityFrames[inputOffset];
   const float a1=expf(-dt/tau1[s]), a2=expf(-dt/tau2[s]);
   q1[s]=a1*q1[s]+km1[s]*tau1[s]*(1.0f-a1)*v;
   q2[s]=a2*q2[s]+km2[s]*tau2[s]*(1.0f-a2)*v;
   const float contact=fmaxf(0.0f,k1[s]*x+k3[s]*x*x*x+c0[s]*v+q1[s]+q2[s]);
   maximumContactForce=fmaxf(maximumContactForce,contact);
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
   __syncthreads();

   if(s<modes) {
     float generalizedForce=0.0f;
     for(unsigned lane=0;lane<stringCount;++lane)
       generalizedForce+=shape[static_cast<std::uint64_t>(s)*stringCount+lane]*bridgeForce[lane];
     const float w=omega[s], alpha=0.5f*damping[s], w2=w*w, q=w2-alpha*alpha;
     const float equilibrium=generalizedForce/(mass[s]*w2);
     const float y=modePosition[s]-equilibrium, mv=modeVelocity[s];
     float A,B,C,D;
     if(q>1.0e-12f) {
       const float beta=sqrtf(q), phase=beta*dt, decay=expf(-alpha*dt);
       const float S=decay*sinf(phase)/beta, T=decay*cosf(phase);
       A=T+alpha*S; B=S; C=-w2*S; D=T-alpha*S;
     } else if(q< -1.0e-12f) {
       const float gamma=sqrtf(-q), e1=expf((-alpha+gamma)*dt), e2=expf((-alpha-gamma)*dt);
       B=(e1-e2)/(2.0f*gamma);
       A=0.5f*((1.0f+alpha/gamma)*e1+(1.0f-alpha/gamma)*e2);
       D=0.5f*((1.0f-alpha/gamma)*e1+(1.0f+alpha/gamma)*e2);
       C=-w2*B;
     } else {
       const float decay=expf(-alpha*dt);
       B=dt*decay; A=decay*(1.0f+alpha*dt);
       C=-w2*B; D=decay*(1.0f-alpha*dt);
     }
     modePosition[s]=equilibrium+A*y+B*mv;
     modeVelocity[s]=C*y+D*mv;
   }
   __syncthreads();

   float boardPosition=0.0f, boardVelocity=0.0f;
   for(unsigned m=0;m<modes;++m) {
     const float coupling=shape[static_cast<std::uint64_t>(m)*stringCount+s];
     boardPosition+=coupling*modePosition[m];
     boardVelocity+=coupling*modeVelocity[m];
   }
   bridgePosition[s]=boardPosition;
   bridgeVelocity[s]=boardVelocity;
   reduction[s]=pickup[s];
   __syncthreads();
   unsigned active=stringCount;
   while(active>1u) {
     const unsigned half=(active+1u)/2u;
     if(s<active/2u) reduction[s]+=reduction[s+half];
     __syncthreads();
     active=half;
   }
   if(s==0u) output[frame]=reduction[0]*rsqrtf(static_cast<float>(stringCount));
   __syncthreads();
 }
 contactForceDiagnostic[s]=maximumContactForce;
}

__global__ void configureVoiceLanesKernel(
 float* forward,float* backward,std::uint32_t* delayLength,std::uint32_t* cursor,
 float* hammerReflection,float* bridgeReflection,float* bridgeImpedance,
 float* hammerK1,float* hammerK3,float* hammerC0,
 float* hammerKMaxwell1,float* hammerTau1,float* hammerKMaxwell2,float* hammerTau2,
 float* hammerQ1,float* hammerQ2,float* bridgeIncidentPrevious,
 std::uint32_t firstLane,std::uint32_t delay,float h,float b,float z,
 float k1,float k3,float c0,float km1,float tau1,float km2,float tau2)
{
 const std::uint32_t string=threadIdx.x;
 if(string>=stringsPerVoice) return;
 const std::uint32_t lane=firstLane+string;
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
 layout.hammerQ2=p;p+=stringCount; layout.hammerCompressionInput=p;p+=stringCount;
 layout.hammerVelocityInput=p;p+=stringCount; layout.hammerContactForce=p;p+=stringCount;
 layout.bridgeImpedance=p;p+=stringCount; layout.bridgeIncidentPrevious=p;p+=stringCount;
 layout.renderCompressionFrames=p;p+=static_cast<std::uint64_t>(stringCount)*maximumRenderBlockFrames;
 layout.renderVelocityFrames=p;p+=static_cast<std::uint64_t>(stringCount)*maximumRenderBlockFrames;
 layout.renderOutput=p;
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
 std::vector<float> shape(couplingCount);
 for(unsigned mode=0;mode<modes;++mode) {
   const auto& item=candidates[mode];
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
 constexpr float hammerReflectionEstimate=0.995f;
 constexpr float bridgeReflectionEstimate=0.985f;
 constexpr float effectiveHammerMassKg=0.008f;
 constexpr float dampingRatioEstimate=0.35f;
 for(unsigned slot=0;slot<voices;++slot) {
   const int note=21+static_cast<int>(slot%88u);
   const auto* entry=g1::physics::findPianoScale(note);
   g1::physics::StringScaleDerived derived{};
   if(!entry||!g1::physics::deriveStringScale(note,sampleRate,derived)) return false;
   const float omegaString=6.2831853071795864769f*entry->frequencyHz;
   const float stiffness=omegaString*omegaString*effectiveHammerMassKg;
   const float cubic=0.15f*stiffness/(0.001f*0.001f);
   const float dampingValue=2.0f*dampingRatioEstimate*sqrtf(stiffness*effectiveHammerMassKg);
   for(unsigned string=0;string<stringsPerVoice;++string) {
     const unsigned lane=slot*stringsPerVoice+string;
     delays[lane]=derived.roundTripDelaySamples;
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
 return uploadSoundboardCalibration(board)&&uploadStringCalibration(strings)&&uploadHammerCalibration(hammer);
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
 constexpr float hammerReflectionEstimate=0.995f;
 constexpr float bridgeReflectionEstimate=0.985f;
 constexpr float effectiveHammerMassKg=0.008f;
 constexpr float dampingRatioEstimate=0.35f;
 constexpr float referenceCompressionMetres=0.001f;
 const float omega=6.2831853071795864769f*scale->frequencyHz;
 const float stiffness=omega*omega*effectiveHammerMassKg;
 const float cubic=0.15f*stiffness/(referenceCompressionMetres*referenceCompressionMetres);
 const float damping=2.0f*dampingRatioEstimate*sqrtf(stiffness*effectiveHammerMassKg);
 const std::uint32_t first=voiceSlot*stringsPerVoice;
 configureVoiceLanesKernel<<<1,stringsPerVoice>>>(
  layout.forward,layout.backward,layout.delayLength,layout.cursor,
  layout.hammerReflection,layout.bridgeReflection,layout.bridgeImpedance,
  layout.hammerK1,layout.hammerK3,layout.hammerC0,
  layout.hammerKMaxwell1,layout.hammerTau1,layout.hammerKMaxwell2,layout.hammerTau2,
  layout.hammerQ1,layout.hammerQ2,layout.bridgeIncidentPrevious,
  first,derived.roundTripDelaySamples,hammerReflectionEstimate,bridgeReflectionEstimate,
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
                        RenderDiagnostics* diagnostics) noexcept {
 if(!compressionFrames||!velocityFrames||!monoOutput||frameCount==0u||
    frameCount>maximumRenderBlockFrames||!std::isfinite(dtSeconds)||dtSeconds<=0.0f)
   return false;
 const std::lock_guard<std::mutex> lock(stateMutex);
 if(!stateBlock||!stringsCalibrated||!calibrated||!hammerCalibrated) return false;
 const auto inputBytes=static_cast<std::size_t>(frameCount)*stringCount*sizeof(float);
 if(cudaMemcpy(layout.renderCompressionFrames,compressionFrames,inputBytes,cudaMemcpyHostToDevice)!=cudaSuccess||
    cudaMemcpy(layout.renderVelocityFrames,velocityFrames,inputBytes,cudaMemcpyHostToDevice)!=cudaSuccess)
   return false;
 renderCoupledBlockKernel<<<1,stringCount>>>(
   layout.renderCompressionFrames,layout.renderVelocityFrames,
   layout.hammerQ1,layout.hammerQ2,layout.hammerK1,layout.hammerK3,layout.hammerC0,
   layout.hammerKMaxwell1,layout.hammerTau1,layout.hammerKMaxwell2,layout.hammerTau2,
   layout.bridgeImpedance,layout.hammerReflection,layout.bridgeReflection,
   layout.bridgePosition,layout.bridgeVelocity,layout.bridgeIncidentPrevious,
   layout.forward,layout.backward,layout.delayLength,layout.cursor,
   layout.bridgeForce,layout.hammerContactForce,layout.pickupOutput,layout.bridgeShape,layout.modeOmega,
   layout.modeDamping,layout.modeMass,layout.soundboardPosition,layout.soundboardVelocity,
   layout.renderOutput,frameCount,dtSeconds);
 if(cudaGetLastError()!=cudaSuccess) return false;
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
 return cudaMemcpy(monoOutput,layout.renderOutput,
   static_cast<std::size_t>(frameCount)*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess;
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
