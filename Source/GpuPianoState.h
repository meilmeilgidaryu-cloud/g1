#pragma once
#include <cstdint>
namespace g1::engine {
inline constexpr std::uint32_t maximumVoices = 256;
inline constexpr std::uint32_t stringsPerVoice = 3;
inline constexpr std::uint32_t sharedSoundboardModes = 96;
struct StateInfo { bool allocated{}; std::uint64_t bytes{}; std::uint32_t voices{}, stringsPerVoice{}, soundboardModes{}; };
struct StringCalibration {
    const std::uint32_t* delaySamples{};
    const float* hammerReflection{};
    const float* bridgeReflection{};
    // Measured characteristic transverse-wave impedance sqrt(tension * linear density), N s/m.
    const float* bridgeImpedanceNsPerM{};
};
struct HammerCalibration {
    // Per-string SI coefficients for nonlinear spring + two Maxwell branches.
    const float* linearStiffnessNPerM{};
    const float* cubicStiffnessNPerM3{};
    const float* instantaneousDampingNsPerM{};
    const float* maxwellStiffness1NPerM{};
    const float* maxwellRelaxation1Seconds{};
    const float* maxwellStiffness2NPerM{};
    const float* maxwellRelaxation2Seconds{};
};
struct SoundboardCalibration {
    // Arrays contain measured/calibrated values in SI units, mode-major:
    // omegaRadPerSecond[96], viscousDampingRatePerSecond[96] (coefficient in
    // x'' + dampingRate*x' + omega^2*x = force/mass), modalMassKg[96],
    // bridgeShape[96 * 768]. No default/fabricated coefficients are supplied.
    const float* omegaRadPerSecond{};
    const float* dampingPerSecond{}; // viscous damping rate, s^-1
    const float* modalMassKg{};
    const float* bridgeShape{};
};
bool initializeDeviceState() noexcept;
// Builds explicitly estimated, non-measured baseline parameters and uploads all 768 string lanes and 96 shared modes.
bool initializeAnalyticalCalibration(double sampleRate) noexcept;
void shutdownDeviceState() noexcept;
StateInfo queryState() noexcept;
// Calibration is mandatory before advancing the soundboard. bridgeShape is
// the reciprocal projection used for both string-to-board and board-to-string coupling.
bool uploadSoundboardCalibration(const SoundboardCalibration& calibration) noexcept;
bool uploadStringCalibration(const StringCalibration& calibration) noexcept;
bool uploadHammerCalibration(const HammerCalibration& calibration) noexcept;
// Configure one reserved three-string voice slot from the published instrument scale.
// Reflection and hammer-contact seeds are analytical estimates, not measurements.
bool configureVoiceStringLanes(std::uint32_t voiceSlot, int midiNote, double sampleRate) noexcept;
// Offline/diagnostic synchronous step; compression is nonnegative and dt is seconds.
bool stepHammerContact(const float* compression, const float* compressionVelocity, float* contactForce, float dtSeconds) noexcept;
bool stepStringWaveguides(const float* hammerExcitation, const float* bridgeExcitation, float* bridgeTravelingWave) noexcept;
// Reciprocal staggered GPU step: string waves load the shared board, whose motion drives each bridge boundary.
// Requires measured string impedance, bridge reflection and soundboard modal calibration.
bool stepCoupledWaveguides(const float* hammerExcitation, float* bridgeTravelingWave, float dtSeconds) noexcept;
// Combined diagnostic step: nonlinear felt force -> string traveling-wave excitation -> shared board.
// Compression and velocity are per-string SI inputs; requires both hammer and string calibration.
bool stepHammerCoupledWaveguides(const float* compression, const float* compressionVelocity,
                                 float* bridgeTravelingWave, float dtSeconds) noexcept;
// Worker-thread block renderer. Inputs are frame-major [frame * 768 + stringLane];
// outputs one mono FP32 sample per frame. Never call from the audio callback.
inline constexpr std::uint32_t maximumRenderBlockFrames = 2048;
struct RenderDiagnostics {
    float maxHammerContactForce{};
    float maxStringPickup{};
    float maxBridgeReactionForce{};
    float maxSoundboardDisplacement{};
    float hostToDeviceMicros{};
    float kernelMicros{};
    float deviceToHostMicros{};
};
bool renderCoupledBlock(const float* hammerCompressionFrames, const float* hammerVelocityFrames,
                        float* monoOutput, std::uint32_t frameCount, float dtSeconds,
                        float outputNormalization, RenderDiagnostics* diagnostics = nullptr) noexcept;
// Offline/diagnostic synchronous step; deliberately not safe for a realtime audio callback.
bool advanceSharedSoundboard(const float* bridgeForces, float* bridgeDisplacements, float dtSeconds) noexcept;
}
