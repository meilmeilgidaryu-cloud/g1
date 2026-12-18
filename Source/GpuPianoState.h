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
void shutdownDeviceState() noexcept;
StateInfo queryState() noexcept;
// Calibration is mandatory before advancing the soundboard. bridgeShape is
// the reciprocal projection used for both string-to-board and board-to-string coupling.
bool uploadSoundboardCalibration(const SoundboardCalibration& calibration) noexcept;
bool uploadStringCalibration(const StringCalibration& calibration) noexcept;\nbool uploadHammerCalibration(const HammerCalibration& calibration) noexcept;\n// Offline/diagnostic synchronous step; compression is nonnegative and dt is seconds.\nbool stepHammerContact(const float* compression, const float* compressionVelocity, float* contactForce, float dtSeconds) noexcept;
bool stepStringWaveguides(const float* hammerExcitation, const float* bridgeExcitation, float* bridgeTravelingWave) noexcept;
// Offline/diagnostic synchronous step; deliberately not safe for a realtime audio callback.
bool advanceSharedSoundboard(const float* bridgeForces, float* bridgeDisplacements, float dtSeconds) noexcept;
}
