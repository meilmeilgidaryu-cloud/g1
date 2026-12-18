# g1 engineering baseline

## Fixed hardware
- NVIDIA GTX 1050, Pascal compute capability 6.1 (SM 6.1).
- Windows 10/11 x64, Visual Studio 2022 MSVC v143, CUDA Toolkit 12.6.x.
- Compile CUDA for sm_61. Do not silently change the target GPU architecture.

## Precision contract — mandatory
**Every internal audio and physical-model state is FP32.** This includes string wave/delay state, hammer contact, bridge state, global soundboard modes/FDTD state, GPU intermediates, mixing and accumulation. Do not use FP16/BF16/FP64 as internal substitute precision. Convert to 16/24-bit only at the final PCM output boundary. Use C++ float/CUDA float and MSVC /fp:precise.

## Runtime budgets
- 256-voice target polyphony.
- VRAM budget 768 MiB default; user-selectable ceiling 1536 MiB.
- No CUDA context or VRAM allocation during app/plugin startup.
- Explicit activation initializes CUDA; deactivation releases GPU resources.
- Audio callback must never block waiting for CUDA.
- Budget allocator must reserve headroom for display/driver/other GPU users.

## Architecture
JUCE VST3 + Standalone; WASAPI standalone I/O; CUDA backend for GTX 1050.
Digital waveguides for strings, nonlinear hammer/string interaction, bidirectional bridge coupling, one globally shared soundboard state for all notes. Start with a hybrid modal soundboard; add FDTD only where measured accuracy justifies the GTX 1050 cost.

## Validation
Do not claim 256-voice dropout-free operation until measured on the actual GTX 1050 runner. Record sample rate, block size, CUDA kernel/transfer latency, callback deadline misses, dropout count and VRAM use.

Current processor is a silent compile scaffold, not a playable piano. Physical-model synthesis and an enforcing VRAM allocator remain to be implemented.

## Current implementation checkpoint
- The CUDA backend enforces its configured VRAM budget for g1-owned allocations.
- Explicit GPU activation allocates persistent FP32 waveguide buffers for 256 voices × 3 strings × 4096 samples in each travel direction, plus per-string hammer/bridge state.
- A single 96-mode soundboard state is allocated globally and shared by the voice bank; it is not duplicated per MIDI note.
- The current state allocation is infrastructure only: calibrated modal coefficients, hammer contact dynamics, and audio-callback rendering are not yet implemented. The processor intentionally remains silent rather than emitting a fake oscillator tone.

## Shared soundboard modal kernel checkpoint
- Added a 96-mode CUDA modal state integrator using an exact zero-order-hold state transition for under-, critically-, and over-damped oscillators. Each mode receives the sum of all 768 string bridge forces projected through a shared mode-shape matrix.
- The same uploaded bridge-shape matrix projects global modal displacement back to every string bridge, so the coupling map is reciprocal in both directions.
- Modal angular frequencies, damping, modal masses and bridge-shape coefficients must be supplied from a measured/calibrated instrument dataset. The engine deliberately supplies no guessed modal values.
- The synchronous calibration/step API is diagnostic/offline only and must not be called from JUCE's realtime audio callback. The MIDI renderer, hammer contact solver, waveguide time-step kernels, and asynchronous audio transport remain unfinished.

## Bidirectional string waveguide kernel checkpoint
- Added a CUDA one-sample stepping kernel for 768 independent bidirectional delay-line strings.
- Each string has a separately uploaded delay length and hammer/bridge reflection coefficient; coefficients are validated and there are no generated defaults.
- The kernel exchanges traveling-wave values at the hammer and bridge boundaries and reports the bridge-end traveling-wave sum.
- This is a low-level stepping primitive, not yet a calibrated complete string model: dispersion/loss filters, nonlinear hammer contact, measured instrument parameter tables, MIDI voice allocation, and realtime-safe asynchronous audio transport are still required.
- The exposed host API uses synchronous transfers and is diagnostic only; it is not wired into processBlock.


## Modal integration stability update
- Replaced the explicit-Euler modal update with the closed-form damped-oscillator state transition under constant force over one step.
- The update handles underdamped, critically damped, and overdamped parameter regimes without the timestep stability restriction of explicit Euler.
- This improves numerical integration stability; it does not supply missing measured modal calibration or complete the audio renderer.

- The overdamped transition uses its two real characteristic roots directly, avoiding an unstable `exp(-alpha*dt) * cosh(gamma*dt)` product for strongly overdamped modes.


## Calibrated nonlinear hammer-contact primitive
- Added a per-string nonlinear viscoelastic contact step: cubic nonlinear spring, instantaneous viscous damping, and two generalized-Maxwell relaxation branches.
- Maxwell branch memory is advanced analytically for constant compression velocity over each diagnostic step, producing rate-dependent loading/unloading hysteresis.
- All seven coefficient arrays are mandatory, finite, and range-checked before upload; no guessed felt constants are supplied. This parameterized primitive is not calibrated to a named piano and is not yet connected to MIDI/rendering.
- The host step API is synchronous and diagnostic-only; realtime audio integration remains unfinished.
