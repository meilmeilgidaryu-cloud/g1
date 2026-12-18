# g1 engineering baseline

## Fixed hardware
- NVIDIA GTX 1050, Pascal compute capability 6.1 (SM 6.1).
- Windows 10/11 x64, Visual Studio 2022 MSVC v143, CUDA Toolkit version must match the installed self-hosted runner toolchain; the current Windows build job verifies the installed CUDA compiler before configuring.
- Compile CUDA for sm_61. Do not silently change the target GPU architecture.

## Precision contract — mandatory
**Every internal audio and physical-model state is FP32.** This includes string wave/delay state, hammer contact, bridge state, global soundboard modes/FDTD state, GPU intermediates, mixing and accumulation. Do not use FP16/BF16/FP64 as internal substitute precision. Convert to 16/24-bit only at the final PCM output boundary. Use C++ float/CUDA float and MSVC /fp:precise.

## Runtime budgets
- 256-voice fixed target polyphony.
- Sample-rate target: 44.1 / 48 / 96 kHz only; 96 kHz is the maximum. Standalone selection controls are not yet implemented.
- Hard VRAM ceiling: 768 MiB. UI exposes 256 MiB, 512 MiB and 768 MiB budgets; no configuration may exceed 768 MiB.
- No CUDA context or VRAM allocation during app/plugin startup.
- Explicit activation initializes CUDA; deactivation releases GPU resources.
- Audio callback must never block waiting for CUDA.
- Budget allocator must reserve headroom for display/driver/other GPU users.

## Architecture
JUCE VST3 + Standalone; WASAPI standalone I/O; CUDA backend for GTX 1050.
Digital waveguides for strings, nonlinear hammer/string interaction, bidirectional bridge coupling, one globally shared soundboard state for all notes. Start with a hybrid modal soundboard; add FDTD only where measured accuracy justifies the GTX 1050 cost.

## Validation
Do not claim 256-voice dropout-free operation until measured on the actual GTX 1050 runner. Record sample rate, block size, CUDA kernel/transfer latency, callback deadline misses, dropout count and VRAM use.

Current processor is a silent compile scaffold, not a playable piano. The processor intentionally remains silent. Fixed-capacity 256-slot MIDI note allocation, note-off handling, sustain pedal, all-notes-off and all-sound-off bookkeeping are implemented without heap allocation or locking in the callback. A calibrated physical-model renderer and realtime-safe GPU audio transport remain to be implemented.

## Current implementation checkpoint
- The CUDA backend enforces its configured VRAM budget for g1-owned allocations.
- Explicit GPU activation allocates persistent FP32 waveguide buffers for 256 voices × 3 strings × 4096 samples in each travel direction, plus per-string hammer/bridge state.
- A single 96-mode soundboard state is allocated globally and shared by the voice bank; it is not duplicated per MIDI note.
- The current state allocation is infrastructure only: calibrated modal coefficients, hammer contact dynamics, and audio-callback rendering are not yet implemented. The processor intentionally remains silent rather than emitting a fake oscillator tone.

## Shared soundboard modal kernel checkpoint
- Added a 96-mode CUDA modal state integrator using an exact zero-order-hold state transition for under-, critically-, and over-damped oscillators. Each mode receives the sum of all 768 string bridge forces projected through a shared mode-shape matrix.
- The same uploaded bridge-shape matrix projects global modal displacement back to every string bridge, so the coupling map is reciprocal in both directions.
- Modal angular frequencies, damping, modal masses and bridge-shape coefficients must be supplied from a measured/calibrated instrument dataset. The engine deliberately supplies no guessed modal values.
- The synchronous calibration/step API is diagnostic/offline only and must not be called from JUCE's realtime audio callback. The fixed-capacity MIDI voice allocator is implemented; asynchronous audio transport and mapping allocated voices to physical hammer/string states remain unfinished.

## Bidirectional string waveguide kernel checkpoint
- Each directional delay line uses the one-way propagation time L/c; the two directions together produce the string period 2L/c. A full-period delay on each direction halves the MIDI fundamental and is explicitly disallowed.
- The runtime's non-measured baseline reflection coefficients use a register-dependent analytical T60 estimate and split its per-cycle loss between the hammer-side and bridge-side terminations; these remain uncalibrated starting estimates.
- Added a CUDA one-sample stepping kernel for 768 independent bidirectional delay-line strings.
- Each string has a separately uploaded delay length and hammer/bridge reflection coefficient; coefficients are validated and there are no generated defaults.
- The kernel exchanges traveling-wave values at the hammer and bridge boundaries and reports the bridge-end traveling-wave sum.
- This is a low-level stepping primitive, not yet a calibrated complete string model: dispersion/loss filters, nonlinear hammer contact, measured instrument parameter tables, mapping MIDI voice slots to the string state, and realtime-safe asynchronous audio transport are still required.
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


## Reciprocal coupled waveguide checkpoint
- Added `stepCoupledWaveguides`, a synchronous CUDA diagnostic step that advances all 768 string waveguides against one shared 96-mode soundboard state.
- Each string requires a measured positive characteristic transverse-wave impedance `sqrt(tension * linear_density)`, a bridge reflection coefficient, and calibrated shared-board modal data. Missing or invalid impedance is rejected; no synthetic defaults are inserted.
- The bridge boundary uses the incident traveling wave and projected global board displacement. The string reaction load is accumulated into the global modal force projection, and the updated modal displacement and velocity are projected back to every bridge.
- The kernel is a first staggered reciprocal-coupling primitive, not yet a numerically validated piano model. Its sign convention, energy behavior, timestep sensitivity, and stability still require controlled reference tests.
- The API performs synchronous host/device transfers and is diagnostic/offline only. It is not connected to JUCE `processBlock`; hammer-contact output is also not yet mapped into its excitation input.
- No named-piano calibration dataset is currently present. Do not claim calibrated piano timbre or playable audio until measured string, hammer, bridge and soundboard parameters are integrated and validated.


## Combined hammer-to-board diagnostic path
- Added `stepHammerCoupledWaveguides`: per-string compression and compression velocity feed the nonlinear viscoelastic hammer contact kernel; contact force is converted to a displacement-wave excitation using the calibrated string characteristic impedance; the coupled string kernel then loads the single global soundboard and receives its projected bridge motion.
- The force-to-wave conversion uses the ideal two-outgoing-wave endpoint relation `v = F/(2 Z)`, integrated over the diagnostic step. This is an explicit boundary approximation and still requires validation against a measured hammer/string contact experiment.
- This closes the internal diagnostic signal path only. The API still performs synchronous host/device transfers under a mutex, accepts precomputed compression states rather than MIDI hammer trajectories, and is not realtime-safe or connected to JUCE `processBlock`.
- The renderer remains silent by design until asynchronous GPU scheduling, MIDI voice/hammer kinematics, calibrated instrument datasets, and end-to-end audio validation are complete.
