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
