# g1 — GTX 1050 GPU Physical-Modeling Piano

Windows x64 JUCE VST3 + Standalone. Baseline GPU: NVIDIA GTX 1050 (Pascal SM 6.1).

- **Internal precision: FP32 only** for every audio and physical-model state.
- 16/24-bit conversion is output-only.
- 256-voice target polyphony.
- CUDA target sm_61; initial toolchain CUDA 12.6.x + MSVC 2022 v143.
- Lazy GPU initialization: no CUDA context/VRAM allocation at startup.
- VRAM budget: 768 MiB default, user-expandable up to 1536 MiB.
- JUCE Standalone and VST3; WASAPI for standalone I/O.

See [docs/ENGINEERING_BASELINE.md](docs/ENGINEERING_BASELINE.md).

## Windows build
```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DG1_CUDA_ARCHITECTURES=61
cmake --build build --config Release
```

JUCE 8.0.6 is pinned through CMake FetchContent. CUDA is enabled when a compatible toolkit is found.

**Status:** initial compile scaffold only. The processor is intentionally silent; physical-model synthesis and the runtime VRAM allocator are not yet implemented or validated.
