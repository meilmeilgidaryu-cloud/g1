# g1 — GTX 1050 GPU Physical-Modeling Piano

Windows x64 JUCE VST3 + Standalone. Baseline GPU: NVIDIA GTX 1050 (Pascal SM 6.1).

- **Internal precision: FP32 only** for every audio and physical-model state.
- 16/24-bit conversion is output-only.
- Supported sample-rate targets: 44.1 / 48 / 96 kHz (96 kHz maximum; selectable standalone controls are not yet implemented).
- 256-voice fixed target polyphony.
- CUDA target sm_61; CUDA toolkit compatible with the configured MSVC 2022 v143 runner.
- Lazy GPU initialization: no CUDA context/VRAM allocation at startup.
- VRAM budget: 768 MiB hard maximum (256 / 512 / 768 MiB selectable budgets).
- JUCE Standalone and VST3; WASAPI for standalone I/O.

See [docs/ENGINEERING_BASELINE.md](docs/ENGINEERING_BASELINE.md).

## Windows build
```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DG1_CUDA_ARCHITECTURES=61
cmake --build build --config Release
```

JUCE 8.0.6 is pinned through CMake FetchContent. CUDA is enabled when a compatible toolkit is found.

**Status:** MIDI input is now tracked by a fixed 256-slot allocator (including sustain and channel-wide note controls), with no heap allocation or mutex in the audio callback. The processor remains intentionally silent: physical hammer/string activation, measured piano calibration, realtime-safe GPU transport, and audible synthesis are not yet implemented or validated.
