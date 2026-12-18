cmake_minimum_required(VERSION 3.28)
project(g1 VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(G1_ENABLE_CUDA "Build CUDA backend when toolkit is available" ON)
set(G1_CUDA_ARCHITECTURES "61" CACHE STRING "GTX 1050 Pascal SM 6.1")
if(MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>")
endif()
include(CheckLanguage)
if(G1_ENABLE_CUDA)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit 12.0 REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_ARCHITECTURES ${G1_CUDA_ARCHITECTURES})
  else()
    message(WARNING "CUDA compiler not found; GPU backend disabled")
  endif()
endif()
include(FetchContent)
FetchContent_Declare(juce GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 8.0.6 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(juce)
juce_add_plugin(g1
  COMPANY_NAME "g1 Research" BUNDLE_ID "org.g1research.piano"
  PLUGIN_MANUFACTURER_CODE G1Rs PLUGIN_CODE G1Pn
  PRODUCT_NAME "g1 Physical Piano" FORMATS VST3 Standalone
  IS_SYNTH TRUE NEEDS_MIDI_INPUT TRUE NEEDS_MIDI_OUTPUT FALSE IS_MIDI_EFFECT FALSE
  EDITOR_WANTS_KEYBOARD_FOCUS TRUE COPY_PLUGIN_AFTER_BUILD FALSE)
juce_generate_juce_header(g1)
target_sources(g1 PRIVATE Source/PluginProcessor.cpp Source/PluginProcessor.h Source/PianoScale.cpp Source/PianoScale.h)
target_compile_definitions(g1 PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0
  G1_INTERNAL_SAMPLE_TYPE_FLOAT32=1 G1_MAX_POLYPHONY=256
  G1_DEFAULT_VRAM_BUDGET_MB=768 G1_MAX_VRAM_BUDGET_MB=768)
target_link_libraries(g1 PRIVATE juce::juce_audio_utils juce::juce_audio_processors
  juce::juce_dsp juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
if(CMAKE_CUDA_COMPILER)
  add_library(g1_cuda_backend STATIC Source/GpuBackend.cu Source/GpuPianoState.cu)
  target_include_directories(g1_cuda_backend PUBLIC Source)
  target_link_libraries(g1_cuda_backend PUBLIC CUDA::cudart)
  set_target_properties(g1_cuda_backend PROPERTIES
    CUDA_ARCHITECTURES ${G1_CUDA_ARCHITECTURES}
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON)
  if(MSVC)
    target_compile_options(g1_cuda_backend PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4819>)
  endif()
  target_compile_definitions(g1 PRIVATE G1_HAS_CUDA=1)
  target_link_libraries(g1 PRIVATE g1_cuda_backend CUDA::cudart)
else()
  target_compile_definitions(g1 PRIVATE G1_HAS_CUDA=0)
endif()
if(MSVC)
  target_compile_options(g1 PRIVATE /fp:precise /W4 /permissive-)
endif()
message(STATUS "g1 GPU target: SM ${G1_CUDA_ARCHITECTURES}; internal precision: FP32")

include(CTest)
if(BUILD_TESTING)
  add_executable(g1_scale_tests tests/PianoScaleTests.cpp Source/PianoScale.cpp)
  target_include_directories(g1_scale_tests PRIVATE Source)
  add_test(NAME g1_scale_tests COMMAND g1_scale_tests)
endif()
