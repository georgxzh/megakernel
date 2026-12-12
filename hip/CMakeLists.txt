# megakernel HIP library. UNTESTED: this file has never been run (code-only phase).
#
#   cmake -S hip -B build -DCMAKE_HIP_ARCHITECTURES="gfx1100;gfx1201"
#   cmake --build build -j
#
# Produces build/libmegakernel.so, loaded by megakernel/runtime (ctypes). Requires ROCm with
# CMake HIP language support (CMake >= 3.21, ROCm >= 6.x; see docs/SETUP_LATER.md).
cmake_minimum_required(VERSION 3.21)
project(megakernel LANGUAGES CXX HIP)

if(NOT CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES "gfx1100;gfx1201")  # RX 7900 (RDNA3), RX 9070 (RDNA4)
endif()

option(MK_WAVE64 "Compile for wave64 instead of wave32" OFF)
option(MK_DEBUG "Extra device-side checks (tile-stream consistency)" OFF)
option(MK_NO_FDOT2 "Do not use v_dot2_f32_f16" OFF)
set(MK_LDS_BYTES 65536 CACHE STRING "LDS bytes per workgroup")

add_library(megakernel SHARED src/megakernel.hip)
set_source_files_properties(src/megakernel.hip PROPERTIES LANGUAGE HIP)
target_include_directories(megakernel PRIVATE include)
set_target_properties(megakernel PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)

target_compile_options(megakernel PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3>
  # O5: pin each workgroup to one CU (not spread over a WGP); see DESIGN §4
  $<$<COMPILE_LANGUAGE:HIP>:-mcumode>
  # hardware global_atomic_add_f32 for the split-K residual adds (verify in the ISA)
  $<$<COMPILE_LANGUAGE:HIP>:-munsafe-fp-atomics>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
)
target_compile_definitions(megakernel PRIVATE MK_LDS_BYTES=${MK_LDS_BYTES})

if(MK_WAVE64)
  target_compile_options(megakernel PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-mwavefrontsize64>)
  target_compile_definitions(megakernel PRIVATE MK_WAVE_SIZE=64)
else()
  target_compile_options(megakernel PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-mno-wavefrontsize64>)
  target_compile_definitions(megakernel PRIVATE MK_WAVE_SIZE=32)
endif()
if(MK_DEBUG)
  target_compile_definitions(megakernel PRIVATE MK_DEBUG=1)
endif()
if(MK_NO_FDOT2)
  target_compile_definitions(megakernel PRIVATE MK_NO_FDOT2=1)
endif()
