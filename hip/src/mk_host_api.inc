// megakernel: C API for the Python binding (ctypes). UNTESTED ON GPU.
//
// Included at the end of megakernel.hip so the whole library is one translation unit (no
// relocatable device code needed). All functions return 0 on success, a positive hipError_t
// value on a HIP failure, or a negative MK_E* code. mk_last_error() describes the last failure.
//
// Memory management is included so the runtime can work through ctypes alone; when PyTorch
// (ROCm) is present the binding may allocate buffers with torch instead (Phase 5).

#include <stdio.h>
#include <string.h>

#define MK_E_TOO_MANY_WORKERS (-1)  // O1: num_workers > occupancy x CU count
#define MK_E_NO_COOPERATIVE (-2)    // device cannot do cooperative launches
#define MK_E_BAD_ARG (-3)

static char g_mk_err[512] = "";

static int mk_fail(hipError_t e, const char* what) {
  snprintf(g_mk_err, sizeof(g_mk_err), "%s: %s (%d)", what, hipGetErrorString(e), (int)e);
  return (int)e;
}
#define MK_HIP(call)                                  \
  do {                                                \
    hipError_t _e = (call);                           \
    if (_e != hipSuccess) return mk_fail(_e, #call);  \
  } while (0)

// Exported symbols. Linux: default visibility. Windows: a DLL exports nothing unless asked,
// and ctypes would find none of the functions below.
#if defined(_WIN32)
#define MK_EXPORT __declspec(dllexport)
#else
#define MK_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

MK_EXPORT int mk_api_version(void) { return 1; }

MK_EXPORT const char* mk_last_error(void) { return g_mk_err; }

// Compile-time constants as seen by the HOST compilation pass.
MK_EXPORT int mk_build_info_host(MkBuildInfo* out) {
  if (!out) return MK_E_BAD_ARG;
  mk_fill_build_info(out);
  return 0;
}

// The same constants as seen by the DEVICE pass, plus the wave size the hardware runs.
MK_EXPORT int mk_build_info_device(int device, MkBuildInfo* out, int32_t* wave_probe) {
  if (!out || !wave_probe) return MK_E_BAD_ARG;
  MK_HIP(hipSetDevice(device));
  MkBuildInfo* d_info = nullptr;
  int32_t* d_probe = nullptr;
  MK_HIP(hipMalloc(&d_info, sizeof(MkBuildInfo)));
  MK_HIP(hipMalloc(&d_probe, sizeof(int32_t)));
  hipLaunchKernelGGL(mk_query, dim3(1), dim3(MK_BLOCK_THREADS), 0, 0, d_info, d_probe);
  MK_HIP(hipGetLastError());
  MK_HIP(hipDeviceSynchronize());
  MK_HIP(hipMemcpy(out, d_info, sizeof(MkBuildInfo), hipMemcpyDeviceToHost));
  MK_HIP(hipMemcpy(wave_probe, d_probe, sizeof(int32_t), hipMemcpyDeviceToHost));
  MK_HIP(hipFree(d_info));
  MK_HIP(hipFree(d_probe));
  return 0;
}

// Everything the host needs to check the occupancy conditions O1-O8 (DESIGN §4, §15).
MK_EXPORT int mk_device_info(int device, MkDeviceInfo* out) {
  if (!out) return MK_E_BAD_ARG;
  memset(out, 0, sizeof(*out));
  MK_HIP(hipSetDevice(device));
  hipDeviceProp_t prop;
  MK_HIP(hipGetDeviceProperties(&prop, device));
  strncpy(out->arch, prop.gcnArchName, sizeof(out->arch) - 1);
  out->warp_size = prop.warpSize;
  out->multiprocessor_count = prop.multiProcessorCount;  // verify: CUs or WGPs on RDNA in CU mode
  out->shared_mem_per_block = (int64_t)prop.sharedMemPerBlock;
  out->max_threads_per_block = prop.maxThreadsPerBlock;
  int v = 0;
  MK_HIP(hipDeviceGetAttribute(&v, hipDeviceAttributeCooperativeLaunch, device));
  out->cooperative_launch = v;
  MK_HIP(hipDeviceGetAttribute(&v, hipDeviceAttributeWallClockRate, device));  // kHz
  out->wall_clock_rate_khz = v;
  int blocks = 0;
  MK_HIP(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, mk_megakernel, MK_BLOCK_THREADS, 0));
  out->max_active_blocks_per_cu = blocks;
  hipFuncAttributes fa;
  MK_HIP(hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(mk_megakernel)));
  out->num_regs = fa.numRegs;
  out->local_size_bytes = (int64_t)fa.localSizeBytes;     // > 0 means register spills (O7)
  out->static_shared_bytes = (int64_t)fa.sharedSizeBytes;  // must be <= sharedMemPerBlock (O3)
  int32_t probe = 0;
  MkBuildInfo bi;
  const int rc = mk_build_info_device(device, &bi, &probe);
  if (rc != 0) return rc;
  out->device_wave_size_probe = probe;
  return 0;
}

// Largest grid that can be co-resident (condition O1).
MK_EXPORT int mk_max_workers(int device, int* out) {
  if (!out) return MK_E_BAD_ARG;
  MK_HIP(hipSetDevice(device));
  hipDeviceProp_t prop;
  MK_HIP(hipGetDeviceProperties(&prop, device));
  int blocks = 0;
  MK_HIP(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, mk_megakernel, MK_BLOCK_THREADS, 0));
  *out = blocks * prop.multiProcessorCount;
  return 0;
}

// Enqueue one token. `params` is copied into the kernel arguments, so the caller may reuse
// the struct for the next launch right away. `stream` is a hipStream_t (NULL = default).
MK_EXPORT int mk_launch(const MkParams* params, uint32_t num_workers, void* stream) {
  if (!params || num_workers == 0u || params->num_workers != num_workers) {
    snprintf(g_mk_err, sizeof(g_mk_err), "mk_launch: bad arguments");
    return MK_E_BAD_ARG;
  }
  int device = 0;
  MK_HIP(hipGetDevice(&device));
  int coop = 0;
  MK_HIP(hipDeviceGetAttribute(&coop, hipDeviceAttributeCooperativeLaunch, device));
  if (!coop) {
    snprintf(g_mk_err, sizeof(g_mk_err), "device %d does not support cooperative launches", device);
    return MK_E_NO_COOPERATIVE;
  }
  int max_workers = 0;
  const int rc = mk_max_workers(device, &max_workers);
  if (rc != 0) return rc;
  if ((int)num_workers > max_workers) {  // O1: never launch a grid that cannot be co-resident
    snprintf(g_mk_err, sizeof(g_mk_err), "num_workers=%u exceeds co-resident capacity %d", num_workers,
             max_workers);
    return MK_E_TOO_MANY_WORKERS;
  }
  MkParams local = *params;
  void* args[] = {&local};
  // O2: cooperative launch fails with hipErrorCooperativeLaunchTooLarge instead of running a
  // grid whose workgroups are not all resident.
  MK_HIP(hipLaunchCooperativeKernel(reinterpret_cast<const void*>(mk_megakernel), dim3(num_workers),
                                    dim3(MK_BLOCK_THREADS), args, 0, (hipStream_t)stream));
  return 0;
}

// ---- thin memory / stream helpers ----
MK_EXPORT int mk_set_device(int device) { MK_HIP(hipSetDevice(device)); return 0; }
MK_EXPORT int mk_malloc(void** ptr, size_t bytes) { MK_HIP(hipMalloc(ptr, bytes)); return 0; }
MK_EXPORT int mk_free(void* ptr) { MK_HIP(hipFree(ptr)); return 0; }
MK_EXPORT int mk_host_alloc_pinned(void** ptr, size_t bytes) { MK_HIP(hipHostMalloc(ptr, bytes, hipHostMallocDefault)); return 0; }
MK_EXPORT int mk_host_free_pinned(void* ptr) { MK_HIP(hipHostFree(ptr)); return 0; }
MK_EXPORT int mk_memcpy_htod(void* dst, const void* src, size_t bytes) { MK_HIP(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice)); return 0; }
MK_EXPORT int mk_memcpy_dtoh(void* dst, const void* src, size_t bytes) { MK_HIP(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost)); return 0; }
MK_EXPORT int mk_memcpy_dtoh_async(void* dst, const void* src, size_t bytes, void* stream) {
  MK_HIP(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, (hipStream_t)stream));
  return 0;
}
MK_EXPORT int mk_memset(void* dst, int value, size_t bytes) { MK_HIP(hipMemset(dst, value, bytes)); return 0; }
MK_EXPORT int mk_memset_async(void* dst, int value, size_t bytes, void* stream) {
  MK_HIP(hipMemsetAsync(dst, value, bytes, (hipStream_t)stream));
  return 0;
}
MK_EXPORT int mk_stream_create(void** stream) { MK_HIP(hipStreamCreateWithFlags((hipStream_t*)stream, hipStreamNonBlocking)); return 0; }
MK_EXPORT int mk_stream_destroy(void* stream) { MK_HIP(hipStreamDestroy((hipStream_t)stream)); return 0; }
MK_EXPORT int mk_stream_synchronize(void* stream) { MK_HIP(hipStreamSynchronize((hipStream_t)stream)); return 0; }
MK_EXPORT int mk_event_create(void** ev) { MK_HIP(hipEventCreateWithFlags((hipEvent_t*)ev, hipEventDisableTiming)); return 0; }
MK_EXPORT int mk_event_destroy(void* ev) { MK_HIP(hipEventDestroy((hipEvent_t)ev)); return 0; }
MK_EXPORT int mk_event_record(void* ev, void* stream) { MK_HIP(hipEventRecord((hipEvent_t)ev, (hipStream_t)stream)); return 0; }
MK_EXPORT int mk_event_synchronize(void* ev) { MK_HIP(hipEventSynchronize((hipEvent_t)ev)); return 0; }
MK_EXPORT int mk_device_synchronize(void) { MK_HIP(hipDeviceSynchronize()); return 0; }

}  // extern "C"
