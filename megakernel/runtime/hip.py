"""ctypes binding to ``libmegakernel`` (hip/src/mk_host_api.inc). **UNTESTED ON GPU.**

The library is never built or loaded in this repository's test suite; this module is written
against the C API and checked only by reading. On load it verifies, and refuses to run on any
mismatch:

* the API version;
* ``MK_ISA_HASH`` against :func:`megakernel.isa.layout_hash` (instruction format);
* every sizeof/offsetof in ``MkBuildInfo`` against the ctypes mirrors, for both the host and
  the device compilation pass (they are different compilers' views of the same structs);
* the kernel constants the scheduler plans with (page size, rows per instruction, ...);
* device facts: cooperative launch support, occupancy >= 1, wave size probe, LDS use, spills.

Library search order: ``$MEGAKERNEL_LIB``, then ``<repo>/build/libmegakernel.so`` /
``megakernel.dll``.
"""

from __future__ import annotations

import ctypes as C
import os
import sys
import warnings
from collections import deque
from typing import List, Optional

from .. import isa
from ..quant import formats as qf
from ..sched import config as sc
from .device import Device, DeviceCaps, DeviceError, Pending
from .structs import (MK_COUNTER_STRIDE, MK_MAX_STOP, MkBuildInfo, MkDeviceInfo, MkParams, check_build_info,
                      layout_report)

API_VERSION = 1
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def find_library(path: Optional[str] = None) -> str:
    cands = [path] if path else []
    if os.environ.get("MEGAKERNEL_LIB"):
        cands.append(os.environ["MEGAKERNEL_LIB"])
    names = ["megakernel.dll", "libmegakernel.dll"] if sys.platform == "win32" else ["libmegakernel.so"]
    # build/ at the repository root (Makefile, single-config CMake); multi-config CMake
    # generators (Visual Studio) put the DLL one level deeper.
    cands += [os.path.join(_ROOT, "build", sub, n) for sub in ("", "Release", "RelWithDebInfo") for n in names]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    raise FileNotFoundError("libmegakernel not found; build hip/ first (see hip/README.md) or set MEGAKERNEL_LIB. "
                            f"Looked in: {', '.join(c for c in cands if c)}")


_DLL_DIR_HANDLES: List[object] = []


def windows_dll_dirs(lib_path: str, environ=None) -> List[str]:
    """Directories the library's own DLL dependencies (amdhip64*.dll) may live in. Since
    Python 3.8, Windows does not search PATH for a DLL's dependencies, so they are added for
    this process only (os.add_dll_directory). UNTESTED on a machine with the HIP SDK."""
    env = os.environ if environ is None else environ
    dirs = [os.path.dirname(os.path.abspath(lib_path))]
    for var in ("HIP_PATH", "ROCM_PATH"):
        if env.get(var):
            dirs.append(os.path.join(env[var], "bin"))
    return [d for i, d in enumerate(dirs) if d not in dirs[:i]]


def _add_windows_dll_dirs(lib_path: str):
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    for d in windows_dll_dirs(lib_path):
        if os.path.isdir(d):
            _DLL_DIR_HANDLES.append(os.add_dll_directory(d))


def expected_constants() -> dict:
    """Build constants the Python side depends on (scheduler limits, struct layouts)."""
    e = dict(layout_report())
    e.update(isa_hash=isa.layout_hash(), page_bytes=sc.PAGE_BYTES, num_pages=sc.NUM_PAGES,
             act_bytes=sc.ACT_REGION_BYTES, max_rows=sc.MAX_INSTR_ROWS, k_cap=sc.LM_CANDIDATES_CAP,
             counter_stride=MK_COUNTER_STRIDE, max_stop=MK_MAX_STOP, attn_tk_max=sc.ATTN_TK_MAX,
             block_threads=sc.BLOCK_THREADS, qgroup=qf.QGROUP, qkt=qf.QKT, q8_rpt=qf.INT8.rows_per_tile,
             q4_rpt=qf.INT4.rows_per_tile)
    return e


class HipLibrary:
    def __init__(self, path: Optional[str] = None):
        self.path = find_library(path)
        _add_windows_dll_dirs(self.path)
        lib = C.CDLL(self.path)
        self.lib = lib
        vp, sz, i32, u32 = C.c_void_p, C.c_size_t, C.c_int, C.c_uint32
        sig = {
            "mk_api_version": ([], i32),
            "mk_last_error": ([], C.c_char_p),
            "mk_build_info_host": ([C.POINTER(MkBuildInfo)], i32),
            "mk_build_info_device": ([i32, C.POINTER(MkBuildInfo), C.POINTER(C.c_int32)], i32),
            "mk_device_info": ([i32, C.POINTER(MkDeviceInfo)], i32),
            "mk_max_workers": ([i32, C.POINTER(C.c_int)], i32),
            "mk_launch": ([C.POINTER(MkParams), u32, vp], i32),
            "mk_set_device": ([i32], i32),
            "mk_malloc": ([C.POINTER(vp), sz], i32),
            "mk_free": ([vp], i32),
            "mk_host_alloc_pinned": ([C.POINTER(vp), sz], i32),
            "mk_host_free_pinned": ([vp], i32),
            "mk_memcpy_htod": ([vp, vp, sz], i32),
            "mk_memcpy_dtoh": ([vp, vp, sz], i32),
            "mk_memcpy_dtoh_async": ([vp, vp, sz, vp], i32),
            "mk_memset": ([vp, i32, sz], i32),
            "mk_memset_async": ([vp, i32, sz, vp], i32),
            "mk_stream_create": ([C.POINTER(vp)], i32),
            "mk_stream_destroy": ([vp], i32),
            "mk_stream_synchronize": ([vp], i32),
            "mk_event_create": ([C.POINTER(vp)], i32),
            "mk_event_destroy": ([vp], i32),
            "mk_event_record": ([vp, vp], i32),
            "mk_event_synchronize": ([vp], i32),
            "mk_device_synchronize": ([], i32),
        }
        for name, (args, res) in sig.items():
            f = getattr(lib, name)
            f.argtypes, f.restype = args, res
        v = lib.mk_api_version()
        if v != API_VERSION:
            raise DeviceError(f"{self.path}: API version {v}, expected {API_VERSION}")

    def check(self, rc: int, what: str):
        if rc != 0:
            msg = self.lib.mk_last_error().decode(errors="replace")
            raise DeviceError(f"{what} failed ({rc}): {msg}")

    def verify_build(self, device: int) -> MkBuildInfo:
        exp = expected_constants()
        host = MkBuildInfo()
        self.check(self.lib.mk_build_info_host(C.byref(host)), "mk_build_info_host")
        dev = MkBuildInfo()
        probe = C.c_int32(0)
        self.check(self.lib.mk_build_info_device(device, C.byref(dev), C.byref(probe)), "mk_build_info_device")
        problems = [f"host pass: {p}" for p in check_build_info(host, exp)]
        problems += [f"device pass: {p}" for p in check_build_info(dev, exp)]
        if dev.wave_size != host.wave_size:
            problems.append(f"wave size: host pass {host.wave_size}, device pass {dev.wave_size}")
        if probe.value != dev.wave_size:
            problems.append(f"hardware runs wave{probe.value} but the kernel was built for wave{dev.wave_size}")
        if problems:
            raise DeviceError(f"{self.path} does not match this Python package:\n  " + "\n  ".join(problems))
        return dev


class _PinnedPool:
    """Small pinned host buffers + events for async token / state read-back."""

    def __init__(self, hl: HipLibrary, slots: int = 16, slot_bytes: int = 256):
        self.hl, self.slot_bytes = hl, slot_bytes
        self.base = C.c_void_p()
        hl.check(hl.lib.mk_host_alloc_pinned(C.byref(self.base), slots * slot_bytes), "pinned alloc")
        self.free_slots = deque(range(slots))
        self.events: List[C.c_void_p] = []
        for _ in range(slots):
            ev = C.c_void_p()
            hl.check(hl.lib.mk_event_create(C.byref(ev)), "event create")
            self.events.append(ev)

    def close(self):
        for ev in self.events:
            self.hl.lib.mk_event_destroy(ev)
        self.hl.lib.mk_host_free_pinned(self.base)


class _HipPending(Pending):
    def __init__(self, dev: "HipDevice", slot: int, nbytes: int):
        self.dev, self.slot, self.nbytes, self._data = dev, slot, nbytes, None

    def result(self) -> bytes:
        if self._data is None:
            pool = self.dev._pool
            self.dev.hl.check(self.dev.hl.lib.mk_event_synchronize(pool.events[self.slot]), "event sync")
            self._data = C.string_at(pool.base.value + self.slot * pool.slot_bytes, self.nbytes)
            pool.free_slots.append(self.slot)
        return self._data


class HipDevice(Device):
    """**UNTESTED ON GPU.** One HIP device, one non-blocking stream."""

    def __init__(self, device: int = 0, lib_path: Optional[str] = None):
        self.hl = HipLibrary(lib_path)
        self.index = device
        self.hl.check(self.hl.lib.mk_set_device(device), "mk_set_device")
        self.build = self.hl.verify_build(device)
        info = MkDeviceInfo()
        self.hl.check(self.hl.lib.mk_device_info(device, C.byref(info)), "mk_device_info")
        self.info = info
        problems = []
        if not info.cooperative_launch:
            problems.append("device does not support cooperative launches (DESIGN §4 O2)")
        if info.max_active_blocks_per_cu < 1:
            problems.append("occupancy of mk_megakernel is 0 (LDS or registers over budget)")
        if info.static_shared_bytes > info.shared_mem_per_block:
            problems.append(f"kernel uses {info.static_shared_bytes} B LDS, device allows {info.shared_mem_per_block}")
        if info.warp_size != self.build.wave_size:
            problems.append(f"device warpSize {info.warp_size} != kernel wave size {self.build.wave_size}")
        if problems:
            raise DeviceError("device cannot run the megakernel:\n  " + "\n  ".join(problems))
        if info.local_size_bytes:
            warnings.warn(f"mk_megakernel spills {info.local_size_bytes} B/thread to scratch (slow; DESIGN §4 O7)")
        mw = C.c_int(0)
        self.hl.check(self.hl.lib.mk_max_workers(device, C.byref(mw)), "mk_max_workers")
        self._caps = DeviceCaps(name=f"hip:{device}", arch=info.arch.decode(errors="replace"), max_workers=mw.value,
                                compute_units=info.multiprocessor_count, wave_size=self.build.wave_size,
                                wall_clock_khz=int(info.wall_clock_rate_khz))
        self.stream = C.c_void_p()
        self.hl.check(self.hl.lib.mk_stream_create(C.byref(self.stream)), "stream create")
        self._pool = _PinnedPool(self.hl)
        self._allocs: List[int] = []

    def caps(self) -> DeviceCaps:
        return self._caps

    def malloc(self, nbytes: int) -> int:
        p = C.c_void_p()
        self.hl.check(self.hl.lib.mk_malloc(C.byref(p), max(1, nbytes)), f"malloc({nbytes})")
        self._allocs.append(p.value)
        return p.value

    def free(self, ptr: int) -> None:
        self.synchronize()
        self.hl.check(self.hl.lib.mk_free(C.c_void_p(ptr)), "free")
        self._allocs.remove(ptr)

    def upload(self, ptr: int, data: bytes) -> None:
        # hipMemcpy runs on the null stream, which does not order against our non-blocking
        # stream: wait for queued launches first.
        self.synchronize()
        buf = C.create_string_buffer(bytes(data), len(data))
        self.hl.check(self.hl.lib.mk_memcpy_htod(C.c_void_p(ptr), buf, len(data)), "upload")

    def download(self, ptr: int, nbytes: int) -> bytes:
        self.synchronize()
        buf = C.create_string_buffer(nbytes)
        self.hl.check(self.hl.lib.mk_memcpy_dtoh(buf, C.c_void_p(ptr), nbytes), "download")
        return buf.raw

    def memset(self, ptr: int, value: int, nbytes: int) -> None:
        self.hl.check(self.hl.lib.mk_memset_async(C.c_void_p(ptr), value, nbytes, self.stream), "memset")

    def launch(self, params: MkParams, num_workers: int) -> None:
        self.hl.check(self.hl.lib.mk_launch(C.byref(params), num_workers, self.stream), "mk_launch")

    def download_async(self, ptr: int, nbytes: int) -> Pending:
        pool = self._pool
        if nbytes > pool.slot_bytes:
            raise ValueError("async read-back is for small values only")
        if not pool.free_slots:
            raise DeviceError("too many async read-backs in flight")
        slot = pool.free_slots.popleft()
        dst = C.c_void_p(pool.base.value + slot * pool.slot_bytes)
        self.hl.check(self.hl.lib.mk_memcpy_dtoh_async(dst, C.c_void_p(ptr), nbytes, self.stream), "async read")
        self.hl.check(self.hl.lib.mk_event_record(pool.events[slot], self.stream), "event record")
        return _HipPending(self, slot, nbytes)

    def synchronize(self) -> None:
        self.hl.check(self.hl.lib.mk_stream_synchronize(self.stream), "stream sync")

    def close(self) -> None:
        if self.stream:
            self.synchronize()
            for p in list(self._allocs):
                self.hl.lib.mk_free(C.c_void_p(p))
            self._allocs.clear()
            self._pool.close()
            self.hl.lib.mk_stream_destroy(self.stream)
            self.stream = C.c_void_p()
