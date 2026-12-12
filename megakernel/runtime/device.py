"""The device interface the engine talks to (standard library only).

Two implementations:

* :class:`megakernel.runtime.hip.HipDevice`: the real GPU through ``libmegakernel`` (ctypes).
  **UNTESTED ON GPU.**
* :class:`megakernel.runtime.emulator.EmuDevice`: host memory plus a pure-Python functional
  emulator of the kernel's instruction semantics. It lets the whole host stack (weight
  packing, parameter structs, programs, counters, epochs, parity, token ring, sampling,
  error records) run and be tested without a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

from .structs import MkParams


@dataclass(frozen=True)
class DeviceCaps:
    name: str
    arch: str
    max_workers: int  # co-resident workgroups of mk_megakernel (condition O1)
    compute_units: int
    wave_size: int
    wall_clock_khz: int  # wall_clock64 rate, for the spin timeout


class Pending:
    """Result of an asynchronous device-to-host copy."""

    def result(self) -> bytes:  # pragma: no cover - interface
        raise NotImplementedError


class Ready(Pending):
    def __init__(self, data: bytes):
        self._data = data

    def result(self) -> bytes:
        return self._data


class Device:
    """All operations are ordered with respect to each other (one stream). ``upload`` /
    ``download`` are synchronous and wait for queued launches first."""

    def caps(self) -> DeviceCaps:  # pragma: no cover - interface
        raise NotImplementedError

    def malloc(self, nbytes: int) -> int:
        raise NotImplementedError

    def free(self, ptr: int) -> None:
        raise NotImplementedError

    def upload(self, ptr: int, data: bytes) -> None:
        raise NotImplementedError

    def download(self, ptr: int, nbytes: int) -> bytes:
        raise NotImplementedError

    def memset(self, ptr: int, value: int, nbytes: int) -> None:
        """Ordered after queued launches (stream-ordered)."""
        raise NotImplementedError

    def launch(self, params: MkParams, num_workers: int) -> None:
        raise NotImplementedError

    def download_async(self, ptr: int, nbytes: int) -> Pending:
        raise NotImplementedError

    def synchronize(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class DeviceError(RuntimeError):
    pass
