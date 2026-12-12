"""Host runtime: weight packing, programs, parameter structs, devices and the engine.

Standard library only. ``HipDevice`` (megakernel.runtime.hip) is the GPU path and is
UNTESTED ON GPU; ``EmuDevice`` (megakernel.runtime.emulator) runs the same host code against a
functional emulator of the kernel.
"""

from .device import Device, DeviceCaps, DeviceError
from .emulator import EmuDevice
from .engine import Engine, EngineConfig, MegakernelError, SamplingParams, open_engine
from .program import ProgramImage, build_programs
from .weights import WeightPlan, qkv_row_order

__all__ = [
    "Device", "DeviceCaps", "DeviceError", "EmuDevice", "Engine", "EngineConfig", "MegakernelError",
    "SamplingParams", "open_engine", "ProgramImage", "build_programs", "WeightPlan", "qkv_row_order",
]
