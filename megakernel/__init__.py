"""megakernel: a megakernel LLM inference engine for AMD Radeon GPUs.

UNTESTED ON GPU. See STATUS.md.

This top-level package deliberately imports nothing heavy (no torch, no HIP binding), so
the pure-Python parts (specs, scheduler, simulator, parsers, sampling logic) can be imported
and tested with only the Python standard library.
"""

__version__ = "0.0.1.dev0"
