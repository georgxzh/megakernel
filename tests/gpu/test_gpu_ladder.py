"""The GPU ladder as unittest cases. Opt-in:

    MK_GPU_TESTS=1 python -m unittest tests.gpu.test_gpu_ladder      # HipDevice(0)  -- UNTESTED
    MK_LADDER_DUT=emu python -m unittest tests.gpu.test_gpu_ladder   # emulator as the DUT

Without either variable every case is skipped, so ``unittest discover`` never touches a GPU.
``MK_GPU_INDEX`` picks the HIP device; ``MK_MODEL`` enables the real-model step.
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tests.gpu import ladder  # noqa: E402

GPU = os.environ.get("MK_GPU_TESTS") == "1"
EMU = os.environ.get("MK_LADDER_DUT") == "emu"


def _dut():
    if GPU:
        from megakernel.runtime.hip import HipDevice

        return HipDevice(int(os.environ.get("MK_GPU_INDEX", "0")))
    from megakernel.runtime import EmuDevice

    return EmuDevice(max_workers=6)


@unittest.skipUnless(GPU or EMU, "set MK_GPU_TESTS=1 (GPU) or MK_LADDER_DUT=emu")
class TestGpuLadder(unittest.TestCase):
    """One test per step, in ladder order (unittest sorts by name, hence the numbers)."""

    @classmethod
    def setUpClass(cls):
        cls.ctx = ladder.Ctx(dut=_dut, quick=not GPU, log=lambda s: None)

    def _run(self, name):
        (r,) = ladder.run_ladder(self.ctx, only=[name])
        if r.status == "skip":
            self.skipTest(r.details)
        self.assertEqual(r.status, "pass", r.details + "\n" + r.data.get("traceback", ""))


for _i, (_name, _fn) in enumerate(ladder.STEPS):
    setattr(TestGpuLadder, f"test_{_i}_{_name}", lambda self, n=_name: self._run(n))

if __name__ == "__main__":
    unittest.main()
