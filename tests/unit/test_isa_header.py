"""The generated HIP ISA header must match megakernel/isa.py (standard library only)."""

import contextlib
import io
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import gen_isa_header  # noqa: E402
from megakernel import isa  # noqa: E402


class TestIsaHeader(unittest.TestCase):
    def test_header_is_up_to_date(self):
        with contextlib.redirect_stdout(io.StringIO()):
            rc = gen_isa_header.main(["--check"])
        self.assertEqual(rc, 0, "hip/include/mk_isa.h is stale: run python tools/gen_isa_header.py")

    def test_header_values(self):
        text = gen_isa_header.render()
        defs = dict(re.findall(r"#define (\w+) (\S+)", text))
        for o in isa.Op:
            self.assertEqual(int(defs[f"MK_OP_{o.name}"]), int(o))
        self.assertEqual(int(defs["MK_QKV_ROPE_ZERO_COUNT"]), isa.ARG_WORD0 + 7)
        self.assertEqual(int(defs["MK_DOWN_RESID_K_COUNT"]), isa.ARG_WORD0 + 3)
        self.assertEqual(int(defs["MK_W_SIGNAL"]), isa.W_SIGNAL)

    def test_hash_changes_with_layout(self):
        h0 = gen_isa_header.layout_hash()
        saved = isa.ARG_LAYOUT[isa.Op.SAMPLE]
        try:
            isa.ARG_LAYOUT[isa.Op.SAMPLE] = ("n_blocks", "extra")
            self.assertNotEqual(gen_isa_header.layout_hash(), h0)
        finally:
            isa.ARG_LAYOUT[isa.Op.SAMPLE] = saved


if __name__ == "__main__":
    unittest.main()
