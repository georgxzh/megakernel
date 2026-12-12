"""Instruction encoding tests (standard library only)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from megakernel.isa import (ARG_LAYOUT, INSTR_WORDS, NO_COUNTER, Flag, Instruction, IsaError, Op,  # noqa: E402
                            decode_queues, encode_queues, words_to_bytes)


def sample(op: Op) -> Instruction:
    args = {n: 3 + i for i, n in enumerate(ARG_LAYOUT[op]) if n != "_"}
    return Instruction(op, layer=27, flags=Flag.FIRST_K_CHUNK | Flag.RECORD_TIMING,
                       waits=((5, 12), (9, 1)), signal=77, instr_id=123456, cost_ns=999, args=args)


class TestEncoding(unittest.TestCase):
    def test_roundtrip_every_op(self):
        for op in Op:
            if op == Op.END:
                continue
            with self.subTest(op=op.name):
                ins = sample(op)
                w = ins.encode()
                self.assertEqual(len(w), INSTR_WORDS)
                self.assertTrue(all(0 <= x <= 0xFFFFFFFF for x in w))
                self.assertEqual(Instruction.decode(w), ins)

    def test_header_layout(self):
        w = sample(Op.DOWN_RESID).encode()
        self.assertEqual(w[0] & 0xFF, int(Op.DOWN_RESID))
        self.assertEqual((w[0] >> 8) & 0xFF, int(Flag.FIRST_K_CHUNK | Flag.RECORD_TIMING))
        self.assertEqual(w[0] >> 16, 27)
        self.assertEqual(w[1:6], [5, 12, 9, 1, 77])
        self.assertEqual(w[6], 123456)
        self.assertEqual(w[8:12], [3, 4, 5, 6])  # row_start, row_count, k_start, k_count

    def test_no_waits_no_signal(self):
        w = Instruction(Op.NOP).encode()
        self.assertEqual(w[1], NO_COUNTER)
        self.assertEqual(w[3], NO_COUNTER)
        self.assertEqual(w[5], NO_COUNTER)
        d = Instruction.decode(w)
        self.assertEqual(d.waits, ())
        self.assertIsNone(d.signal)

    def test_unused_arg_slots_are_zero(self):
        w = Instruction(Op.QKV_ROPE, args=dict(row_start=1, row_count=2, head=0, kind=0)).encode()
        self.assertEqual(w[12:14], [0, 0])  # the two "_" slots
        self.assertEqual(w[16:], [0] * 16)  # reserved

    def test_rejects_bad_values(self):
        with self.assertRaises(IsaError):
            Instruction(Op.NOP, layer=1 << 16).encode()
        with self.assertRaises(IsaError):
            Instruction(Op.NOP, waits=((1, 1), (2, 1), (3, 1))).encode()
        with self.assertRaises(IsaError):
            Instruction(Op.NOP, waits=((1, 0),)).encode()
        with self.assertRaises(IsaError):
            Instruction(Op.GATE_UP_SILU, args=dict(bogus=1)).encode()
        with self.assertRaises(IsaError):
            Instruction(Op.GATE_UP_SILU, args=dict(row_start=-1)).encode()
        with self.assertRaises(IsaError):
            Instruction(Op.NOP, signal=NO_COUNTER).encode()

    def test_rejects_bad_words(self):
        w = Instruction(Op.SAMPLE, args=dict(n_blocks=4)).encode()
        w[20] = 1
        with self.assertRaises(IsaError):
            Instruction.decode(w)
        w = Instruction(Op.NOP).encode()
        w[0] = 200
        with self.assertRaises(IsaError):
            Instruction.decode(w)


class TestQueues(unittest.TestCase):
    def test_roundtrip(self):
        queues = [[sample(Op.QKV_ROPE), sample(Op.ATTN_PARTIAL)], [], [sample(Op.SAMPLE)]]
        offsets, words = encode_queues(queues)
        self.assertEqual(offsets, [0, 3, 4, 6])  # each queue + END
        self.assertEqual(decode_queues(offsets, words), queues)
        self.assertEqual(len(words_to_bytes(words)), len(words) * 4)

    def test_end_not_allowed_inside(self):
        with self.assertRaises(IsaError):
            encode_queues([[Instruction(Op.END)]])

    def test_decode_requires_end(self):
        offsets, words = encode_queues([[sample(Op.NOP)]])
        words = words[:INSTR_WORDS] + Instruction(Op.NOP).encode()
        with self.assertRaises(IsaError):
            decode_queues(offsets, words)


if __name__ == "__main__":
    unittest.main()
