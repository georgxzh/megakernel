"""Tests of the device algorithms through their pure-Python mirrors (megakernel/kernel_ref.py).

These check the LOGIC of hip/ (selection, sampling, tile streams, the page ring protocol,
RoPE layout, split attention). They do not run or compile any GPU code. Standard library only.
"""

import math
import os
import random
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from megakernel import kernel_ref as kr  # noqa: E402
from megakernel.sched.config import attn_keys_per_tile, lm_candidates_needed  # noqa: E402


class TestPhilox(unittest.TestCase):
    # Known-answer vectors of the Random123 distribution (kat_vectors, philox4x32 10 rounds).
    KAT = [
        ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        ((0xFFFFFFFF,) * 4, (0xFFFFFFFF,) * 2, (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
        ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0),
         (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1)),
    ]

    def test_known_answers(self):
        for ctr, key, want in self.KAT:
            self.assertEqual(kr.philox4x32_10(ctr, key), want)

    def test_uniform_range_and_spread(self):
        us = [kr.uniform01(1234, s) for s in range(4000)]
        self.assertTrue(all(0.0 <= u < 1.0 for u in us))
        self.assertAlmostEqual(sum(us) / len(us), 0.5, delta=0.02)
        self.assertNotEqual(kr.uniform01(1, 0), kr.uniform01(2, 0))
        self.assertNotEqual(kr.uniform01(1, 0), kr.uniform01(1, 1))

    def test_device_constants_match(self):
        with open(os.path.join(ROOT, "hip", "include", "mk_select.h"), encoding="utf-8") as fh:
            src = fh.read()
        for c in ("0xD2511F53u", "0xCD9E8D57u", "0x9E3779B9u", "0xBB67AE85u"):
            self.assertIn(c, src)


class TestKeysAndSelect(unittest.TestCase):
    def test_float_key_order(self):
        vals = [float("-inf"), -3e38, -1.5, -1e-30, -0.0, 0.0, 1e-30, 2.0, 3e38, float("inf")]
        keys = [kr.float_key(v) for v in vals]
        self.assertEqual(keys, sorted(keys))
        self.assertLessEqual(keys[4], keys[5])
        for v in vals:
            self.assertEqual(kr.f32_bits(kr.key_float(kr.float_key(v))), kr.f32_bits(v))
        self.assertTrue(all(k != 0 for k in keys))  # key 0 is reserved for "empty"

    def test_radix_kth_matches_sort(self):
        rng = random.Random(1)
        for wave in (32, 64):
            for _ in range(30):
                n = rng.randint(1, 700)
                keys = [kr.float_key(kr.f32(rng.gauss(0, 3))) for _ in range(n)]
                if rng.random() < 0.3:  # force ties
                    keys = [keys[rng.randrange(min(n, 5))] for _ in range(n)]
                K = rng.randint(1, min(n, 64))
                thr, need = kr.radix_kth(keys, K, wave)
                srt = sorted(keys, reverse=True)
                self.assertEqual(thr, srt[K - 1])
                self.assertEqual(need, K - sum(1 for k in keys if k > thr))

    def test_select_topk_brute_force(self):
        rng = random.Random(2)
        for _ in range(40):
            n = rng.randint(1, 600)
            vals = [kr.f32(rng.gauss(0, 1)) for _ in range(n)]
            if rng.random() < 0.3:
                vals = [vals[rng.randrange(min(n, 7))] for _ in range(n)]
            keys = [kr.float_key(v) for v in vals]
            idxs = list(range(100, 100 + n))
            K = rng.randint(1, min(n, 64))
            got = kr.select_topk(keys, idxs, K)
            # brute force: ties at the threshold go by element order, result sorted by (key, idx)
            want = sorted(zip(keys, idxs), key=lambda t: (-t[0], t[1]))[:K]
            self.assertEqual(sorted(got), sorted(want))
            self.assertEqual(got, sorted(got, key=lambda t: (-t[0], t[1])))


class TestSample(unittest.TestCase):
    def _brute(self, logits, K):
        return sorted(((v, i) for i, v in enumerate(logits)), key=lambda t: (-t[0], t[1]))[:K]

    def test_exact_topk_random(self):
        rng = random.Random(3)
        for _ in range(25):
            V = rng.randint(70, 3000)
            br = rng.choice([64, 128, 512])
            kb = max(rng.choice([1, 4, 16, 64]), lm_candidates_needed(V, br))
            if math.ceil(V / br) * kb > 6144:
                continue
            logits = [kr.f32(rng.gauss(0, 2)) for _ in range(V)]
            tr = kr.sample_topk(logits, br, kb)
            self.assertEqual(tr.top, self._brute(logits, 64))

    def test_saturated_block_is_rescanned(self):
        V, br, kb = 32768, 128, 4  # 256 blocks x 4 candidates
        rng = random.Random(4)
        logits = [kr.f32(rng.uniform(-1, 0)) for _ in range(V)]
        for r in range(100):  # one block holds the 100 largest logits
            logits[3 * br + r] = kr.f32(10.0 + r * 0.01)
        tr = kr.sample_topk(logits, br, kb)
        self.assertIn(3, tr.saturated)
        self.assertLess(len(tr.saturated), 64 // kb)
        self.assertEqual(tr.top, self._brute(logits, 64))
        self.assertTrue(all(i // br == 3 for _, i in tr.top))

    def test_too_few_candidates_rejected(self):
        logits = [kr.f32(0.01 * i) for i in range(200)]
        with self.assertRaises(ValueError):
            kr.sample_topk(logits, 64, 16)  # 3*16 + 8 = 56 < 64
        self.assertEqual(lm_candidates_needed(200, 64), 19)
        self.assertEqual(len(kr.sample_topk(logits, 64, 19).top), 64)

    def test_saturation_bound(self):
        rng = random.Random(5)
        for kb in (1, 2, 8, 16):
            V, br = 4096, 64
            logits = [kr.f32(rng.gauss(0, 1)) for _ in range(V)]
            tr = kr.sample_topk(logits, br, kb)
            self.assertLessEqual(len(tr.saturated), (64 - 1) // kb)
            self.assertEqual(tr.top, self._brute(logits, 64))

    def test_tiny_vocab_padding(self):
        logits = [kr.f32(x) for x in (0.5, -1.0, 2.0, 2.0, 0.1)]
        tr = kr.sample_topk(logits, block_rows=2, kb=16)
        self.assertEqual(len(tr.top), 5)
        self.assertEqual(tr.top, self._brute(logits, 5))

    def test_greedy_is_argmax_first_index(self):
        logits = [kr.f32(x) for x in (1.0, 3.0, 3.0, 2.0)]
        top = kr.sample_topk(logits, 2, 2).top
        self.assertEqual(kr.sample_from_sorted(top, 0.0, 0, 1.0, 0.7), 1)
        self.assertEqual(kr.sample_from_sorted(top, 0.8, 0, 1.0, 0.7, greedy=True), 1)

    def test_distribution_matches_hf_warpers(self):
        """temperature -> top-k -> top-p, as HF's logits warpers (distinct logits, k <= 64)."""
        rng = random.Random(6)
        for _ in range(30):
            V = 200
            logits = [kr.f32(rng.gauss(0, 2)) for _ in range(V)]
            T = rng.choice([0.3, 0.7, 1.0, 1.5])
            k = rng.choice([0, 1, 5, 40, 64])
            p = rng.choice([1.0, 0.95, 0.8, 0.5, 0.05])
            top = kr.sample_topk(logits, 64, lm_candidates_needed(V, 64)).top
            got = kr.kept_distribution(top, T, k, p)
            want = self._hf(logits, T, k if k else 64, p)
            self.assertEqual(set(got), set(want))
            for i in got:
                self.assertAlmostEqual(got[i], want[i], places=9)

    @staticmethod
    def _hf(logits, T, k, p):
        z = [v / T for v in logits]
        kth = sorted(z, reverse=True)[k - 1]
        z = [v if v >= kth else float("-inf") for v in z]  # TopKLogitsWarper
        m = max(z)
        e = [math.exp(v - m) if v != float("-inf") else 0.0 for v in z]
        Z = sum(e)
        probs = [x / Z for x in e]
        if p < 1.0:  # TopPLogitsWarper: sort ascending, drop cumulative <= 1 - p, keep >= 1
            order = sorted(range(len(z)), key=lambda i: z[i])
            cum = 0.0
            keep = set()
            for pos, i in enumerate(order):
                cum += probs[i]
                if cum > 1 - p or pos == len(order) - 1:
                    keep.add(i)
            z = [v if i in keep else float("-inf") for i, v in enumerate(z)]
        m = max(z)
        e = {i: math.exp(v - m) for i, v in enumerate(z) if v != float("-inf")}
        Z = sum(e.values())
        return {i: x / Z for i, x in e.items()}

    def test_inverse_cdf_draw(self):
        top = [(3.0, 7), (2.0, 4), (1.0, 9)]
        dist = kr.kept_distribution(top, 1.0, 0, 1.0)
        c0 = dist[7]
        self.assertEqual(kr.sample_from_sorted(top, 1.0, 0, 1.0, c0 * 0.999), 7)
        self.assertEqual(kr.sample_from_sorted(top, 1.0, 0, 1.0, c0 * 1.001), 4)
        self.assertEqual(kr.sample_from_sorted(top, 1.0, 0, 1.0, 0.999999), 9)


class TestTileStreams(unittest.TestCase):
    def _check_job(self, job: kr.MvJob):
        stream = [kr.mv_tile(job, t) for t in range(job.n_tiles)]
        self.assertEqual(stream, kr.mv_consume_order(job))
        cover = {}
        for seg, r0, nr, kb, kl in stream:
            self.assertGreater(nr, 0)
            self.assertGreater(kl, 0)
            self.assertLessEqual(nr, job.geom.rpt)
            self.assertLessEqual(kl, job.geom.kt)
            self.assertEqual(kb % 8, 0)
            for r in range(r0, r0 + nr):
                for k in (kb, kb + kl - 1):
                    cover[(seg, r, k)] = cover.get((seg, r, k), 0) + 1
        for seg, (row0, nrows) in enumerate(job.segs):
            for r in range(row0, row0 + nrows):
                # every row sees the first and last element of every k tile exactly once
                self.assertEqual(cover[(seg, r, job.k0)], 1)
                self.assertEqual(cover[(seg, r, job.k0 + job.kn - 1)], 1)
        total = sum(nr * kl for _, _, nr, _, kl in stream)
        self.assertEqual(total, sum(n for _, n in job.segs) * job.kn)

    def test_matvec_streams(self):
        rng = random.Random(7)
        for wave in (32, 64):
            g = kr.KernelGeom(wave=wave)
            for _ in range(60):
                segs = [(rng.randrange(0, 4096, 8), rng.randint(1, 512))]
                if rng.random() < 0.4:
                    segs.append((segs[0][0], segs[0][1]))  # gate + up
                kn = 8 * rng.randint(1, 2500)  # up to 20000: several activation pieces
                self._check_job(kr.MvJob(segs, 8 * rng.randint(0, 100), kn, g))

    def test_geometry(self):
        g32, g64 = kr.KernelGeom(32), kr.KernelGeom(64)
        self.assertEqual((g32.kt, g32.rpt, g32.act_piece), (256, 16, 6144))
        self.assertEqual((g64.kt, g64.rpt, g64.act_piece), (512, 8, 6144))

    def test_attention_splits_cover_keys(self):
        for d in (64, 128):
            tk = attn_keys_per_tile(d)
            for pos in (0, 1, 5, 63, 64, 100, 4095, 8191):
                for S in (1, 2, 3, 7, 48, 64):
                    keys, cur = [], 0
                    for s in range(S):
                        j = kr.attn_job(pos, s, S, d)
                        self.assertEqual(j.tk, tk)
                        for t in range(j.n_tiles):
                            kind, k0, nk = kr.attn_tile(j, t)
                            self.assertEqual(kind, "V" if t % 2 else "K")
                            self.assertTrue(0 < nk <= tk)
                            if kind == "K":
                                keys += range(k0, k0 + nk)
                        cur += j.has_cur
                        self.assertTrue(all(k < pos for k in keys))
                    self.assertEqual(cur, 1)
                    self.assertEqual(sorted(keys), list(range(pos)))


class TestPageRing(unittest.TestCase):
    def test_protocol_random_programs(self):
        rng = random.Random(8)
        for P in (3, 4, 6, 8):
            for R in range(1, P - 1):
                for _ in range(40):
                    n = [rng.choice([0, 0, 1, 2, 3, 7, 20]) for _ in range(rng.randint(1, 12))]
                    waits = [rng.choice([-1, 0, 0, 1, 3, 10]) for _ in n]
                    m = kr.RingModel(n, P, R)
                    m.run(waits)
                    self.assertEqual(m.cons, sum(n))
                    self.assertEqual(m.issued, sum(n))

    def test_lookahead_fills_during_wait(self):
        m = kr.RingModel([4, 9], num_pages=6, reg_stages=2)
        m.exec_ins = 0
        m.wait(0)
        for t in range(4):
            m.step((0, t))
        m.exec_ins = 1
        before = m.issued - m.cons  # tiles of instruction 1 already loaded during instruction 0
        self.assertGreater(before, 0)
        m.wait(5)
        self.assertEqual(m.issued - m.cons, 5)  # P - 1 tiles ahead; the 6th slot is the slack page
        for t in range(9):
            m.step((1, t))

    def test_violation_is_detected(self):
        # one tile too far: overwrites a tile that was never consumed (caught in the wait phase)
        m = kr.RingModel([10], num_pages=4, reg_stages=2)
        m.room = lambda: m.issued <= m.cons + 4 and m.iss_tile < m.n[m.iss_ins]
        with self.assertRaises(kr.RingViolation):
            m.run([10])
        # no slack page + eager commits in steps: overwrites the tile a slow wave may still read
        m = kr.RingModel([0, 1, 7, 2, 3], num_pages=4, reg_stages=2, eager_step_commit=True)
        m.room = lambda: m.issued + 1 <= m.cons + 4 and m.iss_tile < m.n[m.iss_ins]
        with self.assertRaises(kr.RingViolation):
            m.run([0, 1, 0, 1, -1])
        # (with the device's lazy step commits the slack page is not strictly needed; it is kept
        # so that eager commits, a likely tuning change, stay safe)

    def test_slack_page_makes_eager_commits_safe(self):
        rng = random.Random(11)
        for _ in range(100):
            n = [rng.choice([0, 1, 2, 5, 13]) for _ in range(rng.randint(1, 10))]
            m = kr.RingModel(n, 6, 2, eager_step_commit=True)
            m.run([rng.choice([-1, 0, 2, 8]) for _ in n])
            self.assertEqual(m.cons, sum(n))

    def test_device_rule_text(self):
        with open(os.path.join(ROOT, "hip", "include", "mk_stream.h"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("r.issued + 2u <= r.cons + MK_NUM_PAGES", src)


class TestRope(unittest.TestCase):
    def test_pair_interleaved_blocks_equal_hf(self):
        rng = random.Random(9)
        for d in (8, 64, 128):
            inv = [1.0 / (10000 ** (2 * i / d)) for i in range(d // 2)]
            perm = kr.pair_interleave_perm(d)
            self.assertEqual(sorted(perm), list(range(d)))
            x = [rng.gauss(0, 1) for _ in range(d)]
            pos = rng.randint(0, 8000)
            want = kr.rope_hf(x, pos, inv)
            y = [x[perm[r]] for r in range(d)]  # projection rows come out in permuted order
            for rb in [b for b in range(2, d + 1, 2) if d % b == 0]:
                dst = [None] * d
                for off in range(0, d, rb):
                    kr.rope_kernel_block(y[off:off + rb], off, d, pos, inv, dst)
                for a, b in zip(dst, want):
                    self.assertAlmostEqual(a, b, places=9)

    def test_qk_norm_weight_index_matches_perm(self):
        # mk_op_qkv_rope: orig = (i odd) ? (off+i)/2 + d/2 : (off+i)/2 with off = 0
        for d in (8, 64, 128):
            perm = kr.pair_interleave_perm(d)
            for i in range(d):
                orig = (i // 2 + d // 2) if (i & 1) else i // 2
                self.assertEqual(orig, perm[i])


class TestSplitAttention(unittest.TestCase):
    def test_split_merge_equals_softmax_attention(self):
        rng = random.Random(10)
        for d, gs in ((8, 3), (16, 2)):
            for pos in (0, 1, 9, 40):
                n = pos + 1
                q = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(gs)]
                K = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
                V = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
                scale = 1 / math.sqrt(d)
                want = []
                for h in range(gs):
                    sc = [scale * sum(q[h][j] * K[k][j] for j in range(d)) for k in range(n)]
                    m = max(sc)
                    e = [math.exp(s - m) for s in sc]
                    Z = sum(e)
                    want.append([sum(e[k] * V[k][j] for k in range(n)) / Z for j in range(d)])
                for S in (1, 2, 5):
                    parts = [kr.attn_partial(q, K, V, pos, s, S, scale) for s in range(S)]
                    got = kr.attn_reduce(parts)
                    for h in range(gs):
                        for j in range(d):
                            self.assertAlmostEqual(got[h][j], want[h][j], places=9)


class TestHeaderConsistency(unittest.TestCase):
    def test_python_and_hip_constants(self):
        from megakernel.sched import config as cfg
        with open(os.path.join(ROOT, "hip", "include", "mk_isa.h"), encoding="utf-8") as fh:
            defs = dict(re.findall(r"#define (MK_SCHED_\w+) (\d+)", fh.read()))
        self.assertEqual(int(defs["MK_SCHED_PAGE_BYTES"]), kr.KernelGeom().page_bytes)
        self.assertEqual(int(defs["MK_SCHED_NUM_PAGES"]), cfg.NUM_PAGES)
        self.assertEqual(int(defs["MK_SCHED_SAMPLE_POOL_CAP"]), 6144)


if __name__ == "__main__":
    unittest.main()
