// megakernel: block-wide top-K selection and Philox4x32-10. UNTESTED ON GPU.
//
// Used by LM_HEAD (block-local top-K_b of <= 512 logits) and SAMPLE (global top-K_cap of the
// merged candidates, DESIGN §13). Keys are order-preserving uint32 images of fp32 values
// (mk_float_key); key 0 is reserved for "no candidate".
//
// Selection is deterministic: the selected SET is all keys > T plus the first (in element
// order) keys == T needed to make exactly K, and the result is sorted by (key desc, index
// asc). megakernel/kernel_ref.py mirrors every function here in pure Python and
// tests/unit/test_kernel_logic.py checks them against brute force.
#pragma once

#include "mk_util.h"

// ---- block-wide exclusive rank of a per-thread flag ---------------------------------------
// Returns the number of flagged threads before this one (thread order); `total` = all
// flagged threads. Must be called by all threads. Two barriers.
MK_DEV uint32_t mk_block_rank(MkLds& s, bool flag, uint32_t& total) {
  const unsigned long long bal = __ballot(flag);
  const uint32_t lane = mk_lane(), wave = mk_wave();
  const unsigned long long below = lane == 0 ? 0ull : (bal & ((~0ull) >> (64u - lane)));
  const uint32_t in_wave = (uint32_t)__popcll(below);
  uint32_t* red = reinterpret_cast<uint32_t*>(s.misc.red);
  __syncthreads();  // previous users of misc.red are done
  if (lane == 0) red[wave] = (uint32_t)__popcll(bal);
  __syncthreads();
  uint32_t off = 0, tot = 0;
#pragma unroll
  for (uint32_t w = 0; w < MK_NUM_WAVES; ++w) {
    const uint32_t c = red[w];
    off += w < wave ? c : 0u;
    tot += c;
  }
  total = tot;
  return off + in_wave;
}

// ---- K-th largest key by 4 passes of 8-bit radix select -----------------------------------
// get(i) returns the key of element i < n. Requires 1 <= K <= n. Returns the threshold key T
// (the K-th largest) and sets need_eq = how many elements equal to T belong to the top K.
template <class Get>
MK_DEV uint32_t mk_radix_kth(MkLds& s, uint32_t n, uint32_t K, Get&& get, uint32_t& need_eq) {
  uint32_t prefix = 0, mask = 0, k = K;
  constexpr uint32_t BPL = MK_HIST_WORDS / MK_WAVE_SIZE;  // bins per lane
  for (int pass = 0; pass < 4; ++pass) {
    const uint32_t shift = 24u - 8u * uint32_t(pass);
    for (uint32_t b = threadIdx.x; b < MK_HIST_WORDS; b += MK_BLOCK_THREADS) s.hist[b] = 0u;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < n; i += MK_BLOCK_THREADS) {
      const uint32_t key = get(i);
      if ((key & mask) == prefix) atomicAdd(&s.hist[(key >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (mk_wave() == 0) {
      // lane L owns bins 255 - (L*BPL + q), q = 0..BPL-1 (descending digit order)
      const uint32_t lane = mk_lane();
      uint32_t local = 0;
#pragma unroll
      for (uint32_t q = 0; q < BPL; ++q) local += s.hist[255u - (lane * BPL + q)];
      uint32_t cum = mk_wave_incl_scan_u32(local) - local;  // elements in higher bins
#pragma unroll
      for (uint32_t q = 0; q < BPL; ++q) {
        const uint32_t bin = 255u - (lane * BPL + q);
        const uint32_t c = s.hist[bin];
        if (cum < k && cum + c >= k) {  // exactly one (lane, q) satisfies this
          s.misc.sel[0] = bin;
          s.misc.sel[1] = k - cum;
        }
        cum += c;
      }
    }
    __syncthreads();
    const uint32_t digit = s.misc.sel[0];
    k = s.misc.sel[1];
    prefix |= digit << shift;
    mask |= 255u << shift;
  }
  need_eq = k;
  return prefix;
}

// ---- select the top K and sort them --------------------------------------------------------
// Writes the top K (K <= MK_K_CAP) as (key, index) sorted by key desc, index asc, through
// put(rank, key, index). get_key(i), get_idx(i) describe element i < n.
template <class GetKey, class GetIdx, class Put>
MK_DEV void mk_select_topk(MkLds& s, uint32_t n, uint32_t K, GetKey&& get_key, GetIdx&& get_idx, Put&& put) {
  uint32_t need_eq = 0;
  const uint32_t thr = mk_radix_kth(s, n, K, get_key, need_eq);
  const uint32_t n_gt = K - need_eq;
  // temp arrays in hist (free after the radix passes): keys [0, K), indices [K_CAP, K_CAP+K)
  uint32_t* tkey = s.hist;
  int32_t* tidx = reinterpret_cast<int32_t*>(s.hist + MK_K_CAP);
  if (threadIdx.x == 0) s.misc.sel[2] = 0u;
  __syncthreads();
  // all keys > T (at most K-1 of them): any slot order, the sort below fixes the order
  for (uint32_t i = threadIdx.x; i < n; i += MK_BLOCK_THREADS) {
    const uint32_t key = get_key(i);
    if (key > thr) {
      const uint32_t slot = atomicAdd(&s.misc.sel[2], 1u);
      tkey[slot] = key;
      tidx[slot] = get_idx(i);
    }
  }
  // the first need_eq keys == T, in element order (ordered compaction, chunk by chunk)
  uint32_t taken = 0;
  for (uint32_t c0 = 0; c0 < n && taken < need_eq; c0 += MK_BLOCK_THREADS) {
    const uint32_t i = c0 + threadIdx.x;
    const bool eq = i < n && get_key(i) == thr;
    uint32_t tot = 0;
    const uint32_t rk = mk_block_rank(s, eq, tot);
    if (eq && taken + rk < need_eq) {
      tkey[n_gt + taken + rk] = thr;
      tidx[n_gt + taken + rk] = get_idx(i);
    }
    taken += tot;  // uniform
  }
  __syncthreads();
  // rank-count sort: (key desc, index asc); indices are unique, so ranks are a permutation
  if (threadIdx.x < K) {
    const uint32_t key = tkey[threadIdx.x];
    const int32_t idx = tidx[threadIdx.x];
    uint32_t rank = 0;
    for (uint32_t u = 0; u < K; ++u) {
      const uint32_t ku = tkey[u];
      rank += (ku > key || (ku == key && tidx[u] < idx)) ? 1u : 0u;
    }
    put(rank, key, idx);
  }
  __syncthreads();
}

// ---- Philox4x32-10 (Salmon et al., SC'11), counter-based RNG ----------------------------
struct MkU4 {
  uint32_t x, y, z, w;
};

MK_DEV MkU4 mk_philox4x32_10(MkU4 ctr, uint32_t k0, uint32_t k1) {
  const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = __umulhi(M0, ctr.x), lo0 = M0 * ctr.x;
    const uint32_t hi1 = __umulhi(M1, ctr.z), lo1 = M1 * ctr.z;
    ctr = MkU4{hi1 ^ ctr.y ^ k0, lo1, hi0 ^ ctr.w ^ k1, lo0};
    k0 += W0;
    k1 += W1;
  }
  return ctr;
}

// Uniform in [0, 1) for decode step `step` of a generation seeded with `seed`.
MK_DEV float mk_uniform01(uint64_t seed, uint32_t step) {
  const MkU4 r = mk_philox4x32_10(MkU4{step, 0u, 0u, 0u}, uint32_t(seed), uint32_t(seed >> 32));
  return float(r.x >> 8) * (1.0f / 16777216.0f);
}
