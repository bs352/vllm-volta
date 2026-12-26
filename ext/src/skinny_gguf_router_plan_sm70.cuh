// Adapted from 1Cat-vLLM csrc/sm70_turbomind/ops/sm70_router.cuh
// (Apache-2.0, Copyright contributors to the vLLM project): top-8 E=256
// router with fused stable route planning, additionally emitting topk
// ids/source so callers may use the plan or fall back to ids + route kernel.
#pragma once
#include <cuda_fp16.h>

namespace gguf_skinny_router_sm70 {
__device__ __forceinline__ unsigned key(half h, int id) {
  unsigned b = __half_as_ushort(h);
  if ((b & 0x7fff) == 0) b = 0;
  unsigned ordered = (b & 0x8000) ? (~b & 0xffff) : (b ^ 0x8000);
  return (ordered << 9) | (511 - id);
}
__device__ __forceinline__ unsigned warp_max(unsigned value) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    value = max(value, __shfl_xor_sync(0xffffffff, value, d));
  return value;
}
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int d = 16; d; d >>= 1) value += __shfl_xor_sync(0xffffffff, value, d);
  return value;
}
__device__ __forceinline__ float unpack(unsigned packed) {
  const unsigned ordered = packed >> 9;
  return __half2float(__ushort_as_half(
      (ordered & 0x8000) ? (ordered ^ 0x8000) : (~ordered & 0xffff)));
}
__device__ __forceinline__ void cswap_desc(unsigned& a, unsigned& b) {
  const unsigned hi = max(a, b);
  const unsigned lo = min(a, b);
  a = hi;
  b = lo;
}
template <bool DoPlan = false>
static __global__ void __launch_bounds__(256)
    router_e256_k8_plan_kernel(const half* __restrict__ logits,
                             float* __restrict__ weights, int* __restrict__ ids,
                             int* __restrict__ source, int* __restrict__ perm,
                             int* __restrict__ gids, int* __restrict__ goff,
                             int* __restrict__ plan_ids,
                             int* __restrict__ plan_source,
                             int m) {
  __shared__ int s_ids[64];
  __shared__ int s_counts[256];
  __shared__ int s_offsets[256];
  __shared__ int s_warp_cnt[8];
  __shared__ int s_warp_grp[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = warp;

  if constexpr (DoPlan) {
    s_counts[tid] = 0;
  }

  if (row < m) {
    const int base_id = lane * 8;
    const uint2 raw4a = *reinterpret_cast<const uint2*>(
        logits + static_cast<size_t>(row) * 256 + base_id);
    const uint2 raw4b = *reinterpret_cast<const uint2*>(
        logits + static_cast<size_t>(row) * 256 + base_id + 4);
    const half* ha4 = reinterpret_cast<const half*>(&raw4a);
    const half* hb4 = reinterpret_cast<const half*>(&raw4b);
    unsigned ka[4], kb[4];
    bool invalid = false, finite_max = false;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const half ha = ha4[i];
      const unsigned ba = __half_as_ushort(ha);
      invalid |= (ba & 0x7fff) > 0x7c00 || ba == 0x7c00;
      finite_max |= ba != 0xfc00;
      ka[i] = key(ha, base_id + i);
      const half hb = hb4[i];
      const unsigned bb = __half_as_ushort(hb);
      invalid |= (bb & 0x7fff) > 0x7c00 || bb == 0x7c00;
      finite_max |= bb != 0xfc00;
      kb[i] = key(hb, base_id + i + 4);
    }
    const bool row_invalid = __any_sync(0xffffffffu, invalid) ||
                             !__any_sync(0xffffffffu, finite_max);
    if (row_invalid) {
      if (lane < 8) {
        weights[row * 8 + lane] = 0.0f;
        if constexpr (DoPlan) {
          s_ids[row * 8 + lane] = lane;
          atomicAdd(&s_counts[lane], 1);
          plan_ids[row * 8 + lane] = lane;
          plan_source[row * 8 + lane] = lane * m + row;
        } else {
          ids[row * 8 + lane] = lane;
          source[row * 8 + lane] = lane * m + row;
        }
      }
    } else {
      // Sort each 4-element half in registers (5 cswaps each).
      cswap_desc(ka[0], ka[1]);
      cswap_desc(ka[2], ka[3]);
      cswap_desc(ka[0], ka[2]);
      cswap_desc(ka[1], ka[3]);
      cswap_desc(ka[1], ka[2]);
      cswap_desc(kb[0], kb[1]);
      cswap_desc(kb[2], kb[3]);
      cswap_desc(kb[0], kb[2]);
      cswap_desc(kb[1], kb[3]);
      cswap_desc(kb[1], kb[2]);

      unsigned own_winner = 0u;
      float largest = 0.0f;
#pragma unroll
      for (int rank = 0; rank < 8; ++rank) {
        const unsigned head = (ka[0] >= kb[0]) ? ka[0] : kb[0];
        const unsigned winner = warp_max(head);
        if (rank == 0) largest = unpack(winner);
        if (lane == rank) own_winner = winner;
        if (ka[0] == winner) {
          ka[0] = ka[1];
          ka[1] = ka[2];
          ka[2] = ka[3];
          ka[3] = 0u;
        } else if (kb[0] == winner) {
          kb[0] = kb[1];
          kb[1] = kb[2];
          kb[2] = kb[3];
          kb[3] = 0u;
        }
      }
      float exponential = 0.0f;
      if (lane < 8) {
        const float scaled =
            (unpack(own_winner) - largest) * 1.4426950408889634f;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
      }
      const float e_even =
          __shfl_sync(0xffffffffu, exponential, (lane * 2) & 31);
      const float e_odd =
          __shfl_sync(0xffffffffu, exponential, (lane * 2 + 1) & 31);
      const float pair_sum = (lane < 4) ? (e_even + e_odd) : 0.0f;
      float denominator = warp_sum(pair_sum);
      denominator = __shfl_sync(0xffffffffu, denominator, 0);
      if (lane < 8) {
        float norm_w;
        asm("div.full.f32 %0, %1, %2;"
            : "=f"(norm_w)
            : "f"(exponential), "f"(denominator));
        const int expert_id = 511 - static_cast<int>(own_winner & 511u);
        weights[row * 8 + lane] = norm_w;
        if constexpr (DoPlan) {
          s_ids[row * 8 + lane] = expert_id;
          if (expert_id >= 0 && expert_id < 256)
            atomicAdd(&s_counts[expert_id], 1);
          plan_ids[row * 8 + lane] = expert_id;
          plan_source[row * 8 + lane] = lane * m + row;
        } else {
          ids[row * 8 + lane] = expert_id;
          source[row * 8 + lane] = lane * m + row;
        }
      }
    }
  }

  if constexpr (DoPlan) {
    __syncthreads();
    const int num_slots = m * 8;
    const int cnt = s_counts[tid];
    const int act = cnt > 0 ? 1 : 0;
    int w_cnt = cnt;
    int w_grp = act;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n_cnt = __shfl_up_sync(0xffffffffu, w_cnt, off);
      const int n_grp = __shfl_up_sync(0xffffffffu, w_grp, off);
      if (lane >= off) {
        w_cnt += n_cnt;
        w_grp += n_grp;
      }
    }
    if (lane == 31) {
      s_warp_cnt[warp] = w_cnt;
      s_warp_grp[warp] = w_grp;
    }
    if (tid < num_slots) {
      gids[tid] = 0;
      goff[tid] = num_slots;
    }
    if (tid == 0) goff[num_slots] = num_slots;
    __syncthreads();

    if (warp == 0) {
      int bc = lane < 8 ? s_warp_cnt[lane] : 0;
      int bg = lane < 8 ? s_warp_grp[lane] : 0;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int nc = __shfl_up_sync(0xffffffffu, bc, off);
        const int ng = __shfl_up_sync(0xffffffffu, bg, off);
        if (lane >= off) {
          bc += nc;
          bg += ng;
        }
      }
      if (lane < 8) {
        s_warp_cnt[lane] = bc;
        s_warp_grp[lane] = bg;
      }
    }
    __syncthreads();

    const int base_cnt = (warp > 0 ? s_warp_cnt[warp - 1] : 0) + w_cnt - cnt;
    const int base_grp = (warp > 0 ? s_warp_grp[warp - 1] : 0) + w_grp - act;
    s_offsets[tid] = base_cnt;
    if (cnt > 0) {
      gids[base_grp] = tid;
      goff[base_grp] = base_cnt;
    }
    __syncthreads();

    if (tid < num_slots) {
      const int e = s_ids[tid];
      int preceding = 0;
      for (int j = 0; j < tid; ++j)
        if (s_ids[j] == e) ++preceding;
      perm[s_offsets[e] + preceding] = tid;
    }
  }
}
}  // namespace gguf_skinny_router_sm70
