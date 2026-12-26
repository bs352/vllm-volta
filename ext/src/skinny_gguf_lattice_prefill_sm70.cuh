// SPDX-License-Identifier: Apache-2.0
// IQ3_XXS/IQ3_S (lattice type 18/21) canonical-bank prefill macro kernels.
//
// Included at the very end of skinny_gguf_qpn_sm70.cu after the QPN prefill
// routing helpers and the IQ4_XS prefill kernels so the same hist/scan/scatter
// + top-k reduce pipeline and IQ4_NL LUT decode can be reused.
//
//   route -> BM=64 tiled w13+SiLU (canonical lattice banks)
//         -> BM=64 tiled down (canonical lattice or QPN-packed IQ4_XS)
//         -> weighted top-k reduce
#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace gguf_skinny_lattice_pf {

using gguf_skinny_lattice_sm70::LatticeDecode;

// Same IQ4_NL table decode as the QPN/IQ4 prefill path.
__device__ __forceinline__ uint32_t iq4nl_values(uint32_t nibbles) {
  const uint32_t selector = nibbles & 0x7777U;
  const uint32_t lo = __byte_perm(0x3F2D1801U, 0x766A5D4FU, selector);
  const uint32_t hi = __byte_perm(0xA6998D81U, 0xF1D9C5B5U, selector);
  return __byte_perm(lo, hi, ((nibbles & 0x8888U) >> 1) | 0x3210U);
}

__device__ __forceinline__ void dequant8_iq4nl_lut(unsigned q, half2 sc2,
                                                   const half2* lut,
                                                   half2 out[4]) {
  out[0] = __hmul2(lut[q & 0xFFu], sc2);
  out[1] = __hmul2(lut[(q >> 8) & 0xFFu], sc2);
  out[2] = __hmul2(lut[(q >> 16) & 0xFFu], sc2);
  out[3] = __hmul2(lut[q >> 24], sc2);
}

constexpr int kPfTileM = 64;

// ---------------------------------------------------------------------------
// BM=64, BN_inter=128, BK=64 fused gate+up+SiLU from two canonical lattice
// banks (types 18/21). 128 threads = 4 warps, each warp owns a distinct
// 32-col N tile over all 64 rows. Each lane decodes its column's 16 K weights
// once per K16 group and reuses them over up to 8 M fragments (MB=8).
// ---------------------------------------------------------------------------
template <int Type>
__global__ __launch_bounds__(128, 2) void pf_w13_silu_kernel(
    const uint16_t* __restrict__ gweights,
    const int64_t* __restrict__ gstats,
    const uint16_t* __restrict__ uweights,
    const int64_t* __restrict__ ustats, const half* __restrict__ x,
    half* __restrict__ act_sorted, const int* __restrict__ sorted_tok,
    const int* __restrict__ tile_exp, const int* __restrict__ tile_start,
    const int* __restrict__ tile_count, const int* __restrict__ num_tiles,
    int N, int K) {
  constexpr int BM = kPfTileM;
  constexpr int BK = 64;
  constexpr int MB = BM / 8;
  constexpr int AS_STRIDE = BK + 8;

  const int t_idx = blockIdx.x;
  if (t_idx >= *num_tiles) return;
  const int e = tile_exp[t_idx];
  const int m_start = tile_start[t_idx];
  const int rows = tile_count[t_idx];
  if (rows <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int n_tiles = N >> 5;
  const int tile = blockIdx.y * 4 + wid;
  const bool valid = (tile < n_tiles);
  const int safe_tile = valid ? tile : 0;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int scol = qp * 8 + r;
  const int col = safe_tile * 32 + scol;

  union SharedW13 {
    half As[2][BM][AS_STRIDE];
    half s_out[BM][136];
  };
  __shared__ __align__(16) SharedW13 smem;
  __shared__ const half* xrows[BM];
  __shared__ __align__(16) uint8_t grid[LatticeDecode<Type>::kBytes];

  if (tid < BM) {
    xrows[tid] =
        (tid < rows)
            ? (x + static_cast<size_t>(sorted_tok[m_start + tid]) * K)
            : nullptr;
  }
  __syncthreads();

  const int ar0 = tid >> 3;
  const int ac = (tid & 7) * 8;
  const half* xp0 = xrows[ar0 + 0];
  const half* xp1 = xrows[ar0 + 16];
  const half* xp2 = xrows[ar0 + 32];
  const half* xp3 = xrows[ar0 + 48];
  uint4 a_reg[4];
  auto load_a = [&](int k_off) {
    a_reg[0] = (xp0 && k_off + ac < K)
                   ? __ldg(reinterpret_cast<const uint4*>(xp0 + k_off + ac))
                   : make_uint4(0, 0, 0, 0);
    a_reg[1] = (xp1 && k_off + ac < K)
                   ? __ldg(reinterpret_cast<const uint4*>(xp1 + k_off + ac))
                   : make_uint4(0, 0, 0, 0);
    a_reg[2] = (xp2 && k_off + ac < K)
                   ? __ldg(reinterpret_cast<const uint4*>(xp2 + k_off + ac))
                   : make_uint4(0, 0, 0, 0);
    a_reg[3] = (xp3 && k_off + ac < K)
                   ? __ldg(reinterpret_cast<const uint4*>(xp3 + k_off + ac))
                   : make_uint4(0, 0, 0, 0);
  };
  auto store_a = [&](int buf) {
    *reinterpret_cast<uint4*>(&smem.As[buf][ar0 + 0][ac]) = a_reg[0];
    *reinterpret_cast<uint4*>(&smem.As[buf][ar0 + 16][ac]) = a_reg[1];
    *reinterpret_cast<uint4*>(&smem.As[buf][ar0 + 32][ac]) = a_reg[2];
    *reinterpret_cast<uint4*>(&smem.As[buf][ar0 + 48][ac]) = a_reg[3];
  };

  load_a(0);
  store_a(0);
  LatticeDecode<Type>::init_grid(grid);

  const size_t w_expert = static_cast<size_t>(N) * (K >> 3);
  const size_t s_expert = static_cast<size_t>(K >> 5) * N;
  const uint8_t* gwp = reinterpret_cast<const uint8_t*>(
      gweights + static_cast<size_t>(e) * w_expert);
  const uint8_t* uwp = reinterpret_cast<const uint8_t*>(
      uweights + static_cast<size_t>(e) * w_expert);
  const uint8_t* gsp = reinterpret_cast<const uint8_t*>(
      gstats + static_cast<size_t>(e) * s_expert);
  const uint8_t* usp = reinterpret_cast<const uint8_t*>(
      ustats + static_cast<size_t>(e) * s_expert);

  float cg[MB][8] = {};
  float cu[MB][8] = {};
  const int active_mb = (rows + 7) >> 3;
  const int n_ksteps = K >> 6;
  int cur = 0;

  for (int ks = 0; ks < n_ksteps; ++ks) {
    if (ks + 1 < n_ksteps) load_a((ks + 1) * BK);
    const int k_off = ks * BK;
    if (valid) {
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const int kbase = k_off + sub * 16;
        half wg[16], wu[16];
        LatticeDecode<Type>::frag8(gwp, gsp, K, N, col, kbase, grid, wg);
        LatticeDecode<Type>::frag8(gwp, gsp, K, N, col, kbase + 8, grid,
                                   wg + 8);
        LatticeDecode<Type>::frag8(uwp, usp, K, N, col, kbase, grid, wu);
        LatticeDecode<Type>::frag8(uwp, usp, K, N, col, kbase + 8, grid,
                                   wu + 8);
        half2 bqg[8], bqu[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          bqg[i] = __halves2half2(wg[2 * i], wg[2 * i + 1]);
          bqu[i] = __halves2half2(wu[2 * i], wu[2 * i + 1]);
        }
        const unsigned* BG = reinterpret_cast<const unsigned*>(bqg);
        const unsigned* BU = reinterpret_cast<const unsigned*>(bqu);
        const int aoff = sub * 16;
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          if (mb >= active_mb) continue;
          const int rr = r + mb * 8;
          const uint4 a01 =
              *reinterpret_cast<const uint4*>(&smem.As[cur][rr][aoff + 0]);
          const uint4 a23 =
              *reinterpret_cast<const uint4*>(&smem.As[cur][rr][aoff + 8]);
          const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
          const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
          SKINNY_LATTICE_MMA_8N8K4(cg[mb], A0[0], A0[1], BG[0], BG[1]);
          SKINNY_LATTICE_MMA_8N8K4(cu[mb], A0[0], A0[1], BU[0], BU[1]);
          SKINNY_LATTICE_MMA_8N8K4(cg[mb], A0[2], A0[3], BG[2], BG[3]);
          SKINNY_LATTICE_MMA_8N8K4(cu[mb], A0[2], A0[3], BU[2], BU[3]);
          SKINNY_LATTICE_MMA_8N8K4(cg[mb], A1[0], A1[1], BG[4], BG[5]);
          SKINNY_LATTICE_MMA_8N8K4(cu[mb], A1[0], A1[1], BU[4], BU[5]);
          SKINNY_LATTICE_MMA_8N8K4(cg[mb], A1[2], A1[3], BG[6], BG[7]);
          SKINNY_LATTICE_MMA_8N8K4(cu[mb], A1[2], A1[3], BU[6], BU[7]);
        }
      }
    }
    if (ks + 1 < n_ksteps) {
      store_a(cur ^ 1);
      __syncthreads();
      cur ^= 1;
    }
  }

  __syncthreads();
  if (valid) {
    const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int col_a = (lane & 2);
    const int nbase = wid * 32 + qp * 8;
    auto silu_mul = [](float g, float u) -> half {
      const float gf = __half2float(__float2half_rn(g));
      const float uf = __half2float(__float2half_rn(u));
      return __float2half_rn(__fdividef(gf, 1.0f + __expf(-gf)) * uf);
    };
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      if (mb >= active_mb) continue;
      const int r0 = mb * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r0][nbase + col_a]) =
            __halves2half2(silu_mul(cg[mb][0], cu[mb][0]),
                           silu_mul(cg[mb][1], cu[mb][1]));
        *reinterpret_cast<half2*>(&smem.s_out[r0][nbase + col_a + 4]) =
            __halves2half2(silu_mul(cg[mb][4], cu[mb][4]),
                           silu_mul(cg[mb][5], cu[mb][5]));
      }
      if (r2 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r2][nbase + col_a]) =
            __halves2half2(silu_mul(cg[mb][2], cu[mb][2]),
                           silu_mul(cg[mb][3], cu[mb][3]));
        *reinterpret_cast<half2*>(&smem.s_out[r2][nbase + col_a + 4]) =
            __halves2half2(silu_mul(cg[mb][6], cu[mb][6]),
                           silu_mul(cg[mb][7], cu[mb][7]));
      }
    }
  }
  __syncthreads();

  const int base_col = blockIdx.y * 128;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int vid = tid + i * 128;
    const int orow = vid >> 4;
    const int ocol8 = (vid & 15) * 8;
    if (orow < rows && base_col + ocol8 < N) {
      *reinterpret_cast<uint4*>(
          act_sorted + static_cast<size_t>(m_start + orow) * N + base_col +
          ocol8) = *reinterpret_cast<const uint4*>(&smem.s_out[orow][ocol8]);
    }
  }
}

// ---------------------------------------------------------------------------
// BM=64, BN=128, BK=64 down projection from a canonical lattice bank
// (type 18/21; K = intermediate, N = hidden). 128 threads = 4 warps, each
// warp owns a distinct 32-col N tile; input rows are the expert-sorted
// activation rows produced by pf_w13_silu_kernel.
// ---------------------------------------------------------------------------
template <int Type>
__global__ __launch_bounds__(128, 2) void pf_down_lattice_kernel(
    const uint16_t* __restrict__ weights,
    const int64_t* __restrict__ stats, const half* __restrict__ act_sorted,
    half* __restrict__ y_slots, const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start, const int* __restrict__ tile_count,
    const int* __restrict__ num_tiles, int N, int K) {
  constexpr int BM = kPfTileM;
  constexpr int BK = 64;
  constexpr int MB = BM / 8;
  constexpr int AS_STRIDE = BK + 8;

  const int t_idx = blockIdx.x;
  if (t_idx >= *num_tiles) return;
  const int e = tile_exp[t_idx];
  const int m_start = tile_start[t_idx];
  const int rows = tile_count[t_idx];
  if (rows <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int n_tiles = N >> 5;
  const int tile = blockIdx.y * 4 + wid;
  const bool valid = (tile < n_tiles);
  const int safe_tile = valid ? tile : 0;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int scol = qp * 8 + r;
  const int col = safe_tile * 32 + scol;

  union SharedDown {
    half As[2][BM][AS_STRIDE];
    half s_out[BM][136];
  };
  __shared__ __align__(16) SharedDown smem;
  __shared__ const half* xrows[BM];
  __shared__ __align__(16) uint8_t grid[LatticeDecode<Type>::kBytes];

  if (tid < BM) {
    xrows[tid] = (tid < rows)
                     ? (act_sorted +
                        static_cast<size_t>(m_start + tid) * K)
                     : nullptr;
  }
  __syncthreads();

  const int ar0 = tid >> 3;
  const int ac = (tid & 7) * 8;
  const half* xp0 = xrows[ar0 + 0];
  const half* xp1 = xrows[ar0 + 16];
  const half* xp2 = xrows[ar0 + 32];
  const half* xp3 = xrows[ar0 + 48];
  uint4 a_reg[4];
  auto load_a = [&](int k_off) {
    a_reg[0] = (xp0 && k_off + ac < K)
                   ? __ldg(reinterpret_cast<const uint4*>(xp0 + k_off + ac))
                   : make_uint4(0, 0, 0, 0);
    a_reg[1] = (xp1 && k_off + ac < K)
                   ? __ldg(reinterpret_cast<const uint4*>(xp1 + k_off + ac))
                   : make_uint4(0, 0, 0, 0);
    a_reg[2] = (xp2 && k_off + ac < K)
                   ? __ldg(reinterpret_cast<const uint4*>(xp2 + k_off + ac))
                   : make_uint4(0, 0, 0, 0);
    a_reg[3] = (xp3 && k_off + ac < K)
                   ? __ldg(reinterpret_cast<const uint4*>(xp3 + k_off + ac))
                   : make_uint4(0, 0, 0, 0);
  };
  auto store_a = [&](int buf) {
    *reinterpret_cast<uint4*>(&smem.As[buf][ar0 + 0][ac]) = a_reg[0];
    *reinterpret_cast<uint4*>(&smem.As[buf][ar0 + 16][ac]) = a_reg[1];
    *reinterpret_cast<uint4*>(&smem.As[buf][ar0 + 32][ac]) = a_reg[2];
    *reinterpret_cast<uint4*>(&smem.As[buf][ar0 + 48][ac]) = a_reg[3];
  };

  load_a(0);
  store_a(0);
  LatticeDecode<Type>::init_grid(grid);

  const size_t w_expert = static_cast<size_t>(N) * (K >> 3);
  const size_t s_expert = static_cast<size_t>(K >> 5) * N;
  const uint8_t* wp = reinterpret_cast<const uint8_t*>(
      weights + static_cast<size_t>(e) * w_expert);
  const uint8_t* sp = reinterpret_cast<const uint8_t*>(
      stats + static_cast<size_t>(e) * s_expert);

  float c[MB][8] = {};
  const int active_mb = (rows + 7) >> 3;
  const int n_ksteps = K >> 6;
  int cur = 0;

  for (int ks = 0; ks < n_ksteps; ++ks) {
    if (ks + 1 < n_ksteps) load_a((ks + 1) * BK);
    const int k_off = ks * BK;
    if (valid) {
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const int kbase = k_off + sub * 16;
        half w[16];
        LatticeDecode<Type>::frag8(wp, sp, K, N, col, kbase, grid, w);
        LatticeDecode<Type>::frag8(wp, sp, K, N, col, kbase + 8, grid, w + 8);
        half2 bw[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          bw[i] = __halves2half2(w[2 * i], w[2 * i + 1]);
        }
        const unsigned* BW = reinterpret_cast<const unsigned*>(bw);
        const int aoff = sub * 16;
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          if (mb >= active_mb) continue;
          const int rr = r + mb * 8;
          const uint4 a01 =
              *reinterpret_cast<const uint4*>(&smem.As[cur][rr][aoff + 0]);
          const uint4 a23 =
              *reinterpret_cast<const uint4*>(&smem.As[cur][rr][aoff + 8]);
          const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
          const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
          SKINNY_LATTICE_MMA_8N8K4(c[mb], A0[0], A0[1], BW[0], BW[1]);
          SKINNY_LATTICE_MMA_8N8K4(c[mb], A0[2], A0[3], BW[2], BW[3]);
          SKINNY_LATTICE_MMA_8N8K4(c[mb], A1[0], A1[1], BW[4], BW[5]);
          SKINNY_LATTICE_MMA_8N8K4(c[mb], A1[2], A1[3], BW[6], BW[7]);
        }
      }
    }
    if (ks + 1 < n_ksteps) {
      store_a(cur ^ 1);
      __syncthreads();
      cur ^= 1;
    }
  }

  __syncthreads();
  if (valid) {
    const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int col_a = (lane & 2);
    const int nbase = wid * 32 + qp * 8;
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      if (mb >= active_mb) continue;
      const int r0 = mb * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r0][nbase + col_a]) =
            __floats2half2_rn(c[mb][0], c[mb][1]);
        *reinterpret_cast<half2*>(&smem.s_out[r0][nbase + col_a + 4]) =
            __floats2half2_rn(c[mb][4], c[mb][5]);
      }
      if (r2 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r2][nbase + col_a]) =
            __floats2half2_rn(c[mb][2], c[mb][3]);
        *reinterpret_cast<half2*>(&smem.s_out[r2][nbase + col_a + 4]) =
            __floats2half2_rn(c[mb][6], c[mb][7]);
      }
    }
  }
  __syncthreads();

  const int base_col = blockIdx.y * 128;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int vid = tid + i * 128;
    const int orow = vid >> 4;
    const int ocol8 = (vid & 15) * 8;
    if (orow < rows && base_col + ocol8 < N) {
      *reinterpret_cast<uint4*>(
          y_slots + static_cast<size_t>(m_start + orow) * N + base_col +
          ocol8) = *reinterpret_cast<const uint4*>(&smem.s_out[orow][ocol8]);
    }
  }
}

// ---------------------------------------------------------------------------
// BM=64, BN=128, BK=64 down projection from a QPN-packed IQ4_XS bank
// (type 23, e.g. down of the IQ3_S/IQ4_XS mixed layers). Mirrors the IQ4
// prefill w2 path with the same 4-warp 32-col tile layout as above.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 2) void pf_down_iq4_kernel(
    const uint8_t* __restrict__ qcodes, const uint16_t* __restrict__ qscales,
    const half* __restrict__ act_sorted, half* __restrict__ y_slots,
    const int* __restrict__ tile_exp, const int* __restrict__ tile_start,
    const int* __restrict__ tile_count, const int* __restrict__ num_tiles,
    int N, int K) {
  constexpr int BM = kPfTileM;
  constexpr int BK = 64;
  constexpr int MB = BM / 8;
  constexpr int AS_STRIDE = BK + 8;

  const int t_idx = blockIdx.x;
  if (t_idx >= *num_tiles) return;
  const int e = tile_exp[t_idx];
  const int m_start = tile_start[t_idx];
  const int rows = tile_count[t_idx];
  if (rows <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int n_tiles = N >> 5;
  const int tile = blockIdx.y * 4 + wid;
  const bool valid = (tile < n_tiles);
  const int safe_tile = valid ? tile : 0;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int scol = qp * 8 + r;
  const int col = safe_tile * 32 + scol;

  union SharedDownQ {
    half As[2][BM][AS_STRIDE];
    half s_out[BM][136];
  };
  __shared__ __align__(16) SharedDownQ smem;
  __shared__ const half* xrows[BM];
  __shared__ __align__(16) half2 iq4_lut[256];

  if (tid < BM) {
    xrows[tid] = (tid < rows)
                     ? (act_sorted +
                        static_cast<size_t>(m_start + tid) * K)
                     : nullptr;
  }
  __syncthreads();

  {
    const uint32_t lut_bias_bits = 0x64806480u;
    const half2 lut_bias = *reinterpret_cast<const half2*>(&lut_bias_bits);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t idx = tid + u * 128;
      const uint32_t v = iq4nl_values(idx);
      const uint32_t halves =
          0x64006400u | (v & 0xFFu) | (((v >> 8) & 0xFFu) << 16);
      iq4_lut[idx] =
          __hsub2(*reinterpret_cast<const half2*>(&halves), lut_bias);
    }
  }

  const int ar0 = tid >> 3;
  const int ac = (tid & 7) * 8;
  const half* xp0 = xrows[ar0 + 0];
  const half* xp1 = xrows[ar0 + 16];
  const half* xp2 = xrows[ar0 + 32];
  const half* xp3 = xrows[ar0 + 48];
  uint4 a_reg[4];
  auto load_a = [&](int k_off) {
    a_reg[0] = (xp0 && k_off + ac < K)
                   ? __ldg(reinterpret_cast<const uint4*>(xp0 + k_off + ac))
                   : make_uint4(0, 0, 0, 0);
    a_reg[1] = (xp1 && k_off + ac < K)
                   ? __ldg(reinterpret_cast<const uint4*>(xp1 + k_off + ac))
                   : make_uint4(0, 0, 0, 0);
    a_reg[2] = (xp2 && k_off + ac < K)
                   ? __ldg(reinterpret_cast<const uint4*>(xp2 + k_off + ac))
                   : make_uint4(0, 0, 0, 0);
    a_reg[3] = (xp3 && k_off + ac < K)
                   ? __ldg(reinterpret_cast<const uint4*>(xp3 + k_off + ac))
                   : make_uint4(0, 0, 0, 0);
  };
  auto store_a = [&](int buf) {
    *reinterpret_cast<uint4*>(&smem.As[buf][ar0 + 0][ac]) = a_reg[0];
    *reinterpret_cast<uint4*>(&smem.As[buf][ar0 + 16][ac]) = a_reg[1];
    *reinterpret_cast<uint4*>(&smem.As[buf][ar0 + 32][ac]) = a_reg[2];
    *reinterpret_cast<uint4*>(&smem.As[buf][ar0 + 48][ac]) = a_reg[3];
  };

  load_a(0);
  store_a(0);
  __syncthreads();

  const int G = K >> 4;
  const int SG = K >> 5;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    (static_cast<size_t>(e) * n_tiles + safe_tile) * G * 32 +
                    lane;
  const uint16_t* sb = qscales + static_cast<size_t>(e) * SG * N;
  const int sc_col = safe_tile * 32 + scol;

  float c[MB][8] = {};
  const int active_mb = (rows + 7) >> 3;
  const int n_ksteps = K >> 6;
  int cur = 0;

  for (int ks = 0; ks < n_ksteps; ++ks) {
    if (ks + 1 < n_ksteps) load_a((ks + 1) * BK);
    if (valid) {
#pragma unroll
      for (int sgi = 0; sgi < 2; ++sgi) {
        const int sg = ks * 2 + sgi;
        if (sg >= SG) break;
        const int k_loc = sgi * 32;
        const uint2 c0 = __ldg(cb + static_cast<size_t>(2 * sg) * 32);
        const uint2 c1 = __ldg(cb + static_cast<size_t>(2 * sg + 1) * 32);
        const half sc = __ushort_as_half(sb[static_cast<size_t>(sg) * N + sc_col]);
        const half2 sc2 = __halves2half2(sc, sc);
        half2 bg0[8], bg1[8];
        dequant8_iq4nl_lut(c0.x, sc2, iq4_lut, bg0 + 0);
        dequant8_iq4nl_lut(c0.y, sc2, iq4_lut, bg0 + 4);
        dequant8_iq4nl_lut(c1.x, sc2, iq4_lut, bg1 + 0);
        dequant8_iq4nl_lut(c1.y, sc2, iq4_lut, bg1 + 4);
        const unsigned* BG0 = reinterpret_cast<const unsigned*>(bg0);
        const unsigned* BG1 = reinterpret_cast<const unsigned*>(bg1);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          if (mb >= active_mb) continue;
          const int rr = r + mb * 8;
          const uint4 a01 =
              *reinterpret_cast<const uint4*>(&smem.As[cur][rr][k_loc + 0]);
          const uint4 a23 =
              *reinterpret_cast<const uint4*>(&smem.As[cur][rr][k_loc + 8]);
          const uint4 b01 =
              *reinterpret_cast<const uint4*>(&smem.As[cur][rr][k_loc + 16]);
          const uint4 b23 =
              *reinterpret_cast<const uint4*>(&smem.As[cur][rr][k_loc + 24]);
          const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
          const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
          const unsigned* B0 = reinterpret_cast<const unsigned*>(&b01);
          const unsigned* B1 = reinterpret_cast<const unsigned*>(&b23);
          SKINNY_LATTICE_MMA_8N8K4(c[mb], A0[0], A0[1], BG0[0], BG0[1]);
          SKINNY_LATTICE_MMA_8N8K4(c[mb], A0[2], A0[3], BG0[2], BG0[3]);
          SKINNY_LATTICE_MMA_8N8K4(c[mb], A1[0], A1[1], BG0[4], BG0[5]);
          SKINNY_LATTICE_MMA_8N8K4(c[mb], A1[2], A1[3], BG0[6], BG0[7]);
          SKINNY_LATTICE_MMA_8N8K4(c[mb], B0[0], B0[1], BG1[0], BG1[1]);
          SKINNY_LATTICE_MMA_8N8K4(c[mb], B0[2], B0[3], BG1[2], BG1[3]);
          SKINNY_LATTICE_MMA_8N8K4(c[mb], B1[0], B1[1], BG1[4], BG1[5]);
          SKINNY_LATTICE_MMA_8N8K4(c[mb], B1[2], B1[3], BG1[6], BG1[7]);
        }
      }
    }
    if (ks + 1 < n_ksteps) {
      store_a(cur ^ 1);
      __syncthreads();
      cur ^= 1;
    }
  }

  __syncthreads();
  if (valid) {
    const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int col_a = (lane & 2);
    const int nbase = wid * 32 + qp * 8;
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      if (mb >= active_mb) continue;
      const int r0 = mb * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r0][nbase + col_a]) =
            __floats2half2_rn(c[mb][0], c[mb][1]);
        *reinterpret_cast<half2*>(&smem.s_out[r0][nbase + col_a + 4]) =
            __floats2half2_rn(c[mb][4], c[mb][5]);
      }
      if (r2 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r2][nbase + col_a]) =
            __floats2half2_rn(c[mb][2], c[mb][3]);
        *reinterpret_cast<half2*>(&smem.s_out[r2][nbase + col_a + 4]) =
            __floats2half2_rn(c[mb][6], c[mb][7]);
      }
    }
  }
  __syncthreads();

  const int base_col = blockIdx.y * 128;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int vid = tid + i * 128;
    const int orow = vid >> 4;
    const int ocol8 = (vid & 15) * 8;
    if (orow < rows && base_col + ocol8 < N) {
      *reinterpret_cast<uint4*>(
          y_slots + static_cast<size_t>(m_start + orow) * N + base_col +
          ocol8) = *reinterpret_cast<const uint4*>(&smem.s_out[orow][ocol8]);
    }
  }
}

// ---------------------------------------------------------------------------
// Host side: routing allocation + kernels + weighted top-k reduction.
// ---------------------------------------------------------------------------
struct Routing {
  torch::Tensor counts, offsets, cursors, sorted_tok, sorted_wt, inv_perm;
  torch::Tensor tile_exp, tile_start, tile_count, num_tiles;
  int64_t max_tiles = 0;
};

Routing prepare_routing(const torch::Tensor& x, const torch::Tensor& topk_ids,
                        const torch::Tensor& topk_weights, int64_t E,
                        int64_t S, cudaStream_t stream) {
  const int64_t max_tiles = (S + kPfTileM - 1) / kPfTileM + E;
  const auto i32 = x.options().dtype(torch::kInt);
  Routing r;
  r.max_tiles = max_tiles;
  r.counts = torch::empty({E}, i32);
  r.offsets = torch::empty({E + 1}, i32);
  r.cursors = torch::empty({E}, i32);
  r.sorted_tok = torch::empty({S}, i32);
  r.sorted_wt = torch::empty({S}, x.options().dtype(torch::kFloat));
  r.inv_perm = torch::empty({S}, i32);
  r.tile_exp = torch::empty({max_tiles}, i32);
  r.tile_start = torch::empty({max_tiles}, i32);
  r.tile_count = torch::empty({max_tiles}, i32);
  r.num_tiles = torch::empty({1}, i32);
  C10_CUDA_CHECK(
      cudaMemsetAsync(r.counts.data_ptr<int>(), 0, E * sizeof(int), stream));
  const int hist_ctas =
      static_cast<int>(std::min<int64_t>((S + 255) / 256, 256));
  const size_t hist_smem =
      (E <= 1024) ? static_cast<size_t>(E) * sizeof(int) : 0;
  if (topk_ids.scalar_type() == torch::kInt32) {
    qpn_pf_hist_kernel<int32_t><<<hist_ctas, 256, hist_smem, stream>>>(
        topk_ids.data_ptr<int32_t>(), r.counts.data_ptr<int>(), static_cast<int>(S),
        static_cast<int>(E));
  } else {
    qpn_pf_hist_kernel<int64_t><<<hist_ctas, 256, hist_smem, stream>>>(
        topk_ids.data_ptr<int64_t>(), r.counts.data_ptr<int>(), static_cast<int>(S),
        static_cast<int>(E));
  }
  qpn_pf_scan_schedule_kernel<<<1, 256, 0, stream>>>(
      r.counts.data_ptr<int>(), r.offsets.data_ptr<int>(),
      r.cursors.data_ptr<int>(), r.tile_exp.data_ptr<int>(),
      r.tile_start.data_ptr<int>(), r.tile_count.data_ptr<int>(),
      r.num_tiles.data_ptr<int>(), static_cast<int>(E));
  if (topk_ids.scalar_type() == torch::kInt32) {
    qpn_pf_scatter_kernel<int32_t><<<hist_ctas, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
        r.cursors.data_ptr<int>(), r.sorted_tok.data_ptr<int>(),
        r.sorted_wt.data_ptr<float>(), r.inv_perm.data_ptr<int>(),
        static_cast<int>(S), static_cast<int>(E),
        static_cast<int>(topk_ids.size(1)));
  } else {
    qpn_pf_scatter_kernel<int64_t><<<hist_ctas, 256, 0, stream>>>(
        topk_ids.data_ptr<int64_t>(), topk_weights.data_ptr<float>(),
        r.cursors.data_ptr<int>(), r.sorted_tok.data_ptr<int>(),
        r.sorted_wt.data_ptr<float>(), r.inv_perm.data_ptr<int>(),
        static_cast<int>(S), static_cast<int>(E),
        static_cast<int>(topk_ids.size(1)));
  }
  return r;
}

template <typename DownLaunch>
void launch_pf(torch::Tensor output, const torch::Tensor& x,
               const torch::Tensor& topk_ids, const torch::Tensor& topk_weights,
               const torch::Tensor& gweights, const torch::Tensor& gstats,
               const torch::Tensor& uweights, const torch::Tensor& ustats,
               int64_t E, int64_t inter, int64_t N, int64_t source_type,
               DownLaunch&& launch_down) {
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t topk = topk_ids.size(1);
  const int64_t S = M * topk;
  auto stream = at::cuda::getCurrentCUDAStream();
  Routing r = prepare_routing(x, topk_ids, topk_weights, E, S, stream);
  auto act = torch::empty({S, inter}, x.options());
  auto y_slots = torch::empty({S, N}, x.options());

  const dim3 grid_w13(static_cast<unsigned>(r.max_tiles),
                      static_cast<unsigned>((inter + 127) / 128));
  if (source_type == 18) {
    pf_w13_silu_kernel<18><<<grid_w13, 128, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(gweights.data_ptr<int32_t>()),
        reinterpret_cast<const int64_t*>(gstats.data_ptr()),
        reinterpret_cast<const uint16_t*>(uweights.data_ptr<int32_t>()),
        reinterpret_cast<const int64_t*>(ustats.data_ptr()),
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<half*>(act.data_ptr<at::Half>()),
        r.sorted_tok.data_ptr<int>(), r.tile_exp.data_ptr<int>(),
        r.tile_start.data_ptr<int>(), r.tile_count.data_ptr<int>(),
        r.num_tiles.data_ptr<int>(), static_cast<int>(inter),
        static_cast<int>(K));
  } else {
    pf_w13_silu_kernel<21><<<grid_w13, 128, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(gweights.data_ptr<int32_t>()),
        reinterpret_cast<const int64_t*>(gstats.data_ptr()),
        reinterpret_cast<const uint16_t*>(uweights.data_ptr<int32_t>()),
        reinterpret_cast<const int64_t*>(ustats.data_ptr()),
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<half*>(act.data_ptr<at::Half>()),
        r.sorted_tok.data_ptr<int>(), r.tile_exp.data_ptr<int>(),
        r.tile_start.data_ptr<int>(), r.tile_count.data_ptr<int>(),
        r.num_tiles.data_ptr<int>(), static_cast<int>(inter),
        static_cast<int>(K));
  }

  launch_down(act, y_slots, r, static_cast<int>(inter), static_cast<int>(N),
              stream);

  const int red_threads =
      static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(32, N / 8)));
  qpn_pf_reduce_topk_f16_kernel<<<static_cast<unsigned>(M), red_threads, 0,
                                  stream>>>(
      reinterpret_cast<const half*>(y_slots.data_ptr<at::Half>()),
      r.inv_perm.data_ptr<int>(), topk_weights.data_ptr<float>(),
      reinterpret_cast<half*>(output.data_ptr<at::Half>()), nullptr, nullptr,
      static_cast<int>(M), static_cast<int>(M), static_cast<int>(N),
      static_cast<int>(topk), false, 0, static_cast<int>(N),
      static_cast<int>(N));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace gguf_skinny_lattice_pf

namespace gguf_skinny_lattice_pf {

inline void check_common(const torch::Tensor& output, const torch::Tensor& x,
                         const torch::Tensor& topk_ids,
                         const torch::Tensor& topk_weights,
                         const torch::Tensor& gweights,
                         const torch::Tensor& gstats,
                         const torch::Tensor& uweights,
                         const torch::Tensor& ustats, int64_t E,
                         int64_t source_type, int64_t* inter_out,
                         int64_t* N_out) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kHalf &&
                  x.is_contiguous() && x.dim() == 2,
              "lattice prefill: x must be contiguous CUDA fp16 [M,K]");
  TORCH_CHECK(output.is_cuda() && output.scalar_type() == torch::kHalf &&
                  output.is_contiguous() && output.dim() == 2 &&
                  output.size(0) == x.size(0),
              "lattice prefill: output must be contiguous CUDA fp16 [M,N]");
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() &&
                  topk_ids.dim() == 2 &&
                  (topk_ids.scalar_type() == torch::kInt32 ||
                   topk_ids.scalar_type() == torch::kInt64),
              "lattice prefill: topk_ids must be contiguous int32/int64 [M,topk]");
  TORCH_CHECK(topk_weights.is_cuda() && topk_weights.is_contiguous() &&
                  topk_weights.dtype() == torch::kFloat &&
                  topk_weights.sizes() == topk_ids.sizes(),
              "lattice prefill: topk_weights must be contiguous float [M,topk]");
  TORCH_CHECK((source_type == 18 || source_type == 21),
              "lattice prefill: gate source_type must be 18 or 21");
  for (const auto& t :
       {output, topk_ids, topk_weights, gweights, gstats, uweights, ustats}) {
    TORCH_CHECK(t.device() == x.device(),
                "lattice prefill: all tensors must share a device");
  }
  const int64_t M = x.size(0), K = x.size(1);
  const int64_t topk = topk_ids.size(1);
  TORCH_CHECK(M > 0 && topk >= 1 && topk <= 16 && E > 0 && E <= 1024,
              "lattice prefill: invalid M/topk/experts");
  TORCH_CHECK(K > 0 && K % 64 == 0, "lattice prefill: K%64 required");
  for (const auto& t : {gweights, uweights}) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt32 &&
                    t.is_contiguous(),
                "lattice prefill: gate/up weights must be contiguous int32");
  }
  for (const auto& t : {gstats, ustats}) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() &&
                    (t.scalar_type() == torch::kInt64 ||
                     t.scalar_type() == torch::kUInt64),
                "lattice prefill: gate/up stats must be contiguous int64");
  }
  TORCH_CHECK(uweights.numel() == gweights.numel(),
              "lattice prefill: gate/up weight sizes differ");
  TORCH_CHECK((gweights.numel() * 16) % (E * K) == 0,
              "lattice prefill: gate weight size disagrees with E,K");
  const int64_t inter = gweights.numel() * 16 / (E * K);
  TORCH_CHECK(inter > 0 && inter % 32 == 0 && inter <= INT_MAX,
              "lattice prefill: bad intermediate size");
  TORCH_CHECK(gstats.numel() == E * (K / 32) * inter &&
                  ustats.numel() == gstats.numel(),
              "lattice prefill: gate/up stats size mismatch");
  const int64_t N = output.size(1);
  TORCH_CHECK(N > 0 && N % 32 == 0 && N <= INT_MAX,
              "lattice prefill: N%32 required");
  TORCH_CHECK(inter % 64 == 0,
              "lattice prefill: intermediate must be 64-aligned");
  *inter_out = inter;
  *N_out = N;
}

void skinny_gguf_moe_lattice_prefill_sm70(
    torch::Tensor output, torch::Tensor x, torch::Tensor topk_ids,
    torch::Tensor topk_weights, torch::Tensor gweights, torch::Tensor gstats,
    torch::Tensor uweights, torch::Tensor ustats, torch::Tensor dweights,
    torch::Tensor dstats, int64_t num_experts, int64_t source_type,
    int64_t down_type) {
  const c10::cuda::CUDAGuard guard(x.device());
  int64_t inter = 0, N = 0;
  check_common(output, x, topk_ids, topk_weights, gweights, gstats, uweights,
               ustats, num_experts, source_type, &inter, &N);
  const int64_t E = num_experts;
  TORCH_CHECK(down_type == 18 || down_type == 21,
              "lattice prefill: down_type must be 18 or 21");
  TORCH_CHECK(dweights.device() == x.device() &&
                  dweights.scalar_type() == torch::kInt32 &&
                  dweights.is_contiguous() && dweights.is_cuda(),
              "lattice prefill: down weights must be contiguous int32");
  TORCH_CHECK(dstats.device() == x.device() && dstats.is_cuda() &&
                  dstats.is_contiguous() &&
                  (dstats.scalar_type() == torch::kInt64 ||
                   dstats.scalar_type() == torch::kUInt64),
              "lattice prefill: down stats must be contiguous int64");
  TORCH_CHECK(dweights.numel() == E * inter * N / 16 &&
                  dstats.numel() == E * (inter / 32) * N,
              "lattice prefill: down bank sizes disagree with E,inter,N");
  auto stream = at::cuda::getCurrentCUDAStream();
  launch_pf(
      output, x, topk_ids, topk_weights, gweights, gstats, uweights, ustats,
      E, inter, N, source_type,
      [&](const torch::Tensor& act, torch::Tensor& y, const Routing& r,
          int in_dim, int out_dim, cudaStream_t s) {
        const dim3 grid(static_cast<unsigned>(r.max_tiles),
                        static_cast<unsigned>((out_dim + 127) / 128));
        if (down_type == 21) {
          pf_down_lattice_kernel<21><<<grid, 128, 0, s>>>(
              reinterpret_cast<const uint16_t*>(dweights.data_ptr<int32_t>()),
              reinterpret_cast<const int64_t*>(dstats.data_ptr()),
              reinterpret_cast<const half*>(act.data_ptr<at::Half>()),
              reinterpret_cast<half*>(y.data_ptr<at::Half>()),
              r.tile_exp.data_ptr<int>(), r.tile_start.data_ptr<int>(),
              r.tile_count.data_ptr<int>(), r.num_tiles.data_ptr<int>(),
              out_dim, in_dim);
        } else {
          pf_down_lattice_kernel<18><<<grid, 128, 0, s>>>(
              reinterpret_cast<const uint16_t*>(dweights.data_ptr<int32_t>()),
              reinterpret_cast<const int64_t*>(dstats.data_ptr()),
              reinterpret_cast<const half*>(act.data_ptr<at::Half>()),
              reinterpret_cast<half*>(y.data_ptr<at::Half>()),
              r.tile_exp.data_ptr<int>(), r.tile_start.data_ptr<int>(),
              r.tile_count.data_ptr<int>(), r.num_tiles.data_ptr<int>(),
              out_dim, in_dim);
        }
      });
  (void)stream;
}

void skinny_gguf_moe_lattice_prefill_qpn_down_sm70(
    torch::Tensor output, torch::Tensor x, torch::Tensor topk_ids,
    torch::Tensor topk_weights, torch::Tensor gweights, torch::Tensor gstats,
    torch::Tensor uweights, torch::Tensor ustats, torch::Tensor dqpn_codes,
    torch::Tensor dqpn_scales, int64_t num_experts, int64_t source_type) {
  const c10::cuda::CUDAGuard guard(x.device());
  int64_t inter = 0, N = 0;
  check_common(output, x, topk_ids, topk_weights, gweights, gstats, uweights,
               ustats, num_experts, source_type, &inter, &N);
  const int64_t E = num_experts;
  TORCH_CHECK(dqpn_codes.device() == x.device() && dqpn_codes.is_cuda() &&
                  dqpn_codes.scalar_type() == torch::kUInt8 &&
                  dqpn_codes.is_contiguous(),
              "lattice prefill: qpn down codes must be contiguous uint8");
  TORCH_CHECK(dqpn_scales.device() == x.device() && dqpn_scales.is_cuda() &&
                  dqpn_scales.scalar_type() == torch::kUInt8 &&
                  dqpn_scales.is_contiguous(),
              "lattice prefill: qpn down scales must be contiguous uint8 view");
  TORCH_CHECK(dqpn_codes.numel() == E * N * inter / 2 &&
                  dqpn_scales.numel() == E * (inter / 32) * N * 2,
              "lattice prefill: qpn down sizes disagree with E,inter,N");
  launch_pf(
      output, x, topk_ids, topk_weights, gweights, gstats, uweights, ustats,
      E, inter, N, source_type,
      [&](const torch::Tensor& act, torch::Tensor& y, const Routing& r,
          int in_dim, int out_dim, cudaStream_t s) {
        const dim3 grid(static_cast<unsigned>(r.max_tiles),
                        static_cast<unsigned>((out_dim + 127) / 128));
        pf_down_iq4_kernel<<<grid, 128, 0, s>>>(
            dqpn_codes.data_ptr<uint8_t>(),
            reinterpret_cast<const uint16_t*>(dqpn_scales.data_ptr<uint8_t>()),
            reinterpret_cast<const half*>(act.data_ptr<at::Half>()),
            reinterpret_cast<half*>(y.data_ptr<at::Half>()),
            r.tile_exp.data_ptr<int>(), r.tile_start.data_ptr<int>(),
            r.tile_count.data_ptr<int>(), r.num_tiles.data_ptr<int>(),
            out_dim, in_dim);
      });
}

}  // namespace gguf_skinny_lattice_pf
