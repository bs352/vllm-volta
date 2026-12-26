// Qwen4 IQ3_XXS/IQ3_S (lattice type 18/21) canonical-bank skinny MoE kernel.
//
// Reuses the canonical prepared weight/stats buffers produced by
// gguf_lattice_sm70_prepare (no raw copy):
//   weight [E, K, N/16] int32  == per-expert [N/32][K/8][32] uint16 packets
//   stats  [E, K/32, N]  int64 == low16 fp16 scale + 32 sign bits + 8 high bits
// The layout and decode arithmetic are the same as the engine's
// LatticeCanonicalDecoder<18/21, 1> (gguf_lattice_canonical.cuh /
// lattice_transform.h), inlined here to avoid pulling turbomind headers.
//
// The fused gate+up+SiLU kernel mirrors the IQ4 QPN w13_silu kernel's lane /
// MMA / split-K structure; each lane decodes its own column's 16 K weights and
// feeds the same mma.m8n8k4 B-register operand order as qpn_prepack + IQ4 NL
// dequant8_iq4nl would produce.
#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "lattice_codebooks.h"

namespace gguf_skinny_lattice_sm70 {

template <int Type>
struct LatticeDecode {
  static_assert(Type == 18 || Type == 21, "lattice skinny supports type 18/21");
  using Codebook = turbomind::gemm::LatticeCodebook<Type>;
  static constexpr int kBytes = Codebook::kBytes;

  static __device__ __forceinline__ void init_grid(uint8_t* grid) {
    uint32_t* words = reinterpret_cast<uint32_t*>(grid);
#pragma unroll
    for (int i = threadIdx.x; i < kBytes / 4; i += blockDim.x) {
      words[i] = Codebook::word(i);
    }
    __syncthreads();
  }

  // Decode 8 consecutive K weights for one output column from canonical bytes.
  static __device__ __forceinline__ void frag8(
      const uint8_t* __restrict__ weight, const uint8_t* __restrict__ stats,
      int k, int n, int col, int base, const uint8_t* __restrict__ grid,
      half out[8]) {
    const int64_t packet =
        (static_cast<int64_t>(col >> 5) * (k >> 3) + (base >> 3)) * 32 +
        (col & 31);
    uint64_t md = reinterpret_cast<const uint64_t*>(stats)
        [static_cast<int64_t>(base >> 5) * n + col];
    const int within = base & 31;
    // Same metadata compaction as LatticeCanonicalDecoder::fragment.
    md = (md & 65535ULL) |
         (((md >> (16 + within)) & 255ULL) << 16) |
         (((md >> (48 + within / 4)) & 3ULL) << 48);
    const uint16_t pkt = reinterpret_cast<const uint16_t*>(weight)[packet];
    const int first = (pkt & 255) | (static_cast<int>((md >> 48) & 1ULL) << 8);
    const int second = (pkt >> 8) | (static_cast<int>((md >> 49) & 1ULL) << 8);
    const uint32_t low = reinterpret_cast<const uint32_t*>(grid)[first];
    const uint32_t high = reinterpret_cast<const uint32_t*>(grid)[second];
    const uint64_t table = static_cast<uint64_t>(low) |
                           (static_cast<uint64_t>(high) << 32);
    const uint32_t scale_bits = static_cast<uint32_t>(md & 65535ULL);
    const uint32_t scale2 = scale_bits | (scale_bits << 16);
    const half2 sc = *reinterpret_cast<const half2*>(&scale2);
    const uint32_t signs = static_cast<uint32_t>(md >> 16);
    constexpr uint32_t kMagic = 0x64006400U;
    constexpr uint32_t kBias = 0x64806480U;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t bytes = static_cast<uint32_t>(table >> (j * 16));
      const uint32_t pair = __byte_perm(bytes, kMagic, 0x7170);
      const half2 v = __hsub2(*reinterpret_cast<const half2*>(&pair),
                              *reinterpret_cast<const half2*>(&kBias));
      uint32_t vbits = *reinterpret_cast<const uint32_t*>(&v);
      const uint32_t sm =
          (((signs >> (2 * j)) & 1U) << 15) |
          (((signs >> (2 * j + 1)) & 1U) << 31);
      vbits ^= sm;
      const half2 sv = __hmul2(*reinterpret_cast<const half2*>(&vbits), sc);
      out[2 * j] = sv.x;
      out[2 * j + 1] = sv.y;
    }
  }
};

#ifndef SKINNY_LATTICE_MMA_8N8K4
#define SKINNY_LATTICE_MMA_8N8K4(C, A0, A1, B0, B1)                    \
  asm volatile(                                                       \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "              \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "               \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                  \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]),   \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                            \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))
#endif

template <int Type, int SPLITK>
__global__ __launch_bounds__(32 * SPLITK) void lattice_w13_silu_kernel(
    const uint16_t* __restrict__ gweights,
    const int64_t* __restrict__ gstats,
    const uint16_t* __restrict__ uweights,
    const int64_t* __restrict__ ustats, const half* __restrict__ x,
    half* __restrict__ inter, const int* __restrict__ perm,
    const int* __restrict__ gids, const int* __restrict__ goff, int N, int K,
    int topk, int x_slot_major, int out_sorted) {
  __shared__ __align__(16) uint8_t grid[LatticeDecode<Type>::kBytes];
  __shared__ int slots[8];
  __shared__ const half* xrows[8];
  __shared__ float cs[2][SPLITK][256];

  const int grp = blockIdx.y;
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;
  const int e = gids[grp];

  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int tile = blockIdx.x;
  const int qp = (lane >> 2) & 3;
  const int rr = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int scol = qp * 8 + rr;
  LatticeDecode<Type>::init_grid(grid);

  const int G = K >> 4, Gq = G / SPLITK, g0 = warp * Gq;
  const int col = tile * 32 + scol;
  const int64_t w_expert = static_cast<int64_t>(N) * (K >> 3);
  const int64_t s_expert = static_cast<int64_t>(K >> 5) * N;
  const uint8_t* gwp = reinterpret_cast<const uint8_t*>(
      gweights + static_cast<int64_t>(e) * w_expert);
  const uint8_t* uwp = reinterpret_cast<const uint8_t*>(
      uweights + static_cast<int64_t>(e) * w_expert);
  const uint8_t* gsp = reinterpret_cast<const uint8_t*>(
      gstats + static_cast<int64_t>(e) * s_expert);
  const uint8_t* usp = reinterpret_cast<const uint8_t*>(
      ustats + static_cast<int64_t>(e) * s_expert);

  for (int base = 0; base < cnt; base += 8) {
    const int rows = min(8, cnt - base);
    __syncthreads();
    if (tid < 8) {
      const int m = tid;
      const int slot = m < rows ? perm[beg + base + m] : 0;
      slots[m] = slot;
      xrows[m] = x + static_cast<int64_t>(
                          x_slot_major ? slot : slot / topk) * K;
    }
    __syncthreads();
    float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float cu[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const half* xr = rr < rows ? xrows[rr] : nullptr;
    for (int g = g0; g < g0 + Gq; ++g) {
      const int kbase = g * 16;
      half wg[16], wu[16];
      LatticeDecode<Type>::frag8(gwp, gsp, K, N, col, kbase, grid, wg);
      LatticeDecode<Type>::frag8(gwp, gsp, K, N, col, kbase + 8, grid, wg + 8);
      LatticeDecode<Type>::frag8(uwp, usp, K, N, col, kbase, grid, wu);
      LatticeDecode<Type>::frag8(uwp, usp, K, N, col, kbase + 8, grid, wu + 8);
      // v11 byte-pair QPN order (see dequant8_iq4nl): out[i] pairs the
      // sequential nibbles (2i, 2i+1), i.e. adjacent K values.
      half2 bqg[8], bqu[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        bqg[i] = __halves2half2(wg[2 * i], wg[2 * i + 1]);
        bqu[i] = __halves2half2(wu[2 * i], wu[2 * i + 1]);
      }
      uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
      if (xr) {
        a01 = __ldg(reinterpret_cast<const uint4*>(xr + kbase));
        a23 = __ldg(reinterpret_cast<const uint4*>(xr + kbase + 8));
      }
      const unsigned* Bg = reinterpret_cast<const unsigned*>(bqg);
      const unsigned* Bu = reinterpret_cast<const unsigned*>(bqu);
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
      SKINNY_LATTICE_MMA_8N8K4(cg, A0[0], A0[1], Bg[0], Bg[1]);
      SKINNY_LATTICE_MMA_8N8K4(cg, A0[2], A0[3], Bg[2], Bg[3]);
      SKINNY_LATTICE_MMA_8N8K4(cg, A1[0], A1[1], Bg[4], Bg[5]);
      SKINNY_LATTICE_MMA_8N8K4(cg, A1[2], A1[3], Bg[6], Bg[7]);
      SKINNY_LATTICE_MMA_8N8K4(cu, A0[0], A0[1], Bu[0], Bu[1]);
      SKINNY_LATTICE_MMA_8N8K4(cu, A0[2], A0[3], Bu[2], Bu[3]);
      SKINNY_LATTICE_MMA_8N8K4(cu, A1[0], A1[1], Bu[4], Bu[5]);
      SKINNY_LATTICE_MMA_8N8K4(cu, A1[2], A1[3], Bu[6], Bu[7]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[0][warp][row * 32 + qp * 8 + c] = cg[i];
      cs[1][warp][row * 32 + qp * 8 + c] = cu[i];
    }
    __syncthreads();
    for (int t = tid; t < 256; t += blockDim.x) {
      float vg = 0.f, vu = 0.f;
#pragma unroll
      for (int w = 0; w < SPLITK; ++w) {
        vg += cs[0][w][t];
        vu += cs[1][w][t];
      }
      const int row = t >> 5, c = t & 31;
      if (row < rows) {
        const float gf = __half2float(__float2half_rn(vg));
        const float uf = __half2float(__float2half_rn(vu));
        const int out_row = out_sorted ? (beg + base + row) : slots[row];
        inter[static_cast<int64_t>(out_row) * N + tile * 32 + c] =
            __float2half_rn(__fdividef(gf, 1.0f + __expf(-gf)) * uf);
      }
    }
  }
}

// Single projection (down) over already expert-sorted activation rows:
// x rows [S, K] in route_stable sorted order; compact groups given by
// gids/goff; output rows follow the same sorted positions.
template <int Type, int SPLITK>
__global__ __launch_bounds__(32 * SPLITK) void lattice_down_kernel(
    const uint16_t* __restrict__ weights,
    const int64_t* __restrict__ stats, const half* __restrict__ x,
    half* __restrict__ out, const int* __restrict__ gids,
    const int* __restrict__ goff, int N, int K) {
  __shared__ __align__(16) uint8_t grid[LatticeDecode<Type>::kBytes];
  __shared__ const half* xrows[8];
  __shared__ float cs[SPLITK][256];

  const int grp = blockIdx.y;
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;
  const int e = gids[grp];

  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int tile = blockIdx.x;
  const int qp = (lane >> 2) & 3;
  const int rr = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int scol = qp * 8 + rr;
  LatticeDecode<Type>::init_grid(grid);

  const int G = K >> 4, Gq = G / SPLITK, g0 = warp * Gq;
  const int col = tile * 32 + scol;
  const int64_t w_expert = static_cast<int64_t>(N) * (K >> 3);
  const int64_t s_expert = static_cast<int64_t>(K >> 5) * N;
  const uint8_t* wp = reinterpret_cast<const uint8_t*>(
      weights + static_cast<int64_t>(e) * w_expert);
  const uint8_t* sp = reinterpret_cast<const uint8_t*>(
      stats + static_cast<int64_t>(e) * s_expert);

  for (int base = 0; base < cnt; base += 8) {
    const int rows = min(8, cnt - base);
    __syncthreads();
    if (tid < 8) {
      const int m = tid;
      xrows[m] = x + static_cast<int64_t>(beg + base + (m < rows ? m : 0)) * K;
    }
    __syncthreads();
    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const half* xr = rr < rows ? xrows[rr] : nullptr;
    for (int g = g0; g < g0 + Gq; ++g) {
      const int kbase = g * 16;
      half w[16];
      LatticeDecode<Type>::frag8(wp, sp, K, N, col, kbase, grid, w);
      LatticeDecode<Type>::frag8(wp, sp, K, N, col, kbase + 8, grid, w + 8);
      half2 bw[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        bw[i] = __halves2half2(w[2 * i], w[2 * i + 1]);
      }
      uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
      if (xr) {
        a01 = __ldg(reinterpret_cast<const uint4*>(xr + kbase));
        a23 = __ldg(reinterpret_cast<const uint4*>(xr + kbase + 8));
      }
      const unsigned* Bw = reinterpret_cast<const unsigned*>(bw);
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
      SKINNY_LATTICE_MMA_8N8K4(c, A0[0], A0[1], Bw[0], Bw[1]);
      SKINNY_LATTICE_MMA_8N8K4(c, A0[2], A0[3], Bw[2], Bw[3]);
      SKINNY_LATTICE_MMA_8N8K4(c, A1[0], A1[1], Bw[4], Bw[5]);
      SKINNY_LATTICE_MMA_8N8K4(c, A1[2], A1[3], Bw[6], Bw[7]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[warp][row * 32 + qp * 8 + cc] = c[i];
    }
    __syncthreads();
    for (int t = tid; t < 256; t += blockDim.x) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < SPLITK; ++w) v += cs[w][t];
      const int row = t >> 5, cc = t & 31;
      if (row < rows) {
        out[static_cast<int64_t>(beg + base + row) * N + tile * 32 + cc] =
            __float2half_rn(v);
      }
    }
  }
}

void skinny_gguf_moe_lattice_down_sm70(
    torch::Tensor x, torch::Tensor weights, torch::Tensor stats,
    torch::Tensor gids, torch::Tensor goff, torch::Tensor out, int64_t splitk,
    int64_t source_type) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat16 &&
                  x.is_contiguous() && x.dim() == 2,
              "lattice down: x must be contiguous fp16 [S,K]");
  const c10::cuda::CUDAGuard device_guard(x.device());
  for (const auto& t : {weights, stats, gids, goff, out}) {
    TORCH_CHECK(t.device() == x.device(), "lattice down: device mismatch");
  }
  TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == torch::kInt32 &&
                  weights.is_contiguous() && stats.is_cuda() &&
                  (stats.scalar_type() == torch::kInt64 ||
                   stats.scalar_type() == torch::kUInt64) &&
                  stats.is_contiguous() && gids.is_cuda() &&
                  gids.scalar_type() == torch::kInt32 && gids.is_contiguous() &&
                  goff.is_cuda() && goff.scalar_type() == torch::kInt32 &&
                  goff.is_contiguous() && out.is_cuda() &&
                  out.scalar_type() == torch::kFloat16 && out.is_contiguous() &&
                  out.dim() == 2,
              "lattice down: bad tensor types/contiguity");
  TORCH_CHECK(splitk == 4 || splitk == 8 || splitk == 16,
              "lattice down: splitk in {4,8,16}");
  TORCH_CHECK(source_type == 18 || source_type == 21,
              "lattice down: source_type must be 18 or 21");
  const int64_t S = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(out.size(0) == S, "lattice down: out rows mismatch");
  TORCH_CHECK(S > 0 && S <= 65535 && K > 0 && K % 64 == 0 && N % 32 == 0 &&
                  (K / 16) % splitk == 0,
              "lattice down: shape/splitk contract violated");
  const int64_t E = weights.numel() / ((K * N) / 16);
  TORCH_CHECK(E > 0 && weights.numel() == E * K * N / 16 &&
                  stats.numel() == E * (K / 32) * N && weights.size(0) == E,
              "lattice down: weights/stats sizes disagree with E,K,N");
  TORCH_CHECK(goff.size(0) == S + 1 && gids.size(0) >= std::min<int64_t>(S, E),
              "lattice down: compact routing size");
  const dim3 grid(static_cast<unsigned>(N / 32), static_cast<unsigned>(S));
  auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH_LAT_DOWN(Ty, Spv)                                          \
  lattice_down_kernel<Ty, Spv><<<grid, dim3(32 * Spv), 0, stream>>>(    \
      reinterpret_cast<const uint16_t*>(weights.data_ptr<int32_t>()),      \
      reinterpret_cast<const int64_t*>(stats.data_ptr()),                \
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),             \
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),                 \
      gids.data_ptr<int32_t>(), goff.data_ptr<int32_t>(),                \
      static_cast<int>(N), static_cast<int>(K))
#define DISPATCH_DOWN_SPLIT(Ty)         \
  do {                                  \
    if (splitk == 16) LAUNCH_LAT_DOWN(Ty, 16); \
    else if (splitk == 8) LAUNCH_LAT_DOWN(Ty, 8); \
    else LAUNCH_LAT_DOWN(Ty, 4);        \
  } while (0)
  if (source_type == 18) {
    DISPATCH_DOWN_SPLIT(18);
  } else {
    DISPATCH_DOWN_SPLIT(21);
  }
#undef DISPATCH_DOWN_SPLIT
#undef LAUNCH_LAT_DOWN
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void skinny_gguf_moe_lattice_w13_silu_sm70(
    torch::Tensor x, torch::Tensor gweights, torch::Tensor gstats,
    torch::Tensor uweights, torch::Tensor ustats, torch::Tensor perm,
    torch::Tensor gids, torch::Tensor goff, int64_t topk,
    torch::Tensor inter, bool x_slot_major, int64_t num_tokens,
    int64_t splitk, bool out_sorted, int64_t source_type) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat16 &&
                  x.is_contiguous() && x.dim() == 2,
              "lattice w13: x must be contiguous fp16 [T,K]");
  const c10::cuda::CUDAGuard device_guard(x.device());
  for (const auto& t : {gweights, gstats, uweights, ustats, perm, gids, goff,
                        inter}) {
    TORCH_CHECK(t.device() == x.device(), "lattice w13: device mismatch");
  }
  TORCH_CHECK(gweights.is_cuda() && gweights.scalar_type() == torch::kInt32 &&
                  gweights.is_contiguous() &&
                  uweights.is_cuda() && uweights.scalar_type() == torch::kInt32 &&
                  uweights.is_contiguous(),
              "lattice w13: weights must be contiguous int32");
  TORCH_CHECK(gstats.is_cuda() &&
                  (gstats.scalar_type() == torch::kInt64 ||
                   gstats.scalar_type() == torch::kUInt64) &&
                  gstats.is_contiguous() &&
                  ustats.is_cuda() &&
                  (ustats.scalar_type() == torch::kInt64 ||
                   ustats.scalar_type() == torch::kUInt64) &&
                  ustats.is_contiguous(),
              "lattice w13: stats must be contiguous int64");
  TORCH_CHECK(perm.is_cuda() && perm.scalar_type() == torch::kInt32 &&
                  perm.is_contiguous() && gids.is_cuda() &&
                  gids.scalar_type() == torch::kInt32 && gids.is_contiguous() &&
                  goff.is_cuda() && goff.scalar_type() == torch::kInt32 &&
                  goff.is_contiguous(),
              "lattice w13: routing tensors must be contiguous int32");
  TORCH_CHECK(inter.is_cuda() && inter.scalar_type() == torch::kFloat16 &&
                  inter.is_contiguous() && inter.dim() == 2,
              "lattice w13: inter must be contiguous fp16");
  TORCH_CHECK(splitk == 4 || splitk == 8 || splitk == 16,
              "lattice w13: splitk in {4,8,16}");
  TORCH_CHECK(source_type == 18 || source_type == 21,
              "lattice w13: source_type must be 18 or 21");
  const int64_t T = num_tokens, K = x.size(1), N = inter.size(1);
  const int64_t S = T * topk;
  TORCH_CHECK(T > 0 && topk > 0 && topk <= 65535);
  TORCH_CHECK(x.size(0) == (x_slot_major ? S : T),
              "lattice w13: x rows mismatch");
  TORCH_CHECK(inter.size(0) == S, "lattice w13: inter rows mismatch");
  TORCH_CHECK(K % 64 == 0 && (K / 16) % splitk == 0 && N % 32 == 0,
              "lattice w13: K%64, (K/16)%splitk, N%32 required");
  TORCH_CHECK(gweights.numel() == uweights.numel(),
              "lattice w13: gate/up weight sizes differ");
  const int64_t E = gweights.numel() / ((K * N) / 16);
  TORCH_CHECK(E > 0 && gweights.numel() == E * K * N / 16 &&
                  gstats.numel() == E * (K / 32) * N &&
                  ustats.numel() == E * (K / 32) * N &&
                  gweights.size(0) == E,
              "lattice w13: weight/stats sizes disagree with E,K,N");
  TORCH_CHECK(gids.size(0) >= std::min<int64_t>(S, E) &&
                  goff.size(0) == S + 1 && perm.size(0) == S,
              "lattice w13: compact routing size");
  TORCH_CHECK(S <= 65535, "lattice w13: slots exceed CUDA grid y limit");
  const dim3 grid(static_cast<unsigned>(N / 32), static_cast<unsigned>(S));
  auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH_LAT(Ty, Spv)                                               \
  lattice_w13_silu_kernel<Ty, Spv><<<grid, dim3(32 * Spv), 0, stream>>>(  \
      reinterpret_cast<const uint16_t*>(gweights.data_ptr<int32_t>()),     \
      reinterpret_cast<const int64_t*>(gstats.data_ptr()),               \
      reinterpret_cast<const uint16_t*>(uweights.data_ptr<int32_t>()),   \
      reinterpret_cast<const int64_t*>(ustats.data_ptr()),               \
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),              \
      reinterpret_cast<half*>(inter.data_ptr<at::Half>()),               \
      perm.data_ptr<int32_t>(), gids.data_ptr<int32_t>(),                \
      goff.data_ptr<int32_t>(), static_cast<int>(N), static_cast<int>(K),\
      static_cast<int>(topk), static_cast<int>(x_slot_major),            \
      static_cast<int>(out_sorted))
#define DISPATCH_SPLIT(Ty)                                \
  do {                                                    \
    if (splitk == 16) LAUNCH_LAT(Ty, 16);                 \
    else if (splitk == 8) LAUNCH_LAT(Ty, 8);              \
    else LAUNCH_LAT(Ty, 4);                               \
  } while (0)
  if (source_type == 18) {
    DISPATCH_SPLIT(18);
  } else {
    DISPATCH_SPLIT(21);
  }
#undef DISPATCH_SPLIT
#undef LAUNCH_LAT
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace gguf_skinny_lattice_sm70
