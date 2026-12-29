// Qwen4 dense affine GGUF projection (SM70) on the TurboMind prepared weight layout,
// tensor-core version for M <= 16 (ext v0.23.0, patch 26).
//
// Same storage as skinny_gguf_affine_sm70.cuh, nothing else is prepared:
//   codes: int32 tensor raw bytes, N-tiled by 32 output rows:
//          bits8 [N/32][K/8][32 n][8 bytes]; bits5 [N/32][K/8][32 n][4 bytes]
//   stats: bits8 int32 [K/32,Npad] half2(scale,min);
//          bits5 int64 [K/32,Npad] low32 half2(scale,min), high32 = bit i of code k=i.
//   weight(n, k) = code(n, k) * scale(n, k/32) + min(n, k/32)
//   byte p of an 8-k chunk holds k = {0,2,1,3,4,6,5,7}[p] (bits8);
//   nibble p holds k = 2*(p&3) + (p>>2) (bits5).
//
// One warp = one 32-row tile; a thread owns one output row (it is the A row of its
// mma.m8n8k4 quadrant) and streams that row's codes, dequantizing to fp16 fragments
// for the tensor core while x (<= 16 rows) sits in shared memory. A block covers 4
// row tiles of one K chunk; the 4 warps split the chunk and reduce through shared
// memory, so there is no split-K epilogue kernel. The row is laid out so that the 32
// lanes of a warp read 256 contiguous bytes per chunk: fully coalesced.
//
// Why: at M in 6..16 the engine sent these shapes to TurboMind's dequant GEMM; for
// N = 2048 that kernel only gets 16 CTAs (CTA_N = 128) and runs at ~2x the HBM floor
// (21.4us for a 4.7 MB weight under the 150 W cap). M does not matter here: every
// weight is read once and fed to all token rows.
//
// Numerics: codes and coefficients are exact in fp16 (code + 1024 magic, subtract
// 1024, one fma by scale with min), so the only rounding is one fp16 rounding of
// each weight (relative 2^-11) plus the fp32 accumulate and the final fp16 store.
#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <mutex>

namespace gguf_skinny_affine_wmma_sm70 {

constexpr int kWarps = 16;  // 512 threads per block, one per SM
constexpr int kMaxM = 16;

__device__ __forceinline__ void mma_884(float (&c)[8], unsigned a01, unsigned a23,
                                        unsigned b01, unsigned b23) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a01), "r"(a23), "r"(b01), "r"(b23));
}

__device__ __forceinline__ unsigned h2_sub_1024(unsigned v) {
  const unsigned k1024 = 0x64006400u;  // (1024.0h, 1024.0h)
  unsigned r;
  asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(v), "r"(k1024));
  return r;
}

// (code, code) as half2 -> (code * d + mn, code * d + mn)
__device__ __forceinline__ unsigned h2_affine(unsigned code2, unsigned d2, unsigned mn2) {
  unsigned r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(code2), "r"(d2), "r"(mn2));
  return r;
}

// bits8: one word = bytes p0..p3 (or p4..p7) of the row. (k0,k1) = (p0,p2) and
// (k2,k3) = (p1,p3); the second word gives (k4,k5) and (k6,k7) the same way.
__device__ __forceinline__ void dq8(unsigned w, unsigned d2, unsigned mn2,
                                    unsigned& a01, unsigned& a23) {
  const unsigned kMagic = 0x64006400u;  // (1024.0h, 1024.0h)
  a01 = h2_affine(h2_sub_1024(__byte_perm(w, kMagic, 0x7250u)), d2, mn2);
  a23 = h2_affine(h2_sub_1024(__byte_perm(w, kMagic, 0x7351u)), d2, mn2);
}

// bits5, one 4-byte word of an 8-k chunk: nibble p (byte p/2, low/high half) is
// k = 2*(p&3) + (p>>2), i.e. byte j holds k {0,4,1,5}[j] in its low nibble and
// k {2,6,3,7}[j] in its high one. t8 bit i is the fifth bit of k i.
// Tile KS (0..3) covers k 4*KS .. 4*KS+3: a01 = low nibbles, a23 = high nibbles
// of byte 2*(KS&1) and 2*(KS&1)+2, each with its fifth bit moved to bit 4.
template <int KS>
__device__ __forceinline__ void dq5(unsigned w, unsigned t8, unsigned d2, unsigned mn2,
                                    unsigned& a01, unsigned& a23) {
  const unsigned kMagic = 0x64006400u;  // (1024.0h, 1024.0h)
  const unsigned sel = (KS & 1) ? 0x7351u : 0x7250u;  // (byte 1, byte 3) : (byte 0, byte 2)
  unsigned e01, e23;
  if constexpr ((KS & 1) == 0) {
    e01 = ((t8 & 0x01u) << 4) | ((t8 & 0x02u) << 19);   // k0 -> bit 4, k1 -> bit 20
    e23 = ((t8 & 0x04u) << 2) | ((t8 & 0x08u) << 17);   // k2 -> bit 4, k3 -> bit 20
  } else {
    e01 = ((t8 & 0x10u) << 8) | ((t8 & 0x20u) << 23);   // k4 -> bit 12, k5 -> bit 28
    e23 = ((t8 & 0x40u) << 6) | ((t8 & 0x80u) << 21);   // k6 -> bit 12, k7 -> bit 28
  }
  a01 = h2_affine(h2_sub_1024(__byte_perm((w & 0x0F0F0F0Fu) | e01, kMagic, sel)), d2, mn2);
  a23 = h2_affine(h2_sub_1024(__byte_perm(((w >> 4) & 0x0F0F0F0Fu) | e23, kMagic, sel)), d2, mn2);
}

template <int BITS>
struct Grp {                       // one 32-k group of the thread's row
  unsigned w[8];                   // bits8: 8 words (32 B) = 32 k; bits5: the first 4 words (16 B) = 32 k
  uint64_t st;
};

constexpr int kMaxGrp = 4;       // 32-k groups per warp: K <= 16 warps * 4 * 32 = 2048

// One block (16 warps) per 32-row tile covers all of K: warp w streams groups
// w, w+16, w+32, ... of its 32 rows and issues every weight load of all its
// groups before the first mma, so the memory system has the whole tile request
// in flight at once. x (<= 16 rows, <= 64 KB) is staged once into shared memory
// with 16 B of pad per row (the 8 token columns a warp reads at once then land
// on distinct banks: one wavefront per LDS; from global they were 8). The 16
// partial sums are reduced through that same shared memory at the end, so
// nothing is written to `out` before the full dot product is known: no split-K
// epilogue and no extra memory.
// bits5: a row has only 4 B per 8-k chunk, so a lane reads 16 B at once (rows
// 4*(lane&7)..+3 of chunk lane>>3) and the warp transposes them through 512 B
// of warp-private shared memory: 4x the bytes in flight per thread.
template <int BITS, int OCT>
__global__ __launch_bounds__(32 * kWarps) void affine_wmma_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ wraw,
    const void* __restrict__ stats_raw, half* __restrict__ out, int K, int out_stride,
    int Npad, int Nlogical, int M, int groups_total) {
  static_assert(BITS == 8 || BITS == 5, "affine wmma: bits 8 or 5");
  static_assert(kWarps * kMaxGrp * 32 == 2048, "");
  const int kRowHalfs = K + 8;          // staged x row stride (halfs): K + 16 B pad (keeps 16 B alignment)
  extern __shared__ __align__(16) unsigned char smem[];
  half* const sx = reinterpret_cast<half*>(smem);                 // [kMaxM][K + 4]
  unsigned* const wbuf = reinterpret_cast<unsigned*>(smem + kMaxM * kRowHalfs * 2);  // bits5: [kWarps][128]
  float* const red = reinterpret_cast<float*>(smem);              // after the mmas: [warp][token][row]
  constexpr int kRedStride = kMaxM * 32 + 1;                      // +1 per warp: conflict-free sums
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q = (lane >> 2) & 3, c = lane & 3, high = lane >> 4;
  const int col = c + 4 * high;  // token column inside the octet; also this thread's row in the 8-row quadrant
  const int tile = blockIdx.x;
  const int r32 = q * 8 + col;               // row inside the 32-row tile
  const int n = tile * 32 + r32;
  const uint8_t* wt = wraw + static_cast<size_t>(tile) * ((BITS == 8 ? 32 : 16) * static_cast<size_t>(K));

  const auto load_stats = [&](int ga, uint64_t& st) {
    st = ga < groups_total
             ? static_cast<uint64_t>(
                   __ldg(reinterpret_cast<const int*>(stats_raw) + (size_t)ga * Npad + n))
             : 0ull;
    if constexpr (BITS == 5)
      st = ga < groups_total
               ? __ldg(reinterpret_cast<const uint64_t*>(stats_raw) + (size_t)ga * Npad + n)
               : 0ull;
  };

  // ---- issue every global read of the tile before anything waits on it ----
  Grp<BITS> ring[kMaxGrp];
  const auto grp = [&](int i) { return warp + i * kWarps; };  // absolute group i of this warp
  if constexpr (BITS == 8) {
#pragma unroll
    for (int i = 0; i < kMaxGrp; ++i) {
      // chunk kg = 4 * group + sub is [kg][32 n][8 B]: the 32 lanes read 256 contiguous bytes
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        uint2 v = make_uint2(0u, 0u);
        if (grp(i) < groups_total)
          v = __ldg(reinterpret_cast<const uint2*>(wt + (size_t)(4 * grp(i) + sub) * 256 + r32 * 8));
        ring[i].w[2 * sub] = v.x;
        ring[i].w[2 * sub + 1] = v.y;
      }
      load_stats(grp(i), ring[i].st);
    }
  } else {
    uint4 v[kMaxGrp];
#pragma unroll
    for (int i = 0; i < kMaxGrp; ++i) {  // 16 B: rows 4*(lane&7)..+3 of chunk (lane>>3)
      v[i] = make_uint4(0u, 0u, 0u, 0u);
      if (grp(i) < groups_total)
        v[i] = __ldg(reinterpret_cast<const uint4*>(
            wt + (size_t)(4 * grp(i) + (lane >> 3)) * 128 + (lane & 7) * 16));
      load_stats(grp(i), ring[i].st);
    }
    unsigned* wb = wbuf + warp * 128;  // [chunk][row]
#pragma unroll
    for (int i = 0; i < kMaxGrp; ++i) {
      reinterpret_cast<uint4*>(wb + (lane >> 3) * 32 + (lane & 7) * 4)[0] = v[i];
      __syncwarp();
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) ring[i].w[sub] = wb[sub * 32 + r32];
      __syncwarp();
    }
  }
  // x -> shared, 16 B at a time (rows >= M are never read)
  for (int i = tid; i < M * (K / 8); i += 32 * kWarps) {
    const int m = i / (K / 8), u = i - m * (K / 8);
    *reinterpret_cast<uint4*>(sx + m * kRowHalfs + u * 8) =
        __ldg(reinterpret_cast<const uint4*>(x + m * K + u * 8));
  }
  __syncthreads();

  float acc[OCT][8];
#pragma unroll
  for (int o = 0; o < OCT; ++o)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[o][i] = 0.f;

#pragma unroll
  for (int i = 0; i < kMaxGrp; ++i) {
    const int ga = grp(i);
    if (ga >= groups_total) break;  // warp-uniform
    const Grp<BITS>& W = ring[i];
    const unsigned lo = static_cast<unsigned>(W.st);
    const unsigned d2 = (lo & 0xFFFFu) * 0x10001u;
    const unsigned mn2 = (lo >> 16) * 0x10001u;
#pragma unroll
    for (int T = 0; T < 2; ++T) {   // two 16-k tiles per group
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        unsigned a01, a23;
        if constexpr (BITS == 8) {
          dq8(W.w[4 * T + ks], d2, mn2, a01, a23);  // word = 2 * chunk + (ks % 2)
        } else {
          const int sub = 2 * T + (ks >> 1);  // 8-k chunk of the group
          const unsigned t8 = static_cast<unsigned>(W.st >> (32 + 8 * sub));
          if (ks == 0) dq5<0>(W.w[sub], t8, d2, mn2, a01, a23);
          else if (ks == 1) dq5<1>(W.w[sub], t8, d2, mn2, a01, a23);
          else if (ks == 2) dq5<2>(W.w[sub], t8, d2, mn2, a01, a23);
          else dq5<3>(W.w[sub], t8, d2, mn2, a01, a23);
        }
#pragma unroll
        for (int o = 0; o < OCT; ++o) {
          const int cc = col + 8 * o;  // token row
          unsigned b01 = 0u, b23 = 0u;
          if (cc < M) {
            const uint2 bb = *reinterpret_cast<const uint2*>(  // x[cc][4 k], 8 B aligned
                sx + cc * kRowHalfs + ga * 32 + T * 16 + ks * 4);
            b01 = bb.x;
            b23 = bb.y;
          }
          mma_884(acc[o], a01, a23, b01, b23);
        }
      }
    }
  }

  // Sum the 16 K-slices through shared memory (x is no longer needed); one thread per (token, row).
  __syncthreads();
#pragma unroll
  for (int o = 0; o < OCT; ++o)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int token = o * 8 + (i & 4) + (c & 2) + (i & 1);
      const int ro = q * 8 + (c & 1) + 4 * high + (i & 2);
      red[warp * kRedStride + token * 32 + ro] = acc[o][i];
    }
  __syncthreads();
  {
    const int token = tid >> 5, ro = tid & 31, row = tile * 32 + ro;
    if (token < M && row < Nlogical) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) sum += red[w * kRedStride + token * 32 + ro];
      out[static_cast<size_t>(token) * out_stride + row] = __float2half_rn(sum);
    }
  }
}

namespace detail {

void check_args(const torch::Tensor& x, const torch::Tensor& codes,
                const torch::Tensor& stats, int64_t bits, int64_t group_size,
                const char* who) {
  TORCH_CHECK(x.is_cuda() && codes.is_cuda() && stats.is_cuda(), who, ": CUDA tensors required");
  TORCH_CHECK(x.scalar_type() == torch::kHalf && x.is_contiguous() && x.dim() == 2, who,
              ": x must be contiguous fp16 [M,K]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, who, ": x must be 16B aligned");
  TORCH_CHECK(codes.dtype() == torch::kInt && codes.is_contiguous() && codes.dim() == 2, who,
              ": prepared codes must be contiguous int32");
  TORCH_CHECK(stats.dim() == 2 && stats.is_contiguous() && stats.device() == x.device(), who,
              ": stats must be contiguous 2D on the x device");
  TORCH_CHECK(group_size == 32, who, ": group_size must be 32");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int groups = static_cast<int>(stats.size(0));
  const int Npad = static_cast<int>(stats.size(1));
  TORCH_CHECK(M >= 1 && M <= kMaxM, who, ": M in 1..16");
  TORCH_CHECK(K >= 32 && K % 32 == 0 && groups * 32 == K, who, ": K must be a multiple of 32");
  TORCH_CHECK(K <= kWarps * kMaxGrp * 32, who, ": K must not exceed 2048");
  TORCH_CHECK(Npad >= 32 && Npad % 32 == 0, who, ": Npad must be a multiple of 32");
  if (bits == 8) {
    TORCH_CHECK(stats.scalar_type() == torch::kInt && codes.numel() * 4 == static_cast<int64_t>(K) * Npad,
                who, ": bits=8 needs int32 stats [K/32,Npad] and K*Npad code bytes");
  } else {
    TORCH_CHECK(bits == 5, who, ": bits must be 8 or 5");
    TORCH_CHECK(stats.scalar_type() == torch::kLong && codes.numel() * 4 == static_cast<int64_t>(K) * Npad / 2,
                who, ": bits=5 needs int64 stats [K/32,Npad] and K*Npad/2 code bytes");
  }
}

template <int BITS, int OCT>
void launch(const half* xp, const uint8_t* cp, const void* sp, half* op, int M, int K,
            int out_stride, int Npad, int Nlogical, cudaStream_t stream) {
  static std::once_flag once;  // the x tile exceeds the 48 KB default for K > 1520
  static size_t max_smem = 0;
  std::call_once(once, [] {
    max_smem = std::max(static_cast<size_t>(kMaxM) * (2048 + 16) * 2 + (BITS == 5 ? kWarps * 512 : 0),
                        static_cast<size_t>(kWarps) * (kMaxM * 32 + 1) * 4);  // x tile + warp buffers, or the reduction
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        affine_wmma_kernel<BITS, OCT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(max_smem)));
  });
  const size_t smem = std::max(static_cast<size_t>(kMaxM) * (K + 16) * 2 + (BITS == 5 ? kWarps * 512 : 0),
                               static_cast<size_t>(kWarps) * (kMaxM * 32 + 1) * 4);
  TORCH_CHECK(smem <= max_smem, "affine wmma: unexpected shared memory size");
  affine_wmma_kernel<BITS, OCT><<<Npad / 32, 32 * kWarps, smem, stream>>>(
      xp, cp, sp, op, K, out_stride, Npad, Nlogical, M, K / 32);
}

template <int BITS>
void launch_oct(const half* xp, const uint8_t* cp, const void* sp, half* op, int M, int K,
                int out_stride, int Npad, int Nlogical, cudaStream_t stream) {
  if (M <= 8)
    launch<BITS, 1>(xp, cp, sp, op, M, K, out_stride, Npad, Nlogical, stream);
  else
    launch<BITS, 2>(xp, cp, sp, op, M, K, out_stride, Npad, Nlogical, stream);
}

void run(const torch::Tensor& out, const torch::Tensor& x, const torch::Tensor& codes,
         const torch::Tensor& stats, int64_t bits, int64_t group_size, int64_t logical_n) {
  check_args(x, codes, stats, bits, group_size, "affine wmma");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kHalf && out.dim() == 2 &&
                  out.stride(1) == 1 && out.size(0) == x.size(0) &&
                  out.stride(0) >= logical_n,
              "affine wmma: out must be fp16 [M, >=logical_n] with unit row stride");
  TORCH_CHECK(logical_n >= 1 && logical_n <= stats.size(1), "affine wmma: logical_n out of range");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int Npad = static_cast<int>(stats.size(1));
  auto stream = at::cuda::getCurrentCUDAStream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const uint8_t* cp = reinterpret_cast<const uint8_t*>(codes.data_ptr<int>());
  const void* sp = stats.data_ptr();
  half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  const int os = static_cast<int>(out.stride(0));
  const int nl = static_cast<int>(logical_n);
  if (bits == 8) launch_oct<8>(xp, cp, sp, op, M, K, os, Npad, nl, stream);
  else launch_oct<5>(xp, cp, sp, op, M, K, os, Npad, nl, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace detail

// out[m, n] = sum_k x[m, k] * w[n, k] for n < logical_n, written with out's row stride.
void skinny_gguf_affine_wmma_out_sm70(torch::Tensor out, torch::Tensor x,
                                      torch::Tensor codes, torch::Tensor stats,
                                      int64_t bits, int64_t group_size) {
  detail::run(out, x, codes, stats, bits, group_size, out.size(1));
}

torch::Tensor skinny_gguf_affine_wmma_sm70(torch::Tensor x, torch::Tensor codes,
                                           torch::Tensor stats, int64_t bits,
                                           int64_t group_size, int64_t logical_n) {
  auto out = torch::empty({x.size(0), logical_n}, x.options());
  detail::run(out, x, codes, stats, bits, group_size, logical_n);
  return out;
}

}  // namespace gguf_skinny_affine_wmma_sm70
