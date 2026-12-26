// Qwen4 dense affine GGUF GEMV (SM70) on TurboMind prepared weight layout.
// Supports source types Q8_0 (bits=8, group=32) and Q5_K (bits=5, group=32):
//   codes: int32 tensor raw bytes, N-tiled by 32 columns:
//          bits8 [N/32][K/8][32 n][8 bytes]; bits5 [N/32][K/8][32 n][4 bytes]
//   stats: bits8 int32 [K/32,Npad] half2(scale,min);
//          bits5 int64 [K/32,Npad] low32 half2(scale,min), high32 32 high bits.
// Each thread owns one output column n and splits K groups across blockDim.y.
// Activations are loaded as 16B vectors (8 k) and broadcast across n via the
// read-only cache; weights are dequantized linearly in FP32 and reduced FP32.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace gguf_skinny_affine_sm70 {

__device__ __forceinline__ int prepared_k_pos8(int pos) {
  static constexpr int kOrder[8] = {0, 2, 1, 3, 4, 6, 5, 7};
  return kOrder[pos];
}

__device__ __forceinline__ int prepared_k_pos4(int pos) {
  static constexpr int kOrder[8] = {0, 2, 4, 6, 1, 3, 5, 7};
  return kOrder[pos];
}

template <int M, int BITS>
__global__ __launch_bounds__(512) void affine_gemv_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ wraw,
    const void* __restrict__ stats_raw, half* __restrict__ out, int K,
    int Npad, int Nlogical, int out_stride, int groups) {
  static_assert(BITS == 8 || BITS == 5, "supported affine bits: 8 or 5");
  const int bn = blockDim.x;
  const int lane = threadIdx.x;   // n offset inside this block tile
  const int warp = threadIdx.y;   // K-split slice
  const int warps_k = blockDim.y;
  const int g_count = groups / warps_k;
  const int g_begin = warp * g_count;
  const int g_end = g_begin + g_count;

  const int blocks_per_32 = 32 / bn;
  const int tile32 = blockIdx.x / blocks_per_32;
  const int subblk = blockIdx.x - tile32 * blocks_per_32;
  const int n_in_32 = subblk * bn + lane;
  const int n = tile32 * 32 + n_in_32;
  const uint8_t* tile_w =
      wraw + (size_t)tile32 * (BITS == 8 ? (size_t)32 * K
                                         : (size_t)16 * K);

  extern __shared__ float red[];
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.0f;

  for (int g = g_begin; g < g_end; ++g) {
    float d, mn;
    unsigned int high = 0;
    if constexpr (BITS == 8) {
      const int s = reinterpret_cast<const int*>(stats_raw)[(size_t)g * Npad + n];
      const float2 sm = __half22float2(*reinterpret_cast<const half2*>(&s));
      d = sm.x;
      mn = sm.y;
    } else {
      const int64_t s =
          reinterpret_cast<const int64_t*>(stats_raw)[(size_t)g * Npad + n];
      const unsigned int lo = static_cast<unsigned int>(s);
      const float2 sm = __half22float2(*reinterpret_cast<const half2*>(&lo));
      d = sm.x;
      mn = sm.y;
      high = static_cast<unsigned int>(static_cast<uint64_t>(s) >> 32);
    }

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int kg = g * 4 + sub;
      int codes[8];
      if constexpr (BITS == 8) {
        const uint8_t* p = tile_w + ((size_t)kg * 32 + n_in_32) * 8;
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        const unsigned int words[2] = {v.x, v.y};
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const int byte = (words[p >> 2] >> (8 * (p & 3))) & 0xff;
          codes[prepared_k_pos8(p)] = byte;
        }
      } else {
        const unsigned int word =
            *reinterpret_cast<const unsigned int*>(
                tile_w + ((size_t)kg * 32 + n_in_32) * 4);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const int kl = prepared_k_pos4(p);
          const int nib = (word >> (4 * p)) & 0xf;
          const int bit = sub * 8 + kl;
          codes[kl] = nib | static_cast<int>((high >> bit) & 1u) << 4;
        }
      }
      float wv[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        wv[k] = fmaf(static_cast<float>(codes[k]), d, mn);
      }
      const int kk0 = g * 32 + sub * 8;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 raw =
            __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K + kk0));
        const unsigned int words[4] = {raw.x, raw.y, raw.z, raw.w};
        float a = acc[m];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(*reinterpret_cast<const half2*>(&words[j]));
          a = fmaf(wv[2 * j], f.x, a);
          a = fmaf(wv[2 * j + 1], f.y, a);
        }
        acc[m] = a;
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M; ++m)
    red[(warp * M + m) * bn + lane] = acc[m];
  __syncthreads();

  const int block_threads = bn * warps_k;
  for (int idx = threadIdx.y * bn + threadIdx.x; idx < M * bn;
       idx += block_threads) {
    const int m = idx / bn;
    const int nl = idx - m * bn;
    float sum = 0.0f;
    for (int w = 0; w < warps_k; ++w)
      sum += red[(w * M + m) * bn + nl];
    const int gn = tile32 * 32 + subblk * bn + nl;
    if (gn < Nlogical) {
      out[(size_t)m * out_stride + gn] = __float2half_rn(sum);
    }
  }
}


// C=2 output columns per thread variant for M=5: shares x loads/conversions
// between two adjacent N columns and vector-loads both packed weight words.
template <int BITS>
__global__ __launch_bounds__(256) void affine_gemv_c2_m5_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ wraw,
    const void* __restrict__ stats_raw, half* __restrict__ out, int K,
    int Npad, int Nlogical, int out_stride, int groups) {
  static_assert(BITS == 8 || BITS == 5, "supported affine bits: 8 or 5");
  const int bn = blockDim.x;
  const int cols = 2 * bn;
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int warps_k = blockDim.y;
  const int g_count = groups / warps_k;
  const int g_begin = warp * g_count;
  const int g_end = g_begin + g_count;

  const int blocks_per_32 = 32 / cols;
  const int tile32 = blockIdx.x / blocks_per_32;
  const int subblk = blockIdx.x - tile32 * blocks_per_32;
  const int n0_in_32 = subblk * cols + 2 * lane;
  const int n0 = tile32 * 32 + n0_in_32;
  const uint8_t* tile_w =
      wraw + (size_t)tile32 * (BITS == 8 ? (size_t)32 * K
                                         : (size_t)16 * K);

  extern __shared__ float red[];
  float acc0[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
  float acc1[5] = {0.f, 0.f, 0.f, 0.f, 0.f};

  for (int g = g_begin; g < g_end; ++g) {
    float d0, mn0, d1, mn1;
    unsigned int high0 = 0, high1 = 0;
    if constexpr (BITS == 8) {
      const int* st = reinterpret_cast<const int*>(stats_raw);
      const int s0 = st[(size_t)g * Npad + n0];
      const int s1 = st[(size_t)g * Npad + n0 + 1];
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(&s0));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(&s1));
      d0 = a.x; mn0 = a.y; d1 = b.x; mn1 = b.y;
    } else {
      const int64_t* st = reinterpret_cast<const int64_t*>(stats_raw);
      const int64_t s0 = st[(size_t)g * Npad + n0];
      const int64_t s1 = st[(size_t)g * Npad + n0 + 1];
      const int4 v = {static_cast<int>(s0), static_cast<int>(s0 >> 32),
                      static_cast<int>(s1), static_cast<int>(s1 >> 32)};
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(&v.z));
      d0 = a.x; mn0 = a.y; d1 = b.x; mn1 = b.y;
      high0 = static_cast<unsigned int>(v.y);
      high1 = static_cast<unsigned int>(v.w);
    }

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int kg = g * 4 + sub;
      int c0[8], c1[8];
      if constexpr (BITS == 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(
            tile_w + ((size_t)kg * 32 + n0_in_32) * 8);
        const unsigned int w0[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
          int* dst = ci == 0 ? c0 : c1;
#pragma unroll
          for (int p = 0; p < 8; ++p) {
            const int byte = (w0[ci * 2 + (p >> 2)] >> (8 * (p & 3))) & 0xff;
            dst[prepared_k_pos8(p)] = byte;
          }
        }
      } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(
            tile_w + ((size_t)kg * 32 + n0_in_32) * 4);
        const unsigned int w0[2] = {raw.x, raw.y};
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
          int* dst = ci == 0 ? c0 : c1;
          const unsigned int hi = ci == 0 ? high0 : high1;
#pragma unroll
          for (int p = 0; p < 8; ++p) {
            const int kl = prepared_k_pos4(p);
            const int nib = (w0[ci] >> (4 * p)) & 0xf;
            const int bit = sub * 8 + kl;
            dst[kl] = nib | static_cast<int>((hi >> bit) & 1u) << 4;
          }
        }
      }
      float w0[8], w1[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        w0[k] = fmaf(static_cast<float>(c0[k]), d0, mn0);
        w1[k] = fmaf(static_cast<float>(c1[k]), d1, mn1);
      }
      const int kk0 = g * 32 + sub * 8;
#pragma unroll
      for (int m = 0; m < 5; ++m) {
        const uint4 xr =
            __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K + kk0));
        const unsigned int words[4] = {xr.x, xr.y, xr.z, xr.w};
        float a0 = acc0[m], a1 = acc1[m];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f =
              __half22float2(*reinterpret_cast<const half2*>(&words[j]));
          a0 = fmaf(w0[2 * j], f.x, a0);
          a0 = fmaf(w0[2 * j + 1], f.y, a0);
          a1 = fmaf(w1[2 * j], f.x, a1);
          a1 = fmaf(w1[2 * j + 1], f.y, a1);
        }
        acc0[m] = a0;
        acc1[m] = a1;
      }
    }
  }

#pragma unroll
  for (int m = 0; m < 5; ++m) {
    red[(warp * 5 + m) * cols + 2 * lane] = acc0[m];
    red[(warp * 5 + m) * cols + 2 * lane + 1] = acc1[m];
  }
  __syncthreads();
  const int block_threads = bn * warps_k;
  for (int idx = threadIdx.y * bn + threadIdx.x; idx < 5 * cols;
       idx += block_threads) {
    const int m = idx / cols;
    const int nl = idx - m * cols;
    float sum = 0.0f;
    for (int w = 0; w < warps_k; ++w)
      sum += red[(w * 5 + m) * cols + nl];
    const int gn = tile32 * 32 + subblk * cols + nl;
    if (gn < Nlogical) out[(size_t)m * out_stride + gn] = __float2half_rn(sum);
  }
}

void launch_affine_gemv_sm70(const torch::Tensor& x,
                             const torch::Tensor& codes,
                             const torch::Tensor& stats, int64_t bits,
                             int64_t group_size, torch::Tensor& out,
                             int64_t out_stride) {
  TORCH_CHECK(x.is_cuda() && codes.is_cuda() && stats.is_cuda() && out.is_cuda(),
              "dense_affine: CUDA tensors required");
  TORCH_CHECK(x.dtype() == torch::kHalf && x.is_contiguous() && x.dim() == 2,
              "dense_affine: x must be contiguous fp16 [M,K]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "dense_affine: x must be 16B aligned");
  TORCH_CHECK(codes.dtype() == torch::kInt && codes.is_contiguous() &&
                  codes.dim() == 2,
              "dense_affine: prepared codes must be contiguous int32");
  TORCH_CHECK(stats.dim() == 2 && stats.is_contiguous() &&
                  stats.device() == x.device(),
              "dense_affine: stats must be contiguous 2D");
  TORCH_CHECK(group_size == 32, "dense_affine: group_size must be 32");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  TORCH_CHECK(M >= 1 && M <= 10, "dense_affine: M in 1..10");
  const int groups = static_cast<int>(stats.size(0));
  const int Npad = static_cast<int>(stats.size(1));
  TORCH_CHECK(K == groups * 32 && groups >= 8,
              "dense_affine: K must be a multiple of 256");
  TORCH_CHECK(Npad % 32 == 0 && out.dim() == 2 && out.size(0) == M &&
                  out.dtype() == torch::kHalf && out.is_cuda() &&
                  out.stride(1) == 1 && out.stride(0) >= out.size(1) &&
                  out.size(1) > 0 && out.size(1) <= Npad,
              "dense_affine: bad output layout");
  const int logical_n = static_cast<int>(out.size(1));
  TORCH_CHECK(bits == 8 || bits == 5, "dense_affine: bits must be 8 or 5");
  const int64_t raw_bytes = codes.numel() * 4;
  if (bits == 8) {
    TORCH_CHECK(stats.dtype() == torch::kInt &&
                    raw_bytes == (int64_t)K * Npad,
                "dense_affine: Q8_0 codes/stats layout mismatch");
  } else {
    TORCH_CHECK(stats.dtype() == torch::kLong &&
                    raw_bytes == (int64_t)K * Npad / 2,
                "dense_affine: Q5_K codes/stats layout mismatch");
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  if (M == 5 && Npad >= 2048) {
    int wk = 32;
    while (wk > 1 && groups % wk != 0) wk >>= 1;
    const dim3 grid(Npad / 16);
    const dim3 block(8, wk);
    const size_t shmem = (size_t)wk * 5 * 16 * sizeof(float);
    const half* xp2 = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    const uint8_t* wp2 =
        reinterpret_cast<const uint8_t*>(codes.data_ptr<int>());
    const void* sp2 = stats.data_ptr();
    half* op2 = reinterpret_cast<half*>(out.data_ptr<at::Half>());
    if (bits == 8) {
      affine_gemv_c2_m5_kernel<8><<<grid, block, shmem, stream>>>(
          xp2, wp2, sp2, op2, K, Npad, logical_n, (int)out_stride, groups);
    } else {
      affine_gemv_c2_m5_kernel<5><<<grid, block, shmem, stream>>>(
          xp2, wp2, sp2, op2, K, Npad, logical_n, (int)out_stride, groups);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  // Pick tiling: at least ~64 blocks across SMs, <=512 threads/block, and
  // share K across all groups when they fit.
  int max_bn = 32;
  if (Npad / max_bn < 64) max_bn = Npad / 64;
  if (max_bn > 512 / groups) max_bn = 512 / groups;
  int bn = 1;
  while (bn * 2 <= max_bn) bn *= 2;
  int warps_k = groups;
  if (warps_k > 512 / bn) {
    int cap = 512 / bn;
    int w = cap;
    while (groups % w != 0) --w;
    warps_k = w;
  }
  const dim3 grid(Npad / bn);
  const dim3 block(bn, warps_k);
  const size_t shmem = (size_t)bn * warps_k * M * sizeof(float);
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const uint8_t* wp = reinterpret_cast<const uint8_t*>(codes.data_ptr<int>());
  const void* sp = stats.data_ptr();
  half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
#define LAUNCH_AFFINE(MV, BV)                                              \
  affine_gemv_kernel<MV, BV><<<grid, block, shmem, stream>>>(              \
      xp, wp, sp, op, K, Npad, logical_n, (int)out_stride, groups)
#define LAUNCH_AFFINE_M(BV)                                                \
  switch (M) {                                                             \
    case 1: LAUNCH_AFFINE(1, BV); break;                                   \
    case 2: LAUNCH_AFFINE(2, BV); break;                                   \
    case 3: LAUNCH_AFFINE(3, BV); break;                                   \
    case 4: LAUNCH_AFFINE(4, BV); break;                                   \
    case 5: LAUNCH_AFFINE(5, BV); break;                                   \
    case 6: LAUNCH_AFFINE(6, BV); break;                                   \
    case 7: LAUNCH_AFFINE(7, BV); break;                                   \
    case 8: LAUNCH_AFFINE(8, BV); break;                                   \
    case 9: LAUNCH_AFFINE(9, BV); break;                                   \
    case 10: LAUNCH_AFFINE(10, BV); break;                                 \
  }
  if (bits == 8) {
    LAUNCH_AFFINE_M(8);
  } else {
    LAUNCH_AFFINE_M(5);
  }
#undef LAUNCH_AFFINE_M
#undef LAUNCH_AFFINE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor skinny_gguf_affine_gemv_sm70(torch::Tensor x,
                                           torch::Tensor codes,
                                           torch::Tensor stats, int64_t bits,
                                           int64_t group_size,
                                           int64_t logical_n) {
  auto out = torch::empty({x.size(0), logical_n}, x.options());
  launch_affine_gemv_sm70(x, codes, stats, bits, group_size, out,
                          out.stride(0));
  return out;
}

void skinny_gguf_affine_gemv_out_sm70(torch::Tensor out, torch::Tensor x,
                                      torch::Tensor codes, torch::Tensor stats,
                                      int64_t bits, int64_t group_size) {
  launch_affine_gemv_sm70(x, codes, stats, bits, group_size, out,
                          out.stride(0));
}

}  // namespace gguf_skinny_affine_sm70
