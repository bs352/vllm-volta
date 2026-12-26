// Q8_0 affine GEMV for SM70 using q8_1 activation quantization + dp4a.
// Prepared Q8_0 layout: codes raw unsigned bytes [N/32][K/8][32n][8B],
// byte p in each 8-k group corresponds to k order [0,2,1,3,4,6,5,7];
// stats int32 [K/32,N] half2(scale,min).  w = code*scale + min.
// Decompose code = s + 128 with s = signed byte (code ^ 0x80); w = s*scale + c,
// c = 128*scale + min.  x is quantized per 32-group to signed int8 q8_1
// (x ~= dx*q), laid out in the same byte permutation as the weights, then a
// group dot is dx*(scale*sum(s*q) + c*sum(q)) with dp4a.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace gguf_skinny_affine_q8dp4a_sm70 {

struct __align__(4) Q8Blk {
  half2 ds;   // (dx, 0)
  int qs[8];  // 32 bytes: 4 kg x 2 words, in prepared byte order
};

__device__ __forceinline__ int j8_kpos(int p) {
  static constexpr int o[8] = {0, 2, 1, 3, 4, 6, 5, 7};
  return o[p];
}

__global__ __launch_bounds__(256) void q8dp4a_m5_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ wraw,
    const void* __restrict__ stats_raw, half* __restrict__ out, int K,
    int Npad, int Nlogical, int out_stride, int groups) {
  const int tx = threadIdx.x;              // 0..7 (pairs of N columns)
  const int ty = threadIdx.y;              // 0..wk-1 K-split
  const int tid = ty * 8 + tx;
  const int nthreads = blockDim.x * blockDim.y;
  const int nwarps = nthreads >> 5;
  const int cols = 16;                     // 8 threads x 2 columns
  const int blocks_per_32 = 2;
  const int tile32 = blockIdx.x / blocks_per_32;
  const int subblk = blockIdx.x - tile32 * blocks_per_32;
  const int n0_in_32 = subblk * cols + 2 * tx;
  const int n0 = tile32 * 32 + n0_in_32;
  const uint8_t* tile_w = wraw + (size_t)tile32 * ((size_t)32 * K);

  extern __shared__ __align__(16) unsigned char smem[];
  Q8Blk* sq = reinterpret_cast<Q8Blk*>(smem);
  int* ssum = reinterpret_cast<int*>(sq + (size_t)groups * 5);
  const int nqb = groups * 5;

  // Quantize x per (m, group32), one group per thread (no warp shuffles).
  for (int bi = tid; bi < nqb; bi += nthreads) {
    const int m = bi / groups;
    const int g = bi - m * groups;
    const int idx = g * 5 + m;
    const half* xb = x + (size_t)m * K + g * 32;
    float amax = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 raw = *reinterpret_cast<const uint4*>(xb + q * 8);
      const unsigned int words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f =
            __half22float2(*reinterpret_cast<const half2*>(&words[j]));
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    int sum = 0;
#pragma unroll
    for (int pos = 0; pos < 8; ++pos) {
      const uint2 raw = *reinterpret_cast<const uint2*>(xb + pos * 4);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
      const int q0 = __float2int_rn(f0.x * inv);
      const int q1 = __float2int_rn(f0.y * inv);
      const int q2 = __float2int_rn(f1.x * inv);
      const int q3 = __float2int_rn(f1.y * inv);
      sum += q0 + q1 + q2 + q3;
      const unsigned int w = (static_cast<unsigned int>(q0) & 0xffu) |
                             ((static_cast<unsigned int>(q2) & 0xffu) << 8) |
                             ((static_cast<unsigned int>(q1) & 0xffu) << 16) |
                             ((static_cast<unsigned int>(q3) & 0xffu) << 24);
      sq[idx].qs[pos] = static_cast<int>(w);
    }
    sq[idx].ds = __floats2half2_rn(d, 0.0f);
    ssum[idx] = sum;
  }
  __syncthreads();

  const int warps_k = blockDim.y;
  const int g_count = groups / warps_k;
  const int g_begin = ty * g_count;
  const int g_end = g_begin + g_count;
  float acc0[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
  float acc1[5] = {0.f, 0.f, 0.f, 0.f, 0.f};

  for (int g = g_begin; g < g_end; ++g) {
    const int* st = reinterpret_cast<const int*>(stats_raw);
    const int s0i = st[(size_t)g * Npad + n0];
    const int s1i = st[(size_t)g * Npad + n0 + 1];
    const float2 sm0 = __half22float2(*reinterpret_cast<const half2*>(&s0i));
    const float2 sm1 = __half22float2(*reinterpret_cast<const half2*>(&s1i));
    const float sc0 = sm0.x, mn0 = sm0.y;
    const float sc1 = sm1.x, mn1 = sm1.y;
    const float c0 = 128.0f * sc0 + mn0;
    const float c1 = 128.0f * sc1 + mn1;
    float dx[5];
    int sqsum[5];
    int idot0[5] = {0, 0, 0, 0, 0};
    int idot1[5] = {0, 0, 0, 0, 0};
#pragma unroll
    for (int m = 0; m < 5; ++m) {
      dx[m] = __half2float(sq[g * 5 + m].ds.x);
      sqsum[m] = ssum[g * 5 + m];
    }
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int kg = g * 4 + sub;
      const uint4 raw = *reinterpret_cast<const uint4*>(
          tile_w + ((size_t)kg * 32 + n0_in_32) * 8);
      const unsigned int we0 = raw.x ^ 0x80808080u;
      const unsigned int we1 = raw.y ^ 0x80808080u;
      const unsigned int we2 = raw.z ^ 0x80808080u;
      const unsigned int we3 = raw.w ^ 0x80808080u;
#pragma unroll
      for (int m = 0; m < 5; ++m) {
        const int xw0 = sq[g * 5 + m].qs[sub * 2];
        const int xw1 = sq[g * 5 + m].qs[sub * 2 + 1];
        idot0[m] = __dp4a(static_cast<int>(we0), xw0, idot0[m]);
        idot0[m] = __dp4a(static_cast<int>(we1), xw1, idot0[m]);
        idot1[m] = __dp4a(static_cast<int>(we2), xw0, idot1[m]);
        idot1[m] = __dp4a(static_cast<int>(we3), xw1, idot1[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < 5; ++m) {
      const float dm = dx[m];
      acc0[m] += dm * (sc0 * static_cast<float>(idot0[m]) +
                       c0 * static_cast<float>(sqsum[m]));
      acc1[m] += dm * (sc1 * static_cast<float>(idot1[m]) +
                       c1 * static_cast<float>(sqsum[m]));
    }
  }
  __syncthreads();

  float* red = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int m = 0; m < 5; ++m) {
    red[(ty * 5 + m) * cols + 2 * tx] = acc0[m];
    red[(ty * 5 + m) * cols + 2 * tx + 1] = acc1[m];
  }
  __syncthreads();
  for (int idx = tid; idx < 5 * cols; idx += nthreads) {
    const int m = idx / cols;
    const int nl = idx - m * cols;
    float sum = 0.0f;
    for (int w = 0; w < warps_k; ++w)
      sum += red[(w * 5 + m) * cols + nl];
    const int gn = tile32 * 32 + subblk * cols + nl;
    if (gn < Nlogical) out[(size_t)m * out_stride + gn] = __float2half_rn(sum);
  }
}

void launch_q8dp4a_m5_sm70(const torch::Tensor& x, const torch::Tensor& codes,
                           const torch::Tensor& stats, int64_t bits,
                           int64_t group_size, torch::Tensor& out,
                           int64_t out_stride) {
  TORCH_CHECK(x.is_cuda() && codes.is_cuda() && stats.is_cuda() && out.is_cuda(),
              "q8dp4a: CUDA tensors required");
  TORCH_CHECK(x.dtype() == torch::kHalf && x.is_contiguous() && x.dim() == 2 &&
                  x.size(0) == 5,
              "q8dp4a: x must be contiguous fp16 [5,K]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 == 0,
              "q8dp4a: x must be 8B aligned");
  TORCH_CHECK(codes.dtype() == torch::kInt && codes.is_contiguous() &&
                  codes.dim() == 2,
              "q8dp4a: codes must be contiguous int32");
  TORCH_CHECK(stats.dim() == 2 && stats.is_contiguous() &&
                  stats.device() == x.device(),
              "q8dp4a: stats must be contiguous 2D");
  TORCH_CHECK(bits == 8 && group_size == 32, "q8dp4a: Q8_0 group32 only");
  const int K = static_cast<int>(x.size(1));
  const int groups = static_cast<int>(stats.size(0));
  const int Npad = static_cast<int>(stats.size(1));
  TORCH_CHECK(K == groups * 32 && groups >= 8 && groups % 8 == 0,
              "q8dp4a: K must be a multiple of 256");
  TORCH_CHECK(Npad % 32 == 0 && out.dim() == 2 && out.size(0) == 5 &&
                  out.dtype() == torch::kHalf && out.stride(1) == 1 &&
                  out.stride(0) >= out.size(1) && out.size(1) > 0 &&
                  out.size(1) <= Npad,
              "q8dp4a: bad output layout");
  TORCH_CHECK(stats.dtype() == torch::kInt &&
                  codes.numel() * 4 == (int64_t)K * Npad,
              "q8dp4a: Q8_0 layout mismatch");
  int wk = 32;
  while (wk > 1 && (groups % wk != 0 || wk > 32)) wk >>= 1;
  const int nqb = groups * 5;
  const size_t q8_bytes = (size_t)nqb * sizeof(Q8Blk) + (size_t)nqb * sizeof(int);
  const size_t red_bytes = (size_t)wk * 5 * 16 * sizeof(float);
  const size_t shmem = q8_bytes > red_bytes ? q8_bytes : red_bytes;
  TORCH_CHECK(shmem <= 48 * 1024, "q8dp4a: shared memory exceeds 48KB");
  const int logical_n = static_cast<int>(out.size(1));
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(Npad / 16);
  const dim3 block(8, wk);
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const uint8_t* wp = reinterpret_cast<const uint8_t*>(codes.data_ptr<int>());
  const void* sp = stats.data_ptr();
  half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  q8dp4a_m5_kernel<<<grid, block, shmem, stream>>>(
      xp, wp, sp, op, K, Npad, logical_n, (int)out_stride, groups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor skinny_gguf_affine_q8dp4a_m5_sm70(torch::Tensor x,
                                                torch::Tensor codes,
                                                torch::Tensor stats,
                                                int64_t bits,
                                                int64_t group_size,
                                                int64_t logical_n) {
  auto out = torch::empty({5, logical_n}, x.options());
  launch_q8dp4a_m5_sm70(x, codes, stats, bits, group_size, out,
                        out.stride(0));
  return out;
}

void skinny_gguf_affine_q8dp4a_m5_out_sm70(torch::Tensor out, torch::Tensor x,
                                           torch::Tensor codes,
                                           torch::Tensor stats, int64_t bits,
                                           int64_t group_size) {
  launch_q8dp4a_m5_sm70(x, codes, stats, bits, group_size, out, out.stride(0));
}

}  // namespace gguf_skinny_affine_q8dp4a_sm70

// ---------------------------------------------------------------------------
// Q5_K (bits=5, group32) variant: prepared layout [N/32][K/8][32 n][4B];
// nibble p in each 8-k word maps to k order [0,2,4,6,1,3,5,7]; high bit in
// stats int64 high32 at bit (sub*8+kl).  codes 0..31 fit signed int8, so
// w = code*scale + min exactly fits dp4a; xq is packed even/odd k per kg.
// ---------------------------------------------------------------------------
namespace gguf_skinny_affine_q8dp4a_sm70 {

__device__ __forceinline__ unsigned int unpack4_nibbles(unsigned int v) {
  v = (v | (v << 8)) & 0x00FF00FFu;
  return (v & 0x000F000Fu) | ((v & 0x00F000F0u) << 4);
}

__device__ __forceinline__ void q5_pack_codes(unsigned int w, unsigned int high,
                                              int sub, unsigned int& o0,
                                              unsigned int& o1) {
  const unsigned int hb = high >> (sub * 8);
  // Spread 4 high bits to nibble-high positions (4,12,20,28) via multiply.
  const unsigned int he = ((hb & 0x55u) * 0x00410410u) & 0x10101010u;
  const unsigned int ho = ((hb & 0xAAu) * 0x00208208u) & 0x10101010u;
  o0 = unpack4_nibbles(w & 0xffffu) | he;
  o1 = unpack4_nibbles(w >> 16) | ho;
}

__global__ __launch_bounds__(256) void q5dp4a_m5_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ wraw,
    const void* __restrict__ stats_raw, half* __restrict__ out, int K,
    int Npad, int Nlogical, int out_stride, int groups) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * 8 + tx;
  const int nthreads = blockDim.x * blockDim.y;
  const int cols = 16;
  const int blocks_per_32 = 2;
  const int tile32 = blockIdx.x / blocks_per_32;
  const int subblk = blockIdx.x - tile32 * blocks_per_32;
  const int n0_in_32 = subblk * cols + 2 * tx;
  const int n0 = tile32 * 32 + n0_in_32;
  const uint8_t* tile_w = wraw + (size_t)tile32 * ((size_t)16 * K);

  extern __shared__ __align__(16) unsigned char smem[];
  Q8Blk* sq = reinterpret_cast<Q8Blk*>(smem);
  int* ssum = reinterpret_cast<int*>(sq + (size_t)groups * 5);
  const int nqb = groups * 5;

  // Quantize x per (m, group32) with Q5 even/odd-k word packing.
  for (int bi = tid; bi < nqb; bi += nthreads) {
    const int m = bi / groups;
    const int g = bi - m * groups;
    const int idx = g * 5 + m;
    const half* xb = x + (size_t)m * K + g * 32;
    float amax = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 raw = *reinterpret_cast<const uint4*>(xb + q * 8);
      const unsigned int words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f =
            __half22float2(*reinterpret_cast<const half2*>(&words[j]));
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    int sum = 0;
#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
      const uint4 raw = *reinterpret_cast<const uint4*>(xb + kg * 8);
      const unsigned int words[4] = {raw.x, raw.y, raw.z, raw.w};
      int qv[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f =
            __half22float2(*reinterpret_cast<const half2*>(&words[j]));
        qv[2 * j] = __float2int_rn(f.x * inv);
        qv[2 * j + 1] = __float2int_rn(f.y * inv);
      }
      sum += qv[0] + qv[1] + qv[2] + qv[3] + qv[4] + qv[5] + qv[6] + qv[7];
      const unsigned int we =
          (static_cast<unsigned int>(qv[0]) & 0xffu) |
          ((static_cast<unsigned int>(qv[2]) & 0xffu) << 8) |
          ((static_cast<unsigned int>(qv[4]) & 0xffu) << 16) |
          ((static_cast<unsigned int>(qv[6]) & 0xffu) << 24);
      const unsigned int wo =
          (static_cast<unsigned int>(qv[1]) & 0xffu) |
          ((static_cast<unsigned int>(qv[3]) & 0xffu) << 8) |
          ((static_cast<unsigned int>(qv[5]) & 0xffu) << 16) |
          ((static_cast<unsigned int>(qv[7]) & 0xffu) << 24);
      sq[idx].qs[kg * 2] = static_cast<int>(we);
      sq[idx].qs[kg * 2 + 1] = static_cast<int>(wo);
    }
    sq[idx].ds = __floats2half2_rn(d, 0.0f);
    ssum[idx] = sum;
  }
  __syncthreads();

  const int warps_k = blockDim.y;
  const int g_count = groups / warps_k;
  const int g_begin = ty * g_count;
  const int g_end = g_begin + g_count;
  float acc0[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
  float acc1[5] = {0.f, 0.f, 0.f, 0.f, 0.f};

  for (int g = g_begin; g < g_end; ++g) {
    const int64_t* st = reinterpret_cast<const int64_t*>(stats_raw);
    const int64_t s0i = st[(size_t)g * Npad + n0];
    const int64_t s1i = st[(size_t)g * Npad + n0 + 1];
    const int4 sv = {static_cast<int>(s0i), static_cast<int>(s0i >> 32),
                     static_cast<int>(s1i), static_cast<int>(s1i >> 32)};
    const float2 sm0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
    const float2 sm1 = __half22float2(*reinterpret_cast<const half2*>(&sv.z));
    const float sc0 = sm0.x, mn0 = sm0.y;
    const float sc1 = sm1.x, mn1 = sm1.y;
    const unsigned int high0 = static_cast<unsigned int>(sv.y);
    const unsigned int high1 = static_cast<unsigned int>(sv.w);
    int idot0[5] = {0, 0, 0, 0, 0};
    int idot1[5] = {0, 0, 0, 0, 0};
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int kg = g * 4 + sub;
      const uint2 raw = *reinterpret_cast<const uint2*>(
          tile_w + ((size_t)kg * 32 + n0_in_32) * 4);
      unsigned int we, wo;
      q5_pack_codes(raw.x, high0, sub, we, wo);
#pragma unroll
      for (int m = 0; m < 5; ++m) {
        const int xw0 = sq[g * 5 + m].qs[sub * 2];
        const int xw1 = sq[g * 5 + m].qs[sub * 2 + 1];
        idot0[m] = __dp4a(static_cast<int>(we), xw0, idot0[m]);
        idot0[m] = __dp4a(static_cast<int>(wo), xw1, idot0[m]);
      }
      q5_pack_codes(raw.y, high1, sub, we, wo);
#pragma unroll
      for (int m = 0; m < 5; ++m) {
        const int xw0 = sq[g * 5 + m].qs[sub * 2];
        const int xw1 = sq[g * 5 + m].qs[sub * 2 + 1];
        idot1[m] = __dp4a(static_cast<int>(we), xw0, idot1[m]);
        idot1[m] = __dp4a(static_cast<int>(wo), xw1, idot1[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < 5; ++m) {
      const int ds_bits =
          *reinterpret_cast<const volatile int*>(&sq[g * 5 + m]);
      const int sqm =
          reinterpret_cast<const volatile int*>(ssum)[g * 5 + m];
      const float dm =
          __half2float(__ushort_as_half(static_cast<unsigned short>(ds_bits)));
      acc0[m] += dm * (sc0 * static_cast<float>(idot0[m]) +
                       mn0 * static_cast<float>(sqm));
      acc1[m] += dm * (sc1 * static_cast<float>(idot1[m]) +
                       mn1 * static_cast<float>(sqm));
    }
  }
  __syncthreads();

  float* red = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int m = 0; m < 5; ++m) {
    red[(ty * 5 + m) * cols + 2 * tx] = acc0[m];
    red[(ty * 5 + m) * cols + 2 * tx + 1] = acc1[m];
  }
  __syncthreads();
  for (int idx = tid; idx < 5 * cols; idx += nthreads) {
    const int m = idx / cols;
    const int nl = idx - m * cols;
    float sum = 0.0f;
    for (int w = 0; w < warps_k; ++w)
      sum += red[(w * 5 + m) * cols + nl];
    const int gn = tile32 * 32 + subblk * cols + nl;
    if (gn < Nlogical) out[(size_t)m * out_stride + gn] = __float2half_rn(sum);
  }
}

void launch_q5dp4a_m5_sm70(const torch::Tensor& x, const torch::Tensor& codes,
                           const torch::Tensor& stats, int64_t bits,
                           int64_t group_size, torch::Tensor& out,
                           int64_t out_stride) {
  TORCH_CHECK(x.is_cuda() && codes.is_cuda() && stats.is_cuda() && out.is_cuda(),
              "q5dp4a: CUDA tensors required");
  TORCH_CHECK(x.dtype() == torch::kHalf && x.is_contiguous() && x.dim() == 2 &&
                  x.size(0) == 5,
              "q5dp4a: x must be contiguous fp16 [5,K]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "q5dp4a: x must be 16B aligned");
  TORCH_CHECK(codes.dtype() == torch::kInt && codes.is_contiguous() &&
                  codes.dim() == 2,
              "q5dp4a: codes must be contiguous int32");
  TORCH_CHECK(stats.dim() == 2 && stats.is_contiguous() &&
                  stats.device() == x.device(),
              "q5dp4a: stats must be contiguous 2D");
  TORCH_CHECK(bits == 5 && group_size == 32, "q5dp4a: Q5_K group32 only");
  const int K = static_cast<int>(x.size(1));
  const int groups = static_cast<int>(stats.size(0));
  const int Npad = static_cast<int>(stats.size(1));
  TORCH_CHECK(K == groups * 32 && groups >= 8 && groups % 8 == 0,
              "q5dp4a: K must be a multiple of 256");
  TORCH_CHECK(Npad % 32 == 0 && out.dim() == 2 && out.size(0) == 5 &&
                  out.dtype() == torch::kHalf && out.stride(1) == 1 &&
                  out.stride(0) >= out.size(1) && out.size(1) > 0 &&
                  out.size(1) <= Npad,
              "q5dp4a: bad output layout");
  TORCH_CHECK(stats.dtype() == torch::kLong &&
                  codes.numel() * 4 == (int64_t)K * Npad / 2,
              "q5dp4a: Q5_K layout mismatch");
  int wk = 32;
  while (wk > 1 && (groups % wk != 0 || wk > 32)) wk >>= 1;
  // At 58 regs a 256-thread block allows 4 blocks/SM (336 blocks on
  // 84-SM V100).  N=6144 needs 384 blocks; use wk=16 (4 warps/block,
  // same total warps, all blocks resident) to avoid a second wave.
  if (wk == 32 && Npad > 5376 && groups % 16 == 0) wk = 16;
  const int nqb = groups * 5;
  const size_t q8_bytes = (size_t)nqb * sizeof(Q8Blk) + (size_t)nqb * sizeof(int);
  const size_t red_bytes = (size_t)wk * 5 * 16 * sizeof(float);
  const size_t shmem = q8_bytes > red_bytes ? q8_bytes : red_bytes;
  TORCH_CHECK(shmem <= 48 * 1024, "q5dp4a: shared memory exceeds 48KB");
  const int logical_n = static_cast<int>(out.size(1));
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(Npad / 16);
  const dim3 block(8, wk);
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const uint8_t* wp = reinterpret_cast<const uint8_t*>(codes.data_ptr<int>());
  const void* sp = stats.data_ptr();
  half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  q5dp4a_m5_kernel<<<grid, block, shmem, stream>>>(
      xp, wp, sp, op, K, Npad, logical_n, (int)out_stride, groups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor skinny_gguf_affine_q5dp4a_m5_sm70(torch::Tensor x,
                                                torch::Tensor codes,
                                                torch::Tensor stats,
                                                int64_t bits,
                                                int64_t group_size,
                                                int64_t logical_n) {
  auto out = torch::empty({5, logical_n}, x.options());
  launch_q5dp4a_m5_sm70(x, codes, stats, bits, group_size, out,
                        out.stride(0));
  return out;
}

void skinny_gguf_affine_q5dp4a_m5_out_sm70(torch::Tensor out, torch::Tensor x,
                                           torch::Tensor codes,
                                           torch::Tensor stats, int64_t bits,
                                           int64_t group_size) {
  launch_q5dp4a_m5_sm70(x, codes, stats, bits, group_size, out, out.stride(0));
}


}  // namespace gguf_skinny_affine_q8dp4a_sm70
