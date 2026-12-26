// Qwen4 GGUF Q6_K LM-head GEMV / top1 for SM70 (K=2048, M=1..10 fp16 rows).
// Raw weight layout is the canonical GGUF Q6_K block (210 bytes / 256 wts):
//   ql[128] | qh[64] | scales[16] int8 | d fp16, 8 blocks per K=2048 row.
// Activation x is quantized per 32-element group to ggml q8_1 in shared memory
// (d = amax/127), then Q6_K x q8_1 dots use dp4a exactly like llama.cpp
// vec_dot_q6_K_q8_1 (matches ggml logits within 1 fp16 ulp, same argmax).
// Each 256-thread block stages x once, then streams 32 weight rows (8 warps x
// 4 rows).  A top1 variant writes per-block max pairs and reduces them in a
// second tiny kernel, avoiding materializing full logits for draft top1.
#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <tuple>

namespace gguf_skinny_q6k_sm70 {

constexpr int kQ6K = 2048;
constexpr int kQ6BlockWeights = 256;
constexpr int kQ6BlocksPerRow = kQ6K / kQ6BlockWeights;  // 8
constexpr int kQ6BlockBytes = 210;
constexpr int kQ6RowBytes = kQ6BlocksPerRow * kQ6BlockBytes;  // 1680
constexpr int kQ6RowsPerBlock = 32;

struct __align__(4) Q8Block {
  half2 ds;      // (d, sum) as in ggml block_q8_1; only d is used by Q6_K
  int32_t qs[8]; // 32 int8 quants
};

__device__ __forceinline__ int ldg_int_b2(const void* base, int i32) {
  const uint16_t* p = reinterpret_cast<const uint16_t*>(base);
  return static_cast<int>(p[2 * i32]) |
         (static_cast<int>(p[2 * i32 + 1]) << 16);
}

__device__ __forceinline__ int dp4a(int a, int b, int c) {
  return __dp4a(a, b, c);
}

template <int M>
__device__ __forceinline__ void quantize_x_q8(const half* __restrict__ x,
                                              Q8Block (&sxq)[M][kQ6K / 32],
                                              int tid) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_qb = M * (kQ6K / 32);
  for (int bi = warp; bi < n_qb; bi += 8) {
    const int m = bi / (kQ6K / 32);
    const int b = bi % (kQ6K / 32);
    const float v = __half2float(x[m * kQ6K + b * 32 + lane]);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : static_cast<int>(roundf(v / d));
    reinterpret_cast<int8_t*>(sxq[m][b].qs)[lane] = static_cast<int8_t>(q);
    if (lane == 0) sxq[m][b].ds = __floats2half2_rn(d, 0.0f);
  }
}

// Row dot for lane `iqs`: accumulate M outputs for one weight row over all 8
// Q6_K superblocks, then warp-reduce into `vout[M]` on lane 0.
template <int M>
__device__ __forceinline__ void q6k_row_dot(
    const uint8_t* __restrict__ rp, const Q8Block (&sxq)[M][kQ6K / 32],
    int iqs, int bq8_off, int scale_off, int qh_idx, int vh_shift,
    int q8_word, float (&acc)[M]) {
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.0f;
#pragma unroll
  for (int b = 0; b < kQ6BlocksPerRow; ++b) {
    const uint8_t* p = rp + b * kQ6BlockBytes;
    const int vl = ldg_int_b2(p, iqs);
    const int vh = ldg_int_b2(p + 128, qh_idx) >> vh_shift;
    const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192) + scale_off;
    const float d = __half2float(*reinterpret_cast<const half*>(p + 208));
    const int vil0 = vl & 0x0F0F0F0F;
    const int vih0 = (vh << 4) & 0x30303030;
    const int vi0 = __vsubss4(vil0 | vih0, 0x20202020);
    const int vil1 = (vl >> 4) & 0x0F0F0F0F;
    const int vih1 = ((vh >> 4) << 4) & 0x30303030;
    const int vi1 = __vsubss4(vil1 | vih1, 0x20202020);
    const int sc0 = sc[0];
    const int sc1 = sc[4];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const Q8Block& qa = sxq[m][b * 8 + bq8_off];
      const Q8Block& qb = sxq[m][b * 8 + bq8_off + 2];
      const float d80 = __low2float(qa.ds);
      const float d81 = __low2float(qb.ds);
      const float s0 = d80 * (dp4a(vi0, qa.qs[q8_word], 0) * sc0);
      const float s1 = d81 * (dp4a(vi1, qb.qs[q8_word], 0) * sc1);
      acc[m] += d * (s0 + s1);
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    acc[m] = v;
  }
}

template <int M, bool kTop1>
__global__ __launch_bounds__(256) void q6k_gemv_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ raw,
    half* __restrict__ out, float* __restrict__ part_val,
    int32_t* __restrict__ part_idx, int n_rows) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ Q8Block sxq[M][kQ6K / 32];
  __shared__ half sout[M][kQ6RowsPerBlock];
  __shared__ float sval[M][kQ6RowsPerBlock];

  quantize_x_q8<M>(x, sxq, tid);
  __syncthreads();

  const int row_base = blockIdx.x * kQ6RowsPerBlock;
  const int iqs = lane;
  const int bq8_off = 4 * (iqs / 16) + (iqs % 16) / 8;
  const int scale_off = 8 * (iqs / 16) + (iqs % 16) / 4;
  const int qh_idx = 8 * (iqs / 16) + (iqs % 8);
  const int vh_shift = 2 * ((iqs % 16) / 8);
  const int q8_word = iqs % 8;

#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = row_base + warp * 4 + r;
    if (row >= n_rows) continue;
    const uint8_t* rp = raw + static_cast<size_t>(row) * kQ6RowBytes;
    float acc[M];
    q6k_row_dot<M>(rp, sxq, iqs, bq8_off, scale_off, qh_idx, vh_shift,
                   q8_word, acc);
    if (lane == 0) {
#pragma unroll
      for (int m = 0; m < M; ++m) {
        if constexpr (kTop1) {
          sval[m][warp * 4 + r] = acc[m];
        } else {
          sout[m][warp * 4 + r] = __float2half_rn(acc[m]);
        }
      }
    }
  }
  __syncthreads();
  if constexpr (kTop1) {
    // Warp 0 finds the 32-row block maximum (value, row) per m.
    if (warp == 0) {
      const int nblocks = gridDim.x;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const int row = row_base + lane;
        const float v = (row < n_rows) ? sval[m][lane] : -INFINITY;
        float best = v;
        int best_idx = row;
        // Warp max value first, then lowest lane achieving it (deterministic).
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, best, off);
          if (ov > best) best = ov;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, v == best && row < n_rows);
        const int win = (mask != 0) ? (__ffs(mask) - 1) : 0;
        best_idx = row_base + win;
        if (lane == 0) {
          part_val[m * nblocks + blockIdx.x] = best;
          part_idx[m * nblocks + blockIdx.x] = best_idx;
        }
        // Broadcast via shared so every lane's following iteration is safe;
        // only lane 0 writes part_* and m loop is independent, nothing else.
      }
    }
  } else {
    const int out_elems = M * kQ6RowsPerBlock;
    for (int i = tid; i < out_elems; i += 256) {
      const int m = i / kQ6RowsPerBlock;
      const int j = i % kQ6RowsPerBlock;
      const int row = row_base + j;
      if (row < n_rows) {
        out[static_cast<size_t>(m) * n_rows + row] = sout[m][j];
      }
    }
  }
}

template <int M>
__global__ __launch_bounds__(256) void q6k_top1_reduce_kernel(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
    int nblocks, int vocab_start, float* __restrict__ out_val,
    int64_t* __restrict__ out_idx) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  float best = -INFINITY;
  int best_idx = 0x7fffffff;
  for (int p = tid; p < nblocks; p += 256) {
    const float v = part_val[m * nblocks + p];
    const int idx = part_idx[m * nblocks + p];
    if (v > best || (v == best && idx < best_idx)) {
      best = v;
      best_idx = idx;
    }
  }
  __shared__ float sv[256];
  __shared__ int si[256];
  sv[tid] = best;
  si[tid] = best_idx;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float ov = sv[tid + stride];
      const int oi = si[tid + stride];
      if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
        sv[tid] = ov;
        si[tid] = oi;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_val[m] = sv[0];
    out_idx[m] = static_cast<int64_t>(si[0]) + vocab_start;
  }
}

torch::Tensor skinny_gguf_q6k_gemv_sm70(torch::Tensor x,
                                        torch::Tensor raw) {
  TORCH_CHECK(x.is_cuda() && raw.is_cuda(), "Q6K gemv needs CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kHalf, "Q6K gemv needs fp16 x");
  TORCH_CHECK(raw.scalar_type() == torch::kUInt8, "Q6K gemv needs uint8 raw");
  TORCH_CHECK(x.is_contiguous() && raw.is_contiguous(),
              "Q6K gemv needs contiguous tensors");
  TORCH_CHECK(x.dim() == 2, "Q6K gemv expects x [M, K]");
  TORCH_CHECK(raw.dim() == 2, "Q6K gemv expects raw [N, row_bytes]");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int n_rows = static_cast<int>(raw.size(0));
  TORCH_CHECK(K == kQ6K, "Q6K gemv expects K=2048");
  TORCH_CHECK(raw.size(1) == kQ6RowBytes,
              "Q6K gemv expects row_bytes=1680");
  TORCH_CHECK(M >= 1 && M <= 10, "Q6K gemv supports M=1..10");
  TORCH_CHECK(n_rows >= 1, "Q6K gemv needs rows");
  auto out = torch::empty({M, n_rows}, x.options());
  const int grid = (n_rows + kQ6RowsPerBlock - 1) / kQ6RowsPerBlock;
  auto stream = at::cuda::getCurrentCUDAStream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const uint8_t* rp = raw.data_ptr<uint8_t>();
  half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
#define LAUNCH_Q6K(MV)                                                     \
  q6k_gemv_kernel<MV, false><<<grid, 256, 0, stream>>>(                    \
      xp, rp, op, nullptr, nullptr, n_rows)
  switch (M) {
    case 1: LAUNCH_Q6K(1); break;
    case 2: LAUNCH_Q6K(2); break;
    case 3: LAUNCH_Q6K(3); break;
    case 4: LAUNCH_Q6K(4); break;
    case 5: LAUNCH_Q6K(5); break;
    case 6: LAUNCH_Q6K(6); break;
    case 7: LAUNCH_Q6K(7); break;
    case 8: LAUNCH_Q6K(8); break;
    case 9: LAUNCH_Q6K(9); break;
    case 10: LAUNCH_Q6K(10); break;
    default: TORCH_CHECK(false, "unsupported Q6K gemv M");
  }
#undef LAUNCH_Q6K
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> skinny_gguf_q6k_top1_sm70(
    torch::Tensor x, torch::Tensor raw, int64_t vocab_start,
    int64_t valid_rows) {
  TORCH_CHECK(x.is_cuda() && raw.is_cuda(), "Q6K top1 needs CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kHalf, "Q6K top1 needs fp16 x");
  TORCH_CHECK(raw.scalar_type() == torch::kUInt8, "Q6K top1 needs uint8 raw");
  TORCH_CHECK(x.is_contiguous() && raw.is_contiguous(),
              "Q6K top1 needs contiguous tensors");
  TORCH_CHECK(x.dim() == 2 && raw.dim() == 2, "Q6K top1 expects 2D");
  const int M = static_cast<int>(x.size(0));
  const int n_rows = static_cast<int>(valid_rows);
  TORCH_CHECK(static_cast<int>(x.size(1)) == kQ6K, "Q6K top1 expects K=2048");
  TORCH_CHECK(raw.size(1) == kQ6RowBytes,
              "Q6K top1 expects row_bytes=1680");
  TORCH_CHECK(M >= 1 && M <= 10, "Q6K top1 supports M=1..10");
  TORCH_CHECK(n_rows >= 1 && n_rows <= raw.size(0),
              "Q6K top1 valid_rows out of range");
  const int grid = (n_rows + kQ6RowsPerBlock - 1) / kQ6RowsPerBlock;
  auto opts_f = x.options().dtype(torch::kFloat);
  auto opts_i = x.options().dtype(torch::kLong);
  auto part_val = torch::empty({M, grid}, opts_f);
  auto part_idx = torch::empty({M, grid}, opts_f.dtype(torch::kInt));
  auto out_val = torch::empty({M}, opts_f);
  auto out_idx = torch::empty({M}, opts_i);
  auto stream = at::cuda::getCurrentCUDAStream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const uint8_t* rp = raw.data_ptr<uint8_t>();
  float* pv = part_val.data_ptr<float>();
  int32_t* pi = part_idx.data_ptr<int32_t>();
#define LAUNCH_Q6K_TOP1(MV)                                                \
  q6k_gemv_kernel<MV, true><<<grid, 256, 0, stream>>>(                     \
      xp, rp, nullptr, pv, pi, n_rows);                                    \
  q6k_top1_reduce_kernel<MV><<<MV, 256, 0, stream>>>(                      \
      pv, pi, grid, static_cast<int>(vocab_start),                         \
      out_val.data_ptr<float>(), out_idx.data_ptr<int64_t>())
  switch (M) {
    case 1: LAUNCH_Q6K_TOP1(1); break;
    case 2: LAUNCH_Q6K_TOP1(2); break;
    case 3: LAUNCH_Q6K_TOP1(3); break;
    case 4: LAUNCH_Q6K_TOP1(4); break;
    case 5: LAUNCH_Q6K_TOP1(5); break;
    case 6: LAUNCH_Q6K_TOP1(6); break;
    case 7: LAUNCH_Q6K_TOP1(7); break;
    case 8: LAUNCH_Q6K_TOP1(8); break;
    case 9: LAUNCH_Q6K_TOP1(9); break;
    case 10: LAUNCH_Q6K_TOP1(10); break;
    default: TORCH_CHECK(false, "unsupported Q6K top1 M");
  }
#undef LAUNCH_Q6K_TOP1
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_val, out_idx};
}

}  // namespace gguf_skinny_q6k_sm70
