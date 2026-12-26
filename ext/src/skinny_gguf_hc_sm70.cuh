// Qwen4 HyperConnection (Gated Residual) fused decode kernels for H=2048,
// HC=4 streams, low-rank 256.  Replaces per-HC-mixer:
//   down F.linear + splitKreduce + hc_silu + injection slice   (kernel 1)
//   up   F.linear + splitKreduce + hc_gate_mix                 (kernel 2)
// Small-M (<= 8) weight-streaming kernels; FP32 accumulation, fp16 rounding
// boundaries matching F.linear + hc_silu / hc_gate_mix.
//
// v2 layout (bandwidth-oriented, 12-25):
//   down: n_out/2 blocks x 2 output rows per block, sharing each x load across
//         the 2 weight rows (x L2 traffic 2x lower than 1 row/block, higher
//         occupancy than a 4-row / 80-block layout).
//   up:   256 blocks x 8 warps, each warp owns one hidden column j and streams
//         4 streams x 256 ranks through 8 warp-coalesced half loads; lora is
//         staged once per block into shared memory.
#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <tuple>

namespace gguf_skinny_hc_sm70 {

constexpr int kHcHidden = 2048;
constexpr int kHcStreams = 4;
constexpr int kHcX = kHcHidden * kHcStreams;  // 8192
constexpr int kHcRank = 256;
constexpr int kHcCombineRows = kHcRank + kHcStreams + 12;  // 272 (16-row pad)
constexpr int kHcDownRowsPerBlock = 2;

struct __align__(16) Half8 {
  half2 h[4];
};

__device__ __forceinline__ Half8 load_half8_cs(const Half8* p) {
  union {
    uint4 u;
    Half8 h8;
  } v;
  v.u = __ldcs(reinterpret_cast<const uint4*>(p));
  return v.h8;
}

__device__ __forceinline__ float hc_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

template <int M>
__global__ __launch_bounds__(256) void hc_down_silu_inject_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    half* __restrict__ lora, half* __restrict__ inject, int K, int n_out,
    bool use_combine) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n0 = 2 * b;
  const int n1 = n0 + 1;
  // K == 8192: 1024 16-byte chunks; each of 256 threads owns 4 chunks.
  float acc0[M];
  float acc1[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }
  const int chunks = K >> 3;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int c = tid + it * 256;
    if (c >= chunks) break;
    Half8 xv[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      xv[m] = reinterpret_cast<const Half8*>(x + static_cast<size_t>(m) * K)[c];
    }
    const Half8 w0 = load_half8_cs(
        reinterpret_cast<const Half8*>(w + static_cast<size_t>(n0) * K) + c);
    const Half8 w1 = load_half8_cs(
        reinterpret_cast<const Half8*>(w + static_cast<size_t>(n1) * K) + c);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 wf0 = __half22float2(w0.h[j]);
      const float2 wf1 = __half22float2(w1.h[j]);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float2 xf = __half22float2(xv[m].h[j]);
        acc0[m] = fmaf(wf0.x, xf.x, acc0[m]);
        acc0[m] = fmaf(wf0.y, xf.y, acc0[m]);
        acc1[m] = fmaf(wf1.x, xf.x, acc1[m]);
        acc1[m] = fmaf(wf1.y, xf.y, acc1[m]);
      }
    }
  }

  __shared__ float smem[8][2][M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v0 = acc0[m];
    float v1 = acc1[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v0 += __shfl_down_sync(0xffffffffu, v0, off);
      v1 += __shfl_down_sync(0xffffffffu, v1, off);
    }
    if (lane == 0) {
      smem[warp][0][m] = v0;
      smem[warp][1][m] = v1;
    }
  }
  __syncthreads();
  if (tid < 2 * M) {
    const int i = tid / M;
    const int m = tid - i * M;
    const int n = n0 + i;
    if (n < n_out) {
      float sum = 0.0f;
#pragma unroll
      for (int wI = 0; wI < 8; ++wI) sum += smem[wI][i][m];
      const half h = __float2half_rn(sum);
      if (n < kHcRank) {
        // hc_silu: (half -> fp32) / HC, then v * sigmoid(v), then fp16.
        const float v = __half2float(h) / static_cast<float>(kHcStreams);
        const float y = v * hc_sigmoid(v);
        lora[static_cast<size_t>(m) * kHcRank + n] = __float2half_rn(y);
      } else if (use_combine && n < kHcRank + kHcStreams) {
        inject[static_cast<size_t>(m) * kHcStreams + (n - kHcRank)] = h;
      }
    }
  }
}

template <int M>
__global__ __launch_bounds__(256) void hc_up_gate_mix_kernel(
    const half* __restrict__ x, const half* __restrict__ lora,
    const half* __restrict__ w, half* __restrict__ out) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ half slora[M][kHcRank];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    slora[m][tid] = lora[static_cast<size_t>(m) * kHcRank + tid];
  }
  __syncthreads();

  const int j = blockIdx.x * 8 + warp;
  if (j >= kHcHidden) return;

  float part[kHcStreams][M];
#pragma unroll
  for (int s = 0; s < kHcStreams; ++s) {
#pragma unroll
    for (int m = 0; m < M; ++m) part[s][m] = 0.0f;
  }
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int rank = (c << 5) + lane;
    float lv[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      lv[m] = __half2float(slora[m][rank]);
    }
#pragma unroll
    for (int s = 0; s < kHcStreams; ++s) {
      const float wv = __half2float(
          w[(static_cast<size_t>(s) * kHcHidden + j) * kHcRank + rank]);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        part[s][m] = fmaf(wv, lv[m], part[s][m]);
      }
    }
  }
#pragma unroll
  for (int s = 0; s < kHcStreams; ++s) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        part[s][m] += __shfl_down_sync(0xffffffffu, part[s][m], off);
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float acc = 0.0f;
#pragma unroll
      for (int s = 0; s < kHcStreams; ++s) {
        const float g = __half2float(__float2half_rn(part[s][m]));
        const float xv = __half2float(
            x[static_cast<size_t>(m) * kHcX + s * kHcHidden + j]);
        acc += hc_sigmoid(g) * xv;
      }
      out[static_cast<size_t>(m) * kHcHidden + j] =
          __float2half_rn(acc / static_cast<float>(kHcStreams));
    }
  }
}

std::tuple<torch::Tensor, torch::Tensor> skinny_gguf_hc_down_silu_inject_sm70(
    torch::Tensor xn, torch::Tensor down_w, bool use_combine) {
  TORCH_CHECK(xn.is_cuda() && down_w.is_cuda(), "HC fused op needs CUDA");
  TORCH_CHECK(xn.scalar_type() == torch::kHalf &&
                  down_w.scalar_type() == torch::kHalf,
              "HC fused op needs fp16");
  TORCH_CHECK(xn.is_contiguous() && down_w.is_contiguous(),
              "HC fused op needs contiguous tensors");
  TORCH_CHECK(xn.dim() == 2 && down_w.dim() == 2, "HC fused op expects 2D");
  const int M = static_cast<int>(xn.size(0));
  const int K = static_cast<int>(xn.size(1));
  TORCH_CHECK(K == kHcX, "HC fused op expects xn width 8192");
  TORCH_CHECK(M >= 1 && M <= 10, "HC fused op supports M=1..10");
  const int n_out = use_combine ? kHcCombineRows : kHcRank;
  TORCH_CHECK(down_w.size(0) == n_out && down_w.size(1) == K,
              "HC fused down weight shape mismatch");
  auto opts = xn.options();
  auto lora = torch::empty({M, kHcRank}, opts);
  auto inject = torch::empty({M, use_combine ? kHcStreams : 0}, opts);
  auto stream = at::cuda::getCurrentCUDAStream();
  const half* xp = reinterpret_cast<const half*>(xn.data_ptr<at::Half>());
  const half* wp = reinterpret_cast<const half*>(down_w.data_ptr<at::Half>());
  half* lp = reinterpret_cast<half*>(lora.data_ptr<at::Half>());
  half* ip = use_combine
                 ? reinterpret_cast<half*>(inject.data_ptr<at::Half>())
                 : nullptr;
#define LAUNCH_HC_DOWN(MV)                                                \
  hc_down_silu_inject_kernel<MV><<<(n_out + 1) / 2, 256, 0, stream>>>(    \
      xp, wp, lp, ip, K, n_out, use_combine)
  switch (M) {
    case 1: LAUNCH_HC_DOWN(1); break;
    case 2: LAUNCH_HC_DOWN(2); break;
    case 3: LAUNCH_HC_DOWN(3); break;
    case 4: LAUNCH_HC_DOWN(4); break;
    case 5: LAUNCH_HC_DOWN(5); break;
    case 6: LAUNCH_HC_DOWN(6); break;
    case 7: LAUNCH_HC_DOWN(7); break;
    case 8: LAUNCH_HC_DOWN(8); break;
    case 9: LAUNCH_HC_DOWN(9); break;
    case 10: LAUNCH_HC_DOWN(10); break;
    default: TORCH_CHECK(false, "unsupported HC M");
  }
#undef LAUNCH_HC_DOWN
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {lora, inject};
}

torch::Tensor skinny_gguf_hc_up_gate_mix_sm70(torch::Tensor xn,
                                               torch::Tensor lora,
                                               torch::Tensor up_w) {
  TORCH_CHECK(xn.is_cuda() && lora.is_cuda() && up_w.is_cuda(),
              "HC fused op needs CUDA");
  TORCH_CHECK(xn.scalar_type() == torch::kHalf &&
                  lora.scalar_type() == torch::kHalf &&
                  up_w.scalar_type() == torch::kHalf,
              "HC fused op needs fp16");
  TORCH_CHECK(xn.is_contiguous() && lora.is_contiguous() &&
                  up_w.is_contiguous(),
              "HC fused op needs contiguous tensors");
  TORCH_CHECK(xn.dim() == 2 && lora.dim() == 2 && up_w.dim() == 2,
              "HC fused op expects 2D");
  const int M = static_cast<int>(xn.size(0));
  TORCH_CHECK(xn.size(1) == kHcX, "HC fused op expects xn width 8192");
  TORCH_CHECK(M >= 1 && M <= 10, "HC fused op supports M=1..10");
  TORCH_CHECK(lora.size(0) == M && lora.size(1) == kHcRank,
              "HC fused lora shape mismatch");
  TORCH_CHECK(up_w.size(0) == kHcX && up_w.size(1) == kHcRank,
              "HC fused up weight shape mismatch");
  auto out = torch::empty({M, kHcHidden}, xn.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  const half* xp = reinterpret_cast<const half*>(xn.data_ptr<at::Half>());
  const half* lp = reinterpret_cast<const half*>(lora.data_ptr<at::Half>());
  const half* wp = reinterpret_cast<const half*>(up_w.data_ptr<at::Half>());
  half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
#define LAUNCH_HC_UP(MV)                                                \
  hc_up_gate_mix_kernel<MV><<<kHcHidden / 8, 256, 0, stream>>>(         \
      xp, lp, wp, op)
  switch (M) {
    case 1: LAUNCH_HC_UP(1); break;
    case 2: LAUNCH_HC_UP(2); break;
    case 3: LAUNCH_HC_UP(3); break;
    case 4: LAUNCH_HC_UP(4); break;
    case 5: LAUNCH_HC_UP(5); break;
    case 6: LAUNCH_HC_UP(6); break;
    case 7: LAUNCH_HC_UP(7); break;
    case 8: LAUNCH_HC_UP(8); break;
    case 9: LAUNCH_HC_UP(9); break;
    case 10: LAUNCH_HC_UP(10); break;
    default: TORCH_CHECK(false, "unsupported HC M");
  }
#undef LAUNCH_HC_UP
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace gguf_skinny_hc_sm70
