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
#include <mma.h>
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

// ---------------------------------------------------------------------------
// WMMA (16x16x16) versions, one launch per mixer for any M <= 16 (patch 25).
//
// Why: at M > 5 the engine fell back to two cutlass 16x16 GEMMs plus a chain of
// small kernels (lora / injection slices, hc_silu, hc_gate_mix, residual
// elementwise): ~3.8 ms per two-stream step (84 mixers x ~45 us).
// The weights are already fp16 (prepared at load), so nothing is dequantized:
// stream each weight once through a tensor core and do the epilogues in the same
// launch. Rows M..15 are zero padding and are never written back.
// Both kernels are memory-bound (about 4.2-4.5 MB of weights per op, ~500 GB/s
// at boost clocks, about half that with the SM clock locked at 700 MHz), so
// their time is flat in M and does not follow the SM clock the way the dp4a
// pair does: pair of 17-19 us at boost, ~35-38 us at 700 MHz (V100 @150 W).
//
//   down: xn[M,8192] x down_w[272|256,8192]^T -> fp16, then
//         lora = fp16(silu(down / 4)) for n < 256, injection = down for 256..260.
//         N is only 17 tiles, so K is split 8 ways (blockIdx.y, 4 warps x 256 k
//         each) to fill the GPU;
//         every block writes its partial and the last one to arrive for a tile
//         sums the 8 partials in a fixed order (deterministic) and does the
//         epilogue. The arrival counter is reset by that last block.
//   up:   lora[M,256] x up_w[8192,256]^T -> fp16 gate, then
//         out = fp16(sum_s sigmoid(gate_s) * x_s / 4). One block per 16 columns,
//         one warp per stream, combined in shared memory.
// Rounding boundaries are the ones of F.linear + hc_silu / hc_gate_mix (each
// GEMM result is rounded to fp16 before the epilogue).
//
// Volta's wmma::load_matrix_sync from global memory issues eight 2-byte loads per
// thread (128 loads for a 512 B tile), which measured 20 us per op. So each lane
// moves 16 B pieces of the tiles into shared memory with plain vector loads and
// the fragments are loaded from there.
// ---------------------------------------------------------------------------

constexpr int kHcDownSplits = 8;  // 8192 / 8 = 1024 k per block, 256 per warp
constexpr int kHcStageLd = 40;    // 32 staged halves + 8 to spread rows over banks

__global__ __launch_bounds__(128) void hc_down_wmma_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    half* __restrict__ lora, half* __restrict__ inject, float* __restrict__ part,
    int* __restrict__ counter, int M, int n_out, bool use_combine) {
  using namespace nvcuda;
  constexpr int kWarps = 4;  // 8 rounds x 32 k = 256 k per warp
  __shared__ half astage[kWarps][16][kHcStageLd];
  __shared__ half bstage[kWarps][16][kHcStageLd];
  __shared__ float red[kWarps][16][16];
  __shared__ int last;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n0 = blockIdx.x * 16;
  const int kbase = blockIdx.y * (kWarps * 256) + warp * 256;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
  wmma::fill_fragment(acc, 0.0f);
  // Each lane carries, for every one of the 8 rounds of 32 k, two 16 B pieces of
  // A (x rows br, br+8) and two of B (w rows n0+br, n0+br+8), all loaded up front
  // (128 registers; with 128-thread blocks occupancy is not the limit). Loading
  // one round ahead measured the same: the kernel is bound by weight bytes.
  const int br = lane >> 2, bc = lane & 3;
  const half* wrow = w + static_cast<size_t>(n0 + br) * kHcX + kbase + bc * 8;
  const half* xrow = x + static_cast<size_t>(br) * kHcX + kbase + bc * 8;
  const bool xv0 = br < M, xv1 = br + 8 < M;
  // With use_combine only 260 of the 272 weight rows carry data; the 12 padding
  // rows of the last tile (about 4% of the bytes) are not read.
  const bool wv0 = !use_combine || n0 + br < kHcRank + kHcStreams,
             wv1 = !use_combine || n0 + br + 8 < kHcRank + kHcStreams;
#define HC_DOWN_PIECES(R) uint4 a0##R, a1##R, b0##R, b1##R;
  HC_DOWN_PIECES(0) HC_DOWN_PIECES(1) HC_DOWN_PIECES(2) HC_DOWN_PIECES(3)
  HC_DOWN_PIECES(4) HC_DOWN_PIECES(5) HC_DOWN_PIECES(6) HC_DOWN_PIECES(7)
#define HC_DOWN_LOAD(R)                                                          \
  a0##R = xv0 ? __ldg(reinterpret_cast<const uint4*>(xrow + (R) * 32))          \
              : make_uint4(0u, 0u, 0u, 0u);                                      \
  a1##R = xv1 ? __ldg(reinterpret_cast<const uint4*>(xrow + 8 * kHcX + (R) * 32)) \
              : make_uint4(0u, 0u, 0u, 0u);                                      \
  b0##R = wv0 ? __ldg(reinterpret_cast<const uint4*>(wrow + (R) * 32))           \
              : make_uint4(0u, 0u, 0u, 0u);                                      \
  b1##R = wv1 ? __ldg(reinterpret_cast<const uint4*>(wrow + 8 * kHcX + (R) * 32)) \
              : make_uint4(0u, 0u, 0u, 0u);
  HC_DOWN_LOAD(0) HC_DOWN_LOAD(1) HC_DOWN_LOAD(2) HC_DOWN_LOAD(3)
  HC_DOWN_LOAD(4) HC_DOWN_LOAD(5) HC_DOWN_LOAD(6) HC_DOWN_LOAD(7)
#define HC_DOWN_ROUND(R)                                                         \
  {                                                                             \
    half* as = &astage[warp][0][0];                                              \
    half* bs = &bstage[warp][0][0];                                              \
    *reinterpret_cast<uint4*>(as + br * kHcStageLd + bc * 8) = a0##R;            \
    *reinterpret_cast<uint4*>(as + (br + 8) * kHcStageLd + bc * 8) = a1##R;      \
    *reinterpret_cast<uint4*>(bs + br * kHcStageLd + bc * 8) = b0##R;            \
    *reinterpret_cast<uint4*>(bs + (br + 8) * kHcStageLd + bc * 8) = b1##R;      \
    __syncwarp();  /* the stage belongs to this warp alone */                    \
    wmma::load_matrix_sync(a, as, kHcStageLd);                                   \
    wmma::load_matrix_sync(b, bs, kHcStageLd);                                   \
    wmma::mma_sync(acc, a, b, acc);                                              \
    wmma::load_matrix_sync(a, as + 16, kHcStageLd);                              \
    wmma::load_matrix_sync(b, bs + 16, kHcStageLd);                              \
    wmma::mma_sync(acc, a, b, acc);                                              \
    __syncwarp();                                                                \
  }
  HC_DOWN_ROUND(0) HC_DOWN_ROUND(1) HC_DOWN_ROUND(2) HC_DOWN_ROUND(3)
  HC_DOWN_ROUND(4) HC_DOWN_ROUND(5) HC_DOWN_ROUND(6) HC_DOWN_ROUND(7)
#undef HC_DOWN_ROUND
#undef HC_DOWN_LOAD
#undef HC_DOWN_PIECES
  wmma::store_matrix_sync(&red[warp][0][0], acc, 16, wmma::mem_row_major);
  __syncthreads();
  // Block partial (fixed order over the 4 warps) -> workspace [tile][split][256].
  float* outp = part + (blockIdx.x * kHcDownSplits + blockIdx.y) * 256;
  for (int t = threadIdx.x; t < 256; t += 128) {  // 128 threads, 256 elements
    const int m = t >> 4, n = t & 15;
    outp[t] = (red[0][m][n] + red[1][m][n]) + (red[2][m][n] + red[3][m][n]);
  }
  __syncthreads();  // every thread's partial is issued before the arrival signal
  if (threadIdx.x == 0) {
    __threadfence();  // ... and visible to the block that reads them
    last = atomicAdd(&counter[blockIdx.x], 1) == kHcDownSplits - 1;
    __threadfence();
    if (last) counter[blockIdx.x] = 0;  // ready for the next launch
  }
  __syncthreads();
  if (!last) return;
  // Last block of this tile: sum the splits in fixed order, then the epilogue.
  for (int t = threadIdx.x; t < 256; t += 128) {
    const int m = t >> 4, n = t & 15;
    if (m < M) {
      const float* base = part + blockIdx.x * kHcDownSplits * 256 + t;
      float sum = 0.0f;
      for (int sp = 0; sp < kHcDownSplits; ++sp) sum += base[sp * 256];
      const half h = __float2half_rn(sum);
      if (n0 + n < kHcRank) {
        const float v = __half2float(h) / static_cast<float>(kHcStreams);
        lora[static_cast<size_t>(m) * kHcRank + n0 + n] =
            __float2half_rn(v * hc_sigmoid(v));
      } else if (use_combine && n0 + n < kHcRank + kHcStreams) {
        inject[static_cast<size_t>(m) * kHcStreams + (n0 + n - kHcRank)] = h;
      }
    }
  }
}

__global__ __launch_bounds__(128) void hc_up_wmma_kernel(
    const half* __restrict__ x, const half* __restrict__ lora,
    const half* __restrict__ w, half* __restrict__ out, int M) {
  using namespace nvcuda;
  __shared__ half astage[16][kHcRank + 8];
  __shared__ half bstage[kHcStreams][16][kHcStageLd];
  __shared__ float red[kHcStreams][16][16];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;  // warp = stream
  const int j0 = blockIdx.x * 16;
  // Per lane, the two 16 B pieces of B for each of the 8 rounds, all loaded up
  // front (see the down kernel for why).
  const int br = lane >> 2, bc = lane & 3;
  const half* wrow =
      w + (static_cast<size_t>(warp) * kHcHidden + j0 + br) * kHcRank + bc * 8;
#define HC_UP_PIECES(R) uint4 b0##R, b1##R;
  HC_UP_PIECES(0) HC_UP_PIECES(1) HC_UP_PIECES(2) HC_UP_PIECES(3)
  HC_UP_PIECES(4) HC_UP_PIECES(5) HC_UP_PIECES(6) HC_UP_PIECES(7)
#define HC_UP_LOAD(R)                                                           \
  b0##R = __ldg(reinterpret_cast<const uint4*>(wrow + (R) * 32));                \
  b1##R = __ldg(reinterpret_cast<const uint4*>(wrow + 8 * kHcRank + (R) * 32));
  HC_UP_LOAD(0) HC_UP_LOAD(1) HC_UP_LOAD(2) HC_UP_LOAD(3)
  HC_UP_LOAD(4) HC_UP_LOAD(5) HC_UP_LOAD(6) HC_UP_LOAD(7)
  // The x values of the epilogue, requested up front (no measured difference;
  // the kernel is bound by weight bytes, but there is no reason to wait for them).
  float xin[2][kHcStreams];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int m = (threadIdx.x + 128 * e) >> 4;
#pragma unroll
    for (int st = 0; st < kHcStreams; ++st) {
      const half v = m < M
                         ? __ldg(x + static_cast<size_t>(m) * kHcX +
                                 st * kHcHidden + j0 + (threadIdx.x & 15))
                         : __float2half_rn(0.0f);
      xin[e][st] = __half2float(v);
    }
  }
  for (int i = threadIdx.x; i < 16 * (kHcRank / 8); i += 128) {
    const int row = i / (kHcRank / 8), c = i % (kHcRank / 8);
    const uint4 v = row < M
                        ? reinterpret_cast<const uint4*>(lora + row * kHcRank)[c]
                        : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&astage[row][c * 8]) = v;
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a, a2;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
  wmma::fill_fragment(acc, 0.0f);
  __syncthreads();  // astage is written by the whole block
#define HC_UP_ROUND(R)                                                          \
  {                                                                             \
    half* bs = &bstage[warp][0][0];                                              \
    *reinterpret_cast<uint4*>(bs + br * kHcStageLd + bc * 8) = b0##R;            \
    *reinterpret_cast<uint4*>(bs + (br + 8) * kHcStageLd + bc * 8) = b1##R;      \
    __syncwarp();  /* the stage belongs to this warp alone */                    \
    wmma::load_matrix_sync(a, &astage[0][(R) * 32], kHcRank + 8);                \
    wmma::load_matrix_sync(a2, &astage[0][(R) * 32 + 16], kHcRank + 8);          \
    wmma::load_matrix_sync(b, bs, kHcStageLd);                                   \
    wmma::mma_sync(acc, a, b, acc);                                              \
    wmma::load_matrix_sync(b, bs + 16, kHcStageLd);                              \
    wmma::mma_sync(acc, a2, b, acc);                                             \
    __syncwarp();                                                                \
  }
  HC_UP_ROUND(0) HC_UP_ROUND(1) HC_UP_ROUND(2) HC_UP_ROUND(3)
  HC_UP_ROUND(4) HC_UP_ROUND(5) HC_UP_ROUND(6) HC_UP_ROUND(7)
#undef HC_UP_ROUND
#undef HC_UP_LOAD
#undef HC_UP_PIECES
  wmma::store_matrix_sync(&red[warp][0][0], acc, 16, wmma::mem_row_major);
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int idx = threadIdx.x + 128 * e, m = idx >> 4, j = idx & 15;
    if (m >= M) continue;
    float accm = 0.0f;
#pragma unroll
    for (int s = 0; s < kHcStreams; ++s) {
      const float g = __half2float(__float2half_rn(red[s][m][j]));
      accm = fmaf(hc_sigmoid(g),
                  xin[e][s],
                  accm);
    }
    out[static_cast<size_t>(m) * kHcHidden + j0 + j] =
        __float2half_rn(accm / static_cast<float>(kHcStreams));
  }
}

void hc_check_x(const torch::Tensor& xn, const char* who) {
  TORCH_CHECK(xn.is_cuda() && xn.scalar_type() == torch::kHalf && xn.is_contiguous(),
              who, ": needs a contiguous fp16 CUDA tensor");
  TORCH_CHECK(xn.dim() == 2 && xn.size(1) == kHcX, who, ": expects xn [M, 8192]");
  TORCH_CHECK(xn.size(0) >= 1 && xn.size(0) <= 16, who, ": supports M=1..16");
}

void hc_check_w(const torch::Tensor& w, int64_t rows, int64_t cols, const char* who) {
  TORCH_CHECK(w.is_cuda() && w.scalar_type() == torch::kHalf && w.is_contiguous() &&
                  w.dim() == 2 && w.size(0) == rows && w.size(1) == cols,
              who, ": weight shape mismatch");
}

std::tuple<torch::Tensor, torch::Tensor> skinny_gguf_hc_down_wmma_sm70(
    torch::Tensor xn, torch::Tensor down_w, bool use_combine) {
  const int n_out = use_combine ? kHcCombineRows : kHcRank;
  hc_check_x(xn, "HC WMMA down");
  hc_check_w(down_w, n_out, kHcX, "HC WMMA down");
  const int M = static_cast<int>(xn.size(0));
  const int tiles = n_out / 16;
  auto lora = torch::empty({M, kHcRank}, xn.options());
  auto inject = torch::empty({M, use_combine ? kHcStreams : 0}, xn.options());
  auto part = torch::empty({tiles, kHcDownSplits, 256},
                           xn.options().dtype(torch::kFloat));
  // One arrival counter per tile, zeroed once and reset by the kernel itself.
  // Calls are ordered by the stream (decode runs from CUDA graphs on one stream).
  static torch::Tensor counter;
  if (!counter.defined() || counter.device() != xn.device())
    counter = torch::zeros({kHcCombineRows / 16}, xn.options().dtype(torch::kInt));
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(tiles, kHcDownSplits);
  hc_down_wmma_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<const half*>(xn.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(down_w.data_ptr<at::Half>()),
      reinterpret_cast<half*>(lora.data_ptr<at::Half>()),
      use_combine ? reinterpret_cast<half*>(inject.data_ptr<at::Half>()) : nullptr,
      part.data_ptr<float>(), counter.data_ptr<int>(), M, n_out, use_combine);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {lora, inject};
}

torch::Tensor skinny_gguf_hc_up_wmma_sm70(torch::Tensor xn, torch::Tensor lora,
                                           torch::Tensor up_w) {
  hc_check_x(xn, "HC WMMA up");
  hc_check_w(up_w, kHcX, kHcRank, "HC WMMA up");
  hc_check_w(lora, xn.size(0), kHcRank, "HC WMMA up");
  const int M = static_cast<int>(xn.size(0));
  auto out = torch::empty({M, kHcHidden}, xn.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  hc_up_wmma_kernel<<<kHcHidden / 16, 128, 0, stream>>>(
      reinterpret_cast<const half*>(xn.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(lora.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(up_w.data_ptr<at::Half>()),
      reinterpret_cast<half*>(out.data_ptr<at::Half>()), M);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace gguf_skinny_hc_sm70
