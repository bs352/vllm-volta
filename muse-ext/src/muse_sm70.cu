// SPDX-License-Identifier: MITNC-1.0
// Muse-Glimmer 1.5 30B (SM70 / V100) standalone kernel extension.
//
// Namespace: muse_sm70 (loaded with torch.ops.load_library; no PyInit).
// Coexists with the Qwen4 GGUF extension gguf_skinny_sm70: separate package
// name, separate TORCH namespace, no exported C++ symbols.
//
// Kernels:
//   * muse_decode_attn_out: fused GQA paged decode attention for D=128,
//     Hq=16 / Hkv=1 per TP rank (Muse TP2), FP16 KV, causal decode with
//     optional sliding window (left window). Two stages: a persistent-grid
//     partition kernel (16 heads per CTA, online softmax, KV read once per
//     partition) and a tiny per-(batch, head) reduce kernel.
//   * (planned) NVFP4 QPN2 dense decode extras.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>

namespace muse_sm70 {

constexpr int kD = 128;
constexpr int kHeads = 16;      // query heads per CTA / per KV head
constexpr int kTile = 16;       // token tile staged in shared memory
constexpr int kThreads = 512;   // 16 warps, one warp per query head
constexpr int kPart = 64;       // tokens per partition (4 tiles)

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

template <int Part>
__global__ void __launch_bounds__(kThreads)
muse_decode_attn_partition_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ partial_out,
    float* __restrict__ max_logits,
    float* __restrict__ exp_sums,
    const int* __restrict__ block_table,
    const int* __restrict__ seq_lens,
    const int batch_size, const int max_num_blocks, const int block_size,
    const int64_t q_b_stride, const int64_t q_h_stride,
    const int64_t k_block_stride, const int64_t k_token_stride,
    const int64_t k_head_stride,
    const int64_t v_block_stride, const int64_t v_token_stride,
    const int64_t v_head_stride,
    const int64_t po_b_stride, const int64_t po_h_stride,
    const int64_t po_p_stride,
    const int64_t ml_b_stride, const int64_t ml_h_stride,
    const float scale, const int window_left) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __align__(16) __shared__ __half ks[kTile * kD];
  __align__(16) __shared__ __half vs[kTile * kD];
  __shared__ float wscore[kHeads][kTile];

  for (int b = 0; b < batch_size; ++b) {
    const int seq_len = seq_lens[b];
    if (seq_len <= 0) continue;
    const int min_tok =
        window_left >= 0 ? max(0, seq_len - 1 - window_left) : 0;
    const int p_lo = min_tok / Part;
    const int p_hi = (seq_len - 1) / Part;

    float q0, q1, q2, q3;
    {
      const __half* qp =
          q + (int64_t)b * q_b_stride + (int64_t)warp * q_h_stride + lane * 4;
      const __half2* q2p = reinterpret_cast<const __half2*>(qp);
      const float2 f0 = __half22float2(q2p[0]);
      const float2 f1 = __half22float2(q2p[1]);
      q0 = f0.x;
      q1 = f0.y;
      q2 = f1.x;
      q3 = f1.y;
    }
    const int64_t po_base =
        (int64_t)b * po_b_stride + (int64_t)warp * po_h_stride;
    const int64_t ml_base =
        (int64_t)b * ml_b_stride + (int64_t)warp * ml_h_stride;

    for (int p = p_lo + blockIdx.x; p <= p_hi; p += gridDim.x) {
      const int part_start = max(p * Part, min_tok);
      const int part_end = min((p + 1) * Part, seq_len);
      float m = -1.0e30f;
      float s = 0.f;
      float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;

      for (int tile_start = part_start; tile_start < part_end;
           tile_start += kTile) {
        const int n_tok = min(kTile, part_end - tile_start);
        // Cooperative K/V tile load: 256 threads load K, 256 threads load V.
        if (tid < 256) {
          const int t = tid >> 4;
          const int vec = tid & 15;
          if (t < n_tok) {
            const int tok = tile_start + t;
            const int lb = tok / block_size;
            const int off = tok - lb * block_size;
            const int phys = block_table[b * max_num_blocks + lb];
            const int64_t base = (int64_t)phys * k_block_stride +
                                 (int64_t)off * k_token_stride;
            const uint4* src =
                reinterpret_cast<const uint4*>(k_cache + base + vec * 8);
            reinterpret_cast<uint4*>(ks + t * kD)[vec] = *src;
          }
        } else {
          const int tt = tid - 256;
          const int t = tt >> 4;
          const int vec = tt & 15;
          if (t < n_tok) {
            const int tok = tile_start + t;
            const int lb = tok / block_size;
            const int off = tok - lb * block_size;
            const int phys = block_table[b * max_num_blocks + lb];
            const int64_t base = (int64_t)phys * v_block_stride +
                                 (int64_t)off * v_token_stride;
            const uint4* src =
                reinterpret_cast<const uint4*>(v_cache + base + vec * 8);
            reinterpret_cast<uint4*>(vs + t * kD)[vec] = *src;
          }
        }
        __syncthreads();

        // QK: each warp owns one query head, lane holds 4 dims.
        float my_score = -1.0e30f;
#pragma unroll
        for (int t = 0; t < kTile; ++t) {
          if (t < n_tok) {
            const __half2* kp =
                reinterpret_cast<const __half2*>(ks + t * kD + lane * 4);
            const float2 k01 = __half22float2(kp[0]);
            const float2 k23 = __half22float2(kp[1]);
            float d = q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y;
            d = warp_reduce_sum(d) * scale;
            if (lane == t) my_score = d;
          }
        }
        const float tile_max = warp_reduce_max(lane < n_tok ? my_score : -1.0e30f);
        const float new_m = fmaxf(m, tile_max);
        const float alpha = expf(m - new_m);
        const float pw = (lane < n_tok) ? expf(my_score - new_m) : 0.f;
        const float tile_sum = warp_reduce_sum(pw);
        m = new_m;
        s = s * alpha + tile_sum;
        o0 *= alpha;
        o1 *= alpha;
        o2 *= alpha;
        o3 *= alpha;
        if (lane < kTile) wscore[warp][lane] = pw;
        __syncwarp();

        // PV: online-weight accumulation of the V tile.
#pragma unroll
        for (int t = 0; t < kTile; ++t) {
          if (t < n_tok) {
            const float wt = wscore[warp][t];
            const __half2* vp =
                reinterpret_cast<const __half2*>(vs + t * kD + lane * 4);
            const float2 v01 = __half22float2(vp[0]);
            const float2 v23 = __half22float2(vp[1]);
            o0 = fmaf(wt, v01.x, o0);
            o1 = fmaf(wt, v01.y, o1);
            o2 = fmaf(wt, v23.x, o2);
            o3 = fmaf(wt, v23.y, o3);
          }
        }
        __syncthreads();
      }

      const float inv_s = s > 0.f ? 1.f / s : 0.f;
      const int p_rel = p - p_lo;
      __half* po = partial_out + po_base + (int64_t)p_rel * po_p_stride + lane * 4;
      __half2* po2 = reinterpret_cast<__half2*>(po);
      po2[0] = __floats2half2_rn(o0 * inv_s, o1 * inv_s);
      po2[1] = __floats2half2_rn(o2 * inv_s, o3 * inv_s);
      if (lane == 0) {
        max_logits[ml_base + p_rel] = m;
        exp_sums[ml_base + p_rel] = s;
      }
    }
  }
}

template <int Part>
__global__ void muse_decode_attn_reduce_kernel(
    const __half* __restrict__ partial_out,
    const float* __restrict__ max_logits,
    const float* __restrict__ exp_sums,
    __half* __restrict__ out,
    const int* __restrict__ seq_lens,
    const int batch_size,
    const int64_t po_b_stride, const int64_t po_h_stride,
    const int64_t po_p_stride,
    const int64_t ml_b_stride, const int64_t ml_h_stride,
    const int64_t out_b_stride, const int64_t out_h_stride,
    const int window_left) {
  extern __shared__ float weights[];
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;  // 0..127
  __half* const op =
      out + (int64_t)b * out_b_stride + (int64_t)h * out_h_stride + d;
  const int seq_len = seq_lens[b];
  if (seq_len <= 0) {
    *op = __float2half(0.f);
    return;
  }
  const int min_tok = window_left >= 0 ? max(0, seq_len - 1 - window_left) : 0;
  const int p_lo = min_tok / Part;
  const int p_hi = (seq_len - 1) / Part;
  const int64_t ml_base =
      (int64_t)b * ml_b_stride + (int64_t)h * ml_h_stride;
  const int64_t po_base =
      (int64_t)b * po_b_stride + (int64_t)h * po_h_stride;

  const int nt = blockDim.x;
  float local_max = -1.0e30f;
  for (int p = p_lo + d; p <= p_hi; p += nt)
    local_max = fmaxf(local_max, max_logits[ml_base + (p - p_lo)]);
  local_max = warp_reduce_max(local_max);
  __shared__ float sh_warp[4];
  if ((d & 31) == 0) sh_warp[d >> 5] = local_max;
  __syncthreads();
  const float M =
      fmaxf(fmaxf(sh_warp[0], sh_warp[1]), fmaxf(sh_warp[2], sh_warp[3]));

  float local_sum = 0.f;
  for (int p = p_lo + d; p <= p_hi; p += nt) {
    const float w =
        expf(max_logits[ml_base + (p - p_lo)] - M) *
        exp_sums[ml_base + (p - p_lo)];
    weights[p - p_lo] = w;
    local_sum += w;
  }
  local_sum = warp_reduce_sum(local_sum);
  if ((d & 31) == 0) sh_warp[d >> 5] = local_sum;
  __syncthreads();
  const float total = sh_warp[0] + sh_warp[1] + sh_warp[2] + sh_warp[3];
  const float inv_total = total > 0.f ? 1.f / total : 0.f;

  float acc = 0.f;
  for (int p = p_lo; p <= p_hi; ++p) {
    acc = fmaf(weights[p - p_lo],
               __half2float(partial_out[po_base +
                                        (int64_t)(p - p_lo) * po_p_stride + d]),
               acc);
  }
  *op = __float2half(acc * inv_total);
}


template <int Part>
__global__ void __launch_bounds__(256)
muse_decode_attn_weight_kernel(const float* __restrict__ max_logits,
                               float* __restrict__ exp_sums,
                               const int* __restrict__ seq_lens,
                               const int batch_size, const int64_t ml_b_stride,
                               const int64_t ml_h_stride, const int window_left) {
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int seq_len = seq_lens[b];
  extern __shared__ float sh_w[];
  __shared__ float sh_red[8];
  const int64_t base =
      (int64_t)b * ml_b_stride + (int64_t)h * ml_h_stride;
  int nparts = 0;
  if (seq_len > 0) {
    const int min_tok =
        window_left >= 0 ? max(0, seq_len - 1 - window_left) : 0;
    const int p_lo = min_tok / Part;
    const int p_hi = (seq_len - 1) / Part;
    nparts = p_hi - p_lo + 1;
  }
  float lmax = -1.0e30f;
  for (int i = tid; i < nparts; i += blockDim.x) {
    const float m = max_logits[base + i];
    sh_w[i] = m;
    lmax = fmaxf(lmax, m);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
  if ((tid & 31) == 0) sh_red[tid >> 5] = lmax;
  __syncthreads();
  float m = sh_red[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) m = fmaxf(m, sh_red[i]);
  float lsum = 0.0f;
  for (int i = tid; i < nparts; i += blockDim.x) {
    const float w = expf(sh_w[i] - m) * exp_sums[base + i];
    sh_w[i] = w;
    lsum += w;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
  if ((tid & 31) == 0) sh_red[tid >> 5] = lsum;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += sh_red[i];
  const float inv = tot > 0.0f ? 1.0f / tot : 0.0f;
  for (int i = tid; i < nparts; i += blockDim.x)
    exp_sums[base + i] = sh_w[i] * inv;
}

template <int Part, int DSplit>
__global__ void __launch_bounds__(512)
muse_decode_attn_combine_kernel(const __half* __restrict__ partial_out,
                                const float* __restrict__ weights,
                                const int* __restrict__ seq_lens,
                                __half* __restrict__ out,
                                const int batch_size,
                                const int64_t po_b_stride,
                                const int64_t po_h_stride,
                                const int64_t po_p_stride,
                                const int64_t w_b_stride,
                                const int64_t w_h_stride,
                                const int64_t out_b_stride,
                                const int64_t out_h_stride,
                                const int window_left) {
  constexpr int kChunk = kD / DSplit;  // dims per block
  constexpr int kPLanes = 512 / kChunk;
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int dim_base = blockIdx.z * kChunk;
  const int tid = threadIdx.x;
  const int dl = tid & (kChunk - 1);
  const int pl = tid >> (kChunk == 16 ? 4 : 5);
  __shared__ float sh_red[kPLanes * kChunk];
  const int seq_len = seq_lens[b];
  int nparts = 0;
  if (seq_len > 0) {
    const int min_tok =
        window_left >= 0 ? max(0, seq_len - 1 - window_left) : 0;
    const int p_lo = min_tok / Part;
    const int p_hi = (seq_len - 1) / Part;
    nparts = p_hi - p_lo + 1;
  }
  const __half* po = partial_out + (int64_t)b * po_b_stride +
                     (int64_t)h * po_h_stride + dim_base + dl;
  const float* w = weights + (int64_t)b * w_b_stride + (int64_t)h * w_h_stride;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  int p = pl;
  for (; p + 3 * kPLanes < nparts; p += 4 * kPLanes) {
    a0 = fmaf(w[p], __half2float(po[(int64_t)p * po_p_stride]), a0);
    a1 = fmaf(w[p + kPLanes],
              __half2float(po[(int64_t)(p + kPLanes) * po_p_stride]), a1);
    a2 = fmaf(w[p + 2 * kPLanes],
              __half2float(po[(int64_t)(p + 2 * kPLanes) * po_p_stride]), a2);
    a3 = fmaf(w[p + 3 * kPLanes],
              __half2float(po[(int64_t)(p + 3 * kPLanes) * po_p_stride]), a3);
  }
  for (; p < nparts; p += kPLanes)
    a0 = fmaf(w[p], __half2float(po[(int64_t)p * po_p_stride]), a0);
  float acc = (a0 + a1) + (a2 + a3);
  sh_red[pl * kChunk + dl] = acc;
  __syncthreads();
  if (pl == 0) {
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < kPLanes; ++i) tot += sh_red[i * kChunk + dl];
    out[(int64_t)b * out_b_stride + (int64_t)h * out_h_stride + dim_base + dl] =
        __float2half_rn(tot);
  }
}

template <int Part>
void launch_decode_attn_reduce(at::Tensor& out, const at::Tensor& partial_out,
                               at::Tensor& max_logits, at::Tensor& exp_sums,
                               const at::Tensor& seq_lens,
                               const int64_t max_parts,
                               const int window_left) {
  const c10::cuda::CUDAGuard guard(out.device());
  const int batch_size = static_cast<int>(out.size(0));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const size_t weight_slots = static_cast<size_t>(max_parts);
  const dim3 wgrid(static_cast<unsigned>(batch_size), kHeads, 1);
  muse_decode_attn_weight_kernel<Part>
      <<<wgrid, 256, weight_slots * sizeof(float), stream>>>(
          max_logits.data_ptr<float>(), exp_sums.data_ptr<float>(),
          seq_lens.data_ptr<int>(), batch_size, max_logits.stride(0),
          max_logits.stride(1), window_left);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const dim3 cgrid(static_cast<unsigned>(batch_size), kHeads, 4);
  muse_decode_attn_combine_kernel<Part, 4><<<cgrid, 512, 0, stream>>>(
      reinterpret_cast<const __half*>(partial_out.data_ptr<at::Half>()),
      exp_sums.data_ptr<float>(), seq_lens.data_ptr<int>(),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), batch_size,
      partial_out.stride(0), partial_out.stride(1), partial_out.stride(2),
      exp_sums.stride(0), exp_sums.stride(1), out.stride(0), out.stride(1),
      window_left);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void check_inputs(const at::Tensor& out, const at::Tensor& q,
                  const at::Tensor& k_cache, const at::Tensor& v_cache,
                  const at::Tensor& block_table, const at::Tensor& seq_lens,
                  const at::Tensor& partial_out, const at::Tensor& max_logits,
                  const at::Tensor& exp_sums, const int64_t max_parts) {
  TORCH_CHECK(out.is_cuda() && q.is_cuda() && k_cache.is_cuda() &&
                  v_cache.is_cuda() && block_table.is_cuda() &&
                  seq_lens.is_cuda() && partial_out.is_cuda() &&
                  max_logits.is_cuda() && exp_sums.is_cuda(),
              "muse_decode_attn_out requires CUDA tensors");
  TORCH_CHECK(q.scalar_type() == at::kHalf && out.scalar_type() == at::kHalf,
              "q/out must be float16");
  TORCH_CHECK(k_cache.scalar_type() == at::kHalf &&
                  v_cache.scalar_type() == at::kHalf,
              "KV cache must be float16");
  TORCH_CHECK(partial_out.scalar_type() == at::kHalf,
              "partial_out must be float16");
  TORCH_CHECK(max_logits.scalar_type() == at::kFloat &&
                  exp_sums.scalar_type() == at::kFloat,
              "stats must be float32");
  TORCH_CHECK(q.dim() == 3 && q.size(1) == kHeads && q.size(2) == kD,
              "q must be [B, 16, 128]");
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == 1 &&
                  k_cache.size(3) == kD && v_cache.sizes() == k_cache.sizes(),
              "kv cache must be [nb, block_size, 1, 128]");
  TORCH_CHECK(block_table.scalar_type() == at::kInt && seq_lens.scalar_type() == at::kInt,
              "block_table/seq_lens must be int32");
  TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == q.size(0),
              "block_table must be [B, max_blocks]");
  TORCH_CHECK(partial_out.dim() == 4 && partial_out.size(0) == q.size(0) &&
                  partial_out.size(1) == kHeads &&
                  partial_out.size(2) >= max_parts && partial_out.size(3) == kD,
              "partial_out must be [B, 16, >=max_parts, 128]");
}

template <int Part>
void launch_decode_attn(at::Tensor& out, const at::Tensor& q,
                        const at::Tensor& k_cache, const at::Tensor& v_cache,
                        const at::Tensor& block_table,
                        const at::Tensor& seq_lens, at::Tensor& partial_out,
                        at::Tensor& max_logits, at::Tensor& exp_sums,
                        double softmax_scale, int64_t window_left,
                        int64_t max_parts, int64_t grid_x) {
  const int batch_size = static_cast<int>(q.size(0));
  const int block_size = static_cast<int>(k_cache.size(1));
  const int max_num_blocks = static_cast<int>(block_table.size(1));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  muse_decode_attn_partition_kernel<Part>
      <<<static_cast<unsigned>(grid_x), kThreads, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(k_cache.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(v_cache.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(partial_out.data_ptr<at::Half>()),
          max_logits.data_ptr<float>(), exp_sums.data_ptr<float>(),
          block_table.data_ptr<int>(), seq_lens.data_ptr<int>(), batch_size,
          max_num_blocks, block_size, q.stride(0), q.stride(1),
          k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
          v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
          partial_out.stride(0), partial_out.stride(1), partial_out.stride(2),
          max_logits.stride(0), max_logits.stride(1),
          static_cast<float>(softmax_scale), static_cast<int>(window_left));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  launch_decode_attn_reduce<Part>(out, partial_out, max_logits, exp_sums,
                                  seq_lens, max_parts,
                                  static_cast<int>(window_left));
}

void muse_decode_attn_out(at::Tensor out, at::Tensor q, at::Tensor k_cache,
                          at::Tensor v_cache, at::Tensor block_table,
                          at::Tensor seq_lens, at::Tensor partial_out,
                          at::Tensor max_logits, at::Tensor exp_sums,
                          double softmax_scale, int64_t window_left,
                          int64_t max_parts, int64_t grid_x,
                          int64_t part_size) {
  check_inputs(out, q, k_cache, v_cache, block_table, seq_lens, partial_out,
               max_logits, exp_sums, max_parts);
  const c10::cuda::CUDAGuard guard(q.device());
  if (part_size == 16) {
    launch_decode_attn<16>(out, q, k_cache, v_cache, block_table, seq_lens,
                           partial_out, max_logits, exp_sums, softmax_scale,
                           window_left, max_parts, grid_x);
  } else if (part_size == 32) {
    launch_decode_attn<32>(out, q, k_cache, v_cache, block_table, seq_lens,
                           partial_out, max_logits, exp_sums, softmax_scale,
                           window_left, max_parts, grid_x);
  } else {
    TORCH_CHECK(part_size == 64, "unsupported part_size ", part_size);
    launch_decode_attn<64>(out, q, k_cache, v_cache, block_table, seq_lens,
                           partial_out, max_logits, exp_sums, softmax_scale,
                           window_left, max_parts, grid_x);
  }
}


// ---------------------------------------------------------------------------
// NVFP4 QPN2 dense decode GEMV (native layout [N/32, K/16, lane, uint2]).
// Rebuilt from 1Cat-vLLM v1.6.1 csrc/sm70_turbomind/ops/nvfp4_qpn2_sm70.cu
// (Apache-2.0) with software-prefetched weight streaming and a wider choice
// of (TileColumns, SplitK, NAcc) launch configurations for Muse shapes.
// ---------------------------------------------------------------------------

constexpr int kQpn2Rows = 8;

__device__ __forceinline__ half2 fp8e4m3_to_half2_u8(uint8_t value) {
  const unsigned short bits =
      ((static_cast<unsigned short>(value) & 0x80u) << 8) |
      ((static_cast<unsigned short>(value) & 0x7fu) << 7);
  const half converted =
      __hmul(__ushort_as_half(bits), __ushort_as_half(0x5c00));
  return __halves2half2(converted, converted);
}

__device__ __forceinline__ half2 nvfp4_effective_scale_u8(uint8_t value,
                                                          float global_scale) {
  const half raw = __low2half(fp8e4m3_to_half2_u8(value));
  const half scaled =
      __float2half_rn(__fmul_rn(__half2float(raw), global_scale));
  return __halves2half2(scaled, scaled);
}

template <bool RebiasedScale>
__device__ __forceinline__ void dequant_e2m1x8_u8(unsigned packed,
                                                   half2 scale,
                                                   half2 output[4]) {
  constexpr unsigned kSign = 0x80008000u;
  constexpr unsigned kExponentMantissa = 0x0e000e00u;
  const half2 eff_scale =
      RebiasedScale ? __hmul2(scale, __float2half2_rn(16384.0f)) : scale;
  unsigned values[4];
  values[0] = ((packed << 12) & kSign) | ((packed << 9) & kExponentMantissa);
  values[1] = ((packed << 8) & kSign) | ((packed << 5) & kExponentMantissa);
  values[2] = ((packed << 4) & kSign) | ((packed << 1) & kExponentMantissa);
  values[3] = (packed & kSign) | ((packed >> 3) & kExponentMantissa);
#pragma unroll
  for (int index = 0; index < 4; ++index) {
    const half2 raw = *reinterpret_cast<half2*>(&values[index]);
    if constexpr (RebiasedScale) {
      output[index] = __hmul2(raw, eff_scale);
    } else {
      const half2 code = __hmul2(raw, __float2half2_rn(16384.0f));
      output[index] = __hmul2(code, eff_scale);
    }
  }
}

#define MUSE_SM70_QPN2_MMA(C, A0, A1, B0, B1)                       \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ uint2 muse_qpn2_load_codes(const uint8_t* base,
                                                      int group) {
  return __ldcs(reinterpret_cast<const uint2*>(base) +
                static_cast<size_t>(group) * 32);
}

template <int TileColumns, int SplitK, int NAcc, bool RebiasedScale,
          bool Prefetch, int KUnroll = 2>
__global__ void __launch_bounds__(TileColumns* SplitK,
                                  (TileColumns * SplitK <= 256)
                                      ? 4
                                      : ((TileColumns * SplitK <= 512) ? 2 : 1))
muse_qpn2_gemm_kernel(const uint8_t* __restrict__ codes,
                      const uint8_t* __restrict__ scales,
                      const half* __restrict__ input, half* __restrict__ out,
                      int n, int k, int m, float global_scale) {
  constexpr int QuadsPerTile = TileColumns / 8;
  __shared__ float partials[SplitK][kQpn2Rows * TileColumns];
  const int lane = threadIdx.x & 31;
  const int quadpair = (lane >> 2) & 3;
  const int warp =
      (threadIdx.x >> 5) * (32 / TileColumns) + quadpair / QuadsPerTile;
  const int output_tile = blockIdx.x;
  const int tile = output_tile * TileColumns / 32;
  const int mapped_lane =
      (lane & 19) |
      ((quadpair % QuadsPerTile +
        (output_tile % (32 / TileColumns)) * QuadsPerTile)
       << 2);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_base = blockIdx.y * kQpn2Rows;
  const int groups_k16 = k >> 4;
  const int groups_per_warp = groups_k16 / SplitK;
  const int group_begin = warp * groups_per_warp;
  const uint8_t* codes_base =
      codes + (static_cast<size_t>(tile) * groups_k16 * 32 + mapped_lane) * 8;
  const uint8_t* scale_ptr = scales +
                             static_cast<size_t>(tile) * groups_k16 * 32 +
                             mapped_lane;

  float accum[NAcc][8];
#pragma unroll
  for (int chain = 0; chain < NAcc; ++chain)
#pragma unroll
    for (int index = 0; index < 8; ++index) accum[chain][index] = 0.0f;

  auto process_group = [&](int group, uint2 packed, uint8_t raw_scale) {
    const half2 scale = nvfp4_effective_scale_u8(raw_scale, global_scale);
    half2 weights[8];
    dequant_e2m1x8_u8<RebiasedScale>(packed.x, scale, weights);
    dequant_e2m1x8_u8<RebiasedScale>(packed.y, scale, weights + 4);
    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
    const int row = row_base + local_row;
    const int safe_row = row < m ? row : 0;
    const half* input_row = input + static_cast<size_t>(safe_row) * k;
    const uint4 input01 =
        __ldg(reinterpret_cast<const uint4*>(input_row + group * 16));
    const uint4 input23 =
        __ldg(reinterpret_cast<const uint4*>(input_row + group * 16 + 8));
    const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
    const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
    MUSE_SM70_QPN2_MMA(accum[0], a0[0], a0[1], b[0], b[1]);
    MUSE_SM70_QPN2_MMA(accum[1 % NAcc], a0[2], a0[3], b[2], b[3]);
    MUSE_SM70_QPN2_MMA(accum[2 % NAcc], a1[0], a1[1], b[4], b[5]);
    MUSE_SM70_QPN2_MMA(accum[3 % NAcc], a1[2], a1[3], b[6], b[7]);
  };

  if constexpr (Prefetch) {
    const int last = group_begin + groups_per_warp - 1;
    uint2 c0 = muse_qpn2_load_codes(codes_base, group_begin);
    uint8_t s0 = __ldg(scale_ptr + static_cast<size_t>(group_begin) * 32);
    uint2 c1 = muse_qpn2_load_codes(codes_base, min(group_begin + 1, last));
    uint8_t s1 =
        __ldg(scale_ptr +
              static_cast<size_t>(min(group_begin + 1, last)) * 32);
#pragma unroll 1
    for (int i = 0; i < groups_per_warp; ++i) {
      const int group = group_begin + i;
      const uint2 packed = c0;
      const uint8_t raw_scale = s0;
      c0 = c1;
      s0 = s1;
      if (i + 2 < groups_per_warp) {
        c1 = muse_qpn2_load_codes(codes_base, group + 2);
        s1 = __ldg(scale_ptr + static_cast<size_t>(group + 2) * 32);
      }
      process_group(group, packed, raw_scale);
    }
  } else {
#pragma unroll KUnroll
    for (int group = group_begin; group < group_begin + groups_per_warp;
         ++group) {
      const uint2 packed = muse_qpn2_load_codes(codes_base, group);
      const uint8_t raw_scale =
          __ldg(scale_ptr + static_cast<size_t>(group) * 32);
      process_group(group, packed, raw_scale);
    }
  }

#pragma unroll
  for (int chain = 1; chain < NAcc; ++chain)
#pragma unroll
    for (int index = 0; index < 8; ++index)
      accum[0][index] += accum[chain][index];

#pragma unroll
  for (int index = 0; index < 8; ++index) {
    const int output_row =
        (index & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col =
        (index & 1) | (((lane >> 1) & 1) << 1) | ((index >> 2) << 2);
    partials[warp][output_row * TileColumns +
                   (quadpair % QuadsPerTile) * 8 + output_col] =
        accum[0][index];
  }
  __syncthreads();

  for (int element = threadIdx.x; element < kQpn2Rows * TileColumns;
       element += blockDim.x) {
    float value = 0.0f;
#pragma unroll
    for (int k_warp = 0; k_warp < SplitK; ++k_warp)
      value += partials[k_warp][element];
    const int output_row = row_base + element / TileColumns;
    const int output_col = element % TileColumns;
    if (output_row < m) {
      out[static_cast<size_t>(output_row) * n +
          output_tile * TileColumns + output_col] = __float2half(value);
    }
  }
}

template <int TileColumns, int SplitK, int NAcc, bool RebiasedScale,
          bool Prefetch>
void launch_qpn2_cfg(const uint8_t* codes, const uint8_t* scales,
                     const half* input, half* out, int n, int k, int m,
                     float global_scale, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(n / TileColumns),
                  static_cast<unsigned>((m + kQpn2Rows - 1) / kQpn2Rows));
  muse_qpn2_gemm_kernel<TileColumns, SplitK, NAcc, RebiasedScale, Prefetch>
      <<<grid, TileColumns * SplitK, 0, stream>>>(codes, scales, input, out, n,
                                                  k, m, global_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int TileColumns, int SplitK, int NAcc, bool RebiasedScale>
void dispatch_prefetch(const uint8_t* codes, const uint8_t* scales,
                       const half* input, half* out, int n, int k, int m,
                       float global_scale, bool prefetch, cudaStream_t stream) {
  if (prefetch) {
    launch_qpn2_cfg<TileColumns, SplitK, NAcc, RebiasedScale, true>(
        codes, scales, input, out, n, k, m, global_scale, stream);
  } else {
    launch_qpn2_cfg<TileColumns, SplitK, NAcc, RebiasedScale, false>(
        codes, scales, input, out, n, k, m, global_scale, stream);
  }
}

template <int TileColumns, int SplitK, bool RebiasedScale>
void dispatch_nacc(const uint8_t* codes, const uint8_t* scales,
                   const half* input, half* out, int n, int k, int m,
                   float global_scale, int nacc, bool prefetch,
                   cudaStream_t stream) {
  if (nacc == 1) {
    dispatch_prefetch<TileColumns, SplitK, 1, RebiasedScale>(
        codes, scales, input, out, n, k, m, global_scale, prefetch, stream);
  } else {
    dispatch_prefetch<TileColumns, SplitK, 2, RebiasedScale>(
        codes, scales, input, out, n, k, m, global_scale, prefetch, stream);
  }
}

template <int TileColumns, bool RebiasedScale>
void dispatch_splitk(const uint8_t* codes, const uint8_t* scales,
                     const half* input, half* out, int n, int k, int m,
                     float global_scale, int split_k, int nacc, bool prefetch,
                     cudaStream_t stream) {
  if (split_k == 8) {
    dispatch_nacc<TileColumns, 8, RebiasedScale>(
        codes, scales, input, out, n, k, m, global_scale, nacc, prefetch,
        stream);
  } else if (split_k == 16) {
    dispatch_nacc<TileColumns, 16, RebiasedScale>(
        codes, scales, input, out, n, k, m, global_scale, nacc, prefetch,
        stream);
  } else if (split_k == 32) {
    dispatch_nacc<TileColumns, 32, RebiasedScale>(
        codes, scales, input, out, n, k, m, global_scale, nacc, prefetch,
        stream);
  } else if (split_k == 12) {
    dispatch_nacc<TileColumns, 12, RebiasedScale>(
        codes, scales, input, out, n, k, m, global_scale, nacc, prefetch,
        stream);
  } else {
    TORCH_CHECK(false, "unsupported split_k ", split_k);
  }
}

void muse_qpn2_gemm_out(at::Tensor out, at::Tensor x, at::Tensor codes,
                        at::Tensor scales, double global_scale,
                        int64_t tile_columns, int64_t split_k, int64_t nacc,
                        bool prefetch) {
  TORCH_CHECK(out.is_cuda() && x.is_cuda() && codes.is_cuda() &&
                  scales.is_cuda(),
              "muse_qpn2_gemm_out requires CUDA tensors");
  TORCH_CHECK(out.scalar_type() == at::kHalf && x.scalar_type() == at::kHalf,
              "out/x must be float16");
  TORCH_CHECK(codes.scalar_type() == at::kByte, "codes must be uint8");
  TORCH_CHECK(codes.is_contiguous() && scales.is_contiguous() &&
                  x.is_contiguous() && out.is_contiguous(),
              "all tensors must be contiguous");
  TORCH_CHECK(out.dim() == 2 && x.dim() == 2 && codes.dim() == 2 &&
                  scales.dim() == 2,
              "expect 2D tensors");
  const int m = static_cast<int>(x.size(0));
  const int k = static_cast<int>(x.size(1));
  const int n = static_cast<int>(out.size(1));
  TORCH_CHECK(out.size(0) == m && codes.size(0) == n &&
                  codes.size(1) == k / 2 && scales.size(0) == n &&
                  scales.size(1) == k / 16 && k % 16 == 0,
              "incompatible shapes");
  TORCH_CHECK(k % 16 == 0 && (k / 16) % split_k == 0,
              "K/16 must be divisible by split_k");
  TORCH_CHECK(n % tile_columns == 0, "N must be divisible by tile_columns");
  TORCH_CHECK(m >= 1 && m <= 64, "unsupported M");
  const c10::cuda::CUDAGuard guard(x.device());
  const float gs = static_cast<float>(global_scale);
  const bool rebias = gs > 0.0f && gs <= 65504.0f / (16384.0f * 480.0f);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const uint8_t* codes_ptr = codes.data_ptr<uint8_t>();
  const uint8_t* scales_ptr = reinterpret_cast<const uint8_t*>(scales.data_ptr());
  const half* x_ptr = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  half* out_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  if (tile_columns == 32) {
    if (rebias)
      dispatch_splitk<32, true>(codes_ptr, scales_ptr, x_ptr, out_ptr, n, k, m,
                                gs, static_cast<int>(split_k),
                                static_cast<int>(nacc), prefetch, stream);
    else
      dispatch_splitk<32, false>(codes_ptr, scales_ptr, x_ptr, out_ptr, n, k,
                                 m, gs, static_cast<int>(split_k),
                                 static_cast<int>(nacc), prefetch, stream);
  } else if (tile_columns == 16) {
    if (rebias)
      dispatch_splitk<16, true>(codes_ptr, scales_ptr, x_ptr, out_ptr, n, k, m,
                                gs, static_cast<int>(split_k),
                                static_cast<int>(nacc), prefetch, stream);
    else
      dispatch_splitk<16, false>(codes_ptr, scales_ptr, x_ptr, out_ptr, n, k,
                                 m, gs, static_cast<int>(split_k),
                                 static_cast<int>(nacc), prefetch, stream);
  } else {
    TORCH_CHECK(false, "unsupported tile_columns ", tile_columns);
  }
}


// ---------------------------------------------------------------------------
// Fused Muse attention projections: q, k, v and attention output gate all
// consume the same normalized hidden state. One launch covers all tile CTAs
// (q/k/v/gate weight tiles run concurrently) and removes 3 launches per layer.
// ---------------------------------------------------------------------------
struct MuseQkvProj {
  const uint8_t* codes;
  const uint8_t* scales;
  __half* out;
  int n;
  float global_scale;
};

template <int SplitK, int NAcc, bool RebiasedScale, bool Prefetch,
          int KUnroll = 2>
__global__ void __launch_bounds__(32 * SplitK,
                                  SplitK <= 8 ? 4 : (SplitK <= 16 ? 2 : 1))
muse_qkv_gate_kernel(MuseQkvProj q, MuseQkvProj k, MuseQkvProj v, MuseQkvProj g,
                     const __half* __restrict__ x, int kdim, int m,
                     int nq, int nk, int nv) {
  __shared__ float partials[SplitK][kQpn2Rows * 32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  int tile_id = blockIdx.x;
  const int t_k = nq / 32;
  const int t_v = t_k + nk / 32;
  const int t_g = t_v + nv / 32;
  const uint8_t* codes;
  const uint8_t* scales;
  __half* out;
  int n;
  float gs;
  int local_tile;
  if (tile_id < t_k) {
    codes = q.codes; scales = q.scales; out = q.out; n = nq;
    gs = q.global_scale; local_tile = tile_id;
  } else if (tile_id < t_v) {
    codes = k.codes; scales = k.scales; out = k.out; n = nk;
    gs = k.global_scale; local_tile = tile_id - t_k;
  } else if (tile_id < t_g) {
    codes = v.codes; scales = v.scales; out = v.out; n = nv;
    gs = v.global_scale; local_tile = tile_id - t_v;
  } else {
    codes = g.codes; scales = g.scales; out = g.out; n = g.n;
    gs = g.global_scale; local_tile = tile_id - t_g;
  }
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = kdim >> 4;
  const int groups_per_warp = groups_k16 / SplitK;
  const int group_begin = warp * groups_per_warp;
  const uint8_t* codes_base =
      codes + (static_cast<size_t>(local_tile) * groups_k16 * 32 + lane) * 8;
  const uint8_t* scale_ptr =
      scales + static_cast<size_t>(local_tile) * groups_k16 * 32 + lane;

  float accum[NAcc][8];
#pragma unroll
  for (int chain = 0; chain < NAcc; ++chain)
#pragma unroll
    for (int index = 0; index < 8; ++index) accum[chain][index] = 0.0f;

  auto process_group = [&](int group, uint2 packed, uint8_t raw_scale) {
    const half2 scale = nvfp4_effective_scale_u8(raw_scale, gs);
    half2 weights[8];
    dequant_e2m1x8_u8<RebiasedScale>(packed.x, scale, weights);
    dequant_e2m1x8_u8<RebiasedScale>(packed.y, scale, weights + 4);
    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
    const int row = local_row;
    const int safe_row = row < m ? row : 0;
    const half* input_row = x + static_cast<size_t>(safe_row) * kdim;
    const uint4 input01 =
        __ldg(reinterpret_cast<const uint4*>(input_row + group * 16));
    const uint4 input23 =
        __ldg(reinterpret_cast<const uint4*>(input_row + group * 16 + 8));
    const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
    const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
    MUSE_SM70_QPN2_MMA(accum[0], a0[0], a0[1], b[0], b[1]);
    MUSE_SM70_QPN2_MMA(accum[1 % NAcc], a0[2], a0[3], b[2], b[3]);
    MUSE_SM70_QPN2_MMA(accum[2 % NAcc], a1[0], a1[1], b[4], b[5]);
    MUSE_SM70_QPN2_MMA(accum[3 % NAcc], a1[2], a1[3], b[6], b[7]);
  };

  if constexpr (Prefetch) {
    const int last = group_begin + groups_per_warp - 1;
    uint2 c0 = muse_qpn2_load_codes(codes_base, group_begin);
    uint8_t s0 = __ldg(scale_ptr + static_cast<size_t>(group_begin) * 32);
    uint2 c1 = muse_qpn2_load_codes(codes_base, min(group_begin + 1, last));
    uint8_t s1 =
        __ldg(scale_ptr +
              static_cast<size_t>(min(group_begin + 1, last)) * 32);
#pragma unroll 1
    for (int i = 0; i < groups_per_warp; ++i) {
      const int group = group_begin + i;
      const uint2 packed = c0;
      const uint8_t raw_scale = s0;
      c0 = c1;
      s0 = s1;
      if (i + 2 < groups_per_warp) {
        c1 = muse_qpn2_load_codes(codes_base, group + 2);
        s1 = __ldg(scale_ptr + static_cast<size_t>(group + 2) * 32);
      }
      process_group(group, packed, raw_scale);
    }
  } else {
#pragma unroll KUnroll
    for (int group = group_begin; group < group_begin + groups_per_warp;
         ++group) {
      const uint2 packed = muse_qpn2_load_codes(codes_base, group);
      const uint8_t raw_scale =
          __ldg(scale_ptr + static_cast<size_t>(group) * 32);
      process_group(group, packed, raw_scale);
    }
  }

#pragma unroll
  for (int chain = 1; chain < NAcc; ++chain)
#pragma unroll
    for (int index = 0; index < 8; ++index)
      accum[0][index] += accum[chain][index];
#pragma unroll
  for (int index = 0; index < 8; ++index) {
    const int output_row =
        (index & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col =
        (index & 1) | (((lane >> 1) & 1) << 1) | ((index >> 2) << 2);
    partials[warp][output_row * 32 + ((lane >> 2) & 3) * 8 + output_col] =
        accum[0][index];
  }
  __syncthreads();
  for (int element = threadIdx.x; element < kQpn2Rows * 32;
       element += blockDim.x) {
    float value = 0.0f;
#pragma unroll
    for (int k_warp = 0; k_warp < SplitK; ++k_warp)
      value += partials[k_warp][element];
    const int output_row = element >> 5;
    const int output_col = element & 31;
    if (output_row < m) {
      out[static_cast<size_t>(output_row) * n + local_tile * 32 + output_col] =
          __float2half(value);
    }
  }
}

template <int SplitK, int NAcc, bool RebiasedScale, bool Prefetch>
void launch_qkv_gate_cfg(MuseQkvProj q, MuseQkvProj k, MuseQkvProj v,
                         MuseQkvProj g, const half* x, int kdim, int m,
                         int nq, int nk, int nv, cudaStream_t stream) {
  const int total_tiles = (nq + nk + nv + g.n) / 32;
  muse_qkv_gate_kernel<SplitK, NAcc, RebiasedScale, Prefetch>
      <<<total_tiles, 32 * SplitK, 0, stream>>>(q, k, v, g, x, kdim, m, nq, nk,
                                                nv);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int SplitK, bool RebiasedScale>
void dispatch_qkv_gate(const MuseQkvProj& q, const MuseQkvProj& k,
                       const MuseQkvProj& v, const MuseQkvProj& g,
                       const half* x, int kdim, int m, int nq, int nk, int nv,
                       int nacc, bool prefetch, cudaStream_t stream) {
#define MUSE_QKV_GATE_CASE(NA, PF)                                        \
  launch_qkv_gate_cfg<SplitK, NA, RebiasedScale, PF>(                     \
      q, k, v, g, x, kdim, m, nq, nk, nv, stream)
  if (nacc == 1) {
    if (prefetch) { MUSE_QKV_GATE_CASE(1, true); }
    else { MUSE_QKV_GATE_CASE(1, false); }
  } else {
    if (prefetch) { MUSE_QKV_GATE_CASE(2, true); }
    else { MUSE_QKV_GATE_CASE(2, false); }
  }
#undef MUSE_QKV_GATE_CASE
}

void muse_qkv_gate_out(at::Tensor q_out, at::Tensor k_out, at::Tensor v_out,
                       at::Tensor g_out, at::Tensor x, at::Tensor q_codes,
                       at::Tensor q_scales, double q_gs, at::Tensor k_codes,
                       at::Tensor k_scales, double k_gs, at::Tensor v_codes,
                       at::Tensor v_scales, double v_gs, at::Tensor g_codes,
                       at::Tensor g_scales, double g_gs, int64_t split_k,
                       int64_t nacc, bool prefetch) {
  TORCH_CHECK(q_out.is_cuda() && k_out.is_cuda() && v_out.is_cuda() &&
                  g_out.is_cuda() && x.is_cuda(),
              "muse_qkv_gate_out requires CUDA tensors");
  TORCH_CHECK(q_out.scalar_type() == at::kHalf && x.scalar_type() == at::kHalf,
              "out/x must be float16");
  TORCH_CHECK(q_out.is_contiguous() && k_out.is_contiguous() &&
                  v_out.is_contiguous() && g_out.is_contiguous() &&
                  x.is_contiguous() && q_codes.is_contiguous() &&
                  q_scales.is_contiguous() && k_codes.is_contiguous() &&
                  k_scales.is_contiguous() && v_codes.is_contiguous() &&
                  v_scales.is_contiguous() && g_codes.is_contiguous() &&
                  g_scales.is_contiguous(),
              "all inputs must be contiguous");
  const int m = static_cast<int>(x.size(0));
  const int kdim = static_cast<int>(x.size(1));
  const int nq = static_cast<int>(q_out.size(1));
  const int nk = static_cast<int>(k_out.size(1));
  const int nv = static_cast<int>(v_out.size(1));
  const int ng = static_cast<int>(g_out.size(1));
  TORCH_CHECK(q_out.size(0) == m && k_out.size(0) == m &&
                  v_out.size(0) == m && g_out.size(0) == m,
              "output batch mismatch");
  TORCH_CHECK((nq % 32) == 0 && (nk % 32) == 0 && (nv % 32) == 0 &&
                  (ng % 32) == 0,
              "projection N must be divisible by 32");
  TORCH_CHECK(kdim % 16 == 0 && (kdim / 16) % split_k == 0,
              "K/16 must be divisible by split_k");
  for (const auto* t : {&q_codes, &k_codes, &v_codes, &g_codes}) {
    TORCH_CHECK(t->scalar_type() == at::kByte && t->size(1) == kdim / 2,
                "codes must be uint8 [N, K/2]");
  }
  for (const auto* t : {&q_scales, &k_scales, &v_scales, &g_scales}) {
    TORCH_CHECK(t->numel() * 8 ==
                    (t == &q_scales ? q_codes.numel()
                                    : (t == &k_scales
                                           ? k_codes.numel()
                                           : (t == &v_scales ? v_codes.numel()
                                                             : g_codes.numel()))),
                "scales size mismatch");
  }
  TORCH_CHECK(q_codes.size(0) == nq && k_codes.size(0) == nk &&
                  v_codes.size(0) == nv && g_codes.size(0) == ng,
              "codes/output N mismatch");
  TORCH_CHECK(m >= 1 && m <= 8, "unsupported M");
  const c10::cuda::CUDAGuard guard(x.device());
  const float gsq = static_cast<float>(q_gs), gsk = static_cast<float>(k_gs),
              gsv = static_cast<float>(v_gs), gsg = static_cast<float>(g_gs);
  auto safe = [](float gs) {
    return gs > 0.0f && gs <= 65504.0f / (16384.0f * 480.0f);
  };
  TORCH_CHECK(safe(gsq) && safe(gsk) && safe(gsv) && safe(gsg),
              "global scales out of rebias range");
  MuseQkvProj q{q_codes.data_ptr<uint8_t>(),
                reinterpret_cast<const uint8_t*>(q_scales.data_ptr()),
                reinterpret_cast<half*>(q_out.data_ptr<at::Half>()), nq, gsq};
  MuseQkvProj k{k_codes.data_ptr<uint8_t>(),
                reinterpret_cast<const uint8_t*>(k_scales.data_ptr()),
                reinterpret_cast<half*>(k_out.data_ptr<at::Half>()), nk, gsk};
  MuseQkvProj v{v_codes.data_ptr<uint8_t>(),
                reinterpret_cast<const uint8_t*>(v_scales.data_ptr()),
                reinterpret_cast<half*>(v_out.data_ptr<at::Half>()), nv, gsv};
  MuseQkvProj g{g_codes.data_ptr<uint8_t>(),
                reinterpret_cast<const uint8_t*>(g_scales.data_ptr()),
                reinterpret_cast<half*>(g_out.data_ptr<at::Half>()), ng, gsg};
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (split_k == 16) {
    dispatch_qkv_gate<16, true>(q, k, v, g, xp, kdim, m, nq, nk, nv,
                                static_cast<int>(nacc), prefetch, stream);
  } else if (split_k == 8) {
    dispatch_qkv_gate<8, true>(q, k, v, g, xp, kdim, m, nq, nk, nv,
                               static_cast<int>(nacc), prefetch, stream);
  } else if (split_k == 32) {
    dispatch_qkv_gate<32, true>(q, k, v, g, xp, kdim, m, nq, nk, nv,
                                static_cast<int>(nacc), prefetch, stream);
  } else {
    TORCH_CHECK(false, "unsupported split_k ", split_k);
  }
}


// ---------------------------------------------------------------------------
// Fused Muse MLP gate+up+SiLU: both projections share each x load; epilogue
// computes SiLU(gate)*up in one kernel (removes one launch + the pointwise
// mul_silu kernel).
// ---------------------------------------------------------------------------
template <int SplitK, int NAcc, bool RebiasedScale, bool Prefetch,
          int KUnroll = 2>
__global__ void __launch_bounds__(32 * SplitK,
                                  SplitK <= 8 ? 4 : (SplitK <= 16 ? 2 : 1))
muse_mlp_gate_up_silu_kernel(const uint8_t* __restrict__ g_codes,
                             const uint8_t* __restrict__ g_scales,
                             const uint8_t* __restrict__ u_codes,
                             const uint8_t* __restrict__ u_scales,
                             const __half* __restrict__ x,
                             __half* __restrict__ out, int n, int kdim, int m,
                             float g_gs, float u_gs) {
  __shared__ float partials[SplitK][kQpn2Rows * 32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int output_tile = blockIdx.x;
  const int groups_k16 = kdim >> 4;
  const int groups_per_warp = groups_k16 / SplitK;
  const int group_begin = warp * groups_per_warp;
  const uint8_t* g_base =
      g_codes + (static_cast<size_t>(output_tile) * groups_k16 * 32 + lane) * 8;
  const uint8_t* u_base =
      u_codes + (static_cast<size_t>(output_tile) * groups_k16 * 32 + lane) * 8;
  const uint8_t* g_sc =
      g_scales + static_cast<size_t>(output_tile) * groups_k16 * 32 + lane;
  const uint8_t* u_sc =
      u_scales + static_cast<size_t>(output_tile) * groups_k16 * 32 + lane;

  float g_acc[NAcc][8];
  float u_acc[NAcc][8];
#pragma unroll
  for (int chain = 0; chain < NAcc; ++chain)
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      g_acc[chain][index] = 0.0f;
      u_acc[chain][index] = 0.0f;
    }

  auto process_group = [&](int group, uint2 g_packed, uint8_t g_raw,
                           uint2 u_packed, uint8_t u_raw) {
    const half2 g_scale = nvfp4_effective_scale_u8(g_raw, g_gs);
    const half2 u_scale = nvfp4_effective_scale_u8(u_raw, u_gs);
    half2 gw[8], uw[8];
    dequant_e2m1x8_u8<RebiasedScale>(g_packed.x, g_scale, gw);
    dequant_e2m1x8_u8<RebiasedScale>(g_packed.y, g_scale, gw + 4);
    dequant_e2m1x8_u8<RebiasedScale>(u_packed.x, u_scale, uw);
    dequant_e2m1x8_u8<RebiasedScale>(u_packed.y, u_scale, uw + 4);
    const unsigned* gb = reinterpret_cast<const unsigned*>(gw);
    const unsigned* ub = reinterpret_cast<const unsigned*>(uw);
    const int safe_row = local_row < m ? local_row : 0;
    const half* input_row = x + static_cast<size_t>(safe_row) * kdim;
    const uint4 input01 =
        __ldg(reinterpret_cast<const uint4*>(input_row + group * 16));
    const uint4 input23 =
        __ldg(reinterpret_cast<const uint4*>(input_row + group * 16 + 8));
    const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
    const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
    MUSE_SM70_QPN2_MMA(g_acc[0], a0[0], a0[1], gb[0], gb[1]);
    MUSE_SM70_QPN2_MMA(g_acc[1 % NAcc], a0[2], a0[3], gb[2], gb[3]);
    MUSE_SM70_QPN2_MMA(g_acc[2 % NAcc], a1[0], a1[1], gb[4], gb[5]);
    MUSE_SM70_QPN2_MMA(g_acc[3 % NAcc], a1[2], a1[3], gb[6], gb[7]);
    MUSE_SM70_QPN2_MMA(u_acc[0], a0[0], a0[1], ub[0], ub[1]);
    MUSE_SM70_QPN2_MMA(u_acc[1 % NAcc], a0[2], a0[3], ub[2], ub[3]);
    MUSE_SM70_QPN2_MMA(u_acc[2 % NAcc], a1[0], a1[1], ub[4], ub[5]);
    MUSE_SM70_QPN2_MMA(u_acc[3 % NAcc], a1[2], a1[3], ub[6], ub[7]);
  };

  if constexpr (Prefetch) {
    const int last = group_begin + groups_per_warp - 1;
    const int g1 = min(group_begin + 1, last);
    uint2 gc0 = muse_qpn2_load_codes(g_base, group_begin);
    uint8_t gs0 = __ldg(g_sc + static_cast<size_t>(group_begin) * 32);
    uint2 uc0 = muse_qpn2_load_codes(u_base, group_begin);
    uint8_t us0 = __ldg(u_sc + static_cast<size_t>(group_begin) * 32);
    uint2 gc1 = muse_qpn2_load_codes(g_base, g1);
    uint8_t gs1 = __ldg(g_sc + static_cast<size_t>(g1) * 32);
    uint2 uc1 = muse_qpn2_load_codes(u_base, g1);
    uint8_t us1 = __ldg(u_sc + static_cast<size_t>(g1) * 32);
#pragma unroll 1
    for (int i = 0; i < groups_per_warp; ++i) {
      const int group = group_begin + i;
      const uint2 gp = gc0, up = uc0;
      const uint8_t gr = gs0, ur = us0;
      gc0 = gc1; gs0 = gs1; uc0 = uc1; us0 = us1;
      if (i + 2 < groups_per_warp) {
        gc1 = muse_qpn2_load_codes(g_base, group + 2);
        gs1 = __ldg(g_sc + static_cast<size_t>(group + 2) * 32);
        uc1 = muse_qpn2_load_codes(u_base, group + 2);
        us1 = __ldg(u_sc + static_cast<size_t>(group + 2) * 32);
      }
      process_group(group, gp, gr, up, ur);
    }
  } else {
#pragma unroll KUnroll
    for (int group = group_begin; group < group_begin + groups_per_warp;
         ++group) {
      const uint2 g_packed = muse_qpn2_load_codes(g_base, group);
      const uint2 u_packed = muse_qpn2_load_codes(u_base, group);
      const uint8_t g_raw =
          __ldg(g_sc + static_cast<size_t>(group) * 32);
      const uint8_t u_raw =
          __ldg(u_sc + static_cast<size_t>(group) * 32);
      process_group(group, g_packed, g_raw, u_packed, u_raw);
    }
  }

#pragma unroll
  for (int chain = 1; chain < NAcc; ++chain)
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      g_acc[0][index] += g_acc[chain][index];
      u_acc[0][index] += u_acc[chain][index];
    }

  // Store gate partials, reduce into a per-thread register, reuse shared for up.
  auto store_partials = [&](float acc[8]) {
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      const int output_row =
          (index & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int output_col =
          (index & 1) | (((lane >> 1) & 1) << 1) | ((index >> 2) << 2);
      partials[warp][output_row * 32 + ((lane >> 2) & 3) * 8 + output_col] =
          acc[index];
    }
  };
  store_partials(g_acc[0]);
  __syncthreads();
  float gate_sum = 0.0f;
  const bool writer = threadIdx.x < kQpn2Rows * 32;
  if (writer) {
#pragma unroll
    for (int k_warp = 0; k_warp < SplitK; ++k_warp)
      gate_sum += partials[k_warp][threadIdx.x];
  }
  __syncthreads();
  store_partials(u_acc[0]);
  __syncthreads();
  if (writer) {
    float up_sum = 0.0f;
#pragma unroll
    for (int k_warp = 0; k_warp < SplitK; ++k_warp)
      up_sum += partials[k_warp][threadIdx.x];
    const int output_row = threadIdx.x >> 5;
    const int output_col = threadIdx.x & 31;
    if (output_row < m) {
      const half g_h = __float2half(gate_sum);
      const float gf = __half2float(g_h);
      const half sil =
          __float2half(gf / (1.0f + expf(-gf)));
      const half u_h = __float2half(up_sum);
      out[static_cast<size_t>(output_row) * n + output_tile * 32 + output_col] =
          __hmul(sil, u_h);
    }
  }
}

template <int SplitK, int NAcc, bool Prefetch>
void launch_mlp_gate_up_cfg(const uint8_t* g_codes, const uint8_t* g_scales,
                            const uint8_t* u_codes, const uint8_t* u_scales,
                            const half* x, half* out, int n, int kdim, int m,
                            float g_gs, float u_gs, cudaStream_t stream) {
  muse_mlp_gate_up_silu_kernel<SplitK, NAcc, true, Prefetch>
      <<<n / 32, 32 * SplitK, 0, stream>>>(g_codes, g_scales, u_codes, u_scales,
                                          x, out, n, kdim, m, g_gs, u_gs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int SplitK>
void dispatch_mlp_gate_up(const uint8_t* g_codes, const uint8_t* g_scales,
                          const uint8_t* u_codes, const uint8_t* u_scales,
                          const half* x, half* out, int n, int kdim, int m,
                          float g_gs, float u_gs, int nacc, bool prefetch,
                          cudaStream_t stream) {
  if (nacc == 1) {
    if (prefetch)
      launch_mlp_gate_up_cfg<SplitK, 1, true>(g_codes, g_scales, u_codes,
                                              u_scales, x, out, n, kdim, m,
                                              g_gs, u_gs, stream);
    else
      launch_mlp_gate_up_cfg<SplitK, 1, false>(g_codes, g_scales, u_codes,
                                               u_scales, x, out, n, kdim, m,
                                               g_gs, u_gs, stream);
  } else {
    if (prefetch)
      launch_mlp_gate_up_cfg<SplitK, 2, true>(g_codes, g_scales, u_codes,
                                              u_scales, x, out, n, kdim, m,
                                              g_gs, u_gs, stream);
    else
      launch_mlp_gate_up_cfg<SplitK, 2, false>(g_codes, g_scales, u_codes,
                                               u_scales, x, out, n, kdim, m,
                                               g_gs, u_gs, stream);
  }
}

void muse_mlp_gate_up_silu_out(at::Tensor out, at::Tensor x,
                               at::Tensor g_codes, at::Tensor g_scales,
                               double g_gs, at::Tensor u_codes,
                               at::Tensor u_scales, double u_gs,
                               int64_t split_k, int64_t nacc, bool prefetch) {
  TORCH_CHECK(out.is_cuda() && x.is_cuda() && out.scalar_type() == at::kHalf &&
                  x.scalar_type() == at::kHalf,
              "out/x must be CUDA float16");
  TORCH_CHECK(out.is_contiguous() && x.is_contiguous() &&
                  g_codes.is_contiguous() && g_scales.is_contiguous() &&
                  u_codes.is_contiguous() && u_scales.is_contiguous(),
              "all tensors must be contiguous");
  const int m = static_cast<int>(x.size(0));
  const int kdim = static_cast<int>(x.size(1));
  const int n = static_cast<int>(out.size(1));
  TORCH_CHECK(out.size(0) == m && n % 32 == 0 && kdim % 16 == 0 &&
                  (kdim / 16) % split_k == 0,
              "shape/split mismatch");
  TORCH_CHECK(g_codes.scalar_type() == at::kByte && u_codes.scalar_type() == at::kByte,
              "codes must be uint8");
  TORCH_CHECK(g_codes.size(0) == n && u_codes.size(0) == n &&
                  g_codes.size(1) == kdim / 2 && u_codes.size(1) == kdim / 2,
              "codes shape mismatch");
  TORCH_CHECK(g_scales.numel() == n * (kdim / 16) &&
                  u_scales.numel() == n * (kdim / 16),
              "scales shape mismatch");
  TORCH_CHECK(m >= 1 && m <= 8, "unsupported M");
  const c10::cuda::CUDAGuard guard(x.device());
  const float gg = static_cast<float>(g_gs), ug = static_cast<float>(u_gs);
  TORCH_CHECK(gg > 0.0f && gg <= 65504.0f / (16384.0f * 480.0f) && ug > 0.0f &&
                  ug <= 65504.0f / (16384.0f * 480.0f),
              "global scale out of rebias range");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const uint8_t* gp = g_codes.data_ptr<uint8_t>();
  const uint8_t* gs =
      reinterpret_cast<const uint8_t*>(g_scales.data_ptr());
  const uint8_t* up = u_codes.data_ptr<uint8_t>();
  const uint8_t* us =
      reinterpret_cast<const uint8_t*>(u_scales.data_ptr());
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  half* outp = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  if (split_k == 16)
    dispatch_mlp_gate_up<16>(gp, gs, up, us, xp, outp, n, kdim, m, gg, ug,
                             static_cast<int>(nacc), prefetch, stream);
  else if (split_k == 8)
    dispatch_mlp_gate_up<8>(gp, gs, up, us, xp, outp, n, kdim, m, gg, ug,
                            static_cast<int>(nacc), prefetch, stream);
  else if (split_k == 32)
    dispatch_mlp_gate_up<32>(gp, gs, up, us, xp, outp, n, kdim, m, gg, ug,
                             static_cast<int>(nacc), prefetch, stream);
  else
    TORCH_CHECK(false, "unsupported split_k ", split_k);
}


// ---------------------------------------------------------------------------
// Tensor-core (HMMA m8n8k4 quadpair) paged decode attention, D=128, Hq=16,
// Hkv=1, FP16 KV. One 128-thread CTA per partition (64 tokens):
//   * QK: 16 quadpairs each own an 8-head x 8-token score tile (K=128 -> 32
//     MMA steps); scores staged in shared, per-head softmax -> fp16 P.
//   * PV: 32 quadpairs-equivalents (16 per pass, 2 passes) compute 8-head x
//     8-dim output tiles over K=64 tokens; writes fp16 partials.
// Reduce uses the existing muse_decode_attn_reduce_kernel<64>.
// ---------------------------------------------------------------------------
constexpr int kTcPart = 64;

__global__ void __launch_bounds__(128)
muse_decode_attn_tc_partition_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, __half* __restrict__ partial_out,
    float* __restrict__ max_logits, float* __restrict__ exp_sums,
    const int* __restrict__ block_table, const int* __restrict__ seq_lens,
    const int batch_size, const int max_num_blocks, const int block_size,
    const int64_t q_b_stride, const int64_t q_h_stride,
    const int64_t k_block_stride, const int64_t k_token_stride,
    const int64_t k_head_stride, const int64_t v_block_stride,
    const int64_t v_token_stride, const int64_t v_head_stride,
    const int64_t po_b_stride, const int64_t po_h_stride,
    const int64_t po_p_stride, const int64_t ml_b_stride,
    const int64_t ml_h_stride, const float scale, const int window_left) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad_id = warp * 4 + qp;  // 0..15

  __align__(16) __shared__ __half q_s[kHeads * kD];        // 4 KiB
  __align__(16) __shared__ __half kv_s[kTcPart * kD];      // 16 KiB (K then V)
  __shared__ float scores[kHeads * kTcPart];               // 4 KiB
  __shared__ __half prob[kHeads * kTcPart];                // 2 KiB

  for (int b = 0; b < batch_size; ++b) {
    const int seq_len = seq_lens[b];
    if (seq_len <= 0) continue;
    const int min_tok =
        window_left >= 0 ? max(0, seq_len - 1 - window_left) : 0;
    const int p_lo = min_tok / kTcPart;
    const int p_hi = (seq_len - 1) / kTcPart;
    const int64_t ml_base =
        (int64_t)b * ml_b_stride;  // + head * ml_h_stride later
    const int64_t po_base = (int64_t)b * po_b_stride;

    // Load Q for this batch row: [16 heads, 128] into shared.
    // 128 threads x 2 uint4 = 256 uint4 = 2048 halfs.
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = tid + pass * 128;
      const int head = idx >> 4;   // 16 uint4 per head row
      const int vec = idx & 15;    // uint4 index
      const uint4* src = reinterpret_cast<const uint4*>(
          q + (int64_t)b * q_b_stride + (int64_t)head * q_h_stride + vec * 8);
      reinterpret_cast<uint4*>(q_s + head * kD)[vec] = __ldg(src);
    }
    __syncthreads();

    for (int p = p_lo + blockIdx.x; p <= p_hi; p += gridDim.x) {
      const int part_start = max(p * kTcPart, min_tok);
      const int part_end = min((p + 1) * kTcPart, seq_len);
      const int n_tok = part_end - part_start;
      const int p_rel = p - p_lo;

      // Stage K tile [n_tok, 128].
      {
        // 2 threads per token, 8 unrolled uint4 loads each.
        const int t = tid >> 1;
        const int half_id = tid & 1;
        uint4 vals[8];
        if (t < n_tok) {
          const int tok = part_start + t;
          const int lb = block_size == 16 ? (tok >> 4) : (tok / block_size);
          const int off = tok - lb * block_size;
          const int phys = __ldg(block_table + b * max_num_blocks + lb);
          const int64_t base =
              (int64_t)phys * k_block_stride + (int64_t)off * k_token_stride;
          const uint4* src = reinterpret_cast<const uint4*>(
              k_cache + base + half_id * 64);
#pragma unroll
          for (int j = 0; j < 8; ++j) vals[j] = __ldcs(src + j);
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) vals[j] = make_uint4(0, 0, 0, 0);
        }
        uint4* dst = reinterpret_cast<uint4*>(kv_s + t * kD) + half_id * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = vals[j];
      }
      __syncthreads();

      // QK: quad_id -> (head_group = quad_id & 1, token_group = quad_id >> 1).
      const int qk_head0 = (quad_id & 1) * 8;
      const int qk_tok0 = (quad_id >> 1) * 8;
      float sacc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) sacc[i] = 0.0f;
#pragma unroll 4
      for (int k0 = 0; k0 < kD; k0 += 4) {
        const uint2 afrag = *reinterpret_cast<const uint2*>(
            q_s + (qk_head0 + local_row) * kD + k0);
        const uint2 bfrag = *reinterpret_cast<const uint2*>(
            kv_s + (qk_tok0 + local_row) * kD + k0);
        MUSE_SM70_QPN2_MMA(sacc, afrag.x, afrag.y, bfrag.x, bfrag.y);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int out_row =
            (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int out_col =
            (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        const int head = qk_head0 + out_row;
        const int tlocal = qk_tok0 + out_col;
        const float val = (tlocal < n_tok) ? sacc[i] * scale : -1.0e30f;
        scores[head * kTcPart + tlocal] = val;
      }
      __syncthreads();

      // Per-head softmax across the 64-token partition: h = tid / 8, j = tid % 8.
      {
        const int h = tid >> 3;
        const int j = tid & 7;
        float lmax = -1.0e30f;
        float sp[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int t = j * 8 + k;
          sp[k] = scores[h * kTcPart + t];
          lmax = fmaxf(lmax, sp[k]);
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1)
          lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
        float lsum = 0.0f;
        float pv[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int t = j * 8 + k;
          const float e = (t < n_tok) ? expf(sp[k] - lmax) : 0.0f;
          pv[k] = e;
          lsum += e;
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1)
          lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        const float inv = lsum > 0.0f ? 1.0f / lsum : 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int t = j * 8 + k;
          prob[h * kTcPart + t] = __float2half_rn(pv[k] * inv);
        }
        if (j == 0) {
          max_logits[ml_base + (int64_t)h * ml_h_stride + p_rel] = lmax;
          exp_sums[ml_base + (int64_t)h * ml_h_stride + p_rel] = lsum;
        }
      }
      __syncthreads();

      // Stage V tile into kv_s (reuse K buffer).
      {
        const int t = tid >> 1;
        const int half_id = tid & 1;
        uint4 vals[8];
        if (t < n_tok) {
          const int tok = part_start + t;
          const int lb = block_size == 16 ? (tok >> 4) : (tok / block_size);
          const int off = tok - lb * block_size;
          const int phys = __ldg(block_table + b * max_num_blocks + lb);
          const int64_t base =
              (int64_t)phys * v_block_stride + (int64_t)off * v_token_stride;
          const uint4* src = reinterpret_cast<const uint4*>(
              v_cache + base + half_id * 64);
#pragma unroll
          for (int j = 0; j < 8; ++j) vals[j] = __ldcs(src + j);
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) vals[j] = make_uint4(0, 0, 0, 0);
        }
        uint4* dst = reinterpret_cast<uint4*>(kv_s + t * kD) + half_id * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = vals[j];
      }
      __syncthreads();

      // PV: 32 tiles (2 head groups x 16 dim groups); 16 quadpairs -> 2 passes.
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int tile_id = pass * 16 + quad_id;  // 0..31
        const int head0 = (tile_id >> 4) * 8;
        const int dim0 = (tile_id & 15) * 8;
        float oacc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) oacc[i] = 0.0f;
#pragma unroll 4
        for (int k0 = 0; k0 < kTcPart; k0 += 4) {
          const uint2 afrag = *reinterpret_cast<const uint2*>(
              prob + (head0 + local_row) * kTcPart + k0);
          // B col = dim offset local_row; B k = tokens k0..k0+3 (strided).
          const __half* vb =
              kv_s + k0 * kD + dim0 + local_row;
          const __half v0 = vb[0 * kD];
          const __half v1 = vb[1 * kD];
          const __half v2 = vb[2 * kD];
          const __half v3 = vb[3 * kD];
          const uint32_t b0 = (uint32_t)__half_as_ushort(v0) |
                              ((uint32_t)__half_as_ushort(v1) << 16);
          const uint32_t b1 = (uint32_t)__half_as_ushort(v2) |
                              ((uint32_t)__half_as_ushort(v3) << 16);
          MUSE_SM70_QPN2_MMA(oacc, afrag.x, afrag.y, b0, b1);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int out_row =
              (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
          const int out_col =
              (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
          const int head = head0 + out_row;
          const int dim = dim0 + out_col;
          partial_out[po_base + (int64_t)head * po_h_stride +
                      (int64_t)p_rel * po_p_stride + dim] =
              __float2half_rn(oacc[i]);
        }
      }
      __syncthreads();
    }
  }
}

void muse_decode_attn_tc_out(at::Tensor out, at::Tensor q, at::Tensor k_cache,
                             at::Tensor v_cache, at::Tensor block_table,
                             at::Tensor seq_lens, at::Tensor partial_out,
                             at::Tensor max_logits, at::Tensor exp_sums,
                             double softmax_scale, int64_t window_left,
                             int64_t max_parts, int64_t grid_x) {
  check_inputs(out, q, k_cache, v_cache, block_table, seq_lens, partial_out,
               max_logits, exp_sums, max_parts);
  const c10::cuda::CUDAGuard guard(q.device());
  const int batch_size = static_cast<int>(q.size(0));
  const int block_size = static_cast<int>(k_cache.size(1));
  const int max_num_blocks = static_cast<int>(block_table.size(1));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  muse_decode_attn_tc_partition_kernel
      <<<static_cast<unsigned>(grid_x), 128, 0, stream>>>(
          reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(k_cache.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(v_cache.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(partial_out.data_ptr<at::Half>()),
          max_logits.data_ptr<float>(), exp_sums.data_ptr<float>(),
          block_table.data_ptr<int>(), seq_lens.data_ptr<int>(), batch_size,
          max_num_blocks, block_size, q.stride(0), q.stride(1),
          k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
          v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
          partial_out.stride(0), partial_out.stride(1), partial_out.stride(2),
          max_logits.stride(0), max_logits.stride(1),
          static_cast<float>(softmax_scale), static_cast<int>(window_left));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  launch_decode_attn_reduce<kTcPart>(out, partial_out, max_logits, exp_sums,
                                     seq_lens, max_parts,
                                     static_cast<int>(window_left));
}


// ---------------------------------------------------------------------------
// Tensor-core causal paged prefill attention for Muse (D=128, Hq=16, Hkv=1,
// FP16). One 256-thread CTA handles 8 query tokens; each warp owns one query
// token's 16 heads (two 8-head row tiles, two quadpairs per row tile).
// KV tiles of 64 tokens are staged in shared memory; online softmax is done
// warp-locally (shuffles xor 2 and xor 4 reduce across the 4 lanes covering a
// row), probabilities go through shared memory for the PV MMA.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float muse_fast_exp(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * 1.4426950408889634f));
  return r;
}

constexpr int kPfQPerCta = 8;
constexpr int kPfBn = 64;
constexpr int kPfQStride = 136;   // padded halfs per row (16B aligned)
constexpr int kPfKStride = 136;
constexpr int kPfPStride = 68;    // padded halfs per probability row
constexpr int kPfVtStride = 72;   // transposed V row stride (16B aligned)

__global__ void __launch_bounds__(256, 1)
muse_prefill_attn_kernel(const __half* __restrict__ q,
                         const __half* __restrict__ k_cache,
                         const __half* __restrict__ v_cache,
                         __half* __restrict__ out,
                         const int* __restrict__ block_table,
                         const int q_len, const int seq_len,
                         const int max_num_blocks, const int block_size,
                         const int64_t q_tok_stride, const int64_t q_head_stride,
                         const int64_t o_tok_stride, const int64_t o_head_stride,
                         const int64_t k_block_stride, const int64_t k_token_stride,
                         const int64_t v_block_stride, const int64_t v_token_stride,
                         const float scale, const int window_left) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* q_s = reinterpret_cast<__half*>(smem_raw);  // [128][136]
  __half* kv_s = q_s + kPfQPerCta * kHeads * kPfQStride;  // [64][136]
  __half* p_s = kv_s + kPfBn * kPfKStride;                // [128][68]
  __half* vt_s = p_s + kPfQPerCta * kHeads * kPfPStride;  // [128][72]

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int lrow = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int rt = qp >> 1;        // rowtile (0: heads 0-7, 1: heads 8-15)
  const int c_half = qp & 1;     // token/dim half (0: 0-31 / dims 0-63)
  const int qt0 = blockIdx.x * kPfQPerCta;
  const int qt_local = qt0 + warp;
  const bool qt_valid = qt_local < q_len;
  const int qt_pos = qt_valid ? (seq_len - q_len + qt_local) : -1;
  const int lo_w =
      window_left >= 0 ? max(0, qt_pos - window_left) : 0;

  // Union KV tile range over this CTA's valid query tokens.
  const int nq = min(kPfQPerCta, q_len - qt0);
  const int pos_first = seq_len - q_len + qt0;
  const int pos_last = pos_first + nq - 1;
  const int lo_first =
      window_left >= 0 ? max(0, pos_first - window_left) : 0;
  const int tile_lo = nq > 0 ? (lo_first / kPfBn) : 0;
  const int tile_hi = nq > 0 ? (pos_last / kPfBn) : -1;

  // Stage Q for this CTA: 8 tokens x 16 heads x 128 halfs = 2048 uint4.
  for (int idx = tid; idx < kPfQPerCta * kHeads * (kD / 8);
       idx += blockDim.x) {
    const int t0 = idx >> 8;          // /(16*16)
    const int head = (idx >> 4) & 15;
    const int vec = idx & 15;
    uint4 val = make_uint4(0, 0, 0, 0);
    const int gtok = qt0 + t0;
    if (gtok < q_len) {
      const __half* src = q + (int64_t)gtok * q_tok_stride +
                          (int64_t)head * q_head_stride + vec * 8;
      val = __ldg(reinterpret_cast<const uint4*>(src));
    }
    reinterpret_cast<uint4*>(q_s + (t0 * kHeads + head) * kPfQStride)[vec] = val;
  }
  __syncthreads();

  // Score/output accumulators.
  float oacc[8][8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int i = 0; i < 8; ++i) oacc[j][i] = 0.0f;
  float mA = -1.0e30f, mB = -1.0e30f;
  float lA = 0.0f, lB = 0.0f;

  for (int tile = tile_lo; tile <= tile_hi; ++tile) {
    const int kvbase = tile * kPfBn;

    // ---- Stage K tile [64][128] ----
    {
      const int t = tid >> 2;
      const int quarter = tid & 3;
      uint4 vals[4];
      const int gpos = kvbase + t;
      if (gpos < seq_len) {
        const int lb = block_size == 16 ? (gpos >> 4) : (gpos / block_size);
        const int off = gpos - lb * block_size;
        const int phys = __ldg(block_table + lb);
        const int64_t base =
            (int64_t)phys * k_block_stride + (int64_t)off * k_token_stride;
        const uint4* src = reinterpret_cast<const uint4*>(
            k_cache + base + quarter * 32);
#pragma unroll
        for (int j = 0; j < 4; ++j) vals[j] = __ldg(src + j);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) vals[j] = make_uint4(0, 0, 0, 0);
      }
      uint4* dst = reinterpret_cast<uint4*>(kv_s + t * kPfKStride) + quarter * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) dst[j] = vals[j];
    }
    __syncthreads();

    // ---- QK MMA: 16 rows x 64 tokens, 4 col-tiles per quadpair ----
    float sacc[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i) sacc[j][i] = 0.0f;

#pragma unroll 2
    for (int k0 = 0; k0 < kD; k0 += 4) {
      const uint2 afrag = *reinterpret_cast<const uint2*>(
          q_s + ((warp * kHeads + rt * 8 + lrow) * kPfQStride) + k0);
      uint2 bf[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int tok = c_half * 32 + j * 8 + lrow;
        bf[j] = *reinterpret_cast<const uint2*>(kv_s + tok * kPfKStride + k0);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        MUSE_SM70_QPN2_MMA(sacc[j], afrag.x, afrag.y, bf[j].x, bf[j].y);
      }
    }

    // ---- Mask + online softmax ----
    float mtilA = -1.0e30f, mtilB = -1.0e30f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col_off =
            (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        const int key_pos = kvbase + c_half * 32 + j * 8 + col_off;
        const bool valid =
            qt_valid && key_pos >= lo_w && key_pos <= qt_pos;
        const float sval = valid ? sacc[j][i] * scale : -1.0e30f;
        sacc[j][i] = sval;
        if ((i & 2) == 0) mtilA = fmaxf(mtilA, sval);
        else mtilB = fmaxf(mtilB, sval);
      }
    }
#pragma unroll
    for (int off = 2; off <= 4; off <<= 1) {
      mtilA = fmaxf(mtilA, __shfl_xor_sync(0xffffffffu, mtilA, off));
      mtilB = fmaxf(mtilB, __shfl_xor_sync(0xffffffffu, mtilB, off));
    }
    const float mA_new = fmaxf(mA, mtilA);
    const float mB_new = fmaxf(mB, mtilB);
    const float aArgA = (mA > -1.0e29f) ? (mA - mA_new) : -1000.0f;
    const float aArgB = (mB > -1.0e29f) ? (mB - mB_new) : -1000.0f;
    const float alphaA = muse_fast_exp(aArgA);
    const float alphaB = muse_fast_exp(aArgB);
    mA = mA_new;
    mB = mB_new;

    float sumA = 0.0f, sumB = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int tok_base = c_half * 32 + j * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col_off =
            (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        const int rowoff =
            (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const float sval = sacc[j][i];
        const float pArg =
            (sval > -1.0e29f)
                ? (sval - (((i & 2) == 0) ? mA : mB))
                : -1000.0f;
        const float p = muse_fast_exp(pArg);
        if ((i & 2) == 0) sumA += p;
        else sumB += p;
        p_s[(warp * kHeads + rt * 8 + rowoff) * kPfPStride + tok_base +
            col_off] = __float2half_rn(p);
      }
    }
#pragma unroll
    for (int off = 2; off <= 4; off <<= 1) {
      sumA += __shfl_xor_sync(0xffffffffu, sumA, off);
      sumB += __shfl_xor_sync(0xffffffffu, sumB, off);
    }
    lA = alphaA * lA + sumA;
    lB = alphaB * lB + sumB;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        oacc[j][i] *= (((i & 2) == 0) ? alphaA : alphaB);

    __syncthreads();

    // ---- Stage V tile into kv_s ----
    {
      const int t = tid >> 2;
      const int quarter = tid & 3;
      uint4 vals[4];
      const int gpos = kvbase + t;
      if (gpos < seq_len) {
        const int lb = block_size == 16 ? (gpos >> 4) : (gpos / block_size);
        const int off = gpos - lb * block_size;
        const int phys = __ldg(block_table + lb);
        const int64_t base =
            (int64_t)phys * v_block_stride + (int64_t)off * v_token_stride;
        const uint4* src = reinterpret_cast<const uint4*>(
            v_cache + base + quarter * 32);
#pragma unroll
        for (int j = 0; j < 4; ++j) vals[j] = __ldg(src + j);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) vals[j] = make_uint4(0, 0, 0, 0);
      }
      uint4* dst = reinterpret_cast<uint4*>(kv_s + t * kPfKStride) + quarter * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) dst[j] = vals[j];
    }
    __syncthreads();

    // ---- Transpose V tile from [tok][dim] (kv_s) to [dim][tok] (vt_s) ----
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int qidx = tid + pass * 256;
      const int dim = qidx >> 3;
      const int chunk = qidx & 7;
      const __half* src = kv_s + (chunk * 8) * kPfKStride + dim;
      const uint32_t w0 = (uint32_t)__half_as_ushort(src[0 * kPfKStride]) |
                          ((uint32_t)__half_as_ushort(src[1 * kPfKStride]) << 16);
      const uint32_t w1 = (uint32_t)__half_as_ushort(src[2 * kPfKStride]) |
                          ((uint32_t)__half_as_ushort(src[3 * kPfKStride]) << 16);
      const uint32_t w2 = (uint32_t)__half_as_ushort(src[4 * kPfKStride]) |
                          ((uint32_t)__half_as_ushort(src[5 * kPfKStride]) << 16);
      const uint32_t w3 = (uint32_t)__half_as_ushort(src[6 * kPfKStride]) |
                          ((uint32_t)__half_as_ushort(src[7 * kPfKStride]) << 16);
      *reinterpret_cast<uint4*>(vt_s + dim * kPfVtStride + chunk * 8) =
          make_uint4(w0, w1, w2, w3);
    }
    __syncthreads();

    // ---- PV MMA: 16 rows x 128 dims ----
#pragma unroll 2
    for (int k0 = 0; k0 < kPfBn; k0 += 4) {
      const uint2 afrag = *reinterpret_cast<const uint2*>(
          p_s + ((warp * kHeads + rt * 8 + lrow) * kPfPStride) + k0);
      uint2 bf[8];
#pragma unroll
      for (int dj = 0; dj < 8; ++dj) {
        const int dim = c_half * 64 + dj * 8 + lrow;
        bf[dj] = *reinterpret_cast<const uint2*>(vt_s + dim * kPfVtStride + k0);
      }
#pragma unroll
      for (int dj = 0; dj < 8; ++dj) {
        MUSE_SM70_QPN2_MMA(oacc[dj], afrag.x, afrag.y, bf[dj].x, bf[dj].y);
      }
    }
    __syncthreads();
  }

  // ---- Normalize and write output ----
  if (qt_valid) {
#pragma unroll
    for (int dj = 0; dj < 8; ++dj) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col_off =
            (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        const int rowoff =
            (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const float lsum = ((i & 2) == 0) ? lA : lB;
        const float v = lsum > 0.0f ? oacc[dj][i] / lsum : 0.0f;
        const int head = rt * 8 + rowoff;
        const int dim = c_half * 64 + dj * 8 + col_off;
        out[(int64_t)qt_local * o_tok_stride +
            (int64_t)head * o_head_stride + dim] = __float2half_rn(v);
      }
    }
  }
}

void muse_prefill_attn_out(at::Tensor out, at::Tensor q, at::Tensor k_cache,
                           at::Tensor v_cache, at::Tensor block_table,
                           int64_t seq_len_i, double softmax_scale,
                           int64_t window_left) {
  TORCH_CHECK(out.is_cuda() && q.is_cuda() && k_cache.is_cuda() &&
                  v_cache.is_cuda() && block_table.is_cuda(),
              "muse_prefill_attn_out requires CUDA tensors");
  TORCH_CHECK(q.scalar_type() == at::kHalf && out.scalar_type() == at::kHalf &&
                  k_cache.scalar_type() == at::kHalf &&
                  v_cache.scalar_type() == at::kHalf,
              "prefill attention requires float16");
  TORCH_CHECK(q.dim() == 4 && q.size(0) == 1 && q.size(2) == kHeads &&
                  q.size(3) == kD,
              "q must be [1, q_len, 16, 128]");
  TORCH_CHECK(out.sizes() == q.sizes(), "out shape must match q");
  TORCH_CHECK(q.stride(3) == 1 && out.stride(3) == 1,
              "q/out last dim must be contiguous");
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == 1 &&
                  k_cache.size(3) == kD && v_cache.sizes() == k_cache.sizes(),
              "kv cache must be [nb, block_size, 1, 128]");
  TORCH_CHECK(block_table.scalar_type() == at::kInt,
              "block_table must be int32");
  TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == 1,
              "prefill kernel supports one sequence");
  const c10::cuda::CUDAGuard guard(q.device());
  const int q_len = static_cast<int>(q.size(1));
  const int seq_len = static_cast<int>(seq_len_i);
  const int block_size = static_cast<int>(k_cache.size(1));
  const int max_num_blocks = static_cast<int>(block_table.size(1));
  if (q_len <= 0) return;
  const size_t smem = (size_t)(kPfQPerCta * kHeads * kPfQStride +
                               kPfBn * kPfKStride +
                               kPfQPerCta * kHeads * kPfPStride +
                               kD * kPfVtStride) *
                      sizeof(__half);
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(muse_prefill_attn_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem));
    attr_set = true;
  }
  const int grid = (q_len + kPfQPerCta - 1) / kPfQPerCta;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  muse_prefill_attn_kernel<<<grid, 256, smem, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(k_cache.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(v_cache.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      block_table.data_ptr<int>(), q_len, seq_len, max_num_blocks, block_size, q.stride(1), q.stride(2), out.stride(1),
      out.stride(2), k_cache.stride(0), k_cache.stride(1), v_cache.stride(0),
      v_cache.stride(1), static_cast<float>(softmax_scale),
      static_cast<int>(window_left));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace muse_sm70

TORCH_LIBRARY_FRAGMENT(TORCH_EXTENSION_NAME, m) {
  m.def("muse_decode_attn_out(Tensor(a!) out, Tensor q, Tensor k_cache, "
        "Tensor v_cache, Tensor block_table, Tensor seq_lens, "
        "Tensor partial_out, Tensor max_logits, Tensor exp_sums, "
        "float softmax_scale, int window_left, int max_parts, int grid_x, "
        "int part_size) -> ()");
  m.def("muse_qpn2_gemm_out(Tensor(a!) out, Tensor x, Tensor codes, "
        "Tensor scales, float global_scale, int tile_columns, int split_k, "
        "int nacc, bool prefetch) -> ()");
  m.def("muse_qkv_gate_out(Tensor(a!) q_out, Tensor(b!) k_out, "
        "Tensor(c!) v_out, Tensor(d!) g_out, Tensor x, Tensor q_codes, "
        "Tensor q_scales, float q_gs, Tensor k_codes, Tensor k_scales, "
        "float k_gs, Tensor v_codes, Tensor v_scales, float v_gs, "
        "Tensor g_codes, Tensor g_scales, float g_gs, int split_k, int nacc, "
        "bool prefetch) -> ()");
  m.def("muse_mlp_gate_up_silu_out(Tensor(a!) out, Tensor x, "
        "Tensor g_codes, Tensor g_scales, float g_gs, Tensor u_codes, "
        "Tensor u_scales, float u_gs, int split_k, int nacc, bool prefetch) "
        "-> ()");
  m.def("muse_decode_attn_tc_out(Tensor(a!) out, Tensor q, Tensor k_cache, "
        "Tensor v_cache, Tensor block_table, Tensor seq_lens, "
        "Tensor partial_out, Tensor max_logits, Tensor exp_sums, "
        "float softmax_scale, int window_left, int max_parts, int grid_x) "
        "-> ()");
  m.def("muse_prefill_attn_out(Tensor(a!) out, Tensor q, Tensor k_cache, "
        "Tensor v_cache, Tensor block_table, int seq_len, "
        "float softmax_scale, int window_left) -> ()");
}

TORCH_LIBRARY_IMPL(TORCH_EXTENSION_NAME, CUDA, m) {
  m.impl("muse_decode_attn_out", &muse_sm70::muse_decode_attn_out);
  m.impl("muse_qpn2_gemm_out", &muse_sm70::muse_qpn2_gemm_out);
  m.impl("muse_qkv_gate_out", &muse_sm70::muse_qkv_gate_out);
  m.impl("muse_mlp_gate_up_silu_out", &muse_sm70::muse_mlp_gate_up_silu_out);
  m.impl("muse_decode_attn_tc_out", &muse_sm70::muse_decode_attn_tc_out);
  m.impl("muse_prefill_attn_out", &muse_sm70::muse_prefill_attn_out);
}
