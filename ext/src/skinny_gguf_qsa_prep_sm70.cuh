// QSA attention prepare for INT8 per-token-head KV cache (SM70).
//
// One launch replaces the compiled q/k GemmaRMSNorm + MRoPE kernels,
// reshape_and_cache_int8_pth, and the copy around them on the INT8 QSA path
// (1Cat-vLLM v1.6.1 never enables its FP16-only qsa_prep_sm70_out there).
// Per token (CTA): warps 0..HQ-1 take the query heads, warp HQ takes the key
// head (+ value) and emits the int8 cache + per-token-head scales with the
// same arithmetic as sm70_reshape_and_cache_int8_pth_kernel (sanitize -> amax
// -> scale=amax/127 -> cvt.rni.s32.f32 clamp [-127,127]).
//
// Layout conventions (Qwen4Exp):
//   qkv row: [q_h0(D), gate_h0(D), ..., q_h{HQ-1}(D), gate_h{HQ-1}(D),
//             k_h0(D), v_h0(D)]  (local KV heads = 1, TP2)
//   query out: [T, HQ, 256] fp16; rotary dim 64 (partial, NeoX pairs i,i+32)
//   positions: [T] int64 or [3, T] int64; MRoPE interleaved masks from
//   Triton `_triton_mrope_forward` (mrope_h/mrope_w thresholds).
#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace gguf_skinny_qsa_prep_sm70 {

constexpr int kD = 256;
constexpr int kRot = 64;
constexpr int kHalfRot = kRot / 2;

__device__ __forceinline__ float to_float_rn_half(float v) {
  return __half2float(__float2half_rn(v));
}

template <typename CS>
__device__ __forceinline__ float load_cos_sin(const CS* ptr, int64_t off);

template <>
__device__ __forceinline__ float load_cos_sin<float>(const float* ptr,
                                                      int64_t off) {
  // _match_cos_sin_cache_dtype casts the cache to the query dtype (fp16).
  return to_float_rn_half(__ldg(ptr + off));
}

template <>
__device__ __forceinline__ float load_cos_sin<half>(const half* ptr,
                                                     int64_t off) {
  return __half2float(__ldg(ptr + off));
}

__device__ __forceinline__ float sanitize_kv(float x) {
  if (isfinite(x)) return x;
  return isnan(x) ? 0.0f : copysignf(65504.0f, x);
}

__device__ __forceinline__ uint8_t quant_int8_rni_byte(float x) {
  int q;
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(q) : "f"(x));
  q = max(-127, min(127, q));
  return static_cast<uint8_t>(static_cast<int8_t>(q));
}

__device__ __forceinline__ uint64_t pack_int8_8(const float vals[8],
                                                float inv_scale) {
  uint32_t lo =
      static_cast<uint32_t>(quant_int8_rni_byte(vals[0] * inv_scale)) |
      (static_cast<uint32_t>(quant_int8_rni_byte(vals[1] * inv_scale)) << 8) |
      (static_cast<uint32_t>(quant_int8_rni_byte(vals[2] * inv_scale)) << 16) |
      (static_cast<uint32_t>(quant_int8_rni_byte(vals[3] * inv_scale)) << 24);
  uint32_t hi =
      static_cast<uint32_t>(quant_int8_rni_byte(vals[4] * inv_scale)) |
      (static_cast<uint32_t>(quant_int8_rni_byte(vals[5] * inv_scale)) << 8) |
      (static_cast<uint32_t>(quant_int8_rni_byte(vals[6] * inv_scale)) << 16) |
      (static_cast<uint32_t>(quant_int8_rni_byte(vals[7] * inv_scale)) << 24);
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

// GemmaRMSNorm + NeoX partial RoPE for one 8-dim lane chunk.
// Returns the normalized (and rotated for d0 < kRot) float values; the caller
// rounds them to fp16 when storing. `px` is the partner chunk from the same
// warp (lane +/- 4 for the first 64 dims).
__device__ __forceinline__ void norm_rope_8(
    float x[8], const half* __restrict__ weight, float eps,
    const void* __restrict__ cos_sin, bool cos_is_half,
    int64_t cos_sin_stride, bool is_mrope, int mrope_h, int mrope_w,
    const int64_t* __restrict__ positions, int64_t pos_stride_row,
    int64_t pos_stride_tok, int tok, int lane, bool apply_rope,
    float px[8]) {
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) ss += x[j] * x[j];
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float inv = rsqrtf(ss / static_cast<float>(kD) + eps);
  const int d0 = lane * 8;
  uint4 wraw = *reinterpret_cast<const uint4*>(weight + d0);
  const half* wh = reinterpret_cast<const half*>(&wraw);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    x[j] = to_float_rn_half(x[j] * inv * (1.0f + __half2float(wh[j])));
  }
  // All 32 lanes must participate in the shuffles (Volta independent thread
  // scheduling); only lanes holding dims < rot consume the partner values.
  const int off = kHalfRot / 8;  // 4 lanes between paired 32-dim halves
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float up = __shfl_down_sync(0xffffffffu, x[j], off);
    const float dn = __shfl_up_sync(0xffffffffu, x[j], off);
    px[j] = (d0 < kHalfRot) ? up : dn;
  }
  if (apply_rope) {
    const bool first = d0 < kHalfRot;
    const int pair_base = first ? d0 : (d0 - kHalfRot);
    const bool same_rows = !is_mrope || pos_stride_row == 0;
    // Fast path: all MRoPE rows resolve to the same position (text positions
    // are expanded [3,T] with zero row stride). Each lane's 8 pairs are
    // contiguous, so load 8 cos + 8 sin halves per uint4.
    if (same_rows && cos_is_half &&
        (reinterpret_cast<uintptr_t>(cos_sin) & 15u) == 0) {
      const half* cs = static_cast<const half*>(cos_sin);
      const int64_t p = __ldg(positions + tok * pos_stride_tok);
      const half* crow = cs + p * cos_sin_stride + pair_base;
      uint4 cu = *reinterpret_cast<const uint4*>(crow);
      uint4 su = *reinterpret_cast<const uint4*>(crow + kHalfRot);
      const half* ch = reinterpret_cast<const half*>(&cu);
      const half* sh = reinterpret_cast<const half*>(&su);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float c = __half2float(ch[j]);
        const float s = __half2float(sh[j]);
        x[j] = first ? (x[j] * c - px[j] * s) : (x[j] * c + px[j] * s);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int pair = pair_base + j;
        int row = 0;
        if (!same_rows) {
          const bool hm = ((pair % 3) == 1) && (pair <= 3 * mrope_h);
          const bool wm = ((pair % 3) == 2) && (pair <= 3 * mrope_w);
          row = hm ? 1 : (wm ? 2 : 0);
        }
        const int64_t p = __ldg(positions + row * pos_stride_row +
                                tok * pos_stride_tok);
        float c, s;
        if (cos_is_half) {
          const half* cs = static_cast<const half*>(cos_sin);
          c = load_cos_sin<half>(cs, p * cos_sin_stride + pair);
          s = load_cos_sin<half>(cs, p * cos_sin_stride + kHalfRot + pair);
        } else {
          const float* cs = static_cast<const float*>(cos_sin);
          c = load_cos_sin<float>(cs, p * cos_sin_stride + pair);
          s = load_cos_sin<float>(cs, p * cos_sin_stride + kHalfRot + pair);
        }
        x[j] = first ? (x[j] * c - px[j] * s) : (x[j] * c + px[j] * s);
      }
    }
  }
}

template <typename CS, typename SlotT>
__global__ __launch_bounds__(32) void qsa_prep_int8_kernel(
    const half* __restrict__ qkv, int64_t ld_qkv,
    const int64_t* __restrict__ positions, int64_t pos_stride_row,
    int64_t pos_stride_tok, bool is_mrope, int mrope_h, int mrope_w,
    const CS* __restrict__ cos_sin, int64_t cos_sin_stride,
    const half* __restrict__ qw, const half* __restrict__ kw, float eps,
    half* __restrict__ query, int8_t* __restrict__ kc,
    int8_t* __restrict__ vc, float* __restrict__ kscale,
    float* __restrict__ vscale, const SlotT* __restrict__ slot_map,
    int64_t kc_sb, int64_t kc_st, int64_t kc_sh, int64_t vc_sb,
    int64_t vc_st, int64_t vc_sh, int64_t ks_sb, int64_t ks_st,
    int64_t ks_sh, int64_t vs_sb, int64_t vs_st, int64_t vs_sh,
    int block_size, int num_blocks, int HQ) {
  // One 32-thread block per (token, head) so all heads run on separate SMs
  // instead of sharing one SM's four schedulers inside a 288-thread block.
  const int heads = HQ + 1;
  const int tok = blockIdx.x / heads;
  const int head = blockIdx.x - tok * heads;
  const int lane = threadIdx.x & 31;
  const bool is_kv = head == HQ;
  const int d0 = lane * 8;
  const half* row = qkv + static_cast<int64_t>(tok) * ld_qkv;
  const half* src;
  if (!is_kv) {
    src = row + head * (2 * kD) + d0;
  } else {
    src = row + HQ * 2 * kD + d0;
  }
  uint4 raw = *reinterpret_cast<const uint4*>(src);
  const half* xh = reinterpret_cast<const half*>(&raw);
  float x[8], px[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) x[j] = __half2float(xh[j]);
  const bool apply_rope = d0 < kRot;
  norm_rope_8(x, is_kv ? kw : qw, eps, cos_sin, sizeof(CS) == sizeof(half),
              cos_sin_stride, is_mrope, mrope_h, mrope_w, positions,
              pos_stride_row, pos_stride_tok, tok, lane, apply_rope, px);

  if (!is_kv) {
    uint4 outv;
    half* oh = reinterpret_cast<half*>(&outv);
#pragma unroll
    for (int j = 0; j < 8; ++j) oh[j] = __float2half_rn(x[j]);
    *reinterpret_cast<uint4*>(
        query + (static_cast<int64_t>(tok) * HQ + head) * kD + d0) = outv;
    return;
  }

  // Key: round to fp16 first (same boundary as the old norm+rope -> cache
  // writer pipeline), then sanitize/quantize.
  uint4 kout;
  half* kh = reinterpret_cast<half*>(&kout);
#pragma unroll
  for (int j = 0; j < 8; ++j) kh[j] = __float2half_rn(x[j]);

  // Value: raw fp16 in qkv right after the single local key head.
  uint4 vraw = *reinterpret_cast<const uint4*>(row + HQ * 2 * kD + kD + d0);
  const half* vh = reinterpret_cast<const half*>(&vraw);

  const int64_t slot = static_cast<int64_t>(slot_map[tok]);
  if (slot < 0) return;
  const int64_t block = slot / block_size;
  if (block >= num_blocks) return;
  const int64_t off = slot - block * block_size;

  float kf[8], vf[8];
  float kamax = 0.0f, vamax = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    kf[j] = sanitize_kv(__half2float(kh[j]));
    vf[j] = sanitize_kv(__half2float(vh[j]));
    kamax = fmaxf(kamax, fabsf(kf[j]));
    vamax = fmaxf(vamax, fabsf(vf[j]));
  }
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) {
    kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, m));
    vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, m));
  }
  kamax = isfinite(kamax) ? fminf(kamax, 65504.0f) : 65504.0f;
  vamax = isfinite(vamax) ? fminf(vamax, 65504.0f) : 65504.0f;
  const float ksc = kamax > 0.0f ? kamax * (1.0f / 127.0f) : 1.0f;
  const float vsc = vamax > 0.0f ? vamax * (1.0f / 127.0f) : 1.0f;
  const float kinv = kamax > 0.0f ? 127.0f / kamax : 0.0f;
  const float vinv = vamax > 0.0f ? 127.0f / vamax : 0.0f;

  int8_t* kdst =
      kc + block * kc_sb + off * kc_st + 0 * kc_sh + static_cast<int64_t>(d0);
  int8_t* vdst =
      vc + block * vc_sb + off * vc_st + 0 * vc_sh + static_cast<int64_t>(d0);
  *reinterpret_cast<uint64_t*>(kdst) = pack_int8_8(kf, kinv);
  *reinterpret_cast<uint64_t*>(vdst) = pack_int8_8(vf, vinv);
  if (lane == 0) {
    kscale[block * ks_sb + off * ks_st + 0 * ks_sh] = ksc;
    vscale[block * vs_sb + off * vs_st + 0 * vs_sh] = vsc;
  }
}

inline void skinny_gguf_qsa_prep_int8_sm70(
    torch::Tensor qkv, torch::Tensor positions, torch::Tensor cos_sin,
    torch::Tensor qw, torch::Tensor kw, double eps, torch::Tensor query,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor kscale,
    torch::Tensor vscale, torch::Tensor slot_map, int64_t mrope_h,
    int64_t mrope_w) {
  const c10::cuda::CUDAGuard guard(qkv.device());
  TORCH_CHECK(qkv.is_cuda() && positions.is_cuda() && cos_sin.is_cuda() &&
                  qw.is_cuda() && kw.is_cuda() && query.is_cuda() &&
                  kc.is_cuda() && vc.is_cuda() && kscale.is_cuda() &&
                  vscale.is_cuda() && slot_map.is_cuda(),
              "qsa_prep_int8 requires CUDA tensors");
  TORCH_CHECK(qkv.scalar_type() == at::kHalf &&
                  positions.scalar_type() == at::kLong &&
                  qw.scalar_type() == at::kHalf &&
                  kw.scalar_type() == at::kHalf &&
                  query.scalar_type() == at::kHalf &&
                  kc.scalar_type() == at::kChar &&
                  vc.scalar_type() == at::kChar &&
                  kscale.scalar_type() == at::kFloat &&
                  vscale.scalar_type() == at::kFloat,
              "qsa_prep_int8 dtype mismatch");
  TORCH_CHECK(cos_sin.scalar_type() == at::kFloat ||
                  cos_sin.scalar_type() == at::kHalf,
              "qsa_prep_int8 cos_sin must be fp32/fp16");
  TORCH_CHECK(qkv.dim() == 2 && qkv.stride(1) == 1 &&
                  qkv.stride(0) % 8 == 0,
              "qsa_prep_int8 qkv must be 2D contiguous tail");
  TORCH_CHECK(positions.dim() == 1 || positions.dim() == 2,
              "qsa_prep_int8 positions must be [T] or [3,T]");
  TORCH_CHECK(positions.dim() != 2 || positions.size(0) == 3,
              "qsa_prep_int8 2D positions must be [3,T]");
  TORCH_CHECK(query.dim() == 3 && query.size(2) == kD &&
                  query.stride(2) == 1 && query.is_contiguous(),
              "qsa_prep_int8 query must be contiguous [T,HQ,256]");
  const int T = static_cast<int>(qkv.size(0));
  const int HQ = static_cast<int>(query.size(1));
  TORCH_CHECK(T == 0 || positions.numel() >=
                            (positions.dim() == 2 ? positions.size(1)
                                                  : positions.size(0)),
              "qsa_prep_int8 positions length mismatch");
  TORCH_CHECK(query.size(0) >= T, "qsa_prep_int8 query rows mismatch");
  TORCH_CHECK(qkv.size(1) >= 2 * HQ * kD + 2 * kD,
              "qsa_prep_int8 qkv width too small for one KV head");
  TORCH_CHECK(qw.numel() >= kD && kw.numel() >= kD, "qsa_prep_int8 weight size");
  TORCH_CHECK(cos_sin.size(1) == kRot && cos_sin.stride(1) == 1,
              "qsa_prep_int8 expects rotary_dim 64");
  TORCH_CHECK(kc.dim() == 4 && vc.sizes() == kc.sizes() && kc.size(3) == kD &&
                  kc.size(2) == 1 && kc.stride(3) == 1 && vc.stride(3) == 1,
              "qsa_prep_int8 cache shape mismatch");
  TORCH_CHECK(kscale.dim() == 3 && vscale.sizes() == kscale.sizes() &&
                  kscale.size(2) == 1,
              "qsa_prep_int8 scale shape mismatch");
  TORCH_CHECK(slot_map.dim() == 1 && slot_map.is_contiguous() &&
                  slot_map.size(0) >= T,
              "qsa_prep_int8 slot_mapping mismatch");
  TORCH_CHECK(slot_map.scalar_type() == at::kLong ||
                  slot_map.scalar_type() == at::kInt,
              "qsa_prep_int8 slot_mapping must be int64/int32");
  TORCH_CHECK(HQ >= 1 && HQ <= 16, "qsa_prep_int8 HQ out of range");
  const bool is_mrope = positions.dim() == 2 && mrope_h > 0 && mrope_w > 0;
  const int64_t pos_srow =
      positions.dim() == 2 ? positions.stride(0) : 0;
  const int64_t pos_stok =
      positions.dim() == 2 ? positions.stride(1) : positions.stride(0);
  const int block_size = static_cast<int>(kc.size(1));
  const int num_blocks = static_cast<int>(kc.size(0));
  const auto st = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto tag_cs, auto tag_slot) {
    using CS = decltype(tag_cs);
    using SlotT = decltype(tag_slot);
    const CS* cs = reinterpret_cast<const CS*>(cos_sin.data_ptr());
    qsa_prep_int8_kernel<CS, SlotT>
        <<<T * (HQ + 1), 32, 0, st>>>(
            reinterpret_cast<const half*>(qkv.data_ptr()),
            qkv.stride(0), positions.data_ptr<int64_t>(), pos_srow, pos_stok,
            is_mrope, static_cast<int>(mrope_h), static_cast<int>(mrope_w),
            cs, cos_sin.stride(0),
            reinterpret_cast<const half*>(qw.data_ptr()),
            reinterpret_cast<const half*>(kw.data_ptr()),
            static_cast<float>(eps),
            reinterpret_cast<half*>(query.data_ptr()), kc.data_ptr<int8_t>(),
            vc.data_ptr<int8_t>(), kscale.data_ptr<float>(),
            vscale.data_ptr<float>(), slot_map.data_ptr<SlotT>(), kc.stride(0),
            kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1),
            vc.stride(2), kscale.stride(0), kscale.stride(1),
            kscale.stride(2), vscale.stride(0), vscale.stride(1),
            vscale.stride(2), block_size, num_blocks, HQ);
  };
  if (T > 0) {
    if (cos_sin.scalar_type() == at::kFloat) {
      if (slot_map.scalar_type() == at::kLong) launch(float{}, int64_t{});
      else launch(float{}, int32_t{});
    } else {
      if (slot_map.scalar_type() == at::kLong) launch(half{}, int64_t{});
      else launch(half{}, int32_t{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

}  // namespace gguf_skinny_qsa_prep_sm70
