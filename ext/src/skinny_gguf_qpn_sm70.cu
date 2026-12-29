// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Standalone extension for the GGUF skinny expert kernels (1Cat-vLLM v1.6.1,
// SM70). First half of the file is vendored from 1Cat-vLLM v1.6.1
// csrc/sm70_turbomind/ops/skinny_moe_qpn_sm70.cu (itself from
// dnv2003/v100-skinny, MIT) with these changes:
//   * SCALE_IQ4_FP16_32 = 4: scales are the canonical GGUF stats ([K/32, N]
//     int16 = FP16 bits, read as stats[(g>>1)*N + col] — zero extra memory),
//     no global scale, decode-first admission (RB forced 1; multi-pass keeps
//     big batches correct); dequant8_iq4nl lifts TurboMind's
//     Transform_HMMA_SM70_Lut4 constants; slot contract identical to
//     dequant8_tm so the existing QPN prepack applies unchanged.
//   * Entry renamed skinny_gguf_moe_qpn_sm70; registered under
//     TORCH_EXTENSION_NAME (standalone, no _C clash). Other vendored kernels
//     stay compiled but unregistered (dead; mode 4 is never dispatched to
//     them).
// Own kernels added below the vendored section (see README.md for the
// version table and A/B results):
//   * v3/v5 skinny_gguf_route_stable_kernel + _sm70: stable compact routing
//     planner (perm/inverse/offsets/sorted_ids/gids/goff), no row gather.
//   * v4/v5/v7/v8 skinny_gguf_moe_qpn_w13_silu<SPLITK>: fused gate+up+silu
//     over two IQ4 QPN banks, x_slot_major / out_sorted, splitk 4/8/16 with
//     software-prefetched codes+scales, optional zero_out buffer clearing.
//   * v6 dequant8_affine4 + skinny_gguf_moe_qpn_affine<SPLITK>: Q4_K affine
//     decode (value = nibble*scale + min; min is the negative additive bias
//     of AffineGGUFProjection), stats = [E, K/32, N] int32 half2.
//   * v8 skinny_gguf_moe_qpn_affine_fused<SPLITK>: grouped affine down with
//     fused weighted unroute (half2 atomicAdd into token-major output).
// Tests: tests/test-iq4-routing.py, tests/test-iq4-decode.py,
// tests/check-iq4-bank.py.

// Skinny NVFP4/MXFP4 GEMM and grouped MoE kernels for SM70/SM75, taken from
// dnv2003/v100-skinny (MIT) with the grouped MoE kernel and the MXFP4 scale
// mode added by its contributors. See LICENSE.v100-skinny in this directory
// for the retained MIT notice.
//
// Weights are prepacked once at load into mma.m8n8k4 fragment order
// ([tile N/32][group K/16][lane 32] x 8B codes, one scale byte per lane and
// scale group); the permutation lives in
// vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py.

#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <array>
#include <atomic>
#include <algorithm>
#include <cstdlib>
#include <type_traits>

namespace {

__device__ __forceinline__ half2 fp8e4m3_to_half2(unsigned char b) {
  const unsigned short hb =
      (((unsigned short)b & 0x80u) << 8) | (((unsigned short)b & 0x7Fu) << 7);
  const half hs =
      __hmul(__ushort_as_half(hb), __ushort_as_half(0x5C00));  // *256
  return __halves2half2(hs, hs);
}

__device__ __forceinline__ half2 fp8e4m3_to_half2_raw(unsigned char b) {
  const unsigned short hb =
      (((unsigned short)b & 0x80u) << 8) | (((unsigned short)b & 0x7Fu) << 7);
  const half hs = __ushort_as_half(hb);
  return __halves2half2(hs, hs);
}

__device__ __forceinline__ int ld_nc_s32_nocse(const int* ptr) {
  int val;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(val) : "l"(ptr));
  return val;
}

// Decode a pair of raw FP8-E4M3 scale bytes from a packed uint32_t and scale
// both by gm2 in a single HMUL2 (100% bit-exact to two scalar byte decodes).
__device__ __forceinline__ void decode_s4_pair_scaled(uint32_t s4, int pair_idx,
                                                      half2 gm2, half2& out0,
                                                      half2& out1) {
  const unsigned p = (pair_idx == 0) ? __byte_perm(s4, 0u, 0x4140u)
                                     : __byte_perm(s4, 0u, 0x4342u);
  const unsigned v = ((p << 8) & 0x80008000u) | ((p << 7) & 0x3f803f80u);
  const half2 sc = __hmul2(*reinterpret_cast<const half2*>(&v), gm2);
  const unsigned sc_u = *reinterpret_cast<const unsigned*>(&sc);
  const unsigned u0 = __byte_perm(sc_u, 0u, 0x1010u);
  const unsigned u1 = __byte_perm(sc_u, 0u, 0x3232u);
  out0 = *reinterpret_cast<const half2*>(&u0);
  out1 = *reinterpret_cast<const half2*>(&u1);
}

template <int SPLITK, bool DUAL_CS>
struct W13GeneralSmem {
  const half* xrows[8];
  int slots[8];
  alignas(16) float cs[SPLITK][256];
  alignas(16) float cs_u[DUAL_CS ? SPLITK : 1][DUAL_CS ? 256 : 1];
};

struct W13K2048Vec4Smem {
  alignas(16) float cs[8][256];  // Exactly 8,192 B (4 CTAs/SM <= 32 KiB + 64
                                 // KiB L1)
};

// MXFP4 block scale: E8M0 is a bare exponent, value = 2^(b - 127). fp16
// stores exponent + 15, so the field is b - 112 and the mantissa stays 0 --
// one shift, no multiply. Callers keep the checkpoint's global factor in
// gm2, which is what holds b - 112 inside fp16's normal range (1..30).
__device__ __forceinline__ half2 e8m0_to_half2(unsigned char b) {
  const unsigned short hb = (unsigned short)(((int)b - 112) << 10);
  const half hs = __ushort_as_half(hb);
  return __halves2half2(hs, hs);
}

// Group-scale layouts a weight tile can carry. NVFP4 ships one fp8-e4m3
// scale per 16 codes; MXFP4 one E8M0 scale per 32; FP8_BLOCK_128 carries
// uint8 e4m3fn QPN8 codes (16 bytes/lane per K-group) and one pre-scaled
// FP16 block scale (scale_inv * 256) per 128x128 tile.
enum ScaleMode {
  SCALE_NVFP4_FP8_16 = 0,
  SCALE_MXFP4_E8M0_32 = 1,
  SCALE_FP8_BLOCK_128 = 2,
  SCALE_NVFP4_FP8_16_VEC4 = 3,
  SCALE_IQ4_FP16_32 = 4
};

__device__ __forceinline__ void fp8x8_to_half2x4(uint2 q, half2 out[4]) {
  constexpr unsigned kSign = 0x80008000u;
  constexpr unsigned kExponentMantissa = 0x3f803f80u;
  unsigned p0 = __byte_perm(q.x, q.y, 0x0400);
  unsigned p1 = __byte_perm(q.x, q.y, 0x0501);
  unsigned p2 = __byte_perm(q.x, q.y, 0x0602);
  unsigned p3 = __byte_perm(q.x, q.y, 0x0703);
  unsigned v0 = ((p0 << 8) & kSign) | ((p0 << 7) & kExponentMantissa);
  unsigned v1 = ((p1 << 8) & kSign) | ((p1 << 7) & kExponentMantissa);
  unsigned v2 = ((p2 << 8) & kSign) | ((p2 << 7) & kExponentMantissa);
  unsigned v3 = ((p3 << 8) & kSign) | ((p3 << 7) & kExponentMantissa);
  out[0] = *reinterpret_cast<const half2*>(&v0);
  out[1] = *reinterpret_cast<const half2*>(&v1);
  out[2] = *reinterpret_cast<const half2*>(&v2);
  out[3] = *reinterpret_cast<const half2*>(&v3);
}

__device__ __forceinline__ void fp8x8_to_half2x4_scaled(uint2 q, half2 sc2,
                                                        half2 out[4]) {
  fp8x8_to_half2x4(q, out);
  out[0] = __hmul2(out[0], sc2);
  out[1] = __hmul2(out[1], sc2);
  out[2] = __hmul2(out[2], sc2);
  out[3] = __hmul2(out[3], sc2);
}

__device__ __forceinline__ int fp8_qpn8_lane_from_col(int col) {
  return (col & 3) | (((col >> 3) & 3) << 2) | (((col >> 2) & 1) << 4);
}

__device__ __forceinline__ int fp8_qpn8_physical_k(int logical_k) {
  const int local = logical_k & 7;
  return (logical_k & 8) + (local >> 1) + ((local & 1) << 2);
}

__global__ void fp8_moe_qpn8_prepack_sm70_kernel(
    uint8_t* __restrict__ codes, const uint8_t* __restrict__ qweight, int E,
    int N, int K) {
  const size_t total = static_cast<size_t>(E) * N * K;
  const int n_tiles = N >> 5;
  const int groups_k16 = K >> 4;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const size_t per_e = static_cast<size_t>(N) * K;
    const int e = static_cast<int>(idx / per_e);
    const size_t rem = idx - static_cast<size_t>(e) * per_e;
    const int row = static_cast<int>(rem / K);
    const int logical_k = static_cast<int>(rem - static_cast<size_t>(row) * K);
    const int tile = row >> 5;
    const int lane = fp8_qpn8_lane_from_col(row & 31);
    const int group = logical_k >> 4;
    const int physical_k = fp8_qpn8_physical_k(logical_k & 15);
    const size_t packed_idx =
        ((((static_cast<size_t>(e) * n_tiles + tile) * groups_k16 + group) *
              32 +
          lane) *
             16 +
         physical_k);
    codes[packed_idx] = qweight[idx];
  }
}

// Raw scale byte of group g and its decode, split so a caller can issue the
// load ahead of its use.
template <int MODE>
__device__ __forceinline__ uint8_t group_scale_byte(const uint8_t* sb, int g) {
  if (MODE == SCALE_MXFP4_E8M0_32) return __ldg(sb + (size_t)(g >> 1) * 32);
  return __ldg(sb + (size_t)g * 32);
}

template <int MODE>
__device__ __forceinline__ half2 decode_scale(uint8_t b) {
  if (MODE == SCALE_MXFP4_E8M0_32) return e8m0_to_half2(b);
  return fp8e4m3_to_half2(b);
}

template <int MODE>
__device__ __forceinline__ half2 group_scale(const uint8_t* sb, int g) {
  // NOTE: SCALE_IQ4_FP16_32 does NOT go through group_scale — its scales
  // are the canonical GGUF stats ([K/32, N] int16 = FP16 bits), read
  // inlined at the call site as stats[(g >> 1) * N + col].
  return decode_scale<MODE>(group_scale_byte<MODE>(sb, g));
}

// XOR swizzle on the low 3 bits of a k-pair index; conflict-free for the

// Alternative e2m1 decoder derived from TurboMind's cvt_f16x8_e2m1
// (Apache-2.0; 1Cat-vLLM csrc/sm70_turbomind/lmdeploy/src/turbomind/
// kernels/attention/quantization.h). Shifts sign/EM bits into fp16
// positions; the 2^14 exponent re-bias is folded into the caller's
// scale, so no extra multiply. Output half2 pairing is INTERLEAVED:
// out[i] holds codes (i, i+4) of the 8-code word.
__device__ __forceinline__ void dequant8_tm(unsigned q, half2 sc2p,
                                            half2 out[4]) {
  // 11-op PRMT+LOP3 formulation (100% bit-identical to shift+mask for all q).
  const unsigned xe1 = ((q << 4) & 0x80808080u) | ((q << 1) & 0x0E0E0E0Eu);
  const unsigned xo = (q & 0x80808080u) | ((q >> 3) & 0x0E0E0E0Eu);
  unsigned v0 = __byte_perm(xe1, 0u, 0x2404u);
  unsigned v1 = __byte_perm(xo, 0u, 0x2404u);
  unsigned v2 = xe1 & 0xFF00FF00u;
  unsigned v3 = xo & 0xFF00FF00u;
  out[0] = __hmul2(*reinterpret_cast<half2*>(&v0), sc2p);
  out[1] = __hmul2(*reinterpret_cast<half2*>(&v1), sc2p);
  out[2] = __hmul2(*reinterpret_cast<half2*>(&v2), sc2p);
  out[3] = __hmul2(*reinterpret_cast<half2*>(&v3), sc2p);
}

// IQ4_NL table decode for GGUF IQ4_XS (SCALE_IQ4_FP16_32). The three
// byte_perm constants are lifted verbatim from TurboMind's
// Transform_HMMA_SM70_Lut4 (transform.h, production-proven); values are the
// official kvalues_iq4nl embedded as (value + 128) fp16 mantissa bits under
// magic 0x6400, subtracted back by bias 0x6480. v11 slot contract: the GGUF
// IQ4 QPN prepack packs original k-pair bytes in order (byte j = k 2j,2j+1),
// so out[i] = half2(value of byte i low nibble, byte i high nibble), i.e.
// (nibble 2i, nibble 2i+1) of the 8-nibble word. (NVFP4 dequant8_tm keeps
// the old interleaved (i, i+4) QPN prepack.)
__device__ __forceinline__ uint32_t iq4nl_values(uint32_t nibbles) {
  const uint32_t selector = nibbles & 0x7777U;
  const uint32_t lo = __byte_perm(0x3F2D1801U, 0x766A5D4FU, selector);
  const uint32_t hi = __byte_perm(0xA6998D81U, 0xF1D9C5B5U, selector);
  return __byte_perm(lo, hi, ((nibbles & 0x8888U) >> 1) | 0x3210U);
}

__device__ __forceinline__ void dequant8_iq4nl(unsigned q, half2 sc2,
                                               half2 out[4]) {
  constexpr uint32_t magic = 0x64006400U;
  constexpr uint32_t bias = 0x64806480U;  // 1152 == 1024 + 128
  const uint32_t ev = iq4nl_values(q);
  const uint32_t od = iq4nl_values(q >> 16);
  // out[0..3] pair adjacent nibbles: ev holds nibbles 0..3, od holds 4..7.
  // Selector nibbles place the two value bytes at byte0 / byte2; byte1/3 are
  // masked away and replaced by the 0x64 high bytes of magic.
  constexpr uint32_t sels[4] = {0x0100U, 0x0302U, 0x0504U, 0x0706U};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t halves =
        magic | (__byte_perm(ev, od, sels[i]) & 0x00FF00FFU);
    out[i] = __hmul2(__hsub2((const half2&)halves, (const half2&)bias), sc2);
  }
}

// ---------------------------------------------------------------------------
// QPN kernel: Volta-native four-quadpair mma.m8n8k4, M 1..16.
//
// The quadpairs split the N dimension: one warp instruction = four
// independent 8x8x4 MMAs sharing a single 8x4 activation A tile (the A
// fragment map depends only on lane-position inside the quadpair, so
// QP-sibling lanes hold identical A registers). MT template = number of
// 8-row A tiles (MT=2 decodes B once for M 9..16). Weights arrive
// PREPACKED in fragment order ([tile N/32][group K/16][lane 32] x 8B,
// nibbles pre-interleaved so dequant8_tm's (i, i+4) output IS the
// adjacent-k B register pair), built once at weight load by qpn_prepack in
// vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py.
// No smem in the main loop, no barriers except the cross-warp K-reduce
// at output (CTA = 4 warps splitting K to keep the grid at N/32).
// ---------------------------------------------------------------------------

#define SKINNY_MMA_8N8K4(C, A0, A1, B0, B1)                         \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// Fine-grained interleaved gate+up dequant + HMMA: eliminates back-to-back
// HMMA accumulator RAW hazards on cg/cu and overlaps B[2..3] dequant with
// B[0..1] HMMA (100% bit-exact to sequential dequant8_tm + HMMA).
__device__ __forceinline__ void dequant8_tm_dual_mma_fine(
    unsigned qg, half2 scg, unsigned qu, half2 scu, uint4 a, float cg[8],
    float cu[8]) {
  const unsigned xeg = ((qg << 4) & 0x80808080u) | ((qg << 1) & 0x0E0E0E0Eu);
  const unsigned xog = (qg & 0x80808080u) | ((qg >> 3) & 0x0E0E0E0Eu);
  const unsigned xeu = ((qu << 4) & 0x80808080u) | ((qu << 1) & 0x0E0E0E0Eu);
  const unsigned xou = (qu & 0x80808080u) | ((qu >> 3) & 0x0E0E0E0Eu);

  unsigned vg0 = __byte_perm(xeg, 0u, 0x2404u);
  unsigned vg1 = __byte_perm(xog, 0u, 0x2404u);
  unsigned vu0 = __byte_perm(xeu, 0u, 0x2404u);
  unsigned vu1 = __byte_perm(xou, 0u, 0x2404u);
  half2 bg0 = __hmul2(*reinterpret_cast<half2*>(&vg0), scg);
  half2 bg1 = __hmul2(*reinterpret_cast<half2*>(&vg1), scg);
  half2 bu0 = __hmul2(*reinterpret_cast<half2*>(&vu0), scu);
  half2 bu1 = __hmul2(*reinterpret_cast<half2*>(&vu1), scu);

  SKINNY_MMA_8N8K4(cg, a.x, a.y, *reinterpret_cast<const unsigned*>(&bg0),
                   *reinterpret_cast<const unsigned*>(&bg1));
  SKINNY_MMA_8N8K4(cu, a.x, a.y, *reinterpret_cast<const unsigned*>(&bu0),
                   *reinterpret_cast<const unsigned*>(&bu1));

  unsigned vg2 = xeg & 0xFF00FF00u;
  unsigned vg3 = xog & 0xFF00FF00u;
  unsigned vu2 = xeu & 0xFF00FF00u;
  unsigned vu3 = xou & 0xFF00FF00u;
  half2 bg2 = __hmul2(*reinterpret_cast<half2*>(&vg2), scg);
  half2 bg3 = __hmul2(*reinterpret_cast<half2*>(&vg3), scg);
  half2 bu2 = __hmul2(*reinterpret_cast<half2*>(&vu2), scu);
  half2 bu3 = __hmul2(*reinterpret_cast<half2*>(&vu3), scu);

  SKINNY_MMA_8N8K4(cg, a.z, a.w, *reinterpret_cast<const unsigned*>(&bg2),
                   *reinterpret_cast<const unsigned*>(&bg3));
  SKINNY_MMA_8N8K4(cu, a.z, a.w, *reinterpret_cast<const unsigned*>(&bu2),
                   *reinterpret_cast<const unsigned*>(&bu3));
}

template <int MT>
__global__ void skinny_nvfp4_qpn(const uint8_t* __restrict__ qcodes,
                                 const uint8_t* __restrict__ qscales,
                                 const half* __restrict__ x,
                                 half* __restrict__ y, int N, int K, int M,
                                 float gscale) {
  constexpr int WARPS = 4;
  __shared__ float cs[WARPS][MT * 256];

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);  // A row & B local col
  const int G = K >> 4, Gq = G / WARPS;
  const int g0 = warp * Gq;
  const uint2* cb =
      reinterpret_cast<const uint2*>(qcodes) + (size_t)tile * G * 32 + lane;
  const uint8_t* sb = qscales + (size_t)tile * G * 32 + lane;

  const half2 gm2 = __float2half2_rn(gscale * 16384.f);
  float c[MT][8];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int i = 0; i < 8; i++) c[t][i] = 0.f;

#pragma unroll 4
  for (int g = g0; g < g0 + Gq; g++) {
    const uint2 q2 = __ldcs(cb + (size_t)g * 32);
    const half2 sc2 =
        __hmul2(fp8e4m3_to_half2(__ldg(sb + (size_t)g * 32)), gm2);
    half2 b[8];
    dequant8_tm(q2.x, sc2, b + 0);  // slices 0,1 (k0..7 adjacent pairs)
    dequant8_tm(q2.y, sc2, b + 4);  // slices 2,3 (k8..15)
    const unsigned* B = reinterpret_cast<const unsigned*>(b);
#pragma unroll
    for (int t = 0; t < MT; t++) {
      const int ar = t * 8 + r;
      uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
      if (ar < M) {
        const half* xrow = x + (size_t)ar * K;
        a01 = *reinterpret_cast<const uint4*>(xrow + g * 16);
        a23 = *reinterpret_cast<const uint4*>(xrow + g * 16 + 8);
      }
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
      SKINNY_MMA_8N8K4(c[t], A0[0], A0[1], B[0], B[1]);
      SKINNY_MMA_8N8K4(c[t], A0[2], A0[3], B[2], B[3]);
      SKINNY_MMA_8N8K4(c[t], A1[0], A1[1], B[4], B[5]);
      SKINNY_MMA_8N8K4(c[t], A1[2], A1[3], B[6], B[7]);
    }
  }

  // C map (mma8_probe.cu, roles swapped): reg i of lane L ->
  //   A-row (i&2)|((L&16)?4:0)|(L&1); B-col (i&1)|(((L>>1)&1)<<1)|((i>>2)<<2)
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[warp][(t * 8 + row) * 32 + qp * 8 + col] = c[t][i];
    }
  __syncthreads();  // the only barrier: cross-warp K reduce
  for (int e = threadIdx.x; e < MT * 256; e += blockDim.x) {
    const float v = cs[0][e] + cs[1][e] + cs[2][e] + cs[3][e];
    const int row = e >> 5, col = e & 31;
    if (row < M) y[(size_t)row * N + (size_t)tile * 32 + col] = __float2half(v);
  }
}

// ---------------------------------------------------------------------------
// Grouped MoE QPN kernel: device-side routing (permutation and group
// offsets on the device, inactive experts exit before touching their
// weights, CUDA-graph safe) around the QPN tensor-core dataflow (mma.m8n8k4
// on fragment-order prepacked weights, SPLITK warps splitting K on one N=32
// tile, NACC independent accumulator fragments). Weights are prepacked per
// expert by qpn_prepack: [E][tile N/32][group K/16][lane 32] x 8B codes plus
// the scale bytes. A rows come through the slot indirection (token-major x
// for w13, slot-major for w2).
// Routing arrives COMPACT: grid.y spans slot-count-many group slots (a
// static bound, so it captures into CUDA graphs), `gids[grp]` names the
// group's expert and `goff[grp]..goff[grp+1]` its slot range; padding
// groups carry an empty range and exit. This keeps the launch independent
// of the expert count -- with a per-expert grid, many-expert models
// (E=512, top-k 10, T=1) schedule thousands of empty blocks that cost
// more than the actual work.
// ---------------------------------------------------------------------------
// RB row blocks share one weight load: each group's codes are fetched and
// dequantized once and feed the MMAs of up to RB x 8 rows, instead of one
// re-read per 8-row pass. Every row keeps its own accumulators and the same
// K order, so the result does not depend on RB.

template <int SPLITK, int NACC, int SCALE_MODE = SCALE_NVFP4_FP8_16, int RB = 1>
__global__ void __launch_bounds__(32 * SPLITK)
    skinny_nvfp4_moe_qpn(const uint8_t* __restrict__ qcodes,
                         const uint8_t* __restrict__ qscales,
                         const float* __restrict__ gscales,
                         const half* __restrict__ x, half* __restrict__ y_slots,
                         const int* __restrict__ perm,
                         const int* __restrict__ gids,
                         const int* __restrict__ goff, int N, int K, int topk,
                         int x_slot_major) {
  constexpr int MMAX = 8;
  constexpr int ROWS = RB * MMAX;
  // Activations are staged per warp, XCH groups at a time: the four
  // quadpairs of a warp read the same A rows, so loading them straight from
  // global memory issued every load four times. Rows are padded to 40 halves
  // (80 B) so the eight rows of a fragment fall into distinct banks.
  constexpr int XCH = 2;
  constexpr int XROW = XCH * 16 + 8;
  __shared__ const half* xrows[ROWS];
  __shared__ int slots[ROWS];
  // The activation stage (used while computing; decode, RB = 1, reads A
  // directly and needs none) and the split-K reduction buffer (used after)
  // share one allocation, which keeps two 512-thread blocks resident on a
  // 64 KiB-shared Turing SM.
  constexpr int XS_BYTES = (RB == 1 ? 1 : SPLITK) * RB * MMAX * XROW * 2;
  constexpr int CS_BYTES = SPLITK * 256 * 4;
  __shared__ __align__(
      16) unsigned char smem[XS_BYTES > CS_BYTES ? XS_BYTES : CS_BYTES];
  auto xs = reinterpret_cast<half(*)[RB][MMAX][XROW]>(smem);
  auto cs = reinterpret_cast<float (*)[256]>(smem);

  const int grp = blockIdx.y;
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;  // block-uniform: padding group, no weight read
  const int e = gids[grp];

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int G = K >> 4, Gq = G / SPLITK;
  const int g0 = warp * Gq;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    ((size_t)e * (N >> 5) + tile) * G * 32 + lane;
  // MXFP4 keeps one scale per 32 codes, so its table is half as long.
  const int SG = (SCALE_MODE == SCALE_MXFP4_E8M0_32) ? (G >> 1) : G;
  const uint8_t* sb = qscales + ((size_t)e * (N >> 5) + tile) * SG * 32 + lane;
  // MODE 4 reads scales from the canonical GGUF stats layout ([K/32, N]
  // int16 = FP16 bits, one entry per 32-code block and N column) — the
  // lane's column offset and the per-expert base are computed here.
  const uint16_t* sb16 = reinterpret_cast<const uint16_t*>(qscales) +
      (size_t)e * (K >> 5) * N;
  const int scol = qp * 8 + r;
  // MODE 4 has no global scale (gscales may be a dummy; never read).
  const half2 gm2 = (SCALE_MODE == SCALE_IQ4_FP16_32)
      ? __float2half2_rn(1.f)
      : __float2half2_rn(gscales[e] * 16384.f);

  // An expert with more than ROWS slots (hash routing at decode, large
  // prefill chunks) takes one pass per ROWS rows, each re-reading this
  // tile's weights; within a pass the weights are read once.
  for (int base = 0; base < cnt; base += ROWS) {
    const int rows = min(ROWS, cnt - base);
    const int blocks = (rows + MMAX - 1) / MMAX;
    __syncthreads();  // previous pass done with slots/xrows/cs
    if (threadIdx.x < ROWS) {
      const int m = threadIdx.x;
      const int slot = m < rows ? perm[beg + base + m] : 0;
      slots[m] = slot;
      xrows[m] = x + (size_t)(x_slot_major ? slot : slot / topk) * K;
    }
    __syncthreads();
    float c[RB][NACC][8];
#pragma unroll
    for (int bl = 0; bl < RB; bl++)
#pragma unroll
      for (int a = 0; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < 8; i++) c[bl][a][i] = 0.f;

    if constexpr (RB == 1) {
      // Decode (at most 8 rows per expert): staging costs more than the
      // repeated loads it saves, so A comes straight from global memory.
      const half* xr = r < rows ? xrows[r] : nullptr;
#pragma unroll 4
      for (int g = g0; g < g0 + Gq; g++) {
        const uint2 q2 = __ldcs(cb + (size_t)g * 32);
        half2 sc2;
        if constexpr (SCALE_MODE == SCALE_IQ4_FP16_32) {
          // Semantic column is tile*32 + scol (stats are [K/32, N] with N =
          // the full per-rank width); without the tile term every tile
          // shares tile 0's scale columns.
          const half sv = __ushort_as_half(
              sb16[(size_t)(g >> 1) * N + tile * 32 + scol]);
          sc2 = __hmul2(__halves2half2(sv, sv), gm2);
        } else {
          sc2 = __hmul2(group_scale<SCALE_MODE>(sb, g), gm2);
        }
        half2 bq[8];
        if constexpr (SCALE_MODE == SCALE_IQ4_FP16_32) {
          dequant8_iq4nl(q2.x, sc2, bq + 0);
          dequant8_iq4nl(q2.y, sc2, bq + 4);
        } else {
          dequant8_tm(q2.x, sc2, bq + 0);
          dequant8_tm(q2.y, sc2, bq + 4);
        }
        const unsigned* B = reinterpret_cast<const unsigned*>(bq);
        uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
        if (xr) {
          a01 = *reinterpret_cast<const uint4*>(xr + g * 16);
          a23 = *reinterpret_cast<const uint4*>(xr + g * 16 + 8);
        }
        const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
        const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
        SKINNY_MMA_8N8K4(c[0][0], A0[0], A0[1], B[0], B[1]);
        SKINNY_MMA_8N8K4(c[0][1 % NACC], A0[2], A0[3], B[2], B[3]);
        SKINNY_MMA_8N8K4(c[0][2 % NACC], A1[0], A1[1], B[4], B[5]);
        SKINNY_MMA_8N8K4(c[0][3 % NACC], A1[2], A1[3], B[6], B[7]);
      }
    } else {
      // Lane l stages 16 B of row (l >> 2) of each row block per chunk. The
      // next chunk's codes and scales -- streamed from DRAM, unlike the
      // activation rows every tile shares through L2 -- are loaded while the
      // current one computes, hiding the latency that dominated the prefill
      // stalls.
      const int srow = lane >> 2, scol = (lane & 3) * 8;
      const int gend = g0 + Gq;
      // A warp's slice may end on an odd group (K/16 = splitk, for instance),
      // so every read of a chunk's second group is bounded by gend. The guards
      // are uniform across the warp and fall away when Gq is even.
      uint2 qv[XCH];
      uint8_t sv[XCH];
      auto load_weights = [&](int gc) {
#pragma unroll
        for (int gi = 0; gi < XCH; gi++) {
          if (gi > 0 && gc + gi >= gend) break;
          qv[gi] = __ldcs(cb + (size_t)(gc + gi) * 32);
          sv[gi] = group_scale_byte<SCALE_MODE>(sb, gc + gi);
        }
      };
      load_weights(g0);
      for (int gc = g0; gc < gend; gc += XCH) {
        const int gcnt = min(XCH, gend - gc);
#pragma unroll
        for (int bl = 0; bl < RB; bl++) {
          if (bl > 0 && bl >= blocks) break;  // block-uniform
          const int row = bl * MMAX + srow;
          uint4 v = make_uint4(0, 0, 0, 0);
          // scol spans 8 halves inside the chunk, so it belongs to group
          // gc + scol / 16; skip it when that group is past the slice.
          if (row < rows && scol / 16 < gcnt)
            v = *reinterpret_cast<const uint4*>(xrows[row] + gc * 16 + scol);
          *reinterpret_cast<uint4*>(&xs[warp][bl][srow][scol]) = v;
        }
        uint2 q[XCH];
        uint8_t s[XCH];
#pragma unroll
        for (int gi = 0; gi < XCH; gi++) {
          if (gi > 0 && gi >= gcnt) break;
          q[gi] = qv[gi];
          s[gi] = sv[gi];
        }
        __syncwarp();
        if (gc + XCH < gend) load_weights(gc + XCH);
#pragma unroll
        for (int gi = 0; gi < XCH; gi++) {
          if (gi > 0 && gi >= gcnt) break;
          const uint2 q2 = q[gi];
          const half2 sc2 = __hmul2(decode_scale<SCALE_MODE>(s[gi]), gm2);
          half2 bq[8];
          if constexpr (SCALE_MODE == SCALE_IQ4_FP16_32) {
            dequant8_iq4nl(q2.x, sc2, bq + 0);
            dequant8_iq4nl(q2.y, sc2, bq + 4);
          } else {
            dequant8_tm(q2.x, sc2, bq + 0);
            dequant8_tm(q2.y, sc2, bq + 4);
          }
          const unsigned* B = reinterpret_cast<const unsigned*>(bq);
#pragma unroll
          for (int bl = 0; bl < RB; bl++) {
            // Block 0 always has rows; only later blocks can be empty (block-
            // uniform), and keeping block 0 unguarded leaves RB = 1
            // branch-free.
            if (bl > 0 && bl >= blocks) break;
            const uint4 a01 =
                *reinterpret_cast<const uint4*>(&xs[warp][bl][r][gi * 16]);
            const uint4 a23 =
                *reinterpret_cast<const uint4*>(&xs[warp][bl][r][gi * 16 + 8]);
            const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
            const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
            SKINNY_MMA_8N8K4(c[bl][0], A0[0], A0[1], B[0], B[1]);
            SKINNY_MMA_8N8K4(c[bl][1 % NACC], A0[2], A0[3], B[2], B[3]);
            SKINNY_MMA_8N8K4(c[bl][2 % NACC], A1[0], A1[1], B[4], B[5]);
            SKINNY_MMA_8N8K4(c[bl][3 % NACC], A1[2], A1[3], B[6], B[7]);
          }
        }
        __syncwarp();  // chunk consumed before the next one overwrites xs
      }
    }

    // Other warps may still read their stage, which the reduction buffer
    // overlaps.
    if constexpr (RB > 1) __syncthreads();
#pragma unroll
    for (int bl = 0; bl < RB; bl++) {
      if (bl > 0 && bl >= blocks) break;  // block-uniform: barriers match
#pragma unroll
      for (int a = 1; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < 8; i++) c[bl][0][i] += c[bl][a][i];
      if constexpr (SPLITK == 1) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int row =
              bl * MMAX + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
          const int col =
              qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
          if (row < rows)
            y_slots[(size_t)slots[row] * N + (size_t)tile * 32 + col] =
                __float2half(c[bl][0][i]);
        }
      } else {
        if (bl > 0) __syncthreads();  // previous block done reading cs
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
          cs[warp][row * 32 + qp * 8 + col] = c[bl][0][i];
        }
        __syncthreads();
        for (int t = threadIdx.x; t < 256; t += blockDim.x) {
          float v = 0.f;
#pragma unroll
          for (int w = 0; w < SPLITK; w++) v += cs[w][t];
          const int row = bl * MMAX + (t >> 5), col = t & 31;
          if (row < rows)
            y_slots[(size_t)slots[row] * N + (size_t)tile * 32 + col] =
                __float2half(v);
        }
      }
    }
  }
}

// 4-N-tile (128-col) SPLITK=1 grouped MoE QPN kernel for K=128 (e.g. Qwen4 w2).
// Cuts grid by 4x, boosts occupancy to 64 warps/SM, cooperatively stages
// inter[8][128] once into smem, software-pipelines weights, and writes
// coalesced 16B uint4 outputs with zero epilogue __syncthreads().
template <int SCALE_MODE = SCALE_NVFP4_FP8_16>
__global__ void __launch_bounds__(128, 8) skinny_nvfp4_moe_qpn_w2_nt4(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ x,
    half* __restrict__ y_slots, const int* __restrict__ perm,
    const int* __restrict__ gids, const int* __restrict__ goff, int N) {
  __shared__ int slots[8];
  __shared__ __align__(16) half xs[8][136];
  __shared__ __align__(16) half ys[4][8][32];

  const int grp = blockIdx.y;
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;
  const int e = gids[grp];

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x * 4 + warp;
  const int ntiles = N >> 5;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  constexpr int G = 8;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    ((size_t)e * ntiles + tile) * G * 32 + lane;
  const int SG = (SCALE_MODE == SCALE_MXFP4_E8M0_32) ? 4 : 8;
  const uint8_t* sb = qscales + ((size_t)e * ntiles + tile) * SG * 32 + lane;
  const half2 gm2 = __float2half2_rn(gscales[e] * 16384.f);

  for (int base = 0; base < cnt; base += 8) {
    const int rows = min(8, cnt - base);
    if (base > 0) __syncthreads();
    if (tid < 8) slots[tid] = tid < rows ? perm[beg + base + tid] : 0;
    __syncthreads();

    const int sr = tid >> 4;
    const int sc = (tid & 15) * 8;
    *reinterpret_cast<uint4*>(&xs[sr][sc]) =
        sr < rows ? __ldg(reinterpret_cast<const uint4*>(
                        x + (size_t)slots[sr] * 128 + sc))
                  : make_uint4(0, 0, 0, 0);
    __syncthreads();

    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint2 q_next = __ldcs(cb);
    uint8_t s_next = group_scale_byte<SCALE_MODE>(sb, 0);
#pragma unroll
    for (int g = 0; g < 8; g++) {
      const uint2 q2 = q_next;
      const uint8_t sb_val = s_next;
      if (g + 1 < 8) {
        q_next = __ldcs(cb + (size_t)(g + 1) * 32);
        s_next = group_scale_byte<SCALE_MODE>(sb, g + 1);
      }
      const half2 sc2 = __hmul2(decode_scale<SCALE_MODE>(sb_val), gm2);
      half2 bq[8];
      dequant8_tm(q2.x, sc2, bq + 0);
      dequant8_tm(q2.y, sc2, bq + 4);
      const unsigned* B = reinterpret_cast<const unsigned*>(bq);
      const uint4 a01 = *reinterpret_cast<const uint4*>(&xs[r][g * 16]);
      const uint4 a23 = *reinterpret_cast<const uint4*>(&xs[r][g * 16 + 8]);
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
      SKINNY_MMA_8N8K4(c, A0[0], A0[1], B[0], B[1]);
      SKINNY_MMA_8N8K4(c, A0[2], A0[3], B[2], B[3]);
      SKINNY_MMA_8N8K4(c, A1[0], A1[1], B[4], B[5]);
      SKINNY_MMA_8N8K4(c, A1[2], A1[3], B[6], B[7]);
    }

#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col =
          qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      ys[warp][row][col] = __float2half(c[i]);
    }
    __syncwarp();
    const int wr = lane >> 2;
    const int wc = (lane & 3) * 8;
    if (wr < rows) {
      *reinterpret_cast<uint4*>(y_slots + (size_t)slots[wr] * N +
                                (size_t)tile * 32 + wc) =
          *reinterpret_cast<const uint4*>(&ys[warp][wr][wc]);
    }
  }
}

// Fused 4-N-tile (128-col) SPLITK=1 w2 + FP32 weighted scatter-add for K=128.
// Eliminates y_slots[S, N] allocation/round-trip and skinny_weighted_reduce_add
// while preserving full FP32 accumulation precision into a tiny L2-resident
// out_f32[M, N] buffer (zeroed on consume by shared_down_gated_add_f32).
template <int SCALE_MODE = SCALE_NVFP4_FP8_16>
__global__ void __launch_bounds__(128, 8)
    skinny_nvfp4_moe_qpn_w2_nt4_reduce_f32(
        const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
        const float* __restrict__ gscales, const half* __restrict__ x,
        float* __restrict__ out_f32, const float* __restrict__ topk_weights,
        const int* __restrict__ perm, const int* __restrict__ gids,
        const int* __restrict__ goff, int N, int topk) {
  __shared__ int slots[8];
  __shared__ float sw[8];
  __shared__ __align__(16) half xs[8][136];
  __shared__ __align__(16) float ys_f32[4][8][32];

  const int grp = blockIdx.y;
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;
  const int e = gids[grp];

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x * 4 + warp;
  const int ntiles = N >> 5;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  constexpr int G = 8;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    ((size_t)e * ntiles + tile) * G * 32 + lane;
  const int SG = (SCALE_MODE == SCALE_MXFP4_E8M0_32) ? 4 : 8;
  const uint8_t* sb = qscales + ((size_t)e * ntiles + tile) * SG * 32 + lane;
  const half2 gm2 = __float2half2_rn(gscales[e] * 16384.f);

  for (int base = 0; base < cnt; base += 8) {
    const int rows = min(8, cnt - base);
    if (base > 0) __syncthreads();
    if (tid < 8) {
      const int s = tid < rows ? perm[beg + base + tid] : 0;
      slots[tid] = s;
      sw[tid] = tid < rows ? __ldg(topk_weights + s) : 0.f;
    }
    __syncthreads();

    const int sr = tid >> 4;
    const int sc = (tid & 15) * 8;
    *reinterpret_cast<uint4*>(&xs[sr][sc]) =
        sr < rows ? __ldg(reinterpret_cast<const uint4*>(
                        x + (size_t)slots[sr] * 128 + sc))
                  : make_uint4(0, 0, 0, 0);
    __syncthreads();

    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint2 q_next = __ldcs(cb);
    uint8_t s_next = group_scale_byte<SCALE_MODE>(sb, 0);
#pragma unroll
    for (int g = 0; g < 8; g++) {
      const uint2 q2 = q_next;
      const uint8_t sb_val = s_next;
      if (g + 1 < 8) {
        q_next = __ldcs(cb + (size_t)(g + 1) * 32);
        s_next = group_scale_byte<SCALE_MODE>(sb, g + 1);
      }
      const half2 sc2 = __hmul2(decode_scale<SCALE_MODE>(sb_val), gm2);
      half2 bq[8];
      dequant8_tm(q2.x, sc2, bq + 0);
      dequant8_tm(q2.y, sc2, bq + 4);
      const unsigned* B = reinterpret_cast<const unsigned*>(bq);
      const uint4 a01 = *reinterpret_cast<const uint4*>(&xs[r][g * 16]);
      const uint4 a23 = *reinterpret_cast<const uint4*>(&xs[r][g * 16 + 8]);
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
      SKINNY_MMA_8N8K4(c, A0[0], A0[1], B[0], B[1]);
      SKINNY_MMA_8N8K4(c, A0[2], A0[3], B[2], B[3]);
      SKINNY_MMA_8N8K4(c, A1[0], A1[1], B[4], B[5]);
      SKINNY_MMA_8N8K4(c, A1[2], A1[3], B[6], B[7]);
    }

#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col =
          qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      ys_f32[warp][row][col] = c[i] * sw[row];
    }
    __syncwarp();
    const size_t col_off = (size_t)tile * 32 + lane;
    for (int wr = 0; wr < rows; ++wr) {
      const int tok = slots[wr] / topk;
      atomicAdd(out_f32 + (size_t)tok * N + col_off, ys_f32[warp][wr][lane]);
    }
  }
}

// SwiGLU limit of swiglu_limit_func (fused_moe/utils.py): gate <= limit and
// -limit <= up <= limit, only for limit > 0. Without a limit the values pass
// untouched, so the result stays bit-identical. Comparisons rather than
// fminf/fmaxf keep a NaN, as torch.clamp does.
__device__ __forceinline__ void apply_swiglu_limit(float& gate, float& up,
                                                   float limit) {
  if (limit > 0.f) {
    gate = gate > limit ? limit : gate;
    up = up > limit ? limit : (up < -limit ? -limit : up);
  }
}

// Fused W13 (gate+up) + SiLU*mul grouped MoE QPN kernel for decode (RB=1).
// Each CTA computes BOTH gate tile `tile` and up tile `tile + N_half/32`,
// loading activation rows `x` ONCE instead of twice, reusing a single 16 KB
// `cs[SPLITK][256]` smem reduction buffer (first for gate, then for up),
// and writing SiLU(half(gate)) * half(up) directly to `inter_slots[S, N_half]`,
// with half(gate) and half(up) first held to `swiglu_limit` when it is > 0.
template <int SPLITK, int SCALE_MODE = SCALE_NVFP4_FP8_16,
          bool K2048_SPEC = false, int MIN_BLOCKS_OVERRIDE = 0,
          bool MULTI_ROW_SPEC = false>
__global__ void __launch_bounds__(
    32 * SPLITK, (MIN_BLOCKS_OVERRIDE > 0)
                     ? MIN_BLOCKS_OVERRIDE
                     : ((SCALE_MODE == SCALE_FP8_BLOCK_128)
                            ? (SPLITK <= 4 ? 4 : (SPLITK <= 8 ? 2 : 1))
                            : (SPLITK <= 4 ? 6 : (SPLITK <= 8 ? 4 : 2))))
    skinny_nvfp4_moe_qpn_w13_silu(
        const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
        const float* __restrict__ gscales, const half* __restrict__ x,
        half* __restrict__ inter_slots, const int* __restrict__ perm,
        const int* __restrict__ gids, const int* __restrict__ goff, int N_half,
        int K, int topk, float swiglu_limit) {
  constexpr int MMAX = 8;
  constexpr bool FAST_K2048_VEC4 =
      K2048_SPEC && (SPLITK == 8) && (SCALE_MODE == SCALE_NVFP4_FP8_16_VEC4);
  constexpr bool FAST_K2048_FP8 =
      K2048_SPEC && (SPLITK == 8) && (SCALE_MODE == SCALE_FP8_BLOCK_128);
  constexpr bool DUAL_CS =
      (SPLITK <= 8) && !(SPLITK == 8 && SCALE_MODE == SCALE_NVFP4_FP8_16_VEC4);
  __shared__
      std::conditional_t<FAST_K2048_VEC4 || FAST_K2048_FP8, W13K2048Vec4Smem,
                         W13GeneralSmem<SPLITK, DUAL_CS>>
          smem_storage;

  if constexpr (FAST_K2048_VEC4) {
    auto& cs = smem_storage.cs;
    const int grp = blockIdx.y;
    const int beg = __ldg(goff + grp);
    const int cnt = __ldg(goff + grp + 1) - beg;
    if (cnt <= 0) return;
    const int e = __ldg(gids + grp);

    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int half_tiles = N_half >> 5;
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
    const size_t tile_base = (size_t)e * half_tiles + blockIdx.x;
    const uint4* cb_v4 = reinterpret_cast<const uint4*>(qcodes) +
                         (tile_base * 128 + warp * 16) * 32 + lane;
    const uint32_t* sb_v4 = reinterpret_cast<const uint32_t*>(qscales) +
                            (tile_base * 64 + warp * 8) * 32 + lane;

    const float gsc_val = __ldg(gscales + e);
    const bool fold256 = (fabsf(gsc_val) <= 0.015f);

    if (__builtin_expect(cnt <= 8 && fold256 && topk == 8, 1)) {
      const half2 gm2 = __float2half2_rn(gsc_val * 4194304.f);
      int tok_r;
      {
        const int s_init = (lane < cnt) ? __ldg(perm + beg + lane) : 0;
        const int slot0 = __shfl_sync(0xffffffffu, s_init, 0);
        const int slot_r = __shfl_sync(0xffffffffu, s_init, r);
        tok_r = ((r < cnt) ? slot_r : slot0) >> 3;
      }
      const uint4* xr4 =
          reinterpret_cast<const uint4*>(x + (size_t)tok_r * 2048 + warp * 256);

      float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float cu[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

      uint4 q0_cur = __ldcs(cb_v4 + 0);
      uint4 q1_cur = __ldcs(cb_v4 + 32);
      uint32_t s4_cur = __ldcs(sb_v4 + 0);
      uint4 a0_e = __ldg(xr4 + 0);
      uint4 a1_e = __ldg(xr4 + 1);
      uint4 a0_o = __ldg(xr4 + 2);
      uint4 a1_o = __ldg(xr4 + 3);

#pragma unroll
      for (int it = 0; it < 8; ++it) {
        uint4 q0_nxt, q1_nxt;
        uint32_t s4_nxt = 0;
        if (it + 1 < 8) {
          q0_nxt = __ldcs(cb_v4 + (2 * it + 2) * 32);
          q1_nxt = __ldcs(cb_v4 + (2 * it + 3) * 32);
          s4_nxt = __ldcs(sb_v4 + (it + 1) * 32);
        }

        half2 scg0, scu0;
        decode_s4_pair_scaled(s4_cur, 0, gm2, scg0, scu0);

        half2 bw[4];
        const unsigned* B = reinterpret_cast<const unsigned*>(bw);
        dequant8_tm(q0_cur.x, scg0, bw);
        SKINNY_MMA_8N8K4(cg, a0_e.x, a0_e.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cg, a0_e.z, a0_e.w, B[2], B[3]);
        dequant8_tm(q0_cur.z, scu0, bw);
        SKINNY_MMA_8N8K4(cu, a0_e.x, a0_e.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cu, a0_e.z, a0_e.w, B[2], B[3]);

        dequant8_tm(q0_cur.y, scg0, bw);
        SKINNY_MMA_8N8K4(cg, a1_e.x, a1_e.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cg, a1_e.z, a1_e.w, B[2], B[3]);
        dequant8_tm(q0_cur.w, scu0, bw);
        SKINNY_MMA_8N8K4(cu, a1_e.x, a1_e.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cu, a1_e.z, a1_e.w, B[2], B[3]);

        if (it + 1 < 8) {
          a0_e = __ldg(xr4 + (it + 1) * 4 + 0);
          a1_e = __ldg(xr4 + (it + 1) * 4 + 1);
        }

        half2 scg1, scu1;
        decode_s4_pair_scaled(s4_cur, 1, gm2, scg1, scu1);

        dequant8_tm(q1_cur.x, scg1, bw);
        SKINNY_MMA_8N8K4(cg, a0_o.x, a0_o.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cg, a0_o.z, a0_o.w, B[2], B[3]);
        dequant8_tm(q1_cur.z, scu1, bw);
        SKINNY_MMA_8N8K4(cu, a0_o.x, a0_o.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cu, a0_o.z, a0_o.w, B[2], B[3]);

        dequant8_tm(q1_cur.y, scg1, bw);
        SKINNY_MMA_8N8K4(cg, a1_o.x, a1_o.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cg, a1_o.z, a1_o.w, B[2], B[3]);
        dequant8_tm(q1_cur.w, scu1, bw);
        SKINNY_MMA_8N8K4(cu, a1_o.x, a1_o.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cu, a1_o.z, a1_o.w, B[2], B[3]);

        if (it + 1 < 8) {
          a0_o = __ldg(xr4 + (it + 1) * 4 + 2);
          a1_o = __ldg(xr4 + (it + 1) * 4 + 3);
          q0_cur = q0_nxt;
          q1_cur = q1_nxt;
          s4_cur = s4_nxt;
        }
      }

      const int swz = (lane & 1) << 2;
      const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
      const int c0_swz = col0 ^ swz;
      const int c4_swz = (col0 + 4) ^ swz;

      if (lane < 16) {
        const int r0 = lane & 1, r2 = r0 + 2;
        *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c0_swz]) =
            make_float2(cg[0], cg[1]);
        *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c4_swz]) =
            make_float2(cg[4], cg[5]);
        *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c0_swz]) =
            make_float2(cg[2], cg[3]);
        *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c4_swz]) =
            make_float2(cg[6], cg[7]);
        *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c0_swz]) =
            make_float2(cu[0], cu[1]);
        *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c4_swz]) =
            make_float2(cu[4], cu[5]);
        *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c0_swz]) =
            make_float2(cu[2], cu[3]);
        *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c4_swz]) =
            make_float2(cu[6], cu[7]);
      }
      __syncthreads();
      const int beg_e = ld_nc_s32_nocse(goff + blockIdx.y);
      const int cnt_e = ld_nc_s32_nocse(goff + blockIdx.y + 1) - beg_e;
      if (tid < 128) {
        const int row = warp;
        if (row < cnt_e) {
          const int out_slot = __ldg(perm + beg_e + row);
          const int idx_g = row * 32 + (lane ^ ((row & 1) << 2));
          float vg = 0.f, vu = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            vg += cs[w][idx_g];
            vu += cs[w][128 + idx_g];
          }
          float gf = __half2float(__float2half_rn(vg));
          float uf = __half2float(__float2half_rn(vu));
          apply_swiglu_limit(gf, uf, swiglu_limit);
          inter_slots[(size_t)out_slot * N_half + (size_t)blockIdx.x * 32 +
                      lane] =
              __float2half_rn(__fdividef(gf, 1.0f + __expf(-gf)) * uf);
        }
      }
      if (cnt_e > 4) {
        __syncthreads();
        if (lane >= 16) {
          const int r0 = lane & 1, r2 = r0 + 2;
          *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c0_swz]) =
              make_float2(cg[0], cg[1]);
          *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c4_swz]) =
              make_float2(cg[4], cg[5]);
          *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c0_swz]) =
              make_float2(cg[2], cg[3]);
          *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c4_swz]) =
              make_float2(cg[6], cg[7]);
          *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c0_swz]) =
              make_float2(cu[0], cu[1]);
          *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c4_swz]) =
              make_float2(cu[4], cu[5]);
          *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c0_swz]) =
              make_float2(cu[2], cu[3]);
          *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c4_swz]) =
              make_float2(cu[6], cu[7]);
        }
        __syncthreads();
        if (tid < 128) {
          const int row = 4 + warp;
          if (row < cnt_e) {
            const int out_slot = __ldg(perm + beg_e + row);
            const int idx_g = warp * 32 + (lane ^ ((warp & 1) << 2));
            float vg = 0.f, vu = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
              vg += cs[w][idx_g];
              vu += cs[w][128 + idx_g];
            }
            float gf = __half2float(__float2half_rn(vg));
            float uf = __half2float(__float2half_rn(vu));
            apply_swiglu_limit(gf, uf, swiglu_limit);
            inter_slots[(size_t)out_slot * N_half + (size_t)blockIdx.x * 32 +
                        lane] =
                __float2half_rn(__fdividef(gf, 1.0f + __expf(-gf)) * uf);
          }
        }
      }
      return;
    }

    if constexpr (MULTI_ROW_SPEC) {
      if (fold256 && topk == 8) {
        const half2 gm2 = __float2half2_rn(gsc_val * 4194304.f);
        const int swz = (lane & 1) << 2;
        const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
        const int c0_swz = col0 ^ swz;
        const int c4_swz = (col0 + 4) ^ swz;
#pragma unroll 1
        for (int base = 0; base < cnt; base += 16) {
          if (base > 0) __syncthreads();
          const int rem = cnt - base;
          const int rows0 = min(8, rem);
          const int rows1 = (rem > 8) ? min(8, rem - 8) : 0;
          const int s_lo = (lane < rows0) ? __ldg(perm + beg + base + lane) : 0;
          const int slot0_lo = __shfl_sync(0xffffffffu, s_lo, 0);
          const int slot_r_lo = __shfl_sync(0xffffffffu, s_lo, r);
          const int tok0 = ((r < rows0) ? slot_r_lo : slot0_lo) >> 3;
          const uint4* xr0 = reinterpret_cast<const uint4*>(
              x + (size_t)tok0 * 2048 + warp * 256);

          float cg0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          float cu0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          float cg1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          float cu1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          int s_hi = 0;
          const uint4* xr1 = xr0;
          if (rows1 > 0) {
            s_hi = (lane < rows1) ? __ldg(perm + beg + base + 8 + lane) : 0;
            const int slot0_hi = __shfl_sync(0xffffffffu, s_hi, 0);
            const int slot_r_hi = __shfl_sync(0xffffffffu, s_hi, r);
            const int tok1 = ((r < rows1) ? slot_r_hi : slot0_hi) >> 3;
            xr1 = reinterpret_cast<const uint4*>(x + (size_t)tok1 * 2048 +
                                                 warp * 256);
          }

          const bool cache_w = (cnt > 16);
#pragma unroll 1
          for (int it = 0; it < 8; ++it) {
            const uint32_t s4 =
                cache_w ? __ldg(sb_v4 + it * 32) : __ldcs(sb_v4 + it * 32);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
              const int g_loc = 2 * it + sub;
              const uint4 q4 = cache_w ? __ldg(cb_v4 + g_loc * 32)
                                       : __ldcs(cb_v4 + g_loc * 32);
              half2 scg, scu;
              decode_s4_pair_scaled(s4, sub, gm2, scg, scu);
              half2 bw[4];
              const unsigned* B = reinterpret_cast<const unsigned*>(bw);
              {
                const uint4 a0 = __ldg(xr0 + g_loc * 2 + 0);
                dequant8_tm(q4.x, scg, bw);
                SKINNY_MMA_8N8K4(cg0, a0.x, a0.y, B[0], B[1]);
                SKINNY_MMA_8N8K4(cg0, a0.z, a0.w, B[2], B[3]);
                if (rows1 > 0) {
                  const uint4 b0 = __ldg(xr1 + g_loc * 2 + 0);
                  SKINNY_MMA_8N8K4(cg1, b0.x, b0.y, B[0], B[1]);
                  SKINNY_MMA_8N8K4(cg1, b0.z, b0.w, B[2], B[3]);
                }
                dequant8_tm(q4.z, scu, bw);
                SKINNY_MMA_8N8K4(cu0, a0.x, a0.y, B[0], B[1]);
                SKINNY_MMA_8N8K4(cu0, a0.z, a0.w, B[2], B[3]);
                if (rows1 > 0) {
                  const uint4 b0 = __ldg(xr1 + g_loc * 2 + 0);
                  SKINNY_MMA_8N8K4(cu1, b0.x, b0.y, B[0], B[1]);
                  SKINNY_MMA_8N8K4(cu1, b0.z, b0.w, B[2], B[3]);
                }
              }
              {
                const uint4 a1 = __ldg(xr0 + g_loc * 2 + 1);
                dequant8_tm(q4.y, scg, bw);
                SKINNY_MMA_8N8K4(cg0, a1.x, a1.y, B[0], B[1]);
                SKINNY_MMA_8N8K4(cg0, a1.z, a1.w, B[2], B[3]);
                if (rows1 > 0) {
                  const uint4 b1 = __ldg(xr1 + g_loc * 2 + 1);
                  SKINNY_MMA_8N8K4(cg1, b1.x, b1.y, B[0], B[1]);
                  SKINNY_MMA_8N8K4(cg1, b1.z, b1.w, B[2], B[3]);
                }
                dequant8_tm(q4.w, scu, bw);
                SKINNY_MMA_8N8K4(cu0, a1.x, a1.y, B[0], B[1]);
                SKINNY_MMA_8N8K4(cu0, a1.z, a1.w, B[2], B[3]);
                if (rows1 > 0) {
                  const uint4 b1 = __ldg(xr1 + g_loc * 2 + 1);
                  SKINNY_MMA_8N8K4(cu1, b1.x, b1.y, B[0], B[1]);
                  SKINNY_MMA_8N8K4(cu1, b1.z, b1.w, B[2], B[3]);
                }
              }
            }
          }

          auto flush_block = [&](const float (&cg)[8], const float (&cu)[8],
                                 int blk_rows, int s_vec) {
#pragma unroll 1
            for (int p = 0; p < blk_rows; p += 4) {
              __syncthreads();
              if ((lane >= 16) == (p >= 4)) {
                const int r0 = lane & 1, r2 = r0 + 2;
                *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c0_swz]) =
                    make_float2(cg[0], cg[1]);
                *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c4_swz]) =
                    make_float2(cg[4], cg[5]);
                *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c0_swz]) =
                    make_float2(cg[2], cg[3]);
                *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c4_swz]) =
                    make_float2(cg[6], cg[7]);
                *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c0_swz]) =
                    make_float2(cu[0], cu[1]);
                *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c4_swz]) =
                    make_float2(cu[4], cu[5]);
                *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c0_swz]) =
                    make_float2(cu[2], cu[3]);
                *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c4_swz]) =
                    make_float2(cu[6], cu[7]);
              }
              __syncthreads();
              if (tid < 128) {
                const int row = p + warp;
                const int out_slot = __shfl_sync(0xffffffffu, s_vec, row);
                if (row < blk_rows) {
                  const int idx_g = warp * 32 + (lane ^ ((warp & 1) << 2));
                  float vg = 0.f, vu = 0.f;
#pragma unroll
                  for (int w = 0; w < 8; ++w) {
                    vg += cs[w][idx_g];
                    vu += cs[w][128 + idx_g];
                  }
                  float gf = __half2float(__float2half_rn(vg));
                  float uf = __half2float(__float2half_rn(vu));
                  apply_swiglu_limit(gf, uf, swiglu_limit);
                  inter_slots[(size_t)out_slot * N_half +
                              (size_t)blockIdx.x * 32 + lane] =
                      __float2half_rn(__fdividef(gf, 1.0f + __expf(-gf)) * uf);
                }
              }
            }
          };
          flush_block(cg0, cu0, rows0, s_lo);
          if (rows1 > 0) flush_block(cg1, cu1, rows1, s_hi);
        }
        return;
      }
    }

    // General K=2048 VEC4 fallback (!fold256 or topk != 8)
    const half2 gm2 =
        __float2half2_rn(gsc_val * (fold256 ? 4194304.f : 16384.f));
#pragma unroll 1
    for (int base = 0; base < cnt; base += 8) {
      const int rows = min(8, cnt - base);
      if (base > 0) __syncthreads();
      const int s_lane = (lane < rows) ? __ldg(perm + beg + base + lane) : 0;
      const int slot0 = __shfl_sync(0xffffffffu, s_lane, 0);
      const int slot_r = __shfl_sync(0xffffffffu, s_lane, r);
      const int tok_r = ((r < rows) ? slot_r : slot0) / topk;
      const half* xr = x + (size_t)tok_r * 2048 + warp * 256;
      float cg[8] = {}, cu[8] = {};
#pragma unroll 1
      for (int it = 0; it < 8; ++it) {
        const uint4 q0 = __ldcs(cb_v4 + (2 * it) * 32);
        const uint4 q1 = __ldcs(cb_v4 + (2 * it + 1) * 32);
        const uint32_t s4 = __ldcs(sb_v4 + it * 32);
        auto step16 = [&](const uint4& q4, uint8_t sg, uint8_t su, int g_loc) {
          const half2 scg = __hmul2(
              fold256 ? fp8e4m3_to_half2_raw(sg) : fp8e4m3_to_half2(sg), gm2);
          const half2 scu = __hmul2(
              fold256 ? fp8e4m3_to_half2_raw(su) : fp8e4m3_to_half2(su), gm2);
          const uint4 a0 =
              __ldg(reinterpret_cast<const uint4*>(xr + g_loc * 16));
          const uint4 a1 =
              __ldg(reinterpret_cast<const uint4*>(xr + g_loc * 16 + 8));
          half2 bw[4];
          const unsigned* B = reinterpret_cast<const unsigned*>(bw);
          dequant8_tm(q4.x, scg, bw);
          SKINNY_MMA_8N8K4(cg, a0.x, a0.y, B[0], B[1]);
          SKINNY_MMA_8N8K4(cg, a0.z, a0.w, B[2], B[3]);
          dequant8_tm(q4.y, scg, bw);
          SKINNY_MMA_8N8K4(cg, a1.x, a1.y, B[0], B[1]);
          SKINNY_MMA_8N8K4(cg, a1.z, a1.w, B[2], B[3]);
          dequant8_tm(q4.z, scu, bw);
          SKINNY_MMA_8N8K4(cu, a0.x, a0.y, B[0], B[1]);
          SKINNY_MMA_8N8K4(cu, a0.z, a0.w, B[2], B[3]);
          dequant8_tm(q4.w, scu, bw);
          SKINNY_MMA_8N8K4(cu, a1.x, a1.y, B[0], B[1]);
          SKINNY_MMA_8N8K4(cu, a1.z, a1.w, B[2], B[3]);
        };
        step16(q0, static_cast<uint8_t>(s4 & 0xffu),
               static_cast<uint8_t>((s4 >> 8) & 0xffu), 2 * it);
        step16(q1, static_cast<uint8_t>((s4 >> 16) & 0xffu),
               static_cast<uint8_t>((s4 >> 24) & 0xffu), 2 * it + 1);
      }
      const int swz = (lane & 1) << 2;
      const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
      const int c0_swz = col0 ^ swz, c4_swz = (col0 + 4) ^ swz;
#pragma unroll 1
      for (int p = 0; p < rows; p += 4) {
        if (p > 0) __syncthreads();
        if ((lane >= 16) == (p >= 4)) {
          const int r0 = lane & 1, r2 = r0 + 2;
          *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c0_swz]) =
              make_float2(cg[0], cg[1]);
          *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c4_swz]) =
              make_float2(cg[4], cg[5]);
          *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c0_swz]) =
              make_float2(cg[2], cg[3]);
          *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c4_swz]) =
              make_float2(cg[6], cg[7]);
          *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c0_swz]) =
              make_float2(cu[0], cu[1]);
          *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c4_swz]) =
              make_float2(cu[4], cu[5]);
          *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c0_swz]) =
              make_float2(cu[2], cu[3]);
          *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c4_swz]) =
              make_float2(cu[6], cu[7]);
        }
        __syncthreads();
        if (tid < 128) {
          const int row = p + warp;
          const int out_slot = __shfl_sync(0xffffffffu, s_lane, row);
          if (row < rows) {
            const int idx_g = warp * 32 + (lane ^ ((warp & 1) << 2));
            float vg = 0.f, vu = 0.f;
            for (int w = 0; w < 8; ++w) {
              vg += cs[w][idx_g];
              vu += cs[w][128 + idx_g];
            }
            float gf = __half2float(__float2half_rn(vg));
            float uf = __half2float(__float2half_rn(vu));
            apply_swiglu_limit(gf, uf, swiglu_limit);
            inter_slots[(size_t)out_slot * N_half + (size_t)blockIdx.x * 32 +
                        lane] =
                __float2half_rn(__fdividef(gf, 1.0f + __expf(-gf)) * uf);
          }
        }
      }
    }
  } else if constexpr (FAST_K2048_FP8) {
    // Specialized K=2048, N_half=128, SPLITK=8, topk=8 block-128 FP8 path:
    // uses 8 KB W13K2048Vec4Smem, ping-pong uint4 loads (half the live weight
    // regs -> STACK: 0), and 16-row weight reuse for C=2..8 hot experts.
    auto& cs = smem_storage.cs;
    const int grp = blockIdx.y;
    const int beg = __ldg(goff + grp);
    const int cnt = __ldg(goff + grp + 1) - beg;
    if (cnt <= 0) return;
    const int e = __ldg(gids + grp);

    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
    const uint4* cb_g = reinterpret_cast<const uint4*>(qcodes) +
                        (((size_t)e * 8 + blockIdx.x) * 128 + warp * 16) * 32 +
                        lane;
    const uint4* cb_u =
        reinterpret_cast<const uint4*>(qcodes) +
        (((size_t)e * 8 + blockIdx.x + 4) * 128 + warp * 16) * 32 + lane;
    const half* scales_fp8 = reinterpret_cast<const half*>(qscales);
    const half sg0_h = __ldg(scales_fp8 + (size_t)e * 32 + warp * 2);
    const half sg1_h = __ldg(scales_fp8 + (size_t)e * 32 + warp * 2 + 1);
    const half su0_h = __ldg(scales_fp8 + (size_t)e * 32 + 16 + warp * 2);
    const half su1_h = __ldg(scales_fp8 + (size_t)e * 32 + 16 + warp * 2 + 1);

    const int swz = (lane & 1) << 2;
    const int col0 = qp * 8 + (((lane >> 1) & 1) << 1);
    const int c0_swz = col0 ^ swz;
    const int c4_swz = (col0 + 4) ^ swz;

    if (!MULTI_ROW_SPEC || __builtin_expect(cnt <= 8, 1)) {
      int tok_r;
      {
        const int s_init = (lane < cnt) ? __ldg(perm + beg + lane) : 0;
        const int slot0 = __shfl_sync(0xffffffffu, s_init, 0);
        const int slot_r = __shfl_sync(0xffffffffu, s_init, r);
        tok_r = ((r < cnt) ? slot_r : slot0) >> 3;
      }
      const uint4* xr4 =
          reinterpret_cast<const uint4*>(x + (size_t)tok_r * 2048 + warp * 256);

      float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float cu[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

      // Ping-pong prefetch: only 8 weight regs (qg + qu) live at once ->
      // STACK:0
      uint4 qg = __ldcs(cb_g);
      uint4 qu = __ldcs(cb_u);

      // First K=128 block (g=0..7): accumulate unscaled, apply FP32 scale once.
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const uint4 a0 = __ldg(xr4 + step * 2 + 0);
        const uint4 a1 = __ldg(xr4 + step * 2 + 1);
        half2 bw[4];
        const unsigned* B = reinterpret_cast<const unsigned*>(bw);
        fp8x8_to_half2x4(make_uint2(qg.x, qg.y), bw);
        SKINNY_MMA_8N8K4(cg, a0.x, a0.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cg, a0.z, a0.w, B[2], B[3]);
        fp8x8_to_half2x4(make_uint2(qg.z, qg.w), bw);
        SKINNY_MMA_8N8K4(cg, a1.x, a1.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cg, a1.z, a1.w, B[2], B[3]);
        qg = __ldcs(cb_g + (size_t)(step + 1) * 32);

        fp8x8_to_half2x4(make_uint2(qu.x, qu.y), bw);
        SKINNY_MMA_8N8K4(cu, a0.x, a0.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cu, a0.z, a0.w, B[2], B[3]);
        fp8x8_to_half2x4(make_uint2(qu.z, qu.w), bw);
        SKINNY_MMA_8N8K4(cu, a1.x, a1.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cu, a1.z, a1.w, B[2], B[3]);
        qu = __ldcs(cb_u + (size_t)(step + 1) * 32);
      }
      const float sc_g0 = __half2float(sg0_h);
      const float sc_u0 = __half2float(su0_h);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        cg[i] *= sc_g0;
        cu[i] *= sc_u0;
      }

      // Second K=128 block (g=8..15): fold FP16 scale into dequant (0 extra
      // acc).
      const half2 scg1 = __halves2half2(sg1_h, sg1_h);
      const half2 scu1 = __halves2half2(su1_h, su1_h);
#pragma unroll
      for (int step = 8; step < 16; ++step) {
        const uint4 a0 = __ldg(xr4 + step * 2 + 0);
        const uint4 a1 = __ldg(xr4 + step * 2 + 1);
        half2 bw[4];
        const unsigned* B = reinterpret_cast<const unsigned*>(bw);
        fp8x8_to_half2x4_scaled(make_uint2(qg.x, qg.y), scg1, bw);
        SKINNY_MMA_8N8K4(cg, a0.x, a0.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cg, a0.z, a0.w, B[2], B[3]);
        fp8x8_to_half2x4_scaled(make_uint2(qg.z, qg.w), scg1, bw);
        SKINNY_MMA_8N8K4(cg, a1.x, a1.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cg, a1.z, a1.w, B[2], B[3]);
        if (step + 1 < 16) {
          qg = __ldcs(cb_g + (size_t)(step + 1) * 32);
        }

        fp8x8_to_half2x4_scaled(make_uint2(qu.x, qu.y), scu1, bw);
        SKINNY_MMA_8N8K4(cu, a0.x, a0.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cu, a0.z, a0.w, B[2], B[3]);
        fp8x8_to_half2x4_scaled(make_uint2(qu.z, qu.w), scu1, bw);
        SKINNY_MMA_8N8K4(cu, a1.x, a1.y, B[0], B[1]);
        SKINNY_MMA_8N8K4(cu, a1.z, a1.w, B[2], B[3]);
        if (step + 1 < 16) {
          qu = __ldcs(cb_u + (size_t)(step + 1) * 32);
        }
      }

      if (lane < 16) {
        const int r0 = lane & 1, r2 = r0 + 2;
        *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c0_swz]) =
            make_float2(cg[0], cg[1]);
        *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c4_swz]) =
            make_float2(cg[4], cg[5]);
        *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c0_swz]) =
            make_float2(cg[2], cg[3]);
        *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c4_swz]) =
            make_float2(cg[6], cg[7]);
        *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c0_swz]) =
            make_float2(cu[0], cu[1]);
        *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c4_swz]) =
            make_float2(cu[4], cu[5]);
        *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c0_swz]) =
            make_float2(cu[2], cu[3]);
        *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c4_swz]) =
            make_float2(cu[6], cu[7]);
      }
      __syncthreads();
      const int beg_e = ld_nc_s32_nocse(goff + blockIdx.y);
      const int cnt_e = ld_nc_s32_nocse(goff + blockIdx.y + 1) - beg_e;
      if (tid < 128) {
        const int row = warp;
        if (row < cnt_e) {
          const int out_slot = __ldg(perm + beg_e + row);
          const int idx_g = row * 32 + (lane ^ ((row & 1) << 2));
          float vg = 0.f, vu = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            vg += cs[w][idx_g];
            vu += cs[w][128 + idx_g];
          }
          float gf = __half2float(__float2half_rn(vg));
          float uf = __half2float(__float2half_rn(vu));
          apply_swiglu_limit(gf, uf, swiglu_limit);
          inter_slots[(size_t)out_slot * N_half + (size_t)blockIdx.x * 32 +
                      lane] =
              __float2half_rn(__fdividef(gf, 1.0f + __expf(-gf)) * uf);
        }
      }
      if (cnt_e > 4) {
        __syncthreads();
        if (lane >= 16) {
          const int r0 = lane & 1, r2 = r0 + 2;
          *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c0_swz]) =
              make_float2(cg[0], cg[1]);
          *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c4_swz]) =
              make_float2(cg[4], cg[5]);
          *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c0_swz]) =
              make_float2(cg[2], cg[3]);
          *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c4_swz]) =
              make_float2(cg[6], cg[7]);
          *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c0_swz]) =
              make_float2(cu[0], cu[1]);
          *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c4_swz]) =
              make_float2(cu[4], cu[5]);
          *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c0_swz]) =
              make_float2(cu[2], cu[3]);
          *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c4_swz]) =
              make_float2(cu[6], cu[7]);
        }
        __syncthreads();
        if (tid < 128) {
          const int row = 4 + warp;
          if (row < cnt_e) {
            const int out_slot = __ldg(perm + beg_e + row);
            const int idx_g = warp * 32 + (lane ^ ((warp & 1) << 2));
            float vg = 0.f, vu = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
              vg += cs[w][idx_g];
              vu += cs[w][128 + idx_g];
            }
            float gf = __half2float(__float2half_rn(vg));
            float uf = __half2float(__float2half_rn(vu));
            apply_swiglu_limit(gf, uf, swiglu_limit);
            inter_slots[(size_t)out_slot * N_half + (size_t)blockIdx.x * 32 +
                        lane] =
                __float2half_rn(__fdividef(gf, 1.0f + __expf(-gf)) * uf);
          }
        }
      }
      return;
    }

    if constexpr (MULTI_ROW_SPEC) {
      // Multi-row path (cnt > 8, topk == 8): 16 rows per weight read with
      // single-buffer weight loads (4 weight regs live -> STACK: 0).
      const half2 scg0 = __halves2half2(sg0_h, sg0_h);
      const half2 scu0 = __halves2half2(su0_h, su0_h);
      const half2 scg1 = __halves2half2(sg1_h, sg1_h);
      const half2 scu1 = __halves2half2(su1_h, su1_h);
      const bool cache_w = (cnt > 16);
#pragma unroll 1
      for (int base = 0; base < cnt; base += 16) {
        if (base > 0) __syncthreads();
        const int rem = cnt - base;
        const int rows0 = min(8, rem);
        const int rows1 = (rem > 8) ? min(8, rem - 8) : 0;
        const int s_lo = (lane < rows0) ? __ldg(perm + beg + base + lane) : 0;
        const int slot0_lo = __shfl_sync(0xffffffffu, s_lo, 0);
        const int slot_r_lo = __shfl_sync(0xffffffffu, s_lo, r);
        const int tok0 = ((r < rows0) ? slot_r_lo : slot0_lo) >> 3;
        const uint4* xr0 = reinterpret_cast<const uint4*>(
            x + (size_t)tok0 * 2048 + warp * 256);

        float cg0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float cu0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float cg1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float cu1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        int s_hi = 0;
        const uint4* xr1 = xr0;
        if (rows1 > 0) {
          s_hi = (lane < rows1) ? __ldg(perm + beg + base + 8 + lane) : 0;
          const int slot0_hi = __shfl_sync(0xffffffffu, s_hi, 0);
          const int slot_r_hi = __shfl_sync(0xffffffffu, s_hi, r);
          const int tok1 = ((r < rows1) ? slot_r_hi : slot0_hi) >> 3;
          xr1 = reinterpret_cast<const uint4*>(x + (size_t)tok1 * 2048 +
                                               warp * 256);
        }

#pragma unroll 1
        for (int step = 0; step < 16; ++step) {
          const half2 scg = (step < 8) ? scg0 : scg1;
          const half2 scu = (step < 8) ? scu0 : scu1;
          const uint4 qg = cache_w ? __ldg(cb_g + (size_t)step * 32)
                                   : __ldcs(cb_g + (size_t)step * 32);
          half2 bw[4];
          const unsigned* B = reinterpret_cast<const unsigned*>(bw);
          {
            const uint4 a0 = __ldg(xr0 + step * 2 + 0);
            fp8x8_to_half2x4_scaled(make_uint2(qg.x, qg.y), scg, bw);
            SKINNY_MMA_8N8K4(cg0, a0.x, a0.y, B[0], B[1]);
            SKINNY_MMA_8N8K4(cg0, a0.z, a0.w, B[2], B[3]);
            if (rows1 > 0) {
              const uint4 b0 = __ldg(xr1 + step * 2 + 0);
              SKINNY_MMA_8N8K4(cg1, b0.x, b0.y, B[0], B[1]);
              SKINNY_MMA_8N8K4(cg1, b0.z, b0.w, B[2], B[3]);
            }
          }
          {
            const uint4 a1 = __ldg(xr0 + step * 2 + 1);
            fp8x8_to_half2x4_scaled(make_uint2(qg.z, qg.w), scg, bw);
            SKINNY_MMA_8N8K4(cg0, a1.x, a1.y, B[0], B[1]);
            SKINNY_MMA_8N8K4(cg0, a1.z, a1.w, B[2], B[3]);
            if (rows1 > 0) {
              const uint4 b1 = __ldg(xr1 + step * 2 + 1);
              SKINNY_MMA_8N8K4(cg1, b1.x, b1.y, B[0], B[1]);
              SKINNY_MMA_8N8K4(cg1, b1.z, b1.w, B[2], B[3]);
            }
          }
          const uint4 qu = cache_w ? __ldg(cb_u + (size_t)step * 32)
                                   : __ldcs(cb_u + (size_t)step * 32);
          {
            const uint4 a0 = __ldg(xr0 + step * 2 + 0);
            fp8x8_to_half2x4_scaled(make_uint2(qu.x, qu.y), scu, bw);
            SKINNY_MMA_8N8K4(cu0, a0.x, a0.y, B[0], B[1]);
            SKINNY_MMA_8N8K4(cu0, a0.z, a0.w, B[2], B[3]);
            if (rows1 > 0) {
              const uint4 b0 = __ldg(xr1 + step * 2 + 0);
              SKINNY_MMA_8N8K4(cu1, b0.x, b0.y, B[0], B[1]);
              SKINNY_MMA_8N8K4(cu1, b0.z, b0.w, B[2], B[3]);
            }
          }
          {
            const uint4 a1 = __ldg(xr0 + step * 2 + 1);
            fp8x8_to_half2x4_scaled(make_uint2(qu.z, qu.w), scu, bw);
            SKINNY_MMA_8N8K4(cu0, a1.x, a1.y, B[0], B[1]);
            SKINNY_MMA_8N8K4(cu0, a1.z, a1.w, B[2], B[3]);
            if (rows1 > 0) {
              const uint4 b1 = __ldg(xr1 + step * 2 + 1);
              SKINNY_MMA_8N8K4(cu1, b1.x, b1.y, B[0], B[1]);
              SKINNY_MMA_8N8K4(cu1, b1.z, b1.w, B[2], B[3]);
            }
          }
        }

        auto flush_block = [&](const float (&cg)[8], const float (&cu)[8],
                               int blk_rows, int s_vec) {
#pragma unroll 1
          for (int p = 0; p < blk_rows; p += 4) {
            __syncthreads();
            if ((lane >= 16) == (p >= 4)) {
              const int r0 = lane & 1, r2 = r0 + 2;
              *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c0_swz]) =
                  make_float2(cg[0], cg[1]);
              *reinterpret_cast<float2*>(&cs[warp][r0 * 32 + c4_swz]) =
                  make_float2(cg[4], cg[5]);
              *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c0_swz]) =
                  make_float2(cg[2], cg[3]);
              *reinterpret_cast<float2*>(&cs[warp][r2 * 32 + c4_swz]) =
                  make_float2(cg[6], cg[7]);
              *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c0_swz]) =
                  make_float2(cu[0], cu[1]);
              *reinterpret_cast<float2*>(&cs[warp][128 + r0 * 32 + c4_swz]) =
                  make_float2(cu[4], cu[5]);
              *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c0_swz]) =
                  make_float2(cu[2], cu[3]);
              *reinterpret_cast<float2*>(&cs[warp][128 + r2 * 32 + c4_swz]) =
                  make_float2(cu[6], cu[7]);
            }
            __syncthreads();
            if (tid < 128) {
              const int row = p + warp;
              const int out_slot = __shfl_sync(0xffffffffu, s_vec, row);
              if (row < blk_rows) {
                const int idx_g = warp * 32 + (lane ^ ((warp & 1) << 2));
                float vg = 0.f, vu = 0.f;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                  vg += cs[w][idx_g];
                  vu += cs[w][128 + idx_g];
                }
                float gf = __half2float(__float2half_rn(vg));
                float uf = __half2float(__float2half_rn(vu));
                apply_swiglu_limit(gf, uf, swiglu_limit);
                inter_slots[(size_t)out_slot * N_half +
                            (size_t)blockIdx.x * 32 + lane] =
                    __float2half_rn(__fdividef(gf, 1.0f + __expf(-gf)) * uf);
              }
            }
          }
        };
        flush_block(cg0, cu0, rows0, s_lo);
        if (rows1 > 0) flush_block(cg1, cu1, rows1, s_hi);
      }
    }
  } else {
    auto& xrows = smem_storage.xrows;
    auto& slots = smem_storage.slots;
    auto& cs = smem_storage.cs;
    auto& cs_u = smem_storage.cs_u;

    const int grp = blockIdx.y;
    const int beg = __ldg(goff + grp);
    const int cnt = __ldg(goff + grp + 1) - beg;
    if (cnt <= 0) return;
    const int e = __ldg(gids + grp);

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int tile = blockIdx.x;
    const int half_tiles = K2048_SPEC ? 4 : (N_half >> 5);
    const int total_tiles = half_tiles * 2;
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int G = K2048_SPEC ? 128 : (K >> 4);
    const int Gq = G / SPLITK;
    const int g0 = warp * Gq;
    const uint2* cb_g = reinterpret_cast<const uint2*>(qcodes) +
                        ((size_t)e * total_tiles + tile) * G * 32 + lane;
    const uint2* cb_u = reinterpret_cast<const uint2*>(qcodes) +
                        ((size_t)e * total_tiles + tile + half_tiles) * G * 32 +
                        lane;
    const uint4* cb_g_fp8 = reinterpret_cast<const uint4*>(qcodes) +
                            ((size_t)e * total_tiles + tile) * G * 32 + lane;
    const uint4* cb_u_fp8 =
        reinterpret_cast<const uint4*>(qcodes) +
        ((size_t)e * total_tiles + tile + half_tiles) * G * 32 + lane;
    const int SG = (SCALE_MODE == SCALE_MXFP4_E8M0_32) ? (G >> 1) : G;
    const uint8_t* sb_g =
        qscales + ((size_t)e * total_tiles + tile) * SG * 32 + lane;
    const uint8_t* sb_u =
        qscales + ((size_t)e * total_tiles + tile + half_tiles) * SG * 32 +
        lane;
    const half* scales_fp8 = reinterpret_cast<const half*>(qscales);
    const int total_n_blocks = (N_half * 2) >> 7;
    const int k_blocks = K >> 7;
    const int nb_g = tile >> 2;
    const int nb_u = (tile + half_tiles) >> 2;
    const float gsc_val =
        (SCALE_MODE == SCALE_FP8_BLOCK_128) ? 1.f : __ldg(gscales + e);
    const bool fold256 = (SCALE_MODE == SCALE_NVFP4_FP8_16 ||
                          SCALE_MODE == SCALE_NVFP4_FP8_16_VEC4) &&
                         (fabsf(gsc_val) <= 0.015f);
    const half2 gm2 =
        (SCALE_MODE == SCALE_FP8_BLOCK_128)
            ? __float2half2_rn(1.f)
            : __float2half2_rn(gsc_val * (fold256 ? 4194304.f : 16384.f));

    for (int base = 0; base < cnt; base += MMAX) {
      const int rows = min(MMAX, cnt - base);
      if (base > 0) __syncthreads();
      if (threadIdx.x < MMAX) {
        const int m = threadIdx.x;
        const int slot = m < rows ? __ldg(perm + beg + base + m) : 0;
        slots[m] = slot;
        xrows[m] = x + (size_t)(slot / topk) * K;
      }
      __syncthreads();

      float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float cu[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const half* xr = r < rows ? xrows[r] : nullptr;
      if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
        // Hoist K=128 block scale out of the K=16 inner loop: decode unscaled
        // E4M3*2^-8 into FP16 (zero __hmul2 inside MMA loop!) and apply the
        // FP32 block scale once per 128 K-elements (8x fewer scale multiplies
        // and higher precision).
        const int kb_begin = g0 >> 3;
        const int kb_end = (g0 + Gq) >> 3;
        if (((g0 & 7) == 0) && ((Gq & 7) == 0) && kb_begin < kb_end) {
          for (int kb = kb_begin; kb < kb_end; ++kb) {
            const float sc_g = __half2float(
                __ldg(scales_fp8 +
                      ((size_t)e * total_n_blocks + nb_g) * k_blocks + kb));
            const float sc_u = __half2float(
                __ldg(scales_fp8 +
                      ((size_t)e * total_n_blocks + nb_u) * k_blocks + kb));
            float blk_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float blk_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int gb = kb << 3;
            for (int step = 0; step < 8; ++step) {
              const int g = gb + step;
              uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
              if (xr) {
                a01 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16));
                a23 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16 + 8));
              }
              const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
              const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
              half2 bw[8];
              const uint4 qg = (K2048_SPEC && cnt > 8)
                                   ? __ldg(cb_g_fp8 + (size_t)g * 32)
                                   : __ldcs(cb_g_fp8 + (size_t)g * 32);
              fp8x8_to_half2x4(make_uint2(qg.x, qg.y), bw + 0);
              fp8x8_to_half2x4(make_uint2(qg.z, qg.w), bw + 4);
              const unsigned* Bg = reinterpret_cast<const unsigned*>(bw);
              SKINNY_MMA_8N8K4(blk_g, A0[0], A0[1], Bg[0], Bg[1]);
              SKINNY_MMA_8N8K4(blk_g, A0[2], A0[3], Bg[2], Bg[3]);
              SKINNY_MMA_8N8K4(blk_g, A1[0], A1[1], Bg[4], Bg[5]);
              SKINNY_MMA_8N8K4(blk_g, A1[2], A1[3], Bg[6], Bg[7]);

              const uint4 qu = (K2048_SPEC && cnt > 8)
                                   ? __ldg(cb_u_fp8 + (size_t)g * 32)
                                   : __ldcs(cb_u_fp8 + (size_t)g * 32);
              fp8x8_to_half2x4(make_uint2(qu.x, qu.y), bw + 0);
              fp8x8_to_half2x4(make_uint2(qu.z, qu.w), bw + 4);
              const unsigned* Bu = reinterpret_cast<const unsigned*>(bw);
              SKINNY_MMA_8N8K4(blk_u, A0[0], A0[1], Bu[0], Bu[1]);
              SKINNY_MMA_8N8K4(blk_u, A0[2], A0[3], Bu[2], Bu[3]);
              SKINNY_MMA_8N8K4(blk_u, A1[0], A1[1], Bu[4], Bu[5]);
              SKINNY_MMA_8N8K4(blk_u, A1[2], A1[3], Bu[6], Bu[7]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              cg[i] = fmaf(blk_g[i], sc_g, cg[i]);
              cu[i] = fmaf(blk_u[i], sc_u, cu[i]);
            }
          }
        } else {
          int loaded_kb = -1;
          half2 fp8_scg = __float2half2_rn(0.f);
          half2 fp8_scu = __float2half2_rn(0.f);
          for (int g = g0; g < g0 + Gq; g++) {
            uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
            if (xr) {
              a01 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16));
              a23 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16 + 8));
            }
            const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
            const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
            const int kb = g >> 3;
            if (kb != loaded_kb) {
              const half sg_h =
                  __ldg(scales_fp8 +
                        ((size_t)e * total_n_blocks + nb_g) * k_blocks + kb);
              const half su_h =
                  __ldg(scales_fp8 +
                        ((size_t)e * total_n_blocks + nb_u) * k_blocks + kb);
              fp8_scg = __halves2half2(sg_h, sg_h);
              fp8_scu = __halves2half2(su_h, su_h);
              loaded_kb = kb;
            }
            half2 bg[8], bu[8];
            const uint4 qg = __ldcs(cb_g_fp8 + (size_t)g * 32);
            fp8x8_to_half2x4_scaled(make_uint2(qg.x, qg.y), fp8_scg, bg + 0);
            fp8x8_to_half2x4_scaled(make_uint2(qg.z, qg.w), fp8_scg, bg + 4);
            const unsigned* Bg = reinterpret_cast<const unsigned*>(bg);
            SKINNY_MMA_8N8K4(cg, A0[0], A0[1], Bg[0], Bg[1]);
            SKINNY_MMA_8N8K4(cg, A0[2], A0[3], Bg[2], Bg[3]);
            SKINNY_MMA_8N8K4(cg, A1[0], A1[1], Bg[4], Bg[5]);
            SKINNY_MMA_8N8K4(cg, A1[2], A1[3], Bg[6], Bg[7]);
            const uint4 qu = __ldcs(cb_u_fp8 + (size_t)g * 32);
            fp8x8_to_half2x4_scaled(make_uint2(qu.x, qu.y), fp8_scu, bu + 0);
            fp8x8_to_half2x4_scaled(make_uint2(qu.z, qu.w), fp8_scu, bu + 4);
            const unsigned* Bu = reinterpret_cast<const unsigned*>(bu);
            SKINNY_MMA_8N8K4(cu, A0[0], A0[1], Bu[0], Bu[1]);
            SKINNY_MMA_8N8K4(cu, A0[2], A0[3], Bu[2], Bu[3]);
            SKINNY_MMA_8N8K4(cu, A1[0], A1[1], Bu[4], Bu[5]);
            SKINNY_MMA_8N8K4(cu, A1[2], A1[3], Bu[6], Bu[7]);
          }
        }
      } else if constexpr (SCALE_MODE == SCALE_NVFP4_FP8_16_VEC4) {
        // Interleaved {gate, up} uint4 (16B/lane) + 4B uint32_t scales
        // {sg0, su0, sg1, su1} (128B/warp = 1 full L2 cache line):
        // 1 single contiguous HBM2 stream per warp, 2x fewer code LDGs, 4x
        // fewer scale LDGs, streaming __ldcs on scales to keep x in L1, hoisted
        // fold256, 100% bit-identical to SCALE_NVFP4_FP8_16.
        const uint4* cb_v4 = reinterpret_cast<const uint4*>(qcodes) +
                             ((size_t)e * half_tiles + tile) * G * 32 + lane;
        const uint32_t* sb_v4 =
            reinterpret_cast<const uint32_t*>(qscales) +
            ((size_t)e * half_tiles + tile) * (G >> 1) * 32 + lane;
        auto run_vec4 = [&](auto fold_tag) {
          constexpr bool FOLD = decltype(fold_tag)::value;
          auto do_k16 = [&](const uint4& q4, uint8_t sg, uint8_t su, int g) {
            const half2 scg = __hmul2(
                FOLD ? fp8e4m3_to_half2_raw(sg) : fp8e4m3_to_half2(sg), gm2);
            const half2 scu = __hmul2(
                FOLD ? fp8e4m3_to_half2_raw(su) : fp8e4m3_to_half2(su), gm2);
            uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
            if (xr) {
              a01 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16));
              a23 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16 + 8));
            }
            half2 bw[8];
            dequant8_tm(q4.x, scg, bw + 0);
            dequant8_tm(q4.y, scg, bw + 4);
            const unsigned* Bg = reinterpret_cast<const unsigned*>(bw);
            SKINNY_MMA_8N8K4(cg, a01.x, a01.y, Bg[0], Bg[1]);
            SKINNY_MMA_8N8K4(cg, a01.z, a01.w, Bg[2], Bg[3]);
            SKINNY_MMA_8N8K4(cg, a23.x, a23.y, Bg[4], Bg[5]);
            SKINNY_MMA_8N8K4(cg, a23.z, a23.w, Bg[6], Bg[7]);

            dequant8_tm(q4.z, scu, bw + 0);
            dequant8_tm(q4.w, scu, bw + 4);
            const unsigned* Bu = reinterpret_cast<const unsigned*>(bw);
            SKINNY_MMA_8N8K4(cu, a01.x, a01.y, Bu[0], Bu[1]);
            SKINNY_MMA_8N8K4(cu, a01.z, a01.w, Bu[2], Bu[3]);
            SKINNY_MMA_8N8K4(cu, a23.x, a23.y, Bu[4], Bu[5]);
            SKINNY_MMA_8N8K4(cu, a23.z, a23.w, Bu[6], Bu[7]);
          };
          const int num_pairs = (K2048_SPEC && SPLITK == 8) ? 8 : (Gq >> 1);
          const int gp0 = warp * num_pairs;
          uint4 q_cur = __ldcs(cb_v4 + (size_t)(gp0 << 1) * 32);
          uint32_t s4_cur = __ldcs(sb_v4 + (size_t)gp0 * 32);
#pragma unroll 1
          for (int it = 0; it < num_pairs; ++it) {
            const int gp = gp0 + it;
            const int g = gp << 1;
            const uint4 q_odd = __ldcs(cb_v4 + (size_t)(g + 1) * 32);
            do_k16(q_cur, static_cast<uint8_t>(s4_cur & 0xffu),
                   static_cast<uint8_t>((s4_cur >> 8) & 0xffu), g);
            uint4 q_nxt = make_uint4(0, 0, 0, 0);
            uint32_t s4_nxt = 0u;
            if (it + 1 < num_pairs) {
              q_nxt = __ldcs(cb_v4 + (size_t)(g + 2) * 32);
              s4_nxt = __ldcs(sb_v4 + (size_t)(gp + 1) * 32);
            }
            do_k16(q_odd, static_cast<uint8_t>((s4_cur >> 16) & 0xffu),
                   static_cast<uint8_t>((s4_cur >> 24) & 0xffu), g + 1);
            q_cur = q_nxt;
            s4_cur = s4_nxt;
          }
        };
        if (fold256)
          run_vec4(std::true_type{});
        else
          run_vec4(std::false_type{});
      } else {
        uint2 qg_cur = __ldcs(cb_g + (size_t)g0 * 32);
        uint2 qu_cur = __ldcs(cb_u + (size_t)g0 * 32);
        uint8_t sg_cur = group_scale_byte<SCALE_MODE>(sb_g, g0);
        uint8_t su_cur = group_scale_byte<SCALE_MODE>(sb_u, g0);
        for (int g = g0; g < g0 + Gq; g++) {
          uint2 qg_nxt, qu_nxt;
          uint8_t sg_nxt = 0, su_nxt = 0;
          if (g + 1 < g0 + Gq) {
            qg_nxt = __ldcs(cb_g + (size_t)(g + 1) * 32);
            qu_nxt = __ldcs(cb_u + (size_t)(g + 1) * 32);
            sg_nxt = group_scale_byte<SCALE_MODE>(sb_g, g + 1);
            su_nxt = group_scale_byte<SCALE_MODE>(sb_u, g + 1);
          }
          uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
          if (xr) {
            a01 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16));
            a23 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16 + 8));
          }
          const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
          const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);

          half2 bw[8];
          const half2 dsg = (SCALE_MODE == SCALE_NVFP4_FP8_16 && fold256)
                                ? fp8e4m3_to_half2_raw(sg_cur)
                                : decode_scale<SCALE_MODE>(sg_cur);
          const half2 scg = __hmul2(dsg, gm2);
          dequant8_tm(qg_cur.x, scg, bw + 0);
          dequant8_tm(qg_cur.y, scg, bw + 4);
          const unsigned* Bg = reinterpret_cast<const unsigned*>(bw);
          SKINNY_MMA_8N8K4(cg, A0[0], A0[1], Bg[0], Bg[1]);
          SKINNY_MMA_8N8K4(cg, A0[2], A0[3], Bg[2], Bg[3]);
          SKINNY_MMA_8N8K4(cg, A1[0], A1[1], Bg[4], Bg[5]);
          SKINNY_MMA_8N8K4(cg, A1[2], A1[3], Bg[6], Bg[7]);

          const half2 dsu = (SCALE_MODE == SCALE_NVFP4_FP8_16 && fold256)
                                ? fp8e4m3_to_half2_raw(su_cur)
                                : decode_scale<SCALE_MODE>(su_cur);
          const half2 scu = __hmul2(dsu, gm2);
          dequant8_tm(qu_cur.x, scu, bw + 0);
          dequant8_tm(qu_cur.y, scu, bw + 4);
          const unsigned* Bu = reinterpret_cast<const unsigned*>(bw);
          SKINNY_MMA_8N8K4(cu, A0[0], A0[1], Bu[0], Bu[1]);
          SKINNY_MMA_8N8K4(cu, A0[2], A0[3], Bu[2], Bu[3]);
          SKINNY_MMA_8N8K4(cu, A1[0], A1[1], Bu[4], Bu[5]);
          SKINNY_MMA_8N8K4(cu, A1[2], A1[3], Bu[6], Bu[7]);
          if (g + 1 < g0 + Gq) {
            qg_cur = qg_nxt;
            qu_cur = qu_nxt;
            sg_cur = sg_nxt;
            su_cur = su_nxt;
          }
        }
      }

      if constexpr (DUAL_CS) {
        // Single-sync epilogue for SPLITK <= 8 (16 KB SMEM -> still 4
        // CTAs/SM!).
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
          const int idx = row * 32 + qp * 8 + col;
          cs[warp][idx] = cg[i];
          cs_u[warp][idx] = cu[i];
        }
        __syncthreads();
        constexpr int PASS_ITERS = (256 + 32 * SPLITK - 1) / (32 * SPLITK);
#pragma unroll
        for (int it = 0; it < PASS_ITERS; ++it) {
          const int tid = threadIdx.x + it * (32 * SPLITK);
          if (tid < 256) {
            const int row = tid >> 5, col = tid & 31;
            if (row < rows) {
              float vg = 0.f, vu = 0.f;
#pragma unroll
              for (int w = 0; w < SPLITK; w++) {
                vg += cs[w][tid];
                vu += cs_u[w][tid];
              }
              float gf = __half2float(__float2half_rn(vg));
              float uf = __half2float(__float2half_rn(vu));
              apply_swiglu_limit(gf, uf, swiglu_limit);
              const float act = __fdividef(gf, 1.0f + __expf(-gf)) * uf;
              inter_slots[(size_t)slots[row] * N_half + (size_t)tile * 32 +
                          col] = __float2half_rn(act);
            }
          }
        }
      } else {
        // Reuse single cs[SPLITK][256] buffer for SPLITK > 8.
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
          cs[warp][row * 32 + qp * 8 + col] = cg[i];
        }
        __syncthreads();
        constexpr int PASS_ITERS = (256 + 32 * SPLITK - 1) / (32 * SPLITK);
        float gate_val[PASS_ITERS];
#pragma unroll
        for (int it = 0; it < PASS_ITERS; ++it) {
          const int tid = threadIdx.x + it * (32 * SPLITK);
          float vg = 0.f;
          if (tid < 256 && (tid >> 5) < rows) {
#pragma unroll
            for (int w = 0; w < SPLITK; w++) vg += cs[w][tid];
          }
          gate_val[it] = vg;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
          cs[warp][row * 32 + qp * 8 + col] = cu[i];
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < PASS_ITERS; ++it) {
          const int tid = threadIdx.x + it * (32 * SPLITK);
          if (tid < 256) {
            const int row = tid >> 5, col = tid & 31;
            if (row < rows) {
              float vu = 0.f;
#pragma unroll
              for (int w = 0; w < SPLITK; w++) vu += cs[w][tid];
              float gf = __half2float(__float2half_rn(gate_val[it]));
              float uf = __half2float(__float2half_rn(vu));
              apply_swiglu_limit(gf, uf, swiglu_limit);
              const float act = __fdividef(gf, 1.0f + __expf(-gf)) * uf;
              inter_slots[(size_t)slots[row] * N_half + (size_t)tile * 32 +
                          col] = __float2half_rn(act);
            }
          }
        }
      }
    }
  }
}

__device__ __forceinline__ void skinny_mma_k16_nvfp4(float c[8], unsigned qx,
                                                     unsigned qy, half2 sc2,
                                                     const half* xr, int g) {
  half2 bq[4];
  {
    dequant8_tm(qx, sc2, bq);
    const unsigned* B = reinterpret_cast<const unsigned*>(bq);
    uint4 a01 = make_uint4(0, 0, 0, 0);
    if (xr) a01 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16));
    SKINNY_MMA_8N8K4(c, a01.x, a01.y, B[0], B[1]);
    SKINNY_MMA_8N8K4(c, a01.z, a01.w, B[2], B[3]);
  }
  {
    dequant8_tm(qy, sc2, bq);
    const unsigned* B = reinterpret_cast<const unsigned*>(bq);
    uint4 a23 = make_uint4(0, 0, 0, 0);
    if (xr) a23 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16 + 8));
    SKINNY_MMA_8N8K4(c, a23.x, a23.y, B[0], B[1]);
    SKINNY_MMA_8N8K4(c, a23.z, a23.w, B[2], B[3]);
  }
}

// 3-in-1 fused W2 + shared_down_gated + weighted_reduce for Qwen4-35B TP4
// decode (K=128, N=2048, topk=8, 1 <= M <= 64).
// Grid = <<<64, 1024>>> (32 warps/CTA):
//   - Warps 0..kW2Warps-1: grouped NVFP4 W2 directly into smem
//     `values[MaxM*8][32]` (ZERO y2 HBM write/read!).
//   - Remaining 2 or 4 warps: `shared_down_gated` in parallel via `bar.sync 1`,
//     writing `s_shared[MaxM][32]`.
//   - Single `__syncthreads()` joins both halves; epilogue outputs
//     `half(weighted_routed) + shared_h` directly into `out[M, 2048]`.
template <int MaxM, int SCALE_MODE = SCALE_NVFP4_FP8_16,
          bool DirectHcxPush = false>
__global__ void __launch_bounds__(1024, 1)
    skinny_nvfp4_moe_qpn_w2_reduce_shared(
        const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
        const float* __restrict__ gscales, const half* __restrict__ inter,
        const float* __restrict__ topk_weights, const int* __restrict__ perm,
        const int* __restrict__ gids, const int* __restrict__ goff,
        const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
        const half* __restrict__ shared_down_w,
        const half* __restrict__ shared_gate_w, half* __restrict__ out,
        int tokens, uint4* __restrict__ hcx_ar_p1 = nullptr,
        uint4* __restrict__ hcx_ar_p2 = nullptr,
        uint4* __restrict__ hcx_ar_p3 = nullptr,
        const unsigned* __restrict__ hcx_seq = nullptr, int hcx_rank = 0) {
  constexpr int kHidden = 2048;
  constexpr int kInter = 128;
  constexpr int kTopK = 8;
  constexpr int kNTiles = kHidden / 32;  // 64
  constexpr bool kFast2WarpShared =
      (MaxM == 8 && (SCALE_MODE == SCALE_NVFP4_FP8_16_VEC4 ||
                     SCALE_MODE == SCALE_NVFP4_FP8_16));
  constexpr int kW2Warps = kFast2WarpShared ? 30 : 28;
  constexpr int kSG = (SCALE_MODE == SCALE_MXFP4_E8M0_32) ? 4 : 8;

  extern __shared__ __align__(16) unsigned char dyn_smem[];
  auto* values = reinterpret_cast<half(*)[32]>(dyn_smem);
  __shared__ half s_gate[MaxM];
  __shared__ __align__(16) half s_act[kFast2WarpShared ? 1 : MaxM]
                                     [kFast2WarpShared ? 1 : (kInter + 8)];
  __shared__ float s_sh_red[kFast2WarpShared ? 1 : 3][8][32];
  __shared__ __align__(16) half s_shared[MaxM][32];
  __shared__ __align__(16)
      uint16_t s_ar[DirectHcxPush ? 8 : 1][DirectHcxPush ? 32 : 1];
  __shared__ unsigned s_page4;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = qp * 8 + r;
  const int num_slots = tokens * kTopK;

  if constexpr (DirectHcxPush) {
    if (tid == 0) {
      unsigned ep;
      asm volatile("ld.volatile.global.u32 %0, [%1];"
                   : "=r"(ep)
                   : "l"(hcx_seq));
      s_page4 = (ep + 1u) & 3u;
    }
  }

  if (warp < kW2Warps) {
    const half* scales_fp8 = reinterpret_cast<const half*>(qscales);
    for (int grp = warp; grp < num_slots; grp += kW2Warps) {
      const int beg = __ldg(goff + grp);
      const int cnt = __ldg(goff + grp + 1) - beg;
      if (cnt <= 0) break;
      const int e = __ldg(gids + grp);
      const float gscale_f =
          (SCALE_MODE == SCALE_FP8_BLOCK_128) ? 1.f : __ldg(gscales + e);
      const bool fold256 = (SCALE_MODE == SCALE_NVFP4_FP8_16 ||
                            SCALE_MODE == SCALE_NVFP4_FP8_16_VEC4) &&
                           (fabsf(gscale_f) < 0.015f);
      const half2 gm2 =
          (SCALE_MODE == SCALE_FP8_BLOCK_128)
              ? __float2half2_rn(1.f)
              : __float2half2_rn(gscale_f * (fold256 ? 4194304.f : 16384.f));
      float fp8_sc_f = 1.f;
      if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
        fp8_sc_f =
            __half2float(__ldg(scales_fp8 + (size_t)e * 16 + (tile >> 2)));
      }

      for (int base = 0; base < cnt; base += 8) {
        const int rows = min(8, cnt - base);
        const int my_slot = r < rows ? __ldg(perm + beg + base + r) : 0;
        const half* xr =
            r < rows ? (inter + (size_t)my_slot * kInter) : nullptr;

        float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
          const uint4* cb_fp8 = reinterpret_cast<const uint4*>(qcodes) +
                                ((size_t)e * kNTiles + tile) * 8 * 32 + lane;
          uint4 q_next = __ldcs(cb_fp8);
#pragma unroll
          for (int g = 0; g < 8; g++) {
            const uint4 q4 = q_next;
            if (g + 1 < 8) {
              q_next = __ldcs(cb_fp8 + (size_t)(g + 1) * 32);
            }
            half2 bq[8];
            fp8x8_to_half2x4(make_uint2(q4.x, q4.y), bq + 0);
            fp8x8_to_half2x4(make_uint2(q4.z, q4.w), bq + 4);
            const unsigned* B = reinterpret_cast<const unsigned*>(bq);
            uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
            if (xr) {
              a01 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16));
              a23 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16 + 8));
            }
            const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
            const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
            SKINNY_MMA_8N8K4(c, A0[0], A0[1], B[0], B[1]);
            SKINNY_MMA_8N8K4(c, A0[2], A0[3], B[2], B[3]);
            SKINNY_MMA_8N8K4(c, A1[0], A1[1], B[4], B[5]);
            SKINNY_MMA_8N8K4(c, A1[2], A1[3], B[6], B[7]);
          }
        } else if constexpr (SCALE_MODE == SCALE_NVFP4_FP8_16_VEC4) {
          // Double-group uint4 (16B/lane: 4 loads total!) + 4B uint32_t scales
          // (2 loads total = 128B/warp!). Low-reg skinny_mma_k16_nvfp4 ->
          // STACK:0!
          const uint4* cb_v4 = reinterpret_cast<const uint4*>(qcodes) +
                               ((size_t)e * kNTiles + tile) * 4 * 32 + lane;
          const uint32_t* sb_v4 = reinterpret_cast<const uint32_t*>(qscales) +
                                  ((size_t)e * kNTiles + tile) * 2 * 32 + lane;
          const uint32_t s03 = __ldcs(sb_v4);
          const uint32_t s47 = __ldcs(sb_v4 + 32);
          uint4 q_next = __ldcs(cb_v4);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const uint4 q4 = q_next;
            if (p < 3) q_next = __ldcs(cb_v4 + (size_t)(p + 1) * 32);
            const uint32_t sw_pack = (p < 2) ? s03 : s47;
            const int sh_bits = (p & 1) * 16;
            const uint8_t sb0 =
                static_cast<uint8_t>((sw_pack >> sh_bits) & 0xffu);
            const uint8_t sb1 =
                static_cast<uint8_t>((sw_pack >> (sh_bits + 8)) & 0xffu);
            const half2 sc0 = __hmul2(
                fold256 ? fp8e4m3_to_half2_raw(sb0) : fp8e4m3_to_half2(sb0),
                gm2);
            skinny_mma_k16_nvfp4(c, q4.x, q4.y, sc0, xr, p * 2);
            const half2 sc1 = __hmul2(
                fold256 ? fp8e4m3_to_half2_raw(sb1) : fp8e4m3_to_half2(sb1),
                gm2);
            skinny_mma_k16_nvfp4(c, q4.z, q4.w, sc1, xr, p * 2 + 1);
          }
        } else {
          const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                            ((size_t)e * kNTiles + tile) * 8 * 32 + lane;
          const uint8_t* sb =
              qscales + ((size_t)e * kNTiles + tile) * kSG * 32 + lane;
          uint2 q_next = __ldcs(cb);
          uint8_t s_next =
              (SCALE_MODE == SCALE_MXFP4_E8M0_32) ? __ldcs(sb) : __ldcs(sb);
#pragma unroll
          for (int g = 0; g < 8; g++) {
            const uint2 q2 = q_next;
            const uint8_t sb_val = s_next;
            if (g + 1 < 8) {
              q_next = __ldcs(cb + (size_t)(g + 1) * 32);
              s_next = (SCALE_MODE == SCALE_MXFP4_E8M0_32)
                           ? __ldcs(sb + (size_t)((g + 1) >> 1) * 32)
                           : __ldcs(sb + (size_t)(g + 1) * 32);
            }
            const half2 ds = (SCALE_MODE == SCALE_NVFP4_FP8_16 && fold256)
                                 ? fp8e4m3_to_half2_raw(sb_val)
                                 : decode_scale<SCALE_MODE>(sb_val);
            const half2 sc2 = __hmul2(ds, gm2);
            skinny_mma_k16_nvfp4(c, q2.x, q2.y, sc2, xr, g);
          }
        }

        const int row0 = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int row2 = row0 | 2;
        const int sl0 =
            __shfl_sync(0xffffffffu, my_slot, (row0 & 3) | ((row0 & 4) << 2));
        const int sl2 =
            __shfl_sync(0xffffffffu, my_slot, (row2 & 3) | ((row2 & 4) << 2));
        const int cc0 = qp * 8 + (((lane >> 1) & 1) << 1);
        if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
          if (row0 < rows) {
            *reinterpret_cast<half2*>(&values[sl0][cc0]) =
                __floats2half2_rn(c[0] * fp8_sc_f, c[1] * fp8_sc_f);
            *reinterpret_cast<half2*>(&values[sl0][cc0 + 4]) =
                __floats2half2_rn(c[4] * fp8_sc_f, c[5] * fp8_sc_f);
          }
          if (row2 < rows) {
            *reinterpret_cast<half2*>(&values[sl2][cc0]) =
                __floats2half2_rn(c[2] * fp8_sc_f, c[3] * fp8_sc_f);
            *reinterpret_cast<half2*>(&values[sl2][cc0 + 4]) =
                __floats2half2_rn(c[6] * fp8_sc_f, c[7] * fp8_sc_f);
          }
        } else {
          if (row0 < rows) {
            *reinterpret_cast<half2*>(&values[sl0][cc0]) =
                __floats2half2_rn(c[0], c[1]);
            *reinterpret_cast<half2*>(&values[sl0][cc0 + 4]) =
                __floats2half2_rn(c[4], c[5]);
          }
          if (row2 < rows) {
            *reinterpret_cast<half2*>(&values[sl2][cc0]) =
                __floats2half2_rn(c[2], c[3]);
            *reinterpret_cast<half2*>(&values[sl2][cc0 + 4]) =
                __floats2half2_rn(c[6], c[7]);
          }
        }
      }
    }
  } else if constexpr (kFast2WarpShared) {
    // Warps 30..31 (2 warps = 64 threads): shared_down_gated overlapped with
    // 30 W2 warps (frees 2 more warps for W2 + eliminates s_act SMEM!).
    const int sw = warp - kW2Warps;  // 0 or 1
    for (int rr = sw; rr < tokens; rr += 2) {
      const half* xrow = hidden_x + (size_t)rr * kHidden;
      float gsum = 0.0f;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const uint4 gw = __ldg(reinterpret_cast<const uint4*>(
            shared_gate_w + (s * 32 + lane) * 8));
        const uint4 xv =
            __ldg(reinterpret_cast<const uint4*>(xrow + (s * 32 + lane) * 8));
        const half* xh = reinterpret_cast<const half*>(&xv);
        const half* wh = reinterpret_cast<const half*>(&gw);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          gsum = __fmaf_rn(__half2float(xh[j]), __half2float(wh[j]), gsum);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        gsum = __fadd_rn(gsum, __shfl_down_sync(0xffffffffu, gsum, off));
      if (lane == 0) {
        const float rounded = __half2float(__float2half_rn(gsum));
        s_gate[rr] = __float2half_rn(__fdividef(1.0f, 1.0f + __expf(-rounded)));
      }
    }
    const half* arow = r < tokens ? (shared_act + (size_t)r * kInter) : nullptr;
    const half* wrow = shared_down_w + (size_t)(tile * 32 + col) * kInter;
    float sh_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int g_beg = sw * 4;
#pragma unroll
    for (int g = g_beg; g < g_beg + 4; ++g) {
      const uint4 wlo = __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16));
      const uint4 whi =
          __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16 + 8));
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (arow) {
        a = __ldg(reinterpret_cast<const uint4*>(arow + g * 16));
        b = __ldg(reinterpret_cast<const uint4*>(arow + g * 16 + 8));
      }
      SKINNY_MMA_8N8K4(sh_acc, a.x, a.y, wlo.x, wlo.y);
      SKINNY_MMA_8N8K4(sh_acc, a.z, a.w, wlo.z, wlo.w);
      SKINNY_MMA_8N8K4(sh_acc, b.x, b.y, whi.x, whi.y);
      SKINNY_MMA_8N8K4(sh_acc, b.z, b.w, whi.z, whi.w);
    }
    if (sw == 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) s_sh_red[0][i][lane] = sh_acc[i];
    }
    asm volatile("bar.sync 1, 64;" ::: "memory");
    if (sw == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int cc =
            qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        if (rr < tokens) {
          const float sum = __fadd_rn(sh_acc[i], s_sh_red[0][i][lane]);
          s_shared[rr][cc] = __hmul(__float2half_rn(sum), s_gate[rr]);
        }
      }
    }
  } else {
    // Warps 28..31 (4 warps = 128 threads): shared_down_gated overlapped with
    // W2 (zero stack spill!).
    const int sw = warp - kW2Warps;
    const int stid = sw * 32 + lane;
    for (int rr = sw; rr < tokens; rr += 4) {
      const half* xrow = hidden_x + (size_t)rr * kHidden;
      float gsum = 0.0f;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const uint4 gw = __ldg(reinterpret_cast<const uint4*>(
            shared_gate_w + (s * 32 + lane) * 8));
        const uint4 xv =
            __ldg(reinterpret_cast<const uint4*>(xrow + (s * 32 + lane) * 8));
        const half* xh = reinterpret_cast<const half*>(&xv);
        const half* wh = reinterpret_cast<const half*>(&gw);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          gsum = __fmaf_rn(__half2float(xh[j]), __half2float(wh[j]), gsum);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        gsum = __fadd_rn(gsum, __shfl_down_sync(0xffffffffu, gsum, off));
      if (lane == 0) {
        const float rounded = __half2float(__float2half_rn(gsum));
        s_gate[rr] = __float2half_rn(__fdividef(1.0f, 1.0f + __expf(-rounded)));
      }
    }
    for (int idx = stid * 8; idx < tokens * kInter; idx += 128 * 8) {
      const int rr = idx / kInter, kk = idx % kInter;
      *reinterpret_cast<uint4*>(&s_act[rr][kk]) =
          __ldg(reinterpret_cast<const uint4*>(shared_act +
                                               (size_t)rr * kInter + kk));
    }
    const half* wrow = shared_down_w + (size_t)(tile * 32 + col) * kInter;
    uint4 wlo[2], whi[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int g = sw * 2 + s;
      wlo[s] = __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16));
      whi[s] = __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16 + 8));
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");

    for (int first_row = 0; first_row < tokens; first_row += 8) {
      const int gm = min(8, tokens - first_row);
      float sh_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int g = sw * 2 + s;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (r < gm) {
          a = *reinterpret_cast<const uint4*>(&s_act[first_row + r][g * 16]);
          b = *reinterpret_cast<const uint4*>(
              &s_act[first_row + r][g * 16 + 8]);
        }
        SKINNY_MMA_8N8K4(sh_acc, a.x, a.y, wlo[s].x, wlo[s].y);
        SKINNY_MMA_8N8K4(sh_acc, a.z, a.w, wlo[s].z, wlo[s].w);
        SKINNY_MMA_8N8K4(sh_acc, b.x, b.y, whi[s].x, whi[s].y);
        SKINNY_MMA_8N8K4(sh_acc, b.z, b.w, whi[s].z, whi[s].w);
      }
      if (first_row > 0) asm volatile("bar.sync 1, 128;" ::: "memory");
      if (sw > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) s_sh_red[sw - 1][i][lane] = sh_acc[i];
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if (sw == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int cc =
              qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
          if (rr < gm) {
            float sum = sh_acc[i];
#pragma unroll
            for (int w = 0; w < 3; ++w)
              sum = __fadd_rn(sum, s_sh_red[w][i][lane]);
            s_shared[first_row + rr][cc] =
                __hmul(__float2half_rn(sum), s_gate[first_row + rr]);
          }
        }
      }
    }
  }

  __syncthreads();
  for (int idx = tid; idx < tokens * 32; idx += 1024) {
    const int token = idx >> 5, cc = idx & 31;
    float weighted = 0.0f;
#pragma unroll
    for (int slot = 0; slot < kTopK; ++slot) {
      weighted = fmaf(__half2float(values[token * kTopK + slot][cc]),
                      __ldg(topk_weights + token * kTopK + slot), weighted);
    }
    const half routed_h = __float2half_rn(weighted);
    const half shared_h = s_shared[token][cc];
    const half out_h = __float2half_rn(
        __fadd_rn(__half2float(routed_h), __half2float(shared_h)));
    if constexpr (DirectHcxPush) {
      s_shared[token][cc] = out_h;
      const uint16_t raw = __half_as_ushort(out_h);
      s_ar[token][cc] = (raw == 0x7f7fu) ? 0x7f7eu : raw;
    } else {
      out[(size_t)token * kHidden + tile * 32 + cc] = out_h;
    }
  }
  if constexpr (DirectHcxPush) {
    __syncthreads();
    const int n_ar4 = tokens * 4;
    if (warp < 4 && lane < n_ar4) {
      if (warp == 3) {
        const int tok = lane >> 2, c8 = (lane & 3) * 8;
        *reinterpret_cast<uint4*>(out + (size_t)tok * kHidden + tile * 32 +
                                  c8) =
            reinterpret_cast<const uint4*>(&s_shared[0][0])[lane];
      } else {
        const unsigned page4 = s_page4;
        constexpr size_t AR_PAGE_U4 = 4u * 64u * 32u;
        uint4* const dst =
            ((warp == 0) ? hcx_ar_p1 : ((warp == 1) ? hcx_ar_p2 : hcx_ar_p3)) +
            static_cast<size_t>(page4) * AR_PAGE_U4 +
            (static_cast<size_t>(hcx_rank) * 64u + static_cast<size_t>(tile)) *
                32u;
        const uint4 v = reinterpret_cast<const uint4*>(&s_ar[0][0])[lane];
        asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(dst + lane), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                     : "memory");
      }
    }
  }
}

__device__ __forceinline__ void skinny_mma_k16_nvfp4_unc(
    float c[8], unsigned qx, unsigned qy, half2 sc2, const uint4* xr4, int g) {
  half2 bq[4];
  const unsigned* B = reinterpret_cast<const unsigned*>(bq);
  {
    const uint4 a01 = __ldg(xr4 + g * 2 + 0);
    dequant8_tm(qx, sc2, bq);
    SKINNY_MMA_8N8K4(c, a01.x, a01.y, B[0], B[1]);
    SKINNY_MMA_8N8K4(c, a01.z, a01.w, B[2], B[3]);
  }
  {
    const uint4 a23 = __ldg(xr4 + g * 2 + 1);
    dequant8_tm(qy, sc2, bq);
    SKINNY_MMA_8N8K4(c, a23.x, a23.y, B[0], B[1]);
    SKINNY_MMA_8N8K4(c, a23.z, a23.w, B[2], B[3]);
  }
}

__device__ __forceinline__ uint32_t w2_mask_sentinel_u32(uint32_t w) {
  uint16_t lo = static_cast<uint16_t>(w & 0xffffu);
  uint16_t hi = static_cast<uint16_t>(w >> 16);
  if (lo == 0x7f7fu) lo = 0x7f7eu;
  if (hi == 0x7f7fu) hi = 0x7f7eu;
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint4 w2_mask_sentinel_u4(uint4 v) {
  return make_uint4(w2_mask_sentinel_u32(v.x), w2_mask_sentinel_u32(v.y),
                    w2_mask_sentinel_u32(v.z), w2_mask_sentinel_u32(v.w));
}

__device__ __forceinline__ uint4 w2_ld_cg_u4_novol(const void* p) {
  uint4 v;
  asm("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p));
  return v;
}

__device__ __forceinline__ void w2_st_cg_u32(void* p, uint32_t v) {
  asm volatile("st.global.cg.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void w2_fma8_u4(float acc[8], uint4 y4, float tw) {
  const half* yh = reinterpret_cast<const half*>(&y4);
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = fmaf(__half2float(yh[j]), tw, acc[j]);
}

// Persistent L2-resident tile-contiguous workspace for 1-kernel fused W2
// (M <= 8, H=2048, I=128, topk=8):
//   - g_w2_tile_y[64][64][32] half   = 256 KB (4 KB/tile, 100% conflict-free,
//     ZERO float atomics, ZERO zero-init needed across calls)
//   - g_w2_tile_sh[64][8][32] half   = 32 KB (512 B/tile)
//   - g_w2_tile_done[64][32] uint32  = 8 KB (128B-aligned per-tile counters,
//     ZERO false sharing, self-reset to 0 by last-arriving warp -> CUDA Graph
//     replay safe across consecutive calls).
__device__ __align__(16) half g_w2_tile_y[64][64][32];
__device__ __align__(16) half g_w2_tile_sh[64][8][32];
__device__ __align__(128) unsigned g_w2_tile_done[64][32];

// 1-Kernel Fused W2 + shared_down_gated + weighted_reduce (+ optional direct
// HCX NVLink AR push) for M <= 8, H=2048, I=128, topk=8:
// Eliminates the separate w2_emaj_reduce launch completely (saves 40 launches
// per round and overlaps early-finishing tile epilogues + NVLink P2P writes
// with remaining W2 GEMMs!).
// Launches dim3(16, min(S + 1, 40)) CTAs of 128 threads (4 warps/CTA = 4 tiles,
// 8 CTAs/SM = 640 CTAs = 1 exact wave on 80 SMs, REG:64 STACK:0 SMEM:2064B).
// Stages per-warp MMA rows through s_y[4][8][32] to emit full-sector 64B
// coalesced st.global.cg.v4.u32 writes into g_w2_tile_y / g_w2_tile_sh,
// avoiding L2-miss HBM2 RMW fetches after W13 evicts L2.
// 100% bit-exact (max_abs = 0.0) to the prior 2-kernel w2_emaj_part + reduce.
template <int SCALE_MODE, bool DirectHcxPush>
__global__ void __launch_bounds__(128, 8) skinny_nvfp4_moe_qpn_w2_fused_1k(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ inter,
    const float* __restrict__ topk_weights, const int* __restrict__ perm,
    const int* __restrict__ gids, const int* __restrict__ goff,
    const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
    const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ out, int tokens,
    uint4* __restrict__ hcx_ar_p1 = nullptr,
    uint4* __restrict__ hcx_ar_p2 = nullptr,
    uint4* __restrict__ hcx_ar_p3 = nullptr,
    const unsigned* __restrict__ hcx_seq = nullptr, int hcx_rank = 0) {
  constexpr int kHidden = 2048;
  constexpr int kInter = 128;
  constexpr int kNTiles = 64;
  constexpr int kWP = 4;
  constexpr int kTopK = 8;

  __shared__ __align__(16) half s_y[kWP][8][32];
  __shared__ half s_gate[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile = blockIdx.x * kWP + warp;
  const int num_slots = tokens * kTopK;
  unsigned my_inc = 0u;

  if (blockIdx.y == 0) {
    for (int rr = warp; rr < tokens; rr += kWP) {
      const half* xrow = hidden_x + (size_t)rr * kHidden;
      float gsum = 0.0f;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const uint4 gw = __ldg(reinterpret_cast<const uint4*>(
            shared_gate_w + (s * 32 + lane) * 8));
        const uint4 xv =
            __ldg(reinterpret_cast<const uint4*>(xrow + (s * 32 + lane) * 8));
        const half* xh = reinterpret_cast<const half*>(&xv);
        const half* wh = reinterpret_cast<const half*>(&gw);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          gsum = __fmaf_rn(__half2float(xh[j]), __half2float(wh[j]), gsum);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        gsum = __fadd_rn(gsum, __shfl_down_sync(0xffffffffu, gsum, off));
      if (lane == 0) {
        const float rounded = __half2float(__float2half_rn(gsum));
        s_gate[rr] = __float2half_rn(__fdividef(1.0f, 1.0f + __expf(-rounded)));
      }
    }
    __syncthreads();
    const int col = qp * 8 + r;
    const half* arow = r < tokens ? (shared_act + (size_t)r * kInter) : nullptr;
    const half* wrow = shared_down_w + (size_t)(tile * 32 + col) * kInter;
    constexpr int kShStep = (SCALE_MODE == SCALE_NVFP4_FP8_16_VEC4) ? 4 : 2;
    float sh_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 wlo_n = __ldcs(reinterpret_cast<const uint4*>(wrow));
    uint4 whi_n = __ldcs(reinterpret_cast<const uint4*>(wrow + 8));
#pragma unroll
    for (int ch = 0; ch < 8; ch += kShStep) {
      float part[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int g = ch; g < ch + kShStep; ++g) {
        const uint4 wlo = wlo_n;
        const uint4 whi = whi_n;
        if (g + 1 < 8) {
          wlo_n = __ldcs(reinterpret_cast<const uint4*>(wrow + (g + 1) * 16));
          whi_n =
              __ldcs(reinterpret_cast<const uint4*>(wrow + (g + 1) * 16 + 8));
        }
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (arow) {
          a = __ldg(reinterpret_cast<const uint4*>(arow + g * 16));
          b = __ldg(reinterpret_cast<const uint4*>(arow + g * 16 + 8));
        }
        SKINNY_MMA_8N8K4(part, a.x, a.y, wlo.x, wlo.y);
        SKINNY_MMA_8N8K4(part, a.z, a.w, wlo.z, wlo.w);
        SKINNY_MMA_8N8K4(part, b.x, b.y, whi.x, whi.y);
        SKINNY_MMA_8N8K4(part, b.z, b.w, whi.z, whi.w);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sh_acc[i] = (ch == 0) ? part[i] : __fadd_rn(sh_acc[i], part[i]);
      }
    }
    const int row0 = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int row2 = row0 | 2;
    const int cc = qp * 8 + (((lane >> 1) & 1) << 1);
    if (row0 < tokens) {
      const half g0 = s_gate[row0];
      *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) = __hmul2(
          __floats2half2_rn(sh_acc[0], sh_acc[1]), __halves2half2(g0, g0));
      *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) = __hmul2(
          __floats2half2_rn(sh_acc[4], sh_acc[5]), __halves2half2(g0, g0));
    }
    if (row2 < tokens) {
      const half g2 = s_gate[row2];
      *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) = __hmul2(
          __floats2half2_rn(sh_acc[2], sh_acc[3]), __halves2half2(g2, g2));
      *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) = __hmul2(
          __floats2half2_rn(sh_acc[6], sh_acc[7]), __halves2half2(g2, g2));
    }
    __syncwarp();
    if (lane < tokens * 4) {
      const int tok = lane >> 2;
      const int c8 = (lane & 3) * 8;
      const uint4 v = *reinterpret_cast<const uint4*>(&s_y[warp][tok][c8]);
      asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(&g_w2_tile_sh[tile][tok][c8]), "r"(v.x), "r"(v.y),
                     "r"(v.z), "r"(v.w)
                   : "memory");
    }
    my_inc = 1u;
  } else {
    const int kW2Sp = static_cast<int>(gridDim.y) - 1;
    const half* scales_fp8 = reinterpret_cast<const half*>(qscales);
    for (int grp = static_cast<int>(blockIdx.y) - 1; grp < num_slots;
         grp += kW2Sp) {
      const int beg = __ldg(goff + grp);
      const int cnt = __ldg(goff + grp + 1) - beg;
      if (cnt <= 0) break;
      const int e = __ldg(gids + grp);
      const float gscale_f =
          (SCALE_MODE == SCALE_FP8_BLOCK_128) ? 1.f : __ldg(gscales + e);
      const bool fold256 =
          (SCALE_MODE != SCALE_FP8_BLOCK_128) && (fabsf(gscale_f) < 0.015f);
      const half2 gm2 =
          (SCALE_MODE == SCALE_FP8_BLOCK_128)
              ? __float2half2_rn(1.f)
              : __float2half2_rn(gscale_f * (fold256 ? 4194304.f : 16384.f));
      float fp8_sc_f = 1.f;
      if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
        fp8_sc_f =
            __half2float(__ldg(scales_fp8 + (size_t)e * 16 + (tile >> 2)));
      }

      // T <= 8 with unique top-k experts per token guarantees cnt <= 8.
      const int rows = cnt;
      const int my_slot = (r < rows) ? __ldg(perm + beg + r) : 0;
      const int slot0 = __shfl_sync(0xffffffffu, my_slot, 0);
      const uint4* xr4 = reinterpret_cast<const uint4*>(
          inter + (size_t)((r < rows) ? my_slot : slot0) * kInter);
      float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

      if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
        const uint4* cb_fp8 = reinterpret_cast<const uint4*>(qcodes) +
                              ((size_t)e * kNTiles + tile) * 8 * 32 + lane;
        uint4 q0 = __ldcs(cb_fp8);
        uint4 q1 = __ldcs(cb_fp8 + 32);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          const uint4 q = q0;
          q0 = q1;
          if (g + 2 < 8) {
            q1 = __ldcs(cb_fp8 + (size_t)(g + 2) * 32);
          }
          half2 bq[4];
          const unsigned* B = reinterpret_cast<const unsigned*>(bq);
          {
            const uint4 a01 = __ldg(xr4 + g * 2 + 0);
            fp8x8_to_half2x4(make_uint2(q.x, q.y), bq);
            SKINNY_MMA_8N8K4(c, a01.x, a01.y, B[0], B[1]);
            SKINNY_MMA_8N8K4(c, a01.z, a01.w, B[2], B[3]);
          }
          {
            const uint4 a23 = __ldg(xr4 + g * 2 + 1);
            fp8x8_to_half2x4(make_uint2(q.z, q.w), bq);
            SKINNY_MMA_8N8K4(c, a23.x, a23.y, B[0], B[1]);
            SKINNY_MMA_8N8K4(c, a23.z, a23.w, B[2], B[3]);
          }
        }
      } else if constexpr (SCALE_MODE == SCALE_NVFP4_FP8_16_VEC4) {
        const uint4* cb_v4 = reinterpret_cast<const uint4*>(qcodes) +
                             ((size_t)e * kNTiles + tile) * 4 * 32 + lane;
        const uint32_t* sb_v4 = reinterpret_cast<const uint32_t*>(qscales) +
                                ((size_t)e * kNTiles + tile) * 2 * 32 + lane;
        auto decode_sb = [&](uint32_t sw, int sh) -> half2 {
          const uint8_t sb = static_cast<uint8_t>((sw >> sh) & 0xffu);
          return __hmul2(
              fold256 ? fp8e4m3_to_half2_raw(sb) : fp8e4m3_to_half2(sb), gm2);
        };
        const uint32_t s03 = __ldcs(sb_v4);
        uint4 q0 = __ldcs(cb_v4);
        uint4 q1 = __ldcs(cb_v4 + 32);
        skinny_mma_k16_nvfp4_unc(c, q0.x, q0.y, decode_sb(s03, 0), xr4, 0);
        skinny_mma_k16_nvfp4_unc(c, q0.z, q0.w, decode_sb(s03, 8), xr4, 1);

        q0 = __ldcs(cb_v4 + 64);
        const uint32_t s47 = __ldcs(sb_v4 + 32);
        skinny_mma_k16_nvfp4_unc(c, q1.x, q1.y, decode_sb(s03, 16), xr4, 2);
        skinny_mma_k16_nvfp4_unc(c, q1.z, q1.w, decode_sb(s03, 24), xr4, 3);

        q1 = __ldcs(cb_v4 + 96);
        skinny_mma_k16_nvfp4_unc(c, q0.x, q0.y, decode_sb(s47, 0), xr4, 4);
        skinny_mma_k16_nvfp4_unc(c, q0.z, q0.w, decode_sb(s47, 8), xr4, 5);

        skinny_mma_k16_nvfp4_unc(c, q1.x, q1.y, decode_sb(s47, 16), xr4, 6);
        skinny_mma_k16_nvfp4_unc(c, q1.z, q1.w, decode_sb(s47, 24), xr4, 7);
      } else {
        // Load all 256B of per-group FP8 scales in a single coalesced 64-bit
        // streaming LDG per lane and distribute via warp shuffle.
        const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                          ((size_t)e * kNTiles + tile) * 8 * 32 + lane;
        const uint2 s_all =
            __ldcs(reinterpret_cast<const uint2*>(
                       qscales + ((size_t)e * kNTiles + tile) * 256) +
                   lane);
        const int s_shift = (lane & 3) * 8;
        const int s_hi = lane & 4;
        const int s_lo = lane >> 3;
        uint2 q0 = __ldcs(cb), q1 = __ldcs(cb + 32);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          const uint2 q = q0;
          q0 = q1;
          if (g + 2 < 8) {
            q1 = __ldcs(cb + (size_t)(g + 2) * 32);
          }
          const int src = (g << 2) | s_lo;
          const uint32_t wx = __shfl_sync(0xffffffffu, s_all.x, src);
          const uint32_t wy = __shfl_sync(0xffffffffu, s_all.y, src);
          const uint8_t sv =
              static_cast<uint8_t>(((s_hi ? wy : wx) >> s_shift) & 0xffu);
          const half2 sc2 = __hmul2(
              fold256 ? fp8e4m3_to_half2_raw(sv) : fp8e4m3_to_half2(sv), gm2);
          skinny_mma_k16_nvfp4_unc(c, q.x, q.y, sc2, xr4, g);
        }
      }

      const int row0 = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int row2 = row0 | 2;
      const int cc = qp * 8 + (((lane >> 1) & 1) << 1);
      if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
        if (row0 < rows) {
          *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) =
              __floats2half2_rn(c[0] * fp8_sc_f, c[1] * fp8_sc_f);
          *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) =
              __floats2half2_rn(c[4] * fp8_sc_f, c[5] * fp8_sc_f);
        }
        if (row2 < rows) {
          *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) =
              __floats2half2_rn(c[2] * fp8_sc_f, c[3] * fp8_sc_f);
          *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) =
              __floats2half2_rn(c[6] * fp8_sc_f, c[7] * fp8_sc_f);
        }
      } else {
        if (row0 < rows) {
          *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) =
              __floats2half2_rn(c[0], c[1]);
          *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) =
              __floats2half2_rn(c[4], c[5]);
        }
        if (row2 < rows) {
          *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) =
              __floats2half2_rn(c[2], c[3]);
          *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) =
              __floats2half2_rn(c[6], c[7]);
        }
      }
      __syncwarp();
      // Full-sector 64B coalesced STG.128 writes (4 lanes = 2 full 32B L2
      // sectors -> zero HBM2 RMW fetches when W13 evicted g_w2_tile_y).
      const int out_row = lane >> 2;
      const int out_sl = __shfl_sync(0xffffffffu, my_slot,
                                     (out_row & 3) | ((out_row & 4) << 2));
      if (out_row < rows) {
        const int c8 = (lane & 3) * 8;
        const uint4 v =
            *reinterpret_cast<const uint4*>(&s_y[warp][out_row][c8]);
        asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(&g_w2_tile_y[tile][out_sl][c8]), "r"(v.x), "r"(v.y),
                       "r"(v.z), "r"(v.w)
                     : "memory");
      }
      my_inc += static_cast<unsigned>(cnt);
    }
    if (my_inc == 0u) return;
  }

  // Per-warp independent arrival into 128B-padded per-tile counter:
  // all lanes flush their L2 writes before lane 0 signals arrival.
  __threadfence();
  __syncwarp();
  unsigned flag = 0u, page4 = 0u;
  if (lane == 0) {
    unsigned* cptr = &g_w2_tile_done[tile][0];
    const unsigned prev = atomicAdd(cptr, my_inc);
    const bool last = (prev + my_inc == static_cast<unsigned>(num_slots + 1));
    if (last) {
      w2_st_cg_u32(cptr, 0u);
      if constexpr (DirectHcxPush) {
        unsigned ep;
        asm volatile("ld.volatile.global.u32 %0, [%1];"
                     : "=r"(ep)
                     : "l"(hcx_seq));
        page4 = (ep + 1u) & 3u;
      }
    }
    flag = last ? 1u : 0u;
  }
  if (__shfl_sync(0xffffffffu, flag, 0) == 0u) return;
  if constexpr (DirectHcxPush) page4 = __shfl_sync(0xffffffffu, page4, 0);
  // Prevent non-volatile ld.global.cg loads below from hoisting before arrival.
  asm volatile("" ::: "memory");

  // SMEM-free 128-bit vectorized epilogue: lane < tokens*4 owns (tok,
  // c8..c8+7), loads topk_weights via float4, and batches L2 reads in two
  // 4-slot groups.
  if (lane < tokens * 4) {
    const int tok = lane >> 2;
    const int c8 = (lane & 3) * 8;
    const int sbase = tok * kTopK;
    const float4 tw03 =
        __ldg(reinterpret_cast<const float4*>(topk_weights + sbase));
    const float4 tw47 =
        __ldg(reinterpret_cast<const float4*>(topk_weights + sbase + 4));
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint4 y0 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 0][c8]);
    const uint4 y1 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 1][c8]);
    const uint4 y2 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 2][c8]);
    const uint4 y3 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 3][c8]);
    w2_fma8_u4(acc, y0, tw03.x);
    w2_fma8_u4(acc, y1, tw03.y);
    const uint4 y4 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 4][c8]);
    const uint4 y5 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 5][c8]);
    const uint4 y6 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 6][c8]);
    const uint4 y7 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 7][c8]);
    const uint4 sh4 = w2_ld_cg_u4_novol(&g_w2_tile_sh[tile][tok][c8]);
    w2_fma8_u4(acc, y2, tw03.z);
    w2_fma8_u4(acc, y3, tw03.w);
    w2_fma8_u4(acc, y4, tw47.x);
    w2_fma8_u4(acc, y5, tw47.y);
    w2_fma8_u4(acc, y6, tw47.z);
    w2_fma8_u4(acc, y7, tw47.w);

    const half2 o0 = __hadd2(__floats2half2_rn(acc[0], acc[1]),
                             *reinterpret_cast<const half2*>(&sh4.x));
    const half2 o1 = __hadd2(__floats2half2_rn(acc[2], acc[3]),
                             *reinterpret_cast<const half2*>(&sh4.y));
    const half2 o2 = __hadd2(__floats2half2_rn(acc[4], acc[5]),
                             *reinterpret_cast<const half2*>(&sh4.z));
    const half2 o3 = __hadd2(__floats2half2_rn(acc[6], acc[7]),
                             *reinterpret_cast<const half2*>(&sh4.w));
    const uint4 v = make_uint4(*reinterpret_cast<const uint32_t*>(&o0),
                               *reinterpret_cast<const uint32_t*>(&o1),
                               *reinterpret_cast<const uint32_t*>(&o2),
                               *reinterpret_cast<const uint32_t*>(&o3));
    *reinterpret_cast<uint4*>(out + (size_t)tok * kHidden + tile * 32 + c8) = v;
    if constexpr (DirectHcxPush) {
      constexpr size_t AR_PAGE_U4 = 4u * 64u * 32u;
      const size_t off =
          static_cast<size_t>(page4) * AR_PAGE_U4 +
          (static_cast<size_t>(hcx_rank) * 64u + static_cast<size_t>(tile)) *
              32u +
          lane;
      const uint4 va = w2_mask_sentinel_u4(v);
      asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(hcx_ar_p1 + off), "r"(va.x), "r"(va.y), "r"(va.z),
                     "r"(va.w)
                   : "memory");
      asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(hcx_ar_p2 + off), "r"(va.x), "r"(va.y), "r"(va.z),
                     "r"(va.w)
                   : "memory");
      asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(hcx_ar_p3 + off), "r"(va.x), "r"(va.y), "r"(va.z),
                     "r"(va.w)
                   : "memory");
    }
  }
}

// Persistent L2-resident tile-contiguous workspace for multi-concurrency
// 1-kernel fused W2 + SharedDown + DirectHcxPush (9 <= M <= 64, H=2048, I=128):
//   - g_w2_m64_y[64][512][32] half   = 2.00 MiB (L2-resident, zero atomics)
//   - g_w2_m64_sh[64][64][32] half   = 256 KiB
//   - g_w2_m64_done[64][32] uint32   = 8 KiB (128B-aligned per-tile counters)
__device__ __align__(16) half g_w2_m64_y[64][512][32];
__device__ __align__(16) half g_w2_m64_sh[64][64][32];
__device__ __align__(128) unsigned g_w2_m64_done[64][32];

// Multi-concurrency (9 <= M <= 64) 1-kernel fused W2 + shared_down_gated +
// weighted_reduce (+ optional direct HCX NVLink AR push into ar_m64 ring):
// Launches dim3(16, kShBlocks + kW2Sp) CTAs of 128 threads (6 CTAs/SM = 480
// CTAs = 1 single wave across all 80 SMs, <= 85 regs/thread -> STACK: 0).
template <int SCALE_MODE, bool DirectHcxPush>
__global__ void __launch_bounds__(128, 6) skinny_moe_qpn_w2_fused_m64(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ inter,
    const float* __restrict__ topk_weights, const int* __restrict__ perm,
    const int* __restrict__ gids, const int* __restrict__ goff,
    const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
    const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ out, int tokens,
    uint4* __restrict__ hcx_ar_p1 = nullptr,
    uint4* __restrict__ hcx_ar_p2 = nullptr,
    uint4* __restrict__ hcx_ar_p3 = nullptr,
    const unsigned* __restrict__ hcx_seq = nullptr, int hcx_rank = 0) {
  constexpr int kHidden = 2048;
  constexpr int kInter = 128;
  constexpr int kNTiles = 64;
  constexpr int kWP = 4;
  constexpr int kTopK = 8;

  __shared__ __align__(16) half s_y[kWP][8][32];
  __shared__ half s_gate[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile = blockIdx.x * kWP + warp;
  const int num_slots = tokens * kTopK;
  const int kShBlocks = (tokens + 7) >> 3;
  unsigned my_inc = 0u;

  if (static_cast<int>(blockIdx.y) < kShBlocks) {
    const int sh_blk = static_cast<int>(blockIdx.y);
    const int tok_base = sh_blk * 8;
    const int rows_sh = min(8, tokens - tok_base);
    for (int rr = warp; rr < rows_sh; rr += kWP) {
      const half* xrow = hidden_x + (size_t)(tok_base + rr) * kHidden;
      float gsum = 0.0f;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const uint4 gw = __ldg(reinterpret_cast<const uint4*>(
            shared_gate_w + (s * 32 + lane) * 8));
        const uint4 xv =
            __ldg(reinterpret_cast<const uint4*>(xrow + (s * 32 + lane) * 8));
        const half* xh = reinterpret_cast<const half*>(&xv);
        const half* wh = reinterpret_cast<const half*>(&gw);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          gsum = __fmaf_rn(__half2float(xh[j]), __half2float(wh[j]), gsum);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        gsum = __fadd_rn(gsum, __shfl_down_sync(0xffffffffu, gsum, off));
      if (lane == 0) {
        const float rounded = __half2float(__float2half_rn(gsum));
        s_gate[rr] = __float2half_rn(__fdividef(1.0f, 1.0f + __expf(-rounded)));
      }
    }
    __syncthreads();
    const int col = qp * 8 + r;
    const half* arow = (r < rows_sh)
                           ? (shared_act + (size_t)(tok_base + r) * kInter)
                           : nullptr;
    const half* wrow = shared_down_w + (size_t)(tile * 32 + col) * kInter;
    float sh_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 wlo_n = __ldcs(reinterpret_cast<const uint4*>(wrow));
    uint4 whi_n = __ldcs(reinterpret_cast<const uint4*>(wrow + 8));
#pragma unroll
    for (int ch = 0; ch < 8; ch += 2) {
      float part[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int g = ch; g < ch + 2; ++g) {
        const uint4 wlo = wlo_n;
        const uint4 whi = whi_n;
        if (g + 1 < 8) {
          wlo_n = __ldcs(reinterpret_cast<const uint4*>(wrow + (g + 1) * 16));
          whi_n =
              __ldcs(reinterpret_cast<const uint4*>(wrow + (g + 1) * 16 + 8));
        }
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (arow) {
          a = __ldg(reinterpret_cast<const uint4*>(arow + g * 16));
          b = __ldg(reinterpret_cast<const uint4*>(arow + g * 16 + 8));
        }
        SKINNY_MMA_8N8K4(part, a.x, a.y, wlo.x, wlo.y);
        SKINNY_MMA_8N8K4(part, a.z, a.w, wlo.z, wlo.w);
        SKINNY_MMA_8N8K4(part, b.x, b.y, whi.x, whi.y);
        SKINNY_MMA_8N8K4(part, b.z, b.w, whi.z, whi.w);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sh_acc[i] = (ch == 0) ? part[i] : __fadd_rn(sh_acc[i], part[i]);
      }
    }
    const int row0 = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int row2 = row0 | 2;
    const int cc = qp * 8 + (((lane >> 1) & 1) << 1);
    if (row0 < rows_sh) {
      const half g0 = s_gate[row0];
      *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) = __hmul2(
          __floats2half2_rn(sh_acc[0], sh_acc[1]), __halves2half2(g0, g0));
      *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) = __hmul2(
          __floats2half2_rn(sh_acc[4], sh_acc[5]), __halves2half2(g0, g0));
    }
    if (row2 < rows_sh) {
      const half g2 = s_gate[row2];
      *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) = __hmul2(
          __floats2half2_rn(sh_acc[2], sh_acc[3]), __halves2half2(g2, g2));
      *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) = __hmul2(
          __floats2half2_rn(sh_acc[6], sh_acc[7]), __halves2half2(g2, g2));
    }
    __syncwarp();
    if (lane < rows_sh * 4) {
      const int tok = lane >> 2;
      const int c8 = (lane & 3) * 8;
      const uint4 v = *reinterpret_cast<const uint4*>(&s_y[warp][tok][c8]);
      asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(&g_w2_m64_sh[tile][tok_base + tok][c8]), "r"(v.x),
                     "r"(v.y), "r"(v.z), "r"(v.w)
                   : "memory");
    }
    my_inc = 1u;
  } else {
    const int kW2Sp = static_cast<int>(gridDim.y) - kShBlocks;
    const half* scales_fp8 = reinterpret_cast<const half*>(qscales);
    for (int grp = static_cast<int>(blockIdx.y) - kShBlocks; grp < num_slots;
         grp += kW2Sp) {
      const int beg = __ldg(goff + grp);
      const int cnt = __ldg(goff + grp + 1) - beg;
      if (cnt <= 0) break;
      const int e = __ldg(gids + grp);
      const float gscale_f =
          (SCALE_MODE == SCALE_FP8_BLOCK_128) ? 1.f : __ldg(gscales + e);
      const bool fold256 = (SCALE_MODE == SCALE_NVFP4_FP8_16 ||
                            SCALE_MODE == SCALE_NVFP4_FP8_16_VEC4) &&
                           (fabsf(gscale_f) < 0.015f);
      const half2 gm2 =
          (SCALE_MODE == SCALE_FP8_BLOCK_128)
              ? __float2half2_rn(1.f)
              : __float2half2_rn(gscale_f * (fold256 ? 4194304.f : 16384.f));
      float fp8_sc_f = 1.f;
      if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
        fp8_sc_f =
            __half2float(__ldg(scales_fp8 + (size_t)e * 16 + (tile >> 2)));
      }
      const bool reuse_l1 = (cnt > 8);

#pragma unroll 1
      for (int base = 0; base < cnt; base += 8) {
        const int rows = min(8, cnt - base);
        const int my_slot = (r < rows) ? __ldg(perm + beg + base + r) : 0;
        const int slot0 = __shfl_sync(0xffffffffu, my_slot, 0);
        const uint4* xr4 = reinterpret_cast<const uint4*>(
            inter + (size_t)((r < rows) ? my_slot : slot0) * kInter);
        float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
          const uint4* cb_fp8 = reinterpret_cast<const uint4*>(qcodes) +
                                ((size_t)e * kNTiles + tile) * 8 * 32 + lane;
          uint4 q0 = reuse_l1 ? __ldg(cb_fp8) : __ldcs(cb_fp8);
          uint4 q1 = reuse_l1 ? __ldg(cb_fp8 + 32) : __ldcs(cb_fp8 + 32);
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            const uint4 q = q0;
            q0 = q1;
            if (g + 2 < 8) {
              q1 = reuse_l1 ? __ldg(cb_fp8 + (size_t)(g + 2) * 32)
                            : __ldcs(cb_fp8 + (size_t)(g + 2) * 32);
            }
            half2 bq[4];
            const unsigned* B = reinterpret_cast<const unsigned*>(bq);
            {
              const uint4 a01 = __ldg(xr4 + g * 2 + 0);
              fp8x8_to_half2x4(make_uint2(q.x, q.y), bq);
              SKINNY_MMA_8N8K4(c, a01.x, a01.y, B[0], B[1]);
              SKINNY_MMA_8N8K4(c, a01.z, a01.w, B[2], B[3]);
            }
            {
              const uint4 a23 = __ldg(xr4 + g * 2 + 1);
              fp8x8_to_half2x4(make_uint2(q.z, q.w), bq);
              SKINNY_MMA_8N8K4(c, a23.x, a23.y, B[0], B[1]);
              SKINNY_MMA_8N8K4(c, a23.z, a23.w, B[2], B[3]);
            }
          }
        } else if constexpr (SCALE_MODE == SCALE_NVFP4_FP8_16_VEC4) {
          const uint4* cb_v4 = reinterpret_cast<const uint4*>(qcodes) +
                               ((size_t)e * kNTiles + tile) * 4 * 32 + lane;
          const uint32_t* sb_v4 = reinterpret_cast<const uint32_t*>(qscales) +
                                  ((size_t)e * kNTiles + tile) * 2 * 32 + lane;
          auto decode_sb = [&](uint32_t sw, int sh) -> half2 {
            const uint8_t sb = static_cast<uint8_t>((sw >> sh) & 0xffu);
            return __hmul2(
                fold256 ? fp8e4m3_to_half2_raw(sb) : fp8e4m3_to_half2(sb), gm2);
          };
          const uint32_t s03 = reuse_l1 ? __ldg(sb_v4) : __ldcs(sb_v4);
          const uint32_t s47 =
              reuse_l1 ? __ldg(sb_v4 + 32) : __ldcs(sb_v4 + 32);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const uint4 q4 = reuse_l1 ? __ldg(cb_v4 + (size_t)p * 32)
                                      : __ldcs(cb_v4 + (size_t)p * 32);
            const uint32_t sw_p = (p < 2) ? s03 : s47;
            const int sh_b = (p & 1) * 16;
            skinny_mma_k16_nvfp4_unc(c, q4.x, q4.y, decode_sb(sw_p, sh_b), xr4,
                                     p * 2);
            skinny_mma_k16_nvfp4_unc(c, q4.z, q4.w, decode_sb(sw_p, sh_b + 8),
                                     xr4, p * 2 + 1);
          }
        } else if constexpr (SCALE_MODE == SCALE_MXFP4_E8M0_32) {
          const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                            ((size_t)e * kNTiles + tile) * 8 * 32 + lane;
          const uint8_t* sb =
              qscales + ((size_t)e * kNTiles + tile) * 4 * 32 + lane;
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            const uint2 q = reuse_l1 ? __ldg(cb + (size_t)g * 32)
                                     : __ldcs(cb + (size_t)g * 32);
            const uint8_t sv = reuse_l1 ? __ldg(sb + (size_t)(g >> 1) * 32)
                                        : __ldcs(sb + (size_t)(g >> 1) * 32);
            const half2 sc2 = __hmul2(e8m0_to_half2(sv), gm2);
            skinny_mma_k16_nvfp4_unc(c, q.x, q.y, sc2, xr4, g);
          }
        } else {
          const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                            ((size_t)e * kNTiles + tile) * 8 * 32 + lane;
          const uint2* s_ptr =
              reinterpret_cast<const uint2*>(
                  qscales + ((size_t)e * kNTiles + tile) * 256) +
              lane;
          const uint2 s_all = reuse_l1 ? __ldg(s_ptr) : __ldcs(s_ptr);
          const int s_shift = (lane & 3) * 8;
          const int s_hi = lane & 4;
          const int s_lo = lane >> 3;
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            const uint2 q = reuse_l1 ? __ldg(cb + (size_t)g * 32)
                                     : __ldcs(cb + (size_t)g * 32);
            const int src = (g << 2) | s_lo;
            const uint32_t wx = __shfl_sync(0xffffffffu, s_all.x, src);
            const uint32_t wy = __shfl_sync(0xffffffffu, s_all.y, src);
            const uint8_t sv =
                static_cast<uint8_t>(((s_hi ? wy : wx) >> s_shift) & 0xffu);
            const half2 sc2 = __hmul2(
                fold256 ? fp8e4m3_to_half2_raw(sv) : fp8e4m3_to_half2(sv), gm2);
            skinny_mma_k16_nvfp4_unc(c, q.x, q.y, sc2, xr4, g);
          }
        }

        const int row0 = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int row2 = row0 | 2;
        const int cc = qp * 8 + (((lane >> 1) & 1) << 1);
        if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
          if (row0 < rows) {
            *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) =
                __floats2half2_rn(c[0] * fp8_sc_f, c[1] * fp8_sc_f);
            *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) =
                __floats2half2_rn(c[4] * fp8_sc_f, c[5] * fp8_sc_f);
          }
          if (row2 < rows) {
            *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) =
                __floats2half2_rn(c[2] * fp8_sc_f, c[3] * fp8_sc_f);
            *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) =
                __floats2half2_rn(c[6] * fp8_sc_f, c[7] * fp8_sc_f);
          }
        } else {
          if (row0 < rows) {
            *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) =
                __floats2half2_rn(c[0], c[1]);
            *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) =
                __floats2half2_rn(c[4], c[5]);
          }
          if (row2 < rows) {
            *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) =
                __floats2half2_rn(c[2], c[3]);
            *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) =
                __floats2half2_rn(c[6], c[7]);
          }
        }
        __syncwarp();
        const int out_row = lane >> 2;
        const int out_sl = __shfl_sync(0xffffffffu, my_slot,
                                       (out_row & 3) | ((out_row & 4) << 2));
        if (out_row < rows) {
          const int c8 = (lane & 3) * 8;
          const uint4 v =
              *reinterpret_cast<const uint4*>(&s_y[warp][out_row][c8]);
          asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
                       :
                       : "l"(&g_w2_m64_y[tile][out_sl][c8]), "r"(v.x), "r"(v.y),
                         "r"(v.z), "r"(v.w)
                       : "memory");
        }
      }
      my_inc += static_cast<unsigned>(cnt);
    }
    if (my_inc == 0u) return;
  }

  __threadfence();
  __syncwarp();
  unsigned flag = 0u, page4 = 0u;
  if (lane == 0) {
    unsigned* cptr = &g_w2_m64_done[tile][0];
    const unsigned prev = atomicAdd(cptr, my_inc);
    const unsigned expected = static_cast<unsigned>(num_slots + kShBlocks);
    const bool last = (prev + my_inc == expected);
    if (last) {
      w2_st_cg_u32(cptr, 0u);
      if constexpr (DirectHcxPush) {
        unsigned ep;
        asm volatile("ld.volatile.global.u32 %0, [%1];"
                     : "=r"(ep)
                     : "l"(hcx_seq + 1));
        page4 = (ep + 1u) & 3u;
      }
    }
    flag = last ? 1u : 0u;
  }
  if (__shfl_sync(0xffffffffu, flag, 0) == 0u) return;
  if constexpr (DirectHcxPush) page4 = __shfl_sync(0xffffffffu, page4, 0);
  asm volatile("" ::: "memory");

  const int total_u4 = tokens * 4;
#pragma unroll 1
  for (int u = lane; u < total_u4; u += 32) {
    const int tok = u >> 2;
    const int c8 = (u & 3) * 8;
    const int sbase = tok * kTopK;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    {
      const float4 tw03 =
          __ldg(reinterpret_cast<const float4*>(topk_weights + sbase));
      const uint4 y0 = w2_ld_cg_u4_novol(&g_w2_m64_y[tile][sbase + 0][c8]);
      const uint4 y1 = w2_ld_cg_u4_novol(&g_w2_m64_y[tile][sbase + 1][c8]);
      w2_fma8_u4(acc, y0, tw03.x);
      w2_fma8_u4(acc, y1, tw03.y);
      const uint4 y2 = w2_ld_cg_u4_novol(&g_w2_m64_y[tile][sbase + 2][c8]);
      const uint4 y3 = w2_ld_cg_u4_novol(&g_w2_m64_y[tile][sbase + 3][c8]);
      w2_fma8_u4(acc, y2, tw03.z);
      w2_fma8_u4(acc, y3, tw03.w);
    }
    {
      const float4 tw47 =
          __ldg(reinterpret_cast<const float4*>(topk_weights + sbase + 4));
      const uint4 y4 = w2_ld_cg_u4_novol(&g_w2_m64_y[tile][sbase + 4][c8]);
      const uint4 y5 = w2_ld_cg_u4_novol(&g_w2_m64_y[tile][sbase + 5][c8]);
      w2_fma8_u4(acc, y4, tw47.x);
      w2_fma8_u4(acc, y5, tw47.y);
      const uint4 y6 = w2_ld_cg_u4_novol(&g_w2_m64_y[tile][sbase + 6][c8]);
      const uint4 y7 = w2_ld_cg_u4_novol(&g_w2_m64_y[tile][sbase + 7][c8]);
      w2_fma8_u4(acc, y6, tw47.z);
      w2_fma8_u4(acc, y7, tw47.w);
    }
    const uint4 sh4 = w2_ld_cg_u4_novol(&g_w2_m64_sh[tile][tok][c8]);
    const half2 o0 = __hadd2(__floats2half2_rn(acc[0], acc[1]),
                             *reinterpret_cast<const half2*>(&sh4.x));
    const half2 o1 = __hadd2(__floats2half2_rn(acc[2], acc[3]),
                             *reinterpret_cast<const half2*>(&sh4.y));
    const half2 o2 = __hadd2(__floats2half2_rn(acc[4], acc[5]),
                             *reinterpret_cast<const half2*>(&sh4.z));
    const half2 o3 = __hadd2(__floats2half2_rn(acc[6], acc[7]),
                             *reinterpret_cast<const half2*>(&sh4.w));
    const uint4 v = make_uint4(*reinterpret_cast<const uint32_t*>(&o0),
                               *reinterpret_cast<const uint32_t*>(&o1),
                               *reinterpret_cast<const uint32_t*>(&o2),
                               *reinterpret_cast<const uint32_t*>(&o3));
    *reinterpret_cast<uint4*>(out + (size_t)tok * kHidden + tile * 32 + c8) = v;
    if constexpr (DirectHcxPush) {
      constexpr size_t kArM8TotalU4 = 524288u / 16u;
      constexpr size_t kArM64PageU4 = 4u * 64u * 256u;
      const size_t off =
          kArM8TotalU4 + static_cast<size_t>(page4) * kArM64PageU4 +
          (static_cast<size_t>(hcx_rank) * 64u + static_cast<size_t>(tile)) *
              256u +
          u;
      const uint4 va = w2_mask_sentinel_u4(v);
      asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(hcx_ar_p1 + off), "r"(va.x), "r"(va.y), "r"(va.z),
                     "r"(va.w)
                   : "memory");
      asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(hcx_ar_p2 + off), "r"(va.x), "r"(va.y), "r"(va.z),
                     "r"(va.w)
                   : "memory");
      asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(hcx_ar_p3 + off), "r"(va.x), "r"(va.y), "r"(va.z),
                     "r"(va.w)
                   : "memory");
    }
  }
}

// Persistent L2-resident reduction workspace for multi-CTA split W2
// (5 splits x 64 tiles x 8 tokens x 32 cols = 320 KB float + 32 KB half + 256 B
// counters -> ZERO float atomics across all split counts 2/4/5!).
__device__ float g_w2_na_part[5][64][8][32];
__device__ uint16_t g_w2_split_shared[64][8][32];
__device__ unsigned g_w2_split_done[64];

// Multi-CTA split W2 + shared_down_gated + weighted_reduce (+ optional direct
// HCX NVLink ar push) for Qwen4-35B TP4 decode (M <= 8, K=128, N=2048, topk=8).
// Launches dim3(64, kSplits) CTAs of kWarpsPerCta*32 threads with REG <= 64
// (4 CTAs/SM for WP=8/10, 2 CTAs/SM for WP=16 -> 1 single wave on 80 SMs!).
template <int kSplits, int kWarpsPerCta, int SCALE_MODE = SCALE_NVFP4_FP8_16,
          bool DirectHcxPush = false>
__global__ void __launch_bounds__(kWarpsPerCta * 32,
                                  (kWarpsPerCta <= 10 ? 4 : 2))
    skinny_nvfp4_moe_qpn_w2_reduce_shared_split(
        const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
        const float* __restrict__ gscales, const half* __restrict__ inter,
        const float* __restrict__ topk_weights, const int* __restrict__ perm,
        const int* __restrict__ gids, const int* __restrict__ goff,
        const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
        const half* __restrict__ shared_down_w,
        const half* __restrict__ shared_gate_w, half* __restrict__ out,
        int tokens, uint4* __restrict__ hcx_ar_p1 = nullptr,
        uint4* __restrict__ hcx_ar_p2 = nullptr,
        uint4* __restrict__ hcx_ar_p3 = nullptr,
        const unsigned* __restrict__ hcx_seq = nullptr, int hcx_rank = 0) {
  constexpr int kHidden = 2048;
  constexpr int kInter = 128;
  constexpr int kTopK = 8;
  constexpr int kNTiles = kHidden / 32;  // 64
  constexpr int kSharedWarps = 2;
  constexpr int kTotalW2Warps = kSplits * kWarpsPerCta - kSharedWarps;
  constexpr int kSG = (SCALE_MODE == SCALE_MXFP4_E8M0_32) ? 4 : 8;

  __shared__ __align__(16) half values[64][32];
  __shared__ half s_gate[8];
  __shared__ float s_sh_red[8][32];
  __shared__ __align__(16)
      uint16_t s_ar[DirectHcxPush ? 8 : 1][DirectHcxPush ? 32 : 1];
  __shared__ bool s_is_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x;
  const int split = blockIdx.y;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = qp * 8 + r;
  const int num_slots = tokens * kTopK;

  // Zero 4 KB values[64][32] in 1 instruction (256 uint4s).
  if (tid < 256) {
    reinterpret_cast<uint4*>(&values[0][0])[tid] = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  const int global_warp = split * kWarpsPerCta + warp;
  if (global_warp < kTotalW2Warps) {
    const half* scales_fp8 = reinterpret_cast<const half*>(qscales);
    for (int grp = global_warp; grp < num_slots; grp += kTotalW2Warps) {
      const int beg = __ldg(goff + grp);
      const int cnt = __ldg(goff + grp + 1) - beg;
      if (cnt <= 0) break;
      const int e = __ldg(gids + grp);
      const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                        ((size_t)e * kNTiles + tile) * 8 * 32 + lane;
      const uint4* cb_fp8 = reinterpret_cast<const uint4*>(qcodes) +
                            ((size_t)e * kNTiles + tile) * 8 * 32 + lane;
      const uint8_t* sb =
          qscales + ((size_t)e * kNTiles + tile) * kSG * 32 + lane;
      const float gscale_f =
          (SCALE_MODE == SCALE_FP8_BLOCK_128) ? 1.f : __ldg(gscales + e);
      const bool fold256 =
          (SCALE_MODE == SCALE_NVFP4_FP8_16) && (fabsf(gscale_f) < 0.015f);
      const half2 gm2 =
          (SCALE_MODE == SCALE_FP8_BLOCK_128)
              ? __float2half2_rn(1.f)
              : __float2half2_rn(gscale_f * (fold256 ? 4194304.f : 16384.f));
      float fp8_sc_f = 1.f;
      if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
        fp8_sc_f =
            __half2float(__ldg(scales_fp8 + (size_t)e * 16 + (tile >> 2)));
      }

      for (int base = 0; base < cnt; base += 8) {
        const int rows = min(8, cnt - base);
        const int my_slot = r < rows ? __ldg(perm + beg + base + r) : 0;
        const half* xr =
            r < rows ? (inter + (size_t)my_slot * kInter) : nullptr;

        float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
          uint4 q_next = __ldcs(cb_fp8);
#pragma unroll
          for (int g = 0; g < 8; g++) {
            const uint4 q4 = q_next;
            if (g + 1 < 8) {
              q_next = __ldcs(cb_fp8 + (size_t)(g + 1) * 32);
            }
            half2 bq[8];
            fp8x8_to_half2x4(make_uint2(q4.x, q4.y), bq + 0);
            fp8x8_to_half2x4(make_uint2(q4.z, q4.w), bq + 4);
            const unsigned* B = reinterpret_cast<const unsigned*>(bq);
            uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
            if (xr) {
              a01 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16));
              a23 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16 + 8));
            }
            const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
            const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
            SKINNY_MMA_8N8K4(c, A0[0], A0[1], B[0], B[1]);
            SKINNY_MMA_8N8K4(c, A0[2], A0[3], B[2], B[3]);
            SKINNY_MMA_8N8K4(c, A1[0], A1[1], B[4], B[5]);
            SKINNY_MMA_8N8K4(c, A1[2], A1[3], B[6], B[7]);
          }
        } else {
          uint2 q_next = __ldcs(cb);
          uint8_t s_next = group_scale_byte<SCALE_MODE>(sb, 0);
#pragma unroll
          for (int g = 0; g < 8; g++) {
            const uint2 q2 = q_next;
            const uint8_t sb_val = s_next;
            if (g + 1 < 8) {
              q_next = __ldcs(cb + (size_t)(g + 1) * 32);
              s_next = group_scale_byte<SCALE_MODE>(sb, g + 1);
            }
            const half2 ds = (SCALE_MODE == SCALE_NVFP4_FP8_16 && fold256)
                                 ? fp8e4m3_to_half2_raw(sb_val)
                                 : decode_scale<SCALE_MODE>(sb_val);
            const half2 sc2 = __hmul2(ds, gm2);
            skinny_mma_k16_nvfp4(c, q2.x, q2.y, sc2, xr, g);
          }
        }

#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int src_lane = (row & 3) | ((row & 4) << 2);
          const int slot = __shfl_sync(0xffffffffu, my_slot, src_lane);
          if (row < rows) {
            const int cc =
                qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            const float out_f =
                (SCALE_MODE == SCALE_FP8_BLOCK_128) ? (c[i] * fp8_sc_f) : c[i];
            values[slot][cc] = __float2half_rn(out_f);
          }
        }
      }
    }
  } else {
    // 2-warp parallel shared_down_gated (runs in parallel with W2).
    const int sw = global_warp - kTotalW2Warps;  // 0 or 1
    for (int rr = sw; rr < tokens; rr += 2) {
      const half* xrow = hidden_x + (size_t)rr * kHidden;
      float gsum = 0.0f;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const uint4 gw = __ldg(reinterpret_cast<const uint4*>(
            shared_gate_w + (s * 32 + lane) * 8));
        const uint4 xv =
            __ldg(reinterpret_cast<const uint4*>(xrow + (s * 32 + lane) * 8));
        const half* xh = reinterpret_cast<const half*>(&xv);
        const half* wh = reinterpret_cast<const half*>(&gw);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          gsum = __fmaf_rn(__half2float(xh[j]), __half2float(wh[j]), gsum);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        gsum = __fadd_rn(gsum, __shfl_down_sync(0xffffffffu, gsum, off));
      if (lane == 0) {
        const float rounded = __half2float(__float2half_rn(gsum));
        s_gate[rr] = __float2half_rn(__fdividef(1.0f, 1.0f + __expf(-rounded)));
      }
    }
    const half* arow = r < tokens ? (shared_act + (size_t)r * kInter) : nullptr;
    const half* wrow = shared_down_w + (size_t)(tile * 32 + col) * kInter;
    float sh_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int g_beg = sw * 4;
#pragma unroll
    for (int g = g_beg; g < g_beg + 4; ++g) {
      const uint4 wlo = __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16));
      const uint4 whi =
          __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16 + 8));
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (arow) {
        a = __ldg(reinterpret_cast<const uint4*>(arow + g * 16));
        b = __ldg(reinterpret_cast<const uint4*>(arow + g * 16 + 8));
      }
      SKINNY_MMA_8N8K4(sh_acc, a.x, a.y, wlo.x, wlo.y);
      SKINNY_MMA_8N8K4(sh_acc, a.z, a.w, wlo.z, wlo.w);
      SKINNY_MMA_8N8K4(sh_acc, b.x, b.y, whi.x, whi.y);
      SKINNY_MMA_8N8K4(sh_acc, b.z, b.w, whi.z, whi.w);
    }
    if (sw == 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) s_sh_red[i][lane] = sh_acc[i];
    }
    asm volatile("bar.sync 1, 64;" ::: "memory");
    if (sw == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int cc =
            qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        if (rr < tokens) {
          const float sum = __fadd_rn(sh_acc[i], s_sh_red[i][lane]);
          const half sh_v = __hmul(__float2half_rn(sum), s_gate[rr]);
          const uint16_t raw = __half_as_ushort(sh_v);
          asm volatile("st.global.cg.u16 [%0], %1;"
                       :
                       : "l"(&g_w2_split_shared[tile][rr][cc]), "h"(raw)
                       : "memory");
        }
      }
    }
  }

  __syncthreads();
  const int total_out = tokens * 32;
  float my_weighted = 0.0f;
  if (tid < total_out) {
    const int token = tid >> 5, cc = tid & 31;
#pragma unroll
    for (int slot = 0; slot < kTopK; ++slot) {
      my_weighted =
          fmaf(__half2float(values[token * kTopK + slot][cc]),
               __ldg(topk_weights + token * kTopK + slot), my_weighted);
    }
    asm volatile("st.global.cg.f32 [%0], %1;"
                 :
                 : "l"(&g_w2_na_part[split][tile][token][cc]), "f"(my_weighted)
                 : "memory");
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned prev = atomicAdd(&g_w2_split_done[tile], 1u);
    s_is_last = (prev == static_cast<unsigned>(kSplits - 1));
    if (s_is_last) g_w2_split_done[tile] = 0u;
  }
  __syncthreads();
  if (!s_is_last) return;

  if (tid < total_out) {
    const int token = tid >> 5, cc = tid & 31;
    float routed_f = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kSplits; ++sp) {
      float v = my_weighted;
      if (sp != split) {
        asm volatile("ld.global.cg.f32 %0, [%1];"
                     : "=f"(v)
                     : "l"(&g_w2_na_part[sp][tile][token][cc]));
      }
      routed_f += v;
    }
    uint16_t sh_raw;
    asm volatile("ld.global.cg.u16 %0, [%1];"
                 : "=h"(sh_raw)
                 : "l"(&g_w2_split_shared[tile][token][cc]));
    const half routed_h = __float2half_rn(routed_f);
    const half shared_h = __ushort_as_half(sh_raw);
    const half out_h = __float2half_rn(
        __fadd_rn(__half2float(routed_h), __half2float(shared_h)));
    out[(size_t)token * kHidden + tile * 32 + cc] = out_h;
    if constexpr (DirectHcxPush) {
      const uint16_t raw = __half_as_ushort(out_h);
      s_ar[token][cc] = (raw == 0x7f7fu) ? 0x7f7eu : raw;
    }
  }
  if constexpr (DirectHcxPush) {
    __syncthreads();
    const int n_ar4 = tokens * 4;
    if (warp < 3 && lane < n_ar4) {
      unsigned ep;
      asm volatile("ld.volatile.global.u32 %0, [%1];"
                   : "=r"(ep)
                   : "l"(hcx_seq));
      const unsigned page4 = (ep + 1u) & 3u;
      constexpr size_t AR_PAGE_U4 = 4u * 64u * 32u;
      uint4* const dst =
          ((warp == 0) ? hcx_ar_p1 : ((warp == 1) ? hcx_ar_p2 : hcx_ar_p3)) +
          static_cast<size_t>(page4) * AR_PAGE_U4 +
          (static_cast<size_t>(hcx_rank) * 64u + static_cast<size_t>(tile)) *
              32u;
      const uint4 v = reinterpret_cast<const uint4*>(&s_ar[0][0])[lane];
      asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(dst + lane), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                   : "memory");
    }
  }
}

// y_slots[S, N] (S = tokens*topk, slot-major) = x[row(slot)] @ W[expert(slot)]
// with W in per-expert QPN fragment order (see qpn_prepack).

}  // namespace

torch::Tensor skinny_qpn_gemm_sm70(torch::Tensor x, torch::Tensor qcodes,
                                   torch::Tensor qscales, double gscale,
                                   int64_t n) {
  const int64_t m = x.size(0), k = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous());
  TORCH_CHECK(qcodes.is_cuda() && qcodes.dtype() == torch::kUInt8 &&
              qcodes.is_contiguous());
  TORCH_CHECK(qscales.is_cuda() && qscales.dtype() == torch::kUInt8 &&
              qscales.is_contiguous());
  TORCH_CHECK(m >= 1 && m <= 16, "qpn supports M 1..16, got ", m);
  TORCH_CHECK(k % 64 == 0, "K % 64 (4-warp split of 16-k groups)");
  TORCH_CHECK(n % 32 == 0, "N % 32");
  TORCH_CHECK(qcodes.numel() == n * (k >> 1), "qpn codes size");
  TORCH_CHECK(qscales.numel() == n * (k >> 4), "qpn scales size");
  auto y = torch::empty({m, n}, x.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (m <= 8)
    skinny_nvfp4_qpn<1><<<dim3((int)(n / 32)), dim3(128), 0, stream>>>(
        qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), (int)n, (int)k, (int)m,
        (float)gscale);
  else
    skinny_nvfp4_qpn<2><<<dim3((int)(n / 32)), dim3(128), 0, stream>>>(
        qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), (int)n, (int)k, (int)m,
        (float)gscale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

void skinny_gguf_moe_qpn_sm70(torch::Tensor x, torch::Tensor qcodes,
                         torch::Tensor qscales, torch::Tensor gscales,
                         torch::Tensor perm, torch::Tensor gids,
                         torch::Tensor goff, int64_t topk,
                         torch::Tensor y_slots, bool x_slot_major,
                         int64_t num_tokens, int64_t splitk, int64_t nacc,
                         int64_t scale_mode) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(x.device());
  TORCH_CHECK(x.dim() == 2 && y_slots.dim() == 2,
              "x and output must be matrices");
  for (const auto& tensor :
       {qcodes, qscales, gscales, perm, gids, goff, y_slots}) {
    TORCH_CHECK(tensor.device() == x.device(),
                "all skinny MoE tensors must share a device");
  }
  TORCH_CHECK(num_tokens > 0 && topk > 0 && topk <= 65535,
              "positive token count and supported routing width are required");
  TORCH_CHECK(num_tokens <= 65535 / topk, "routing slots exceed CUDA grid-y");
  TORCH_CHECK(splitk == 1 || splitk == 2 || splitk == 4 || splitk == 8 ||
                  splitk == 10 || splitk == 16,
              "unsupported split-K specialization");
  TORCH_CHECK(nacc == 1 || (nacc == 2 && splitk != 10),
              "unsupported accumulator specialization");
  TORCH_CHECK(gscales.dim() == 1 && gscales.numel() > 0,
              "expert scales must be nonempty");
  TORCH_CHECK(qcodes.is_cuda() && qcodes.dtype() == torch::kUInt8 &&
              qcodes.is_contiguous());
  TORCH_CHECK(qscales.is_cuda() && qscales.dtype() == torch::kUInt8 &&
              qscales.is_contiguous());
  TORCH_CHECK(gscales.is_cuda() && gscales.dtype() == torch::kFloat &&
              gscales.is_contiguous());
  TORCH_CHECK(perm.is_cuda() && perm.dtype() == torch::kInt &&
              perm.is_contiguous());
  TORCH_CHECK(gids.is_cuda() && gids.dtype() == torch::kInt &&
              gids.is_contiguous());
  TORCH_CHECK(goff.is_cuda() && goff.dtype() == torch::kInt &&
              goff.is_contiguous());
  TORCH_CHECK(y_slots.is_cuda() && y_slots.dtype() == torch::kHalf &&
              y_slots.is_contiguous());
  const int64_t T = num_tokens, K = x.size(1);
  const int64_t E = gscales.size(0), N = y_slots.size(1);
  const int64_t S = T * topk;
  TORCH_CHECK(x.size(0) == (x_slot_major ? S : T), "x rows mismatch");
  TORCH_CHECK(qcodes.numel() == E * N * (K >> 1), "qpn codes size");
  TORCH_CHECK(
      scale_mode == SCALE_NVFP4_FP8_16 || scale_mode == SCALE_MXFP4_E8M0_32 ||
          scale_mode == SCALE_IQ4_FP16_32,
      "scale_mode 0 (NVFP4 fp8/16), 1 (MXFP4 e8m0/32) or 4 (GGUF IQ4_XS "
      "fp16/32, decode-only)");
  // One scale per 16 codes for NVFP4, per 32 for MXFP4 (1 B each); IQ4
  // reuses the canonical GGUF stats: [K/32, N] int16 = 2 B per entry.
  const int64_t sh =
      (scale_mode == SCALE_IQ4_FP16_32) ? 4 : 4 + scale_mode;
  TORCH_CHECK(qscales.numel() == E * N * (K >> sh), "qpn scales size");
  // The kernel only reads gids[0..groups); groups (non-empty runs) never
  // exceeds min(S, E), so both the planner (gids length S) and per-expert
  // callers (gids length E) are admissible.
  TORCH_CHECK(gids.size(0) >= std::min<int64_t>(S, E) &&
                  goff.size(0) == S + 1,
              "compact routing size");
  TORCH_CHECK(perm.size(0) == S && y_slots.size(0) == S);
  TORCH_CHECK(S <= 65535, "grouped qpn MoE: tokens * topk = ", S,
              " exceeds the CUDA grid y limit");
  TORCH_CHECK(K % 64 == 0 && (K / 16) % splitk == 0,
              "K/16 must split into splitk equal slices");
  TORCH_CHECK(N % 32 == 0, "N % 32");
  const dim3 grid((unsigned)(N / 32), (unsigned)S);
  auto stream = at::cuda::getCurrentCUDAStream();
  // Row blocks per weight load, from the mean rows per expert: one block
  // while experts see at most 8 rows (decode), two for prefill chunks. Four
  // need ~80 registers (halving the resident blocks per SM) and more shared
  // memory than the static 48 KiB for SPLITK 16.
  const int64_t mean_rows = (S + E - 1) / E;
  // MODE 4 admission is decode-only: the RB>1 prefill branch stages scale
  // bytes as uint8, which does not carry the FP16 scale. Forced RB=1 makes
  // the kernel multi-pass instead (correct, just slower for big batches).
  const int rb = (scale_mode == SCALE_IQ4_FP16_32)
      ? 1
      : (mean_rows > 8 ? 2 : 1);

#define LAUNCH_MOE_QPN_R(SPv, NAv, SMv, RBv)                                \
  skinny_nvfp4_moe_qpn<SPv, NAv, SMv, RBv>                                  \
      <<<grid, dim3(32 * SPv), 0, stream>>>(                                \
          qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),          \
          gscales.data_ptr<float>(),                                        \
          reinterpret_cast<const half*>(x.data_ptr<at::Half>()),            \
          reinterpret_cast<half*>(y_slots.data_ptr<at::Half>()),            \
          perm.data_ptr<int>(), gids.data_ptr<int>(), goff.data_ptr<int>(), \
          (int)N, (int)K, (int)topk, x_slot_major ? 1 : 0)

#define LAUNCH_MOE_QPN_S(SPv, NAv, SMv)   \
  do {                                    \
    if (rb == 2)                          \
      LAUNCH_MOE_QPN_R(SPv, NAv, SMv, 2); \
    else                                  \
      LAUNCH_MOE_QPN_R(SPv, NAv, SMv, 1); \
  } while (0)

#define LAUNCH_MOE_QPN(SPv, NAv)                       \
  do {                                                 \
    if (scale_mode == SCALE_MXFP4_E8M0_32)             \
      LAUNCH_MOE_QPN_S(SPv, NAv, SCALE_MXFP4_E8M0_32); \
    else if (scale_mode == SCALE_IQ4_FP16_32)          \
      LAUNCH_MOE_QPN_S(SPv, NAv, SCALE_IQ4_FP16_32);   \
    else                                               \
      LAUNCH_MOE_QPN_S(SPv, NAv, SCALE_NVFP4_FP8_16);  \
  } while (0)

  const int key = (int)(splitk * 10 + nacc);
  switch (key) {
    case 11:
      if (rb == 1 && K == 128 && N % 128 == 0 && x_slot_major &&
          reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(y_slots.data_ptr()) % 16 == 0) {
        const int64_t E = gscales.size(0);
        const dim3 grid_nt4((unsigned)(N / 128), (unsigned)std::min(S, E));
        if (scale_mode == SCALE_IQ4_FP16_32) {
          LAUNCH_MOE_QPN(1, 1);
        } else if (scale_mode == SCALE_MXFP4_E8M0_32) {
          skinny_nvfp4_moe_qpn_w2_nt4<SCALE_MXFP4_E8M0_32>
              <<<grid_nt4, dim3(128), 0, stream>>>(
                  qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),
                  gscales.data_ptr<float>(),
                  reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(y_slots.data_ptr<at::Half>()),
                  perm.data_ptr<int>(), gids.data_ptr<int>(),
                  goff.data_ptr<int>(), (int)N);
        } else {
          skinny_nvfp4_moe_qpn_w2_nt4<SCALE_NVFP4_FP8_16>
              <<<grid_nt4, dim3(128), 0, stream>>>(
                  qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),
                  gscales.data_ptr<float>(),
                  reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(y_slots.data_ptr<at::Half>()),
                  perm.data_ptr<int>(), gids.data_ptr<int>(),
                  goff.data_ptr<int>(), (int)N);
        }
      } else {
        LAUNCH_MOE_QPN(1, 1);
      }
      break;
    case 21:
      LAUNCH_MOE_QPN(2, 1);
      break;
    case 41:
      LAUNCH_MOE_QPN(4, 1);
      break;
    case 81:
      LAUNCH_MOE_QPN(8, 1);
      break;
    case 82:
      LAUNCH_MOE_QPN(8, 2);
      break;
    // SPLITK 10 serves K = 320 (K/16 = 20 = 10 slices of one 2-group chunk),
    // e.g. a 640-wide expert intermediate split over TP2, which 8 and 16
    // cannot divide.
    case 101:
      LAUNCH_MOE_QPN(10, 1);
      break;
    case 161:
      LAUNCH_MOE_QPN(16, 1);
      break;
    case 162:
      LAUNCH_MOE_QPN(16, 2);
      break;
    // SPLITK 32 would need more than the 48 KiB of static shared memory for
    // the per-warp activation stage plus the split-K reduction.
    default:
      TORCH_CHECK(
          false,
          "moe_qpn (splitk, nacc) in {(4,1), (8,1), (8,2), (10,1), (16,1), "
          "(16,2)}");
  }
#undef LAUNCH_MOE_QPN
#undef LAUNCH_MOE_QPN_S
#undef LAUNCH_MOE_QPN_R
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor fp8_moe_qpn8_prepack_sm70(torch::Tensor qweight) {
  TORCH_CHECK(qweight.is_cuda() && qweight.is_contiguous() &&
                  qweight.dim() == 3 &&
                  (qweight.dtype() == torch::kUInt8 ||
                   qweight.dtype() == torch::kFloat8_e4m3fn),
              "fp8_moe_qpn8_prepack_sm70 requires contiguous CUDA 3D "
              "[E, N, K] uint8/fp8 tensor");
  const c10::cuda::CUDAGuard device_guard(qweight.device());
  const int64_t E = qweight.size(0);
  const int64_t N = qweight.size(1);
  const int64_t K = qweight.size(2);
  TORCH_CHECK(E > 0 && N > 0 && K > 0 && N % 32 == 0 && K % 16 == 0,
              "fp8_moe_qpn8_prepack_sm70 requires N%32==0 and K%16==0");
  auto codes = torch::empty({E, N / 32, K / 16, 32, 16},
                            qweight.options().dtype(torch::kUInt8));
  const size_t total = static_cast<size_t>(E) * N * K;
  const int threads = 256;
  const int blocks = static_cast<int>(
      std::min<size_t>((total + threads - 1) / threads, 65535));
  auto stream = at::cuda::getCurrentCUDAStream();
  fp8_moe_qpn8_prepack_sm70_kernel<<<blocks, threads, 0, stream>>>(
      codes.data_ptr<uint8_t>(),
      reinterpret_cast<const uint8_t*>(qweight.data_ptr()), static_cast<int>(E),
      static_cast<int>(N), static_cast<int>(K));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return codes;
}

void skinny_moe_qpn_w13_silu_sm70(torch::Tensor x, torch::Tensor qcodes,
                                  torch::Tensor qscales, torch::Tensor gscales,
                                  torch::Tensor perm, torch::Tensor gids,
                                  torch::Tensor goff, int64_t topk,
                                  torch::Tensor inter_slots, int64_t num_tokens,
                                  int64_t splitk, int64_t scale_mode,
                                  double swiglu_limit) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(x.device());
  TORCH_CHECK(x.dim() == 2 && inter_slots.dim() == 2);
  TORCH_CHECK(splitk == 4 || splitk == 8 || splitk == 10 || splitk == 16,
              "w13_silu requires splitk in {4, 8, 10, 16}");
  const int64_t T = num_tokens, K = x.size(1);
  const int64_t E =
      (scale_mode == SCALE_FP8_BLOCK_128) ? qcodes.size(0) : gscales.size(0);
  const int64_t N_half = inter_slots.size(1);
  const int64_t N = N_half * 2;
  const int64_t S = T * topk;
  TORCH_CHECK(x.size(0) == T && inter_slots.size(0) == S &&
              inter_slots.is_cuda() && inter_slots.dtype() == torch::kHalf &&
              inter_slots.is_contiguous());
  if (scale_mode == SCALE_FP8_BLOCK_128) {
    TORCH_CHECK(
        qcodes.numel() == E * N * K && N_half % 128 == 0 && K % 128 == 0 &&
        (K / 16) % splitk == 0 && qscales.is_cuda() &&
        qscales.is_contiguous() &&
        (qscales.dtype() == torch::kHalf || qscales.dtype() == torch::kUInt8));
  } else {
    TORCH_CHECK(qcodes.numel() == E * N * (K >> 1) && N_half % 32 == 0 &&
                K % 64 == 0 && (K / 16) % splitk == 0);
  }
  TORCH_CHECK(gids.size(0) == S && goff.size(0) == S + 1 && perm.size(0) == S);
  const dim3 grid((unsigned)(N_half / 32), (unsigned)std::min(S, E));
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* qscales_ptr =
      reinterpret_cast<const uint8_t*>(qscales.data_ptr());
  const float* gscales_ptr =
      (scale_mode == SCALE_FP8_BLOCK_128) ? nullptr : gscales.data_ptr<float>();

#define LAUNCH_W13_SILU_S(SPv, SMv)                                         \
  skinny_nvfp4_moe_qpn_w13_silu<SPv, SMv>                                   \
      <<<grid, dim3(32 * SPv), 0, stream>>>(                                \
          qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,             \
          reinterpret_cast<const half*>(x.data_ptr<at::Half>()),            \
          reinterpret_cast<half*>(inter_slots.data_ptr<at::Half>()),        \
          perm.data_ptr<int>(), gids.data_ptr<int>(), goff.data_ptr<int>(), \
          (int)N_half, (int)K, (int)topk, static_cast<float>(swiglu_limit))

#define LAUNCH_W13_SILU(SPv)                           \
  do {                                                 \
    if (scale_mode == SCALE_FP8_BLOCK_128)             \
      LAUNCH_W13_SILU_S(SPv, SCALE_FP8_BLOCK_128);     \
    else if (scale_mode == SCALE_MXFP4_E8M0_32)        \
      LAUNCH_W13_SILU_S(SPv, SCALE_MXFP4_E8M0_32);     \
    else if (scale_mode == SCALE_NVFP4_FP8_16_VEC4)    \
      LAUNCH_W13_SILU_S(SPv, SCALE_NVFP4_FP8_16_VEC4); \
    else                                               \
      LAUNCH_W13_SILU_S(SPv, SCALE_NVFP4_FP8_16);      \
  } while (0)

  if (splitk == 4) {
    LAUNCH_W13_SILU(4);
  } else if (splitk == 8) {
    if (scale_mode == SCALE_NVFP4_FP8_16_VEC4 && K == 2048 && topk == 8 &&
        T <= 8) {
      if (static_cast<size_t>(grid.x) * grid.y <= 128u) {
        // <= 128 CTAs (M <= 4, N_half=128): 80 regs, 0B spill (3 CTAs/SM),
        // guaranteed <= 1 wave.
        skinny_nvfp4_moe_qpn_w13_silu<8, SCALE_NVFP4_FP8_16_VEC4, true, 3>
            <<<grid, dim3(256), 0, stream>>>(
                qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
                reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
                reinterpret_cast<half*>(inter_slots.data_ptr<at::Half>()),
                perm.data_ptr<int>(), gids.data_ptr<int>(),
                goff.data_ptr<int>(), (int)N_half, (int)K, (int)topk,
                static_cast<float>(swiglu_limit));
      } else {
        // > 128 CTAs (M = 5..8): 64 regs, 0B spill (4 CTAs/SM = 320 CTAs/wave),
        // < 32 KB SASS fits Volta L1.5 I-cache and avoids Wave-2 cliff.
        skinny_nvfp4_moe_qpn_w13_silu<8, SCALE_NVFP4_FP8_16_VEC4, true, 4>
            <<<grid, dim3(256), 0, stream>>>(
                qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
                reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
                reinterpret_cast<half*>(inter_slots.data_ptr<at::Half>()),
                perm.data_ptr<int>(), gids.data_ptr<int>(),
                goff.data_ptr<int>(), (int)N_half, (int)K, (int)topk,
                static_cast<float>(swiglu_limit));
      }
    } else if (scale_mode == SCALE_FP8_BLOCK_128 && K == 2048 &&
               N_half == 128 && topk == 8 && T <= 8) {
      if (static_cast<size_t>(grid.x) * grid.y <= 128u) {
        skinny_nvfp4_moe_qpn_w13_silu<8, SCALE_FP8_BLOCK_128, true, 3>
            <<<grid, dim3(256), 0, stream>>>(
                qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
                reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
                reinterpret_cast<half*>(inter_slots.data_ptr<at::Half>()),
                perm.data_ptr<int>(), gids.data_ptr<int>(),
                goff.data_ptr<int>(), (int)N_half, (int)K, (int)topk,
                static_cast<float>(swiglu_limit));
      } else {
        skinny_nvfp4_moe_qpn_w13_silu<8, SCALE_FP8_BLOCK_128, true, 4>
            <<<grid, dim3(256), 0, stream>>>(
                qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
                reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
                reinterpret_cast<half*>(inter_slots.data_ptr<at::Half>()),
                perm.data_ptr<int>(), gids.data_ptr<int>(),
                goff.data_ptr<int>(), (int)N_half, (int)K, (int)topk,
                static_cast<float>(swiglu_limit));
      }
    } else if (K == 2048 && N_half == 128 && T <= 64) {
      if (scale_mode == SCALE_NVFP4_FP8_16_VEC4 && topk == 8) {
        skinny_nvfp4_moe_qpn_w13_silu<8, SCALE_NVFP4_FP8_16_VEC4, true, 3, true>
            <<<grid, dim3(256), 0, stream>>>(
                qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
                reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
                reinterpret_cast<half*>(inter_slots.data_ptr<at::Half>()),
                perm.data_ptr<int>(), gids.data_ptr<int>(),
                goff.data_ptr<int>(), (int)N_half, (int)K, (int)topk,
                static_cast<float>(swiglu_limit));
      } else if (scale_mode == SCALE_FP8_BLOCK_128 && topk == 8) {
        skinny_nvfp4_moe_qpn_w13_silu<8, SCALE_FP8_BLOCK_128, true, 2, true>
            <<<grid, dim3(256), 0, stream>>>(
                qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
                reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
                reinterpret_cast<half*>(inter_slots.data_ptr<at::Half>()),
                perm.data_ptr<int>(), gids.data_ptr<int>(),
                goff.data_ptr<int>(), (int)N_half, (int)K, (int)topk,
                static_cast<float>(swiglu_limit));
      } else if (scale_mode == SCALE_FP8_BLOCK_128) {
        skinny_nvfp4_moe_qpn_w13_silu<8, SCALE_FP8_BLOCK_128, true>
            <<<grid, dim3(256), 0, stream>>>(
                qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
                reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
                reinterpret_cast<half*>(inter_slots.data_ptr<at::Half>()),
                perm.data_ptr<int>(), gids.data_ptr<int>(),
                goff.data_ptr<int>(), (int)N_half, (int)K, (int)topk,
                static_cast<float>(swiglu_limit));
      } else if (scale_mode == SCALE_MXFP4_E8M0_32) {
        skinny_nvfp4_moe_qpn_w13_silu<8, SCALE_MXFP4_E8M0_32, true>
            <<<grid, dim3(256), 0, stream>>>(
                qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
                reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
                reinterpret_cast<half*>(inter_slots.data_ptr<at::Half>()),
                perm.data_ptr<int>(), gids.data_ptr<int>(),
                goff.data_ptr<int>(), (int)N_half, (int)K, (int)topk,
                static_cast<float>(swiglu_limit));
      } else {
        skinny_nvfp4_moe_qpn_w13_silu<8, SCALE_NVFP4_FP8_16, true>
            <<<grid, dim3(256), 0, stream>>>(
                qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
                reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
                reinterpret_cast<half*>(inter_slots.data_ptr<at::Half>()),
                perm.data_ptr<int>(), gids.data_ptr<int>(),
                goff.data_ptr<int>(), (int)N_half, (int)K, (int)topk,
                static_cast<float>(swiglu_limit));
      }
    } else {
      LAUNCH_W13_SILU(8);
    }
  } else if (splitk == 10) {
    LAUNCH_W13_SILU(10);
  } else {
    LAUNCH_W13_SILU(16);
  }
#undef LAUNCH_W13_SILU
#undef LAUNCH_W13_SILU_S
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MaxM, int SMv>
static void ensure_w2_rs_smem_attr(int dev_idx, size_t dyn_bytes) {
  static std::array<std::atomic<bool>, 16> configured{};
  if (dyn_bytes > 24576 && dev_idx >= 0 && dev_idx < 16 &&
      !configured[dev_idx].load(std::memory_order_acquire)) {
    cudaFuncSetAttribute(skinny_nvfp4_moe_qpn_w2_reduce_shared<MaxM, SMv>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(dyn_bytes));
    cudaFuncSetAttribute(skinny_nvfp4_moe_qpn_w2_reduce_shared<MaxM, SMv>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    configured[dev_idx].store(true, std::memory_order_release);
  }
}

void skinny_moe_qpn_w2_reduce_shared_sm70(
    torch::Tensor out, torch::Tensor inter, torch::Tensor qcodes,
    torch::Tensor qscales, torch::Tensor gscales, torch::Tensor topk_weights,
    torch::Tensor perm, torch::Tensor gids, torch::Tensor goff,
    torch::Tensor hidden_x, torch::Tensor shared_act,
    torch::Tensor shared_down_w, torch::Tensor shared_gate_w,
    int64_t scale_mode) {
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kHalf &&
              out.is_contiguous() && out.dim() == 2 && out.size(1) == 2048);
  const c10::cuda::CUDAGuard device_guard(out.device());
  const int dev_idx = out.device().index();
  const int64_t T = out.size(0);
  TORCH_CHECK(T >= 1 && T <= 64, "w2_reduce_shared supports M 1..64, got ", T);
  const int64_t S = T * 8;
  TORCH_CHECK(inter.size(0) == S && inter.size(1) == 128 &&
              inter.is_contiguous() && hidden_x.size(0) == T &&
              hidden_x.size(1) == 2048 && hidden_x.is_contiguous() &&
              shared_act.size(0) == T && shared_act.size(1) == 128 &&
              shared_act.is_contiguous() && shared_down_w.size(0) == 2048 &&
              shared_down_w.size(1) == 128 && shared_down_w.is_contiguous() &&
              shared_gate_w.numel() == 2048 && shared_gate_w.is_contiguous() &&
              topk_weights.numel() == S && topk_weights.is_contiguous());
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* qscales_ptr =
      reinterpret_cast<const uint8_t*>(qscales.data_ptr());
  const float* gscales_ptr =
      (scale_mode == SCALE_FP8_BLOCK_128) ? nullptr : gscales.data_ptr<float>();

#define LAUNCH_W2_RS(MAXM, SMv)                                                \
  do {                                                                         \
    constexpr size_t kDynBytes = static_cast<size_t>(MAXM) * 8 * 32 * 2;       \
    ensure_w2_rs_smem_attr<MAXM, SMv>(dev_idx, kDynBytes);                     \
    skinny_nvfp4_moe_qpn_w2_reduce_shared<MAXM, SMv>                           \
        <<<64, 1024, kDynBytes, stream>>>(                                     \
            qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,              \
            reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),         \
            topk_weights.data_ptr<float>(), perm.data_ptr<int>(),              \
            gids.data_ptr<int>(), goff.data_ptr<int>(),                        \
            reinterpret_cast<const half*>(hidden_x.data_ptr<at::Half>()),      \
            reinterpret_cast<const half*>(shared_act.data_ptr<at::Half>()),    \
            reinterpret_cast<const half*>(shared_down_w.data_ptr<at::Half>()), \
            reinterpret_cast<const half*>(shared_gate_w.data_ptr<at::Half>()), \
            reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)T);        \
  } while (0)

#define LAUNCH_W2_RS_M(MAXM)                        \
  do {                                              \
    if (scale_mode == SCALE_FP8_BLOCK_128)          \
      LAUNCH_W2_RS(MAXM, SCALE_FP8_BLOCK_128);      \
    else if (scale_mode == SCALE_MXFP4_E8M0_32)     \
      LAUNCH_W2_RS(MAXM, SCALE_MXFP4_E8M0_32);      \
    else if (scale_mode == SCALE_NVFP4_FP8_16_VEC4) \
      LAUNCH_W2_RS(MAXM, SCALE_NVFP4_FP8_16_VEC4);  \
    else                                            \
      LAUNCH_W2_RS(MAXM, SCALE_NVFP4_FP8_16);       \
  } while (0)

  if (T <= 8 && (scale_mode == SCALE_NVFP4_FP8_16 ||
                 scale_mode == SCALE_NVFP4_FP8_16_VEC4 ||
                 scale_mode == SCALE_FP8_BLOCK_128)) {
    const dim3 fused_grid(16u,
                          static_cast<unsigned>(std::min<int64_t>(S + 1, 40)));
    if (scale_mode == SCALE_NVFP4_FP8_16_VEC4) {
      skinny_nvfp4_moe_qpn_w2_fused_1k<SCALE_NVFP4_FP8_16_VEC4, false>
          <<<fused_grid, 128, 0, stream>>>(
              qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
              reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),
              topk_weights.data_ptr<float>(), perm.data_ptr<int>(),
              gids.data_ptr<int>(), goff.data_ptr<int>(),
              reinterpret_cast<const half*>(hidden_x.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_act.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_down_w.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_gate_w.data_ptr<at::Half>()),
              reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)T);
    } else if (scale_mode == SCALE_FP8_BLOCK_128) {
      skinny_nvfp4_moe_qpn_w2_fused_1k<SCALE_FP8_BLOCK_128, false>
          <<<fused_grid, 128, 0, stream>>>(
              qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
              reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),
              topk_weights.data_ptr<float>(), perm.data_ptr<int>(),
              gids.data_ptr<int>(), goff.data_ptr<int>(),
              reinterpret_cast<const half*>(hidden_x.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_act.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_down_w.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_gate_w.data_ptr<at::Half>()),
              reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)T);
    } else {
      skinny_nvfp4_moe_qpn_w2_fused_1k<SCALE_NVFP4_FP8_16, false>
          <<<fused_grid, 128, 0, stream>>>(
              qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
              reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),
              topk_weights.data_ptr<float>(), perm.data_ptr<int>(),
              gids.data_ptr<int>(), goff.data_ptr<int>(),
              reinterpret_cast<const half*>(hidden_x.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_act.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_down_w.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_gate_w.data_ptr<at::Half>()),
              reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)T);
    }
  } else if (T <= 8) {
    LAUNCH_W2_RS_M(8);
  } else {
    const int64_t sh_blocks = (T + 7) >> 3;
    const int64_t w2_sp = std::min<int64_t>(S, 30 - sh_blocks);
    const dim3 m64_grid(16u, static_cast<unsigned>(sh_blocks + w2_sp));
#define LAUNCH_W2_M64_NOHCX(SMv)                                         \
  skinny_moe_qpn_w2_fused_m64<SMv, false><<<m64_grid, 128, 0, stream>>>( \
      qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,              \
      reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),         \
      topk_weights.data_ptr<float>(), perm.data_ptr<int>(),              \
      gids.data_ptr<int>(), goff.data_ptr<int>(),                        \
      reinterpret_cast<const half*>(hidden_x.data_ptr<at::Half>()),      \
      reinterpret_cast<const half*>(shared_act.data_ptr<at::Half>()),    \
      reinterpret_cast<const half*>(shared_down_w.data_ptr<at::Half>()), \
      reinterpret_cast<const half*>(shared_gate_w.data_ptr<at::Half>()), \
      reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)T)
    if (scale_mode == SCALE_FP8_BLOCK_128)
      LAUNCH_W2_M64_NOHCX(SCALE_FP8_BLOCK_128);
    else if (scale_mode == SCALE_MXFP4_E8M0_32)
      LAUNCH_W2_M64_NOHCX(SCALE_MXFP4_E8M0_32);
    else if (scale_mode == SCALE_NVFP4_FP8_16_VEC4)
      LAUNCH_W2_M64_NOHCX(SCALE_NVFP4_FP8_16_VEC4);
    else
      LAUNCH_W2_M64_NOHCX(SCALE_NVFP4_FP8_16);
#undef LAUNCH_W2_M64_NOHCX
  }
#undef LAUNCH_W2_RS_M
#undef LAUNCH_W2_RS
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void skinny_moe_qpn_w2_reduce_shared_hcx_sm70(
    torch::Tensor out, torch::Tensor inter, torch::Tensor qcodes,
    torch::Tensor qscales, torch::Tensor gscales, torch::Tensor topk_weights,
    torch::Tensor perm, torch::Tensor gids, torch::Tensor goff,
    torch::Tensor hidden_x, torch::Tensor shared_act,
    torch::Tensor shared_down_w, torch::Tensor shared_gate_w,
    int64_t scale_mode, int64_t ar_p1_ptr, int64_t ar_p2_ptr, int64_t ar_p3_ptr,
    torch::Tensor hcx_seq, int64_t hcx_rank) {
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kHalf &&
              out.is_contiguous() && out.dim() == 2 && out.size(1) == 2048);
  const c10::cuda::CUDAGuard device_guard(out.device());
  const int64_t T = out.size(0);
  TORCH_CHECK(T >= 1 && T <= 64, "w2_reduce_shared_hcx supports M 1..64, got ",
              T);
  const int64_t S = T * 8;
  TORCH_CHECK(inter.size(0) == S && inter.size(1) == 128 &&
              inter.is_contiguous() && hidden_x.size(0) == T &&
              hidden_x.size(1) == 2048 && hidden_x.is_contiguous() &&
              shared_act.size(0) == T && shared_act.size(1) == 128 &&
              shared_act.is_contiguous() && shared_down_w.size(0) == 2048 &&
              shared_down_w.size(1) == 128 && shared_down_w.is_contiguous() &&
              shared_gate_w.numel() == 2048 && shared_gate_w.is_contiguous() &&
              topk_weights.numel() == S && topk_weights.is_contiguous() &&
              hcx_seq.is_cuda() && hcx_seq.scalar_type() == torch::kInt32 &&
              (T <= 8 || hcx_seq.numel() >= 2));
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* qscales_ptr =
      reinterpret_cast<const uint8_t*>(qscales.data_ptr());
  const float* gscales_ptr =
      (scale_mode == SCALE_FP8_BLOCK_128) ? nullptr : gscales.data_ptr<float>();
  auto* ar1 = reinterpret_cast<uint4*>(ar_p1_ptr);
  auto* ar2 = reinterpret_cast<uint4*>(ar_p2_ptr);
  auto* ar3 = reinterpret_cast<uint4*>(ar_p3_ptr);
  const auto* seq_ptr = reinterpret_cast<const unsigned*>(hcx_seq.data_ptr());
  if (T > 8) {
    const int64_t sh_blocks = (T + 7) >> 3;
    const int64_t w2_sp = std::min<int64_t>(S, 30 - sh_blocks);
    const dim3 m64_grid(16u, static_cast<unsigned>(sh_blocks + w2_sp));
#define LAUNCH_W2_M64_HCX(SMv)                                             \
  skinny_moe_qpn_w2_fused_m64<SMv, true><<<m64_grid, 128, 0, stream>>>(    \
      qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,                \
      reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),           \
      topk_weights.data_ptr<float>(), perm.data_ptr<int>(),                \
      gids.data_ptr<int>(), goff.data_ptr<int>(),                          \
      reinterpret_cast<const half*>(hidden_x.data_ptr<at::Half>()),        \
      reinterpret_cast<const half*>(shared_act.data_ptr<at::Half>()),      \
      reinterpret_cast<const half*>(shared_down_w.data_ptr<at::Half>()),   \
      reinterpret_cast<const half*>(shared_gate_w.data_ptr<at::Half>()),   \
      reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)T, ar1, ar2, \
      ar3, seq_ptr, (int)hcx_rank)
    if (scale_mode == SCALE_FP8_BLOCK_128)
      LAUNCH_W2_M64_HCX(SCALE_FP8_BLOCK_128);
    else if (scale_mode == SCALE_MXFP4_E8M0_32)
      LAUNCH_W2_M64_HCX(SCALE_MXFP4_E8M0_32);
    else if (scale_mode == SCALE_NVFP4_FP8_16_VEC4)
      LAUNCH_W2_M64_HCX(SCALE_NVFP4_FP8_16_VEC4);
    else
      LAUNCH_W2_M64_HCX(SCALE_NVFP4_FP8_16);
#undef LAUNCH_W2_M64_HCX
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  constexpr size_t kDynBytes = static_cast<size_t>(8) * 8 * 32 * 2;
#define LAUNCH_W2_RS_HCX(SMv)                                                  \
  skinny_nvfp4_moe_qpn_w2_reduce_shared<8, SMv, true>                          \
      <<<64, 1024, kDynBytes, stream>>>(                                       \
          qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,                \
          reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),           \
          topk_weights.data_ptr<float>(), perm.data_ptr<int>(),                \
          gids.data_ptr<int>(), goff.data_ptr<int>(),                          \
          reinterpret_cast<const half*>(hidden_x.data_ptr<at::Half>()),        \
          reinterpret_cast<const half*>(shared_act.data_ptr<at::Half>()),      \
          reinterpret_cast<const half*>(shared_down_w.data_ptr<at::Half>()),   \
          reinterpret_cast<const half*>(shared_gate_w.data_ptr<at::Half>()),   \
          reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)T, ar1, ar2, \
          ar3, seq_ptr, (int)hcx_rank)
  if (scale_mode == SCALE_NVFP4_FP8_16_VEC4 ||
      scale_mode == SCALE_NVFP4_FP8_16 || scale_mode == SCALE_FP8_BLOCK_128) {
    const dim3 fused_grid(16u,
                          static_cast<unsigned>(std::min<int64_t>(S + 1, 40)));
    if (scale_mode == SCALE_NVFP4_FP8_16_VEC4) {
      skinny_nvfp4_moe_qpn_w2_fused_1k<SCALE_NVFP4_FP8_16_VEC4, true>
          <<<fused_grid, 128, 0, stream>>>(
              qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
              reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),
              topk_weights.data_ptr<float>(), perm.data_ptr<int>(),
              gids.data_ptr<int>(), goff.data_ptr<int>(),
              reinterpret_cast<const half*>(hidden_x.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_act.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_down_w.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_gate_w.data_ptr<at::Half>()),
              reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)T, ar1,
              ar2, ar3, seq_ptr, (int)hcx_rank);
    } else if (scale_mode == SCALE_FP8_BLOCK_128) {
      skinny_nvfp4_moe_qpn_w2_fused_1k<SCALE_FP8_BLOCK_128, true>
          <<<fused_grid, 128, 0, stream>>>(
              qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
              reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),
              topk_weights.data_ptr<float>(), perm.data_ptr<int>(),
              gids.data_ptr<int>(), goff.data_ptr<int>(),
              reinterpret_cast<const half*>(hidden_x.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_act.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_down_w.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_gate_w.data_ptr<at::Half>()),
              reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)T, ar1,
              ar2, ar3, seq_ptr, (int)hcx_rank);
    } else {
      skinny_nvfp4_moe_qpn_w2_fused_1k<SCALE_NVFP4_FP8_16, true>
          <<<fused_grid, 128, 0, stream>>>(
              qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,
              reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),
              topk_weights.data_ptr<float>(), perm.data_ptr<int>(),
              gids.data_ptr<int>(), goff.data_ptr<int>(),
              reinterpret_cast<const half*>(hidden_x.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_act.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_down_w.data_ptr<at::Half>()),
              reinterpret_cast<const half*>(shared_gate_w.data_ptr<at::Half>()),
              reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)T, ar1,
              ar2, ar3, seq_ptr, (int)hcx_rank);
    }
  } else
    LAUNCH_W2_RS_HCX(SCALE_MXFP4_E8M0_32);
#undef LAUNCH_W2_RS_HCX
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void skinny_moe_qpn_w2_reduce_shared_split_sm70(
    torch::Tensor out, torch::Tensor inter, torch::Tensor qcodes,
    torch::Tensor qscales, torch::Tensor gscales, torch::Tensor topk_weights,
    torch::Tensor perm, torch::Tensor gids, torch::Tensor goff,
    torch::Tensor hidden_x, torch::Tensor shared_act,
    torch::Tensor shared_down_w, torch::Tensor shared_gate_w,
    int64_t scale_mode, int64_t splits, int64_t ar_p1_ptr, int64_t ar_p2_ptr,
    int64_t ar_p3_ptr, torch::Tensor hcx_seq, int64_t hcx_rank,
    bool direct_hcx_push) {
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kHalf &&
              out.is_contiguous() && out.dim() == 2 && out.size(1) == 2048);
  const c10::cuda::CUDAGuard device_guard(out.device());
  const int64_t T = out.size(0);
  TORCH_CHECK(T >= 1 && T <= 8, "w2_reduce_shared_split supports M 1..8, got ",
              T);
  TORCH_CHECK(
      splits == 2 || splits == 4 || splits == 5 || splits == 15,
      "w2_reduce_shared_split supports splits in {2, 4, 5, 15(5x10w)}, got ",
      splits);
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* qscales_ptr =
      reinterpret_cast<const uint8_t*>(qscales.data_ptr());
  const float* gscales_ptr =
      (scale_mode == SCALE_FP8_BLOCK_128) ? nullptr : gscales.data_ptr<float>();
  auto* ar1 = reinterpret_cast<uint4*>(ar_p1_ptr);
  auto* ar2 = reinterpret_cast<uint4*>(ar_p2_ptr);
  auto* ar3 = reinterpret_cast<uint4*>(ar_p3_ptr);
  const auto* seq_ptr =
      direct_hcx_push ? reinterpret_cast<const unsigned*>(hcx_seq.data_ptr())
                      : nullptr;

#define LAUNCH_W2_SPLIT_IMPL(SP, WP, SMv, DH)                                  \
  skinny_nvfp4_moe_qpn_w2_reduce_shared_split<SP, WP, SMv, DH>                 \
      <<<dim3(64, SP), (WP) * 32, 0, stream>>>(                                \
          qcodes.data_ptr<uint8_t>(), qscales_ptr, gscales_ptr,                \
          reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),           \
          topk_weights.data_ptr<float>(), perm.data_ptr<int>(),                \
          gids.data_ptr<int>(), goff.data_ptr<int>(),                          \
          reinterpret_cast<const half*>(hidden_x.data_ptr<at::Half>()),        \
          reinterpret_cast<const half*>(shared_act.data_ptr<at::Half>()),      \
          reinterpret_cast<const half*>(shared_down_w.data_ptr<at::Half>()),   \
          reinterpret_cast<const half*>(shared_gate_w.data_ptr<at::Half>()),   \
          reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)T, ar1, ar2, \
          ar3, seq_ptr, (int)hcx_rank)

#define LAUNCH_W2_SPLIT_DH(SP, WP, SMv)         \
  do {                                          \
    if (direct_hcx_push)                        \
      LAUNCH_W2_SPLIT_IMPL(SP, WP, SMv, true);  \
    else                                        \
      LAUNCH_W2_SPLIT_IMPL(SP, WP, SMv, false); \
  } while (0)

#define LAUNCH_W2_SPLIT(SP, WP)                        \
  do {                                                 \
    if (scale_mode == SCALE_FP8_BLOCK_128)             \
      LAUNCH_W2_SPLIT_DH(SP, WP, SCALE_FP8_BLOCK_128); \
    else if (scale_mode == SCALE_MXFP4_E8M0_32)        \
      LAUNCH_W2_SPLIT_DH(SP, WP, SCALE_MXFP4_E8M0_32); \
    else                                               \
      LAUNCH_W2_SPLIT_DH(SP, WP, SCALE_NVFP4_FP8_16);  \
  } while (0)

  if (splits == 2) {
    LAUNCH_W2_SPLIT(2, 16);
  } else if (splits == 4) {
    LAUNCH_W2_SPLIT(4, 8);
  } else if (splits == 15) {
    LAUNCH_W2_SPLIT(5, 10);
  } else {
    LAUNCH_W2_SPLIT(5, 8);
  }
#undef LAUNCH_W2_SPLIT
#undef LAUNCH_W2_SPLIT_DH
#undef LAUNCH_W2_SPLIT_IMPL
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void skinny_moe_qpn_w2_reduce_f32_sm70(
    torch::Tensor x, torch::Tensor qcodes, torch::Tensor qscales,
    torch::Tensor gscales, torch::Tensor perm, torch::Tensor gids,
    torch::Tensor goff, torch::Tensor topk_weights, int64_t topk,
    torch::Tensor out_f32, int64_t num_tokens, int64_t scale_mode) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous() &&
              out_f32.is_cuda() && out_f32.dtype() == torch::kFloat &&
              out_f32.is_contiguous() && topk_weights.is_cuda() &&
              topk_weights.dtype() == torch::kFloat &&
              topk_weights.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t T = num_tokens, K = x.size(1), N = out_f32.size(1);
  const int64_t S = T * topk;
  TORCH_CHECK(K == 128 && N % 128 == 0 && x.size(0) == S &&
              out_f32.size(0) == T && topk_weights.numel() == S &&
              gids.size(0) == S && goff.size(0) == S + 1 && perm.size(0) == S);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0);
  const int64_t E = gscales.size(0);
  const dim3 grid_nt4((unsigned)(N / 128), (unsigned)std::min(S, E));
  auto stream = at::cuda::getCurrentCUDAStream();
  if (scale_mode == SCALE_MXFP4_E8M0_32) {
    skinny_nvfp4_moe_qpn_w2_nt4_reduce_f32<SCALE_MXFP4_E8M0_32>
        <<<grid_nt4, dim3(128), 0, stream>>>(
            qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),
            gscales.data_ptr<float>(),
            reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
            out_f32.data_ptr<float>(), topk_weights.data_ptr<float>(),
            perm.data_ptr<int>(), gids.data_ptr<int>(), goff.data_ptr<int>(),
            (int)N, (int)topk);
  } else {
    skinny_nvfp4_moe_qpn_w2_nt4_reduce_f32<SCALE_NVFP4_FP8_16>
        <<<grid_nt4, dim3(128), 0, stream>>>(
            qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),
            gscales.data_ptr<float>(),
            reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
            out_f32.data_ptr<float>(), topk_weights.data_ptr<float>(),
            perm.data_ptr<int>(), gids.data_ptr<int>(), goff.data_ptr<int>(),
            (int)N, (int)topk);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// M2 v5: stable route plan (one launch, NO row movement).
//
// Same stable order contract as v3 but planner-only, like the engine's NVFP4
// path: the w13_silu kernel reads the original x (x_slot_major=False) and
// writes sorted order directly (out_sorted=True), so no routed-row gather is
// needed. All outputs share ONE stable order: sorted position s holds the
// s-th slot when the S = T*topk slots are stably sorted by expert id
// (original slot order preserved inside each expert), matching the triton
// route's preceding-count construction.
//   perm[pos]          = original slot r of sorted row pos (QPN kernel perm)
//   inverse[r]         = pos                (original slot -> sorted position)
//   sorted_ids[pos]    = expert of slot r   (int64, engine bank contract)
//   offsets[e]..[e+1]  = expert e's range   (full [E+1] count prefix)
//   gids[g], goff[g..] = compact groups: group g = the g-th non-empty expert
//                        in expert-index order; unused entries padded with
//                        gids=0, goff=S (the QPN kernel skips cnt<=0).
// Requires 1 <= E <= 256, 1 <= S <= 512 (one 256-thread block).
// ---------------------------------------------------------------------------
template <typename IdT>
__global__ __launch_bounds__(256) void skinny_gguf_route_stable_kernel(
    const IdT* __restrict__ ids, int* __restrict__ perm,
    int* __restrict__ inverse, int* __restrict__ offsets,
    int64_t* __restrict__ sorted_ids, int* __restrict__ gids,
    int* __restrict__ goff, int S, int E) {
  __shared__ int s_ids[512];
  __shared__ int s_counts[256];
  __shared__ int s_wcnt[8];
  __shared__ int s_wgrp[8];

  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int i = tid; i < S; i += 256) s_ids[i] = static_cast<int>(ids[i]);
  s_counts[tid] = 0;
  __syncthreads();
  for (int i = tid; i < S; i += 256) {
    const int e = s_ids[i];
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E))
      atomicAdd(&s_counts[e], 1);
  }
  __syncthreads();

  // Exclusive prefix sums (counts -> expert starts; active flags -> group id).
  const int cnt = tid < E ? s_counts[tid] : 0;
  const int act = cnt > 0 ? 1 : 0;
  int wc = cnt, wg = act;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int nc = __shfl_up_sync(0xffffffffu, wc, o);
    const int ng = __shfl_up_sync(0xffffffffu, wg, o);
    if (lane >= o) {
      wc += nc;
      wg += ng;
    }
  }
  if (lane == 31) {
    s_wcnt[warp] = wc;
    s_wgrp[warp] = wg;
  }
  __syncthreads();
  if (warp == 0) {
    int c = lane < 8 ? s_wcnt[lane] : 0;
    int g = lane < 8 ? s_wgrp[lane] : 0;
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, c, o);
      const int ng = __shfl_up_sync(0xffffffffu, g, o);
      if (lane >= o) {
        c += nc;
        g += ng;
      }
    }
    if (lane < 8) {
      s_wcnt[lane] = c;
      s_wgrp[lane] = g;
    }
  }
  __syncthreads();
  const int base = (warp > 0 ? s_wcnt[warp - 1] : 0) + wc - cnt;
  const int gbase = (warp > 0 ? s_wgrp[warp - 1] : 0) + wg - act;

  if (tid < E) offsets[tid] = base;
  if (tid == 0) offsets[E] = S;
  for (int i = tid; i < S; i += 256) {
    gids[i] = 0;
    goff[i] = S;
  }
  if (tid == 0) goff[S] = S;
  __syncthreads();
  if (cnt > 0) {
    gids[gbase] = tid;
    goff[gbase] = base;
  }
  __syncthreads();

  // Stable positions: the owner thread of expert e walks the original slots
  // in order, so equal experts keep their slot order (same as the triton
  // route's preceding-count construction).
  if (tid < E) {
    int local = 0;
    for (int r = 0; r < S; ++r) {
      if (s_ids[r] == tid) {
        const int pos = base + local++;
        perm[pos] = r;
        inverse[r] = pos;
        sorted_ids[pos] = tid;
      }
    }
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
skinny_gguf_route_stable_sm70(torch::Tensor ids, int64_t experts) {
  TORCH_CHECK(ids.is_cuda() && ids.dim() == 2 && ids.is_contiguous() &&
                  (ids.scalar_type() == at::kLong ||
                   ids.scalar_type() == at::kInt),
              "route: ids must be contiguous CUDA int32/int64 [T, topk]");
  const c10::cuda::CUDAGuard device_guard(ids.device());
  const int64_t T = ids.size(0), topk = ids.size(1);
  const int64_t S = T * topk, E = experts;
  TORCH_CHECK(E >= 1 && E <= 256, "route: experts must be in 1..256");
  TORCH_CHECK(S >= 1 && S <= 512, "route: slots must be in 1..512");
  TORCH_CHECK(topk >= 1 && topk <= 65535, "route: bad topk");
  const auto i32 = ids.options().dtype(torch::kInt);
  auto perm = torch::empty({S}, i32);
  auto inverse = torch::empty({S}, i32);
  auto offsets = torch::empty({E + 1}, i32);
  auto sorted_ids = torch::empty({S}, ids.options().dtype(torch::kLong));
  auto gids = torch::empty({S}, i32);
  auto goff = torch::empty({S + 1}, i32);
  auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH_ROUTE_STABLE(IdT)                                         \
  skinny_gguf_route_stable_kernel<IdT><<<1, 256, 0, stream>>>(         \
      ids.data_ptr<IdT>(), perm.data_ptr<int>(), inverse.data_ptr<int>(), \
      offsets.data_ptr<int>(), sorted_ids.data_ptr<int64_t>(),           \
      gids.data_ptr<int>(), goff.data_ptr<int>(), static_cast<int>(S),   \
      static_cast<int>(E))
  if (ids.scalar_type() == at::kLong) {
    LAUNCH_ROUTE_STABLE(int64_t);
  } else {
    LAUNCH_ROUTE_STABLE(int32_t);
  }
#undef LAUNCH_ROUTE_STABLE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {perm, inverse, offsets, sorted_ids, gids, goff};
}

// ---------------------------------------------------------------------------
// M2 v4: fused IQ4_XS gate+up+SiLU for the GGUF skinny MoE path.
// One CTA computes tile `tile` of BOTH gate and up (two QPN banks, two GGUF
// stats buffers) with the activation rows loaded once, then reduces the
// split-K partials across warps in shared memory and writes
// silu(half(gate)) * half(up) straight into `inter` (half rounding mirrors
// the engine's NVFP4 w13_silu kernel). Same slot contract as
// skinny_gguf_moe_qpn_sm70 (perm[s] is the original slot of sorted row s,
// x_slot_major reads routed rows). Requires K % 64 == 0, N_half % 32 == 0,
// (K/16) % SPLITK == 0; any S (multi-pass per 8 rows, like the QPN kernel).
// ---------------------------------------------------------------------------
template <int SPLITK>
__global__ __launch_bounds__(32 * SPLITK) void skinny_gguf_moe_qpn_w13_silu(
    const uint8_t* __restrict__ gcodes, const uint8_t* __restrict__ gstats,
    const uint8_t* __restrict__ ucodes, const uint8_t* __restrict__ ustats,
    const half* __restrict__ x, half* __restrict__ inter,
    const int* __restrict__ perm, const int* __restrict__ gids,
    const int* __restrict__ goff, int N_half, int K, int topk,
    int x_slot_major, int out_sorted,
    unsigned short* __restrict__ zero_out, int zero_n) {
  // v8: optional zeroing of the fused-down output buffer (runs before the
  // down kernel on the same stream, so its half2 atomics start from 0).
  if (zero_out != nullptr) {
    const int block_id = blockIdx.y * gridDim.x + blockIdx.x;
    int gid = block_id * blockDim.x + threadIdx.x;
    const int total = gridDim.x * gridDim.y * blockDim.x;
    for (int i = gid; i < zero_n; i += total) zero_out[i] = 0;
  }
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
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int G = K >> 4, Gq = G / SPLITK;
  const int g0 = warp * Gq;
  const int ntiles = N_half >> 5;
  const uint2* cbg = reinterpret_cast<const uint2*>(gcodes) +
                     ((size_t)e * ntiles + tile) * G * 32 + lane;
  const uint2* cbu = reinterpret_cast<const uint2*>(ucodes) +
                     ((size_t)e * ntiles + tile) * G * 32 + lane;
  const uint16_t* sbg = reinterpret_cast<const uint16_t*>(gstats) +
                        (size_t)e * (K >> 5) * N_half;
  const uint16_t* sbu = reinterpret_cast<const uint16_t*>(ustats) +
                        (size_t)e * (K >> 5) * N_half;
  const int scol = qp * 8 + r;

  for (int base = 0; base < cnt; base += 8) {
    const int rows = min(8, cnt - base);
    __syncthreads();  // previous pass done with slots / xrows / cs
    if (tid < 8) {
      const int m = tid;
      const int slot = m < rows ? perm[beg + base + m] : 0;
      slots[m] = slot;
      xrows[m] = x + (size_t)(x_slot_major ? slot : slot / topk) * K;
    }
    __syncthreads();
    float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float cu[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const half* xr = r < rows ? xrows[r] : nullptr;
    // v7: software-pipelined loads (next group's codes/scales issued before
    // the current group's dequant+MMA, same trick as the engine NVFP4 w13).
    uint2 qg_cur = __ldcs(cbg + (size_t)g0 * 32);
    uint2 qu_cur = __ldcs(cbu + (size_t)g0 * 32);
    // MODE 4 scales: canonical GGUF stats [K/32, N] int16 (FP16 bits).
    half svg_cur = __ushort_as_half(
        sbg[(size_t)(g0 >> 1) * N_half + tile * 32 + scol]);
    half svu_cur = __ushort_as_half(
        sbu[(size_t)(g0 >> 1) * N_half + tile * 32 + scol]);
#pragma unroll 2
    for (int g = g0; g < g0 + Gq; g++) {
      uint2 qg_nxt = make_uint2(0, 0), qu_nxt = make_uint2(0, 0);
      half svg_nxt = svg_cur, svu_nxt = svu_cur;
      if (g + 1 < g0 + Gq) {
        qg_nxt = __ldcs(cbg + (size_t)(g + 1) * 32);
        qu_nxt = __ldcs(cbu + (size_t)(g + 1) * 32);
        svg_nxt = __ushort_as_half(
            sbg[(size_t)((g + 1) >> 1) * N_half + tile * 32 + scol]);
        svu_nxt = __ushort_as_half(
            sbu[(size_t)((g + 1) >> 1) * N_half + tile * 32 + scol]);
      }
      uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
      if (xr) {
        a01 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16));
        a23 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16 + 8));
      }
      const half2 scg = __halves2half2(svg_cur, svg_cur);
      const half2 scu = __halves2half2(svu_cur, svu_cur);
      half2 bqg[8], bqu[8];
      dequant8_iq4nl(qg_cur.x, scg, bqg + 0);
      dequant8_iq4nl(qg_cur.y, scg, bqg + 4);
      dequant8_iq4nl(qu_cur.x, scu, bqu + 0);
      dequant8_iq4nl(qu_cur.y, scu, bqu + 4);
      const unsigned* Bg = reinterpret_cast<const unsigned*>(bqg);
      const unsigned* Bu = reinterpret_cast<const unsigned*>(bqu);
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
      SKINNY_MMA_8N8K4(cg, A0[0], A0[1], Bg[0], Bg[1]);
      SKINNY_MMA_8N8K4(cg, A0[2], A0[3], Bg[2], Bg[3]);
      SKINNY_MMA_8N8K4(cg, A1[0], A1[1], Bg[4], Bg[5]);
      SKINNY_MMA_8N8K4(cg, A1[2], A1[3], Bg[6], Bg[7]);
      SKINNY_MMA_8N8K4(cu, A0[0], A0[1], Bu[0], Bu[1]);
      SKINNY_MMA_8N8K4(cu, A0[2], A0[3], Bu[2], Bu[3]);
      SKINNY_MMA_8N8K4(cu, A1[0], A1[1], Bu[4], Bu[5]);
      SKINNY_MMA_8N8K4(cu, A1[2], A1[3], Bu[6], Bu[7]);
      qg_cur = qg_nxt;
      qu_cur = qu_nxt;
      svg_cur = svg_nxt;
      svu_cur = svu_nxt;
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[0][warp][row * 32 + qp * 8 + col] = cg[i];
      cs[1][warp][row * 32 + qp * 8 + col] = cu[i];
    }
    __syncthreads();
    for (int t = tid; t < 256; t += blockDim.x) {
      float vg = 0.f, vu = 0.f;
#pragma unroll
      for (int w = 0; w < SPLITK; w++) {
        vg += cs[0][w][t];
        vu += cs[1][w][t];
      }
      const int row = t >> 5, col = t & 31;
      if (row < rows) {
        // Round through half exactly like the engine's NVFP4 w13_silu kernel:
        // the two projections are FP16 outputs of the QPN matmuls.
        const float gf = __half2float(__float2half_rn(vg));
        const float uf = __half2float(__float2half_rn(vu));
        // out_sorted: write sorted row (beg+base+row) so the next consumer
        // (down / canonical bank) gets rows in expert-grouped order without
        // a separate gather.
        const int out_row = out_sorted ? (beg + base + row) : slots[row];
        inter[(size_t)out_row * N_half + (size_t)tile * 32 + col] =
            __float2half_rn(__fdividef(gf, 1.0f + __expf(-gf)) * uf);
      }
    }
  }
}

void skinny_gguf_moe_qpn_w13_silu_sm70(
    torch::Tensor x, torch::Tensor gcodes, torch::Tensor gstats,
    torch::Tensor ucodes, torch::Tensor ustats, torch::Tensor perm,
    torch::Tensor gids, torch::Tensor goff, int64_t topk,
    torch::Tensor inter, bool x_slot_major, int64_t num_tokens,
    int64_t splitk, bool out_sorted,
    c10::optional<torch::Tensor> zero_out) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(x.device());
  TORCH_CHECK(x.dim() == 2 && inter.dim() == 2,
              "w13_silu: x and inter must be matrices");
  for (const auto& tensor :
       {gcodes, gstats, ucodes, ustats, perm, gids, goff, inter}) {
    TORCH_CHECK(tensor.device() == x.device(),
                "w13_silu: all tensors must share a device");
  }
  TORCH_CHECK(gcodes.is_cuda() && gcodes.dtype() == torch::kUInt8 &&
                  gcodes.is_contiguous() &&
                  ucodes.is_cuda() && ucodes.dtype() == torch::kUInt8 &&
                  ucodes.is_contiguous() &&
                  gstats.is_cuda() && gstats.dtype() == torch::kUInt8 &&
                  gstats.is_contiguous() &&
                  ustats.is_cuda() && ustats.dtype() == torch::kUInt8 &&
                  ustats.is_contiguous(),
              "w13_silu: qpn codes/stats must be contiguous uint8");
  TORCH_CHECK(perm.is_cuda() && perm.dtype() == torch::kInt &&
                  perm.is_contiguous() &&
                  gids.is_cuda() && gids.dtype() == torch::kInt &&
                  gids.is_contiguous() && goff.is_cuda() &&
                  goff.dtype() == torch::kInt && goff.is_contiguous(),
              "w13_silu: routing tensors must be contiguous int32");
  TORCH_CHECK(inter.is_cuda() && inter.dtype() == torch::kHalf &&
                  inter.is_contiguous(),
              "w13_silu: inter must be contiguous CUDA fp16");
  TORCH_CHECK(splitk == 4 || splitk == 8 || splitk == 16,
              "w13_silu: splitk in {4, 8, 16}");
  const int64_t T = num_tokens, K = x.size(1);
  const int64_t N_half = inter.size(1);
  const int64_t S = T * topk;
  TORCH_CHECK(num_tokens > 0 && topk > 0 && topk <= 65535);
  TORCH_CHECK(x.size(0) == (x_slot_major ? S : T), "w13_silu: x rows mismatch");
  TORCH_CHECK(inter.size(0) == S, "w13_silu: inter rows mismatch");
  TORCH_CHECK(K % 64 == 0 && (K / 16) % splitk == 0 && N_half % 32 == 0,
              "w13_silu: K % 64, (K/16) % splitk and N % 32 required");
  const int64_t E = gstats.numel() / (N_half * (K >> 4));
  TORCH_CHECK(E > 0 && gstats.numel() == E * N_half * (K >> 4) &&
                  ustats.numel() == E * N_half * (K >> 4) &&
                  gcodes.numel() == E * N_half * (K >> 1) &&
                  ucodes.numel() == E * N_half * (K >> 1),
              "w13_silu: codes/stats sizes disagree with E x N_half x K");
  TORCH_CHECK(gids.size(0) >= std::min<int64_t>(S, E) &&
                  goff.size(0) == S + 1 && perm.size(0) == S,
              "w13_silu: compact routing size");
  TORCH_CHECK(S <= 65535, "w13_silu: slots exceed the CUDA grid y limit");
  const dim3 grid((unsigned)(N_half / 32), (unsigned)S);
  auto stream = at::cuda::getCurrentCUDAStream();
  unsigned short* zero_ptr = nullptr;
  int zero_n = 0;
  if (zero_out.has_value()) {
    auto& zt = zero_out.value();
    TORCH_CHECK(zt.is_cuda() && zt.device() == x.device() &&
                    zt.dtype() == torch::kHalf && zt.is_contiguous() &&
                    zt.numel() <= (int64_t)1 << 30,
                "w13_silu: zero_out must be contiguous CUDA fp16");
    zero_ptr = reinterpret_cast<unsigned short*>(zt.data_ptr<at::Half>());
    zero_n = (int)zt.numel();
  }
#define LAUNCH_W13_SILU(SPv)                                                \
  skinny_gguf_moe_qpn_w13_silu<SPv><<<grid, dim3(32 * SPv), 0, stream>>>(  \
      gcodes.data_ptr<uint8_t>(), gstats.data_ptr<uint8_t>(),               \
      ucodes.data_ptr<uint8_t>(), ustats.data_ptr<uint8_t>(),               \
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),                \
      reinterpret_cast<half*>(inter.data_ptr<at::Half>()),                  \
      perm.data_ptr<int>(), gids.data_ptr<int>(), goff.data_ptr<int>(),     \
      (int)N_half, (int)K, (int)topk, x_slot_major ? 1 : 0,                 \
      out_sorted ? 1 : 0, zero_ptr, zero_n)
  if (splitk == 16) {
    LAUNCH_W13_SILU(16);
  } else if (splitk == 8) {
    LAUNCH_W13_SILU(8);
  } else {
    LAUNCH_W13_SILU(4);
  }
#undef LAUNCH_W13_SILU
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// M2 v6: GGUF affine 4-bit (Q4_K down) skinny decode kernel.
// Same QPN code layout and slot contract as skinny_gguf_moe_qpn_sm70 (perm /
// x_slot_major / compressed gids+goff), but the stats buffer is
// [E][K/32][N] of half2 (scale, min) in FP16 and the dequant is
//   value = nibble * scale + min      (nibble j at bits 4j of the word;
//   min is the additive (negative) bias of AffineGGUFProjection)
// out[i] = half2(nibble i, nibble i+4), the same pairing as
// dequant8_iq4nl/dequant8_tm so the QPN prepack applies unchanged.
// Requires K % 64 == 0, N % 32 == 0, (K/16) % SPLITK == 0.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dequant8_affine4(unsigned q, half2 sc2,
                                                 half2 mn2, half2 out[4]) {
  const uint32_t e = q & 0x0F0F0F0Fu;         // bytes: n0, n2, n4, n6
  const uint32_t o = (q >> 4) & 0x0F0F0F0Fu;  // bytes: n1, n3, n5, n7
  const uint32_t cc = 0x64646464u;            // 0x64 = high byte of fp16 1024
  const uint32_t bias = 0x64006400u;          // fp16 1024
  const half2 b2 = *reinterpret_cast<const half2*>(&bias);
  uint32_t h;
  half2 v;
  h = __byte_perm(e, cc, 0x4240u);  // (n0, n4) as fp16(1024 + n)
  v = __hsub2(*reinterpret_cast<const half2*>(&h), b2);
  out[0] = __hadd2(__hmul2(v, sc2), mn2);
  h = __byte_perm(o, cc, 0x4240u);  // (n1, n5)
  v = __hsub2(*reinterpret_cast<const half2*>(&h), b2);
  out[1] = __hadd2(__hmul2(v, sc2), mn2);
  h = __byte_perm(e, cc, 0x4341u);  // (n2, n6)
  v = __hsub2(*reinterpret_cast<const half2*>(&h), b2);
  out[2] = __hadd2(__hmul2(v, sc2), mn2);
  h = __byte_perm(o, cc, 0x4341u);  // (n3, n7)
  v = __hsub2(*reinterpret_cast<const half2*>(&h), b2);
  out[3] = __hadd2(__hmul2(v, sc2), mn2);
}

template <int SPLITK>
__global__ __launch_bounds__(32 * SPLITK) void skinny_gguf_moe_qpn_affine(
    const uint8_t* __restrict__ qcodes, const int* __restrict__ qscales,
    const half* __restrict__ x, half* __restrict__ y_slots,
    const int* __restrict__ perm, const int* __restrict__ gids,
    const int* __restrict__ goff, int N, int K, int topk, int x_slot_major) {
  __shared__ int slots[8];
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
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int G = K >> 4, Gq = G / SPLITK;
  const int g0 = warp * Gq;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    ((size_t)e * (N >> 5) + tile) * G * 32 + lane;
  const half2* sbh = reinterpret_cast<const half2*>(qscales) +
                     (size_t)e * (K >> 5) * N;
  const int scol = qp * 8 + r;

  for (int base = 0; base < cnt; base += 8) {
    const int rows = min(8, cnt - base);
    __syncthreads();  // previous pass done with slots / xrows / cs
    if (tid < 8) {
      const int m = tid;
      const int slot = m < rows ? perm[beg + base + m] : 0;
      slots[m] = slot;
      xrows[m] = x + (size_t)(x_slot_major ? slot : slot / topk) * K;
    }
    __syncthreads();
    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const half* xr = r < rows ? xrows[r] : nullptr;
#pragma unroll 4
    for (int g = g0; g < g0 + Gq; g++) {
      const uint2 q2 = __ldcs(cb + (size_t)g * 32);
      const half2 scmn = sbh[(size_t)(g >> 1) * N + tile * 32 + scol];
      const half2 sc2 = __low2half2(scmn);
      const half2 mn2 = __high2half2(scmn);
      half2 bq[8];
      dequant8_affine4(q2.x, sc2, mn2, bq + 0);
      dequant8_affine4(q2.y, sc2, mn2, bq + 4);
      const unsigned* B = reinterpret_cast<const unsigned*>(bq);
      uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
      if (xr) {
        a01 = *reinterpret_cast<const uint4*>(xr + g * 16);
        a23 = *reinterpret_cast<const uint4*>(xr + g * 16 + 8);
      }
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
      SKINNY_MMA_8N8K4(c, A0[0], A0[1], B[0], B[1]);
      SKINNY_MMA_8N8K4(c, A0[2], A0[3], B[2], B[3]);
      SKINNY_MMA_8N8K4(c, A1[0], A1[1], B[4], B[5]);
      SKINNY_MMA_8N8K4(c, A1[2], A1[3], B[6], B[7]);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[warp][row * 32 + qp * 8 + col] = c[i];
    }
    __syncthreads();
    for (int t = tid; t < 256; t += blockDim.x) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < SPLITK; w++) v += cs[w][t];
      const int row = t >> 5, col = t & 31;
      if (row < rows)
        y_slots[(size_t)slots[row] * N + (size_t)tile * 32 + col] =
            __float2half(v);
    }
  }
}

void skinny_gguf_moe_qpn_affine_sm70(
    torch::Tensor x, torch::Tensor qcodes, torch::Tensor qscales,
    torch::Tensor perm, torch::Tensor gids, torch::Tensor goff,
    int64_t topk, torch::Tensor y_slots, bool x_slot_major,
    int64_t num_tokens, int64_t splitk) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(x.device());
  TORCH_CHECK(x.dim() == 2 && y_slots.dim() == 2,
              "affine: x and output must be matrices");
  for (const auto& tensor : {qcodes, qscales, perm, gids, goff, y_slots}) {
    TORCH_CHECK(tensor.device() == x.device(),
                "affine: all tensors must share a device");
  }
  TORCH_CHECK(qcodes.is_cuda() && qcodes.dtype() == torch::kUInt8 &&
                  qcodes.is_contiguous(),
              "affine: qpn codes must be contiguous uint8");
  TORCH_CHECK(qscales.is_cuda() && qscales.dtype() == torch::kInt &&
                  qscales.is_contiguous(),
              "affine: half2 (scale,min) stats must be contiguous int32");
  TORCH_CHECK(perm.is_cuda() && perm.dtype() == torch::kInt &&
                  perm.is_contiguous() && gids.is_cuda() &&
                  gids.dtype() == torch::kInt && gids.is_contiguous() &&
                  goff.is_cuda() && goff.dtype() == torch::kInt &&
                  goff.is_contiguous(),
              "affine: routing tensors must be contiguous int32");
  TORCH_CHECK(y_slots.is_cuda() && y_slots.dtype() == torch::kHalf &&
                  y_slots.is_contiguous(),
              "affine: output must be contiguous CUDA fp16");
  TORCH_CHECK(splitk == 4 || splitk == 8, "affine: splitk in {4, 8}");
  const int64_t T = num_tokens, K = x.size(1), N = y_slots.size(1);
  const int64_t S = T * topk;
  TORCH_CHECK(num_tokens > 0 && topk > 0 && topk <= 65535);
  TORCH_CHECK(x.size(0) == (x_slot_major ? S : T), "affine: x rows mismatch");
  TORCH_CHECK(y_slots.size(0) == S, "affine: output rows mismatch");
  TORCH_CHECK(K % 64 == 0 && (K / 16) % splitk == 0 && N % 32 == 0,
              "affine: K % 64, (K/16) % splitk and N % 32 required");
  const int64_t E = qscales.numel() / ((K >> 5) * N);
  TORCH_CHECK(E > 0 && qscales.numel() == E * (K >> 5) * N &&
                  qcodes.numel() == E * N * (K >> 1),
              "affine: codes/stats sizes disagree with E x N x K");
  TORCH_CHECK(perm.size(0) == S && gids.size(0) >= std::min<int64_t>(S, E) &&
                  goff.size(0) == S + 1,
              "affine: compact routing size");
  TORCH_CHECK(S <= 65535, "affine: slots exceed the CUDA grid y limit");
  const dim3 grid((unsigned)(N / 32), (unsigned)S);
  auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH_QPN_AFFINE(SPv)                                             \
  skinny_gguf_moe_qpn_affine<SPv><<<grid, dim3(32 * SPv), 0, stream>>>(   \
      qcodes.data_ptr<uint8_t>(), qscales.data_ptr<int>(),                 \
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),               \
      reinterpret_cast<half*>(y_slots.data_ptr<at::Half>()),               \
      perm.data_ptr<int>(), gids.data_ptr<int>(), goff.data_ptr<int>(),    \
      (int)N, (int)K, (int)topk, x_slot_major ? 1 : 0)
  if (splitk == 8) {
    LAUNCH_QPN_AFFINE(8);
  } else {
    LAUNCH_QPN_AFFINE(4);
  }
#undef LAUNCH_QPN_AFFINE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// v8: fused affine down + weighted unroute (1CatRT-style: no y_slots / no
// separate unroute kernel). Grouped-by-expert MMA as before, but the epilogue
// multiplies each sorted row by topk_weights[perm[s]] and half2-atomicAdds it
// into the token-major output [T, N], which the w13 kernel above zeroes.
// perm maps sorted position -> original slot (slot / topk = token).
// ---------------------------------------------------------------------------
template <int SPLITK>
__global__ __launch_bounds__(32 * SPLITK) void skinny_gguf_moe_qpn_affine_fused(
    const uint8_t* __restrict__ qcodes, const int* __restrict__ qscales,
    const half* __restrict__ x, half* __restrict__ y_out,
    const int* __restrict__ perm, const int* __restrict__ gids,
    const int* __restrict__ goff, const float* __restrict__ topk_w,
    int N, int K, int topk) {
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
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int G = K >> 4, Gq = G / SPLITK;
  const int g0 = warp * Gq;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    ((size_t)e * (N >> 5) + tile) * G * 32 + lane;
  const half2* sbh = reinterpret_cast<const half2*>(qscales) +
                     (size_t)e * (K >> 5) * N;
  const int scol = qp * 8 + r;

  for (int base = 0; base < cnt; base += 8) {
    const int rows = min(8, cnt - base);
    if (base > 0) __syncthreads();  // previous pass done with cs
    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    // x is sorted-order hidden: row s = beg + base + r
    const half* xr = r < rows ? x + (size_t)(beg + base + r) * K : nullptr;
#pragma unroll 4
    for (int g = g0; g < g0 + Gq; g++) {
      const uint2 q2 = __ldcs(cb + (size_t)g * 32);
      const half2 scmn = sbh[(size_t)(g >> 1) * N + tile * 32 + scol];
      const half2 sc2 = __low2half2(scmn);
      const half2 mn2 = __high2half2(scmn);
      half2 bq[8];
      dequant8_affine4(q2.x, sc2, mn2, bq + 0);
      dequant8_affine4(q2.y, sc2, mn2, bq + 4);
      const unsigned* B = reinterpret_cast<const unsigned*>(bq);
      uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
      if (xr) {
        a01 = *reinterpret_cast<const uint4*>(xr + g * 16);
        a23 = *reinterpret_cast<const uint4*>(xr + g * 16 + 8);
      }
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
      SKINNY_MMA_8N8K4(c, A0[0], A0[1], B[0], B[1]);
      SKINNY_MMA_8N8K4(c, A0[2], A0[3], B[2], B[3]);
      SKINNY_MMA_8N8K4(c, A1[0], A1[1], B[4], B[5]);
      SKINNY_MMA_8N8K4(c, A1[2], A1[3], B[6], B[7]);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[warp][row * 32 + qp * 8 + col] = c[i];
    }
    __syncthreads();
    // 128 col-pairs (8 rows x 16 pairs of 2 cols) per pass.
    for (int t = tid; t < 128; t += blockDim.x) {
      const int row = t >> 4, cp = t & 15;
      if (row < rows) {
        float v0 = 0.f, v1 = 0.f;
        const int idx = row * 32 + cp * 2;
#pragma unroll
        for (int w = 0; w < SPLITK; w++) {
          v0 += cs[w][idx];
          v1 += cs[w][idx + 1];
        }
        const int slot = perm[beg + base + row];
        const float wt = topk_w[slot];
        const int tok = slot / topk;
        const half2 hv = __floats2half2_rn(v0 * wt, v1 * wt);
        atomicAdd(reinterpret_cast<__half2*>(
                      y_out + (size_t)tok * N + (size_t)tile * 32 + cp * 2),
                  hv);
      }
    }
  }
}

void skinny_gguf_moe_qpn_affine_fused_sm70(
    torch::Tensor x, torch::Tensor qcodes, torch::Tensor qscales,
    torch::Tensor perm, torch::Tensor gids, torch::Tensor goff, int64_t topk,
    torch::Tensor topk_w, torch::Tensor y_out, int64_t num_tokens,
    int64_t splitk) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(x.device());
  TORCH_CHECK(x.dim() == 2 && y_out.dim() == 2,
              "affine_fused: x and output must be matrices");
  for (const auto& tensor :
       {qcodes, qscales, perm, gids, goff, topk_w, y_out}) {
    TORCH_CHECK(tensor.device() == x.device(),
                "affine_fused: all tensors must share a device");
  }
  TORCH_CHECK(qcodes.is_cuda() && qcodes.dtype() == torch::kUInt8 &&
                  qcodes.is_contiguous() &&
                  qscales.is_cuda() && qscales.dtype() == torch::kInt &&
                  qscales.is_contiguous(),
              "affine_fused: qpn codes/scales dtype");
  TORCH_CHECK(perm.is_cuda() && perm.dtype() == torch::kInt &&
                  perm.is_contiguous() && gids.is_cuda() &&
                  gids.dtype() == torch::kInt && gids.is_contiguous() &&
                  goff.is_cuda() && goff.dtype() == torch::kInt &&
                  goff.is_contiguous() && topk_w.is_cuda() &&
                  topk_w.dtype() == torch::kFloat && topk_w.is_contiguous(),
              "affine_fused: routing tensors must be contiguous int32/fp32");
  TORCH_CHECK(y_out.is_cuda() && y_out.dtype() == torch::kHalf &&
                  y_out.is_contiguous(),
              "affine_fused: output must be contiguous CUDA fp16");
  TORCH_CHECK(splitk == 4 || splitk == 8,
              "affine_fused: splitk in {4, 8}");
  const int64_t T = num_tokens, K = x.size(1), N = y_out.size(1);
  const int64_t S = T * topk;
  TORCH_CHECK(num_tokens > 0 && topk > 0 && topk <= 65535);
  TORCH_CHECK(x.size(0) == S && y_out.size(0) == T,
              "affine_fused: x/output rows mismatch");
  TORCH_CHECK(topk_w.numel() >= S, "affine_fused: topk_w too short");
  TORCH_CHECK(K % 64 == 0 && (K / 16) % splitk == 0 && N % 32 == 0,
              "affine_fused: K % 64, (K/16) % splitk and N % 32 required");
  const int64_t E = qscales.numel() / ((K >> 5) * N);
  TORCH_CHECK(E > 0 && qscales.numel() == E * (K >> 5) * N &&
                  qcodes.numel() == E * N * (K >> 1),
              "affine_fused: codes/stats sizes disagree with E x N x K");
  TORCH_CHECK(perm.size(0) == S && gids.size(0) >= std::min<int64_t>(S, E) &&
                  goff.size(0) == S + 1,
              "affine_fused: compact routing size");
  TORCH_CHECK(S <= 65535, "affine_fused: slots exceed the CUDA grid y limit");
  const dim3 grid((unsigned)(N / 32), (unsigned)S);
  auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH_QPN_AFFINE_FUSED(SPv)                                        \
  skinny_gguf_moe_qpn_affine_fused<SPv><<<grid, dim3(32 * SPv), 0, stream>>>( \
      qcodes.data_ptr<uint8_t>(), qscales.data_ptr<int>(),                  \
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),                \
      reinterpret_cast<half*>(y_out.data_ptr<at::Half>()),                  \
      perm.data_ptr<int>(), gids.data_ptr<int>(), goff.data_ptr<int>(),     \
      topk_w.data_ptr<float>(), (int)N, (int)K, (int)topk)
  if (splitk == 8) {
    LAUNCH_QPN_AFFINE_FUSED(8);
  } else {
    LAUNCH_QPN_AFFINE_FUSED(4);
  }
#undef LAUNCH_QPN_AFFINE_FUSED
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void skinny_gguf_moe_qpn_prefill_sm70(
    torch::Tensor output, torch::Tensor x, torch::Tensor topk_ids,
    torch::Tensor topk_weights, torch::Tensor g_codes, torch::Tensor g_stats,
    torch::Tensor u_codes, torch::Tensor u_stats, torch::Tensor d_codes,
    torch::Tensor d_scales, int64_t num_experts);

namespace gguf_skinny_lattice_pf {
void skinny_gguf_moe_lattice_prefill_sm70(
    torch::Tensor output, torch::Tensor x, torch::Tensor topk_ids,
    torch::Tensor topk_weights, torch::Tensor gweights, torch::Tensor gstats,
    torch::Tensor uweights, torch::Tensor ustats, torch::Tensor dweights,
    torch::Tensor dstats, int64_t num_experts, int64_t source_type,
    int64_t down_type);
void skinny_gguf_moe_lattice_prefill_qpn_down_sm70(
    torch::Tensor output, torch::Tensor x, torch::Tensor topk_ids,
    torch::Tensor topk_weights, torch::Tensor gweights, torch::Tensor gstats,
    torch::Tensor uweights, torch::Tensor ustats, torch::Tensor dqpn_codes,
    torch::Tensor dqpn_scales, int64_t num_experts, int64_t source_type);
}  // namespace gguf_skinny_lattice_pf

#include "skinny_gguf_hc_sm70.cuh"
#include "skinny_gguf_q6k_sm70.cuh"
#include "skinny_gguf_q6k_hmma_sm70.cuh"
#include "skinny_gguf_affine_wmma_sm70.cuh"
#include "skinny_gguf_affine_sm70.cuh"
#include "skinny_gguf_affine_q8dp4a_sm70.cuh"
#include "skinny_gguf_qsa_prep_sm70.cuh"
#include "skinny_gguf_router_plan_sm70.cuh"
#include "skinny_gguf_lattice_sm70.cuh"


// Fused E=256/K=8 router top-k + stable route plan + ids/source outputs.
void skinny_gguf_router_e256_k8_plan_sm70(
    torch::Tensor logits, torch::Tensor weights, torch::Tensor ids,
    torch::Tensor source, torch::Tensor perm, torch::Tensor gids,
    torch::Tensor goff) {
  const c10::cuda::CUDAGuard guard(logits.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kHalf &&
                  logits.is_contiguous() && logits.dim() == 2 &&
                  logits.size(0) >= 1 && logits.size(0) <= 8 &&
                  logits.size(1) == 256 &&
                  reinterpret_cast<uintptr_t>(logits.data_ptr()) % 8 == 0,
              "router plan: logits must be 8B-aligned fp16 [1..8,256]");
  const int m = static_cast<int>(logits.size(0));
  const int num_slots = m * 8;
  auto chk = [&](const torch::Tensor& t, at::ScalarType ty, int64_t n,
                 const char* name) {
    TORCH_CHECK(t.is_cuda() && t.device() == logits.device() &&
                    t.scalar_type() == ty && t.is_contiguous() &&
                    t.numel() == n,
                "router plan: bad ", name);
  };
  chk(weights, at::kFloat, (int64_t)m * 8, "weights");
  chk(ids, at::kInt, (int64_t)m * 8, "ids");
  chk(source, at::kInt, (int64_t)m * 8, "source");
  chk(perm, at::kInt, num_slots, "perm");
  chk(gids, at::kInt, num_slots, "gids");
  chk(goff, at::kInt, num_slots + 1, "goff");
  auto stream = at::cuda::getCurrentCUDAStream();
  gguf_skinny_router_sm70::router_e256_k8_plan_kernel<true><<<1, 256, 0, stream>>>(
      reinterpret_cast<const half*>(logits.data_ptr()),
      weights.data_ptr<float>(), ids.data_ptr<int>(), source.data_ptr<int>(),
      perm.data_ptr<int>(), gids.data_ptr<int>(), goff.data_ptr<int>(),
      ids.data_ptr<int>(), source.data_ptr<int>(), m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Standalone GGUF skinny extension: registers the IQ4-capable grouped QPN
// entry (no clash with the engine's _C) and the M2 v3 stable route kernel.
TORCH_LIBRARY_FRAGMENT(TORCH_EXTENSION_NAME, m) {
  m.def("skinny_gguf_moe_qpn_sm70(Tensor x, Tensor qcodes, Tensor qscales, "
        "Tensor gscales, Tensor perm, Tensor gids, Tensor goff, int topk, "
        "Tensor(a!) y_slots, bool x_slot_major, int num_tokens, int splitk, "
        "int nacc, int scale_mode) -> ()");
  m.def("skinny_gguf_route_stable_sm70(Tensor ids, int experts) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
  m.def("skinny_gguf_moe_qpn_w13_silu_sm70(Tensor x, Tensor gcodes, "
        "Tensor gstats, Tensor ucodes, Tensor ustats, Tensor perm, "
        "Tensor gids, Tensor goff, int topk, Tensor(a!) inter, "
        "bool x_slot_major, int num_tokens, int splitk, bool out_sorted, "
        "Tensor(a!)? zero_out) "
        "-> ()");
  m.def("skinny_gguf_moe_qpn_affine_sm70(Tensor x, Tensor qcodes, "
        "Tensor qscales, Tensor perm, Tensor gids, Tensor goff, int topk, "
        "Tensor(a!) y_slots, bool x_slot_major, int num_tokens, int splitk) "
        "-> ()");
  m.def("skinny_gguf_moe_qpn_affine_fused_sm70(Tensor x, Tensor qcodes, "
        "Tensor qscales, Tensor perm, Tensor gids, Tensor goff, int topk, "
        "Tensor topk_w, Tensor(a!) y_out, int num_tokens, int splitk) "
        "-> ()");
  m.def("skinny_gguf_router_e256_k8_plan_sm70(Tensor logits, "
        "Tensor(a!) weights, Tensor(b!) ids, Tensor(c!) source, "
        "Tensor(d!) perm, Tensor(e!) gids, Tensor(f!) goff) -> ()");
  m.def("skinny_gguf_moe_qpn_prefill_sm70(Tensor(a!) output, Tensor x, "
        "Tensor topk_ids, Tensor topk_weights, Tensor g_codes, "
        "Tensor g_stats, Tensor u_codes, Tensor u_stats, Tensor d_codes, "
        "Tensor d_scales, int num_experts) -> ()");
  m.def("skinny_gguf_moe_lattice_w13_silu_sm70(Tensor x, Tensor gweights, "
        "Tensor gstats, Tensor uweights, Tensor ustats, Tensor perm, "
        "Tensor gids, Tensor goff, int topk, Tensor(a!) inter, "
        "bool x_slot_major, int num_tokens, int splitk, bool out_sorted, "
        "int source_type) -> ()");
  m.def("skinny_gguf_moe_lattice_down_sm70(Tensor x, Tensor weights, "
        "Tensor stats, Tensor gids, Tensor goff, Tensor(a!) out, int splitk, "
        "int source_type) -> ()");
  m.def("skinny_gguf_moe_lattice_prefill_sm70(Tensor(a!) out, Tensor x, "
        "Tensor topk_ids, Tensor topk_weights, Tensor gweights, "
        "Tensor gstats, Tensor uweights, Tensor ustats, Tensor dweights, "
        "Tensor dstats, int num_experts, int source_type, int down_type) "
        "-> ()");
  m.def("skinny_gguf_moe_lattice_prefill_qpn_down_sm70(Tensor(a!) out, "
        "Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor gweights, "
        "Tensor gstats, Tensor uweights, Tensor ustats, Tensor dqpn_codes, "
        "Tensor dqpn_scales, int num_experts, int source_type) -> ()");
  m.def("skinny_gguf_hc_down_silu_inject_sm70(Tensor xn, Tensor down_w, "
        "bool use_combine) -> (Tensor, Tensor)");
  m.def("skinny_gguf_hc_up_gate_mix_sm70(Tensor xn, Tensor lora, "
        "Tensor up_w) -> Tensor");
  m.def("skinny_gguf_q6k_gemv_sm70(Tensor x, Tensor raw) -> Tensor");
  m.def("skinny_gguf_q6k_top1_sm70(Tensor x, Tensor raw, int vocab_start, "
        "int valid_rows) -> (Tensor, Tensor)");
  m.def("skinny_gguf_q6k_hmma_gemv_sm70(Tensor x, Tensor raw) -> Tensor");
  m.def("skinny_gguf_affine_wmma_sm70(Tensor x, Tensor codes, Tensor stats, int bits, "
        "int group, int logical_n) -> Tensor");
  m.def("skinny_gguf_affine_wmma_out_sm70(Tensor out, Tensor x, Tensor codes, Tensor stats, "
        "int bits, int group) -> ()");
  m.def("skinny_gguf_hc_down_wmma_sm70(Tensor xn, Tensor down_w, bool use_combine) "
        "-> (Tensor, Tensor)");
  m.def("skinny_gguf_hc_up_wmma_sm70(Tensor xn, Tensor lora, Tensor up_w) -> Tensor");
  m.def("skinny_gguf_affine_gemv_out_sm70(Tensor out, Tensor x, Tensor codes, "
        "Tensor stats, int bits, int group_size) -> ()");
  m.def("skinny_gguf_affine_q8dp4a_m5_sm70(Tensor x, Tensor codes, Tensor stats, "
        "int bits, int group_size, int logical_n) -> Tensor");
  m.def("skinny_gguf_affine_q8dp4a_m5_out_sm70(Tensor out, Tensor x, "
        "Tensor codes, Tensor stats, int bits, int group_size) -> ()");
  m.def("skinny_gguf_affine_q5dp4a_m5_sm70(Tensor x, Tensor codes, Tensor stats, "
        "int bits, int group_size, int logical_n) -> Tensor");
  m.def("skinny_gguf_affine_q5dp4a_m5_out_sm70(Tensor out, Tensor x, "
        "Tensor codes, Tensor stats, int bits, int group_size) -> ()");
  m.def("skinny_gguf_qsa_prep_int8_sm70(Tensor qkv, Tensor positions, "
        "Tensor cos_sin, Tensor qw, Tensor kw, float eps, Tensor(a!) query, "
        "Tensor(b!) kc, Tensor(c!) vc, Tensor(d!) kscale, Tensor(e!) vscale, "
        "Tensor slot_map, int mrope_h, int mrope_w) -> ()");
}
TORCH_LIBRARY_IMPL(TORCH_EXTENSION_NAME, CUDA, m) {
  m.impl("skinny_gguf_moe_qpn_sm70", &skinny_gguf_moe_qpn_sm70);
  m.impl("skinny_gguf_route_stable_sm70", &skinny_gguf_route_stable_sm70);
  m.impl("skinny_gguf_moe_qpn_w13_silu_sm70",
         &skinny_gguf_moe_qpn_w13_silu_sm70);
  m.impl("skinny_gguf_moe_qpn_affine_sm70",
         &skinny_gguf_moe_qpn_affine_sm70);
  m.impl("skinny_gguf_moe_qpn_affine_fused_sm70",
         &skinny_gguf_moe_qpn_affine_fused_sm70);
  m.impl("skinny_gguf_router_e256_k8_plan_sm70",
         &skinny_gguf_router_e256_k8_plan_sm70);
  m.impl("skinny_gguf_moe_qpn_prefill_sm70",
         &skinny_gguf_moe_qpn_prefill_sm70);
  m.impl("skinny_gguf_moe_lattice_w13_silu_sm70",
         &gguf_skinny_lattice_sm70::skinny_gguf_moe_lattice_w13_silu_sm70);
  m.impl("skinny_gguf_moe_lattice_down_sm70",
         &gguf_skinny_lattice_sm70::skinny_gguf_moe_lattice_down_sm70);
  m.impl("skinny_gguf_moe_lattice_prefill_sm70",
         &gguf_skinny_lattice_pf::skinny_gguf_moe_lattice_prefill_sm70);
  m.impl("skinny_gguf_moe_lattice_prefill_qpn_down_sm70",
         &gguf_skinny_lattice_pf::skinny_gguf_moe_lattice_prefill_qpn_down_sm70);
  m.impl("skinny_gguf_hc_down_silu_inject_sm70",
         &gguf_skinny_hc_sm70::skinny_gguf_hc_down_silu_inject_sm70);
  m.impl("skinny_gguf_hc_up_gate_mix_sm70",
         &gguf_skinny_hc_sm70::skinny_gguf_hc_up_gate_mix_sm70);
  m.impl("skinny_gguf_q6k_gemv_sm70",
         &gguf_skinny_q6k_sm70::skinny_gguf_q6k_gemv_sm70);
  m.impl("skinny_gguf_q6k_top1_sm70",
         &gguf_skinny_q6k_sm70::skinny_gguf_q6k_top1_sm70);
  m.impl("skinny_gguf_q6k_hmma_gemv_sm70",
         &gguf_skinny_q6k_hmma_sm70::skinny_gguf_q6k_hmma_gemv_sm70);
  m.impl("skinny_gguf_affine_wmma_sm70",
         &gguf_skinny_affine_wmma_sm70::skinny_gguf_affine_wmma_sm70);
  m.impl("skinny_gguf_affine_wmma_out_sm70",
         &gguf_skinny_affine_wmma_sm70::skinny_gguf_affine_wmma_out_sm70);
  m.impl("skinny_gguf_hc_down_wmma_sm70",
         &gguf_skinny_hc_sm70::skinny_gguf_hc_down_wmma_sm70);
  m.impl("skinny_gguf_hc_up_wmma_sm70",
         &gguf_skinny_hc_sm70::skinny_gguf_hc_up_wmma_sm70);
  m.impl("skinny_gguf_affine_gemv_out_sm70",
         &gguf_skinny_affine_sm70::skinny_gguf_affine_gemv_out_sm70);
  m.impl("skinny_gguf_affine_q8dp4a_m5_sm70",
         &gguf_skinny_affine_q8dp4a_sm70::skinny_gguf_affine_q8dp4a_m5_sm70);
  m.impl("skinny_gguf_affine_q8dp4a_m5_out_sm70",
         &gguf_skinny_affine_q8dp4a_sm70::skinny_gguf_affine_q8dp4a_m5_out_sm70);
  m.impl("skinny_gguf_affine_q5dp4a_m5_sm70",
         &gguf_skinny_affine_q8dp4a_sm70::skinny_gguf_affine_q5dp4a_m5_sm70);
  m.impl("skinny_gguf_affine_q5dp4a_m5_out_sm70",
         &gguf_skinny_affine_q8dp4a_sm70::skinny_gguf_affine_q5dp4a_m5_out_sm70);
  m.impl("skinny_gguf_qsa_prep_int8_sm70",
         &gguf_skinny_qsa_prep_sm70::skinny_gguf_qsa_prep_int8_sm70);
}

// ---------------------------------------------------------------------------
// High-throughput BM=64 flat M-tile NVFP4/MXFP4 MoE prefill kernels (SM70)
// operating directly on the QPN-prepacked weight layout (zero weight copy,
// zero split-K, fused W13+SwiGLU, L2-resident FP32 atomicAdd W2 + finalize).
// Works across TP1/TP2/TP4 for any K % 32 == 0, inter % 32 == 0, N % 32 == 0.
// ---------------------------------------------------------------------------
namespace {

constexpr int kQpnPfTileM = 64;

template <typename IdxT>
__global__ __launch_bounds__(256) void qpn_pf_hist_kernel(
    const IdxT* __restrict__ topk_ids, int* __restrict__ counts, int S, int E) {
  extern __shared__ int s_hist[];
  const bool use_smem = (E <= 1024);
  if (use_smem) {
    for (int i = threadIdx.x; i < E; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
  }
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < S; i += stride) {
    const int e = static_cast<int>(topk_ids[i]);
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      if (use_smem) {
        atomicAdd(&s_hist[e], 1);
      } else {
        atomicAdd(&counts[e], 1);
      }
    }
  }
  if (use_smem) {
    __syncthreads();
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
      const int v = s_hist[i];
      if (v > 0) atomicAdd(&counts[i], v);
    }
  }
}

__global__ __launch_bounds__(256) void qpn_pf_scan_schedule_kernel(
    const int* __restrict__ counts, int* __restrict__ offsets,
    int* __restrict__ cursors, int* __restrict__ tile_exp,
    int* __restrict__ tile_start, int* __restrict__ tile_count,
    int* __restrict__ num_tiles, int E) {
  __shared__ int s_wc[8];
  __shared__ int s_wt[8];
  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int warp = tx >> 5;

  int run_off = 0;
  int run_tile = 0;
  for (int base = 0; base < E; base += 256) {
    const int e = base + tx;
    const int c = (e < E) ? counts[e] : 0;
    const int nt = (c + kQpnPfTileM - 1) >> 6;

    int vc = c;
    int vt = nt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int pc = __shfl_up_sync(0xffffffffu, vc, d);
      const int pt = __shfl_up_sync(0xffffffffu, vt, d);
      if (lane >= d) {
        vc += pc;
        vt += pt;
      }
    }
    if (lane == 31) {
      s_wc[warp] = vc;
      s_wt[warp] = vt;
    }
    __syncthreads();

    if (warp == 0) {
      int wc = (lane < 8) ? s_wc[lane] : 0;
      int wt = (lane < 8) ? s_wt[lane] : 0;
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) {
        const int pwc = __shfl_up_sync(0xffffffffu, wc, d);
        const int pwt = __shfl_up_sync(0xffffffffu, wt, d);
        if (lane >= d) {
          wc += pwc;
          wt += pwt;
        }
      }
      if (lane < 8) {
        s_wc[lane] = wc;
        s_wt[lane] = wt;
      }
    }
    __syncthreads();

    const int warp_off_c = (warp > 0) ? s_wc[warp - 1] : 0;
    const int warp_off_t = (warp > 0) ? s_wt[warp - 1] : 0;
    const int off_e = run_off + warp_off_c + (vc - c);
    const int toff_e = run_tile + warp_off_t + (vt - nt);

    if (e < E) {
      offsets[e] = off_e;
      cursors[e] = off_e;
      for (int i = 0; i < nt; ++i) {
        tile_exp[toff_e + i] = e;
        tile_start[toff_e + i] = off_e + i * kQpnPfTileM;
        const int rem = c - i * kQpnPfTileM;
        tile_count[toff_e + i] = (rem < kQpnPfTileM) ? rem : kQpnPfTileM;
      }
    }
    run_off += s_wc[7];
    run_tile += s_wt[7];
    __syncthreads();
  }
  if (tx == 0) {
    offsets[E] = run_off;
    num_tiles[0] = run_tile;
  }
}

template <typename IdxT>
__global__ __launch_bounds__(256) void qpn_pf_scatter_kernel(
    const IdxT* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    int* __restrict__ cursors, int* __restrict__ sorted_tok,
    float* __restrict__ sorted_wt, int* __restrict__ inv_perm, int S, int E,
    int topk) {
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < S; i += stride) {
    const int e = static_cast<int>(topk_ids[i]);
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      const int pos = atomicAdd(&cursors[e], 1);
      sorted_tok[pos] = i / topk;
      sorted_wt[pos] = topk_weights[i];
      if (inv_perm != nullptr) inv_perm[i] = pos;
    } else if (inv_perm != nullptr) {
      inv_perm[i] = -1;
    }
  }
}

// Fast BK=64 W13+SwiGLU (128 threads = 4 warps, WM=2, WN=2, BM=64, BN_inter=64,
// BK=64) with zero-extra-SMEM coalesced uint4 epilogue:
// - Half the __syncthreads() vs BK=32 (32 vs 64 barriers at K=2048!)
// - Zero Bs SMEM writes/reads; 100% conflict-free As[2][64][72] (18,432 B)
// - Fits 3 CTAs/SM (12 warps/SM) at 96 KiB SMEM carveout!
template <int MODE>
__global__ void __launch_bounds__(128, 3) qpn_pf_w13_swiglu_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, int g_stride, const half* __restrict__ x,
    half* __restrict__ act_sorted, const int* __restrict__ sorted_tok,
    const int* __restrict__ tile_exp, const int* __restrict__ tile_start,
    const int* __restrict__ tile_count, const int* __restrict__ num_tiles,
    int N, int K, float swiglu_limit) {
  constexpr int BM = 64;
  constexpr int BK = 64;
  constexpr int MB = 4;              // 32 rows/warp across WM=2 warps
  constexpr int AS_STRIDE = BK + 8;  // 72 halves -> conflict-free uint4

  const int t_idx = blockIdx.x;
  if (t_idx >= *num_tiles) return;
  const int e = tile_exp[t_idx];
  const int m_start = tile_start[t_idx];
  const int rows = tile_count[t_idx];
  if (rows <= 0) return;

  const int tid = threadIdx.x;  // 0..127
  const int lane = tid & 31;
  const int wid = tid >> 5;  // 0..3
  const int wm = wid >> 1;   // 0..1 -> 32 rows each
  const int wn = wid & 1;    // 0..1 -> 32 inter cols each

  const int n_tiles = N >> 5;
  const int half_tiles = n_tiles >> 1;
  const int inter = N >> 1;
  const int tile_g = blockIdx.y * 2 + wn;
  const int m_off = wm * 32;
  const bool valid = (tile_g < half_tiles) && (m_off < rows);
  const int safe_tg = valid ? tile_g : 0;
  const int safe_tu = valid ? (tile_g + half_tiles) : 0;

  union SharedW13Fast {
    half As[2][BM][AS_STRIDE];  // 18,432 B
    half s_out[BM][72];         //  9,216 B
  };
  __shared__ __align__(16) SharedW13Fast smem;
  __shared__ const half* xrows[BM];

  if (tid < BM) {
    xrows[tid] = (tid < rows)
                     ? (x + static_cast<size_t>(sorted_tok[m_start + tid]) * K)
                     : nullptr;
  }
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int G = K >> 4;
  const int SG = K >> 5;
  const int S_GROUPS = (MODE == SCALE_MXFP4_E8M0_32) ? SG : G;

  using QWord = typename std::conditional<MODE == SCALE_FP8_BLOCK_128, uint4,
                                          uint2>::type;
  const QWord* cbg = reinterpret_cast<const QWord*>(qcodes) +
                     (static_cast<size_t>(e) * n_tiles + safe_tg) * G * 32 +
                     lane;
  const uint8_t* sbg =
      qscales + (static_cast<size_t>(e) * n_tiles + safe_tg) * S_GROUPS * 32 +
      lane;
  const QWord* cbu = reinterpret_cast<const QWord*>(qcodes) +
                     (static_cast<size_t>(e) * n_tiles + safe_tu) * G * 32 +
                     lane;
  const uint8_t* sbu =
      qscales + (static_cast<size_t>(e) * n_tiles + safe_tu) * S_GROUPS * 32 +
      lane;
  const uint4* cb_v4 =
      reinterpret_cast<const uint4*>(qcodes) +
      (static_cast<size_t>(e) * half_tiles + safe_tg) * G * 32 + lane;
  const uint32_t* sb_v4 =
      reinterpret_cast<const uint32_t*>(qscales) +
      (static_cast<size_t>(e) * half_tiles + safe_tg) * SG * 32 + lane;
  const half* scales_fp8 = reinterpret_cast<const half*>(qscales);
  const int n_blocks = N >> 7;
  const int k_blocks = K >> 7;
  const int nb_g = safe_tg >> 2;
  const int nb_u = safe_tu >> 2;
  const half2 gm2_g = (MODE == SCALE_FP8_BLOCK_128)
                          ? __float2half2_rn(1.f)
                          : __float2half2_rn(gscales[e * g_stride] * 16384.f);
  const half2 gm2_u =
      (MODE == SCALE_FP8_BLOCK_128)
          ? __float2half2_rn(1.f)
          : __float2half2_rn(gscales[e * g_stride + (g_stride > 1 ? 1 : 0)] *
                             16384.f);

  float cg[MB][8] = {};
  float cu[MB][8] = {};

  // 64 rows x 8 uint4s = 512 uint4s / 128 threads = 4 uint4s/thread
  const int ar0 = tid >> 3;      // 0..15 (rows ar0, ar0+16, ar0+32, ar0+48)
  const int ac = (tid & 7) * 8;  // 0, 8, ..., 56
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
  QWord qg0_n{}, qg1_n{}, qu0_n{}, qu1_n{};
  uint8_t sg0_n = 0, sg1_n = 0, su0_n = 0, su1_n = 0;
  half fp8_sg_n = __float2half(0.f), fp8_su_n = __float2half(0.f);
  if (valid) {
    if constexpr (MODE == SCALE_NVFP4_FP8_16_VEC4) {
      const uint4 q0 = __ldg(cb_v4);
      const uint4 q1 = __ldg(cb_v4 + 32);
      qg0_n = make_uint2(q0.x, q0.y);
      qu0_n = make_uint2(q0.z, q0.w);
      qg1_n = make_uint2(q1.x, q1.y);
      qu1_n = make_uint2(q1.z, q1.w);
      const uint32_t s4 = __ldg(sb_v4);
      sg0_n = static_cast<uint8_t>(s4 & 0xffu);
      su0_n = static_cast<uint8_t>((s4 >> 8) & 0xffu);
      sg1_n = static_cast<uint8_t>((s4 >> 16) & 0xffu);
      su1_n = static_cast<uint8_t>((s4 >> 24) & 0xffu);
    } else {
      qg0_n = __ldg(cbg);
      qg1_n = __ldg(cbg + 32);
      qu0_n = __ldg(cbu);
      qu1_n = __ldg(cbu + 32);
      if constexpr (MODE == SCALE_FP8_BLOCK_128) {
        fp8_sg_n = __ldg(scales_fp8 +
                         (static_cast<size_t>(e) * n_blocks + nb_g) * k_blocks);
        fp8_su_n = __ldg(scales_fp8 +
                         (static_cast<size_t>(e) * n_blocks + nb_u) * k_blocks);
      } else if constexpr (MODE == SCALE_MXFP4_E8M0_32) {
        sg0_n = __ldg(sbg);
        su0_n = __ldg(sbu);
      } else {
        sg0_n = __ldg(sbg);
        sg1_n = __ldg(sbg + 32);
        su0_n = __ldg(sbu);
        su1_n = __ldg(sbu + 32);
      }
    }
  }
  __syncthreads();

  int cur_buf = 0;
  const int n_ksteps = (K + BK - 1) / BK;

  for (int ks = 0; ks < n_ksteps; ++ks) {
    if (ks + 1 < n_ksteps) load_a((ks + 1) * BK);

#pragma unroll
    for (int sgi = 0; sgi < 2; ++sgi) {
      const int sg = ks * 2 + sgi;
      if (sg >= SG) break;
      const int k_loc = sgi * 32;
      const QWord qg0 = qg0_n, qg1 = qg1_n, qu0 = qu0_n, qu1 = qu1_n;
      const uint8_t scbg0 = sg0_n, scbg1 = sg1_n;
      const uint8_t scbu0 = su0_n, scbu1 = su1_n;
      const half cur_fp8_sg = fp8_sg_n, cur_fp8_su = fp8_su_n;
      if (valid && sg + 1 < SG) {
        const size_t o0 = static_cast<size_t>(2 * (sg + 1)) * 32;
        const size_t o1 = static_cast<size_t>(2 * (sg + 1) + 1) * 32;
        if constexpr (MODE == SCALE_NVFP4_FP8_16_VEC4) {
          const uint4 q0 = __ldg(cb_v4 + o0);
          const uint4 q1 = __ldg(cb_v4 + o1);
          qg0_n = make_uint2(q0.x, q0.y);
          qu0_n = make_uint2(q0.z, q0.w);
          qg1_n = make_uint2(q1.x, q1.y);
          qu1_n = make_uint2(q1.z, q1.w);
          const uint32_t s4 = __ldg(sb_v4 + static_cast<size_t>(sg + 1) * 32);
          sg0_n = static_cast<uint8_t>(s4 & 0xffu);
          su0_n = static_cast<uint8_t>((s4 >> 8) & 0xffu);
          sg1_n = static_cast<uint8_t>((s4 >> 16) & 0xffu);
          su1_n = static_cast<uint8_t>((s4 >> 24) & 0xffu);
        } else {
          qg0_n = __ldg(cbg + o0);
          qg1_n = __ldg(cbg + o1);
          qu0_n = __ldg(cbu + o0);
          qu1_n = __ldg(cbu + o1);
          if constexpr (MODE == SCALE_FP8_BLOCK_128) {
            const int next_kb = (sg + 1) >> 2;
            fp8_sg_n =
                __ldg(scales_fp8 +
                      (static_cast<size_t>(e) * n_blocks + nb_g) * k_blocks +
                      next_kb);
            fp8_su_n =
                __ldg(scales_fp8 +
                      (static_cast<size_t>(e) * n_blocks + nb_u) * k_blocks +
                      next_kb);
          } else if constexpr (MODE == SCALE_MXFP4_E8M0_32) {
            sg0_n = __ldg(sbg + static_cast<size_t>(sg + 1) * 32);
            su0_n = __ldg(sbu + static_cast<size_t>(sg + 1) * 32);
          } else {
            sg0_n = __ldg(sbg + o0);
            sg1_n = __ldg(sbg + o1);
            su0_n = __ldg(sbu + o0);
            su1_n = __ldg(sbu + o1);
          }
        }
      }
      if (valid) {
        half2 bg0[8], bu0[8];
        if constexpr (MODE == SCALE_FP8_BLOCK_128) {
          const half2 scg0 = __halves2half2(cur_fp8_sg, cur_fp8_sg);
          const half2 scu0 = __halves2half2(cur_fp8_su, cur_fp8_su);
          fp8x8_to_half2x4_scaled(make_uint2(qg0.x, qg0.y), scg0, bg0 + 0);
          fp8x8_to_half2x4_scaled(make_uint2(qg0.z, qg0.w), scg0, bg0 + 4);
          fp8x8_to_half2x4_scaled(make_uint2(qu0.x, qu0.y), scu0, bu0 + 0);
          fp8x8_to_half2x4_scaled(make_uint2(qu0.z, qu0.w), scu0, bu0 + 4);
        } else {
          const half2 scg0 = __hmul2(decode_scale<MODE>(scbg0), gm2_g);
          const half2 scu0 = __hmul2(decode_scale<MODE>(scbu0), gm2_u);
          dequant8_tm(qg0.x, scg0, bg0 + 0);
          dequant8_tm(qg0.y, scg0, bg0 + 4);
          dequant8_tm(qu0.x, scu0, bu0 + 0);
          dequant8_tm(qu0.y, scu0, bu0 + 4);
        }
        const unsigned* BG0 = reinterpret_cast<const unsigned*>(bg0);
        const unsigned* BU0 = reinterpret_cast<const unsigned*>(bu0);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          const int rr = m_off + r + mb * 8;
          const uint4 a01 =
              *reinterpret_cast<const uint4*>(&smem.As[cur_buf][rr][k_loc + 0]);
          const uint4 a23 =
              *reinterpret_cast<const uint4*>(&smem.As[cur_buf][rr][k_loc + 8]);
          const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
          const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
          SKINNY_MMA_8N8K4(cg[mb], A0[0], A0[1], BG0[0], BG0[1]);
          SKINNY_MMA_8N8K4(cu[mb], A0[0], A0[1], BU0[0], BU0[1]);
          SKINNY_MMA_8N8K4(cg[mb], A0[2], A0[3], BG0[2], BG0[3]);
          SKINNY_MMA_8N8K4(cu[mb], A0[2], A0[3], BU0[2], BU0[3]);
          SKINNY_MMA_8N8K4(cg[mb], A1[0], A1[1], BG0[4], BG0[5]);
          SKINNY_MMA_8N8K4(cu[mb], A1[0], A1[1], BU0[4], BU0[5]);
          SKINNY_MMA_8N8K4(cg[mb], A1[2], A1[3], BG0[6], BG0[7]);
          SKINNY_MMA_8N8K4(cu[mb], A1[2], A1[3], BU0[6], BU0[7]);
        }

        half2 bg1[8], bu1[8];
        if constexpr (MODE == SCALE_FP8_BLOCK_128) {
          const half2 scg1 = __halves2half2(cur_fp8_sg, cur_fp8_sg);
          const half2 scu1 = __halves2half2(cur_fp8_su, cur_fp8_su);
          fp8x8_to_half2x4_scaled(make_uint2(qg1.x, qg1.y), scg1, bg1 + 0);
          fp8x8_to_half2x4_scaled(make_uint2(qg1.z, qg1.w), scg1, bg1 + 4);
          fp8x8_to_half2x4_scaled(make_uint2(qu1.x, qu1.y), scu1, bu1 + 0);
          fp8x8_to_half2x4_scaled(make_uint2(qu1.z, qu1.w), scu1, bu1 + 4);
        } else {
          const half2 scg1 = (MODE == SCALE_MXFP4_E8M0_32)
                                 ? __hmul2(decode_scale<MODE>(scbg0), gm2_g)
                                 : __hmul2(decode_scale<MODE>(scbg1), gm2_g);
          const half2 scu1 = (MODE == SCALE_MXFP4_E8M0_32)
                                 ? __hmul2(decode_scale<MODE>(scbu0), gm2_u)
                                 : __hmul2(decode_scale<MODE>(scbu1), gm2_u);
          dequant8_tm(qg1.x, scg1, bg1 + 0);
          dequant8_tm(qg1.y, scg1, bg1 + 4);
          dequant8_tm(qu1.x, scu1, bu1 + 0);
          dequant8_tm(qu1.y, scu1, bu1 + 4);
        }
        const unsigned* BG1 = reinterpret_cast<const unsigned*>(bg1);
        const unsigned* BU1 = reinterpret_cast<const unsigned*>(bu1);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          const int rr = m_off + r + mb * 8;
          const uint4 a01 = *reinterpret_cast<const uint4*>(
              &smem.As[cur_buf][rr][k_loc + 16]);
          const uint4 a23 = *reinterpret_cast<const uint4*>(
              &smem.As[cur_buf][rr][k_loc + 24]);
          const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
          const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
          SKINNY_MMA_8N8K4(cg[mb], A0[0], A0[1], BG1[0], BG1[1]);
          SKINNY_MMA_8N8K4(cu[mb], A0[0], A0[1], BU1[0], BU1[1]);
          SKINNY_MMA_8N8K4(cg[mb], A0[2], A0[3], BG1[2], BG1[3]);
          SKINNY_MMA_8N8K4(cu[mb], A0[2], A0[3], BU1[2], BU1[3]);
          SKINNY_MMA_8N8K4(cg[mb], A1[0], A1[1], BG1[4], BG1[5]);
          SKINNY_MMA_8N8K4(cu[mb], A1[0], A1[1], BU1[4], BU1[5]);
          SKINNY_MMA_8N8K4(cg[mb], A1[2], A1[3], BG1[6], BG1[7]);
          SKINNY_MMA_8N8K4(cu[mb], A1[2], A1[3], BU1[6], BU1[7]);
        }
      }
    }

    if (ks + 1 < n_ksteps) {
      const int next_buf = cur_buf ^ 1;
      store_a(next_buf);
      __syncthreads();
      cur_buf = next_buf;
    }
  }

  // Coalesced SMEM-staged uint4 SwiGLU epilogue
  __syncthreads();
  if (valid) {
    const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int col_a = (lane & 2);
    const int nbase = wn * 32 + qp * 8;
    auto sw = [swiglu_limit](float g0, float g1, float u0, float u1) -> half2 {
      apply_swiglu_limit(g0, u0, swiglu_limit);
      apply_swiglu_limit(g1, u1, swiglu_limit);
      return __floats2half2_rn((g0 / (1.f + __expf(-g0))) * u0,
                               (g1 / (1.f + __expf(-g1))) * u1);
    };
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int r0 = m_off + mb * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r0][nbase + col_a]) =
            sw(cg[mb][0], cg[mb][1], cu[mb][0], cu[mb][1]);
        *reinterpret_cast<half2*>(&smem.s_out[r0][nbase + col_a + 4]) =
            sw(cg[mb][4], cg[mb][5], cu[mb][4], cu[mb][5]);
      }
      if (r2 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r2][nbase + col_a]) =
            sw(cg[mb][2], cg[mb][3], cu[mb][2], cu[mb][3]);
        *reinterpret_cast<half2*>(&smem.s_out[r2][nbase + col_a + 4]) =
            sw(cg[mb][6], cg[mb][7], cu[mb][6], cu[mb][7]);
      }
    }
  }
  __syncthreads();

  const int base_col = blockIdx.y * 64;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int vid = tid + i * 128;  // 0..511 = 64 rows x 8 uint4s
    const int orow = vid >> 3;
    const int ocol8 = (vid & 7) * 8;
    if (orow < rows && base_col + ocol8 < inter) {
      *reinterpret_cast<uint4*>(
          act_sorted + static_cast<size_t>(m_start + orow) * inter + base_col +
          ocol8) = *reinterpret_cast<const uint4*>(&smem.s_out[orow][ocol8]);
    }
  }
}

// v2 Cooperative SMEM B-dequant W2 + 2-Pass Coalesced L2 FP32 atomicAdd
// (256 threads = 8 warps, WM=4, WN=2, BM=64, BN=128, BK=32).
template <int MODE>
__global__ void __launch_bounds__(256, 3) qpn_pf_w2_atomic_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ act_sorted,
    float* __restrict__ accum_f32, const int* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt, const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start, const int* __restrict__ tile_count,
    const int* __restrict__ num_tiles, int M, int N, int K) {
  constexpr int BM = 64;
  constexpr int BK = 32;
  constexpr int MB = 2;
  constexpr int AS_STRIDE = BK + 8;

  const int t_idx = blockIdx.x;
  if (t_idx >= *num_tiles) return;
  const int n_blk = blockIdx.y;  // 0..(N+127)/128-1 -> 128 cols each
  const int e = tile_exp[t_idx];
  const int m_start = tile_start[t_idx];
  const int rows = tile_count[t_idx];
  if (rows <= 0) return;

  const int tid = threadIdx.x;  // 0..255
  const int lane = tid & 31;    // 0..31
  const int wid = tid >> 5;     // 0..7
  const int wm = wid >> 1;      // 0..3 -> 16 rows each
  const int wn = wid & 1;       // 0..1 -> 64 cols each (2 x 32-col tiles)

  const int n_tiles = N >> 5;
  const int tn0 = (n_blk * 2 + wn) * 2;
  const int tn1 = tn0 + 1;
  const int m_off = wm * 16;
  const bool v0 = (tn0 < n_tiles) && (m_off < rows);
  const bool v1 = (tn1 < n_tiles) && (m_off < rows);

  union SharedW2V2 {
    struct {
      half As[2][BM][AS_STRIDE];  // 10,240 B
      uint4 Bs_lo[2][4][2][32];   //  8,192 B
      uint4 Bs_hi[2][4][2][32];   //  8,192 B
    } ml;                         // 26,624 B -> 3 CTAs/SM @ 96 KiB SMEM
    float s_out[32][132];         // 16,896 B
  };
  __shared__ __align__(16) SharedW2V2 smem;
  __shared__ int tok_sh[BM];
  __shared__ float wt_sh[BM];

  if (tid < BM) {
    if (tid < rows) {
      tok_sh[tid] = sorted_tok[m_start + tid];
      wt_sh[tid] = sorted_wt[m_start + tid];
    } else {
      tok_sh[tid] = 0;
      wt_sh[tid] = 0.f;
    }
  }
  __syncthreads();

  // Exactly 1 uint4 A-load per thread
  const int a_r = tid >> 2;
  const int a_c = (tid & 3) * 8;
  const half* a_row_ptr =
      (a_r < rows) ? (act_sorted + static_cast<size_t>(m_start + a_r) * K + a_c)
                   : nullptr;

  // Cooperative B-load: warp wid owns (b_tile = wid>>1, b_g = wid&1)
  const int b_tile = wid >> 1;  // 0..3 -> 4 tiles of 32 cols = 128 cols
  const int b_g = wid & 1;      // 0..1 -> 2 K-groups of 16 = 32 K
  const int b_tn = n_blk * 4 + b_tile;
  const bool b_valid = (b_tn < n_tiles);
  const int b_phys_tile = b_valid ? b_tn : 0;

  const int G = K >> 4;
  const int SG = K >> 5;
  const int S_GROUPS = (MODE == SCALE_MXFP4_E8M0_32) ? SG : G;

  using QWord = typename std::conditional<MODE == SCALE_FP8_BLOCK_128, uint4,
                                          uint2>::type;
  const QWord* cb_b =
      reinterpret_cast<const QWord*>(qcodes) +
      (static_cast<size_t>(e) * n_tiles + b_phys_tile) * G * 32 + lane;
  const uint8_t* sb_b =
      qscales +
      (static_cast<size_t>(e) * n_tiles + b_phys_tile) * S_GROUPS * 32 + lane;
  const half* scales_fp8 = reinterpret_cast<const half*>(qscales);
  const int n_blocks = N >> 7;
  const int k_blocks = K >> 7;
  const int nb_b = b_phys_tile >> 2;
  const half2 gm2 = (MODE == SCALE_FP8_BLOCK_128)
                        ? __float2half2_rn(1.f)
                        : __float2half2_rn(gscales[e] * 16384.f);

  // Prologue: load stage 0
  uint4 a_reg = a_row_ptr ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr))
                          : make_uint4(0, 0, 0, 0);
  QWord q_reg{};
  uint8_t sc_reg = 0;
  half fp8_sc_reg = __float2half(0.f);
  if (b_valid) {
    q_reg = __ldg(cb_b + static_cast<size_t>(b_g) * 32);
    if constexpr (MODE == SCALE_FP8_BLOCK_128) {
      fp8_sc_reg = __ldg(scales_fp8 +
                         (static_cast<size_t>(e) * n_blocks + nb_b) * k_blocks);
    } else if constexpr (MODE == SCALE_MXFP4_E8M0_32) {
      sc_reg = __ldg(sb_b);
    } else {
      sc_reg = __ldg(sb_b + static_cast<size_t>(b_g) * 32);
    }
  }
  *reinterpret_cast<uint4*>(&smem.ml.As[0][a_r][a_c]) = a_reg;
  {
    half2 d0[4], d1[4];
    if constexpr (MODE == SCALE_FP8_BLOCK_128) {
      const half2 sc2 = __halves2half2(fp8_sc_reg, fp8_sc_reg);
      fp8x8_to_half2x4_scaled(make_uint2(q_reg.x, q_reg.y), sc2, d0);
      fp8x8_to_half2x4_scaled(make_uint2(q_reg.z, q_reg.w), sc2, d1);
    } else {
      const half2 sc2 = __hmul2(decode_scale<MODE>(sc_reg), gm2);
      dequant8_tm(q_reg.x, sc2, d0);
      dequant8_tm(q_reg.y, sc2, d1);
    }
    smem.ml.Bs_lo[0][b_tile][b_g][lane] = *reinterpret_cast<const uint4*>(d0);
    smem.ml.Bs_hi[0][b_tile][b_g][lane] = *reinterpret_cast<const uint4*>(d1);
  }
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b0_idx = wn * 2;
  const int b1_idx = wn * 2 + 1;

  float c0[MB][8] = {};
  float c1[MB][8] = {};

  int cur = 0;
  const int n_ksteps = SG;
  for (int ks = 0; ks < n_ksteps; ++ks) {
    const int nxt = cur ^ 1;
    if (ks + 1 < n_ksteps) {
      const int k_next = (ks + 1) * BK;
      a_reg = a_row_ptr
                  ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr + k_next))
                  : make_uint4(0, 0, 0, 0);
      if (b_valid) {
        const size_t g_next = static_cast<size_t>((ks + 1) * 2 + b_g) * 32;
        q_reg = __ldg(cb_b + g_next);
        if constexpr (MODE == SCALE_FP8_BLOCK_128) {
          const int next_kb = (ks + 1) >> 2;
          fp8_sc_reg = __ldg(
              scales_fp8 +
              (static_cast<size_t>(e) * n_blocks + nb_b) * k_blocks + next_kb);
        } else if constexpr (MODE == SCALE_MXFP4_E8M0_32) {
          sc_reg = __ldg(sb_b + static_cast<size_t>(ks + 1) * 32);
        } else {
          sc_reg = __ldg(sb_b + g_next);
        }
      }
    }

#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const uint4 ba_lo = smem.ml.Bs_lo[cur][b0_idx][g][lane];
      const uint4 ba_hi = smem.ml.Bs_hi[cur][b0_idx][g][lane];
      const uint4 bb_lo = smem.ml.Bs_lo[cur][b1_idx][g][lane];
      const uint4 bb_hi = smem.ml.Bs_hi[cur][b1_idx][g][lane];
      const unsigned* BA0 = reinterpret_cast<const unsigned*>(&ba_lo);
      const unsigned* BA1 = reinterpret_cast<const unsigned*>(&ba_hi);
      const unsigned* BB0 = reinterpret_cast<const unsigned*>(&bb_lo);
      const unsigned* BB1 = reinterpret_cast<const unsigned*>(&bb_hi);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const int rr = m_off + r + mb * 8;
        const uint4 a01 =
            *reinterpret_cast<const uint4*>(&smem.ml.As[cur][rr][g * 16 + 0]);
        const uint4 a23 =
            *reinterpret_cast<const uint4*>(&smem.ml.As[cur][rr][g * 16 + 8]);
        const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
        const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
        SKINNY_MMA_8N8K4(c0[mb], A0[0], A0[1], BA0[0], BA0[1]);
        SKINNY_MMA_8N8K4(c1[mb], A0[0], A0[1], BB0[0], BB0[1]);
        SKINNY_MMA_8N8K4(c0[mb], A0[2], A0[3], BA0[2], BA0[3]);
        SKINNY_MMA_8N8K4(c1[mb], A0[2], A0[3], BB0[2], BB0[3]);
        SKINNY_MMA_8N8K4(c0[mb], A1[0], A1[1], BA1[0], BA1[1]);
        SKINNY_MMA_8N8K4(c1[mb], A1[0], A1[1], BB1[0], BB1[1]);
        SKINNY_MMA_8N8K4(c0[mb], A1[2], A1[3], BA1[2], BA1[3]);
        SKINNY_MMA_8N8K4(c1[mb], A1[2], A1[3], BB1[2], BB1[3]);
      }
    }

    if (ks + 1 < n_ksteps) {
      *reinterpret_cast<uint4*>(&smem.ml.As[nxt][a_r][a_c]) = a_reg;
      half2 d0[4], d1[4];
      if constexpr (MODE == SCALE_FP8_BLOCK_128) {
        const half2 sc2 = __halves2half2(fp8_sc_reg, fp8_sc_reg);
        fp8x8_to_half2x4_scaled(make_uint2(q_reg.x, q_reg.y), sc2, d0);
        fp8x8_to_half2x4_scaled(make_uint2(q_reg.z, q_reg.w), sc2, d1);
      } else {
        const half2 sc2 = __hmul2(decode_scale<MODE>(sc_reg), gm2);
        dequant8_tm(q_reg.x, sc2, d0);
        dequant8_tm(q_reg.y, sc2, d1);
      }
      smem.ml.Bs_lo[nxt][b_tile][b_g][lane] =
          *reinterpret_cast<const uint4*>(d0);
      smem.ml.Bs_hi[nxt][b_tile][b_g][lane] =
          *reinterpret_cast<const uint4*>(d1);
      __syncthreads();
      cur = nxt;
    }
  }

  // 2-pass 100%-coalesced L2-resident FP32 weighted atomicAdd (2 rows in
  // parallel!)
  float* slice_base = accum_f32 + static_cast<size_t>(n_blk) * M * 128;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int nb0 = (wn * 2) * 32 + qp * 8;
  const int nb1 = (wn * 2 + 1) * 32 + qp * 8;
  const int f_col = tid & 127;
  const int f_r0 = tid >> 7;
  const bool col_valid = (n_blk * 128 + f_col < N);

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int p_row_start = pass * 32;
    const int p_rows = min(32, max(0, rows - p_row_start));
    if (p_rows <= 0) break;
    __syncthreads();
    if ((wm >> 1) == pass) {
      const int wm_loc = (wm & 1) * 16;
      if (v0) {
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          const int rl0 = wm_loc + mb * 8 + row_a;
          const int rl2 = rl0 + 2;
          if (rl0 < p_rows) {
            const float wt = wt_sh[p_row_start + rl0];
            float* dst = &smem.s_out[rl0][nb0];
            dst[col_a + 0] = c0[mb][0] * wt;
            dst[col_a + 1] = c0[mb][1] * wt;
            dst[col_a + 4] = c0[mb][4] * wt;
            dst[col_a + 5] = c0[mb][5] * wt;
          }
          if (rl2 < p_rows) {
            const float wt = wt_sh[p_row_start + rl2];
            float* dst = &smem.s_out[rl2][nb0];
            dst[col_a + 0] = c0[mb][2] * wt;
            dst[col_a + 1] = c0[mb][3] * wt;
            dst[col_a + 4] = c0[mb][6] * wt;
            dst[col_a + 5] = c0[mb][7] * wt;
          }
        }
      }
      if (v1) {
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          const int rl0 = wm_loc + mb * 8 + row_a;
          const int rl2 = rl0 + 2;
          if (rl0 < p_rows) {
            const float wt = wt_sh[p_row_start + rl0];
            float* dst = &smem.s_out[rl0][nb1];
            dst[col_a + 0] = c1[mb][0] * wt;
            dst[col_a + 1] = c1[mb][1] * wt;
            dst[col_a + 4] = c1[mb][4] * wt;
            dst[col_a + 5] = c1[mb][5] * wt;
          }
          if (rl2 < p_rows) {
            const float wt = wt_sh[p_row_start + rl2];
            float* dst = &smem.s_out[rl2][nb1];
            dst[col_a + 0] = c1[mb][2] * wt;
            dst[col_a + 1] = c1[mb][3] * wt;
            dst[col_a + 4] = c1[mb][6] * wt;
            dst[col_a + 5] = c1[mb][7] * wt;
          }
        }
      }
    }
    __syncthreads();
    if (col_valid) {
      for (int rl = f_r0; rl < p_rows; rl += 2) {
        const int tok = tok_sh[p_row_start + rl];
        atomicAdd(slice_base + static_cast<size_t>(tok) * 128 + f_col,
                  smem.s_out[rl][f_col]);
      }
    }
  }
}

// v3 Zero-Atomic Cooperative SMEM B-dequant W2 -> coalesced uint4 FP16 y_slots
// (256 threads = 8 warps, WM=4, WN=2, BM=64, BN=128, BK=32, 3 CTAs/SM).
// Single-pass 17,408 B FP16 SMEM epilogue (fits inside 26,624 B mainloop union)
// eliminates 134M L2 FP32 atomicAdds + 64MB cudaMemsetAsync + finalize!
template <int MODE>
__global__ void __launch_bounds__(256, 3) qpn_pf_w2_noatomic_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ act_sorted,
    half* __restrict__ y_slots, const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start, const int* __restrict__ tile_count,
    const int* __restrict__ num_tiles, int N, int K, int n_blk_base,
    int y_stride) {
  constexpr int BM = 64;
  constexpr int BK = 32;
  constexpr int MB = 2;
  constexpr int AS_STRIDE = BK + 8;

  const int t_idx = blockIdx.x;
  if (t_idx >= *num_tiles) return;
  const int local_n_blk = blockIdx.y;
  const int n_blk = n_blk_base + local_n_blk;
  const int e = tile_exp[t_idx];
  const int m_start = tile_start[t_idx];
  const int rows = tile_count[t_idx];
  if (rows <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int wm = wid >> 1;  // 0..3 -> 16 rows each
  const int wn = wid & 1;   // 0..1 -> 64 cols each

  const int n_tiles = N >> 5;
  const int tn0 = (n_blk * 2 + wn) * 2;
  const int tn1 = tn0 + 1;
  const int m_off = wm * 16;
  const bool v0 = (tn0 < n_tiles) && (m_off < rows);
  const bool v1 = (tn1 < n_tiles) && (m_off < rows);

  union SharedW2NoAtomic {
    struct {
      half As[2][BM][AS_STRIDE];  // 10,240 B
      uint4 Bs_lo[2][4][2][32];   //  8,192 B
      uint4 Bs_hi[2][4][2][32];   //  8,192 B
    } ml;                         // 26,624 B -> 3 CTAs/SM @ 96 KiB
    half s_out[BM][136];          // 17,408 B (single-pass uint4 epilogue!)
  };
  __shared__ __align__(16) SharedW2NoAtomic smem;

  const int a_r = tid >> 2;
  const int a_c = (tid & 3) * 8;
  const half* a_row_ptr =
      (a_r < rows) ? (act_sorted + static_cast<size_t>(m_start + a_r) * K + a_c)
                   : nullptr;

  const int b_tile = wid >> 1;
  const int b_g = wid & 1;
  const int b_tn = n_blk * 4 + b_tile;
  const bool b_valid = (b_tn < n_tiles);
  const int b_phys_tile = b_valid ? b_tn : 0;

  const int G = K >> 4;
  const int SG = K >> 5;
  const int S_GROUPS = (MODE == SCALE_MXFP4_E8M0_32) ? SG : G;

  using QWord = typename std::conditional<MODE == SCALE_FP8_BLOCK_128, uint4,
                                          uint2>::type;
  const QWord* cb_b =
      reinterpret_cast<const QWord*>(qcodes) +
      (static_cast<size_t>(e) * n_tiles + b_phys_tile) * G * 32 + lane;
  const uint8_t* sb_b =
      qscales +
      (static_cast<size_t>(e) * n_tiles + b_phys_tile) * S_GROUPS * 32 + lane;
  const half* scales_fp8 = reinterpret_cast<const half*>(qscales);
  const int n_blocks = N >> 7;
  const int k_blocks = K >> 7;
  const int nb_b = b_phys_tile >> 2;
  const half2 gm2 = (MODE == SCALE_FP8_BLOCK_128)
                        ? __float2half2_rn(1.f)
                        : __float2half2_rn(gscales[e] * 16384.f);

  uint4 a_reg = a_row_ptr ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr))
                          : make_uint4(0, 0, 0, 0);
  QWord q_reg{};
  uint8_t sc_reg = 0;
  half fp8_sc_reg = __float2half(0.f);
  if (b_valid) {
    q_reg = __ldg(cb_b + static_cast<size_t>(b_g) * 32);
    if constexpr (MODE == SCALE_FP8_BLOCK_128) {
      fp8_sc_reg = __ldg(scales_fp8 +
                         (static_cast<size_t>(e) * n_blocks + nb_b) * k_blocks);
    } else if constexpr (MODE == SCALE_MXFP4_E8M0_32) {
      sc_reg = __ldg(sb_b);
    } else {
      sc_reg = __ldg(sb_b + static_cast<size_t>(b_g) * 32);
    }
  }
  *reinterpret_cast<uint4*>(&smem.ml.As[0][a_r][a_c]) = a_reg;
  {
    half2 d0[4], d1[4];
    if constexpr (MODE == SCALE_FP8_BLOCK_128) {
      const half2 sc2 = __halves2half2(fp8_sc_reg, fp8_sc_reg);
      fp8x8_to_half2x4_scaled(make_uint2(q_reg.x, q_reg.y), sc2, d0);
      fp8x8_to_half2x4_scaled(make_uint2(q_reg.z, q_reg.w), sc2, d1);
    } else {
      const half2 sc2 = __hmul2(decode_scale<MODE>(sc_reg), gm2);
      dequant8_tm(q_reg.x, sc2, d0);
      dequant8_tm(q_reg.y, sc2, d1);
    }
    smem.ml.Bs_lo[0][b_tile][b_g][lane] = *reinterpret_cast<const uint4*>(d0);
    smem.ml.Bs_hi[0][b_tile][b_g][lane] = *reinterpret_cast<const uint4*>(d1);
  }
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b0_idx = wn * 2;
  const int b1_idx = wn * 2 + 1;

  float c0[MB][8] = {};
  float c1[MB][8] = {};

  int cur = 0;
  const int n_ksteps = SG;
  for (int ks = 0; ks < n_ksteps; ++ks) {
    const int nxt = cur ^ 1;
    if (ks + 1 < n_ksteps) {
      const int k_next = (ks + 1) * BK;
      a_reg = a_row_ptr
                  ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr + k_next))
                  : make_uint4(0, 0, 0, 0);
      if (b_valid) {
        const size_t g_next = static_cast<size_t>((ks + 1) * 2 + b_g) * 32;
        q_reg = __ldg(cb_b + g_next);
        if constexpr (MODE == SCALE_FP8_BLOCK_128) {
          const int next_kb = (ks + 1) >> 2;
          fp8_sc_reg = __ldg(
              scales_fp8 +
              (static_cast<size_t>(e) * n_blocks + nb_b) * k_blocks + next_kb);
        } else if constexpr (MODE == SCALE_MXFP4_E8M0_32) {
          sc_reg = __ldg(sb_b + static_cast<size_t>(ks + 1) * 32);
        } else {
          sc_reg = __ldg(sb_b + g_next);
        }
      }
    }

#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const uint4 ba_lo = smem.ml.Bs_lo[cur][b0_idx][g][lane];
      const uint4 ba_hi = smem.ml.Bs_hi[cur][b0_idx][g][lane];
      const uint4 bb_lo = smem.ml.Bs_lo[cur][b1_idx][g][lane];
      const uint4 bb_hi = smem.ml.Bs_hi[cur][b1_idx][g][lane];
      const unsigned* BA0 = reinterpret_cast<const unsigned*>(&ba_lo);
      const unsigned* BA1 = reinterpret_cast<const unsigned*>(&ba_hi);
      const unsigned* BB0 = reinterpret_cast<const unsigned*>(&bb_lo);
      const unsigned* BB1 = reinterpret_cast<const unsigned*>(&bb_hi);
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const int rr = m_off + r + mb * 8;
        const uint4 a01 =
            *reinterpret_cast<const uint4*>(&smem.ml.As[cur][rr][g * 16 + 0]);
        const uint4 a23 =
            *reinterpret_cast<const uint4*>(&smem.ml.As[cur][rr][g * 16 + 8]);
        const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
        const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
        SKINNY_MMA_8N8K4(c0[mb], A0[0], A0[1], BA0[0], BA0[1]);
        SKINNY_MMA_8N8K4(c1[mb], A0[0], A0[1], BB0[0], BB0[1]);
        SKINNY_MMA_8N8K4(c0[mb], A0[2], A0[3], BA0[2], BA0[3]);
        SKINNY_MMA_8N8K4(c1[mb], A0[2], A0[3], BB0[2], BB0[3]);
        SKINNY_MMA_8N8K4(c0[mb], A1[0], A1[1], BA1[0], BA1[1]);
        SKINNY_MMA_8N8K4(c1[mb], A1[0], A1[1], BB1[0], BB1[1]);
        SKINNY_MMA_8N8K4(c0[mb], A1[2], A1[3], BA1[2], BA1[3]);
        SKINNY_MMA_8N8K4(c1[mb], A1[2], A1[3], BB1[2], BB1[3]);
      }
    }

    if (ks + 1 < n_ksteps) {
      *reinterpret_cast<uint4*>(&smem.ml.As[nxt][a_r][a_c]) = a_reg;
      half2 d0[4], d1[4];
      if constexpr (MODE == SCALE_FP8_BLOCK_128) {
        const half2 sc2 = __halves2half2(fp8_sc_reg, fp8_sc_reg);
        fp8x8_to_half2x4_scaled(make_uint2(q_reg.x, q_reg.y), sc2, d0);
        fp8x8_to_half2x4_scaled(make_uint2(q_reg.z, q_reg.w), sc2, d1);
      } else {
        const half2 sc2 = __hmul2(decode_scale<MODE>(sc_reg), gm2);
        dequant8_tm(q_reg.x, sc2, d0);
        dequant8_tm(q_reg.y, sc2, d1);
      }
      smem.ml.Bs_lo[nxt][b_tile][b_g][lane] =
          *reinterpret_cast<const uint4*>(d0);
      smem.ml.Bs_hi[nxt][b_tile][b_g][lane] =
          *reinterpret_cast<const uint4*>(d1);
      __syncthreads();
      cur = nxt;
    }
  }

  // Single-pass coalesced uint4 FP16 epilogue to y_slots[S, N]
  __syncthreads();
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int nb0 = (wn * 2) * 32 + qp * 8;
  const int nb1 = (wn * 2 + 1) * 32 + qp * 8;
  if (v0) {
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int r0 = m_off + mb * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r0][nb0 + col_a]) =
            __floats2half2_rn(c0[mb][0], c0[mb][1]);
        *reinterpret_cast<half2*>(&smem.s_out[r0][nb0 + col_a + 4]) =
            __floats2half2_rn(c0[mb][4], c0[mb][5]);
      }
      if (r2 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r2][nb0 + col_a]) =
            __floats2half2_rn(c0[mb][2], c0[mb][3]);
        *reinterpret_cast<half2*>(&smem.s_out[r2][nb0 + col_a + 4]) =
            __floats2half2_rn(c0[mb][6], c0[mb][7]);
      }
    }
  }
  if (v1) {
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int r0 = m_off + mb * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r0][nb1 + col_a]) =
            __floats2half2_rn(c1[mb][0], c1[mb][1]);
        *reinterpret_cast<half2*>(&smem.s_out[r0][nb1 + col_a + 4]) =
            __floats2half2_rn(c1[mb][4], c1[mb][5]);
      }
      if (r2 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r2][nb1 + col_a]) =
            __floats2half2_rn(c1[mb][2], c1[mb][3]);
        *reinterpret_cast<half2*>(&smem.s_out[r2][nb1 + col_a + 4]) =
            __floats2half2_rn(c1[mb][6], c1[mb][7]);
      }
    }
  }
  __syncthreads();

  const int base_col = n_blk * 128;
  const int y_base_col = local_n_blk * 128;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int vid = tid + i * 256;  // 0..1023 = 64 rows x 16 uint4s
    const int orow = vid >> 4;
    const int ocol8 = (vid & 15) * 8;
    if (orow < rows && base_col + ocol8 < N) {
      *reinterpret_cast<uint4*>(y_slots +
                                static_cast<size_t>(m_start + orow) * y_stride +
                                y_base_col + ocol8) =
          *reinterpret_cast<const uint4*>(&smem.s_out[orow][ocol8]);
    }
  }
}

#undef SKINNY_MMA_8N8K4

// 100%-coalesced HBM2-peak weighted topk reduction: 1 CTA per token, supports
// K-slice strip-tiling so y_slots stays <= 64 MiB even at M=8192+ (zero
// atomics, FP32 accumulation!). Optionally fuses + shared_out *
// sigmoid(shared_gate_logits), scales by 0.125f for direct TP4 RS IPC
// prestaging, and zero-fills padded tail rows [M..padded).
__global__ __launch_bounds__(256, 4) void qpn_pf_reduce_topk_f16_kernel(
    const half* __restrict__ y_slots, const int* __restrict__ inv_perm,
    const float* __restrict__ topk_weights, half* __restrict__ output,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, int M, int padded_rows, int N,
    int topk, bool scale_0125, int col_offset, int strip_cols, int y_stride) {
  __shared__ int s_pos[16];
  __shared__ float s_wt[16];
  __shared__ float s_sg;
  const int tid = threadIdx.x;
  const int col_step = blockDim.x * 8;
  for (int m = blockIdx.x; m < padded_rows; m += gridDim.x) {
    if (m >= M) {
      const uint4 z = make_uint4(0, 0, 0, 0);
      for (int c8 = tid * 8; c8 < strip_cols; c8 += col_step) {
        *reinterpret_cast<uint4*>(output + static_cast<size_t>(m) * N +
                                  col_offset + c8) = z;
      }
      continue;
    }
    if (tid < topk) {
      const int idx = m * topk + tid;
      s_pos[tid] = inv_perm[idx];
      s_wt[tid] = topk_weights[idx];
    }
    if (tid == 0) {
      if (shared_out != nullptr) {
        if (shared_gate_logits != nullptr) {
          const float g = __half2float(__ldg(shared_gate_logits + m));
          s_sg = 1.0f / (1.0f + expf(-g));
        } else {
          s_sg = 1.0f;
        }
      } else {
        s_sg = 0.0f;
      }
    }
    __syncthreads();
    const float sg = s_sg;
    for (int c8 = tid * 8; c8 < strip_cols; c8 += col_step) {
      const int g_col = col_offset + c8;
      float acc[8] = {};
      for (int k = 0; k < topk; ++k) {
        const int pos = s_pos[k];
        if (pos >= 0) {
          const float wt = s_wt[k];
          const uint4 yv = __ldg(reinterpret_cast<const uint4*>(
              y_slots + static_cast<size_t>(pos) * y_stride + c8));
          const half* yh = reinterpret_cast<const half*>(&yv);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            acc[j] = __fmaf_rn(wt, __half2float(yh[j]), acc[j]);
          }
        }
      }
      if (shared_out != nullptr) {
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
            shared_out + static_cast<size_t>(m) * N + g_col));
        const half* sh = reinterpret_cast<const half*>(&sv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          acc[j] = __fmaf_rn(sg, __half2float(sh[j]), acc[j]);
        }
      }
      if (scale_0125) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          acc[j] *= 0.125f;
        }
      }
      uint4 out4;
      half2* oh = reinterpret_cast<half2*>(&out4);
      oh[0] = __floats2half2_rn(acc[0], acc[1]);
      oh[1] = __floats2half2_rn(acc[2], acc[3]);
      oh[2] = __floats2half2_rn(acc[4], acc[5]);
      oh[3] = __floats2half2_rn(acc[6], acc[7]);
      *reinterpret_cast<uint4*>(output + static_cast<size_t>(m) * N + g_col) =
          out4;
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(256) void qpn_pf_finalize_f16_kernel(
    const float* __restrict__ accum_f32, half* __restrict__ output,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, int M, int padded_rows, int N,
    bool scale_0125) {
  // Vectorized 8-element (float4 x 2 -> uint4) conversion per thread.
  // N is a multiple of 32 (hence multiple of 8).
  const int vecs_per_row = N >> 3;
  const int total_vecs = padded_rows * vecs_per_row;
  const int stride = gridDim.x * blockDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_vecs;
       idx += stride) {
    const int m = idx / vecs_per_row;
    const int c8 = (idx - m * vecs_per_row) << 3;
    if (m >= M) {
      *reinterpret_cast<uint4*>(output + static_cast<size_t>(m) * N + c8) =
          make_uint4(0, 0, 0, 0);
      continue;
    }
    const int n_blk = c8 >> 7;
    const int local_c = c8 & 127;
    const float* src =
        accum_f32 + (static_cast<size_t>(n_blk) * M + m) * 128 + local_c;
    const float4 v0 = *reinterpret_cast<const float4*>(src);
    const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
    float acc[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    if (shared_out != nullptr) {
      float sg = 1.0f;
      if (shared_gate_logits != nullptr) {
        const float g = __half2float(__ldg(shared_gate_logits + m));
        sg = 1.0f / (1.0f + expf(-g));
      }
      const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
          shared_out + static_cast<size_t>(m) * N + c8));
      const half* sh = reinterpret_cast<const half*>(&sv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[j] = __fmaf_rn(sg, __half2float(sh[j]), acc[j]);
      }
    }
    if (scale_0125) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[j] *= 0.125f;
      }
    }
    uint4 out4;
    half2* h = reinterpret_cast<half2*>(&out4);
    h[0] = __floats2half2_rn(acc[0], acc[1]);
    h[1] = __floats2half2_rn(acc[2], acc[3]);
    h[2] = __floats2half2_rn(acc[4], acc[5]);
    h[3] = __floats2half2_rn(acc[6], acc[7]);
    *reinterpret_cast<uint4*>(output + static_cast<size_t>(m) * N + c8) = out4;
  }
}

}  // namespace

void skinny_moe_qpn_prefill_sm70(
    torch::Tensor output, torch::Tensor x, torch::Tensor topk_ids,
    torch::Tensor topk_weights, torch::Tensor w1_codes, torch::Tensor w1_scales,
    torch::Tensor g1, torch::Tensor w2_codes, torch::Tensor w2_scales,
    torch::Tensor g2, torch::Tensor ws_counts, torch::Tensor ws_offsets,
    torch::Tensor ws_cursors, torch::Tensor ws_sorted_tok,
    torch::Tensor ws_sorted_wt, torch::Tensor ws_tile_exp,
    torch::Tensor ws_tile_start, torch::Tensor ws_tile_count,
    torch::Tensor ws_num_tiles, torch::Tensor ws_act,
    torch::Tensor ws_accum_f32, int64_t scale_mode,
    std::optional<torch::Tensor> shared_out,
    std::optional<torch::Tensor> shared_gate_logits, bool scale_0125,
    double swiglu_limit) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous() &&
              x.dim() == 2);
  TORCH_CHECK(output.is_cuda() && output.dtype() == torch::kHalf &&
              output.is_contiguous() && output.dim() == 2 &&
              output.size(0) >= x.size(0) && output.size(1) == x.size(1));
  TORCH_CHECK(
      topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.dim() == 2 &&
      (topk_ids.dtype() == torch::kInt32 || topk_ids.dtype() == torch::kInt64));
  TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat &&
              topk_weights.is_contiguous() &&
              topk_weights.sizes() == topk_ids.sizes());
  TORCH_CHECK(w1_codes.is_cuda() && w1_codes.dtype() == torch::kUInt8 &&
              w1_codes.is_contiguous());
  TORCH_CHECK(w1_scales.is_cuda() &&
              (w1_scales.dtype() == torch::kUInt8 ||
               w1_scales.dtype() == torch::kHalf) &&
              w1_scales.is_contiguous());
  TORCH_CHECK(w2_codes.is_cuda() && w2_codes.dtype() == torch::kUInt8 &&
              w2_codes.is_contiguous());
  TORCH_CHECK(w2_scales.is_cuda() &&
              (w2_scales.dtype() == torch::kUInt8 ||
               w2_scales.dtype() == torch::kHalf) &&
              w2_scales.is_contiguous());
  TORCH_CHECK(g1.is_cuda() && g1.dtype() == torch::kFloat &&
              g1.is_contiguous());
  TORCH_CHECK(g2.is_cuda() && g2.dtype() == torch::kFloat &&
              g2.is_contiguous());
  TORCH_CHECK(scale_mode == SCALE_NVFP4_FP8_16 ||
                  scale_mode == SCALE_MXFP4_E8M0_32 ||
                  scale_mode == SCALE_FP8_BLOCK_128 ||
                  scale_mode == SCALE_NVFP4_FP8_16_VEC4,
              "scale_mode must be 0 (NVFP4), 1 (MXFP4), 2 (FP8_BLOCK_128), or "
              "3 (NVFP4_VEC4)");

  const int64_t M = x.size(0);
  const int64_t padded_rows = output.size(0);
  const int64_t K = x.size(1);
  const half* shared_ptr = nullptr;
  const half* gate_ptr = nullptr;
  if (shared_out.has_value() && shared_out->defined()) {
    TORCH_CHECK(shared_out->is_cuda() && shared_out->dtype() == torch::kHalf &&
                shared_out->is_contiguous() && shared_out->dim() == 2 &&
                shared_out->size(0) == M && shared_out->size(1) == K);
    shared_ptr =
        reinterpret_cast<const half*>(shared_out->data_ptr<at::Half>());
  }
  if (shared_gate_logits.has_value() && shared_gate_logits->defined()) {
    TORCH_CHECK(shared_gate_logits->is_cuda() &&
                shared_gate_logits->dtype() == torch::kHalf &&
                shared_gate_logits->is_contiguous() &&
                shared_gate_logits->numel() >= M);
    gate_ptr =
        reinterpret_cast<const half*>(shared_gate_logits->data_ptr<at::Half>());
  }
  const int64_t topk = topk_ids.size(1);
  const int64_t S = M * topk;
  const int64_t E = g2.size(0);
  const int64_t inter = ws_act.size(1);
  const int64_t N13 = inter * 2;
  if (M == 0 || S == 0 || E == 0) return;

  TORCH_CHECK(K % 32 == 0 && inter % 32 == 0,
              "skinny_moe_qpn_prefill_sm70 requires K%32==0 and inter%32==0");
  const int g1_stride = (g1.dim() == 2 && g1.size(1) == 2) ? 2 : 1;
  const int64_t max_tiles = (S + kQpnPfTileM - 1) / kQpnPfTileM + E;
  const int64_t n_slices = (K + 127) / 128;
  TORCH_CHECK(ws_counts.numel() >= E && ws_offsets.numel() >= E + 1 &&
              ws_cursors.numel() >= E && ws_sorted_tok.numel() >= S &&
              ws_sorted_wt.numel() >= S && ws_tile_exp.numel() >= max_tiles &&
              ws_tile_start.numel() >= max_tiles &&
              ws_tile_count.numel() >= max_tiles && ws_num_tiles.numel() >= 1 &&
              ws_act.size(0) >= S &&
              ws_accum_f32.numel() >= n_slices * M * 128);

  auto stream = at::cuda::getCurrentCUDAStream();

  // 1. Counting sort + flat BM=64 M-tile schedule
  C10_CUDA_CHECK(
      cudaMemsetAsync(ws_counts.data_ptr<int>(), 0, E * sizeof(int), stream));
  const int hist_ctas =
      static_cast<int>(std::min<int64_t>((S + 255) / 256, 256));
  const size_t hist_smem =
      (E <= 1024) ? static_cast<size_t>(E) * sizeof(int) : 0;
  if (topk_ids.dtype() == torch::kInt32) {
    qpn_pf_hist_kernel<int32_t><<<hist_ctas, 256, hist_smem, stream>>>(
        topk_ids.data_ptr<int32_t>(), ws_counts.data_ptr<int>(),
        static_cast<int>(S), static_cast<int>(E));
  } else {
    qpn_pf_hist_kernel<int64_t><<<hist_ctas, 256, hist_smem, stream>>>(
        topk_ids.data_ptr<int64_t>(), ws_counts.data_ptr<int>(),
        static_cast<int>(S), static_cast<int>(E));
  }
  qpn_pf_scan_schedule_kernel<<<1, 256, 0, stream>>>(
      ws_counts.data_ptr<int>(), ws_offsets.data_ptr<int>(),
      ws_cursors.data_ptr<int>(), ws_tile_exp.data_ptr<int>(),
      ws_tile_start.data_ptr<int>(), ws_tile_count.data_ptr<int>(),
      ws_num_tiles.data_ptr<int>(), static_cast<int>(E));
  const int64_t slice_bytes =
      static_cast<int64_t>(S) * 128 * static_cast<int64_t>(sizeof(half));
  const int64_t max_strip_slices =
      (slice_bytes > 0) ? ((128LL * 1024 * 1024) / slice_bytes) : 0;
  const int64_t strip_slices = std::min<int64_t>(n_slices, max_strip_slices);
  const bool use_noatomic = (topk <= 16) && (strip_slices >= 1) &&
                            (std::getenv("QPN_PF_FORCE_ATOMIC") == nullptr);
  torch::Tensor inv_perm;
  torch::Tensor y_slots;
  if (use_noatomic) {
    inv_perm = torch::empty({S}, ws_sorted_tok.options());
    y_slots = torch::empty({S, std::min<int64_t>(strip_slices * 128, K)},
                           x.options());
  }
  int* inv_perm_ptr = use_noatomic ? inv_perm.data_ptr<int>() : nullptr;

  if (topk_ids.dtype() == torch::kInt32) {
    qpn_pf_scatter_kernel<int32_t><<<hist_ctas, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
        ws_cursors.data_ptr<int>(), ws_sorted_tok.data_ptr<int>(),
        ws_sorted_wt.data_ptr<float>(), inv_perm_ptr, static_cast<int>(S),
        static_cast<int>(E), static_cast<int>(topk));
  } else {
    qpn_pf_scatter_kernel<int64_t><<<hist_ctas, 256, 0, stream>>>(
        topk_ids.data_ptr<int64_t>(), topk_weights.data_ptr<float>(),
        ws_cursors.data_ptr<int>(), ws_sorted_tok.data_ptr<int>(),
        ws_sorted_wt.data_ptr<float>(), inv_perm_ptr, static_cast<int>(S),
        static_cast<int>(E), static_cast<int>(topk));
  }

  // Configure V100 96 KiB SMEM carveout once per device so 3 CTAs/SM fit
  const int dev_idx = x.device().index();
  static std::array<std::atomic<bool>, 16> carveout_set{};
  if (dev_idx >= 0 && dev_idx < 16 &&
      !carveout_set[dev_idx].load(std::memory_order_acquire)) {
    cudaFuncSetAttribute(qpn_pf_w13_swiglu_kernel<SCALE_NVFP4_FP8_16>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(qpn_pf_w13_swiglu_kernel<SCALE_NVFP4_FP8_16_VEC4>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(qpn_pf_w13_swiglu_kernel<SCALE_MXFP4_E8M0_32>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(qpn_pf_w13_swiglu_kernel<SCALE_FP8_BLOCK_128>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(qpn_pf_w2_atomic_kernel<SCALE_NVFP4_FP8_16>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(qpn_pf_w2_atomic_kernel<SCALE_MXFP4_E8M0_32>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(qpn_pf_w2_atomic_kernel<SCALE_FP8_BLOCK_128>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(qpn_pf_w2_noatomic_kernel<SCALE_NVFP4_FP8_16>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(qpn_pf_w2_noatomic_kernel<SCALE_MXFP4_E8M0_32>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(qpn_pf_w2_noatomic_kernel<SCALE_FP8_BLOCK_128>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    carveout_set[dev_idx].store(true, std::memory_order_release);
  }

  const auto* w1_scales_ptr =
      reinterpret_cast<const uint8_t*>(w1_scales.data_ptr());
  const auto* w2_scales_ptr =
      reinterpret_cast<const uint8_t*>(w2_scales.data_ptr());

  // 2. W13 + SwiGLU -> contiguous act_sorted [S, inter]
  const dim3 grid_w13(static_cast<unsigned>(max_tiles),
                      static_cast<unsigned>(((inter >> 5) + 1) / 2));
#define LAUNCH_QPN_PF_W13(MODE_V)                                        \
  qpn_pf_w13_swiglu_kernel<MODE_V><<<grid_w13, 128, 0, stream>>>(        \
      w1_codes.data_ptr<uint8_t>(), w1_scales_ptr, g1.data_ptr<float>(), \
      g1_stride, reinterpret_cast<const half*>(x.data_ptr<at::Half>()),  \
      reinterpret_cast<half*>(ws_act.data_ptr<at::Half>()),              \
      ws_sorted_tok.data_ptr<int>(), ws_tile_exp.data_ptr<int>(),        \
      ws_tile_start.data_ptr<int>(), ws_tile_count.data_ptr<int>(),      \
      ws_num_tiles.data_ptr<int>(), static_cast<int>(N13),               \
      static_cast<int>(K), static_cast<float>(swiglu_limit))

  if (scale_mode == SCALE_FP8_BLOCK_128) {
    LAUNCH_QPN_PF_W13(SCALE_FP8_BLOCK_128);
  } else if (scale_mode == SCALE_MXFP4_E8M0_32) {
    LAUNCH_QPN_PF_W13(SCALE_MXFP4_E8M0_32);
  } else if (scale_mode == SCALE_NVFP4_FP8_16_VEC4) {
    LAUNCH_QPN_PF_W13(SCALE_NVFP4_FP8_16_VEC4);
  } else {
    LAUNCH_QPN_PF_W13(SCALE_NVFP4_FP8_16);
  }
#undef LAUNCH_QPN_PF_W13

  if (use_noatomic) {
    // 3a. Zero-atomic strip-tiled coalesced W2 -> y_slots[S, strip_cols] +
    // peak-BW weighted reduce (y_slots stays <= 64 MiB for any M up to 16K!)
    const int red_ctas =
        static_cast<int>(std::min<int64_t>(padded_rows, 32768));
    for (int64_t s0 = 0; s0 < n_slices; s0 += strip_slices) {
      const int64_t cur_slices = std::min<int64_t>(strip_slices, n_slices - s0);
      const int64_t col_offset = s0 * 128;
      const int64_t strip_cols =
          std::min<int64_t>(cur_slices * 128, K - col_offset);
      const int64_t y_stride = strip_cols;
      const dim3 grid_strip(static_cast<unsigned>(max_tiles),
                            static_cast<unsigned>(cur_slices));
#define LAUNCH_QPN_PF_W2_NA(MODE_V)                                       \
  qpn_pf_w2_noatomic_kernel<MODE_V><<<grid_strip, 256, 0, stream>>>(      \
      w2_codes.data_ptr<uint8_t>(), w2_scales_ptr, g2.data_ptr<float>(),  \
      reinterpret_cast<const half*>(ws_act.data_ptr<at::Half>()),         \
      reinterpret_cast<half*>(y_slots.data_ptr<at::Half>()),              \
      ws_tile_exp.data_ptr<int>(), ws_tile_start.data_ptr<int>(),         \
      ws_tile_count.data_ptr<int>(), ws_num_tiles.data_ptr<int>(),        \
      static_cast<int>(K), static_cast<int>(inter), static_cast<int>(s0), \
      static_cast<int>(y_stride))

      if (scale_mode == SCALE_FP8_BLOCK_128) {
        LAUNCH_QPN_PF_W2_NA(SCALE_FP8_BLOCK_128);
      } else if (scale_mode == SCALE_MXFP4_E8M0_32) {
        LAUNCH_QPN_PF_W2_NA(SCALE_MXFP4_E8M0_32);
      } else {
        LAUNCH_QPN_PF_W2_NA(SCALE_NVFP4_FP8_16);
      }
#undef LAUNCH_QPN_PF_W2_NA

      const int red_threads = std::min<int>(
          256, std::max<int>(32, static_cast<int>(strip_cols / 8)));
      qpn_pf_reduce_topk_f16_kernel<<<red_ctas, red_threads, 0, stream>>>(
          reinterpret_cast<const half*>(y_slots.data_ptr<at::Half>()),
          inv_perm_ptr, topk_weights.data_ptr<float>(),
          reinterpret_cast<half*>(output.data_ptr<at::Half>()), shared_ptr,
          gate_ptr, static_cast<int>(M), static_cast<int>(padded_rows),
          static_cast<int>(K), static_cast<int>(topk), scale_0125,
          static_cast<int>(col_offset), static_cast<int>(strip_cols),
          static_cast<int>(y_stride));
    }
  } else {
    const dim3 grid_w2(static_cast<unsigned>(max_tiles),
                       static_cast<unsigned>(n_slices));
    // 3b. L2-slice FP32 atomicAdd fallback (very large M or topk > 16)
    C10_CUDA_CHECK(cudaMemsetAsync(
        ws_accum_f32.data_ptr<float>(), 0,
        static_cast<size_t>(n_slices) * M * 128 * sizeof(float), stream));
#define LAUNCH_QPN_PF_W2(MODE_V)                                              \
  qpn_pf_w2_atomic_kernel<MODE_V><<<grid_w2, 256, 0, stream>>>(               \
      w2_codes.data_ptr<uint8_t>(), w2_scales_ptr, g2.data_ptr<float>(),      \
      reinterpret_cast<const half*>(ws_act.data_ptr<at::Half>()),             \
      ws_accum_f32.data_ptr<float>(), ws_sorted_tok.data_ptr<int>(),          \
      ws_sorted_wt.data_ptr<float>(), ws_tile_exp.data_ptr<int>(),            \
      ws_tile_start.data_ptr<int>(), ws_tile_count.data_ptr<int>(),           \
      ws_num_tiles.data_ptr<int>(), static_cast<int>(M), static_cast<int>(K), \
      static_cast<int>(inter))

    if (scale_mode == SCALE_FP8_BLOCK_128) {
      LAUNCH_QPN_PF_W2(SCALE_FP8_BLOCK_128);
    } else if (scale_mode == SCALE_MXFP4_E8M0_32) {
      LAUNCH_QPN_PF_W2(SCALE_MXFP4_E8M0_32);
    } else {
      LAUNCH_QPN_PF_W2(SCALE_NVFP4_FP8_16);
    }
#undef LAUNCH_QPN_PF_W2

    const int fin_vecs = static_cast<int>(padded_rows * (K >> 3));
    const int fin_ctas = std::min((fin_vecs + 255) / 256, 320);
    qpn_pf_finalize_f16_kernel<<<fin_ctas, 256, 0, stream>>>(
        ws_accum_f32.data_ptr<float>(),
        reinterpret_cast<half*>(output.data_ptr<at::Half>()), shared_ptr,
        gate_ptr, static_cast<int>(M), static_cast<int>(padded_rows),
        static_cast<int>(K), scale_0125);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#include "skinny_gguf_qpn_prefill_iq4.cuh"
#include "skinny_gguf_lattice_prefill_sm70.cuh"
