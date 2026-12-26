// SPDX-License-Identifier: Apache-2.0
// GGUF IQ4_XS gate/up + Q4_K affine down prefill path for the standalone
// skinny extension (1Cat-vLLM v1.6.1, SM70).
//
// Reuses the vendored skinny_moe_qpn_prefill_sm70 (NVFP4) pipeline shape:
// hist -> scan/schedule -> scatter -> BM=64 tiled w13+SiLU -> BM=64 tiled
// w2 -> weighted topk reduce. The IQ4 gate/up kernels read canonical GGUF
// fp16 stats [E, K/32, N] and decode with dequant8_iq4nl; the Q4_K down
// kernel reads our packed half2 (scale,min) [E, K/32, N] and decodes with
// dequant8_affine4. No torch routing glue and each weight tile is loaded
// once per up to 64 rows of an expert (vs once per slot in the decode
// kernels used by patch 07's old prefill fallback).

#define SKINNY_MMA_8N8K4(C, A0, A1, B0, B1)                         \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

namespace {

constexpr int kGgufPfTileM = 64;

// v11: w13 gate/up IQ4_XS decode from a 256-entry shared half2 LUT indexed by
// the original k-pair byte (v11 QPN byte-pair packing: byte j = k 2j, 2j+1).
__device__ __forceinline__ void qf_dequant8_iq4nl(unsigned q, half2 sc2,
                                                  const half2* lut,
                                                  half2 out[4]) {
  out[0] = __hmul2(lut[q & 0xFFu], sc2);
  out[1] = __hmul2(lut[(q >> 8) & 0xFFu], sc2);
  out[2] = __hmul2(lut[(q >> 16) & 0xFFu], sc2);
  out[3] = __hmul2(lut[q >> 24], sc2);
}

// ---------------------------------------------------------------------------
// BM=64, BN_inter=128, BK=64 w13+SiLU for two separate IQ4_XS QPN banks.
// 128 threads = 4 warps, each warp owns one distinct 32-col N tile over all
// 64 M rows (MB=8): halves the IQ4 LUT decode work vs the old WM=2/WN=2 map
// (which decoded the same B tile twice for rows 0-31 and 32-63).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 2) skinny_gguf_qf_w13_silu_kernel(
    const uint8_t* __restrict__ gcodes, const uint8_t* __restrict__ gstats,
    const uint8_t* __restrict__ ucodes, const uint8_t* __restrict__ ustats,
    const half* __restrict__ x, half* __restrict__ act_sorted,
    const int* __restrict__ sorted_tok, const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start, const int* __restrict__ tile_count,
    const int* __restrict__ num_tiles, int N, int K) {
  constexpr int BM = 64;
  constexpr int BK = 64;
  constexpr int MB = 8;
  constexpr int AS_STRIDE = BK + 8;

  const int t_idx = blockIdx.x;
  if (t_idx >= *num_tiles) return;
  const int e = tile_exp[t_idx];
  const int m_start = tile_start[t_idx];
  const int rows = tile_count[t_idx];
  if (rows <= 0) return;

  const int tid = threadIdx.x;  // 0..127
  const int lane = tid & 31;
  const int wid = tid >> 5;     // 0..3 -> distinct 32-col N tiles
  const int wn = wid;

  const int n_tiles = N >> 5;
  const int tile = blockIdx.y * 4 + wn;
  const bool valid = (tile < n_tiles);
  const int safe_tile = valid ? tile : 0;

  union SharedW13Fast {
    half As[2][BM][AS_STRIDE];  // 18,432 B
    half s_out[BM][136];        // 17,408 B
  };
  __shared__ __align__(16) SharedW13Fast smem;
  __shared__ const half* xrows[BM];
  __shared__ __align__(16) half2 iq4_lut[256];

  if (tid < BM) {
    xrows[tid] = (tid < rows)
                     ? (x + static_cast<size_t>(sorted_tok[m_start + tid]) * K)
                     : nullptr;
  }
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int scol = qp * 8 + r;
  const int G = K >> 4;  // 16-code code groups
  const int SG = K >> 5; // 32-code scale groups

  const uint2* cbg = reinterpret_cast<const uint2*>(gcodes) +
                     (static_cast<size_t>(e) * n_tiles + safe_tile) * G * 32 +
                     lane;
  const uint2* cbu = reinterpret_cast<const uint2*>(ucodes) +
                     (static_cast<size_t>(e) * n_tiles + safe_tile) * G * 32 +
                     lane;
  const uint16_t* sbg =
      reinterpret_cast<const uint16_t*>(gstats) +
      static_cast<size_t>(e) * SG * N;
  const uint16_t* sbu =
      reinterpret_cast<const uint16_t*>(ustats) +
      static_cast<size_t>(e) * SG * N;

  float cg[MB][8] = {};
  float cu[MB][8] = {};

  // 64 rows x 8 uint4s = 512 uint4s / 128 threads = 4 uint4s/thread
  const int ar0 = tid >> 3;
  const int ac = (tid & 7) * 8;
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

  // Build the 256-entry half2 LUT once per block (2 entries per thread).
  {
    const uint32_t lut_bias_bits = 0x64806480u;
    const half2 lut_bias = *reinterpret_cast<const half2*>(&lut_bias_bits);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t idx = tid + u * 128;
      const uint32_t v = iq4nl_values(idx);
      const uint32_t halves = 0x64006400u | (v & 0xFFu) |
                              (((v >> 8) & 0xFFu) << 16);
      iq4_lut[idx] =
          __hsub2(*reinterpret_cast<const half2*>(&halves), lut_bias);
    }
  }

  uint2 qg0 = make_uint2(0, 0), qg1 = make_uint2(0, 0);
  uint2 qu0 = make_uint2(0, 0), qu1 = make_uint2(0, 0);
  half svg = __float2half(0.f), svu = __float2half(0.f);
  if (valid) {
    qg0 = __ldg(cbg);
    qg1 = __ldg(cbg + 32);
    qu0 = __ldg(cbu);
    qu1 = __ldg(cbu + 32);
    svg = __ushort_as_half(sbg[static_cast<size_t>(safe_tile) * 32 + scol]);
    svu = __ushort_as_half(sbu[static_cast<size_t>(safe_tile) * 32 + scol]);
  }
  __syncthreads();

  const int active_mb = (rows + 7) >> 3;
  int cur_buf = 0;
  const int n_ksteps = (K + BK - 1) / BK;

  for (int ks = 0; ks < n_ksteps; ++ks) {
    if (ks + 1 < n_ksteps) load_a((ks + 1) * BK);

#pragma unroll
    for (int sgi = 0; sgi < 2; ++sgi) {
      const int sg = ks * 2 + sgi;
      if (sg >= SG) break;
      const int k_loc = sgi * 32;
      const uint2 c_g0 = qg0, c_g1 = qg1;
      const uint2 c_u0 = qu0, c_u1 = qu1;
      const half c_sg = svg, c_su = svu;
      if (valid && sg + 1 < SG) {
        const size_t o0 = static_cast<size_t>(2 * (sg + 1)) * 32;
        qg0 = __ldg(cbg + o0);
        qg1 = __ldg(cbg + o0 + 32);
        qu0 = __ldg(cbu + o0);
        qu1 = __ldg(cbu + o0 + 32);
        svg = __ushort_as_half(
            sbg[static_cast<size_t>(sg + 1) * N + safe_tile * 32 + scol]);
        svu = __ushort_as_half(
            sbu[static_cast<size_t>(sg + 1) * N + safe_tile * 32 + scol]);
      }
      if (valid) {
        const half2 scg = __halves2half2(c_sg, c_sg);
        const half2 scu = __halves2half2(c_su, c_su);
        half2 bg0[8], bu0[8];
        qf_dequant8_iq4nl(c_g0.x, scg, iq4_lut, bg0 + 0);
        qf_dequant8_iq4nl(c_g0.y, scg, iq4_lut, bg0 + 4);
        qf_dequant8_iq4nl(c_u0.x, scu, iq4_lut, bu0 + 0);
        qf_dequant8_iq4nl(c_u0.y, scu, iq4_lut, bu0 + 4);
        const unsigned* BG0 = reinterpret_cast<const unsigned*>(bg0);
        const unsigned* BU0 = reinterpret_cast<const unsigned*>(bu0);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          if (mb >= active_mb) continue;
          const int rr = r + mb * 8;
          const uint4 a01 = *reinterpret_cast<const uint4*>(
              &smem.As[cur_buf][rr][k_loc + 0]);
          const uint4 a23 = *reinterpret_cast<const uint4*>(
              &smem.As[cur_buf][rr][k_loc + 8]);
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
        qf_dequant8_iq4nl(c_g1.x, scg, iq4_lut, bg1 + 0);
        qf_dequant8_iq4nl(c_g1.y, scg, iq4_lut, bg1 + 4);
        qf_dequant8_iq4nl(c_u1.x, scu, iq4_lut, bu1 + 0);
        qf_dequant8_iq4nl(c_u1.y, scu, iq4_lut, bu1 + 4);
        const unsigned* BG1 = reinterpret_cast<const unsigned*>(bg1);
        const unsigned* BU1 = reinterpret_cast<const unsigned*>(bu1);
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
          if (mb >= active_mb) continue;
          const int rr = r + mb * 8;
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

  // SMEM-staged SwiGLU epilogue; round gate/up through fp16 like the GGUF
  // decode w13 kernel (and the canonical GGUF path's fp16 gate/up outputs).
  __syncthreads();
  if (valid) {
    const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int col_a = (lane & 2);
    const int nbase = wn * 32 + qp * 8;
    auto silu_mul = [](float g, float u) -> half {
      const float gf = __half2float(__float2half_rn(g));
      const float uf = __half2float(__float2half_rn(u));
      return __float2half_rn((gf / (1.f + __expf(-gf))) * uf);
    };
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int r0 = mb * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r0][nbase + col_a]) =
            __halves2half2(silu_mul(cg[mb][0], cu[mb][0]),
                           silu_mul(cg[mb][1], cu[mb][1]));
        *reinterpret_cast<half2*>(&smem.s_out[r0][nbase + col_a + 4]) =
            __halves2half2(silu_mul(cg[mb][4], cu[mb][4]),
                           silu_mul(cg[mb][5], cu[mb][5]));
      }
      if (r2 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r2][nbase + col_a]) =
            __halves2half2(silu_mul(cg[mb][2], cu[mb][2]),
                           silu_mul(cg[mb][3], cu[mb][3]));
        *reinterpret_cast<half2*>(&smem.s_out[r2][nbase + col_a + 4]) =
            __halves2half2(silu_mul(cg[mb][6], cu[mb][6]),
                           silu_mul(cg[mb][7], cu[mb][7]));
      }
    }
  }
  __syncthreads();

  const int base_col = blockIdx.y * 128;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int vid = tid + i * 128;  // 0..1023 = 64 rows x 16 uint4s
    const int orow = vid >> 4;
    const int ocol8 = (vid & 15) * 8;
    if (orow < rows && base_col + ocol8 < N) {
      *reinterpret_cast<uint4*>(act_sorted +
                                static_cast<size_t>(m_start + orow) * N +
                                base_col + ocol8) =
          *reinterpret_cast<const uint4*>(&smem.s_out[orow][ocol8]);
    }
  }
}

// ---------------------------------------------------------------------------
// BM=64, BN=128, BK=32 Q4_K affine down (acts_sorted -> y_slots [S, N]).
// 256 threads = 8 warps (WM=4 -> 16 rows/warp, WN=2 -> 64 cols/warp).
// Reads qscales int32 = half2(scale, min) [E, K/32, N].
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 3) skinny_gguf_qf_w2_affine_kernel(
    const uint8_t* __restrict__ qcodes, const int* __restrict__ qscales,
    const half* __restrict__ act_sorted, half* __restrict__ y_slots,
    const int* __restrict__ tile_exp, const int* __restrict__ tile_start,
    const int* __restrict__ tile_count, const int* __restrict__ num_tiles,
    int N, int K) {
  constexpr int BM = 64;
  constexpr int BK = 32;
  constexpr int MB = 2;
  constexpr int AS_STRIDE = BK + 8;

  const int t_idx = blockIdx.x;
  if (t_idx >= *num_tiles) return;
  const int n_blk = blockIdx.y;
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

  union SharedW2Affine {
    struct {
      half As[2][BM][AS_STRIDE];  // 10,240 B
      uint4 Bs_lo[2][4][2][32];   //  8,192 B
      uint4 Bs_hi[2][4][2][32];   //  8,192 B
    } ml;
    half s_out[BM][136];          // 17,408 B
  };
  __shared__ __align__(16) SharedW2Affine smem;

  const int a_r = tid >> 2;
  const int a_c = (tid & 3) * 8;
  const half* a_row_ptr =
      (a_r < rows)
          ? (act_sorted + static_cast<size_t>(m_start + a_r) * K + a_c)
          : nullptr;

  const int b_tile = wid >> 1;  // 0..3
  const int b_g = wid & 1;      // 0..1 (16-code group within BK=32)
  const int b_tn = n_blk * 4 + b_tile;
  const bool b_valid = (b_tn < n_tiles);
  const int b_phys_tile = b_valid ? b_tn : 0;

  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int scol = qp * 8 + r;
  const int G = K >> 4;
  const int SG = K >> 5;

  const uint2* cb_b =
      reinterpret_cast<const uint2*>(qcodes) +
      (static_cast<size_t>(e) * n_tiles + b_phys_tile) * G * 32 + lane;
  const int* sb_e =
      qscales + static_cast<size_t>(e) * SG * N;
  const size_t sc_col = static_cast<size_t>(b_phys_tile) * 32 + scol;

  uint4 a_reg = a_row_ptr
                    ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr))
                    : make_uint4(0, 0, 0, 0);
  uint2 q_reg = make_uint2(0, 0);
  int sc_reg = 0;
  if (b_valid) {
    q_reg = __ldg(cb_b + static_cast<size_t>(b_g) * 32);
    sc_reg = __ldg(sb_e + sc_col);
  }
  *reinterpret_cast<uint4*>(&smem.ml.As[0][a_r][a_c]) = a_reg;
  {
    const half2 scmn = *reinterpret_cast<const half2*>(&sc_reg);
    const half2 sc2 = __low2half2(scmn);
    const half2 mn2 = __high2half2(scmn);
    half2 d0[4], d1[4];
    dequant8_affine4(q_reg.x, sc2, mn2, d0);
    dequant8_affine4(q_reg.y, sc2, mn2, d1);
    smem.ml.Bs_lo[0][b_tile][b_g][lane] = *reinterpret_cast<const uint4*>(d0);
    smem.ml.Bs_hi[0][b_tile][b_g][lane] = *reinterpret_cast<const uint4*>(d1);
  }
  __syncthreads();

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
        sc_reg = __ldg(sb_e + static_cast<size_t>(ks + 1) * N + sc_col);
      }
    }

    const bool w_active = (m_off < rows) && (tn0 < n_tiles);
    if (w_active) {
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
          if (m_off + mb * 8 >= rows) continue;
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
    }

    if (ks + 1 < n_ksteps) {
      *reinterpret_cast<uint4*>(&smem.ml.As[nxt][a_r][a_c]) = a_reg;
      const half2 scmn = *reinterpret_cast<const half2*>(&sc_reg);
      const half2 sc2 = __low2half2(scmn);
      const half2 mn2 = __high2half2(scmn);
      half2 d0[4], d1[4];
      dequant8_affine4(q_reg.x, sc2, mn2, d0);
      dequant8_affine4(q_reg.y, sc2, mn2, d1);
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
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int vid = tid + i * 256;  // 0..1023 = 64 rows x 16 uint4s
    const int orow = vid >> 4;
    const int ocol8 = (vid & 15) * 8;
    if (orow < rows && base_col + ocol8 < N) {
      *reinterpret_cast<uint4*>(
          y_slots + static_cast<size_t>(m_start + orow) * N + base_col +
          ocol8) = *reinterpret_cast<const uint4*>(&smem.s_out[orow][ocol8]);
    }
  }
}

}  // namespace

// output/act/down for IQ4_XS gate/up + Q4_K affine down prefill.
void skinny_gguf_moe_qpn_prefill_sm70(
    torch::Tensor output, torch::Tensor x, torch::Tensor topk_ids,
    torch::Tensor topk_weights, torch::Tensor g_codes, torch::Tensor g_stats,
    torch::Tensor u_codes, torch::Tensor u_stats, torch::Tensor d_codes,
    torch::Tensor d_scales, int64_t num_experts) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous() &&
                  x.dim() == 2,
              "gguf prefill: x must be contiguous CUDA fp16 [M, hidden]");
  TORCH_CHECK(output.is_cuda() && output.dtype() == torch::kHalf &&
                  output.is_contiguous() && output.dim() == 2 &&
                  output.size(0) == x.size(0),
              "gguf prefill: output must be contiguous CUDA fp16 [M, hidden]");
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() &&
                  topk_ids.dim() == 2 &&
                  (topk_ids.dtype() == torch::kInt32 ||
                   topk_ids.dtype() == torch::kLong),
              "gguf prefill: topk_ids must be contiguous int32/int64 [M, topk]");
  TORCH_CHECK(topk_weights.is_cuda() && topk_weights.is_contiguous() &&
                  topk_weights.dtype() == torch::kFloat &&
                  topk_weights.sizes() == topk_ids.sizes(),
              "gguf prefill: topk_weights must be contiguous float [M, topk]");
  for (const auto& t :
       {g_codes, g_stats, u_codes, u_stats, d_codes, d_scales, topk_ids,
        topk_weights}) {
    TORCH_CHECK(t.device() == x.device(),
                "gguf prefill: all tensors must share a device");
  }
  TORCH_CHECK(g_codes.scalar_type() == torch::kUInt8 && g_codes.is_contiguous() &&
                  u_codes.scalar_type() == torch::kUInt8 &&
                  u_codes.is_contiguous() &&
                  d_codes.scalar_type() == torch::kUInt8 &&
                  d_codes.is_contiguous(),
              "gguf prefill: QPN codes must be contiguous uint8");
  TORCH_CHECK(g_stats.scalar_type() == torch::kUInt8 &&
                  g_stats.is_contiguous() &&
                  u_stats.scalar_type() == torch::kUInt8 &&
                  u_stats.is_contiguous(),
              "gguf prefill: fp16 stats must be contiguous uint8 views");
  TORCH_CHECK(d_scales.scalar_type() == torch::kInt &&
                  d_scales.is_contiguous(),
              "gguf prefill: affine stats must be contiguous int32");

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = output.size(1);
  const int64_t topk = topk_ids.size(1);
  const int64_t S = M * topk;
  const int64_t E = num_experts;
  TORCH_CHECK(M > 0 && topk >= 1 && topk <= 16 && E > 0 && E <= 1024,
              "gguf prefill: invalid M/topk/experts");
  TORCH_CHECK(K % 64 == 0 && N % 32 == 0,
              "gguf prefill: K%64 and N%32 required");
  TORCH_CHECK(g_codes.numel() % (E * (K >> 1)) == 0,
              "gguf prefill: gate codes size mismatch");
  const int64_t inter = g_codes.numel() / (E * (K >> 1));
  TORCH_CHECK(inter > 0 && inter % 32 == 0, "gguf prefill: inter % 32");
  TORCH_CHECK(g_codes.numel() == E * inter * (K >> 1) &&
                  u_codes.numel() == E * inter * (K >> 1) &&
                  g_stats.numel() == E * (K >> 5) * inter * 2 &&
                  u_stats.numel() == E * (K >> 5) * inter * 2 &&
                  d_codes.numel() == E * N * (inter >> 1) &&
                  d_scales.numel() == E * (inter >> 5) * N,
              "gguf prefill: bank sizes disagree with E/inter/K/N");

  auto stream = at::cuda::getCurrentCUDAStream();
  const int dev_idx = x.device().index();
  static std::array<std::atomic<bool>, 16> carveout_set{};
  if (dev_idx >= 0 && dev_idx < 16 &&
      !carveout_set[dev_idx].load(std::memory_order_acquire)) {
    cudaFuncSetAttribute(skinny_gguf_qf_w13_silu_kernel,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(skinny_gguf_qf_w2_affine_kernel,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    carveout_set[dev_idx].store(true, std::memory_order_release);
  }

  const int64_t max_tiles = (S + kGgufPfTileM - 1) / kGgufPfTileM + E;
  const auto i32 = x.options().dtype(torch::kInt);
  auto counts = torch::empty({E}, i32);
  auto offsets = torch::empty({E + 1}, i32);
  auto cursors = torch::empty({E}, i32);
  auto sorted_tok = torch::empty({S}, i32);
  auto sorted_wt = torch::empty({S}, x.options().dtype(torch::kFloat));
  auto inv_perm = torch::empty({S}, i32);
  auto tile_exp = torch::empty({max_tiles}, i32);
  auto tile_start = torch::empty({max_tiles}, i32);
  auto tile_count = torch::empty({max_tiles}, i32);
  auto num_tiles = torch::empty({1}, i32);
  auto act = torch::empty({S, inter}, x.options());
  auto y_slots = torch::empty({S, N}, x.options());

  C10_CUDA_CHECK(
      cudaMemsetAsync(counts.data_ptr<int>(), 0, E * sizeof(int), stream));
  const int hist_ctas = static_cast<int>(std::min<int64_t>((S + 255) / 256, 256));
  const size_t hist_smem = (E <= 1024) ? static_cast<size_t>(E) * sizeof(int) : 0;
  if (topk_ids.scalar_type() == torch::kInt32) {
    qpn_pf_hist_kernel<int32_t><<<hist_ctas, 256, hist_smem, stream>>>(
        topk_ids.data_ptr<int32_t>(), counts.data_ptr<int>(), static_cast<int>(S),
        static_cast<int>(E));
  } else {
    qpn_pf_hist_kernel<int64_t><<<hist_ctas, 256, hist_smem, stream>>>(
        topk_ids.data_ptr<int64_t>(), counts.data_ptr<int>(), static_cast<int>(S),
        static_cast<int>(E));
  }
  qpn_pf_scan_schedule_kernel<<<1, 256, 0, stream>>>(
      counts.data_ptr<int>(), offsets.data_ptr<int>(), cursors.data_ptr<int>(),
      tile_exp.data_ptr<int>(), tile_start.data_ptr<int>(),
      tile_count.data_ptr<int>(), num_tiles.data_ptr<int>(),
      static_cast<int>(E));
  if (topk_ids.scalar_type() == torch::kInt32) {
    qpn_pf_scatter_kernel<int32_t><<<hist_ctas, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
        cursors.data_ptr<int>(), sorted_tok.data_ptr<int>(),
        sorted_wt.data_ptr<float>(), inv_perm.data_ptr<int>(),
        static_cast<int>(S), static_cast<int>(E), static_cast<int>(topk));
  } else {
    qpn_pf_scatter_kernel<int64_t><<<hist_ctas, 256, 0, stream>>>(
        topk_ids.data_ptr<int64_t>(), topk_weights.data_ptr<float>(),
        cursors.data_ptr<int>(), sorted_tok.data_ptr<int>(),
        sorted_wt.data_ptr<float>(), inv_perm.data_ptr<int>(),
        static_cast<int>(S), static_cast<int>(E), static_cast<int>(topk));
  }

  const dim3 grid_w13(static_cast<unsigned>(max_tiles),
                      static_cast<unsigned>((inter + 127) / 128));
  skinny_gguf_qf_w13_silu_kernel<<<grid_w13, 128, 0, stream>>>(
      g_codes.data_ptr<uint8_t>(), g_stats.data_ptr<uint8_t>(),
      u_codes.data_ptr<uint8_t>(), u_stats.data_ptr<uint8_t>(),
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<half*>(act.data_ptr<at::Half>()),
      sorted_tok.data_ptr<int>(), tile_exp.data_ptr<int>(),
      tile_start.data_ptr<int>(), tile_count.data_ptr<int>(),
      num_tiles.data_ptr<int>(), static_cast<int>(inter), static_cast<int>(K));

  const dim3 grid_w2(static_cast<unsigned>(max_tiles),
                     static_cast<unsigned>((N + 127) / 128));
  skinny_gguf_qf_w2_affine_kernel<<<grid_w2, 256, 0, stream>>>(
      d_codes.data_ptr<uint8_t>(), d_scales.data_ptr<int>(),
      reinterpret_cast<const half*>(act.data_ptr<at::Half>()),
      reinterpret_cast<half*>(y_slots.data_ptr<at::Half>()),
      tile_exp.data_ptr<int>(), tile_start.data_ptr<int>(),
      tile_count.data_ptr<int>(), num_tiles.data_ptr<int>(),
      static_cast<int>(N), static_cast<int>(inter));

  const int red_threads =
      static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(32, N / 8)));
  qpn_pf_reduce_topk_f16_kernel<<<static_cast<unsigned>(M), red_threads, 0,
                                  stream>>>(
      reinterpret_cast<const half*>(y_slots.data_ptr<at::Half>()),
      inv_perm.data_ptr<int>(), topk_weights.data_ptr<float>(),
      reinterpret_cast<half*>(output.data_ptr<at::Half>()), nullptr, nullptr,
      static_cast<int>(M), static_cast<int>(M), static_cast<int>(N),
      static_cast<int>(topk), false, 0, static_cast<int>(N),
      static_cast<int>(N));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
