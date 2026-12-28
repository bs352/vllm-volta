// Qwen4 GGUF Q6_K LM-head on SM70 via FP16 tensor cores (mma.sync.m8n8k4, f32 accumulate).
// ext v0.22.0, used by patch 24 for the LM-head GEMV at M >= 2 only. The draft
// top1 kernel stays on the dp4a path of skinny_gguf_q6k_sm70.cuh: at M=2 the HMMA
// version measured slower inside the engine (433us vs 344us per call on a 76032-row
// shard) although it wins standalone, see "what bounds it" below.
//
// Why: the dp4a kernel in skinny_gguf_q6k_sm70.cuh does not amortize over M (one
// instruction stream per token row: M=1 486us / M=5 995us / M=8 1378us for a
// 124160-row shard, sustained under the 150 W cap). Here every weight is decoded
// once and fed to all token rows through the tensor core, so the cost barely moves
// with M: 473 / 481 / 566 / 555 / 731us at M = 1 / 2 / 5 / 8 / 10, against ggml
// MMQ at 1861us for M=10.
//
// What bounds it: standalone under the 150 W cap the card cannot stream HBM
// faster than ~477 GB/s, and a kernel that only reads the same 222 MB takes 467us,
// so M=1 is at that floor for both kernels (nothing to gain there). Inside an
// engine step the cap pushes the SM clock further down (~700 MHz), and there the
// HMMA kernel is not at the floor any more: it tracks the clock while the dp4a and
// ggml kernels do not. On the 76032-row engine shard at a locked 700 MHz:
// M=5 460us vs dp4a 779us, M=10 641us vs ggml MMQ 1258us, M=1 327us vs dp4a ~290us,
// which is why M=1 and the draft top1 are left alone.
// Tried and not taken: fully coalesced weight loads (no change), reading the
// canonical [N, 1680] layout instead of the padded copy (correct, but slower at
// M >= 8), 16 warps per SM through a 128-register cap and no shared-memory x
// (spills, no gain at low clocks). Kept because it is exact and simpler: the row
// scale folded into the weights (saves the per-tile accumulator unload and 20% of
// the instructions; no measurable time on its own).
//
// Layout: the caller passes `raw` padded per superblock, i.e. [N, 1792] uint8 with
// each canonical 210-byte Q6_K block (ql[128] | qh[64] | scales[16] | d fp16) in a
// 224-byte slot so that every ql/qh tile is 16B aligned (128-bit loads).
// Build it once when the weights are loaded, never on the decode path: the first
// call may sit inside a CUDA graph capture. F.pad(raw.view(N, 8, 210), (0, 14)).
//
// Math: A = W + 32 is an integer in 0..63, built as (nibble | hi2 << 4) with no
// arithmetic, turned into fp16 through the 1024-magic-number trick plus one exact
// half2 subtract of 1056 (= 1024 + 32), then multiplied by this thread's row scale
// (d * scale). x stays fp16 (not requantized). The only rounding beyond that is one
// fp16 rounding of W * scale (relative 2^-11): max deviation from the exact fp32
// result 1.5e-3, against 2.5e-2 for ggml's own q8 requantization of x; argmax equals
// the exact result for M = 1..10.
//
// Volta mma.m8n8k4 is four independent 8x8x4 products per warp (PTX ISA 9.7.14.5.1):
// quadrant q = (laneid >> 2) & 3, c = laneid & 3, high = laneid >> 4. Thread holds
// A[row = c + 4*high][k..k+3], B[k..k+3][col = c + 4*high], and 8 C values at
// row = (c & 1) + (i & 2) + 4*high, col = (i & 4) + (c & 2) + (i & 1).
// So one warp covers 32 vocab rows x 8 tokens per instruction. A C element at row
// r is always produced from the A fragment of vocab row r, wherever it is held, so
// pre-scaling each thread's weights with its own row scale is exact and no scale
// shuffles are needed: the accumulators run across all 128 tiles of the row.
#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace gguf_skinny_q6k_hmma_sm70 {

constexpr int kK = 2048;
constexpr int kBlocksPerRow = 8;
constexpr int kBlockBytes = 210;
constexpr int kSlot = 224;                 // 210 B payload + 14 B zero pad, 16B aligned
constexpr int kRowBytes = kBlocksPerRow * kSlot;  // 1792
constexpr int kWarps = 4;                  // 128 threads per block
constexpr int kRowsPerWarp = 32;           // 4 quadrants x 8 rows
constexpr int kTilesPerBlock = 16;         // 16-k tiles per Q6_K block (256 weights)

__device__ __forceinline__ void mma_884(float (&c)[8], unsigned a01, unsigned a23,
                                        unsigned b01, unsigned b23) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a01), "r"(a23), "r"(b01), "r"(b23));
}

// (v0, v1) or (v2, v3) of V (four int8 = W + 32) as half2 (W * s, W * s): each
// byte is made the low byte of a half whose high byte is 0x64 (1024.0h; little
// endian words [v0, 0x64, v1, 0x64]), the exact integer subtraction 1024 + v -
// 1056 = v - 32 comes first, and only then the row scale is applied. Folding the
// scale into the weights costs one fp16 rounding of W * s (relative 2^-11) and
// lets the MMA accumulators run across all 128 tiles, instead of zeroing /
// unloading / rescaling them per 16-k tile. The order matters: fma(1024 + v, s,
// -1056 * s) rounds (1024 + v) * s at ulp = s before cancelling (measured 7e-2).
__device__ __forceinline__ unsigned a_frag(unsigned V, unsigned sel, unsigned s2) {
  const unsigned magic = __byte_perm(V, 0x64006400u, sel);
  const unsigned kMinus1056 = 0x64206420u;  // (1056.0h, 1056.0h)
  unsigned w, r;
  asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(w) : "r"(magic), "r"(kMinus1056));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(w), "r"(s2));
  return r;
}

// One 16-k tile. TT = tile index inside the Q6_K block (0..15), compile time.
// TT bits: [3] = 128-weight chunk c8, [2] = high/low nibble, [1] = ql chunk
// bit 1 (also the qh 2-bit field pair), [0] = r bit 4 (qh 16B chunk).
//   ql tile at ((TT>>3)<<6) + ((TT&3)<<4), qh tile at 128 + ((TT>>3)<<5) + ((TT&1)<<4),
//   nibble = high when TT bit 2 is set, 2-bit field shift = 4*bit2 + 2*bit1,
//   scale byte index = TT.
template <int TT, int OCT>
__device__ __forceinline__ void tile_compute(const uint4 Q, const uint4 H,
                                             const unsigned (&scw)[4], float df,
                                             int u0, const half* sx, int col, int M,
                                             float (&acc)[OCT][8]) {
  constexpr int SHIFT = ((TT >> 2) & 1) * 4 + ((TT >> 1) & 1) * 2;
  constexpr bool kHigh = (TT >> 2) & 1;
  const unsigned qw[4] = {Q.x, Q.y, Q.z, Q.w};
  const unsigned hw[4] = {H.x, H.y, H.z, H.w};
  const int sc8 = static_cast<signed char>(
      (scw[TT >> 2] >> (8 * (TT & 3))) & 0xFF);
  const float s = df * static_cast<float>(sc8);  // scale of this thread's A row
  const unsigned s2 = *reinterpret_cast<const unsigned*>(&__floats2half2_rn(s, s));
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const unsigned N = kHigh ? ((qw[ks] >> 4) & 0x0F0F0F0Fu)
                             : (qw[ks] & 0x0F0F0F0Fu);
    const unsigned HI = SHIFT ? ((hw[ks] >> SHIFT) & 0x03030303u)
                              : (hw[ks] & 0x03030303u);
    const unsigned V = N | (HI << 4);
    const unsigned a01 = a_frag(V, 0x7150u, s2);
    const unsigned a23 = a_frag(V, 0x7352u, s2);
#pragma unroll
    for (int o = 0; o < OCT; ++o) {
      const int cc = col + 8 * o;
      unsigned b01 = 0u, b23 = 0u;
      if (cc < M) {
        // sx word index is swizzled per token row (w ^ ((m & 7) << 2)) to avoid
        // bank conflicts across the 8 token columns a warp reads at once.
        const uint2 bb = *reinterpret_cast<const uint2*>(
            sx + cc * kK + (((u0 + ks) ^ (cc & 7)) << 2));
        b01 = bb.x;
        b23 = bb.y;
      }
      mma_884(acc[o], a01, a23, b01, b23);
    }
  }
}

struct Grp {
  uint4 Q[4];
  uint4 H[2];
};

// Tile TT (0..15) of one group's block: Q chunk 2*((TT>>1)&1) + (TT&1), qh chunk TT&1.
template <int TT, int OCT>
__device__ __forceinline__ void tile_at(const Grp& g, const unsigned (&scw)[4],
                                        float df, int sb, const half* sx, int col,
                                        int M, float (&acc)[OCT][8]) {
  constexpr int r16 = TT & 1, b1 = (TT >> 1) & 1;
  tile_compute<TT, OCT>(g.Q[2 * b1 + r16], g.H[r16], scw, df, sb * 64 + TT * 4,
                        sx, col, M, acc);
}
#define Q6K_TILE_ARGS g, scw, df, sb, sx, col, M, acc
#define Q6K_TILES(C8)                                                           \
  tile_at<((C8) << 3) + 0, OCT>(Q6K_TILE_ARGS);                                 \
  tile_at<((C8) << 3) + 1, OCT>(Q6K_TILE_ARGS);                                 \
  tile_at<((C8) << 3) + 2, OCT>(Q6K_TILE_ARGS);                                 \
  tile_at<((C8) << 3) + 3, OCT>(Q6K_TILE_ARGS);                                 \
  tile_at<((C8) << 3) + 4, OCT>(Q6K_TILE_ARGS);                                 \
  tile_at<((C8) << 3) + 5, OCT>(Q6K_TILE_ARGS);                                 \
  tile_at<((C8) << 3) + 6, OCT>(Q6K_TILE_ARGS);                                 \
  tile_at<((C8) << 3) + 7, OCT>(Q6K_TILE_ARGS);

template <int OCT>
__global__ __launch_bounds__(128) void q6k_hmma_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ raw,
    half* __restrict__ out, int n_rows, int M, int gw_total) {
  extern __shared__ __align__(16) unsigned char smem[];
  half* sx = reinterpret_cast<half*>(smem);  // [M][2048], word-swizzled per row

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q = (lane >> 2) & 3, c = lane & 3, high = lane >> 4;
  const int col = c + 4 * high;  // token column inside the octet; also the A row

  for (int i = tid; i < M * (kK / 4); i += 128) {
    const int m = i / (kK / 4), u = i % (kK / 4);
    *reinterpret_cast<uint2*>(sx + m * kK + ((u ^ (m & 7)) << 2)) =
        reinterpret_cast<const uint2*>(x + m * kK)[u];
  }
  __syncthreads();

  for (int g = blockIdx.x * kWarps + warp; g * kRowsPerWarp < n_rows;
       g += gw_total) {
    const int row = g * kRowsPerWarp + q * 8 + col;          // this thread's A row
    const int rlo = g * kRowsPerWarp + q * 8 + (c & 1) + 4 * high;  // C rows rlo, rlo+2
    const bool live = row < n_rows;
    float acc[OCT][8];
#pragma unroll
    for (int o = 0; o < OCT; ++o)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[o][i] = 0.f;

    const uint8_t* rb = raw + static_cast<size_t>(row) * kRowBytes;
    // Loads are organized so that every 32B DRAM sector is consumed by the very
    // instruction that first touches it (no reliance on L1 reuse): one group = one
    // 128-weight chunk of a Q6_K block and streams 4 ql chunks (64B) + 2 qh chunks
    // (32B) = 3 full sectors for 8 tiles. Each thread issues 6 x 16B loads per
    // group. With TT bits [3] chunk, [2] high/low nibble, [1] ql chunk bit 1 (also
    // the qh 2-bit field pair), [0] r bit 4 (qh chunk):
    //   ql chunk = 2*bit1 + bit0, qh chunk = bit0, field shift = 4*bit2 + 2*bit1.
    // Two named register buffers (a dynamically indexed ring would land in local
    // memory): cur = group being computed, nxt = next group, already in flight.
    const auto load_grp = [&](int fg, Grp& g) {
      const int sb = fg >> 1, c8 = fg & 1;
      if (live) {
        const uint8_t* b = rb + sb * kSlot + (c8 << 6);
        g.Q[0] = __ldg(reinterpret_cast<const uint4*>(b));
        g.Q[1] = __ldg(reinterpret_cast<const uint4*>(b + 16));
        g.Q[2] = __ldg(reinterpret_cast<const uint4*>(b + 32));
        g.Q[3] = __ldg(reinterpret_cast<const uint4*>(b + 48));
        // qh lives after all 128 ql bytes of the block: 128 + chunk * 32.
        const uint8_t* bh = rb + sb * kSlot + 128 + (c8 << 5);
        g.H[0] = __ldg(reinterpret_cast<const uint4*>(bh));
        g.H[1] = __ldg(reinterpret_cast<const uint4*>(bh + 16));
      } else {
        g.Q[0] = g.Q[1] = g.Q[2] = g.Q[3] = make_uint4(0u, 0u, 0u, 0u);
        g.H[0] = g.H[1] = g.Q[0];
      }
    };
    const auto load_sc = [&](int sb, uint4& scv_, float& df_) {
      const uint8_t* b = rb + sb * kSlot;
      scv_ = __ldg(reinterpret_cast<const uint4*>(b + 192));
      df_ = __half2float(*reinterpret_cast<const half*>(b + 208));
    };
    constexpr int kGroups = kBlocksPerRow * 2;
    Grp cur, nxt;
    load_grp(0, cur);
    load_grp(1, nxt);
    uint4 scv = make_uint4(0u, 0u, 0u, 0u), scv_n = scv;
    float df = 0.f, df_n = 0.f;
    if (live) load_sc(0, scv, df);
    int fg = 0;
    for (int sb = 0; sb < kBlocksPerRow; ++sb) {
      if (sb > 0) {
        scv = scv_n;
        df = df_n;
      }
      if (live && sb + 1 < kBlocksPerRow) load_sc(sb + 1, scv_n, df_n);
      const unsigned scw[4] = {scv.x, scv.y, scv.z, scv.w};
#pragma unroll
      for (int c8 = 0; c8 < 2; ++c8) {
        const Grp g = cur;  // cur is free after this copy; group fg+1 is already in nxt
        cur = nxt;
        if (fg + 2 < kGroups) load_grp(fg + 2, nxt);
        ++fg;
        if (c8 == 0) { Q6K_TILES(0) } else { Q6K_TILES(1) }
      }
    }

    // GEMV epilogue: each thread's 8 accumulators are C rows rlo / rlo+2 of the
    // tokens (i&4) + (c&2) + (i&1).
#pragma unroll
    for (int o = 0; o < OCT; ++o)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int token = o * 8 + (i & 4) + (c & 2) + (i & 1);
        const int ro = rlo + (i & 2);
        if (token < M && ro < n_rows)
          out[static_cast<size_t>(token) * n_rows + ro] = __float2half_rn(acc[o][i]);
      }
  }

}

int device_sms() {
  static int sms = 0;
  if (sms == 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (sms <= 0) sms = 80;
  }
  return sms;
}

template <int OCT>
void launch(const half* xp, const uint8_t* rp, half* op, int n_rows, int M,
            cudaStream_t stream) {
  const int n_groups = (n_rows + kRowsPerWarp - 1) / kRowsPerWarp;
  const size_t smem = static_cast<size_t>(M) * kK * sizeof(half);
  // V100: 96 KiB shared per SM. x needs M * 4 KiB per block.
  const int per_sm = (smem <= 28 * 1024) ? 3 : 2;
  const int warp_cap = device_sms() * per_sm * kWarps;
  const int gpw = (n_groups + warp_cap - 1) / warp_cap;
  const int grid = (n_groups + gpw * kWarps - 1) / (gpw * kWarps);
  q6k_hmma_kernel<OCT><<<grid, 32 * kWarps, smem, stream>>>(
      xp, rp, op, n_rows, M, grid * kWarps);
}

void check_args(const torch::Tensor& x, const torch::Tensor& raw, const char* who) {
  TORCH_CHECK(x.is_cuda() && raw.is_cuda(), who, ": needs CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kHalf, who, ": x must be fp16 [M, 2048]");
  TORCH_CHECK(raw.scalar_type() == torch::kUInt8, who, ": raw must be uint8");
  TORCH_CHECK(x.is_contiguous() && raw.is_contiguous(), who, ": contiguous tensors");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == kK, who, ": expects x [M, 2048]");
  TORCH_CHECK(raw.dim() == 2 && raw.size(1) == kRowBytes, who,
              ": expects padded raw [N, 1792] (see header comment)");
  const int M = static_cast<int>(x.size(0));
  TORCH_CHECK(M >= 1 && M <= 10, who, ": supports M=1..10");
}

torch::Tensor skinny_gguf_q6k_hmma_gemv_sm70(torch::Tensor x, torch::Tensor raw) {
  check_args(x, raw, "Q6K hmma gemv");
  const int M = static_cast<int>(x.size(0));
  const int n_rows = static_cast<int>(raw.size(0));
  TORCH_CHECK(n_rows >= 1, "Q6K hmma gemv needs rows");
  auto out = torch::empty({M, n_rows}, x.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const uint8_t* rp = raw.data_ptr<uint8_t>();
  half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  if (M <= 8) launch<1>(xp, rp, op, n_rows, M, stream);
  else launch<2>(xp, rp, op, n_rows, M, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace gguf_skinny_q6k_hmma_sm70
