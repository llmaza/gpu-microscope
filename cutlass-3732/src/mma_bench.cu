// GPU Microscope MS-01A: warp-level MMA instruction latency and throughput on sm_120(a). SPDX-License-Identifier: Apache-2.0
//
// Purpose: settle whether FP8 (e4m3) mma.sync with FP32 accumulation runs at the same instruction rate as with FP16
// accumulation on an RTX PRO 4500 Blackwell (CUTLASS issue #3732), with FP16/BF16/INT8 and the sm_120a
// kind::f8f6f4 and block-scaled kind::mxf8f6f4 forms as references. Register-only: A/B fragments live in registers,
// accumulators are the only dependency, no shared or global memory traffic inside the timed loop.
//
// Units (never mixed):
//   latency     : SM cycles per dependent MMA (one warp, one accumulator chain), from %clock64
//   inst rate   : MMA instructions issued+completed per SM cycle (all SMs, one persistent block per SM,
//                 W warps x C independent chains), from per-block %clock64; independent of the clock frequency
//   dense FLOP  : 2*M*N*K per MMA instruction; FLOP/cycle/SM = inst rate * 2MNK; TFLOP/s = that * SMs * measured clock
// The clock is measured in-kernel (clock64 delta / globaltimer delta) and by NVML; both are reported.
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#include "mscope/harness.cuh"

namespace {
__device__ __forceinline__ uint64_t clk() { uint64_t c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory"); return c; }
__device__ __forceinline__ uint32_t smid() { uint32_t s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__device__ __forceinline__ uint64_t gtm() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }

// ------------------------------------------------------------------ instruction wrappers
// Each OP defines: M,N,K, number of A regs (NA), B regs (NB), accumulator regs (NC, as uint32 bit patterns), mma().
struct F16F32 {  // HMMA m16n8k16, f16 inputs, f32 accumulate
    static constexpr int M = 16, N = 8, K = 16, NA = 4, NB = 2, NC = 4; static constexpr const char* name = "m16n8k16.f32.f16.f16.f32";
    __device__ static void mma(uint32_t* d, const uint32_t* a, const uint32_t* b) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
};
struct F16F16 {  // HMMA m16n8k16, f16 accumulate
    static constexpr int M = 16, N = 8, K = 16, NA = 4, NB = 2, NC = 2; static constexpr const char* name = "m16n8k16.f16.f16.f16.f16";
    __device__ static void mma(uint32_t* d, const uint32_t* a, const uint32_t* b) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                     : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
};
struct BF16F32 {
    static constexpr int M = 16, N = 8, K = 16, NA = 4, NB = 2, NC = 4; static constexpr const char* name = "m16n8k16.f32.bf16.bf16.f32";
    __device__ static void mma(uint32_t* d, const uint32_t* a, const uint32_t* b) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
};
struct E4M3F32 {  // legacy FP8 form (sm_89+), f32 accumulate
    static constexpr int M = 16, N = 8, K = 32, NA = 4, NB = 2, NC = 4; static constexpr const char* name = "m16n8k32.f32.e4m3.e4m3.f32";
    __device__ static void mma(uint32_t* d, const uint32_t* a, const uint32_t* b) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
};
struct E4M3F16 {  // FP8 with f16 accumulate
    static constexpr int M = 16, N = 8, K = 32, NA = 4, NB = 2, NC = 2; static constexpr const char* name = "m16n8k32.f16.e4m3.e4m3.f16";
    __device__ static void mma(uint32_t* d, const uint32_t* a, const uint32_t* b) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                     : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
};
struct KindE4M3F32 {  // sm_120a kind::f8f6f4, f32 accumulate
    static constexpr int M = 16, N = 8, K = 32, NA = 4, NB = 2, NC = 4; static constexpr const char* name = "kind::f8f6f4.m16n8k32.f32.e4m3.e4m3.f32";
    __device__ static void mma(uint32_t* d, const uint32_t* a, const uint32_t* b) {
        asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
};
struct KindE4M3F16 {  // sm_120a kind::f8f6f4, f16 accumulate
    static constexpr int M = 16, N = 8, K = 32, NA = 4, NB = 2, NC = 2; static constexpr const char* name = "kind::f8f6f4.m16n8k32.f16.e4m3.e4m3.f16";
    __device__ static void mma(uint32_t* d, const uint32_t* a, const uint32_t* b) {
        asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                     : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
};
struct MxE4M3F32 {  // sm_120a block-scaled kind::mxf8f6f4, scale_vec::1X, ue8m0 scales = 127 (2^0 = 1.0)
    static constexpr int M = 16, N = 8, K = 32, NA = 4, NB = 2, NC = 4; static constexpr const char* name = "kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.f32.e4m3.e4m3.f32.ue8m0";
    __device__ static void mma(uint32_t* d, const uint32_t* a, const uint32_t* b) {
        const uint32_t sa = 0x7f7f7f7fu, sb = 0x7f7f7f7fu;
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
    }
};
struct S8S32 {  // IMMA m16n8k32 int8, int32 accumulate (reference)
    static constexpr int M = 16, N = 8, K = 32, NA = 4, NB = 2, NC = 4; static constexpr const char* name = "m16n8k32.s32.s8.s8.s32";
    __device__ static void mma(uint32_t* d, const uint32_t* a, const uint32_t* b) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
};

// ------------------------------------------------------------------ kernels
// Correctness: one warp, one MMA, fragments loaded from global in the documented per-lane register order.
template <class OP> __global__ void k_once(const uint32_t* A, const uint32_t* B, const uint32_t* C, uint32_t* D) {
    const int l = threadIdx.x; uint32_t a[OP::NA], b[OP::NB], d[OP::NC];
    for (int i = 0; i < OP::NA; ++i) a[i] = A[l * OP::NA + i];
    for (int i = 0; i < OP::NB; ++i) b[i] = B[l * OP::NB + i];
    for (int i = 0; i < OP::NC; ++i) d[i] = C[l * OP::NC + i];
    OP::mma(d, a, b);
    for (int i = 0; i < OP::NC; ++i) D[l * OP::NC + i] = d[i];
}
// Timed loop: CH independent accumulator chains per warp, `iters` iterations, A/B fixed (from a seed so the compiler
// cannot constant-fold), one persistent block per SM. Records per-block clock64 and globaltimer start/end.
template <class OP, int CH> __global__ void k_loop(const uint32_t* AB, int iters, uint32_t* sink, uint64_t* t) {
    uint32_t a[OP::NA], b[OP::NB], d[CH][OP::NC];
    for (int i = 0; i < OP::NA; ++i) a[i] = AB[(threadIdx.x & 31) * 8 + i];
    for (int i = 0; i < OP::NB; ++i) b[i] = AB[(threadIdx.x & 31) * 8 + 4 + i];
#pragma unroll
    for (int c = 0; c < CH; ++c)
#pragma unroll
        for (int i = 0; i < OP::NC; ++i) d[c][i] = 0u;
    __syncthreads();
    const uint64_t c0 = clk(), g0 = gtm();
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int c = 0; c < CH; ++c) OP::mma(d[c], a, b);
    }
    __syncthreads();
    const uint64_t c1 = clk(), g1 = gtm();
    uint32_t x = 0;
#pragma unroll
    for (int c = 0; c < CH; ++c)
#pragma unroll
        for (int i = 0; i < OP::NC; ++i) x ^= d[c][i];
    sink[blockIdx.x * blockDim.x + threadIdx.x] = x;
    if (threadIdx.x == 0) { t[5 * blockIdx.x] = c0; t[5 * blockIdx.x + 1] = c1; t[5 * blockIdx.x + 2] = g0; t[5 * blockIdx.x + 3] = g1; t[5 * blockIdx.x + 4] = smid(); }
}

// ------------------------------------------------------------------ host: fp8/f16 codecs and reference
float e4m3_to_f(uint8_t v) {
    const int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
    float r = e == 0 ? std::ldexp(m / 8.0f, -6) : std::ldexp(1.0f + m / 8.0f, e - 7);
    if (e == 15 && m == 7) r = NAN;
    return s ? -r : r;
}
uint16_t f_to_h(float f) { __half h = __float2half_rn(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }
float h_to_f(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return __half2float(h); }
uint16_t f_to_bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t(u >> 16); }  // exact for our values

// Fragment layouts (PTX ISA "Matrix fragments for mma.m16n8k16 / m16n8k32"): g = lane>>2, q = lane&3.
// 16-bit A (m16k16): reg r in 0..3, half h: row = g + 8*(r&1), col = q*2 + h + 8*(r>>1)
// 8-bit  A (m16k32): reg r in 0..3, byte j: row = g + 8*(r&1), col = q*4 + j + 16*(r>>1)
// 16-bit B (k16n8) : reg r in 0..1, half h: k = q*2 + h + 8*r, n = g
// 8-bit  B (k32n8) : reg r in 0..1, byte j: k = q*4 + j + 16*r, n = g
// C/D f32/s32 (m16n8): reg r in 0..3: row = g + 8*(r>>1), col = q*2 + (r&1);  f16 C/D: reg r in 0..1, half h: row = g + 8*r, col = q*2 + h
template <class OP> std::string correctness(int kind /*0 f16,1 bf16,2 e4m3,3 s8*/, bool acc16, bool is_int) {
    const int M = OP::M, N = OP::N, K = OP::K;
    std::vector<float> Af(M * K), Bf(K * N);
    uint64_t s = 99;
    auto pick = [&](void) { s = s * 6364136223846793005ULL + 1442695040888963407ULL; static const float v[] = {0.f, 0.5f, -0.5f, 1.f, -1.f, 2.f, -2.f}; return v[(s >> 33) % 7]; };
    for (auto& x : Af) x = is_int ? float(int((s = s * 6364136223846793005ULL + 1) >> 60) - 8) : pick();
    for (auto& x : Bf) x = is_int ? float(int((s = s * 6364136223846793005ULL + 1) >> 60) - 8) : pick();
    std::vector<uint32_t> A(32 * OP::NA, 0), B(32 * OP::NB, 0), C(32 * OP::NC, 0), D(32 * OP::NC, 0);
    auto enc8 = [&](float f) -> uint8_t {
        if (kind == 3) return uint8_t(int8_t(f));
        for (int v = 0; v < 256; ++v) if (e4m3_to_f(uint8_t(v)) == f && !(f == 0 && v)) return uint8_t(v);
        return 0;
    };
    auto enc16 = [&](float f) -> uint16_t { return kind == 1 ? f_to_bf(f) : f_to_h(f); };
    for (int l = 0; l < 32; ++l) {
        const int g = l >> 2, q = l & 3;
        for (int r = 0; r < OP::NA; ++r) {
            uint32_t w = 0;
            if (K == 16) for (int h = 0; h < 2; ++h) w |= uint32_t(enc16(Af[(g + 8 * (r & 1)) * K + q * 2 + h + 8 * (r >> 1)])) << (16 * h);
            else for (int j = 0; j < 4; ++j) w |= uint32_t(enc8(Af[(g + 8 * (r & 1)) * K + q * 4 + j + 16 * (r >> 1)])) << (8 * j);
            A[l * OP::NA + r] = w;
        }
        for (int r = 0; r < OP::NB; ++r) {
            uint32_t w = 0;
            if (K == 16) for (int h = 0; h < 2; ++h) w |= uint32_t(enc16(Bf[(q * 2 + h + 8 * r) * N + g])) << (16 * h);
            else for (int j = 0; j < 4; ++j) w |= uint32_t(enc8(Bf[(q * 4 + j + 16 * r) * N + g])) << (8 * j);
            B[l * OP::NB + r] = w;
        }
    }
    uint32_t *dA, *dB, *dC, *dD;
    MS_CUDA(cudaMalloc(&dA, A.size() * 4)); MS_CUDA(cudaMalloc(&dB, B.size() * 4)); MS_CUDA(cudaMalloc(&dC, C.size() * 4)); MS_CUDA(cudaMalloc(&dD, D.size() * 4));
    MS_CUDA(cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice)); MS_CUDA(cudaMemcpy(dB, B.data(), B.size() * 4, cudaMemcpyHostToDevice));
    MS_CUDA(cudaMemcpy(dC, C.data(), C.size() * 4, cudaMemcpyHostToDevice));
    k_once<OP><<<1, 32>>>(dA, dB, dC, dD); MS_CUDA(cudaDeviceSynchronize());
    MS_CUDA(cudaMemcpy(D.data(), dD, D.size() * 4, cudaMemcpyDeviceToHost));
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dD);
    int bad = 0; double maxerr = 0;
    for (int l = 0; l < 32; ++l) {
        const int g = l >> 2, q = l & 3;
        for (int r = 0; r < OP::NC; ++r)
            for (int h = 0; h < (acc16 ? 2 : 1); ++h) {
                const int row = acc16 ? g + 8 * r : g + 8 * (r >> 1), col = acc16 ? q * 2 + h : q * 2 + (r & 1);
                double ref = 0; for (int k = 0; k < K; ++k) ref += double(Af[row * K + k]) * Bf[k * N + col];
                float got;
                if (acc16) got = h_to_f(uint16_t(D[l * OP::NC + r] >> (16 * h)));
                else if (is_int) got = float(int32_t(D[l * OP::NC + r]));
                else std::memcpy(&got, &D[l * OP::NC + r], 4);
                const double e = std::fabs(got - ref); maxerr = std::max(maxerr, e); bad += e != 0;
            }
    }
    return "{\"pass\":" + std::string(bad == 0 ? "true" : "false") + ",\"mismatches\":" + std::to_string(bad) + ",\"max_abs_err\":" + mscope::jnum(maxerr) +
           ",\"note\":\"inputs in {0,+-0.5,+-1,+-2} (int: -8..7), all products and sums exact; layout per PTX ISA fragment tables\"}";
}

struct Result { double cyc_med, cyc_max, ns_max, clk_mhz; int distinct_sms; };
template <class OP, int CH> Result timed(int blocks, int warps, int iters, uint32_t* AB, uint32_t* sink, uint64_t* t) {
    k_loop<OP, CH><<<blocks, warps * 32>>>(AB, iters, sink, t);
    MS_CUDA(cudaDeviceSynchronize()); MS_CUDA(cudaGetLastError());
    std::vector<uint64_t> h(5 * blocks); MS_CUDA(cudaMemcpy(h.data(), t, h.size() * 8, cudaMemcpyDeviceToHost));
    std::vector<uint64_t> ids; for (int b = 0; b < blocks; ++b) ids.push_back(h[5 * b + 4]);
    std::sort(ids.begin(), ids.end()); const int distinct = int(std::unique(ids.begin(), ids.end()) - ids.begin());
    std::vector<double> cyc(blocks), ns(blocks);
    for (int b = 0; b < blocks; ++b) { cyc[b] = double(h[5 * b + 1] - h[5 * b]); ns[b] = double(h[5 * b + 3] - h[5 * b + 2]); }
    std::vector<double> c2 = cyc; std::sort(c2.begin(), c2.end());
    const double cmax = c2.back(); double nmax = *std::max_element(ns.begin(), ns.end());
    // clock: median over blocks of (cycles / ns), in MHz
    std::vector<double> f(blocks); for (int b = 0; b < blocks; ++b) f[b] = cyc[b] / ns[b] * 1000.0; std::sort(f.begin(), f.end());
    return {c2[c2.size() / 2], cmax, nmax, f[blocks / 2], distinct};
}

template <class OP> void run_op(mscope::Sink& out, const mscope::Nvml& nv, int sms, int kind, bool acc16, bool is_int, const mscope::Args& a,
                               uint32_t* AB, uint32_t* sink, uint64_t* t) {
    const int iters = int(a.i("iters", 4096)), reps = int(a.i("reps", 5));
    out.line(std::string("{\"type\":\"correctness\",\"op\":\"") + OP::name + "\",\"result\":" + correctness<OP>(kind, acc16, is_int) + "}");
    auto emit = [&](const char* what, int CH, int warps, int blocks, const Result& r, const mscope::Tel& t0, const mscope::Tel& t1) {
        const double mma_total_per_block = double(warps) * CH * iters;
        const double rate_sm = mma_total_per_block / r.cyc_max;                 // MMA / cycle / SM (slowest block = SM bound)
        const double flop = 2.0 * OP::M * OP::N * OP::K;
        std::ostringstream o;
        o << "{\"type\":\"" << what << "\",\"op\":\"" << OP::name << "\",\"chains\":" << CH << ",\"warps_per_block\":" << warps << ",\"blocks\":" << blocks
          << ",\"iters\":" << iters << ",\"cycles_median_block\":" << mscope::jnum(r.cyc_med) << ",\"cycles_max_block\":" << mscope::jnum(r.cyc_max)
          << ",\"ns_max_block\":" << mscope::jnum(r.ns_max) << ",\"inkernel_clock_mhz\":" << mscope::jnum(r.clk_mhz) << ",\"distinct_sms\":" << r.distinct_sms
          << ",\"cycles_per_mma_per_chain\":" << mscope::jnum(r.cyc_max / iters) << ",\"mma_per_clk_per_sm\":" << mscope::jnum(rate_sm)
          << ",\"dense_flop_per_clk_per_sm\":" << mscope::jnum(rate_sm * flop)
          << ",\"dense_tflops_at_inkernel_clock\":" << mscope::jnum(rate_sm * flop * blocks * r.clk_mhz * 1e6 / 1e12)
          << ",\"tel0\":" << mscope::Nvml::tel_json(t0) << ",\"tel1\":" << mscope::Nvml::tel_json(t1) << "}";
        out.line(o.str());
    };
    // latency: 1 block, 1 warp, 1 chain
    for (int r = 0; r < reps; ++r) { auto t0 = nv.read(); auto res = timed<OP, 1>(1, 1, iters, AB, sink, t); emit("latency", 1, 1, 1, res, t0, nv.read()); }
    // throughput sweep: one block per SM; warps 1,2,4,8,16; chains 1,2,4,8
    const int ws[] = {1, 2, 4, 8, 16};
    for (int w : ws) {
        for (int r = 0; r < reps; ++r) {
            { auto t0 = nv.read(); auto res = timed<OP, 1>(sms, w, iters, AB, sink, t); emit("throughput", 1, w, sms, res, t0, nv.read()); }
            { auto t0 = nv.read(); auto res = timed<OP, 2>(sms, w, iters, AB, sink, t); emit("throughput", 2, w, sms, res, t0, nv.read()); }
            { auto t0 = nv.read(); auto res = timed<OP, 4>(sms, w, iters, AB, sink, t); emit("throughput", 4, w, sms, res, t0, nv.read()); }
            { auto t0 = nv.read(); auto res = timed<OP, 8>(sms, w, iters, AB, sink, t); emit("throughput", 8, w, sms, res, t0, nv.read()); }
        }
    }
}
}  // namespace

int main(int argc, char** argv) try {
    mscope::Args a(argc, argv);
    mscope::Sink out(a.s("out", "mma.jsonl")); mscope::Nvml nv;
    if (nv.other_compute_procs() != 0) { out.line("{\"type\":\"refused\",\"reason\":\"GPU not quiet\"}"); return 3; }
    int sms = 0; MS_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    {
        std::ostringstream h; h << "{\"type\":\"header\",\"schema\":\"mscope.raw.v1\",\"utc\":\"" << mscope::utc_now() << "\",\"probe\":\"mma_bench\",\"device\":" << mscope::device_json()
                                << ",\"nvml\":" << nv.static_json() << ",\"argv\":[";
        for (int i = 0; i < argc; ++i) h << (i ? "," : "") << mscope::jstr(argv[i]);
        h << "]}"; out.line(h.str());
    }
    mscope::TelemetryThread tel(nv, out, a.d("telemetry-ms", 50));
    // soak (sustained condition): run the FP8 f32 loop for soak-s seconds before measuring
    uint32_t* AB; uint32_t* sink; uint64_t* t;
    MS_CUDA(cudaMalloc(&AB, 32 * 8 * 4)); MS_CUDA(cudaMalloc(&sink, size_t(sms) * 1024 * 4)); MS_CUDA(cudaMalloc(&t, size_t(sms) * 5 * 8));
    std::vector<uint32_t> hab(256); for (int i = 0; i < 256; ++i) hab[i] = 0x38383838u ^ (uint32_t(i) * 0x01010101u & 0x01010101u);  // e4m3 ~1.0 values
    MS_CUDA(cudaMemcpy(AB, hab.data(), 1024, cudaMemcpyHostToDevice));
    const double soak = a.d("soak-s", 0);
    out.line("{\"type\":\"phase\",\"phase\":\"start\",\"condition\":\"" + std::string(soak > 0 ? "sustained" : "burst") + "\",\"soak_s\":" + mscope::jnum(soak) + "}");
    if (soak > 0) { const int64_t end = mscope::mono_ns() + int64_t(soak * 1e9); while (mscope::mono_ns() < end) timed<E4M3F32, 8>(sms, 8, 20000, AB, sink, t); }
    const std::string ops = a.s("ops", "f16f32,f16f16,bf16f32,e4m3f32,e4m3f16,kind_e4m3f32,kind_e4m3f16,mx_e4m3f32,s8s32");
    auto want = [&](const char* o) { return ("," + ops + ",").find(std::string(",") + o + ",") != std::string::npos; };
    if (want("f16f32")) run_op<F16F32>(out, nv, sms, 0, false, false, a, AB, sink, t);
    if (want("f16f16")) run_op<F16F16>(out, nv, sms, 0, true, false, a, AB, sink, t);
    if (want("bf16f32")) run_op<BF16F32>(out, nv, sms, 1, false, false, a, AB, sink, t);
    if (want("e4m3f32")) run_op<E4M3F32>(out, nv, sms, 2, false, false, a, AB, sink, t);
    if (want("e4m3f16")) run_op<E4M3F16>(out, nv, sms, 2, true, false, a, AB, sink, t);
    if (want("kind_e4m3f32")) run_op<KindE4M3F32>(out, nv, sms, 2, false, false, a, AB, sink, t);
    if (want("kind_e4m3f16")) run_op<KindE4M3F16>(out, nv, sms, 2, true, false, a, AB, sink, t);
    if (want("mx_e4m3f32")) run_op<MxE4M3F32>(out, nv, sms, 2, false, false, a, AB, sink, t);
    if (want("s8s32")) run_op<S8S32>(out, nv, sms, 3, false, true, a, AB, sink, t);
    out.line("{\"type\":\"footer\",\"others_end\":" + std::to_string(nv.other_compute_procs()) + "}");
    std::printf("mma_bench done\n");
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
