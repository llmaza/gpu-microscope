# MS-01A: mma.sync rates on RTX PRO 4500 Blackwell (generated; do not edit)

Device: NVIDIA RTX PRO 4500 Blackwell, 82 SMs, cc 12.0, driver 595.112.07, runtime 12080, rated clock 2407 MHz.
Runs: mma_burst1.jsonl (burst), mma_burst2.jsonl (burst), mma_sustained.jsonl (sustained). Peak = 16 warps x 8 independent chains per block, one block per SM (82 distinct %smid verified), 4096 iterations, 5 reps per run.

| PTX form | SASS | exact | latency cyc | MMA/clk/SM (min-max, n) | dense FLOP/clk/SM | TFLOP/s at in-kernel clock | at rated clock |
|---|---|---|---|---|---|---|---|
| `m16n8k16.f32.f16.f16.f32` | `HMMA.16816.F32` | yes | 32.09 | 0.2498 (0.2498-0.2498, 15) | 1023 | burst 238.7 @2845 MHz, sustained 233.6 @2784 MHz | 202.0 |
| `m16n8k16.f16.f16.f16.f16` | `HMMA.16816.F16` | yes | 32.09 | 0.2498 (0.2498-0.2498, 15) | 1023 | burst 238.1 @2838 MHz, sustained 233.6 @2784 MHz | 202.0 |
| `m16n8k16.f32.bf16.bf16.f32` | `HMMA.16816.F32.BF16` | yes | 32.09 | 0.2498 (0.2498-0.2498, 15) | 1023 | burst 238.1 @2837 MHz, sustained 235.9 @2812 MHz | 202.0 |
| `m16n8k32.f32.e4m3.e4m3.f32` | `QMMA.16832.F32.E4M3.E4M3` | yes | 32.09 | 0.2498 (0.2498-0.2498, 15) | 2046 | burst 475.0 @2831 MHz, sustained 472.0 @2812 MHz | 403.9 |
| `m16n8k32.f16.e4m3.e4m3.f16` | `QMMA.16832.F16.E4M3.E4M3` | yes | 32.09 | 0.2498 (0.2498-0.2498, 15) | 2046 | burst 475.9 @2836 MHz, sustained 472.1 @2813 MHz | 403.9 |
| `kind::f8f6f4.m16n8k32.f32.e4m3.e4m3.f32` | `QMMA.16832.F32.E4M3.E4M3` | yes | 32.09 | 0.2498 (0.2498-0.2498, 15) | 2046 | burst 475.8 @2835 MHz, sustained 471.3 @2809 MHz | 403.9 |
| `kind::f8f6f4.m16n8k32.f16.e4m3.e4m3.f16` | `QMMA.16832.F16.E4M3.E4M3` | yes | 32.09 | 0.2498 (0.2498-0.2498, 15) | 2046 | burst 476.0 @2837 MHz, sustained 472.0 @2812 MHz | 403.9 |
| `kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.f32.e4m3.e4m3.f32.ue8m0` | `QMMA.SF.16832.F32.E4M3.E4M3.E8` | yes | 32.09 | 0.2479 (0.2478-0.2479, 15) | 2031 | burst 471.3 @2830 MHz, sustained 468.4 @2813 MHz | 400.8 |
| `m16n8k32.s32.s8.s8.s32` | `IMMA.16832.S8.S8` | yes | 30.09 | 0.2498 (0.2498-0.2498, 15) | 2046 | burst 475.9 @2836 MHz, sustained 472.4 @2815 MHz | 403.9 |

Ratios of MMA/clk/SM: fp8_f32acc_over_f16acc = 1.0, fp8_f32acc_plain_over_blockscaled = 1.0077, fp16_f32acc_over_f16acc = 1.0

Saturation grid (MMA/clk/SM, median over runs), FP8 f32-acc:

| warps \ chains | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 1 | 0.031 | 0.0414 | 0.0498 | 0.0562 |
| 2 | 0.062 | 0.0829 | 0.0997 | 0.1125 |
| 4 | 0.1239 | 0.1657 | 0.1993 | 0.2249 |
| 8 | 0.2476 | 0.2488 | 0.2494 | 0.2497 |
| 16 | 0.2455 | 0.2493 | 0.2496 | 0.2498 |
