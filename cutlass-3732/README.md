# mma.sync issue rates on an RTX PRO 4500 Blackwell (sm_120a): reproduction package for NVIDIA/cutlass#3732

This package measures the issue rate of single `mma.sync` instructions, in MMAs per SM clock. It is an instruction
microbenchmark, not a GEMM benchmark.

## Contents

```
src/       mma_bench.cu, mscope/harness.cuh, Makefile
scripts/   analyze.py          raw JSONL -> summary.json/.md (deterministic)
           uncertainty.py      unrounded spread of the 15 peak measurements per form
           sass_check_v2.py    structural check of every timed loop in the SASS
           tests/test_sass_check_v2.py   mutation tests for the checker
data/      mma_burst1.jsonl, mma_burst2.jsonl, mma_sustained.jsonl   raw per-launch records
           summary.json, summary.md, uncertainty.json, sass_check_v2.json
build/     mma_bench.sass (cuobjdump of the measured binary), mma_bench.ptxas (ptxas -v), binary.sha256
SHA256SUMS
```

## Reproduce

Analysis only (Python 3, standard library):

```
python3 scripts/analyze.py data            # rewrites data/summary.json/.md; compare with SHA256SUMS
python3 scripts/uncertainty.py data
python3 scripts/sass_check_v2.py build/mma_bench.sass
python3 scripts/tests/test_sass_check_v2.py build/mma_bench.sass
```

Measurement (sm_120 GPU, CUDA 12.8+, NVML):

```
make -f src/Makefile                       # build/mma_bench, -gencode arch=compute_120a,code=[sm_120a,compute_120a]
./build/mma_bench --soak-s 0  --reps 5 --iters 4096 --out data/mma_burst1.jsonl
./build/mma_bench --soak-s 0  --reps 5 --iters 4096 --out data/mma_burst2.jsonl
./build/mma_bench --soak-s 30 --reps 5 --iters 4096 --out data/mma_sustained.jsonl
python3 scripts/analyze.py data
```

The benchmark refuses to start if NVML shows another compute process on the GPU. It changes no clock or power
settings. A rebuild with CUDA 12.8.93 produces SASS byte-identical to `build/mma_bench.sass`. The ELF differs only
in nvcc's embedded temporary file name.

## Method and scope

- **Timed loop.** One persistent block per SM (82 distinct `%smid` verified per launch), 1–16 warps, 1–8
  independent accumulator chains, 4096 iterations. A/B are loop-invariant registers. There is no memory traffic
  in the timed region (`sass_check_v2.py`).
- **Units.** MMA/clk/SM = MMAs per block ÷ `%clock64` cycles of the slowest block. Dense FLOP/clk/SM =
  MMA/clk/SM × 2·M·N·K. TFLOP/s values are given only together with a stated clock.
- **Correctness (narrow).** Per form:
  - one MMA by one warp, with a zero initial accumulator;
  - inputs restricted to exactly representable values {0, ±0.5, ±1, ±2} (int8: −8..7);
  - compared bit-for-bit with a double-precision reference.

  Not covered: rounding, non-zero accumulators, special values, and non-unit MX scales.
- **Limitations.**
  - Per-block stamps are reduced to per-launch aggregates in the raw data.
  - Only one GPU, driver 595.112.07 and CUDA 12.8 were tested.
  - The die identity (GB203) comes from a third-party database.

## Environment

RTX PRO 4500 Blackwell (cc 12.0, 82 SMs, 200 W limit, default clocks), driver 595.112.07, CUDA 12.8 (nvcc 12.8.93),
Linux 6.8. Licence: Apache-2.0.
