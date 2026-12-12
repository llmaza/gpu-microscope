# Proton Chrome-trace units vs physical time: reproduction package

This package compares Proton's intra-kernel Chrome trace (`backend="instrumentation"`, `data="trace"`) with
`%globaltimer` and `%clock64` read inside the same kernel, around the same `pl.scope`.

## Contents

```
repro/proton_clock_repro.py      reproducer (Triton 3.9.0): trace conditions + overhead variants
repro/analyze_repro_v2.py        analysis: raw stamps + Proton traces -> summary (deterministic)
repro/conversion_math.py         fixed-frequency error (minimax F = arithmetic midpoint)
repro/worst_case.py              median vs worst-case agreement
repro/tests/test_conversion_math.py
data/proton_<condition>.chrome_trace   unmodified Proton output
data/trace.jsonl, overhead.jsonl       per-CTA %clock64 / %globaltimer / %smid stamps for every launch
data/summary.json, summary.md          analyze_repro_v2.py output; worst_case.json
data/kernel_*.ptx / .sass              compiled kernels (instrumented, uninstrumented twin)
SHA256SUMS
```

## Reproduce

Analysis only (Python 3, standard library):

```
python3 repro/analyze_repro_v2.py data /tmp/summary && python3 repro/worst_case.py data/summary.json
python3 repro/tests/test_conversion_math.py
```

Measurement (NVIDIA GPU, `pip install triton==3.9.0 torch`):

```
TRITON_DEFAULT_FP_FUSION=1 python3 repro/proton_clock_repro.py --part trace    --reps 10 --out out
TRITON_DEFAULT_FP_FUSION=1 python3 repro/proton_clock_repro.py --part overhead --reps 20 --out out
python3 repro/analyze_repro_v2.py out out/summary
```

The script uses an in-process fp16 GEMM as its load and changes no device settings. On another GPU, trace `dur` ÷
physical duration equals that GPU's SM clock in GHz.

## What it measures

| Quantity | How |
|---|---|
| physical duration | Δ`%globaltimer` around the scope, same CTA |
| clock | Δ`%clock64` / Δ`%globaltimer` over the same interval |
| sequential CTAs | same `%smid`; the next CTA's `%globaltimer` start is after the previous CTA's end |

Conditions:
- one launch after 2 s idle;
- back-to-back launches;
- 10 ms into a concurrent fp16 GEMM load;
- after 3 s of that load;
- a 2-wave launch of 5,248 CTAs.

Overhead variants (no session):
- scoped kernel;
- uninstrumented twin.

## Notes

- Agreement of trace `dur` ÷ physical duration with the clock follows algebraically from Proton's cycle count
  agreeing with `%clock64`. It is not separate evidence.
- The worst-case agreement is reported alongside the median. The registered checks were on medians.
- The minimax fixed frequency is the arithmetic midpoint (fmin + fmax)/2. An earlier analysis version reported the
  harmonic midpoint; `analyze_repro_v2.py` corrects it.
- Environment: RTX PRO 4500 Blackwell (sm_120), driver 595.112.07, CUDA 12.8, Triton 3.9.0
  (b7ddcf86c095de79527ba3098503e73158bb94bd), torch 2.8.0+cu128, default clocks.

Licence: Apache-2.0.
