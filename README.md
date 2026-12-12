# GPU Microscope: reproduction packages for upstream reports

GPU Microscope is my independent measurement project on an NVIDIA RTX PRO 4500 Blackwell (sm_120). It measures GPU
behaviour with methods that need no privileged profiling counters: in-kernel clock and timer reads, SASS inspection,
and pre-registered predictions. This repository holds the public reproduction material behind four upstream
contributions. Each folder works on its own, with its own README, data, scripts, limitations and `SHA256SUMS`.

| Folder | Upstream | Status |
|---|---|---|
| [`cutlass-3732/`](cutlass-3732/) | Data point on [NVIDIA/cutlass#3732](https://github.com/NVIDIA/cutlass/issues/3732): FP8 `mma.sync` rates, plain vs block-scaled | [comment](https://github.com/NVIDIA/cutlass/issues/3732#issuecomment-7650993281) posted; issue open |
| [`proton-clock/`](proton-clock/) | Data on [triton-lang/triton#9660](https://github.com/triton-lang/triton/pull/9660): Proton trace units vs physical time | [comment](https://github.com/triton-lang/triton/pull/9660#issuecomment-7651011798) posted; docs change on [a branch](https://github.com/triton-lang/triton/compare/main...llmaza:triton:proton-trace-units-docs), PR offered |
| [`proton-sigfpe/`](proton-sigfpe/) | Bug [triton-lang/triton#13238](https://github.com/triton-lang/triton/issues/13238), fix [#13239](https://github.com/triton-lang/triton/pull/13239) | open, not merged |
| [`proton-keyerror/`](proton-keyerror/) | Bug [triton-lang/triton#13240](https://github.com/triton-lang/triton/issues/13240), fix [#13241](https://github.com/triton-lang/triton/pull/13241) | open, not merged |

None of these changes has been merged upstream.

## Findings

**CUTLASS #3732.** On the RTX PRO 4500, FP8 `mma.sync` with FP32 accumulate runs at the same rate as FP16
accumulate: 0.2498 MMA per clock per SM in both cases. The issue reports half rate on GeForce cards. With another
user's RTX PRO 6000 result, this is consistent with product-specific behaviour, not with a property of SM120. The
block-scaled form with unit scales is 0.78 % slower here.
- This is an instruction-issue microbenchmark. It doesn't claim any GEMM speedup.
- Correctness was checked only for single MMAs with exactly representable inputs and a zero initial accumulator.

**Proton clock (#9660).** Proton's intra-kernel Chrome trace mixes global-timer nanoseconds (CTA starts) with cycle
counts drawn as microseconds (scope lengths).
- At about 2.8 GHz, all 9,840 of 9,840 same-SM CTA pairs that ran one after another appear to overlap.
- Proton's cycle counts are right: within 0.03 % of `%clock64` in the worst case.
- Without locked clocks, no single postmortem frequency rescales durations to better than ±24.7 %.
- I suggest a documentation change only. The cycle-based default is intentional.

**Proton SIGFPE (#13238).** A kernel without `pl.scope` launched after a scoped kernel received a stale profile
buffer, and the process died from an integer division by zero. The fix has a Python part and a C++ part, an ablation
showing why both are there, and a regression test.

**Proton KeyError (#13240).** With the host buffer enabled, a kernel loaded in an earlier session raised `KeyError`.
The fix lets the Python metadata map persist across sessions, as libproton's does, and adds a regression test.

## Method

- **Measurements.** Rates come from clock reads inside the kernel (`%clock64`, `%globaltimer`, `%smid`), so they
  don't depend on the clock frequency. Each run records its environment: driver, CUDA, clocks, power and GPU
  processes. No device settings were changed. Profiling counters that the platform restricts were not used or
  worked around.
- **Pre-registration.** For the CUTLASS and Proton clock studies, predictions and analysis scripts were recorded in a
  hash-chained ledger before the confirmatory runs. Corrections are versioned rather than overwritten. One example:
  the minimax frequency in the Proton analysis was first computed as a harmonic midpoint, then corrected to the
  arithmetic midpoint, and `proton-clock/repro/analyze_repro_v2.py` carries the corrected version.
- **Regeneration.** Each package's analysis regenerates its published summary from the raw data with the standard
  library, and the result can be checked against `SHA256SUMS`.
- **Bug fixes.** Each was tested on a source build of Triton main:
  - the reproducer on unpatched main;
  - each part of the fix on its own;
  - the full Proton Python test suite on main and on the fix, with the failure lists compared.

  Failed attempts are kept, and each folder names them.

## Limitations

- One GPU model, one machine, one driver (595.112.07) and CUDA 12.8. Nothing here is a claim about other products.
- The microbenchmarks measure instruction issue and trace units, not application performance.
- Clocks could not be locked on this platform, and hardware profiling counters were not available.
- In the two Proton bug folders, paths in the text logs are rewritten to placeholders. Compiler outputs (PTX, SASS)
  are byte-for-byte unchanged and contain the build machine's source paths.
- The raw research ledger and the internal review packages are not part of this repository.

## Corrections

- 2026-12-12: The Proton suite comparisons first said that `test_pcsampling` was refused by this machine's
  profiling permissions. The error is `CUPTI_ERROR_HARDWARE_BUSY` (26): "the performance monitoring hardware is in
  use by other client". It is not a permission error. The READMEs, `PR.md` files and both PR descriptions are
  corrected. The test results are unchanged.

## License

The scripts and documentation here are Apache-2.0 (see `LICENSE`). The `.patch` files modify Triton, which is MIT
licensed; they are offered under Triton's license as part of the linked pull requests.
