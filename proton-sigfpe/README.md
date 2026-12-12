# Proton SIGFPE: a kernel without scopes launched after a scoped kernel

- Issue: [triton-lang/triton#13238](https://github.com/triton-lang/triton/issues/13238)
- Fix and regression test: [triton-lang/triton#13239](https://github.com/triton-lang/triton/pull/13239)
  (open, not merged)

With `backend="instrumentation"`, a kernel with no `pl.scope` that runs after a scoped kernel in the same session
kills the process with SIGFPE (exit 136). The scope-less launch receives the scoped kernel's stale profile buffer,
and `InstrumentationProfiler::getParserConfig` divides the buffer size by the kernel's profile scratch size of 0.
`ISSUE.md` explains the cause step by step.

## Contents

| Path | What it is |
|---|---|
| `ISSUE.md`, `PR.md` | The issue and PR text as posted |
| `0001-proton-sigfpe.patch` | The PR commit (`git am`-able onto Triton main `bc04fcf5`) |
| `repro_sigfpe.py` | Minimal reproducer: `python -X faulthandler repro_sigfpe.py {crash,scoped,unscoped,reversed}` |
| `native_guard_check.py` | Calls `exit_instrumented_op` directly, to test the C++ checks without the Python change |
| `state_check.py` | Longer scoped/unscoped/deactivate sequences; checks event counts and host-buffer state |
| `apply_fix.py` | Applies the fix in parts (`native`, `python`, `test`), used for the ablation |
| `run_matrix.sh` | Runs the reproducer cases and the regression test; paths come from environment variables |
| `results/final/` | Runs of the PR commit, plus the native-check control on unpatched main |
| `results/combined/` | This PR merged with the KeyError fix (#13241) |
| `results/initial/` | The first fix iteration, kept as recorded (see below) |

## Results (Triton main `bc04fcf5`, RTX PRO 4500 Blackwell sm_120, CUDA 12.8, torch 2.8.0)

| Build | Reproducer: scoped → unscoped | Regression test `[host buffer off / on]` |
|---|---|---|
| main (`results/initial/1_main_unpatched`) | SIGFPE, exit 136, 2 of 2 | pytest killed by SIGFPE |
| Python change only (`initial/2_python_only`) | OK | pass / pass |
| C++ change only (`initial/4_native_only`) | OK | pass / **fail**: stale 2,176-byte payload |
| PR commit (`final/1_revised_fix`) | OK | pass / pass |

- **Direct native check** (`final/3_native_guard`, `final/5_native_guard_check_unpatched_main`):
  - main: SIGFPE, exit 136;
  - PR: a clean return for the scope-less kernel, `RuntimeError` for an unknown function id, and the session keeps
    recording afterwards.
- **State check** (`final/2_state_check`): all 5 sequences pass.
- **Full `third_party/proton/test`**, without the C++ `unittest/`:
  - main: 115 passed, 29 failed, 9 skipped;
  - PR: 117 passed, with the same 29 failures and skips (`final/4_full_proton_suite`);
  - main's run is in `../proton-keyerror/results/4_clean_main_full_proton_suite`.

  The 29 failures are environmental and identical on main:
  - `test_pcsampling` fails with `CUPTI_ERROR_HARDWARE_BUSY` (26, "the performance monitoring hardware is in use by other client");
  - 26 tests then fail with a session-mode error;
  - two CLI tests need entry points on `PATH`.

## The two iterations

`results/initial/` holds the first fix. It returned silently from `exitInstrumentedOp` for a function without
registered metadata. In review I changed that to raise `RuntimeError` before any state changes. Unpatched main
already raised in that case, but only after `enterOp` had run; a silent return would have dropped data without any
sign. `results/final/` tests the changed commit. `results/initial/fix.patch` is the first version, and
`results/initial/build_main.log` is the full source build. That log shows 5 compiler jobs killed during the build;
the build still completed, and every test ran on its output.

`results/initial/run_390_attempt1_missing_enable_semantic` and
`results/final/3_native_guard/attempt1_check_string_too_strict.out` are failed attempts. They are kept on purpose:
- in the first, the reproducer lacked `pl.enable_semantic("triton")`;
- in the second, the check's string match missed the `[PROTON]` message prefix; the behaviour itself was correct.

## Limitations

- There is no native backtrace, because no debugger was available. The C++ location comes from the source, the
  ablation and the direct native check.
- AMD and CUDA graphs were not tested. The C++ unit tests (`third_party/proton/test/unittest`) were not run.
- The results come from one machine and one GPU.
- Paths in the text logs are rewritten: `<triton>` is the Triton checkout, `<venv>` the Python environment, and
  `<work>` the working directory. Nothing else in the logs is changed.

`SHA256SUMS` covers every file in this folder.
