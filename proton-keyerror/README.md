# Proton KeyError: host buffer for a kernel loaded in an earlier session

- Issue: [triton-lang/triton#13240](https://github.com/triton-lang/triton/issues/13240)
- Fix and regression test: [triton-lang/triton#13241](https://github.com/triton-lang/triton/pull/13241)
  (open, not merged)

With `InstrumentationHook.enable_host_buffer = True`, launching a kernel that was first loaded in an earlier
instrumentation session raises `KeyError` in `_populate_host_buffer`. Each `proton.start` creates a new hook whose
`metadata_path` map starts empty, and the map is filled only when a kernel is loaded. libproton keeps its function
metadata across sessions on purpose. The fix makes the Python map persist across sessions in the same way.

## Contents

| Path | What it is |
|---|---|
| `ISSUE.md`, `PR.md` | The issue and PR text as posted |
| `0001-proton-keyerror.patch` | The PR commit (`git am`-able onto Triton main `bc04fcf5`) |
| `repro_keyerror.py` | Reproducer: `python repro_keyerror.py {bug,no_hostbuf,fresh,one_session}` |
| `keyerror_check.py` | The first, smaller check, which catches the exception and prints it |
| `apply_fix.py` | Applies the fix and the test separately (`fix`, `test`) |
| `results/` | All runs (below) |

## Results (Triton main `bc04fcf5`, RTX PRO 4500 Blackwell sm_120, CUDA 12.8, torch 2.8.0)

| Run | Outcome |
|---|---|
| `0_clean_main`: clean main, no local changes | `bug` raises KeyError (2 of 2 runs); the 3 controls pass |
| `1_test_only`: new test, no fix | fails with KeyError |
| `2_fixed`: PR commit | test passes; all reproducer cases pass |
| `3_full_proton_suite`: PR commit | 116 passed, 29 failed, 9 skipped |
| `4_clean_main_full_proton_suite`: main | 115 passed, 29 failed, 9 skipped (the same 29) |

The 29 failures are environmental and identical on main:
- `test_pcsampling` fails with `CUPTI_ERROR_HARDWARE_BUSY` (26, "the performance monitoring hardware is in use by other client");
- 26 tests then fail with a session-mode error;
- two CLI tests need entry points on `PATH`.

The fix is independent of the SIGFPE fix (#13239). With both merged, the suite gives 118 passed and the same
failures; that run is in `../proton-sigfpe/results/combined/`.

## Limitations

- AMD was not tested. The C++ unit tests were not run.
- The results come from one machine and one GPU.
- Paths in the text logs are rewritten to `<triton>`, `<venv>` and `<work>`.

`SHA256SUMS` covers every file in this folder.
