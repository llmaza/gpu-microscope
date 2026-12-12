Fixes #13240.

`InstrumentationHook.metadata_path` maps a kernel's function handle to its metadata file. It is filled in
`init_handle`, which runs once, when the kernel is loaded. Each `proton.start` creates a new hook with an empty map,
so a kernel loaded in an earlier session is missing from it. With `enable_host_buffer`, `_populate_host_buffer` then
raised `KeyError` for that kernel.

**Change**
- Make `metadata_path` a class attribute shared by all hook instances. This matches libproton, which keeps function
  metadata across sessions for the same reason (`InstrumentationProfiler::doStop`). `destroy_handle` still removes
  entries when a kernel is unloaded.
- Add `test_host_buffer_kernel_from_earlier_session`. It launches one scoped kernel in two host-buffer sessions and
  checks:
  - the kernel ran twice;
  - each session's trace has one event;
  - the second session fills the same host-buffer header as the first, including a non-zero payload size.

**Testing** (RTX PRO 4500 Blackwell, sm_120, CUDA 12.8, torch 2.8.0, main `bc04fcf5`)
- New test on main without the fix: fails with `KeyError`. With the fix: passes.
- Reproducer from the issue and its three controls: all pass with the fix.
- `third_party/proton/test`, excluding the C++ `unittest/` directory:
  - main: 115 passed, 29 failed, 9 skipped;
  - this PR: 116 passed, with the same 29 failures and skips.

  The 29 failures are environmental and identical on main:
  - `test_pcsampling` fails with `CUPTI_ERROR_HARDWARE_BUSY` (26, "the performance monitoring hardware is in use by other client");
  - 26 `test_profile.py` tests then fail with "Cannot add a session with the same profiler but a different mode";
  - two CLI tests need the `proton` / `proton-viewer` entry points on `PATH`.
- Independent of #13239 (SIGFPE fix): the two branches merge cleanly, and with both applied the suite gives 118
  passed with the same 29 failures.
- `pre-commit run --from-ref origin/main --to-ref HEAD` passes.
- Not tested: AMD.

# New contributor declaration
- [x] I am not making a trivial change, such as fixing a typo in a comment.

- [x] I have written a PR description following these
  [rules](https://cbea.ms/git-commit/#why-not-how).

- [x] I have run `pre-commit run --from-ref origin/main --to-ref HEAD`.

- Select one of the following.
  - [x] I have added tests.
    - `/test` for `lit` tests
    - `/unittest` for C++ tests
    - `/python/test` for end-to-end tests
  - [ ] This PR does not need a test because `FILL THIS IN`.

- Select one of the following.
  - [x] I have not added any `lit` tests.
  - [ ] The `lit` tests I have added follow these [best practices](https://mlir.llvm.org/getting_started/TestingGuide/#filecheck-best-practices),
    including the "tests should be minimal" section. (Usually running Python code
    and using the instructions it generates is not minimal.)
