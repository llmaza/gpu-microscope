Fixes #13238.

A kernel without `pl.scope` launched after a scoped kernel in the same instrumentation session received the scoped
kernel's stale profile buffer. `getParserConfig` then divided by the kernel's `profile_scratch_size` of 0, and the
process died with SIGFPE. The issue has the reproducer and the cause.

**Changes**
- `InstrumentationHook.exit`: set `self.buffer = None` after each launch. The allocator runs only for kernels with
  profile scratch memory, so a buffer must not outlive the launch it was allocated for. This change alone removes the
  crash. It also stops the scoped kernel's payload from being copied into a scope-less kernel's host buffer.
- `InstrumentationProfiler::exitInstrumentedOp`: before any profiler state changes,
  - return early for a function with no profile scratch memory;
  - raise `RuntimeError` for a function with no registered metadata.

  Previously that second case threw `std::out_of_range` from `functionMetadata.at()` inside `getParserConfig`, after
  `enterOp` had already run.
- `getParserConfig`: raise `InvalidArgument` instead of dividing by a zero scratch size.
- `test_scoped_then_unscoped`, parametrized over `enable_host_buffer`. It launches scoped and unscoped kernels in the
  order S U U S U S and checks:
  - the kernels ran;
  - there is one `scoped` event per scoped launch;
  - the scope-less kernel has no events;
  - with the host buffer, its header has `payload_size == 0`.

**Why keep the native checks when the Python change alone passes the test**

- With only the Python change, the division in `getParserConfig` stays safe only while no caller passes a non-null
  buffer for a kernel without profile scratch memory. That depends on code outside libproton:
  - each launcher calling the profile allocator only when `profile_scratch_size > 0`. The NVIDIA and AMD drivers do
    this in `allocate_scratch`; out-of-tree backends (#10246) bring their own launchers.
  - the hook's buffer handling, which #9712 rewrites.
- A zero divisor here is an integer division by zero. The process dies with no Python traceback and no way to
  recover, so the invariant is worth enforcing where the division happens.
- The cost is one hash lookup per instrumented launch, which `getParserConfig` already does.
- The script below calls `exit_instrumented_op` directly, bypassing the Python change:
  - main: SIGFPE, exit 136;
  - this PR: a clean return for the scope-less kernel, and `RuntimeError` for an unknown function id;
  - after the error, the session keeps recording and finalizes normally.

<details><summary>Direct check of the native path</summary>

```python
# Direct check of the native guards in InstrumentationProfiler::exitInstrumentedOp, bypassing the Python hook's
# own `self.buffer = None` fix. Calls libproton.exit_instrumented_op the way a caller other than the hook could.
#   1. scope-less kernel + a live, non-null profile buffer   -> returns without parsing (unpatched: SIGFPE)
#   2. function id with no registered metadata + live buffer -> RuntimeError before any profiler state changes
#   3. the session still finalizes and the trace holds exactly the scoped launches
# Prints one JSON line; exit 0 only if all checks pass.
import json, os, sys, tempfile
import torch
import triton
import triton.language as tl
import triton.profiler as proton
import triton.profiler.language as pl
from triton._C.libproton import proton as libproton
from triton.profiler.hooks.instrumentation import InstrumentationHook

pl.enable_semantic("triton")


@triton.jit
def scoped(x):
    with pl.scope("s"):
        tl.store(x, tl.load(x) + 1)


@triton.jit
def unscoped(x):
    tl.store(x, tl.load(x) + 10)


out = os.path.join(os.environ.get("NATIVE_CHECK_DIR") or tempfile.mkdtemp(), "native_guard")
x = torch.zeros(1, device="cuda")
proton.start(out, backend="instrumentation", data="trace")
scoped[(1, )](x, num_warps=1)
unscoped_kernel = unscoped[(1, )](x, num_warps=1)
torch.cuda.synchronize()

# A live profile buffer, as left by a scoped launch.
buf = torch.empty(4096, dtype=torch.uint8, device="cuda")
stream = torch.cuda.current_stream().cuda_stream
res = {}
libproton.exit_instrumented_op(stream, unscoped_kernel.function, buf.data_ptr(), buf.numel())
res["scopeless_with_buffer"] = "returned"
try:
    libproton.exit_instrumented_op(stream, 0xDEAD, buf.data_ptr(), buf.numel())
    res["unknown_function"] = "returned (expected RuntimeError)"
except RuntimeError as e:
    res["unknown_function"] = f"RuntimeError: {e}"
scoped[(1, )](x, num_warps=1)
torch.cuda.synchronize()
proton.finalize()
ev = json.load(open(out + ".chrome_trace"))["traceEvents"]
res.update(x=x.item(), scoped_events=[e.get("name") for e in ev].count("s"),
           unscoped_events=sum(e.get("cat") == "unscoped" for e in ev), active_count=InstrumentationHook.active_count)
res["pass"] = ("No instrumentation metadata for function" in res["unknown_function"] and res["x"] == 12
               and res["scoped_events"] == 2 and res["unscoped_events"] == 0 and res["active_count"] == 0)
print(json.dumps(res))
sys.exit(0 if res["pass"] else 1)
```

</details>

If you would rather keep the PR to the Python change and the test, I'm happy to drop the C++ part.

**Testing** (RTX PRO 4500 Blackwell, sm_120, CUDA 12.8, torch 2.8.0, main `bc04fcf5`)

| Build | Reproducer, scoped → unscoped | `test_scoped_then_unscoped[False / True]` |
|---|---|---|
| main | SIGFPE, exit 136 (2 of 2) | pytest killed by SIGFPE |
| Python change only | OK | pass / pass |
| C++ change only | OK | pass / **fail**: stale payload, `assert 2176 == 0` |
| This PR | OK | pass / pass |

- `third_party/proton/test`, excluding the C++ `unittest/` directory:
  - main: 115 passed, 29 failed, 9 skipped;
  - this PR: 117 passed, with the same 29 failures and skips.

  The 29 failures are environmental and identical on main:
  - `test_pcsampling` fails with `CUPTI_ERROR_HARDWARE_BUSY` (26, "the performance monitoring hardware is in use by other client");
  - 26 `test_profile.py` tests then fail with "Cannot add a session with the same profiler but a different mode";
  - two CLI tests need the `proton` / `proton-viewer` entry points on `PATH`.
- A separate script checks longer sequences in one process:
  - sequences `SUUSUS`, `SU-US+SU` (with deactivate/activate) and `SUSU`;
  - `USSUUS` and `SUSU` with the host buffer.

  Each passes: tensor values, event counts, `payload_size == 0` after each scope-less launch, and no active hook
  after `finalize`.
- `pre-commit run --from-ref origin/main --to-ref HEAD` passes.
- Not tested: AMD and CUDA graphs.

#9712 rewrites `exitInstrumentedOp`. If it lands first, its queued path needs the same zero-scratch check.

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
