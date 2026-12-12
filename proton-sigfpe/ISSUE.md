### Describe the bug

With `backend="instrumentation"`, a kernel without `pl.scope` that is launched after a kernel with `pl.scope` in the
same session kills the process with SIGFPE (exit code 136). Each kernel works on its own, and so does the reverse
order.

```python
import torch, triton, triton.language as tl
import triton.profiler as proton
import triton.profiler.language as pl

pl.enable_semantic("triton")

@triton.jit
def scoped(x):
    with pl.scope("s"):
        tl.store(x, tl.load(x) + 1)

@triton.jit
def unscoped(x):
    tl.store(x, tl.load(x) + 1)

x = torch.zeros(1, device="cuda")
proton.start("repro", backend="instrumentation")
scoped[(1,)](x)
unscoped[(1,)](x)      # Floating point exception (core dumped)
proton.finalize()
```

| Launch order in one session | Result |
|---|---|
| scoped → unscoped | **SIGFPE, exit 136** (2 of 2 runs) |
| scoped only | OK |
| unscoped only | OK |
| unscoped → scoped | OK |

`python -X faulthandler` on main:

```
Fatal Python error: Floating point exception

Current thread (most recent call first):
  File ".../triton/profiler/hooks/instrumentation.py", line 253 in exit
  File ".../triton/profiler/hooks/hook.py", line 61 in exit
  File ".../triton/knobs.py", line 433 in __call__
  File ".../triton/backends/nvidia/driver.py", line 369 in __call__
  File ".../triton/runtime/jit.py", line 797 in run
```

**Cause**

1. The launcher calls the profile allocator only when `profile_scratch_size > 0` (`allocate_scratch` in
   `third_party/nvidia/backend/driver.py`). The allocator is what sets `InstrumentationHook.buffer`.
2. For a kernel without scopes the allocator is not called, so `self.buffer` still holds the previous scoped kernel's
   buffer. Only `deactivate()` resets it.
3. `InstrumentationHook.exit` passes that stale pointer and size to `exit_instrumented_op`, so the
   `if (!buffer || !hostBuffer) return;` check there does not fire.
4. `getParserConfig` computes `bufferSize / config->scratchMemSize` with this kernel's `profile_scratch_size` of 0,
   an integer division by zero.

With `enable_host_buffer=True` the same stale buffer also makes `_populate_host_buffer` copy the previous kernel's
payload (2,176 bytes in the reproducer) into the scope-less kernel's host buffer.

#10899 fixed the Python `_populate_host_buffer` division for scope-less kernels. Its test,
`test_no_scope_zero_scratch`, runs a scope-less kernel on its own, where the buffer is `None`. This is the remaining
native path, which is reached only after a scoped launch.

I have a fix with a regression test and will link the PR here.

### Environment details

- Triton: main at `bc04fcf55a05acbc9497efdbbea4a7c16e1e17aa`, built from source. Also reproduced with the 3.9.0 wheel.
- GPU: NVIDIA RTX PRO 4500 Blackwell (sm_120), driver 595.112.07, CUDA 12.8
- torch 2.8.0+cu128, Python 3.12.3, Ubuntu 24.04
