### Describe the bug

With `InstrumentationHook.enable_host_buffer = True`, launching a kernel that was first loaded in an earlier
instrumentation session raises `KeyError` in `InstrumentationHook._populate_host_buffer`.

```python
import torch, triton, triton.language as tl
import triton.profiler as proton
from triton.profiler.hooks.instrumentation import InstrumentationHook

@triton.jit
def k(x):
    tl.store(x, tl.load(x) + 1)

x = torch.zeros(1, device="cuda")
proton.start("s1", backend="instrumentation")
k[(1,)](x)
proton.finalize()

InstrumentationHook.enable_host_buffer = True
proton.start("s2", backend="instrumentation")
k[(1,)](x)             # KeyError
proton.finalize()
```

```
  File ".../triton/profiler/hooks/hook.py", line 61, in exit
    hook.exit(metadata)
  File ".../triton/profiler/hooks/instrumentation.py", line 256, in exit
    self._populate_host_buffer(func)
  File ".../triton/profiler/hooks/instrumentation.py", line 259, in _populate_host_buffer
    if function and self.metadata_path[function]:
                    ~~~~~~~~~~~~~~~~~~^^^^^^^^^^
KeyError: 1127359696
```

| Case | Result |
|---|---|
| `k` in session 1, then `k` in session 2 with the host buffer | **KeyError** (2 of 2 runs) |
| same, but session 2 without the host buffer | OK |
| session 2 with the host buffer runs a kernel first loaded in session 2 | OK |
| one host-buffer session runs `k` twice | OK |

The same happens when both sessions use the host buffer, and with kernels that have `pl.scope`.

**Cause**

- `proton.start` creates a new `InstrumentationHook`, and `metadata_path` is an instance attribute that starts empty.
- It is filled in `init_handle`, which runs when a kernel is loaded. A kernel loaded during session 1 is not loaded
  again in session 2, so session 2's hook never sees it.
- libproton keeps its function metadata across sessions on purpose. `InstrumentationProfiler::doStop` says "we don't
  clear function metadata and names here, as they may be reused when the profiler is started again". So the trace
  itself is fine, and only the Python host-buffer path fails.

I have a fix with a regression test and will link the PR here.

### Environment details

- Triton: main at `bc04fcf55a05acbc9497efdbbea4a7c16e1e17aa`, built from source, no local changes
- GPU: NVIDIA RTX PRO 4500 Blackwell (sm_120), driver 595.112.07, CUDA 12.8
- torch 2.8.0+cu128, Python 3.12.3, Ubuntu 24.04
