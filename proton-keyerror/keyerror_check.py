# Separate pre-existing issue (not the SIGFPE): with enable_host_buffer=True, a kernel compiled in an earlier
# session raises KeyError in InstrumentationHook._populate_host_buffer in a later session.
import torch, triton, triton.language as tl, triton.profiler as proton
from triton.profiler.hooks.instrumentation import InstrumentationHook


@triton.jit
def k(x):
    tl.store(x, tl.load(x) + 1)


x = torch.zeros(1, device="cuda")
proton.start("ke1", backend="instrumentation"); k[(1, )](x); proton.finalize()
InstrumentationHook.enable_host_buffer = True
proton.start("ke2", backend="instrumentation")
try:
    k[(1, )](x)
    print("no KeyError")
except KeyError as e:
    print("KeyError", e)
finally:
    proton.finalize()
