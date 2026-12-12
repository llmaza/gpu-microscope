# Minimal reproducer: with InstrumentationHook.enable_host_buffer, a kernel that was loaded during an earlier
# Proton instrumentation session raises KeyError in InstrumentationHook._populate_host_buffer.
#   python repro_keyerror.py bug          -> session 1 runs k; session 2 (host buffer) runs k again   (KeyError)
#   python repro_keyerror.py no_hostbuf   -> same, but session 2 without host buffer                  (control)
#   python repro_keyerror.py fresh        -> session 2 (host buffer) runs a kernel first loaded there (control)
#   python repro_keyerror.py one_session  -> one host-buffer session runs k twice                     (control)
import sys
import torch
import triton
import triton.language as tl
import triton.profiler as proton
from triton.profiler.hooks.instrumentation import InstrumentationHook


@triton.jit
def k(x):
    tl.store(x, tl.load(x) + 1)


@triton.jit
def k2(x):
    tl.store(x, tl.load(x) + 2)


case = sys.argv[1]
x = torch.zeros(1, device="cuda")
if case == "one_session":
    InstrumentationHook.enable_host_buffer = True
    proton.start("ke_s1", backend="instrumentation")
    k[(1, )](x)
    k[(1, )](x)
    proton.finalize()
else:
    proton.start("ke_s1", backend="instrumentation")
    k[(1, )](x)
    proton.finalize()
    InstrumentationHook.enable_host_buffer = case != "no_hostbuf"
    proton.start("ke_s2", backend="instrumentation")
    (k2 if case == "fresh" else k)[(1, )](x)
    torch.cuda.synchronize()
    proton.finalize()
print(case, "OK", x.item(), "triton", triton.__version__)
