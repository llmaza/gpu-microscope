# Minimal reproducer: Proton instrumentation crashes (SIGFPE) when a kernel without `pl.scope`
# runs after a scoped kernel in the same session.
#   python repro_sigfpe.py crash      -> scoped, then unscoped   (expected on 3.9.0/main: killed by SIGFPE, exit 136)
#   python repro_sigfpe.py scoped     -> scoped only             (control: OK)
#   python repro_sigfpe.py unscoped   -> unscoped only           (control: OK)
#   python repro_sigfpe.py reversed   -> unscoped, then scoped   (control: OK)
import sys
import torch
import triton
import triton.language as tl
import triton.profiler as proton
import triton.profiler.language as pl

pl.enable_semantic("triton")  # allow pl.scope in @triton.jit kernels


@triton.jit
def scoped(x):
    with pl.scope("s"):
        tl.store(x, tl.load(x) + 1)


@triton.jit
def unscoped(x):
    tl.store(x, tl.load(x) + 1)


order = {"crash": [scoped, unscoped], "scoped": [scoped], "unscoped": [unscoped], "reversed": [unscoped, scoped]}[sys.argv[1]]
x = torch.zeros(1, device="cuda")
proton.start("repro_sigfpe", backend="instrumentation")
for k in order:
    k[(1, )](x)
    torch.cuda.synchronize()
proton.finalize()
print(sys.argv[1], "OK", x.item(), "triton", triton.__version__)
