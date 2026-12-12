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
