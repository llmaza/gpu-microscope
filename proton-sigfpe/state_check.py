# Profiler-state check for the SIGFPE fix: repeated sessions in one process, scoped/unscoped transitions,
# deactivate/activate, both host-buffer settings. Prints one JSON line per session; exit 1 on any failed check.
import json, sys, tempfile, os
import torch
import triton
import triton.language as tl
import triton.profiler as proton
import triton.profiler.language as pl
from triton.profiler.hooks.instrumentation import InstrumentationHook

pl.enable_semantic("triton")


@triton.jit
def scoped(x):
    with pl.scope("s"):
        tl.store(x, tl.load(x) + 1)


@triton.jit
def unscoped(x):
    tl.store(x, tl.load(x) + 10)


K = {"S": scoped, "U": unscoped}
ok = True
tmp = os.environ.get("STATE_CHECK_DIR") or tempfile.mkdtemp()  # trace output directory
# (sequence, host_buffer); "-" = proton.deactivate(), "+" = proton.activate()
ALL = [("SUUSUS", False), ("SU-US+SU", False), ("USSUUS", True), ("SUSU", False), ("SUSU", True)]
# argv: indices of plans to run, in order (default: all). See KNOWN_UNRELATED_KEYERROR in the README.
plans = [ALL[int(i)] for i in sys.argv[1:]] or ALL
for i, (seq, hb) in enumerate(plans):
    x = torch.zeros(1, device="cuda")
    InstrumentationHook.enable_host_buffer = hb
    path = os.path.join(tmp, f"s{i}")
    sid = proton.start(path, backend="instrumentation", data="trace")
    active, n_scoped_active, n_scoped, n_unscoped = True, 0, 0, 0
    payload_after_unscoped = []
    for c in seq:
        if c == "-":
            proton.deactivate(sid); active = False; continue
        if c == "+":
            proton.activate(sid); active = True; continue
        K[c][(1, )](x, num_warps=1)
        torch.cuda.synchronize()
        n_scoped += c == "S"; n_unscoped += c == "U"; n_scoped_active += (c == "S" and active)
        if c == "U" and hb and active:
            payload_after_unscoped.append(int(InstrumentationHook.host_buffer[:20].view(torch.int32)[4]))
    proton.finalize()
    InstrumentationHook.enable_host_buffer = False
    ev = json.load(open(path + ".chrome_trace"))["traceEvents"]
    names = [e.get("name") for e in ev]
    res = {"session": i, "seq": seq, "host_buffer": hb,
           "x": x.item(), "x_expected": n_scoped + 10 * n_unscoped,
           "scoped_events": names.count("s"), "scoped_launches_while_active": n_scoped_active,
           "unscoped_events": sum(1 for e in ev if e.get("cat") == "unscoped"),
           "payload_size_after_unscoped": payload_after_unscoped,
           "active_count_after_finalize": InstrumentationHook.active_count}
    res["pass"] = (res["x"] == res["x_expected"] and res["scoped_events"] == n_scoped_active and res["unscoped_events"] == 0
                   and all(p == 0 for p in payload_after_unscoped) and res["active_count_after_finalize"] == 0)
    ok &= res["pass"]
    print(json.dumps(res))
print("OVERALL", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
