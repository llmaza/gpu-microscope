# SPDX-License-Identifier: Apache-2.0
"""Minimal executable reproducer: Proton intra-kernel Chrome trace converts cycles to µs at a fixed 1 GHz.

One Triton kernel (`work_kernel`) runs a dependent FMA loop inside `pl.scope("work")`. Around the same region it
reads %globaltimer (ns) and %clock64 (cycles) with inline PTX and stores them per program. That gives, in the same
launch, (a) Proton's trace `dur`, (b) the physical duration in ns and (c) the effective SM clock.

Parts (pick with --part):
  trace     : Proton session; conditions idle_burst, self_sustained, load_burst, load_sustained; plus a multi-wave launch.
  overhead  : no Proton session; variants `scoped` (pl.scope present, no session) and `twin` (no pl.scope), interleaved.
              Run `trace` for the instrumented numbers; compare cycles/ns per program.

Outputs (in --out DIR): <part>.jsonl (raw stamps, event times, nvidia-smi snapshots), proton_<cond>.chrome_trace
(original Proton output, unmodified), kernel_*.ptx / *.sass (compiled code), env.json (versions).
No device settings are changed. The load conditions use torch matmuls from this same process.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time

import torch
import triton
import triton.language as tl
import triton.profiler as proton
import triton.profiler.language as pl

N_FMA = 100_000      # ~270 µs at 2.8 GHz with a 4.4-cycle dependent FMA
N_FMA_WAVE = 10_000  # multi-wave launch: ~27 µs per CTA
A, B = 0.999, 0.001  # x <- a*x + b converges to 1; closed form used as the correctness check


@triton.jit
def _clock(dummy):
    return tl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l,r", [dummy], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def _gtime(dummy):
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [dummy], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def _smid(dummy):
    return tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r,r", [dummy], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def work_kernel(out, st, N, a, b):
    pid = tl.program_id(0)
    x = tl.full([32], 0.0, tl.float32) + (pid % 7).to(tl.float32)
    g0 = _gtime(pid)
    c0 = _clock(pid)
    with pl.scope("work"):
        for i in range(N):
            x = x * a + b
    c1 = _clock(pid)
    g1 = _gtime(pid)
    sm = _smid(pid)
    tl.store(out + pid * 32 + tl.arange(0, 32), x)
    tl.store(st + pid * 5 + 0, c0)
    tl.store(st + pid * 5 + 1, c1)
    tl.store(st + pid * 5 + 2, g0)
    tl.store(st + pid * 5 + 3, g1)
    tl.store(st + pid * 5 + 4, sm.to(tl.int64))


@triton.jit
def twin_kernel(out, st, N, a, b):  # identical body without the Proton scope
    pid = tl.program_id(0)
    x = tl.full([32], 0.0, tl.float32) + (pid % 7).to(tl.float32)
    g0 = _gtime(pid)
    c0 = _clock(pid)
    for i in range(N):
        x = x * a + b
    c1 = _clock(pid)
    g1 = _gtime(pid)
    sm = _smid(pid)
    tl.store(out + pid * 32 + tl.arange(0, 32), x)
    tl.store(st + pid * 5 + 0, c0)
    tl.store(st + pid * 5 + 1, c1)
    tl.store(st + pid * 5 + 2, g0)
    tl.store(st + pid * 5 + 3, g1)
    tl.store(st + pid * 5 + 4, sm.to(tl.int64))


def smi():
    q = "pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active"
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        v = [x.strip() for x in r.stdout.strip().split(",")]
        return dict(zip(q.split(","), v))
    except Exception as e:  # telemetry is provenance only
        return {"error": str(e)}


def check(out, grid, n):
    x0 = torch.tensor([float(p % 7) for p in range(grid)], dtype=torch.float64)
    ref = (A ** n) * (x0 - 1.0) + 1.0
    got = out.view(grid, 32).double().cpu()
    err = (got - ref[:, None]).abs().max().item()
    return {"max_abs_err": err, "pass": err < 1e-3}


class Runner:
    def __init__(self, outdir, sink):
        self.outdir, self.sink = outdir, sink
        self.ev0, self.ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        self.load_stream = torch.cuda.Stream()
        lo, hi = torch.cuda.Stream.priority_range() if hasattr(torch.cuda.Stream, "priority_range") else (0, -1)
        self.meas_stream = torch.cuda.Stream(priority=-1)
        self.ma = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
        self.mb = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)

    def launch(self, kern, cond, rep, grid, n, extra=None):
        out = torch.empty(grid * 32, device="cuda")
        st = torch.zeros(grid * 5, dtype=torch.int64, device="cuda")
        s = self.meas_stream
        # v3: order the measurement stream after the zero-fill of `st` (issued on the current stream). Without this the
        # low-priority fill could run after the kernel under matmul load and wipe the stamps (seen in confirm_v2).
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self.ev0.record(s)
            t_call = time.perf_counter()
            kern[(grid,)](out, st, n, A, B, num_warps=1)
            t_call = time.perf_counter() - t_call
            self.ev1.record(s)
        self.ev1.synchronize()
        ems = self.ev0.elapsed_time(self.ev1)
        torch.cuda.current_stream().wait_stream(s)
        rows = st.view(grid, 5).tolist()
        rec = {"type": "launch", "cond": cond, "rep": rep, "kernel": kern.fn.__name__ if hasattr(kern, "fn") else str(kern), "grid": grid, "n_fma": n,
               "event_ms": ems, "launch_call_ms": t_call * 1e3, "stamps": [{"pid": p, "c0": r[0], "c1": r[1], "g0": r[2], "g1": r[3], "smid": r[4]} for p, r in enumerate(rows)],
               "check": check(out, grid, n), "stamps_nonzero": all(r[3] > r[2] > 0 for r in rows), "t_wall": time.time()}
        if extra:
            rec.update(extra)
        self.sink.write(json.dumps(rec) + "\n")
        self.sink.flush()
        return rec

    def load_start(self, seconds):
        # enqueue fp16 matmuls on a separate stream for ~`seconds` of GPU work (own process only)
        with torch.cuda.stream(self.load_stream):
            t = time.time()
            c = torch.mm(self.ma, self.mb)
            torch.cuda.current_stream().synchronize()
            per = max(time.time() - t, 1e-3)
            for _ in range(int(seconds / per) + 1):
                c = torch.mm(self.ma, self.mb)
        return per

    def load_wait(self):
        self.load_stream.synchronize()


def dump_code(kern, outdir, tag):
    # compiled artefacts of the most recent specialisation
    try:
        cache = kern.device_caches[torch.cuda.current_device()][0]
        ck = list(cache.values())[-1]
        open(os.path.join(outdir, f"kernel_{tag}.ptx"), "w").write(ck.asm["ptx"])
        cub = os.path.join(outdir, f"kernel_{tag}.cubin")
        open(cub, "wb").write(ck.asm["cubin"])
        r = subprocess.run([shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump", "-sass", cub], capture_output=True, text=True)
        open(os.path.join(outdir, f"kernel_{tag}.sass"), "w").write(r.stdout)
    except Exception as e:
        open(os.path.join(outdir, f"kernel_{tag}.error"), "w").write(repr(e))


def env(outdir, args):
    e = {"argv": sys.argv, "python": platform.python_version(), "triton": triton.__version__, "torch": torch.__version__,
         "torch_cuda": torch.version.cuda, "device": torch.cuda.get_device_name(), "cc": torch.cuda.get_device_capability(),
         "sms": torch.cuda.get_device_properties(0).multi_processor_count, "smi": smi(),
         "env": {k: os.environ.get(k) for k in ("TRITON_DEFAULT_FP_FUSION", "CUDA_MODULE_LOADING")}}
    try:
        e["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    json.dump(e, open(os.path.join(outdir, f"env_{args.part}.json"), "w"), indent=1)


def part_trace(args, R):
    pl.enable_semantic("triton")
    reps, grid = args.reps, 4
    conds = ["idle_burst", "self_sustained", "load_burst", "load_sustained", "multiwave"]
    for cond in conds:
        name = os.path.join(args.out, f"proton_{cond}")
        # warm-compile outside any session so compilation time never sits inside a measurement
        if cond == conds[0]:
            sid = proton.start(os.path.join(args.out, "proton_compile_warmup"), data="trace", backend="instrumentation", mode=proton.mode.Default())
            R.launch(work_kernel, "compile_warmup", 0, grid, N_FMA)  # same integer specialisation as the measured launches
            proton.finalize()
            dump_code(work_kernel, args.out, "work_instrumented")
            o_ = torch.empty(grid * 32, device="cuda"); s_ = torch.zeros(grid * 5, dtype=torch.int64, device="cuda")
            twin_kernel[(grid,)](o_, s_, N_FMA, A, B, num_warps=1); torch.cuda.synchronize()
        sid = proton.start(name, data="trace", backend="instrumentation", mode=proton.mode.Default())
        R.sink.write(json.dumps({"type": "cond_begin", "cond": cond, "smi": smi(), "t_wall": time.time()}) + "\n")
        if cond == "idle_burst":
            for r in range(reps):
                time.sleep(2.0)
                R.launch(work_kernel, cond, r, grid, N_FMA, {"smi_after": smi()})
        elif cond == "self_sustained":
            # 3 s of back-to-back twin launches (not traced), then the traced launch with no gap in between
            for r in range(reps):
                # v2: pause the session while the scope-less twin runs. Launching a scope-less kernel after a scoped one
                # inside an active session crashes Proton 3.9.0 with SIGFPE (see sigfpe/ and BUG_SIGFPE.md).
                proton.deactivate(sid)
                t = time.time()
                with torch.cuda.stream(R.meas_stream):
                    o = torch.empty(grid * 32, device="cuda"); s_ = torch.zeros(grid * 5, dtype=torch.int64, device="cuda")
                    while time.time() - t < (3.0 if r == 0 else 0.3):
                        for _ in range(50):
                            twin_kernel[(grid,)](o, s_, N_FMA, A, B, num_warps=1)
                        R.meas_stream.synchronize()
                proton.activate(sid)
                R.launch(work_kernel, cond, r, grid, N_FMA, {"smi_after": smi()})
        elif cond == "load_burst":
            for r in range(reps):
                time.sleep(2.0)
                per = R.load_start(0.05)  # ~50 ms of matmul work queued
                time.sleep(0.010)
                R.launch(work_kernel, cond, r, grid, N_FMA, {"smi_after": smi(), "matmul_ms": per * 1e3, "load_age_s": 0.010})
                R.load_wait()
        elif cond == "load_sustained":
            per = R.load_start(3.0 + 0.06 * reps + 1.0)
            time.sleep(3.0)
            for r in range(reps):
                R.launch(work_kernel, cond, r, grid, N_FMA, {"smi_after": smi(), "matmul_ms": per * 1e3, "load_age_s": 3.0 + 0.06 * r})
                time.sleep(0.05)
            R.load_wait()
        elif cond == "multiwave":
            sms = torch.cuda.get_device_properties(0).multi_processor_count
            g = sms * 32 * 2  # 32 resident 1-warp CTAs per SM -> two waves
            for r in range(3):
                time.sleep(1.0)
                R.launch(work_kernel, cond, r, g, N_FMA_WAVE, {"smi_after": smi()})
        R.sink.write(json.dumps({"type": "cond_end", "cond": cond, "smi": smi(), "t_wall": time.time()}) + "\n")
        proton.finalize()


def part_overhead(args, R):
    pl.enable_semantic("triton")
    grid = 4
    R.launch(work_kernel, "compile_warmup", 0, grid, N_FMA)
    R.launch(twin_kernel, "compile_warmup", 0, grid, N_FMA)
    dump_code(work_kernel, args.out, "work_no_session")
    dump_code(twin_kernel, args.out, "twin")
    order = []
    for r in range(args.reps):
        order += [(work_kernel, "scoped_no_session"), (twin_kernel, "twin")] if r % 2 == 0 else [(twin_kernel, "twin"), (work_kernel, "scoped_no_session")]
    for i, (k, tag) in enumerate(order):
        time.sleep(0.2)
        R.launch(k, "overhead:" + tag, i, grid, N_FMA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["trace", "overhead"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    env(args.out, args)
    with open(os.path.join(args.out, f"{args.part}.jsonl"), "w") as sink:
        R = Runner(args.out, sink)
        (part_trace if args.part == "trace" else part_overhead)(args, R)
    print("done", args.part)


if __name__ == "__main__":
    main()
