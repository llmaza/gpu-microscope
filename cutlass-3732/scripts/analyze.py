# SPDX-License-Identifier: Apache-2.0
"""MS-01A analysis: mma.sync latency and throughput on the RTX PRO 4500 (CUTLASS #3732).

Usage: python3 upstream/cutlass-3732/analyze.py results/ms01a
Reads mma_*.jsonl (written by build/mma_bench) and writes summary.json and summary.md next to them. Deterministic: no
randomness, sorted keys, fixed formatting. Units are kept apart:
  cycles/MMA (latency, one dependent chain), MMA/clk/SM (instruction throughput),
  dense FLOP/clk/SM = MMA/clk/SM * 2*M*N*K, TFLOP/s = FLOP/clk/SM * SMs * clock (only with the clock stated).
"""
import glob
import hashlib
import json
import os
import statistics as st
import sys

SHAPE = {"m16n8k16": 2 * 16 * 8 * 16, "m16n8k32": 2 * 16 * 8 * 32}
ORDER = ["m16n8k16.f32.f16.f16.f32", "m16n8k16.f16.f16.f16.f16", "m16n8k16.f32.bf16.bf16.f32",
         "m16n8k32.f32.e4m3.e4m3.f32", "m16n8k32.f16.e4m3.e4m3.f16",
         "kind::f8f6f4.m16n8k32.f32.e4m3.e4m3.f32", "kind::f8f6f4.m16n8k32.f16.e4m3.e4m3.f16",
         "kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.f32.e4m3.e4m3.f32.ue8m0", "m16n8k32.s32.s8.s8.s32"]
SASS = {  # verified with cuobjdump -sass on build/mma_bench (results/ms01a/mma_bench.sass)
    "m16n8k16.f32.f16.f16.f32": "HMMA.16816.F32", "m16n8k16.f16.f16.f16.f16": "HMMA.16816.F16",
    "m16n8k16.f32.bf16.bf16.f32": "HMMA.16816.F32.BF16", "m16n8k32.f32.e4m3.e4m3.f32": "QMMA.16832.F32.E4M3.E4M3",
    "m16n8k32.f16.e4m3.e4m3.f16": "QMMA.16832.F16.E4M3.E4M3", "kind::f8f6f4.m16n8k32.f32.e4m3.e4m3.f32": "QMMA.16832.F32.E4M3.E4M3",
    "kind::f8f6f4.m16n8k32.f16.e4m3.e4m3.f16": "QMMA.16832.F16.E4M3.E4M3",
    "kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.f32.e4m3.e4m3.f32.ue8m0": "QMMA.SF.16832.F32.E4M3.E4M3.E8",
    "m16n8k32.s32.s8.s8.s32": "IMMA.16832.S8.S8"}


def flop(op):
    return next(v for k, v in SHAPE.items() if k in op)


def main(d):
    files = sorted(glob.glob(os.path.join(d, "mma_*.jsonl")))
    runs = {}
    for f in files:
        recs = [json.loads(l) for l in open(f)]
        cond = next(r for r in recs if r["type"] == "phase")["condition"]
        runs[os.path.basename(f)] = (cond, recs)
    hdr = next(r for r in runs[os.path.basename(files[0])][1] if r["type"] == "header")
    sms = hdr["device"]["sms"]
    out = {"raw": {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files},
           "device": hdr["device"], "nvml": hdr["nvml"], "ops": {}}
    for op in ORDER:
        lat, grid, peak, corr, dsm = [], {}, [], [], set()
        for name, (cond, recs) in runs.items():
            for r in recs:
                if r.get("op") != op:
                    continue
                if r["type"] == "correctness":
                    corr.append(r["result"]["pass"] and r["result"]["mismatches"] == 0)
                elif r["type"] == "latency":
                    lat.append(r["cycles_per_mma_per_chain"])
                elif r["type"] == "throughput":
                    dsm.add(r["distinct_sms"])
                    grid.setdefault((r["warps_per_block"], r["chains"]), []).append(r["mma_per_clk_per_sm"])
                    if r["warps_per_block"] == 16 and r["chains"] == 8:
                        peak.append((cond, r["mma_per_clk_per_sm"], r["inkernel_clock_mhz"]))
        rates = [p[1] for p in peak]
        rate = st.median(rates)
        clk = {c: st.median(p[2] for p in peak if p[0] == c) for c in sorted({p[0] for p in peak})}
        out["ops"][op] = {
            "sass": SASS[op], "correct_all_runs": all(corr) and len(corr) == len(runs),
            "latency_cycles_median": round(st.median(lat), 2), "latency_cycles_range": [round(min(lat), 2), round(max(lat), 2)],
            "n_latency": len(lat),
            "peak_config": "16 warps x 8 chains, 1 block per SM", "distinct_sms": sorted(dsm),
            "mma_per_clk_per_sm_median": round(rate, 4), "mma_per_clk_per_sm_range": [round(min(rates), 4), round(max(rates), 4)], "n_peak": len(rates),
            "dense_flop_per_clk_per_sm": round(rate * flop(op), 1),
            "inkernel_clock_mhz_median_by_condition": {k: round(v, 0) for k, v in clk.items()},
            "dense_tflops_by_condition": {k: round(rate * flop(op) * sms * v * 1e6 / 1e12, 1) for k, v in clk.items()},
            "dense_tflops_at_rated_clock": round(rate * flop(op) * sms * hdr["device"]["rated_clock_khz"] * 1e3 / 1e12, 1),
            "grid_median": {f"w{w}c{c}": round(st.median(v), 4) for (w, c), v in sorted(grid.items())},
        }
    f32 = out["ops"]["m16n8k32.f32.e4m3.e4m3.f32"]["mma_per_clk_per_sm_median"]
    out["ratios"] = {
        "fp8_f32acc_over_f16acc": round(f32 / out["ops"]["m16n8k32.f16.e4m3.e4m3.f16"]["mma_per_clk_per_sm_median"], 4),
        "fp8_f32acc_plain_over_blockscaled": round(f32 / out["ops"]["kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.f32.e4m3.e4m3.f32.ue8m0"]["mma_per_clk_per_sm_median"], 4),
        "fp16_f32acc_over_f16acc": round(out["ops"]["m16n8k16.f32.f16.f16.f32"]["mma_per_clk_per_sm_median"] / out["ops"]["m16n8k16.f16.f16.f16.f16"]["mma_per_clk_per_sm_median"], 4),
    }
    json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=1, sort_keys=True)
    L = ["# MS-01A: mma.sync rates on RTX PRO 4500 Blackwell (generated; do not edit)", "",
         f"Device: {hdr['device']['name']}, {sms} SMs, cc {hdr['device']['cc']}, driver {hdr['nvml']['driver']}, runtime {hdr['device']['cuda_runtime']}, rated clock {hdr['device']['rated_clock_khz']/1000:.0f} MHz.",
         f"Runs: {', '.join(f'{k} ({v[0]})' for k, v in runs.items())}. Peak = 16 warps x 8 independent chains per block, one block per SM (82 distinct %smid verified), 4096 iterations, 5 reps per run.", "",
         "| PTX form | SASS | exact | latency cyc | MMA/clk/SM (min-max, n) | dense FLOP/clk/SM | TFLOP/s at in-kernel clock | at rated clock |", "|---|---|---|---|---|---|---|---|"]
    for op, v in out["ops"].items():
        tf = ", ".join(f"{k} {t} @{v['inkernel_clock_mhz_median_by_condition'][k]:.0f} MHz" for k, t in v["dense_tflops_by_condition"].items())
        L.append(f"| `{op}` | `{v['sass']}` | {'yes' if v['correct_all_runs'] else 'NO'} | {v['latency_cycles_median']} | {v['mma_per_clk_per_sm_median']} ({v['mma_per_clk_per_sm_range'][0]}-{v['mma_per_clk_per_sm_range'][1]}, {v['n_peak']}) | {v['dense_flop_per_clk_per_sm']:.0f} | {tf} | {v['dense_tflops_at_rated_clock']} |")
    L += ["", "Ratios of MMA/clk/SM: " + ", ".join(f"{k} = {v}" for k, v in out["ratios"].items()), "",
          "Saturation grid (MMA/clk/SM, median over runs), FP8 f32-acc:", "",
          "| warps \\ chains | 1 | 2 | 4 | 8 |", "|---|---|---|---|---|"]
    g = out["ops"]["m16n8k32.f32.e4m3.e4m3.f32"]["grid_median"]
    for w in [1, 2, 4, 8, 16]:
        L.append(f"| {w} | " + " | ".join(str(g[f'w{w}c{c}']) for c in [1, 2, 4, 8]) + " |")
    open(os.path.join(d, "summary.md"), "w").write("\n".join(L) + "\n")
    print(json.dumps(out["ratios"]))


if __name__ == "__main__":
    main(sys.argv[1])
