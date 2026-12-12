# SPDX-License-Identifier: Apache-2.0
"""Unrounded repeat-measurement statistics for the CUTLASS #3732 runs (analyze.py rounds to 4 decimals).
Per PTX form: the 15 peak measurements (16 warps x 8 chains; 3 runs x 5 reps) -> min, max, mean, sample SD, relative
range; the 15 latency measurements -> min, max; in-kernel clock per condition. Per run: NVML power/SM clock over
telemetry samples drawing > 100 W (i.e. while the GPU is under load). Deterministic; standard library.
Usage: python3 uncertainty.py <run dir containing mma_*.jsonl>"""
import glob, json, os, statistics as st, sys
d = sys.argv[1]
out = {"ops": {}, "runs": {}}
ops = {}
for f in sorted(glob.glob(os.path.join(d, "mma_*.jsonl"))):
    recs = [json.loads(l) for l in open(f)]
    cond = next(r for r in recs if r["type"] == "phase")["condition"]
    hot = [r for r in recs if r["type"] == "tel" and r.get("ok") and r["power_mw"] > 100000]
    out["runs"][os.path.basename(f)] = {"condition": cond, "n_tel_over_100W": len(hot),
        "power_w_range": [round(min(r["power_mw"] for r in hot) / 1000, 1), round(max(r["power_mw"] for r in hot) / 1000, 1)] if hot else None,
        "nvml_sm_mhz_median_over_100W": st.median(r["sm_mhz"] for r in hot) if hot else None,
        "clock_event_reasons_seen": sorted({hex(r["reasons"]) for r in hot})}
    for r in recs:
        o = ops.setdefault(r.get("op"), {"peak": [], "lat": [], "clk": {}})
        if r["type"] == "throughput" and r["warps_per_block"] == 16 and r["chains"] == 8:
            o["peak"].append(r["mma_per_clk_per_sm"]); o["clk"].setdefault(cond, []).append(r["inkernel_clock_mhz"])
        elif r["type"] == "latency":
            o["lat"].append(r["cycles_per_mma_per_chain"])
ops.pop(None, None)
for op, o in ops.items():
    p = o["peak"]
    out["ops"][op] = {"n_peak": len(p), "peak_min": round(min(p), 7), "peak_max": round(max(p), 7),
                      "peak_mean": round(st.mean(p), 7), "peak_sd": round(st.stdev(p), 8),
                      "peak_rel_range_pct": round((max(p) - min(p)) / st.mean(p) * 100, 4),
                      "latency_min": round(min(o["lat"]), 4), "latency_max": round(max(o["lat"]), 4), "n_latency": len(o["lat"]),
                      "inkernel_mhz_by_condition": {c: [round(min(v)), round(st.median(v)), round(max(v))] for c, v in sorted(o["clk"].items())}}
print(json.dumps(out, indent=1, sort_keys=True))
