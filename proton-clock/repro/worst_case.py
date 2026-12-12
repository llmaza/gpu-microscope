# SPDX-License-Identifier: Apache-2.0
"""Median vs worst-case agreement per condition from a confirm_v3-style summary.json (events block).
Usage: python3 worst_case.py summary.json   (standard library; deterministic)"""
import json, statistics as st, sys
S = json.load(open(sys.argv[1]))
out = {}
for c, ev in S["events"].items():
    cyc = [e["proton_cycles"] / e["stamp_cycles"] - 1 for e in ev]
    rf = [e["ratio_dur_over_phys"] / e["f_ghz"] - 1 for e in ev]
    span = [e["args_postfinal_minus_init_ns"] - e["stamp_ns"] for e in ev]
    q = lambda a, x: sorted(a)[int(x * (len(a) - 1))]
    out[c] = {"n": len(ev),
              "proton_over_stamp_cycles_minus1_pct": {"median": round(st.median(cyc) * 100, 4), "min": round(min(cyc) * 100, 4), "max": round(max(cyc) * 100, 4)},
              "ratio_over_f_minus1_pct": {"median": round(st.median(rf) * 100, 4), "max_abs": round(max(abs(x) for x in rf) * 100, 4)},
              "args_span_minus_stamp_ns": {"median": st.median(span), "min": min(span), "p99": q(span, .99), "max": max(span)}}
print(json.dumps(out, indent=1, sort_keys=True))
