# SPDX-License-Identifier: Apache-2.0
"""v2 (correction v1, 2026-12-12): fixed-frequency minimax uses the arithmetic midpoint (see conversion_math.py).
Everything else is byte-identical to the registered v1 (analyze_repro.py, sha256 77353ac6...).
Deterministic analysis of the Proton reproducer (pre-registered in PREREGISTRATION.md).

Usage: python3 analyze_repro.py <run_dir> <out_prefix>
Reads <run_dir>/trace.jsonl, <run_dir>/overhead.jsonl and <run_dir>/proton_<cond>.chrome_trace (unmodified Proton output).
Writes <out_prefix>.json and <out_prefix>.md. Standard library only.
"""
from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conversion_math import harmonic_midpoint, max_rel_error, minimax_frequency  # noqa: E402
import hashlib
import json
import os
import re
import statistics as st
import sys

CONDS = ["idle_burst", "self_sustained", "load_burst", "load_sustained", "multiwave"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def q(v, p):
    v = sorted(v)
    return v[int(round(p * (len(v) - 1)))]


def r(x, n=4):
    return None if x is None else round(x, n)


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def cluster_launches(events, gap_us=10_000.0):
    """Split one session's events into launches. Each launch spans < 1 ms; launches are >= 50 ms apart; ts is session-relative."""
    ev = sorted(events, key=lambda e: e["ts"])
    groups, cur, last_start = [], [], None
    for e in ev:
        if last_start is not None and e["ts"] - last_start > gap_us:
            groups.append(cur)
            cur = []
        cur.append(e)
        last_start = e["ts"] if last_start is None else max(last_start, e["ts"])
    if cur:
        groups.append(cur)
    return groups


def main(run, prefix):
    L = [x for x in load_jsonl(os.path.join(run, "trace.jsonl")) if x["type"] == "launch" and x["cond"] in CONDS]
    O = [x for x in load_jsonl(os.path.join(run, "overhead.jsonl")) if x["type"] == "launch" and x["cond"].startswith("overhead:")]
    out = {"sources": {f: sha(os.path.join(run, f)) for f in sorted(os.listdir(run)) if f.endswith((".jsonl", ".chrome_trace", ".json"))},
           "conditions": {}, "events": {}}
    allf, all_ratio = [], []
    for cond in CONDS:
        launches = sorted([x for x in L if x["cond"] == cond], key=lambda x: x["rep"])
        trace = json.load(open(os.path.join(run, f"proton_{cond}.chrome_trace")))
        evs = [e for e in trace["traceEvents"] if e.get("ph") == "X" and e.get("name") == "work"]
        freq = sorted({e["args"]["Frequency (MHz)"] for e in evs})
        groups = cluster_launches(evs)
        assert len(groups) == len(launches), (cond, len(groups), len(launches))
        rows = []
        for li, (g, la) in enumerate(zip(groups, launches)):
            stamps = {s["pid"]: s for s in la["stamps"]}
            ts0 = min(e["ts"] for e in g)
            g0min = min(s["g0"] for s in la["stamps"])
            for e in g:
                cta = int(re.search(r"CTA(\d+)", e["pid"]).group(1))
                core = int(re.search(r"Core(\d+)", e["pid"]).group(1))
                s = stamps[cta]
                cyc, ns = s["c1"] - s["c0"], s["g1"] - s["g0"]
                rows.append({"launch": li, "cta": cta, "core": core, "smid": s["smid"], "dur_us_trace": e["dur"], "ts_rel_us_trace": e["ts"] - ts0,
                             "proton_cycles": e["dur"] * freq[0], "stamp_cycles": cyc, "stamp_ns": ns, "f_ghz": cyc / ns,
                             "phys_us": ns / 1e3, "ratio_dur_over_phys": e["dur"] / (ns / 1e3),
                             "g0_rel_us": (s["g0"] - g0min) / 1e3,
                             "args_postfinal_minus_init_ns": e["args"]["Post Final Time (ns)"] - e["args"]["Init Time (ns)"]})
        out["events"][cond] = rows
        ratio = [x["ratio_dur_over_phys"] for x in rows]
        f = [x["f_ghz"] for x in rows]
        allf += f
        all_ratio += ratio
        c = {"n_launches": len(launches), "n_events": len(rows), "trace_frequency_mhz": freq,
             "ratio_dur_over_phys": {"median": r(st.median(ratio)), "min": r(min(ratio)), "max": r(max(ratio))},
             "f_ghz": {"median": r(st.median(f)), "min": r(min(f)), "max": r(max(f))},
             "proton_cycles_over_stamp_cycles_median": r(st.median(x["proton_cycles"] / x["stamp_cycles"] for x in rows), 6),
             "ratio_minus_f_rel_median": r(st.median(x["ratio_dur_over_phys"] / x["f_ghz"] - 1 for x in rows), 6),
             "core_equals_smid_fraction": r(sum(x["core"] == x["smid"] for x in rows) / len(rows)),
             "event_ms_median": r(st.median(x["event_ms"] for x in launches)),
             "phys_us_median": r(st.median(x["phys_us"] for x in rows)), "dur_us_trace_median": r(st.median(x["dur_us_trace"] for x in rows)),
             "args_span_minus_stamp_ns_median": r(st.median(x["args_postfinal_minus_init_ns"] - x["stamp_ns"] for x in rows)),
             "checks_pass": all(x["check"]["pass"] for x in launches),
             "smi_after": [x.get("smi_after", {}).get("clocks.sm") for x in launches]}
        if cond == "multiwave":
            ext = []
            for li, la in enumerate(launches):
                ev = [x for x in rows if x["launch"] == li]
                app = max(x["ts_rel_us_trace"] + x["dur_us_trace"] for x in ev)
                true = (max(s["g1"] for s in la["stamps"]) - min(s["g0"] for s in la["stamps"])) / 1e3
                ext.append({"apparent_extent_us": r(app), "true_extent_us": r(true), "ratio": r(app / true), "f_ghz_median": r(st.median(x["f_ghz"] for x in ev))})
            c["extent"] = ext
            # symptom: physically sequential CTAs on the same SM overlap in the trace
            seq, ovl = 0, 0
            for li in range(len(launches)):
                ev = [x for x in rows if x["launch"] == li]
                bycore = {}
                for x in ev:
                    bycore.setdefault(x["smid"], []).append(x)
                for core, xs in bycore.items():
                    xs.sort(key=lambda x: x["g0_rel_us"])
                    for a_ in xs:
                        end_a = a_["g0_rel_us"] + a_["phys_us"]
                        nxt = [b_ for b_ in xs if b_["g0_rel_us"] >= end_a]
                        if not nxt:
                            continue
                        b_ = min(nxt, key=lambda x: x["g0_rel_us"])
                        seq += 1
                        ovl += b_["ts_rel_us_trace"] < a_["ts_rel_us_trace"] + a_["dur_us_trace"]
            c["sequential_pairs_same_sm"] = seq
            c["sequential_pairs_overlapping_in_trace_fraction"] = r(ovl / seq) if seq else None
            c["ts_minus_g0_abs_us_median"] = r(st.median(abs(x["ts_rel_us_trace"] - x["g0_rel_us"]) for x in rows))
            c["ts_minus_g0_abs_us_p95"] = r(q([abs(x["ts_rel_us_trace"] - x["g0_rel_us"]) for x in rows], 0.95))
        out["conditions"][cond] = c
    # overhead: cycles inside the stamped region (clock-invariant) for the three variants
    inst = [x["stamp_cycles"] for x in out["events"]["idle_burst"]]
    sc = [s["c1"] - s["c0"] for x in O if x["cond"] == "overhead:scoped_no_session" for s in x["stamps"]]
    tw = [s["c1"] - s["c0"] for x in O if x["cond"] == "overhead:twin" for s in x["stamps"]]
    scn = [(s["g1"] - s["g0"]) for x in O if x["cond"] == "overhead:scoped_no_session" for s in x["stamps"]]
    twn = [(s["g1"] - s["g0"]) for x in O if x["cond"] == "overhead:twin" for s in x["stamps"]]
    out["overhead"] = {"cycles_median": {"instrumented_session": st.median(inst), "scoped_no_session": st.median(sc), "twin_no_scope": st.median(tw)},
                       "instrumented_over_twin_cycles": r(st.median(inst) / st.median(tw), 6), "scoped_no_session_over_twin_cycles": r(st.median(sc) / st.median(tw), 6),
                       "proton_scope_cycles_vs_stamp_cycles_median_diff": r(st.median(x["stamp_cycles"] - x["proton_cycles"] for x in out["events"]["idle_burst"]), 1),
                       "ns_median": {"scoped_no_session": st.median(scn), "twin_no_scope": st.median(twn)},
                       "event_ms_median": {"instrumented_session": out["conditions"]["idle_burst"]["event_ms_median"],
                                           "scoped_no_session": r(st.median(x["event_ms"] for x in O if x["cond"] == "overhead:scoped_no_session")),
                                           "twin_no_scope": r(st.median(x["event_ms"] for x in O if x["cond"] == "overhead:twin"))},
                       "launch_call_ms_median": {"instrumented_session": r(st.median(x["launch_call_ms"] for x in L if x["cond"] == "idle_burst")),
                                                 "scoped_no_session": r(st.median(x["launch_call_ms"] for x in O if x["cond"] == "overhead:scoped_no_session")),
                                                 "twin_no_scope": r(st.median(x["launch_call_ms"] for x in O if x["cond"] == "overhead:twin"))},
                       "checks_pass": all(x["check"]["pass"] for x in O)}
    # derived conversion errors
    fmin, fmax = min(allf), max(allf)
    fid = st.median(x["f_ghz"] for x in out["events"]["idle_burst"])
    out["derived"] = {
        "f_ghz_all_events": {"min": r(fmin), "max": r(fmax)},
        "one_ghz_duration_overstatement": {"min": r(fmin), "max": r(fmax), "formula": "dur_trace / dur_true = f_true[GHz] / 1.0"},
        "fixed_clock_at_idle_median": {"F_ghz": r(fid), "max_underestimate_pct": r((1 - fmin / fid) * 100, 2), "max_overestimate_pct": r((fmax / fid - 1) * 100, 2),
                                       "true_over_reported_max": r(fid / fmin), "formula": "dur_reported / dur_true = f_true / F"},
        "fixed_clock_minimax": {"F_ghz": r(minimax_frequency(fmin, fmax)[0]), "max_abs_error_pct": r(minimax_frequency(fmin, fmax)[1] * 100, 2),
                                "formula": "F = arithmetic midpoint (fmin+fmax)/2 minimises max |f/F - 1|; error = (fmax-fmin)/(fmax+fmin)"},
        "harmonic_midpoint_for_reference": {"F_ghz": r(harmonic_midpoint(fmin, fmax)), "max_abs_error_pct": r(max_rel_error(harmonic_midpoint(fmin, fmax), fmin, fmax) * 100, 2),
                                "formula": "v1 reported this F as the minimax; it minimises |F/f - 1| instead. Error shown is max |f/F - 1| at this F"}}
    C = out["conditions"]
    P = {}
    P["PF-01"] = all(0.995 <= C[c]["proton_cycles_over_stamp_cycles_median"] <= 1.0005 for c in CONDS)
    P["PF-02"] = all(abs(C[c]["ratio_minus_f_rel_median"]) <= 0.005 and C[c]["ratio_dur_over_phys"]["min"] >= 1.5 and C[c]["ratio_dur_over_phys"]["max"] <= 2.95 for c in CONDS)
    P["PF-03"] = 2.70 <= C["idle_burst"]["ratio_dur_over_phys"]["median"] <= 2.86
    P["PF-04"] = C["load_sustained"]["ratio_dur_over_phys"]["median"] <= 0.95 * C["idle_burst"]["ratio_dur_over_phys"]["median"]
    P["PF-05"] = all(x["ratio"] >= 1.3 for x in C["multiwave"]["extent"]) and (C["multiwave"]["sequential_pairs_overlapping_in_trace_fraction"] or 0) >= 0.95
    P["PF-06"] = C["multiwave"]["ts_minus_g0_abs_us_median"] <= 1.0
    ov = out["overhead"]
    P["PF-07"] = abs(ov["instrumented_over_twin_cycles"] - 1) < 0.01 and abs(ov["scoped_no_session_over_twin_cycles"] - 1) < 0.001
    P["PF-08"] = all(0 <= C[c]["args_span_minus_stamp_ns_median"] <= 5000 for c in CONDS)
    P["PF-09"] = all(C[c]["checks_pass"] for c in CONDS) and ov["checks_pass"]
    out["predictions"] = P
    json.dump(out, open(prefix + ".json", "w"), indent=1, sort_keys=True)
    M = ["# Proton reproducer results (generated by analyze_repro_v2.py; do not edit)", "",
         "| condition | launches / events | trace `dur` (µs) median | physical (µs) median | dur / physical: median (min–max) | in-kernel f GHz: median (min–max) | Proton cycles / stamp cycles | Core = %smid | checks |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in CONDS:
        x = C[c]
        M.append(f"| {c} | {x['n_launches']} / {x['n_events']} | {x['dur_us_trace_median']} | {x['phys_us_median']} | {x['ratio_dur_over_phys']['median']} "
                 f"({x['ratio_dur_over_phys']['min']}–{x['ratio_dur_over_phys']['max']}) | {x['f_ghz']['median']} ({x['f_ghz']['min']}–{x['f_ghz']['max']}) | "
                 f"{x['proton_cycles_over_stamp_cycles_median']} | {x['core_equals_smid_fraction']} | {x['checks_pass']} |")
    M += ["", f"Trace `Frequency (MHz)` field in every condition: {sorted({f for c in CONDS for f in C[c]['trace_frequency_mhz']})}.", "",
          "**Multi-wave launch** (2 waves of 1-warp CTAs): apparent extent max(ts+dur) vs true extent (max g1 − min g0):", ""]
    M += [f"- launch {i}: apparent {e['apparent_extent_us']} µs, true {e['true_extent_us']} µs, ratio {e['ratio']}, f {e['f_ghz_median']} GHz" for i, e in enumerate(C["multiwave"]["extent"])]
    M += [f"- physically sequential CTA pairs on the same SM: {C['multiwave']['sequential_pairs_same_sm']}; fraction that overlap in the trace: {C['multiwave']['sequential_pairs_overlapping_in_trace_fraction']}"]
    M += [f"- |ts − globaltimer start offset|: median {C['multiwave']['ts_minus_g0_abs_us_median']} µs, p95 {C['multiwave']['ts_minus_g0_abs_us_p95']} µs", "",
          "**Overhead** (cycles inside the stamped region, clock-invariant):", "", "```", json.dumps(ov, indent=1, sort_keys=True), "```", "",
          "**Derived conversion errors**", "", "```", json.dumps(out["derived"], indent=1, sort_keys=True), "```", "",
          "| Prediction | Pass |", "|---|---|"] + [f"| {k} | {v} |" for k, v in P.items()]
    open(prefix + ".md", "w").write("\n".join(M) + "\n")
    print(json.dumps(P))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
