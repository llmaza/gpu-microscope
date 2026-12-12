# SPDX-License-Identifier: Apache-2.0
"""Structural SASS check for mma_bench timed loops (v2; v1 = sass_check.py only listed opcodes and spills).
Input: `cuobjdump -sass build/mma_bench`. For every k_loop<OP, CH> kernel it verifies:
  1. timed region: exactly two `CS2R/CS2UR .., SR_CLOCKLO` reads; region = instructions strictly between them;
  2. exactly one loop: one backward BRA inside the region; loop body = [branch target, branch];
  3. per iteration: exactly CH MMA instructions, all with the opcode expected for OP;
  4. dependencies: every MMA accumulates in place (dest == C operand); the CH accumulators are disjoint
     register ranges (independent chains); A/B (and MX scale) operands are identical across the CH MMAs and are
     not written by any instruction in the loop body;
  5. allowed instructions: loop body only MMA/(U)IADD3/ISETP/NOP/BRA, plus (MX only, reported) a MOV of the
     scale immediate; timed region outside the body only CS2R/CS2UR/LDC(U)/(U)ISETP/PLOP3/BRA/(U)IADD3/MOV/NOP/BAR; no memory access (LD*/ST*/ATOM/RED, except constant-bank LDC);
  6. loop counter: exactly one (U)IADD3 adding 0x1 and one ISETP in the body;
  7. MX form only: every write to the scale register sets 0x7f7f7f7f (UE8M0 exponent 127 = 1.0 in every byte).
For every k_once<OP> kernel: exactly one MMA with the expected opcode. Exit 1 on any failure. Standard library.
Usage: python3 sass_check_v2.py mma_bench.sass"""
import json, re, sys

EXPECT = {  # OP tag in the mangled name -> (SASS opcode, accumulator width in registers)
    "S8S32": ("IMMA.16832.S8.S8", 4), "MxE4M3F32": ("QMMA.SF.16832.F32.E4M3.E4M3.E8", 4),
    "KindE4M3F16": ("QMMA.16832.F16.E4M3.E4M3", 2), "KindE4M3F32": ("QMMA.16832.F32.E4M3.E4M3", 4),
    "E4M3F16": ("QMMA.16832.F16.E4M3.E4M3", 2), "E4M3F32": ("QMMA.16832.F32.E4M3.E4M3", 4),
    "BF16F32": ("HMMA.16816.F32.BF16", 4), "F16F16": ("HMMA.16816.F16", 2), "F16F32": ("HMMA.16816.F32", 4)}
MMA_ROOTS = ("HMMA", "QMMA", "IMMA")
BODY_OK = {"IADD3", "UIADD3", "ISETP", "NOP", "BRA"}  # + MOV of the MX scale immediate (reported)
REGION_OK = {"CS2R", "CS2UR", "LDC", "LDCU", "ISETP", "UISETP", "PLOP3", "BRA", "IADD3", "UIADD3", "MOV", "NOP", "BAR"}
INS = re.compile(r"/\*([0-9a-f]{4})\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]+)\s*([^;&?]*)")


def reg(op):  # "R36.ROW" -> 36 ; non-register -> None
    m = re.match(r"R(\d+)", op.strip())
    return int(m.group(1)) if m else None


def parse(path):
    kernels, cur = {}, None
    for line in open(path):
        m = re.search(r"Function : (\S+)", line)
        if m:
            cur = m.group(1); kernels[cur] = []; continue
        m = INS.search(line)
        if cur and m:
            ops = [o.strip() for o in m.group(4).split(",")] if m.group(4).strip() else []
            kernels[cur].append({"pc": int(m.group(1), 16), "pred": (m.group(2) or "").strip(), "op": m.group(3), "args": ops})
    return kernels


def check_loop(ins, tag, ch):
    errs, exp_op, width = [], *EXPECT[tag]
    clk = [i for i, x in enumerate(ins) if x["op"] in ("CS2R", "CS2UR") and any("SR_CLOCKLO" in a for a in x["args"])]
    if len(clk) != 2:
        return [f"expected 2 SR_CLOCKLO reads, found {len(clk)}"], {}
    region = ins[clk[0] + 1:clk[1]]
    back = [x for x in region if x["op"] == "BRA" and x["args"] and int(x["args"][0], 16) < x["pc"]]
    if len(back) != 1:
        return [f"expected 1 backward branch in timed region, found {len(back)}"], {}
    tgt, end = int(back[0]["args"][0], 16), back[0]["pc"]
    body = [x for x in region if tgt <= x["pc"] <= end]
    outside = [x for x in region if not (tgt <= x["pc"] <= end)]
    mma = [x for x in body if x["op"].split(".")[0] in MMA_ROOTS]
    if len(mma) != ch:
        errs.append(f"{len(mma)} MMA per iteration, expected {ch}")
    if any(x["op"] != exp_op for x in mma):
        errs.append(f"unexpected MMA opcode(s) {sorted({x['op'] for x in mma})}, expected {exp_op}")
    scale_regs = {reg(x["args"][4]) for x in mma if len(x["args"]) > 5}
    scale_mov = [x for x in body if x["op"] == "MOV" and reg(x["args"][0]) in scale_regs and x["args"][1].startswith("0x")]
    bad_body = sorted({x["op"] for x in body if x["op"].split(".")[0] not in BODY_OK | set(MMA_ROOTS) and x not in scale_mov})
    bad_out = sorted({x["op"] for x in outside if x["op"].split(".")[0] not in REGION_OK})
    mem = sorted({x["op"] for x in region if re.match(r"(LD|ST|ATOM|RED)", x["op"]) and not x["op"].startswith("LDC")})
    if bad_body: errs.append(f"disallowed in loop body: {bad_body}")
    if bad_out: errs.append(f"disallowed in timed region: {bad_out}")
    if mem: errs.append(f"memory access in timed region: {mem}")
    accs, srcs = [], set()
    for x in mma:
        a = x["args"]
        if reg(a[0]) is None or reg(a[0]) != reg(a[3]):
            errs.append(f"MMA at {x['pc']:#x} does not accumulate in place: {a}")
        accs.append(reg(a[0]))
        srcs.add(tuple([a[1].split(".")[0], a[2].split(".")[0]] + [s for s in a[4:]]))
    accs.sort()
    if any(b - a < width for a, b in zip(accs, accs[1:])):
        errs.append(f"accumulator ranges overlap: {accs} (width {width})")
    if len(srcs) != 1:
        errs.append(f"A/B/scale operands differ across chains: {sorted(srcs)}")
    read_only = set()   # A = 4 registers, B = 2 registers (m16n8k16 / m16n8k32 fragments); MX scales checked separately
    for s_ in srcs:
        for o, w in zip(s_[:2], (4, 2)):
            r = reg(o)
            if r is not None:
                read_only.update(range(r, r + w))
    written = {reg(x["args"][0]) for x in body if x["args"] and x["op"].split(".")[0] not in MMA_ROOTS + ("BRA", "NOP", "ISETP")}
    if written & read_only:
        errs.append(f"loop body writes A/B operand registers {sorted(written & read_only)}")
    inc = [x for x in body if x["op"] in ("IADD3", "UIADD3") and "0x1" in x["args"]]
    if len(inc) != 1 or len([x for x in body if x["op"].startswith("ISETP")]) != 1:
        errs.append("loop counter pattern (one IADD3 +0x1, one ISETP) not found")
    if tag == "MxE4M3F32":
        upto = ins[:ins.index(body[-1]) + 1]
        setv = [x for x in upto if x["op"] == "MOV" and reg(x["args"][0]) in scale_regs]
        if not setv or any(x["args"][1] != "0x7f7f7f7f" for x in setv):
            errs.append(f"MX scale register not (only) set to 0x7f7f7f7f: {[x['args'] for x in setv]}")
    stats = {"mma_per_iter": len(mma), "mx_scale_mov_in_loop_body": len(scale_mov),
             "clock_read": [ins[i]["op"] for i in clk], "other_per_iter": {o: sum(1 for x in body if x["op"] == o) for o in sorted({x["op"] for x in body if x not in mma})},
             "timed_region_outside_loop": len(outside), "accumulators": accs}
    return errs, stats


def main(path):
    K, res, fails = parse(path), {}, 0
    for name, ins in K.items():
        m = re.search(r"k_(loop|once)INS_\d+(\w+?)E(?:Li(\d+)E)?EEv", name)
        if not m:
            res[name] = {"errors": ["unrecognised kernel name"]}; fails += 1; continue
        kind, tag, ch = m.group(1), m.group(2), int(m.group(3) or 1)
        if kind == "loop":
            errs, stats = check_loop(ins, tag, ch)
        else:
            mm = [x for x in ins if x["op"].split(".")[0] in MMA_ROOTS]
            errs = [] if len(mm) == 1 and mm[0]["op"] == EXPECT[tag][0] else [f"k_once: {[x['op'] for x in mm]}"]
            stats = {"mma": len(mm)}
        res[f"{kind}<{tag},{ch}>" if kind == "loop" else f"once<{tag}>"] = {"pass": not errs, "errors": errs, **stats}
        fails += bool(errs)
    print(json.dumps({"n_kernels": len(K), "n_fail": fails, "kernels": dict(sorted(res.items()))}, indent=1))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
