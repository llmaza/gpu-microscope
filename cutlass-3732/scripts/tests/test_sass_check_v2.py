# SPDX-License-Identifier: Apache-2.0
"""Tests for sass_check_v2.py: the measured SASS passes; mutated SASS fails for the right reason.
Usage: python3 tests/test_sass_check_v2.py <mma_bench.sass>   (standard library; writes temp files only)"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
CHECK = os.path.join(HERE, "..", "sass_check_v2.py")
SASS = open(sys.argv[1]).read()


def run(text):
    with tempfile.NamedTemporaryFile("w", suffix=".sass", delete=False) as f:
        f.write(text)
    r = subprocess.run([sys.executable, CHECK, f.name], capture_output=True, text=True)
    os.unlink(f.name)
    return r.returncode, json.loads(r.stdout)


def errors(d):
    return [e for v in d["kernels"].values() for e in v["errors"]]


rc, d = run(SASS)
assert rc == 0 and d["n_fail"] == 0 and d["n_kernels"] == 45, d["n_fail"]
print("PASS measured SASS: 45/45 kernels")
MUT = {
    "broken accumulator chain": ("QMMA.16832.F32.E4M3.E4M3 R8, R36, R40, R8", "QMMA.16832.F32.E4M3.E4M3 R8, R36, R40, R4", "accumulate in place"),
    "global load in loop": ("QMMA.16832.F32.E4M3.E4M3 R12, R36, R40, R12", "LDG.E R40, desc[UR4][R2.64]", "memory access"),
    "shared chains": ("QMMA.16832.F32.E4M3.E4M3 R12, R36, R40, R12", "QMMA.16832.F32.E4M3.E4M3 R8, R36, R40, R8", "overlap"),
    "wrong opcode": ("QMMA.16832.F32.E4M3.E4M3 R16, R36, R40, R16", "QMMA.16832.F16.E4M3.E4M3 R16, R36, R40, R16", "unexpected MMA opcode"),
    "wrong MX scale": ("MOV R29, 0x7f7f7f7f", "MOV R29, 0x80808080", "0x7f7f7f7f"),
}
for name, (old, new, want) in MUT.items():
    assert old in SASS, name
    rc, d = run(SASS.replace(old, new, 1))
    assert rc == 1 and any(want in e for e in errors(d)), (name, errors(d))
    print("PASS mutation detected:", name)
