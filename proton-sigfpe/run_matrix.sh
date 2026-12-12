#!/bin/bash
# Run the SIGFPE reproducer cases and the regression test against a Triton source-tree build.
#
# Usage: TRITON_SRC=/path/to/triton [PYTHON=python3] [OUT_DIR=./results] run_matrix.sh <label> [pytest -k expr]
#   TRITON_SRC  Triton checkout built with `pip install -e .` (required)
#   PYTHON      interpreter that has torch and the build's dependencies (default: python3)
#   OUT_DIR     parent directory for results; this run writes to $OUT_DIR/<label> (default: ./results)
# Other environment variables (TRITON_HOME, CUDA_VISIBLE_DEVICES, ...) are passed through unchanged.
set -u
L=${1:?usage: run_matrix.sh <label> [pytest -k expr]}
K=${2:-scoped_then_unscoped}
T=${TRITON_SRC:?set TRITON_SRC to the Triton checkout}
PY=${PYTHON:-python3}
HERE=$(cd "$(dirname "$0")" && pwd)
O=$(mkdir -p "${OUT_DIR:-./results}/$L" && cd "${OUT_DIR:-./results}/$L" && pwd)
cd "$O"
# The source tree must win over any installed Triton wheel.
export PYTHONPATH="$T/python" TRITON_DEFAULT_FP_FUSION=1
{
  echo "label=$L utc=$(date -u +%FT%TZ)"
  echo "triton_commit=$(git -C "$T" rev-parse HEAD) branch=$(git -C "$T" rev-parse --abbrev-ref HEAD)"
  git -C "$T" status --short --untracked-files=no | sed 's/^/  modified: /'
  echo "libproton_sha256=$(sha256sum "$T/python/triton/_C/libproton.so" | cut -c1-64)"
  echo "gpu_other_procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  "$PY" -c "import sys,triton,torch;print('python',sys.version.split()[0],'triton',triton.__version__,triton.__file__.rsplit('/python/',1)[0]=='$T','torch',torch.__version__)"
} > env.txt 2>&1
for c in crash scoped unscoped reversed crash; do
  timeout 600 "$PY" -X faulthandler "$HERE/repro_sigfpe.py" "$c" > "repro_$c.out" 2>&1
  echo "repro case=$c exit=$?"
done | sed 's/^/ /' > repro_matrix.log
(cd "$T" && timeout 1800 "$PY" -m pytest third_party/proton/test/test_instrumentation.py -k "$K" -p no:cacheprovider -v -rA \
   > "$O/pytest.out" 2>&1; echo "pytest exit=$?" >> "$O/pytest.out")
cat env.txt repro_matrix.log; grep -E "PASSED|FAILED|ERROR|passed|failed|exit=|Fatal" pytest.out | tail -12
