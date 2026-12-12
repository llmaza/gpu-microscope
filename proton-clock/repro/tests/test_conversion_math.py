# SPDX-License-Identifier: Apache-2.0
"""Regression test for correction v1 of the fixed-frequency minimax (run: python3 -m pytest repro/tests, or
python3 repro/tests/test_conversion_math.py). Standard library only."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from conversion_math import harmonic_midpoint, max_rel_error, minimax_frequency  # noqa: E402

FMIN, FMAX = 1.7253823269079465, 2.857875146924383   # confirm_v3, all 15,904 events (unrounded)


def _grid_opt(fmin, fmax, n=200000):
    return min((max_rel_error(fmin + (fmax - fmin) * i / n, fmin, fmax), fmin + (fmax - fmin) * i / n) for i in range(n + 1))


def test_confirm_v3_values():
    F, e = minimax_frequency(FMIN, FMAX)
    assert abs(F - 2.29163) < 1e-5 and abs(e * 100 - 24.709) < 1e-3
    assert abs(max_rel_error(harmonic_midpoint(FMIN, FMAX), FMIN, FMAX) * 100 - 32.819) < 1e-3


def test_matches_brute_force():
    for fmin, fmax in [(FMIN, FMAX), (1.0, 3.0), (2.0, 2.0001), (0.5, 4.0)]:
        F, e = minimax_frequency(fmin, fmax)
        ge, gF = _grid_opt(fmin, fmax)
        assert e <= ge + 1e-12 and abs(F - gF) <= (fmax - fmin) / 200000 + 1e-12


def test_harmonic_is_not_minimax_for_duration_error():
    for fmin, fmax in [(FMIN, FMAX), (1.0, 3.0)]:
        assert max_rel_error(harmonic_midpoint(fmin, fmax), fmin, fmax) > minimax_frequency(fmin, fmax)[1]


def test_endpoints_balanced_and_degenerate():
    F, e = minimax_frequency(FMIN, FMAX)
    assert abs((1 - FMIN / F) - (FMAX / F - 1)) < 1e-12
    assert minimax_frequency(2.0, 2.0) == (2.0, 0.0)
    for bad in [(0, 1), (2, 1), (-1, 1)]:
        try:
            minimax_frequency(*bad); raise AssertionError("accepted invalid range")
        except ValueError:
            pass


if __name__ == "__main__":
    for t in [test_confirm_v3_values, test_matches_brute_force, test_harmonic_is_not_minimax_for_duration_error, test_endpoints_balanced_and_degenerate]:
        t(); print("PASS", t.__name__)
