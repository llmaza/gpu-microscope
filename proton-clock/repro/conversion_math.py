# SPDX-License-Identifier: Apache-2.0
"""Fixed-frequency conversion error for Proton cycle-valued durations (correction v1, 2026-12-12).

A duration converted with a fixed frequency F (GHz) from a cycle count measured at true SM clock f reports
    dur_reported / dur_true = f / F
so the relative error of the reported duration is e(F, f) = f/F - 1.

Minimax over f in [fmin, fmax]:  min_F max_f |f/F - 1|.
|f/F - 1| is maximised at an endpoint; equating 1 - fmin/F = fmax/F - 1 gives the ARITHMETIC midpoint
    F* = (fmin + fmax) / 2,   max error = (fmax - fmin) / (fmax + fmin).
(The harmonic midpoint 2*fmin*fmax/(fmin+fmax) is the minimiser of the reciprocal error |F/f - 1|; using it for
the reported-duration error gives a larger maximum error (fmax - fmin) / (2*fmin).)
Standard library only."""


def max_rel_error(F: float, fmin: float, fmax: float) -> float:
    """max over f in [fmin, fmax] of |f/F - 1| (attained at an endpoint)."""
    return max(abs(fmin / F - 1), abs(fmax / F - 1))


def minimax_frequency(fmin: float, fmax: float) -> tuple[float, float]:
    """(F*, max error) for min_F max_f |f/F - 1|."""
    if not (0 < fmin <= fmax):
        raise ValueError("need 0 < fmin <= fmax")
    F = (fmin + fmax) / 2
    return F, (fmax - fmin) / (fmax + fmin)


def harmonic_midpoint(fmin: float, fmax: float) -> float:
    """Minimiser of the reciprocal objective max_f |F/f - 1|; NOT the minimax F for the reported-duration error."""
    return 2 * fmin * fmax / (fmin + fmax)
