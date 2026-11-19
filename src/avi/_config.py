"""Shared simulation configuration for the anytime-valid experiments."""

from pathlib import Path
from math import log

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
AVI = SRC / "avi"
LOGDIR = ROOT / "run_logs" / "avi"

M = 500
THETAS = (0.0, 0.01, 0.05, 0.10, 0.50, 1.0)
N_GRID = (1_000, 5_000, 10_000, 50_000)
ALPHAS = (0.05)
# The boundary-minimizing choice from Proposition ``avt-rho-interval`` is
# rho_B(N, alpha) = N / (x_alpha - 1), where
# x_alpha = -W_{-1}(-alpha**2 / e).  Solve the equivalent monotone equation
# x - log(x) = 1 - 2 log(alpha) to avoid requiring a Lambert-W dependency.
def rho_B(N, alpha):
    if N <= 0 or not 0 < alpha < 1:
        raise ValueError("require N > 0 and alpha in (0, 1)")
    target = 1.0 - 2.0 * log(alpha)
    lo, hi = 1.0, max(2.0, target + 2.0)
    for _ in range(80):
        x = (lo + hi) / 2.0
        if x - log(x) < target:
            lo = x
        else:
            hi = x
    return N / (((lo + hi) / 2.0) - 1.0)

N_JOBS = 500


def split_into_chunks(tasks, n_chunks):
    n_chunks = min(n_chunks, max(1, len(tasks)))
    chunks = [[] for _ in range(n_chunks)]
    for idx, task in enumerate(tasks):
        chunks[idx % n_chunks].append(task)
    return chunks
