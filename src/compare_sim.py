"""Submit paired AVI and legacy-test comparison simulations."""

import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import submitit

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from avi._config import (ALPHAS, LOGDIR, M, N_GRID, N_JOBS, THETAS,
                         rho_B, split_into_chunks)
from avi.martingale import anytime_stopping_time
from helpers.sample import stopping_time


# The oracle objective is undefined at theta=0. Keep the null out of the
# oracle calculation; the legacy beta is separately prespecified by the user.
COMPARISON_THETAS = tuple(theta for theta in THETAS if theta > 0)
LAMBDAS = (0.50,)
OUTDIR = ROOT / "comparison_results"
BETAS = (0.80, 0.90, 0.95, 0.99)


def oracle_beta(theta, N, alpha, lam):
    """Return z*, beta*=Phi(z*), and the minimized utility bound."""
    if theta <= 0:
        raise ValueError("oracle beta requires theta > 0")

    z_lower = scipy.stats.norm.ppf(alpha)
    z_alpha = scipy.stats.norm.ppf(1 - alpha)

    def objective(z):
        return (-lam
                + lam * (z_alpha + z) / (theta * np.sqrt(N))
                + (1 - lam) * scipy.stats.norm.sf(z))

    result = scipy.optimize.minimize_scalar(
        objective,
        bounds=(z_lower, max(5.0, z_lower + 1.0)),
        method="bounded",
        options={"xatol": 1e-12, "maxiter": 10_000},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, scipy.stats.norm.cdf(result.x), result.fun


def legacy_result(sample, alpha, beta, rng):
    """Run the original beta-boundary method on one sample path."""
    value, stop = stopping_time(sample, alpha, beta)
    if stop < sample.size:
        reject = int(rng.uniform() < value)
    else:
        reject = int(value > scipy.stats.norm.ppf(1 - alpha))
    return value, stop, reject


def run_task_chunk(chunk_id, tasks):
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for task in tasks:
        print(task, flush=True)
        try:
            rng = np.random.default_rng(task["seed"])
            sample = rng.normal(task["theta"], 1.0, task["N"])
            z_star, beta_oracle, utility_bound = oracle_beta(
                task["theta"], task["N"], task["alpha"], task["lambda"]
            )
            beta = task["beta"]
            rho = rho_B(task["N"], task["alpha"])

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                avi_value, avi_stop, avi_reject = anytime_stopping_time(
                    sample, task["alpha"], rho
                )
                legacy_value, legacy_stop, legacy_reject = legacy_result(
                    sample, task["alpha"], beta, rng
                )
                oracle_legacy_value, oracle_legacy_stop, oracle_legacy_reject = legacy_result(
                    sample, task["alpha"], beta_oracle, rng
                )

            N = task["N"]
            rows.append({
                **task,
                "rho": rho,
                "z_oracle": z_star,
                "beta_oracle": beta_oracle,
                "beta": beta,
                "utility_bound": utility_bound,
                "avi_value": avi_value,
                "avi_reject": int(avi_reject),
                "avi_stopping_time": avi_stop,
                "avi_stopping_fraction": avi_stop / N,
                "avi_stopped_early": int(avi_stop < N),
                "legacy_value": legacy_value,
                "legacy_reject": int(legacy_reject),
                "legacy_stopping_time": legacy_stop,
                "legacy_stopping_fraction": legacy_stop / N,
                "legacy_stopped_early": int(legacy_stop < N),
                "oracle_legacy_value": oracle_legacy_value,
                "oracle_legacy_reject": int(oracle_legacy_reject),
                "oracle_legacy_stopping_time": oracle_legacy_stop,
                "oracle_legacy_stopping_fraction": oracle_legacy_stop / N,
                "oracle_legacy_stopped_early": int(oracle_legacy_stop < N),
                "error": None,
            })
        except Exception as exc:
            rows.append({
                **task,
                "rho": None,
                "z_oracle": None,
                "beta_oracle": None,
                "utility_bound": None,
                "avi_value": None,
                "avi_reject": None,
                "avi_stopping_time": None,
                "avi_stopping_fraction": None,
                "avi_stopped_early": None,
                "legacy_value": None,
                "legacy_reject": None,
                "legacy_stopping_time": None,
                "legacy_stopping_fraction": None,
                "legacy_stopped_early": None,
                "oracle_legacy_value": None,
                "oracle_legacy_reject": None,
                "oracle_legacy_stopping_time": None,
                "oracle_legacy_stopping_fraction": None,
                "oracle_legacy_stopped_early": None,
                "error": repr(exc),
            })

    path = OUTDIR / f"results_chunk_{chunk_id:04d}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def main(betas=BETAS):
    betas = tuple(float(beta) for beta in betas)
    if not betas or any(not 0 < beta < 1 for beta in betas):
        raise ValueError("every beta must lie in (0, 1)")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    task_id = 0

    for theta in COMPARISON_THETAS:
        for N in N_GRID:
            for alpha in ALPHAS:
                for lam in LAMBDAS:
                    # One task per configured beta, plus one oracle-beta task.
                    for beta in (*betas, None):
                        for rep in range(M):
                            tasks.append({
                                "theta": theta,
                                "N": N,
                                "alpha": alpha,
                                "lambda": lam,
                                "beta": beta,
                                "rep": rep,
                                "seed": 12345 + task_id,
                            })
                            task_id += 1

    random.seed(123)
    random.shuffle(tasks)
    chunks = split_into_chunks(tasks, N_JOBS)

    print(f"Total simulations: {len(tasks)}")
    print(f"Total jobs: {len(chunks)}")
    print(f"Tasks per job: about {len(tasks) / len(chunks):.1f}")

    executor = submitit.AutoExecutor(folder=str(LOGDIR))
    executor.update_parameters(
        slurm_job_name="compare",
        slurm_partition="standard",
        slurm_account="stats_dept1",
        slurm_time=360,
        slurm_mem="16G",
        cpus_per_task=1,
        tasks_per_node=1,
        slurm_setup=[
            f"export PYTHONPATH={SRC}:$PYTHONPATH",
            f"cd {ROOT}",
        ],
    )

    with executor.batch():
        jobs = [executor.submit(run_task_chunk, i, chunk)
                for i, chunk in enumerate(chunks)]
    print(f"Submitted {len(jobs)} comparison jobs.")


if __name__ == "__main__":
    main()
