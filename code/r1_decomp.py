"""Split the item-side coefficient of each inspection miss pool into a crack-size part and a residual.

For each of the 13 Have Cracks miss pools (confirmed cracks, n >= MIN_N inspections, catalogued size > 0):

* rho: the flaw-weighted moment estimate (as in ``r1_nde.py``);
* rho_size: a plain binomial logistic regression of misses on ln(size) (the analyst's POD curve) gives
  each flaw's miss probability mu_i; rho_size = Var(mu) / (mean(mu) (1 - mean(mu))), the part of the
  coefficient that the POD curve and the size distribution give;
* rho_cond: the size-conditional coefficient of the beta-binomial regression on ln(size) (``r1_nde.bb_fit``),
  only for pools with at least MIN_ITEMS_COND flaws;
* prediction rho_size + (1 - rho_size) c, with c the median rho_cond of the pools on the other samples
  (A-F), and its error against rho; RMSE, mean absolute error, largest error and the correlation of
  prediction and rho; the same errors for "always 1/7" (THERP moderate).

The script stops unless these reference values are reproduced (row totals taken from the cell matrix): RMSE 0.084,
1/7 RMSE 0.110, correlation 0.70, rho_size 0.002-0.184.

Outputs: ``decomp.csv`` (block, pool, stat, value: per-pool rows and a summary block) and ``decomp.log``.

Run (from ``spike/``):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with scipy==1.18.1 python -I r1_decomp.py --rows ../data/nde/havecracks_rowtotals_m.csv --out decomp.csv --log decomp.log'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import logging
import math
import statistics
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_nde as rn

LOG = logging.getLogger(__name__)

CODES = ("AET", "AUT", "AUA", "BET", "BEO", "BRT", "CUT", "CPT", "EEH", "EEA", "FEH", "FEA", "FUT")
MODERATE = 1.0 / 7.0


def logistic_fit(n: np.ndarray, m: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Plain binomial logistic regression of misses on x; returns (intercept, slope)."""

    def nll(t: np.ndarray) -> float:
        mu = np.clip(expit(t[0] + t[1] * x), 1e-10, 1 - 1e-10)
        return float(-(m * np.log(mu) + (n - m) * np.log(1 - mu)).sum())

    p = float(np.clip(m.sum() / n.sum(), 0.01, 0.99))
    return np.asarray(minimize(nll, np.array([math.log(p / (1 - p)), 0.0]), method="BFGS").x)


def pool_terms(items: list[rn.Item], ds: str) -> dict[str, float | str]:
    """rho, rho_size and rho_cond of one pool."""
    its = [it for it in items if it.dataset == ds and it.asterisk == 0 and it.n >= rn.MIN_N and it.size_cat > 0]
    n, m = rn.errors(its, "miss")
    x = np.log(np.asarray([it.size_cat for it in its]))
    d = rn.derived(*rn.item_terms(n, m).mean(axis=1))
    a, b = logistic_fit(n, m, x)
    mu = expit(a + b * x)
    rho_size = float(mu.var() / (mu.mean() * (1 - mu.mean())))
    rho_cond = math.nan
    if len(its) >= rn.MIN_ITEMS_COND:
        f1 = rn.bb_fit(n, m, x)
        rho_cond = float(1 / (1 + np.exp(f1[2])))
    return {"I": float(len(its)), "p": float(d["p"]), "rho": float(d["rho"]), "rho_size": rho_size,
            "rho_cond": rho_cond, "sample": its[0].sample}


def main() -> None:
    """Decompose, predict, write the csv and the log."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", type=Path, required=True, help="havecracks_rowtotals_m.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.log, mode="w", encoding="utf-8"), logging.StreamHandler()])
    items = rn.load_rows(args.rows)
    rec = {ds: pool_terms(items, ds) for ds in CODES}
    rows: list[tuple[str, str, str, float]] = []
    err_model, err_mod, truth, pred = [], [], [], []
    LOG.info("rho = rho_size + (1 - rho_size) rho_cond; prediction uses c = median rho_cond of the other samples")
    LOG.info("%-4s %3s %5s %6s %6s %6s %6s %6s %7s", "pool", "I", "p", "rho", "size", "cond", "c", "pred", "err")
    for ds in CODES:
        r = rec[ds]
        others = [float(rec[k]["rho_cond"]) for k in CODES
                  if rec[k]["sample"] != r["sample"] and not math.isnan(float(rec[k]["rho_cond"]))]
        c = statistics.median(others)
        rs, rho = float(r["rho_size"]), float(r["rho"])
        pr = rs + (1 - rs) * c
        err_model.append(pr - rho)
        err_mod.append(MODERATE - rho)
        truth.append(rho)
        pred.append(pr)
        LOG.info("%-4s %3d %5.2f %6.3f %6.3f %6.3f %6.3f %6.3f %+7.3f", ds, int(float(r["I"])), float(r["p"]), rho, rs,
                 float(r["rho_cond"]), c, pr, pr - rho)
        for stat in ("I", "p", "rho", "rho_size", "rho_cond"):
            rows.append(("pool", ds, stat, float(r[stat])))
        rows += [("pool", ds, "c_other", c), ("pool", ds, "pred", pr), ("pool", ds, "err", pr - rho)]

    def rmse(v: list[float]) -> float:
        return float(np.sqrt(np.mean(np.square(v))))

    summ = {
        "npools": float(len(CODES)),
        "rmse_model": rmse(err_model), "mae_model": float(np.mean(np.abs(err_model))),
        "maxerr_model": float(np.max(np.abs(err_model))), "corr_model": float(np.corrcoef(truth, pred)[0, 1]),
        "rmse_mod": rmse(err_mod), "mae_mod": float(np.mean(np.abs(err_mod))),
        "maxerr_mod": float(np.max(np.abs(err_mod))),
        "rhosize_min": min(float(rec[k]["rho_size"]) for k in CODES),
        "rhosize_max": max(float(rec[k]["rho_size"]) for k in CODES),
    }
    LOG.info("\n== Summary ==")
    for k, v in summ.items():
        LOG.info("  %-13s %.4f", k, v)
        rows.append(("summary", "", k, v))
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["block", "pool", "stat", "value"])
        for b, ds, stat, v in rows:
            w.writerow([b, ds, stat, "" if math.isnan(v) else f"{v:.8g}"])
    want = {"rmse_model": 0.084, "rmse_mod": 0.110, "corr_model": 0.70, "rhosize_min": 0.002, "rhosize_max": 0.184}
    bad = [f"{k} {summ[k]:.4f} vs {v}" for k, v in want.items()
           if round(summ[k], 3 if k != "corr_model" else 2) != v]
    if bad:
        raise SystemExit("reference check failed: " + "; ".join(bad))
    LOG.info("reference check: OK")


if __name__ == "__main__":
    main()
