"""SACADA public release: the coefficient over the contexts that hold a single training objective element.

The context-level coefficient of ``r1_sacada.py`` is a lower bound for the element-level one if crews are rated
independently given the element. If the same crews perform several elements of a context, pairs of one crew on two
elements carry the person-side correlation, and the general condition for the bound is rho_P < n (rho_I - r_c), with
r_c the correlation that the elements of a context share (Supplementary Section S8). A context with a single element
has no such pairs: all its pairs are different crews on one element, so its coefficient is the element-level one.
Contexts with 12 to 16 trials, the numbers of crews that perform one element, appear to hold one element each.

Estimator, weights and intervals are those of ``r1_sacada.py`` (functions ``load``, ``estimate``, ``boot``), applied to
the rows with 12 <= N_c <= 16 of the five functions together: trial-weighted p, c2 and rho; 95% percentile interval
over --boot resamples of these rows within each function; resamples without any unsatisfactory rating have no c2 and
are dropped (their number is in the note).

Self-checks (stop on BAD): bootstrap replicate 0 reproduces the point estimates; the number of rows equals the
``rows_n12to16`` row of set ``all`` in ``sacada_r1.csv``; the rows of every function sum to the totals.

Outputs (--out): sacada_single.csv (set, weights, stat, est, lo, hi, note), sacada_single.log (last line DONE).

Run (from spike/; reads ``r1_sacada.py`` from the folder of this script):
/bin/bash -c 'uv run --no-project \
  --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with xlrd==2.0.1 python -I r1_sacada_single.py \
  --dir ../data/external/sacada --sacada sacada_r1.csv --out . --boot 4000'
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_sacada as sac  # noqa: E402  (sibling module; -I leaves the script directory off sys.path)

logger = logging.getLogger(__name__)

N_LO, N_HI = 12, 16  # trials of one element: the numbers of crews that perform it


def single_rows(rows: list[sac.Rows]) -> list[sac.Rows]:
    """The rows with N_LO <= N <= N_HI of each function, as Rows of the same names."""
    out = []
    for r in rows:
        m = (r.n >= N_LO) & (r.n <= N_HI)
        out.append(sac.Rows(r.name, r.k[m], r.n[m]))
    return out


def stored_count(path: Path) -> int:
    """rows_n12to16 of set ``all`` in sacada_r1.csv.

    Raises:
        LookupError: if the row is missing.
    """
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["set"] == "all" and r["stat"] == "rows_n12to16":
                return int(float(r["est"]))
    raise LookupError(f"{path}: no rows_n12to16 row for set all")


def main() -> None:
    """Estimate over the single-element contexts and write sacada_single.csv and sacada_single.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--sacada", type=Path, required=True, help="sacada_r1.csv of r1_sacada.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "sacada_single.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    full = [sac.load(args.dir / f, name) for name, f in sac.FILES]
    rows = single_rows(full)
    checks: list[str] = []
    k = np.concatenate([r.k for r in rows]); n = np.concatenate([r.n for r in rows])
    for r in rows:
        logger.info("%-12s rows %4d  N %5d  K %3d", r.name, r.n.size, int(r.n.sum()), int(r.k.sum()))
    stored = stored_count(args.sacada)
    checks.append(f"{'OK ' if n.size == stored else 'BAD'} rows {n.size} = rows_n12to16 of set all {stored}")
    checks.append(f"{'OK ' if int(n.sum()) == sum(int(r.n.sum()) for r in rows) else 'BAD'} trials sum over functions")
    seed = zlib.crc32("r1_sacada_single|single".encode()) % 2**32
    with np.errstate(divide="ignore", invalid="ignore"):
        bs = sac.boot(rows, args.boot, seed, equal=False)
    pt = sac.estimate(k, n)
    out: list[dict[str, object]] = []
    for s in ("p", "c2", "rho"):
        checks.append(f"{'OK ' if abs(bs[s][0] - pt[s]) < 1e-12 else 'BAD'} replicate 0 = point {s}")
        rep = bs[s][1:]
        fin = rep[np.isfinite(rep)]
        lo, hi = np.percentile(fin, [2.5, 97.5])
        out.append({"set": "single", "weights": "trial", "stat": s, "est": pt[s], "lo": float(lo), "hi": float(hi),
                    "note": f"rows with {N_LO} <= N <= {N_HI}; rows {n.size}; N {int(n.sum())}; K {int(k.sum())}; "
                            f"boot {args.boot}; seed {seed}; non-finite replicates {rep.size - fin.size} (dropped)"})
        logger.info("single %-4s %.6f (%.6f, %.6f)", s, pt[s], lo, hi)
    for stat, val in (("n_rows", n.size), ("N", n.sum()), ("K", k.sum())):
        out.append({"set": "single", "weights": "-", "stat": stat, "est": float(val), "lo": float("nan"),
                    "hi": float("nan"), "note": f"rows with {N_LO} <= N <= {N_HI}"})
    with open(args.out / "sacada_single.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["set", "weights", "stat", "est", "lo", "hi", "note"])
        wr.writeheader()
        for r in out:
            wr.writerow({**r, **{c: f"{r[c]:.10g}" for c in ("est", "lo", "hi")}})
    n_bad = sum(c.startswith("BAD") for c in checks)
    logger.info("== self-checks (%d, %d BAD)", len(checks), n_bad)
    for c in checks:
        logger.info("  %s", c)
    if n_bad:
        raise SystemExit(f"{n_bad} checks failed")
    logger.info("DONE")


if __name__ == "__main__":
    main()
