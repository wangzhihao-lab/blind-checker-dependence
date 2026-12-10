"""Convert pair counts printed in other papers into p, c and rho = (c - p) / (1 - p).

Count rows (published_pairs.csv): n_pairs pairs of judgements on the same item; first_err and second_err are
the error counts of the first and the second judgement, both_err the pairs where both erred.
    p   = (first_err + second_err) / (2 n_pairs)
    c   = 2 both_err / (first_err + second_err)
    rho = (c - p) / (1 - p)
Interval: the n_pairs pairs are resampled as a multinomial over the four cells (both err, only first errs,
only second errs, neither errs), --boot replicates (default 4000), seed = zlib.crc32 of the row content;
replicates with no error in either judgement are skipped and counted; 2.5% and 97.5% quantiles of rho and c
(numpy default, linear interpolation). Rows with both_err = 0 also get a one-sided 95% exact
(Clopper-Pearson) upper bound of c, with denominator floor((first_err + second_err) / 2): order of magnitude
only, written in the note.

Probability rows (published_probs.csv): only p and c are printed, so rho is computed without an interval.

Run (from spike/):
    /bin/bash -c 'uv run --no-project \
        --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with scipy==1.18.1 python -I \
        r1_published.py --pairs ../data/published/published_pairs.csv \
        --probs ../data/published/published_probs.csv --out published_r1.csv --log published.log --boot 4000'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import logging
import zlib
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

LOG = logging.getLogger(__name__)

OUT_FIELDS = ["source", "domain", "error_mode", "pairing", "n_pairs", "p", "c", "c_lo", "c_hi", "rho", "rho_lo",
              "rho_hi", "note"]


def point(n: int, f: int, s: int, b: int) -> tuple[float, float, float]:
    """Point estimates from pair counts.

    Args:
        n: number of pairs.
        f: errors of the first judgement.
        s: errors of the second judgement.
        b: pairs where both erred.

    Returns:
        (p, c, rho).

    Raises:
        ValueError: if f + s == 0 (c undefined).
    """
    if f + s == 0:
        raise ValueError("no errors in either judgement")
    p = (f + s) / (2 * n)
    c = 2 * b / (f + s)
    return p, c, (c - p) / (1 - p)


def row_seed(row: dict[str, str]) -> int:
    """Seed from the row content via zlib.crc32 (not hash())."""
    parts = ["r1_published"] + [row[k] for k in ("source", "table", "page", "domain", "error_mode", "pairing",
                                                 "n_pairs", "first_err", "second_err", "both_err")]
    return zlib.crc32("|".join(parts).encode()) % 2**32


def bootstrap(n: int, f: int, s: int, b: int, boot: int, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Multinomial resampling of the four pair cells.

    Args:
        n, f, s, b: pair counts as in point().
        boot: number of replicates.
        seed: RNG seed.

    Returns:
        (c replicates, rho replicates, number of skipped replicates with no error).

    Raises:
        ValueError: if the counts are inconsistent (negative cell).
    """
    cells = np.array([b, f - b, s - b, n - f - s + b], dtype=float)
    if (cells < 0).any():
        raise ValueError(f"inconsistent counts n={n} f={f} s={s} b={b}")
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, cells / n, size=boot)
    bb, of, os_ = draws[:, 0], draws[:, 1], draws[:, 2]
    ff, ss = bb + of, bb + os_
    ok = (ff + ss) > 0
    tot = (ff + ss)[ok].astype(float)
    p = tot / (2 * n)
    c = 2 * bb[ok] / tot
    rho = (c - p) / (1 - p)
    return c, rho, int((~ok).sum())


def cp_upper_zero(m: int) -> float:
    """One-sided 95% Clopper-Pearson upper bound for 0 successes out of m."""
    return float(stats.beta.ppf(0.95, 1, m))


def fmt(v: float | None, nd: int = 4) -> str:
    """Format a float for CSV / log; blank when None."""
    return "" if v is None else f"{v:.{nd}f}"


def do_pairs(path: Path, boot: int) -> list[dict[str, str]]:
    """Process the count rows."""
    out: list[dict[str, str]] = []
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            n, f, s, b = (int(r[k]) for k in ("n_pairs", "first_err", "second_err", "both_err"))
            p, c, rho = point(n, f, s, b)
            seed = row_seed(r)
            cb, rb, skipped = bootstrap(n, f, s, b, boot, seed)
            c_lo, c_hi = (float(x) for x in np.quantile(cb, [0.025, 0.975]))
            r_lo, r_hi = (float(x) for x in np.quantile(rb, [0.025, 0.975]))
            notes = [f"{r['table']}, p. {r['page']}", f"pairs bootstrap {boot}, seed {seed}, skipped {skipped}"]
            if b == 0:
                m = (f + s) // 2
                notes.append(f"both_err=0: one-sided 95% exact upper bound of c = {cp_upper_zero(m):.4f} "
                             f"(Clopper-Pearson, 0/{m}, m = floor((first+second)/2)); order of magnitude only")
            if r["note"]:
                notes.append(r["note"])
            out.append({"source": r["source"], "domain": r["domain"], "error_mode": r["error_mode"],
                        "pairing": r["pairing"], "n_pairs": str(n), "p": fmt(p), "c": fmt(c), "c_lo": fmt(c_lo),
                        "c_hi": fmt(c_hi), "rho": fmt(rho), "rho_lo": fmt(r_lo), "rho_hi": fmt(r_hi),
                        "note": "; ".join(notes)})
    return out


def do_probs(path: Path) -> list[dict[str, str]]:
    """Process the probability-only rows (rho without interval)."""
    out: list[dict[str, str]] = []
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            p, c = float(r["p"]), float(r["c"])
            rho = (c - p) / (1 - p)
            notes = [f"{r['table']}, p. {r['page']}", "printed probabilities, no counts: no interval",
                     f"n: {r['n_note']}"]
            if r["note"]:
                notes.append(r["note"])
            out.append({"source": r["source"], "domain": r["domain"], "error_mode": r["error_mode"],
                        "pairing": r["pairing"], "n_pairs": "", "p": fmt(p), "c": fmt(c), "c_lo": "", "c_hi": "",
                        "rho": fmt(rho), "rho_lo": "", "rho_hi": "", "note": "; ".join(notes)})
    return out


def log_table(rows: list[dict[str, str]]) -> None:
    """Write a human-readable table to the log."""
    L = LOG.info
    L("%-12s %-36s %-40s %-10s %6s %7s %7s %17s %7s %18s", "source", "domain", "error mode", "pairing", "n",
      "p", "c", "c 95% CI", "rho", "rho 95% CI")
    for r in rows:
        ci_c = f"{r['c_lo']}-{r['c_hi']}" if r["c_lo"] else "-"
        ci_r = f"{r['rho_lo']} to {r['rho_hi']}" if r["rho_lo"] else "-"
        L("%-12s %-36s %-40s %-10s %6s %7s %7s %17s %7s %18s", r["source"], r["domain"][:36],
          r["error_mode"][:40], r["pairing"][:10], r["n_pairs"] or "-", r["p"], r["c"], ci_c, r["rho"], ci_r)
    L("")
    L("Notes:")
    for i, r in enumerate(rows, 1):
        L("  %d. %s, %s, %s: %s", i, r["source"], r["domain"], r["error_mode"], r["note"])


def main() -> None:
    """Parse arguments, process both input files, write CSV and log."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--probs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(a.log, mode="w", encoding="utf-8"), logging.StreamHandler()])
    LOG.info("r1_published: pairs=%s probs=%s boot=%d; numpy %s, scipy %s", a.pairs, a.probs, a.boot,
             np.__version__, scipy.__version__)
    LOG.info("p = (first+second)/(2n); c = 2 both/(first+second); rho = (c-p)/(1-p). Intervals: multinomial "
             "resampling of pairs, 2.5%/97.5% quantiles (numpy linear).")
    LOG.info("")
    rows = do_pairs(a.pairs, a.boot) + do_probs(a.probs)
    log_table(rows)
    with open(a.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=OUT_FIELDS)
        w.writeheader()
        w.writerows(rows)
    LOG.info("")
    LOG.info("wrote %d rows to %s", len(rows), a.out)


if __name__ == "__main__":
    main()
