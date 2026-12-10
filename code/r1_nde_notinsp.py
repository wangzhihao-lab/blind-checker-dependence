"""Are the not-inspected cells of the Have Cracks matrices related to difficulty or inspector skill?

Pools are those of r1_nde_twoway.py (load_attrs, load_matrix, load_meta, build_pools imported, not copied): 13 miss
pools (asterisk-0 rows, cell value 0 = error) and 8 false-call pools (asterisk-1 rows, value 1 = error), flaws with
at least 3 inspections. For each pool every inspector column (figure, pdf_page, col) of its figure is counted,
including columns with no inspection of the pool's flaws (every column covers every row of its figure, so a cell is
either 1, 0 or blank = not inspected). Per pool:
  [1] blank share on the pool's flaw rows;
  [2] flaw side: s_i = blanks_i / (blanks_i + inspections_i), m_i = errors_i / inspections_i, Spearman r_flaw with a
      95% percentile interval over flaw resamples (B draws) and a two-sided permutation p (s_i shuffled, --perm times,
      p = (1 + #{|r*| >= |r|}) / (1 + perm));
  [3] inspector side: t_j = blanks_j / I and error rate errors_j / inspections_j for inspectors with >= 3
      inspections of the pool's flaws; Spearman r_insp, 95% interval over inspector resamples;
  [4] sensitivity: only inspectors with t_j <= 0.1 kept (flaws re-filtered to >= 3 inspections), p, rho, rho_person
      with the two-way intervals of r1_twoway (estimates, boot_weights, summarise; B draws), beside the main
      estimates and two-way intervals of nde_twoway_r1.csv; fewer than 10 inspectors kept is flagged;
  [5] position: share of blanks in the 10% of rows with most blanks, rows with any blank, rows holding half the
      blanks, share of blanks lying in runs of >= 3 consecutive figure rows within one column, longest such run.
Seeds: zlib.crc32("r1_nde_notinsp|<dataset>|<mode>|<analysis>") % 2**32.

Self-checks (any BAD: no CSV written, exit status 1): [1] flaws, inspectors (columns with >= 1 inspection),
inspections and errors equal n_items, n_persons, n_resp, n_err of nde_twoway_r1.csv; [2] rho and rho_person on all
inspectors equal that file's rho and rho_person (relative 1e-9); [3] blanks over the 16 figures = 2,616; [4] the
rebuilt flaw x column matrices, restricted to columns with an inspection, equal the pool's X and Y exactly.
No inspector or base ids are written anywhere; only counts and distributions.

Outputs (--out): nde_notinsp.csv (pool, analysis, stat, est, lo, hi, n, note), nde_notinsp.log (last line DONE).

Run (from spike/):
/bin/bash -c \
  'OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  OMP_NUM_THREADS=1 uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 \
  --with scipy==1.18.1 --with openpyxl==3.1.5 python -I r1_nde_notinsp.py \
  --matrix ../data/nde/havecracks_matrix.csv --rows ../data/nde/havecracks_rowtotals_m.csv \
  --datasets ../data/nde/havecracks_datasets.csv --twoway nde_twoway_r1.csv --out . --boot 2000 --perm 10000'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ next to the imported scripts

import argparse
import csv
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import scipy
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_nde as rn
import r1_nde_twoway as tw
import r1_twoway as rt

logger = logging.getLogger(__name__)
FULL_T = 0.1  # inspectors with t_j <= FULL_T kept in the sensitivity analysis
FEW_KEPT = 10
TOTAL_BLANKS = 2616
TOL_REL = 1e-9
FIELDS = ("pool", "analysis", "stat", "est", "lo", "hi", "n", "note")
NAN = float("nan")


@dataclass(frozen=True)
class Full:
    """One pool on all columns of its figure: inspected X, errors Y, blank mask Z (flaws x columns)."""

    X: np.ndarray
    Y: np.ndarray
    Z: np.ndarray
    rows: list[int]


def rebuild(pl: tw.Pool, info: dict[str, object], attrs: dict[tuple[str, int], dict[str, object]]) -> Full:
    """Flaw x column matrices of a pool over every column of its figure (same row rule as r1_nde_twoway.build_pool).

    Raises:
        ValueError: if a (page, column, row) cell of a kept row is missing from the matrix.
    """
    ast, ev = (0, "0") if pl.mode == "miss" else (1, "1")
    cells: dict[tuple[int, int, int], str] = info["cells"]  # type: ignore[assignment]
    rows = sorted(r for (f, r), a in attrs.items()
                  if f == pl.figure and a["asterisk"] == ast and a["k"] is not None and a["n"] is not None)
    cols = sorted({(pg, c) for pg, c, _ in cells})
    X = np.zeros((len(rows), len(cols)))
    Y = np.zeros_like(X)
    Z = np.zeros_like(X)
    for i, r in enumerate(rows):
        for j, (pg, c) in enumerate(cols):
            v = cells.get((pg, c, r))
            if v is None:
                raise ValueError(f"{pl.figure} page {pg} column {c} row {r}: missing cell")
            X[i, j], Y[i, j], Z[i, j] = float(v != ""), float(v == ev), float(v == "")
    keep = X.sum(axis=1) >= rn.MIN_N
    return Full(X[keep], Y[keep], Z[keep], [r for r, k in zip(rows, keep) if k])


def spearman_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman correlation of each row pair of a, b (shape (B, n)); nan where a row is constant."""
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra * ra).sum(axis=1) * (rb * rb).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (ra * rb).sum(axis=1) / np.where(den > 0, den, 1.0), np.nan)


def spearman_boot(x: np.ndarray, y: np.ndarray, B: int, seed: int) -> tuple[float, float, float, float]:
    """Point Spearman and the 95% percentile interval over unit resamples; returns est, lo, hi, nan share."""
    est = float(spearman_rows(x[None, :], y[None, :])[0])
    idx = np.random.default_rng(seed).integers(0, x.size, size=(B, x.size))
    lo, hi, _, nanf = rt.summarise(spearman_rows(x[idx], y[idx]))
    return est, lo, hi, nanf


def perm_p(x: np.ndarray, y: np.ndarray, n_perm: int, seed: int) -> float:
    """Two-sided permutation p of the Spearman correlation, x shuffled; nan if the observed value is undefined."""
    obs = float(spearman_rows(x[None, :], y[None, :])[0])
    if not math.isfinite(obs):
        return NAN
    rng = np.random.default_rng(seed)
    xs = np.stack([rng.permutation(x) for _ in range(n_perm)])
    r = spearman_rows(xs, np.broadcast_to(y, xs.shape))
    return float((1 + np.sum(np.abs(r) >= abs(obs) - 1e-12)) / (1 + n_perm))


def twoway_est(X: np.ndarray, Y: np.ndarray, B: int, seed: int) -> dict[str, tuple[float, float, float, float]]:
    """p, rho, rho_person with two-way 95% intervals (r1_twoway); est, lo, hi, nan share per statistic."""
    I, J = X.shape
    m = rt.Mat(X, Y, np.arange(I), I, X.sum(axis=0) >= tw.PERSON_MIN, 0, 0)
    pt = rt.estimates(m, Y, np.ones((1, I)), np.ones((1, J)))
    W, V = rt.boot_weights(m, "twoway", B, np.random.default_rng(seed))
    bs = rt.estimates(m, Y, W, V)
    out = {}
    for s in ("p", "rho", "rho_person"):
        lo, hi, _, nanf = rt.summarise(bs[s])
        out[s] = (float(pt[s][0]), lo, hi, nanf)
    return out


def runs(z: np.ndarray, rows: list[int]) -> tuple[int, int]:
    """Blanks lying in runs of >= 3 consecutive figure rows within one column, and the longest run."""
    lengths: list[int] = []
    for j in range(z.shape[1]):
        run, prev = 0, -10
        for i, r in enumerate(rows):
            if z[i, j] > 0:
                if run and r == prev + 1:
                    run += 1
                else:
                    lengths.append(run)
                    run = 1
                prev = r
            else:
                lengths.append(run)
                run = 0
        lengths.append(run)
    return sum(x for x in lengths if x >= 3), max(lengths, default=0)


def analyse(pl: tw.Pool, fu: Full, ref: dict[str, str], args: argparse.Namespace, out: list[dict[str, object]],
            checks: list[str]) -> dict[str, object]:
    """All analyses of one pool; appends CSV rows and check lines, returns a summary for the final table."""
    t, X, Y, Z = tw.tag(pl), fu.X, fu.Y, fu.Z
    I, J = X.shape

    def add(analysis: str, stat: str, est: float, lo: float = NAN, hi: float = NAN, n: int | str = "",
            note: str = "") -> None:
        out.append({"pool": t, "analysis": analysis, "stat": stat, "est": est, "lo": lo, "hi": hi, "n": n,
                    "note": note})

    def seed(a: str) -> int:
        return rt.seed_of("r1_nde_notinsp", pl.dataset, pl.mode, a)

    # checks [1], [4], [2]
    has = X.sum(axis=0) > 0
    same = np.array_equal(X[:, has], pl.m.X) and np.array_equal(Y[:, has], pl.m.Y)
    checks.append(f"{'OK ' if same else 'BAD'} [4] {t}: rebuilt X, Y on inspected columns equal the pool's")
    mine = {"n_items": I, "n_persons": int(has.sum()), "n_resp": int(X.sum()), "n_err": int(Y.sum())}
    for k, v in mine.items():
        ok = int(ref[k]) == v
        checks.append(f"{'OK ' if ok else 'BAD'} [1] {t} {k}: mine {v} nde_twoway_r1 {ref[k]}")
    pt = rt.estimates(pl.m, pl.m.Y, np.ones((1, pl.m.X.shape[0])), np.ones((1, pl.m.X.shape[1])))
    for s in ("rho", "rho_person"):
        a, b = float(pt[s][0]), float(ref[s])
        r = abs(a - b) / max(abs(b), 1e-300)
        checks.append(f"{'OK ' if r <= TOL_REL else 'BAD'} [2] {t} {s}: mine {a:.12g} file {b:.10g} rel {r:.1e}")

    # [1] counts and blank share
    n_zero = int((~has).sum())
    nb = int(Z.sum())
    add("count", "n_flaws", I, note=f"rows of the asterisk {pl.n_rows}, dropped for n_i<3 {pl.n_rows_small}")
    add("count", "n_columns_all", J, note="every inspector column of the figure")
    add("count", "n_columns_none", n_zero, note="columns with no inspection of the pool's flaws (t_j = 1)")
    add("count", "n_blank", nb, n=I * J)
    add("count", "n_inspections", int(X.sum()))
    add("count", "n_errors", int(Y.sum()))
    share = nb / (I * J)
    add("blank_share", "all_columns", share, n=I * J, note="blank cells / flaw rows x all columns")
    share_ins = float(Z[:, has].sum() / (I * has.sum()))
    add("blank_share", "inspected_columns", share_ins, n=int(I * has.sum()),
        note="same, columns with >= 1 inspection only")

    # [2] flaw side
    s_i = Z.sum(axis=1) / (Z.sum(axis=1) + X.sum(axis=1))
    m_i = Y.sum(axis=1) / X.sum(axis=1)
    for st, v in (("min", s_i.min()), ("median", np.median(s_i)), ("max", s_i.max())):
        add("flaw", f"s_i_{st}", float(v), n=I)
    rf, lo, hi, nanf = spearman_boot(s_i, m_i, args.boot, seed("flaw"))
    pp = perm_p(s_i, m_i, args.perm, seed("flaw_perm"))
    add("flaw", "r_flaw", rf, lo, hi, I, f"Spearman(s_i, m_i); flaw resamples B={args.boot}, nan {nanf:.3f}")
    add("flaw", "p_perm", pp, n=args.perm, note="two-sided, s_i shuffled")

    # [3] inspector side
    nj = X.sum(axis=0)
    ok = nj >= tw.PERSON_MIN
    t_j = Z.sum(axis=0) / I
    e_j = Y.sum(axis=0)[ok] / nj[ok]
    for st, v in (("min", t_j[ok].min()), ("median", np.median(t_j[ok])), ("max", t_j[ok].max())):
        add("insp", f"t_j_{st}", float(v), n=int(ok.sum()), note="inspectors with >= 3 inspections")
    add("insp", "n_t_le_0.1", int((t_j <= FULL_T).sum()), n=J, note="all columns")
    ri, lo2, hi2, nanf2 = spearman_boot(t_j[ok], e_j, args.boot, seed("insp"))
    add("insp", "r_insp", ri, lo2, hi2, int(ok.sum()),
        f"Spearman(t_j, error rate), inspectors with >= 3 inspections; inspector resamples B={args.boot}, "
        f"nan {nanf2:.3f}")

    # [4] sensitivity
    keepj = t_j <= FULL_T
    Xs, Ys = X[:, keepj], Y[:, keepj]
    keepi = Xs.sum(axis=1) >= rn.MIN_N
    Xs, Ys = Xs[keepi], Ys[keepi]
    nk, few = int(keepj.sum()), int(keepj.sum()) < FEW_KEPT
    flag = f"; FLAG fewer than {FEW_KEPT} inspectors kept" if few else ""
    for s in ("p", "rho", "rho_person"):
        add("sens", f"{s}_main", float(ref[s]), float(ref[f"{s}_twoway_lo"]), float(ref[f"{s}_twoway_hi"]),
            int(ref["n_persons"]), "all inspectors; nde_twoway_r1.csv, two-way 95%")
    sens: dict[str, tuple[float, float, float, float]] = {}
    if nk >= 2 and Xs.shape[0] >= 2:
        sens = twoway_est(Xs, Ys, args.boot, seed("sens"))
        for s, (e, l, h, nf) in sens.items():
            add("sens", f"{s}_full90", e, l, h, nk,
                f"inspectors with t_j<=0.1: {nk}, flaws kept {Xs.shape[0]} of {I}, inspections {int(Xs.sum())}; "
                f"two-way B={args.boot}, nan {nf:.3f}{flag}")
    else:
        add("sens", "rho_full90", NAN, n=nk, note=f"not computed: {nk} inspectors, {Xs.shape[0]} flaws{flag}")

    # [5] position
    per_row = np.sort(Z.sum(axis=1))[::-1]
    k10 = max(1, math.ceil(0.1 * I))
    if nb:
        cum = np.cumsum(per_row)
        add("position", "top10pct_rows_share", float(per_row[:k10].sum() / nb), n=k10,
            note=f"share of blanks in the {k10} rows with most blanks (of {I})")
        add("position", "rows_with_blank", int((per_row > 0).sum()), n=I)
        add("position", "rows_for_half", int(np.searchsorted(cum, 0.5 * nb) + 1), n=I,
            note="fewest rows holding at least half the blanks")
        ir, lr = runs(Z, fu.rows)
        add("position", "share_in_runs3", ir / nb, n=nb,
            note="blanks in runs of >= 3 consecutive figure rows (pool rows only) within one column")
        add("position", "longest_run", lr, note="rows")
    logger.info("%s (figure %s): flaws %d, columns %d (none of the pool's flaws: %d), blanks %d (%.3f), "
                "r_flaw %.3f [%.3f, %.3f] p %.4f, r_insp %.3f [%.3f, %.3f] n %d, t_j<=0.1 %d", t, pl.figure, I, J,
                n_zero, nb, share, rf, lo, hi, pp, ri, lo2, hi2, int(ok.sum()), nk)
    return {"t": t, "mode": pl.mode, "I": I, "J": J, "J0": n_zero, "share": share, "rf": (rf, lo, hi, pp),
            "ri": (ri, lo2, hi2, int(ok.sum())), "main": (float(ref["rho"]), float(ref["rho_twoway_lo"]),
                                                          float(ref["rho_twoway_hi"])),
            "sens": sens.get("rho", (NAN, NAN, NAN, NAN)), "nk": nk, "few": few,
            "top10": float(per_row[:k10].sum() / nb) if nb else NAN}


def table(summ: list[dict[str, object]], mode: str) -> None:
    """Human-readable summary table of one mode."""
    logger.info("== summary, %s pools: blank = blank share (all columns); r_flaw 95%% over flaws, perm p; r_insp 95%% "
                "over inspectors (n with >= 3 inspections); rho_item main (two-way 95%%) vs inspectors with t_j<=0.1 "
                "(two-way 95%%, n kept; * = fewer than %d)", mode, FEW_KEPT)
    logger.info("%-14s %3s %3s %3s %6s | %-26s %6s | %-26s %3s | %-24s | %-24s %4s | %5s", "pool", "I", "J", "J0",
                "blank", "r_flaw [95%]", "p", "r_insp [95%]", "n", "rho main [2-way]", "rho t<=0.1 [2-way]", "n",
                "top10")
    for s in summ:
        if s["mode"] != mode:
            continue
        rf, ri, mn, se = s["rf"], s["ri"], s["main"], s["sens"]
        logger.info("%-14s %3d %3d %3d %6.3f | %6.3f [%7.3f, %7.3f] %6.4f | %6.3f [%7.3f, %7.3f] %3d | "
                    "%6.3f [%6.3f, %6.3f] | %6.3f [%6.3f, %6.3f] %3d%s | %5.2f", s["t"], s["I"], s["J"], s["J0"],
                    s["share"], *rf, *ri, *mn, *se[:3], s["nk"], "*" if s["few"] else " ", s["top10"])


def run(args: argparse.Namespace) -> int:
    """Run every pool, log checks and tables, write the CSV when all checks pass; return the number of BAD."""
    t0 = time.time()
    logger.info("r1_nde_notinsp.py; python %s; numpy %s; scipy %s; boot %d; perm %d; %s", sys.version.split()[0],
                np.__version__, scipy.__version__, args.boot, args.perm, time.strftime("%Y-%m-%d %H:%M:%S"))
    attrs = tw.load_attrs(args.rows)
    figs = tw.load_matrix(args.matrix, attrs)
    meta = tw.load_meta(args.datasets, figs)
    pools = tw.build_pools(figs, attrs, meta)
    refs = {(r["dataset"], r["mode"]): r for r in tw.read_csv(args.twoway)}
    checks: list[str] = []
    nb_all = sum(v == "" for f in figs.values() for v in f["cells"].values())  # type: ignore[union-attr]
    checks.append(f"{'OK ' if nb_all == TOTAL_BLANKS else 'BAD'} [3] blanks over {len(figs)} figures: {nb_all} "
                  f"(expected {TOTAL_BLANKS})")
    out: list[dict[str, object]] = [{"pool": "ALL", "analysis": "count", "stat": "n_blank_16_figures", "est": nb_all,
                                     "lo": NAN, "hi": NAN, "n": sum(len(f["cells"]) for f in figs.values()),
                                     "note": "blank cells / all cells of the 16 figures"}]
    summ = []
    for pl in pools:
        ref = refs.get((pl.dataset, pl.mode))
        if ref is None:
            checks.append(f"BAD [1] {tw.tag(pl)}: not in {args.twoway.name}")
            continue
        summ.append(analyse(pl, rebuild(pl, figs[pl.figure], attrs), ref, args, out, checks))
    n_bad = sum(x.startswith("BAD") for x in checks)
    logger.info("== checks (%d lines, %d BAD)", len(checks), n_bad)
    for x in checks:
        logger.info("  %s", x)
    for md in ("miss", "false_call"):
        table(summ, md)
    if n_bad:
        logger.error("BAD checks: nde_notinsp.csv not written")
        return n_bad
    with open(args.out / "nde_notinsp.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        for r in out:
            wr.writerow({k: rt.fmt(v) for k, v in r.items()})
    logger.info("wrote nde_notinsp.csv (%d rows) at %.1f s", len(out), time.time() - t0)
    return 0


def main() -> None:
    """Parse arguments, run, and end the log with a line starting with DONE."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--matrix", "--rows", "--datasets", "--twoway", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perm", type=int, default=10000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "nde_notinsp.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    status = "ERROR (see stderr)"
    try:
        n_bad = run(args)
        status = "OK" if n_bad == 0 else f"FAILED: {n_bad} BAD checks"
    finally:
        logger.info("DONE" if status == "OK" else f"DONE ({status})")
    if status != "OK":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
