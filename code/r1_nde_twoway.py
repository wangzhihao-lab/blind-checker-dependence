"""Have Cracks (Lewis et al. 1978) cell matrices: flaw- and inspector-side dependence, two-way intervals.

Data: havecracks_matrix.csv (16 figures, one inspector x flaw cell per line; value 1 = detected, 0 = inspected and
not detected, blank = not inspected); row attributes from havecracks_rowtotals_m.csv ((figure, row) -> asterisk:
0 = crack confirmed at teardown, 1 = site not confirmed; rows whose printed totals k or n are blank enter no pool);
havecracks_datasets.csv for the figure list, method and operation (and a check of the Berens codes).
Pools: per figure, misses on the asterisk-0 rows (error = cell value 0) and false calls on the asterisk-1 rows
(error = cell value 1); X_ij = inspected, Y_ij = error. Flaws need n_i >= r1_nde.MIN_N (3) inspections; each flaw is
its own cluster; each column (figure, pdf_page, col) is one inspector; inspectors with at least one inspection of
the kept flaws enter the matrix, those with n_j >= 3 the inspector-side moment (as r1_twoway.build_matrix).
Expected: 13 miss pools and 8 false-call pools.

Estimators, weights and the coverage model are imported from r1_twoway.py (Mat, estimates, boot_weights, summarise,
calibrate, model_truth, simulate, write_csv; not copied, not modified): flaw side p, c2, rho; inspector side q, d2,
rho_person; 95% percentile intervals over B draws, schemes items / persons / twoway (cell weight w_i v_j).
Coverage: crossed logit-normal model calibrated to each pool's p, rho, rho_person, actual X kept, Y redrawn
(--sets sets, --sim-boot draws per scheme). Extra (the same twoway weights as the main table): first-order bias
b = rho/I + rho_person/J (I flaws, J inspectors with n_j >= 3) and rho + b (also with
max(., 0) of both coefficients); E2, E3, chain = p c2^2, ratio = E3/chain, c3 = E3/E2 from r1_derm.side (as r1_chain_twoway.py).
Seeds: zlib.crc32("r1_nde_twoway|<dataset>|<mode>|<scheme>") % 2**32; simulation
zlib.crc32("r1_nde_twoway|sim|<dataset>|<mode>") % 2**32.

Self-checks (exit status 1 if any is BAD): [1] p, c2, rho, E3, c3 equal r1_nde.item_terms / derived on the row totals
of the same cells (relative 1e-9); [2] rho against independently recomputed values (absolute 5e-4) and
rho_person (absolute 2e-3); [3] r1_derm.side's p, c2, rho on the stored twoway weights equal the main table's draws;
[4] 13 + 8 pools (otherwise ValueError). Two-way nan shares above 5% are flagged. No inspector ids are written.

Outputs (--out): nde_twoway_r1.csv (columns of twoway_r1.csv), nde_twoway_cover.csv (columns of twoway_cover.csv),
nde_twoway_extra.csv (analysis, dataset, mode, stat, est, lo, hi, note), nde_twoway.log (last line starts with DONE).

Run (from spike/):
/bin/bash -c 'OPENBLAS_NUM_THREADS=4 \
  VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4 uv run --no-project --python cpython-3.12-macos-aarch64-none \
  --with numpy==2.5.4 --with scipy==1.18.1 --with openpyxl==3.1.5 python -I r1_nde_twoway.py \
  --matrix ../data/nde/havecracks_matrix.csv --rows ../data/nde/havecracks_rowtotals_m.csv \
  --datasets ../data/nde/havecracks_datasets.csv --out . --boot 2000 --sets 300 --sim-boot 500'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ next to the imported scripts

import argparse
import csv
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "4")  # at most 4 cores (local-machine rule)

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_derm as rde
import r1_nde as rn
import r1_twoway as rt

logger = logging.getLogger(__name__)
SCHEMES = rt.SCHEMES
STATS = rt.STATS
MODES = (("miss", 0, "0"), ("false_call", 1, "1"))  # (mode, asterisk of the rows, cell value counted as error)
EXPECTED_POOLS = {"miss": 13, "false_call": 8}
PERSON_MIN = 3  # inspector-side threshold n_j >= 3, as in r1_twoway.build_matrix
CHAIN_STATS = ("E2", "E3", "chain", "ratio", "c3")
TOL_REL, TOL_RHO, TOL_RHOP = 1e-9, 5e-4, 2e-3
NAN_FLAG = 0.05
# independent recomputation; AET and AUT miss left out (that recomputation kept the row with blank totals)
REF_RHO = {("AUA", "miss"): 0.0502, ("BET", "miss"): 0.1433, ("BEO", "miss"): 0.1907, ("BRT", "miss"): 0.4347,
           ("CUT", "miss"): 0.0229, ("CPT", "miss"): 0.2594, ("EEH", "miss"): 0.0805, ("EEA", "miss"): 0.0424,
           ("FEH", "miss"): 0.0274, ("FEA", "miss"): 0.2002, ("FUT", "miss"): 0.1908,
           ("D-UT", "false_call"): 0.0034, ("D-EH", "false_call"): 0.0227, ("D-EX", "false_call"): -0.0508,
           ("EEH", "false_call"): 0.0381, ("EEA", "false_call"): 0.1222, ("FEH", "false_call"): 0.0160,
           ("FEA", "false_call"): 0.0084, ("FUT", "false_call"): 0.0023}
REF_RHOP = {("BET", "miss"): 0.169, ("BRT", "miss"): 0.078, ("CUT", "miss"): 0.287, ("CPT", "miss"): 0.237,
            ("FEH", "miss"): 0.139, ("FUT", "miss"): 0.031}


@dataclass(frozen=True)
class Pool:
    """One figure x error mode with its flaw x inspector matrices."""

    dataset: str
    figure: str
    mode: str
    method: str
    operation: str
    m: rt.Mat
    n_rows: int  # rows of the asterisk with printed totals, before the n_i >= 3 filter
    n_rows_small: int  # of which dropped for n_i < 3
    n_mismatch: int  # kept rows whose cell sums differ from the printed k, n (information only)


def read_csv(path: Path) -> list[dict[str, str]]:
    """All rows of a CSV file."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fig_key(fig: str) -> int:
    """Sort key of a figure label such as '5-12'."""
    return int(fig.split("-")[1])


def load_attrs(path: Path) -> dict[tuple[str, int], dict[str, object]]:
    """Row attributes from the row totals.

    Args:
        path: havecracks_rowtotals_m.csv.
    Returns:
        (figure, row) -> dataset, flaw_id, asterisk, printed k and n (None when blank).
    Raises:
        ValueError: on a duplicate (figure, row) or an asterisk outside {0, 1}.
    """
    out: dict[tuple[str, int], dict[str, object]] = {}
    for r in read_csv(path):
        key = (r["figure"], int(r["row"]))
        if key in out:
            raise ValueError(f"duplicate row {key} in {path.name}")
        if r["asterisk"] not in ("0", "1"):
            raise ValueError(f"asterisk {r['asterisk']!r} at {key}")
        out[key] = {"dataset": r["dataset"], "flaw_id": r["flaw_id"], "asterisk": int(r["asterisk"]),
                    "k": rn.to_int(r["k"]), "n": rn.to_int(r["n"])}
    return out


def load_matrix(path: Path, attrs: dict[tuple[str, int], dict[str, object]]) -> dict[str, dict[str, object]]:
    """Cells of the 16 figures.

    Args:
        path: havecracks_matrix.csv.
        attrs: row attributes (every matrix row must be there with the same flaw_id and dataset).
    Returns:
        figure -> {"dataset": code, "cells": {(pdf_page, col, row): value}}.
    Raises:
        ValueError: on a value outside {0, 1, blank}, a duplicate cell, an unknown row, or a column carrying more than
            one inspector id (the id itself is never printed).
    """
    figs: dict[str, dict[str, object]] = {}
    col_id: dict[tuple[str, int, int], str] = {}
    for r in read_csv(path):
        fig, key, v = r["figure"], (int(r["pdf_page"]), int(r["col"]), int(r["row"])), r["value"].strip()
        if v not in ("0", "1", ""):
            raise ValueError(f"{fig} page {key[0]} column {key[1]} row {key[2]}: value {v!r}")
        a = attrs.get((fig, key[2]))
        if a is None or a["flaw_id"] != r["flaw_id"] or a["dataset"] != r["dataset"]:
            raise ValueError(f"{fig} row {key[2]}: not in the row totals or flaw_id / dataset differ")
        f = figs.setdefault(fig, {"dataset": r["dataset"], "cells": {}})
        if f["dataset"] != r["dataset"]:
            raise ValueError(f"{fig}: more than one dataset code")
        if key in f["cells"]:
            raise ValueError(f"{fig} page {key[0]} column {key[1]} row {key[2]}: duplicate cell")
        f["cells"][key] = v
        if col_id.setdefault((fig, key[0], key[1]), r["tech_id"]) != r["tech_id"]:
            raise ValueError(f"{fig} page {key[0]} column {key[1]}: more than one inspector id in the column")
    return figs


def load_meta(path: Path, figs: dict[str, dict[str, object]]) -> dict[str, dict[str, str]]:
    """Method and operation per figure; the figure list and the Berens codes must match the matrix.

    Raises:
        ValueError: on a different figure list or a Berens code that differs from the matrix dataset code.
    """
    meta = {r["figure"]: r for r in read_csv(path)}
    if set(meta) != set(figs):
        raise ValueError(f"figures differ: datasets.csv {sorted(meta, key=fig_key)} matrix {sorted(figs, key=fig_key)}")
    for fig, r in meta.items():
        if r["berens_code"] and r["berens_code"] != figs[fig]["dataset"]:
            raise ValueError(f"{fig}: Berens code {r['berens_code']} vs matrix dataset {figs[fig]['dataset']}")
    return meta


def build_pool(fig: str, info: dict[str, object], attrs: dict[tuple[str, int], dict[str, object]],
               meta: dict[str, str], mode: str, asterisk: int, err_val: str) -> Pool | None:
    """Flaw x inspector X, Y of one figure and error mode (None if the figure has no rows of the asterisk).

    Args:
        fig: figure label.
        info: the figure's dataset code and cells.
        attrs: row attributes.
        meta: the figure's line of havecracks_datasets.csv.
        mode: 'miss' or 'false_call'.
        asterisk: asterisk of the rows of this mode.
        err_val: cell value counted as an error.
    Returns:
        The pool, flaws with n_i >= MIN_N, each its own cluster, inspector mask n_j >= 3.
    """
    rows = sorted(r for (f, r), a in attrs.items()
                  if f == fig and a["asterisk"] == asterisk and a["k"] is not None and a["n"] is not None)
    if not rows:
        return None
    cells: dict[tuple[int, int, int], str] = info["cells"]  # type: ignore[assignment]
    persons = sorted({(pg, c) for pg, c, _ in cells})
    ix, jx = {r: i for i, r in enumerate(rows)}, {pc: j for j, pc in enumerate(persons)}
    X = np.zeros((len(rows), len(persons)))
    D = np.zeros_like(X)  # detections (value 1), for the comparison with the printed k
    for (pg, c, r), v in cells.items():
        if r in ix and v:
            X[ix[r], jx[(pg, c)]] = 1.0
            D[ix[r], jx[(pg, c)]] = float(v == "1")
    Y = D if err_val == "1" else X - D
    keep = X.sum(axis=1) >= rn.MIN_N
    X, Y, D = X[keep], Y[keep], D[keep]
    kept_rows = [r for r, k in zip(rows, keep) if k]
    mism = sum(1 for i, r in enumerate(kept_rows)
               if (attrs[(fig, r)]["n"], attrs[(fig, r)]["k"]) != (int(X[i].sum()), int(D[i].sum())))
    cols = X.sum(axis=0) > 0  # inspectors with at least one inspection of the kept flaws (as r1_twoway)
    X, Y = X[:, cols], Y[:, cols]
    n_i = X.shape[0]
    m = rt.Mat(X, Y, np.arange(n_i), n_i, X.sum(axis=0) >= PERSON_MIN, 0, 0)
    return Pool(str(info["dataset"]), fig, mode, meta["method"], meta["operation"], m, len(rows),
                int((~keep).sum()), mism)


def build_pools(figs: dict[str, dict[str, object]], attrs: dict[tuple[str, int], dict[str, object]],
                meta: dict[str, dict[str, str]]) -> list[Pool]:
    """All pools, misses first, figures in order.

    Raises:
        ValueError: if the number of pools per mode is not 13 misses and 8 false calls.
    """
    pools: list[Pool] = []
    for mode, ast, ev in MODES:
        got = [p for fig in sorted(figs, key=fig_key)
               if (p := build_pool(fig, figs[fig], attrs, meta[fig], mode, ast, ev)) is not None]
        if len(got) != EXPECTED_POOLS[mode]:
            raise ValueError(f"{mode}: {len(got)} pools, expected {EXPECTED_POOLS[mode]}")
        pools += got
    return pools


def tag(pl: Pool) -> str:
    """Short pool label for logs."""
    return f"{pl.dataset}/{pl.mode}"


def pool_table(pl: Pool, boot: int) -> tuple[dict[str, object], tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]]:
    """Point estimates and the three bootstrap intervals of one pool (r1_twoway.cell_table with this script's seeds).

    Returns:
        The output row (columns of twoway_r1.csv) and the twoway weights W, V with the draws computed from them.
    """
    m = pl.m
    I, J = m.X.shape
    pt = {s: float(v[0]) for s, v in rt.estimates(m, m.Y, np.ones((1, I)), np.ones((1, J))).items()}
    row: dict[str, object] = {
        "dataset": pl.dataset, "mode": pl.mode, "denom": "", "E": "", "excluded": "", "dropped_examiners": 0,
        "dropped_examiner_errors": 0, "n_items": I, "n_clusters": m.n_clusters, "n_persons": J,
        "n_persons_ge3": int(m.pmask.sum()), "n_resp": int(m.X.sum()), "n_err": int(m.Y.sum()), **pt}
    tw: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]] | None = None
    for sch in SCHEMES:
        seed = rt.seed_of("r1_nde_twoway", pl.dataset, pl.mode, sch)
        W, V = rt.boot_weights(m, sch, boot, np.random.default_rng(seed))
        bs = rt.estimates(m, m.Y, W, V)
        for s in STATS:
            lo, hi, se, nanf = rt.summarise(bs[s])
            row.update({f"{s}_{sch}_lo": lo, f"{s}_{sch}_hi": hi, f"{s}_{sch}_se": se, f"{s}_{sch}_nanfrac": nanf})
        row[f"seed_{sch}"] = seed
        if sch == "twoway":
            tw = (W, V, bs)
    row["boot"] = boot
    assert tw is not None
    return row, tw


def same(a: np.ndarray, b: np.ndarray) -> float:
    """Largest relative difference between two draw vectors; inf if their non-finite positions differ."""
    fa, fb = np.isfinite(a), np.isfinite(b)
    if not np.array_equal(fa, fb):
        return float("inf")
    if not fa.any():
        return 0.0
    return float(np.max(np.abs(a[fa] - b[fb]) / np.maximum(np.abs(b[fb]), 1e-300)))


def extra_and_checks(pl: Pool, row: dict[str, object], W: np.ndarray, V: np.ndarray, bs: dict[str, np.ndarray],
                     boot: int, lines: list[str]) -> list[dict[str, object]]:
    """Bias and chain rows on the stored twoway draws; appends checks [1]-[3] to lines.

    Args:
        pl: the pool.
        row: its main-table row (point estimates).
        W, V: the twoway weights of the main table; bs: rt.estimates on them.
        boot: number of draws.
        lines: check lines (OK / BAD / INFO / FLAG).
    Returns:
        Rows of nde_twoway_extra.csv.
    """
    m, t = pl.m, tag(pl)
    I, J = m.X.shape[0], int(m.pmask.sum())
    out: list[dict[str, object]] = []
    flag = [f"{s} {float(row[f'{s}_twoway_nanfrac']):.3f}" for s in STATS
            if float(row[f"{s}_twoway_nanfrac"]) > NAN_FLAG]

    def add(analysis: str, stat: str, est: float, draws: np.ndarray, note: str) -> None:
        lo, hi, _, nanf = rt.summarise(draws)
        if nanf > NAN_FLAG:
            flag.append(f"{analysis}:{stat} {nanf:.3f}")
        out.append({"analysis": analysis, "dataset": pl.dataset, "mode": pl.mode, "stat": stat, "est": float(est),
                    "lo": lo, "hi": hi, "note": f"{note}; twoway draws of the main table, B={boot}, nan {nanf:.3f}"})

    rho, rhop = float(row["rho"]), float(row["rho_person"])
    bi, bp = bs["rho"] / I, bs["rho_person"] / J
    add("bias", "b_item", rho / I, bi, f"rho/I, I={I} flaws")
    add("bias", "b_person", rhop / J, bp, f"rho_person/J, J={J} inspectors with n_j>=3")
    add("bias", "b", rho / I + rhop / J, bi + bp, "b = rho/I + rho_person/J")
    add("bias", "rho_plus_b", rho + rho / I + rhop / J, bs["rho"] + bi + bp, "rho + b")
    pos = np.maximum  # nan stays nan
    bpos = pos(bs["rho"], 0) / I + pos(bs["rho_person"], 0) / J
    bpos_pt = max(rho, 0.0) / I + max(rhop, 0.0) / J
    add("bias", "b_pos", bpos_pt, bpos, "max(rho,0)/I + max(rho_person,0)/J (form of r1_nde_margins.py)")
    add("bias", "rho_plus_b_pos", rho + bpos_pt, bs["rho"] + bpos, "rho + b_pos")
    one = rde.side(m.X, m.Y, np.ones((1, m.X.shape[1])), np.ones((1, I)))
    ch = rde.side(m.X, m.Y, V, W)
    for s in CHAIN_STATS:
        add("chain", s, float(one[s][0]), ch[s], {"E2": "pair moment", "E3": "triple moment", "chain": "p c2^2",
                                                   "ratio": "E3/chain", "c3": "E3/E2"}[s] + " (r1_derm.side)")
    # [1] point estimates against r1_nde.item_terms / derived on the same cells' row totals
    d = rn.derived(*rn.item_terms(m.X.sum(axis=1), m.Y.sum(axis=1)).mean(axis=1))
    mine = {"p": row["p"], "c2": row["c2"], "rho": row["rho"], "E3": one["E3"][0], "c3": one["c3"][0]}
    for s, v in mine.items():
        r = abs(float(v) - float(d[s])) / max(abs(float(d[s])), 1e-300)
        lines.append(f"{'OK ' if r <= TOL_REL else 'BAD'} [1] {t} {s}: mine {float(v):.12g} r1_nde {float(d[s]):.12g} "
                     f"rel {r:.1e}")
    # [2] independently recomputed values
    for refs, s, tol in ((REF_RHO, "rho", TOL_RHO), (REF_RHOP, "rho_person", TOL_RHOP)):
        ref = refs.get((pl.dataset, pl.mode))
        if ref is not None:
            dd = abs(float(row[s]) - ref)
            lines.append(f"{'OK ' if dd <= tol else 'BAD'} [2] {t} {s}: mine {float(row[s]):.5f} independent {ref:.4f} "
                         f"|d| {dd:.1e} (tol {tol:.0e})")
    # [3] r1_derm.side on the same twoway weights reproduces the main table's draws
    for s in ("p", "c2", "rho"):
        r = max(same(ch[s], bs[s]), abs(float(one[s][0]) - float(row[s])) / max(abs(float(row[s])), 1e-300))
        lines.append(f"{'OK ' if r <= 1e-12 else 'BAD'} [3] {t} {s}: r1_derm.side vs r1_twoway.side on the twoway "
                     f"weights, max rel {r:.1e}")
    if flag:
        lines.append(f"FLAG {t}: twoway nan share above {NAN_FLAG:.0%} for " + ", ".join(flag))
    if pl.n_mismatch:
        lines.append(f"INFO {t}: {pl.n_mismatch} kept rows whose cell sums differ from the printed k, n")
    return out


def cover_rows(pl: Pool, row: dict[str, object], n_sets: int, B: int) -> list[dict[str, object]]:
    """Calibrate the crossed model to one pool, simulate on its X, one row per (statistic, scheme).

    Same fields as r1_twoway.cover_rows; seed crc32("r1_nde_twoway|sim|<dataset>|<mode>").
    """
    mu, sa, sb, note, resid = rt.calibrate(float(row["p"]), float(row["rho"]), float(row["rho_person"]))
    if resid > 1e-6:
        note = ";".join(x for x in (note, f"calibration residual {resid:.1e} above 1e-6") if x)
    tr = rt.model_truth(mu, sa, sb)
    seed = rt.seed_of("r1_nde_twoway", "sim", pl.dataset, pl.mode)
    t0 = time.time()
    est, iv = rt.simulate(pl.m, mu, sa, sb, n_sets, B, np.random.default_rng(seed))
    logger.info("cover %s: mu %.4f s_a %.4f s_b %.4f (%s) max|resid| %.1e; truth p %.5f rho %.4f rho_person %.4f; "
                "%d sets x B %d in %.2f s, seed %d", tag(pl), mu, sa, sb, note or "all free", resid, tr["p"], tr["rho"],
                tr["rho_person"], n_sets, B, time.time() - t0, seed)
    out = []
    for s in STATS:
        e = est[s][np.isfinite(est[s])]
        for sch in SCHEMES:
            lo, hi = iv[(sch, s)][:, 0], iv[(sch, s)][:, 1]
            ok = np.isfinite(lo) & np.isfinite(hi)
            hit = ok & (lo <= tr[s]) & (tr[s] <= hi)
            out.append({"dataset": pl.dataset, "mode": pl.mode, "denom": "", "n_sets": n_sets, "boot": B,
                        "mu": mu, "sigma_a": sa, "sigma_b": sb, "sigma_note": note, "calib_max_resid": resid,
                        "stat": s, "true": tr[s], "n_est_finite": int(e.size),
                        "mean_est": float(e.mean()) if e.size else float("nan"),
                        "bias": float(e.mean() - tr[s]) if e.size else float("nan"),
                        "sd_est": float(e.std(ddof=1)) if e.size > 1 else float("nan"), "scheme": sch,
                        "coverage_all": float(hit.mean()), "n_ci_undefined": int((~ok).sum()),
                        "coverage_defined": float(hit[ok].mean()) if ok.any() else float("nan"),
                        "miss_below": float((ok & (hi < tr[s])).mean()), "miss_above": float((ok & (lo > tr[s])).mean()),
                        "mean_width": float((hi - lo)[ok].mean()) if ok.any() else float("nan"),
                        "median_width": float(np.median((hi - lo)[ok])) if ok.any() else float("nan"), "seed": seed})
    return out


def summary(pools: list[Pool], rows: list[dict[str, object]], cov: list[dict[str, object]]) -> None:
    """One line per pool: counts, p, rho and rho_person with two-way intervals, coverage of the three schemes."""
    cv = {(r["dataset"], r["mode"], r["stat"], r["scheme"]): float(r["coverage_all"]) for r in cov}

    def c3(r: dict[str, object], s: str) -> str:
        return "/".join(f"{cv.get((r['dataset'], r['mode'], s, sch), float('nan')):.2f}" for sch in SCHEMES)

    logger.info("== per pool (I flaws, J inspectors [n_j>=3], insp = inspections, err = errors); 95% two-way "
                "percentile intervals; cov = coverage of nominal 95% intervals, schemes items/persons/twoway")
    logger.info("%-15s %-10s %3s %8s %5s %4s %7s | %7s %-17s | %7s %-17s | %-14s %-14s", "pool", "operation", "I",
                "J", "insp", "err", "p", "rho", "rho 2-way", "rho_P", "rho_P 2-way", "cov rho", "cov rho_P")
    for pl, r in zip(pools, rows):
        logger.info("%-15s %-10s %3d %3d [%3d] %5d %4d %7.4f | %7.4f [%7.4f,%7.4f] | %7.4f [%7.4f,%7.4f] | %-14s %-14s",
                    tag(pl), pl.operation[:10], r["n_items"], r["n_persons"], r["n_persons_ge3"], r["n_resp"],
                    r["n_err"], r["p"], r["rho"], r["rho_twoway_lo"], r["rho_twoway_hi"], r["rho_person"],
                    r["rho_person_twoway_lo"], r["rho_person_twoway_hi"], c3(r, "rho"), c3(r, "rho_person"))


def run(args: argparse.Namespace) -> int:
    """Build the pools, write the three CSV files, log checks and tables; return the number of BAD checks."""
    t0 = time.time()
    logger.info("r1_nde_twoway.py; python %s; numpy %s; scipy %s; threads %s; boot %d; sets %d; sim boot %d; %s",
                sys.version.split()[0], np.__version__, scipy.__version__,
                ",".join(f"{v}={os.environ.get(v)}" for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                                               "OMP_NUM_THREADS")),
                args.boot, args.sets, args.sim_boot, time.strftime("%Y-%m-%d %H:%M:%S"))
    attrs = load_attrs(args.rows)
    figs = load_matrix(args.matrix, attrs)
    meta = load_meta(args.datasets, figs)
    pools = build_pools(figs, attrs, meta)
    logger.info("matrix: %d figures, %d cells; pools: %d miss, %d false_call", len(figs),
                sum(len(f["cells"]) for f in figs.values()), *(sum(p.mode == md for p in pools) for md, _, _ in MODES))
    rows: list[dict[str, object]] = []
    extra: list[dict[str, object]] = []
    lines: list[str] = []
    for pl in pools:
        row, (W, V, bs) = pool_table(pl, args.boot)
        rows.append(row)
        extra += extra_and_checks(pl, row, W, V, bs, args.boot, lines)
        logger.info("== %s (figure %s, %s, %s): rows %d (n_i<%d dropped %d), flaws %d, inspectors %d (n_j>=3: %d), "
                    "inspections %d, errors %d; seeds %s", tag(pl), pl.figure, pl.method, pl.operation, pl.n_rows,
                    rn.MIN_N, pl.n_rows_small, row["n_items"], row["n_persons"], row["n_persons_ge3"], row["n_resp"],
                    row["n_err"], "/".join(str(row[f"seed_{s}"]) for s in SCHEMES))
    rt.write_csv(args.out / "nde_twoway_r1.csv", rows)
    rt.write_csv(args.out / "nde_twoway_extra.csv", extra)
    n_bad = sum(x.startswith("BAD") for x in lines)
    logger.info("wrote nde_twoway_r1.csv (%d rows), nde_twoway_extra.csv (%d rows) at %.1f s", len(rows), len(extra),
                time.time() - t0)
    logger.info("== checks (%d lines, %d BAD)", len(lines), n_bad)
    for x in lines:
        logger.info("  %s", x)
    cov: list[dict[str, object]] = []
    ts = time.time()
    for i, (pl, row) in enumerate(zip(pools, rows)):
        cov += cover_rows(pl, row, args.sets, args.sim_boot)
        if i == 0:
            cells = sum(p.m.X.size for p in pools)
            logger.info("coverage: first pool %.2f s; projected total %.2f min", time.time() - ts,
                        (time.time() - ts) / pl.m.X.size * cells / 60)
    rt.write_csv(args.out / "nde_twoway_cover.csv", cov)
    logger.info("wrote nde_twoway_cover.csv (%d rows); coverage took %.1f min", len(cov), (time.time() - ts) / 60)
    summary(pools, rows, cov)
    logger.info("== checks: %d lines, %d BAD; flagged pools: %d; total %.1f min", len(lines), n_bad,
                sum(x.startswith("FLAG") for x in lines), (time.time() - t0) / 60)
    return n_bad


def main() -> None:
    """Parse arguments, run, and end the log with a line starting with DONE."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--matrix", "--rows", "--datasets", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--sets", type=int, default=300)
    ap.add_argument("--sim-boot", type=int, default=500)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "nde_twoway.log", mode="w", encoding="utf-8"),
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
