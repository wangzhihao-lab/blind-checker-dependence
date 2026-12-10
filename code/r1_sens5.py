"""Sensitivity of the five low-error miss pools to the coding of the answers (variants V0-V6).

Pools (r1_level_pooled.POOLS): latenta fbi/FE, latentb latent2025/FE, footwear footwear/FE_strict, bloodmiss
blood/TruePrompt_E, dermmiss derm_kurvers2016/miss. In every variant each pool gets point p, c2, rho and B two-way
bootstrap replicates (item clusters and persons resampled independently: r1_twoway.boot_weights 'twoway' for the
forensic pools, r1_derm.boot_weights 'twoway' for dermoscopy); replicate b of a pooled quantity combines replicate
b of every pool, as in r1_level_pooled.py.

  V0 main analysis: r1_level_pooled.forensic_pool / derm_pool themselves (their seeds, B = 4000); must reproduce
     level_pooled.csv.
  V1 no-value answers removed from the denominator (COMP): fbi/FE/COMP (NV) and latent2025/FE/COMP (NV_lat, NV_ex)
     of r1_twoway.cells(); footwear/FE_strict/COMP (NotSuitable) of r1_policy.cells(); blood (answers D/I/E, no
     no-value category) and dermoscopy (decisions 0/1) unchanged.
  V2 rule B (a miss = the second answer is not a correct definitive conclusion): r1_policy_twoway.matrices and
     policy_stats, correct set C_narrow as Table 6 (make_tables.table5); p = p_B, c2 = c_B, rho = rho_B for the
     four forensic pools; dermoscopy unchanged (two answer categories, so rule B equals rule A).
  V3 complete examiners only (answers >= 0.9 x the dataset median of answers per examiner, items with >= 2 answers
     of the group: r1_review_updates block F) for latent2025, footwear and blood; fbi (every examiner is above the
     threshold, r1_missing.py) and dermoscopy (complete 40 x 108 design) unchanged.
  V4 all ordered pairs pooled, items not weighted equally: p = sum_i w_i k_i / sum_i w_i n_i,
     c2 = sum_i w_i (k_i^2 - sum_j v_j^2 Y_ij) / sum_i w_i (k_i n_i - sum_j v_j^2 Y_ij) (c2_pool and rho_pool of
     r1_derm.estimates; with w = v = 1 this is sum k(k-1) / sum k(n-1), review_updates block D), same weights.
  V5 the two fingerprint studies as one task: per replicate the mean rho of latenta and latentb, then the mean over
     four tasks; log ratios averaged the same way; t interval with 3 df.
  V6 leave one pool out (five sets), V0 replicates and V0's finite-replicate mask.
Seeds: V0 crc32("r1_level_pooled|<dataset>|<mode>"); V1-V5 crc32("r1_sens5|<variant>|<dataset>|<mode>") % 2**32.

Per variant: per pool p, c2, rho with 95% percentile intervals; mean rho over tasks with the percentile interval of
the replicate means and the t interval mean +- t(0.975, k-1) sd / sqrt(k) over the per-task points; geometric mean
over tasks of (p + rho_L (1 - p)) / c2 for rho_L = 0, 0.05, 1/7; whether each interval of the mean contains 0.05
and 1/7. Replicates non-finite in any pool of a variant are dropped.

Self-checks (OK / BAD / INFO; any BAD: no csv, exit non-zero): V0 against level_pooled.csv (points relative 1e-9,
intervals equal to 10 digits); V1 against twoway_r1.csv COMP rows and policy_twoway.csv footwear COMP rho_A; V2
against policy_twoway.csv rho_B (C_narrow); V3 against review_updates.csv block F 'complete' (and its counts, and
its items-only interval redrawn with block F's own seed and B); V4 against block D and derm_r1.csv rho_pool; V6
against the level_pooled.csv minus_* rows; points 1e-6 absolute, stored intervals within 0.01. Unchanged pools must
equal V0. With --boot other than 4000 the interval comparisons with other seeds are INFO only (smoke runs).
No examiner or reader ids are written.

Run (from spike/):
/bin/bash -c \
  'OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  OMP_NUM_THREADS=1 uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 \
  --with scipy==1.18.1 --with openpyxl==3.1.5 python -I r1_sens5.py \
  --fbi ../data/external/latent2011/fbi_testresponses.txt \
  --footwear ../data/external/footwear2022/FootBB_PublicData_2021-09-29.xlsx \
  --blood ../data/external/blood2021/data.xlsx \
  --latent2025 ../data/external/latent2025/1-s2.0-S0379073825000957-mmc2.xlsx \
  --derm ../data/external/kurvers2016/pnas.1601827113.sd01.xlsx \
  --ref-level level_pooled.csv --ref-twoway twoway_r1.csv --ref-policy policy_twoway.csv \
  --ref-review review_updates.csv --ref-review-log review_updates.log --ref-derm derm_r1.csv --out . --boot 4000'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ next to the imported scripts

import argparse
import csv
import logging
import math
import os
import re
import statistics
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one core

import numpy as np
import scipy
from scipy import stats as sst

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_dependence as rd
import r1_derm as rdm
import r1_level_pooled as rlp
import r1_policy as rp
import r1_policy_twoway as rpt
import r1_twoway as rt

logger = logging.getLogger(__name__)
MAIN_B = 4000
LOW, MOD = rlp.LOW, rlp.MOD
LEVELS: tuple[tuple[str, float], ...] = tuple(x for x in rlp.LEVELS if x[0] in ("zero", "low", "mod"))
STATS3 = ("p", "c2", "rho")
PT_TOL = 1e-6
REL_TOL = rlp.REL_TOL
Q_TOL = rlp.Q_TOL
DERM = "derm_kurvers2016"
CODES = tuple(c for c, _, _ in rlp.POOLS)
SPEC = {c: (ds, md) for c, ds, md in rlp.POOLS}
NAME = {c: f"{ds}/{md}" for c, ds, md in rlp.POOLS}  # dataset names of review_updates.csv blocks D and F
SINGLE = [[i] for i in range(len(CODES))]
V5_GROUPS = [[0, 1], [2], [3], [4]]  # latenta + latentb as one task
VARIANT_TITLE = {"V0": "main analysis", "V1": "no-value answers out (COMP)", "V2": "rule B (C_narrow)",
                 "V3": "complete examiners only", "V4": "all ordered pairs pooled",
                 "V5": "two fingerprint studies = one task", "V6": "leave one pool out"}
Estimator = Callable[[np.ndarray, np.ndarray], dict[str, np.ndarray]]
Drawer = Callable[[np.random.Generator], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class Spec:
    """One pool's definition in one variant: estimator on (item weights, person weights) and the weight drawer."""

    code: str
    dataset: str
    mode: str
    defn: str
    changed: bool
    shape: tuple[int, int]
    est: Estimator
    draw: Drawer


@dataclass(frozen=True)
class Result:
    """Pooled quantities of one variant (or one leave-one-out set)."""

    variant: str
    set_name: str
    k: int
    n_used: int
    n_total: int
    mean: tuple[float, float, float]
    t: tuple[float, float, float, float, float]  # est, lo, hi, sd, t quantile
    gm: dict[str, tuple[float, float, float]]
    per_pool: dict[str, dict[str, tuple[float, float, float]]]
    tasks: dict[str, tuple[float, float, float]]


def make_pool(sp: Spec, seed: int, B: int) -> rlp.Pool:
    """Point estimates and B two-way replicates of one pool definition."""
    I, J = sp.shape
    pt = sp.est(np.ones((1, I)), np.ones((1, J)))
    bs = sp.est(*sp.draw(np.random.default_rng(seed)))
    return rlp.Pool(sp.code, sp.dataset, sp.mode, seed, {s: float(pt[s][0]) for s in STATS3},
                    {s: np.asarray(bs[s], dtype=float) for s in STATS3})


def forensic_spec(code: str, m: rt.Mat, defn: str, changed: bool, B: int) -> Spec:
    """Item-weighted estimator of r1_twoway.estimates on matrix m."""
    ds, md = SPEC[code]
    return Spec(code, ds, md, defn, changed, m.X.shape, lambda W, V: rt.estimates(m, m.Y, W, V),
                lambda rng: rt.boot_weights(m, "twoway", B, rng))


def derm_xy(D: np.ndarray, truth: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Answered and error matrices of one dermoscopy mode, as r1_level_pooled.derm_pool builds them."""
    _, t, err_dec = next(x for x in rdm.MODES if x[0] == mode)
    sel = truth == t
    return np.ones((int(sel.sum()), D.shape[1])), (D[sel] == err_dec).astype(float)


def derm_spec(X: np.ndarray, Y: np.ndarray, defn: str, changed: bool, B: int,
              est: Estimator | None = None) -> Spec:
    """Dermoscopy pool: r1_derm.estimates (item side) unless another estimator is given."""
    I, J = X.shape
    return Spec("dermmiss", DERM, "miss", defn, changed, (I, J), est or (lambda W, V: rdm.estimates(X, Y, W, V)),
                lambda rng: rdm.boot_weights(I, J, "twoway", B, rng))


def pair_pooled(X: np.ndarray, Y: np.ndarray, gaps: list[float]) -> Estimator:
    """V4 estimator: c2_pool and rho_pool of r1_derm.estimates, p = sum w k / sum w n; logs the identity gap.

    The gap |(c2 - p)/(1 - p) - rho_pool| over finite replicates is appended to gaps (it must be ~0).
    """
    def est(W: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
        e = rdm.estimates(X, Y, W, V)
        n, k = V @ X.T, V @ Y.T
        with np.errstate(divide="ignore", invalid="ignore"):
            p = (W * k).sum(axis=1) / (W * n).sum(axis=1)
            g = np.abs((e["c2_pool"] - p) / (1 - p) - e["rho_pool"])
        gaps.append(float(np.max(g[np.isfinite(g)])) if np.isfinite(g).any() else float("nan"))
        return {"p": p, "c2": e["c2_pool"], "rho": e["rho_pool"]}

    return est


def rule_b_spec(code: str, items: rd.Items, defn: str, B: int) -> tuple[Spec, rt.Mat, np.ndarray]:
    """Rule-B pool: r1_policy_twoway matrices and policy_stats with the C_narrow correct set.

    Raises:
        LookupError: if the cell is not among r1_policy.cells() or has no C_narrow set.
    """
    ds, md = SPEC[code]
    hits = [c for c in rp.cells() if (c.dataset, c.mode, c.denom) == (ds, md, "PRES")]
    if len(hits) != 1:
        raise LookupError(f"{ds}/{md}/PRES: {len(hits)} cells in r1_policy.cells()")
    c = hits[0]
    cset = dict(c.c_sets)["C_narrow"]
    cats_kept = [g for g in rp.CATEGORIES[ds] if g not in c.excl]
    m, M = rpt.matrices(items, c, cats_kept, cset)

    def est(W: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
        s = rpt.policy_stats(m.X, m.Y, M, W, V)
        return {"p": s["p_B"], "c2": s["c_B"], "rho": s["rho_B"]}

    full = f"{defn}; C = {'+'.join(sorted(cset))}"
    return (Spec(code, ds, md, full, True, m.X.shape, est, lambda rng: rt.boot_weights(m, "twoway", B, rng)),
            m, M)


def tw_cell(dataset: str, mode: str, denom: str) -> rt.Cell:
    """The r1_twoway cell, or the r1_policy cell of the same name converted as r1_policy_twoway.matrices does.

    Raises:
        LookupError: if neither script defines exactly one such cell.
    """
    hits = [c for c in rt.cells() if (c.dataset, c.mode, c.denom, c.drop_top) == (dataset, mode, denom, False)]
    if len(hits) == 1:
        return hits[0]
    pol = [rt.Cell(c.dataset, c.mode, c.denom, c.truth, c.err, c.excl) for c in rp.cells()
           if (c.dataset, c.mode, c.denom) == (dataset, mode, denom)]
    if len(pol) != 1:
        raise LookupError(f"{dataset}/{mode}/{denom}: {len(hits)} r1_twoway and {len(pol)} r1_policy cells")
    return pol[0]


def answers_per_person(items: rd.Items) -> Counter[str]:
    """Answers per examiner over the whole loaded dataset (r1_missing.py, block F)."""
    return Counter(ex for _, _, lst in items.values() for ex, _ in lst)


def complete_matrix(items: rd.Items, c: rt.Cell) -> tuple[rt.Mat, dict[str, float]]:
    """Block F 'complete' matrices: examiners with answers >= 0.9 x median, items with >= 2 of their answers.

    Args:
        items: loaded data of the cell's dataset.
        c: the main-analysis cell (truth, error set, excluded categories).
    Returns:
        The matrices (rows and columns sorted, clusters as r1_twoway.build_matrix) and counts for the log.
    Raises:
        ValueError: on a duplicate (examiner, item) answer.
    """
    per = answers_per_person(items)
    thr = 0.9 * float(np.median(list(per.values())))
    comp = {e for e, v in per.items() if v >= thr}
    sel: dict[str, tuple[str, list[tuple[str, str]]]] = {}
    for pid in sorted(items):
        cl, t, lst = items[pid]
        if t != c.truth:
            continue
        kept = [(ex, cat) for ex, cat in lst if cat not in c.excl and ex in comp]
        if len(kept) >= 2:
            sel[pid] = (cl, kept)
    pids = sorted(sel)
    exs = sorted({ex for _, k in sel.values() for ex, _ in k})
    jx = {e: j for j, e in enumerate(exs)}
    X = np.zeros((len(pids), len(exs)))
    Y = np.zeros_like(X)
    for i, pid in enumerate(pids):
        for ex, cat in sel[pid][1]:
            if X[i, jx[ex]]:
                raise ValueError(f"{c.dataset}/{c.mode}: duplicate (examiner, item) answer")
            X[i, jx[ex]] = 1.0
            Y[i, jx[ex]] = float(cat in c.err)
    _, cl = np.unique(np.array([sel[p][0] for p in pids]), return_inverse=True)
    m = rt.Mat(X, Y, cl, int(cl.max()) + 1, X.sum(axis=0) >= 3, 0, 0)
    info = {"threshold": thr, "complete": float(len(comp)), "examiners": float(len(per)),
            "items_n2": float(int((X.sum(axis=1) == 2).sum()))}
    return m, info


def describe(m: rt.Mat) -> str:
    """Counts of a matrix for the log (no ids)."""
    I, J = m.X.shape
    return (f"items {I} (clusters {m.n_clusters}) persons {J} resp {int(m.X.sum())} err {int(m.Y.sum())}")


def pooled_spec(code: str, m: rt.Mat, defn: str, B: int, gaps: list[float]) -> Spec:
    """V4 pool on a forensic matrix: pair-pooled estimator, r1_twoway two-way weights."""
    ds, md = SPEC[code]
    return Spec(code, ds, md, defn, True, m.X.shape, pair_pooled(m.X, m.Y, gaps),
                lambda rng: rt.boot_weights(m, "twoway", B, rng))


def combine(variant: str, set_name: str, pools: list[rlp.Pool], groups: list[list[int]],
            fin: np.ndarray | None = None) -> tuple[Result, np.ndarray]:
    """Pool replicates over tasks (groups of pools) as r1_level_pooled.pooled_rows does for single-pool tasks.

    Args:
        variant: variant code; set_name: label of the pooled set.
        pools: the pools; groups: indices of the pools forming each task (task value = mean over its pools).
        fin: finite-replicate mask to use; computed over these pools when None.
    Returns:
        The pooled result and the mask used.
    """
    P = np.vstack([pl.reps["p"] for pl in pools])
    C = np.vstack([pl.reps["c2"] for pl in pools])
    R = np.vstack([pl.reps["rho"] for pl in pools])
    if fin is None:
        fin = np.isfinite(P).all(axis=0) & np.isfinite(C).all(axis=0) & np.isfinite(R).all(axis=0)
    n_total = P.shape[1]
    P, C, R = P[:, fin], C[:, fin], R[:, fin]
    p0 = np.array([pl.point["p"] for pl in pools])
    c0 = np.array([pl.point["c2"] for pl in pools])
    r0 = np.array([pl.point["rho"] for pl in pools])
    T = np.vstack([R[g].mean(axis=0) for g in groups])
    t0 = np.array([r0[g].mean() for g in groups])
    mean_b = T.mean(axis=0)
    k = len(groups)
    est = float(t0.mean())
    sd = float(t0.std(ddof=1))
    q = float(sst.t.ppf(0.975, k - 1))
    half = q * sd / math.sqrt(k)
    gm: dict[str, tuple[float, float, float]] = {}
    for lv, r in LEVELS:
        Lb = np.log((P + r * (1 - P)) / C)
        L0 = np.log((p0 + r * (1 - p0)) / c0)
        gb = np.exp(np.vstack([Lb[g].mean(axis=0) for g in groups]).mean(axis=0))
        g0 = float(np.exp(np.array([L0[g].mean() for g in groups]).mean()))
        gm[lv] = (g0, *rlp.pct(gb))
    per_pool = {pl.code: {s: (pl.point[s], *rlp.pct(M[i])) for s, M in (("p", P), ("c2", C), ("rho", R))}
                for i, pl in enumerate(pools)}
    tasks = {"+".join(pools[i].code for i in g): (float(r0[g].mean()), *rlp.pct(R[g].mean(axis=0)))
             for g in groups if len(g) > 1}
    res = Result(variant, set_name, k, int(fin.sum()), n_total, (est, *rlp.pct(mean_b)),
                 (est, est - half, est + half, sd, q), gm, per_pool, tasks)
    return res, fin


def yn(lo: float, hi: float, x: float) -> str:
    """'yes' if lo <= x <= hi."""
    return "yes" if lo <= x <= hi else "no"


def result_rows(res: Result, defs: dict[str, str], seeds: dict[str, int], B: int,
                with_pools: bool) -> list[dict[str, object]]:
    """Long CSV rows of one result."""
    rows: list[dict[str, object]] = []

    def add(row: str, level: str, stat: str, e: float, lo: float, hi: float, flags: bool, note: str) -> None:
        rows.append({"variant": res.variant, "set": res.set_name, "row": row, "level": level, "stat": stat,
                     "est": e, "lo": lo, "hi": hi, "contains_low": int(lo <= LOW <= hi) if flags else "",
                     "contains_mod": int(lo <= MOD <= hi) if flags else "", "note": note})

    if with_pools:
        for code, st in res.per_pool.items():
            for s in STATS3:
                add(code, "-", s, *st[s], s == "rho", f"{defs[code]}; seed {seeds[code]}; B {B}")
        for name, v in res.tasks.items():
            add(name, "-", "rho_task", *v, True, "one task: mean rho of the two fingerprint pools per replicate")
    add("pooled", "-", "mean_rho", *res.mean, True,
        f"mean over {res.k} tasks; 95% percentile interval of the replicate means; replicates used "
        f"{res.n_used} of {res.n_total}")
    e, lo, hi, sd, q = res.t
    add("pooled", "-", "t_rho", e, lo, hi, True,
        f"mean +- t(0.975, {res.k - 1}) sd / sqrt({res.k}) over the per-task points; sd {sd:.8f}; t {q:.6f}")
    for lv, r in LEVELS:
        add("pooled", lv, "gm_ratio", *res.gm[lv], False,
            f"rho_level={r:.6f}; geometric mean over tasks of (p + rho_L (1 - p)) / c2")
    return rows


def log_result(res: Result, defs: dict[str, str]) -> None:
    """Per-pool and pooled lines of one result."""
    if defs:
        logger.info("  %-10s %8s %8s %8s  %-20s %s", "pool", "p", "c2", "rho", "rho 95% two-way", "definition")
        for code, st in res.per_pool.items():
            logger.info("  %-10s %8.4f %8.4f %8.4f  [%.4f, %.4f]   %s", code, st["p"][0], st["c2"][0], st["rho"][0],
                        st["rho"][1], st["rho"][2], defs[code])
        for name, (e, lo, hi) in res.tasks.items():
            logger.info("  task %-22s rho %.4f [%.4f, %.4f]", name, e, lo, hi)
    m, t = res.mean, res.t
    logger.info("  mean rho (%d tasks) %.4f  percentile [%.4f, %.4f] low %s mod %s | t(%d) [%.4f, %.4f] low %s mod %s"
                "  (sd %.4f; replicates %d of %d)", res.k, m[0], m[1], m[2], yn(m[1], m[2], LOW), yn(m[1], m[2], MOD),
                res.k - 1, t[1], t[2], yn(t[1], t[2], LOW), yn(t[1], t[2], MOD), t[3], res.n_used, res.n_total)
    logger.info("  gm ratio  %s", "  ".join(f"{lv} {g:.3f} [{a:.3f}, {b:.3f}]" for lv, (g, a, b) in res.gm.items()))


class Checks:
    """Self-check lines starting with OK, BAD or INFO."""

    def __init__(self, strict_iv: bool) -> None:
        self.lines: list[str] = []
        self.strict_iv = strict_iv

    def put(self, ok: bool, text: str, strict: bool = True) -> None:
        """Record one comparison; a failed non-strict comparison is INFO."""
        self.lines.append(f"{'OK  ' if ok else ('BAD ' if strict else 'INFO')} {text}")

    def absd(self, label: str, mine: float, ref: float, tol: float = PT_TOL) -> None:
        """Absolute difference within tol."""
        d = abs(mine - ref)
        self.put(d <= tol, f"{label}: mine {mine:.10g} stored {ref:.10g} |d| {d:.1e} (tol {tol:g})")

    def rel(self, label: str, mine: float, ref: float) -> None:
        """Relative difference within REL_TOL."""
        d = abs(mine - ref)
        self.put(d <= REL_TOL * max(abs(ref), 1e-12), f"{label}: mine {mine:.12g} stored {ref:.12g} |d| {d:.1e}")

    def same10(self, label: str, mine: float, ref: str) -> None:
        """Equal to 10 significant digits (the format of rt.write_csv)."""
        self.put(f"{mine:.10g}" == ref, f"{label}: mine {mine:.10g} stored {ref}", self.strict_iv)

    def near(self, label: str, mine: float, ref: float, strict: bool | None = None) -> None:
        """Interval end within Q_TOL (different seeds or B)."""
        d = abs(mine - ref)
        self.put(d <= Q_TOL, f"{label}: mine {mine:.4f} stored {ref:.4f} |d| {d:.4f}",
                 self.strict_iv if strict is None else strict)

    def n_bad(self) -> int:
        """Number of BAD lines."""
        return sum(x.startswith("BAD") for x in self.lines)


def read_csv(path: Path) -> list[dict[str, str]]:
    """All rows of a CSV file."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def check_v0(ck: Checks, res: Result, lv: dict[tuple[str, str, str], dict[str, str]]) -> None:
    """V0 against level_pooled.csv, and the t interval against numbers_map's formula on the stored rho."""
    for code, st in res.per_pool.items():
        for s in STATS3:
            row = lv[(code, "-", s)]
            ck.rel(f"V0 {code} {s} point vs level_pooled.csv", st[s][0], float(row["est"]))
            ck.same10(f"V0 {code} {s} lo", st[s][1], row["lo"])
            ck.same10(f"V0 {code} {s} hi", st[s][2], row["hi"])
    row = lv[(rlp.SET, "-", "mean_rho")]
    ck.rel("V0 mean_rho point", res.mean[0], float(row["est"]))
    ck.same10("V0 mean_rho lo", res.mean[1], row["lo"])
    ck.same10("V0 mean_rho hi", res.mean[2], row["hi"])
    mine = f"contains_low={int(res.mean[1] <= LOW <= res.mean[2])};contains_mod={int(res.mean[1] <= MOD <= res.mean[2])}"
    ck.put(row["note"].startswith(mine), f"V0 mean_rho flags {mine} vs stored note '{row['note'][:30]}'", ck.strict_iv)
    for level, _ in LEVELS:
        row = lv[(rlp.SET, level, "gm_ratio")]
        ck.rel(f"V0 gm_ratio {level} point", res.gm[level][0], float(row["est"]))
        ck.same10(f"V0 gm_ratio {level} lo", res.gm[level][1], row["lo"])
        ck.same10(f"V0 gm_ratio {level} hi", res.gm[level][2], row["hi"])
    vals = [float(lv[(c, "-", "rho")]["est"]) for c in CODES]
    half = 2.7764451052 * statistics.stdev(vals) / math.sqrt(len(vals))  # numbers_map.py pooled.lowp.t.*
    ck.rel("V0 t interval lo vs numbers_map formula on stored rho", res.t[1], statistics.fmean(vals) - half)
    ck.rel("V0 t interval hi vs numbers_map formula on stored rho", res.t[2], statistics.fmean(vals) + half)


def items_only_iv(m: rt.Mat, seed: int, B: int) -> dict[str, tuple[float, float]]:
    """Items-only (whole-cluster) percentile intervals of p, c2, rho, as review_updates block F draws them."""
    W, V = rt.boot_weights(m, "items", B, np.random.default_rng(seed))
    out = rt.side(m.X, m.Y, V, W, np.ones(m.X.shape[0], dtype=bool))
    return {s: rt.summarise(x)[:2] for s, x in zip(STATS3, out)}


def summary_table(results: list[Result]) -> None:
    """The human-readable tables at the end of the log."""
    logger.info("== summary: mean rho over tasks with the percentile interval of the replicate means and the t "
                "interval (L = contains 0.05, M = contains 1/7), and geometric-mean ratios (p + rho_L(1-p))/c2")
    logger.info("%-4s %-36s %2s %7s %-18s %-3s %-3s | %-18s %-3s %-3s | %-21s %-21s %-21s", "var", "set", "k", "mean",
                "percentile 95%", "L", "M", "t interval", "L", "M", "zero", "low (0.05)", "mod (1/7)")
    for r in results:
        m, t = r.mean, r.t
        label = VARIANT_TITLE[r.variant] if r.set_name == r.variant else r.set_name
        logger.info("%-4s %-36s %2d %7.4f [%.4f, %.4f]  %-3s %-3s | [%.4f, %.4f]  %-3s %-3s | %s", r.variant, label,
                    r.k, m[0], m[1], m[2], yn(m[1], m[2], LOW), yn(m[1], m[2], MOD), t[1], t[2],
                    yn(t[1], t[2], LOW), yn(t[1], t[2], MOD),
                    " ".join(f"{g:.3f} [{a:.3f}, {b:.3f}]" for g, a, b in (r.gm[x] for x, _ in LEVELS)))
    logger.info("== per-pool rho by variant (point; 95% two-way percentile interval)")
    logger.info("%-4s %s", "var", " ".join(f"{c:<24}" for c in CODES))
    for r in results:
        if r.variant == "V6":
            continue
        logger.info("%-4s %s", r.variant, " ".join(
            f"{r.per_pool[c]['rho'][0]:.4f} [{r.per_pool[c]['rho'][1]:.3f},{r.per_pool[c]['rho'][2]:.3f}]".ljust(24)
            for c in CODES))


def specs_v1(data: dict[str, rd.Items], base: dict[str, rt.Mat], D: np.ndarray, Xd: np.ndarray, Yd: np.ndarray,
             B: int, ck: Checks) -> tuple[list[Spec], dict[str, rt.Mat]]:
    """V1: no-value answers out of the denominator where the data have a no-value category."""
    out: list[Spec] = []
    mats: dict[str, rt.Mat] = {}
    for code in ("latenta", "latentb", "footwear"):
        ds, md = SPEC[code]
        c = tw_cell(ds, md, "COMP")
        m = rt.build_matrix(data[ds], c)
        mats[code] = m
        ex = "+".join(sorted(c.excl))
        n_ex = sum(1 for _, t, lst in data[ds].values() if t == c.truth for _, cat in lst if cat in c.excl)
        out.append(forensic_spec(code, m, f"{ds}/{md}/COMP: {ex} answers out of the denominator", True, B))
        logger.info("V1 %-9s %s/%s/COMP: %d %s answers on items of truth %d; %s (PRES: %s)", code, ds, md, n_ex, ex,
                    c.truth, describe(m), describe(base[code]))
    cats = sorted({cat for _, _, lst in data["blood"].values() for _, cat in lst})
    ck.put(cats == ["D", "E", "I"], f"V1 bloodmiss unchanged: answer categories in the loaded blood data {cats} "
                                    f"(definitive / inconclusive / excluded; no no-value category)")
    out.append(forensic_spec("bloodmiss", base["bloodmiss"], "unchanged: blood answers are D/I/E, no no-value "
                                                             "category", False, B))
    vals = sorted(set(np.unique(D).tolist()))
    ck.put(vals == [0.0, 1.0], f"V1 dermmiss unchanged: decision values in the dermoscopy sheet {vals} "
                               f"(r1_derm.load rejects anything else)")
    out.append(derm_spec(Xd, Yd, "unchanged: dermoscopy decisions are 0/1 only, no no-value answer", False, B))
    return out, mats


def specs_v2(data: dict[str, rd.Items], D: np.ndarray, Xd: np.ndarray, Yd: np.ndarray, B: int,
             ck: Checks) -> list[Spec]:
    """V2: rule B with the C_narrow correct set for the four forensic pools."""
    out: list[Spec] = []
    for code in CODES[:4]:
        ds, md = SPEC[code]
        sp, m, M = rule_b_spec(code, data[ds], f"{ds}/{md}/PRES rule B: a miss = second answer not in C", B)
        out.append(sp)
        logger.info("V2 %-9s %s; answers not in C %d; %s", code, describe(m), int(M.sum()), sp.defn)
    vals = sorted(set(np.unique(D).tolist()))
    ck.put(vals == [0.0, 1.0], f"V2 dermmiss unchanged: decision values {vals} on {D.size} readings, no "
                               f"inconclusive category, so rule B (not a correct melanoma call) = rule A")
    out.append(derm_spec(Xd, Yd, "unchanged: two answer categories (decision 0/1), rule B = rule A", False, B))
    return out


def specs_v3(data: dict[str, rd.Items], base: dict[str, rt.Mat], D: np.ndarray, Xd: np.ndarray, Yd: np.ndarray,
             B: int, ck: Checks) -> tuple[list[Spec], dict[str, rt.Mat]]:
    """V3: complete examiners only (block F) for latent2025, footwear, blood."""
    per = answers_per_person(data["fbi"])
    med = float(np.median(list(per.values())))
    n_comp = sum(v >= 0.9 * med for v in per.values())
    ck.put(n_comp == len(per), f"V3 latenta unchanged: fbi examiners with answers >= {0.9 * med:g} (0.9 x median "
                               f"{med:g}): {n_comp} of {len(per)}; fewest answers {min(per.values())}")
    out = [forensic_spec("latenta", base["latenta"], f"unchanged: every fbi examiner is complete ({n_comp} of "
                                                     f"{len(per)} with answers >= {0.9 * med:g})", False, B)]
    mats: dict[str, rt.Mat] = {}
    for code in ("latentb", "footwear", "bloodmiss"):
        ds, md = SPEC[code]
        m, info = complete_matrix(data[ds], tw_cell(ds, md, "PRES"))
        mats[code] = m
        out.append(forensic_spec(code, m, f"{ds}/{md}/PRES complete examiners only ({int(info['complete'])} of "
                                          f"{int(info['examiners'])} with answers >= {info['threshold']:g}), items with "
                                          f">= 2 of their answers", True, B))
        logger.info("V3 %-9s threshold %g: complete %d of %d examiners; %s; items with exactly 2 answers %d "
                    "(PRES: %s)", code, info["threshold"], int(info["complete"]), int(info["examiners"]),
                    describe(m), int(info["items_n2"]), describe(base[code]))
    ck.put(bool(np.isfinite(D).all()), f"V3 dermmiss unchanged: decision matrix {D.shape[0]} lesions x {D.shape[1]} "
                                       f"readers with no missing cell, every reader read every lesion")
    out.append(derm_spec(Xd, Yd, f"unchanged: complete design ({D.shape[1]} readers x {D.shape[0]} lesions)", False,
                         B))
    return out, mats


def specs_v4(base: dict[str, rt.Mat], Xd: np.ndarray, Yd: np.ndarray,
             B: int) -> tuple[list[Spec], dict[str, list[float]]]:
    """V4: all ordered pairs pooled in every pool."""
    gaps: dict[str, list[float]] = {c: [] for c in CODES}
    out = [pooled_spec(c, base[c], f"{NAME[c]}/PRES, all ordered pairs pooled", B, gaps[c]) for c in CODES[:4]]
    out.append(derm_spec(Xd, Yd, "derm_kurvers2016/miss, all ordered pairs pooled (complete design: equal to the "
                                 "item-weighted value)", True, B, est=pair_pooled(Xd, Yd, gaps["dermmiss"])))
    return out, gaps


def check_v1(ck: Checks, pools: dict[str, dict[str, rlp.Pool]], res: Result,
             tw: dict[tuple[str, str, str], dict[str, str]], pol: dict[tuple[str, str, str, str], dict[str, str]],
             mats: dict[str, rt.Mat]) -> None:
    """V1 against twoway_r1.csv COMP rows and policy_twoway.csv footwear COMP rule-A values."""
    for code in ("latenta", "latentb", "footwear"):
        ds, md = SPEC[code]
        pl, m = pools["V1"][code], mats[code]
        if code == "footwear":
            r, src, keys = pol[(ds, md, "COMP", "C_narrow")], "policy_twoway.csv", ("pA", "cA", "rhoA")
        else:
            r, src, keys = tw[(ds, md, "COMP")], "twoway_r1.csv", STATS3
        for s, key in zip(STATS3, keys):
            ck.absd(f"V1 {code} {s} vs {src} {ds}/{md}/COMP {key}", pl.point[s], float(r[key]))
        for s, v in (("n_items", m.X.shape[0]), ("n_resp", int(m.X.sum())), ("n_err", int(m.Y.sum()))):
            ck.put(str(v) == r[s], f"V1 {code} {s} {v} vs {src} {r[s]}")
        lo, hi = res.per_pool[code]["rho"][1:]
        for e, mine in (("lo", lo), ("hi", hi)):
            ck.near(f"V1 {code} rho two-way {e} vs {src} {keys[2]}_twoway_{e} (B {r['boot']})", mine,
                    float(r[f"{keys[2]}_twoway_{e}"]))


def check_v2(ck: Checks, pools: dict[str, dict[str, rlp.Pool]], res: Result,
             pol: dict[tuple[str, str, str, str], dict[str, str]]) -> None:
    """V2 against policy_twoway.csv rule-B values (C_narrow)."""
    for code in CODES[:4]:
        ds, md = SPEC[code]
        r = pol[(ds, md, "PRES", "C_narrow")]
        for s, key in zip(STATS3, ("pB", "cB", "rhoB")):
            ck.absd(f"V2 {code} {s} vs policy_twoway.csv {key} (C_narrow)", pools["V2"][code].point[s], float(r[key]))
        for e, mine in zip(("lo", "hi"), res.per_pool[code]["rho"][1:]):
            ck.near(f"V2 {code} rho two-way {e} vs policy_twoway.csv rhoB_twoway_{e} (B {r['boot']})", mine,
                    float(r[f"rhoB_twoway_{e}"]))


def check_v3(ck: Checks, pools: dict[str, dict[str, rlp.Pool]], rev: dict[tuple[str, str, str], dict[str, str]],
             rev_boot: int, mats: dict[str, rt.Mat]) -> None:
    """V3 against review_updates.csv block F 'complete', its counts and its items-only interval."""
    for code, m in mats.items():
        name = NAME[code]
        for s in STATS3:
            ck.absd(f"V3 {code} {s} vs review_updates.csv F complete|{s}", pools["V3"][code].point[s],
                    float(rev[("F", name, f"complete|{s}")]["est"]))
        for s, v in (("n_persons", m.X.shape[1]), ("n_items", m.X.shape[0]), ("n_resp", int(m.X.sum())),
                     ("n_err", int(m.Y.sum()))):
            ref = float(rev[("F", name, f"complete|{s}")]["est"])
            ck.put(v == ref, f"V3 {code} {s} {v} vs review_updates.csv F complete|{s} {ref:g}")
        seed = rt.seed_of("r1_review_updates", "F", name, "complete")
        iv = items_only_iv(m, seed, rev_boot)
        for s in STATS3:
            r = rev[("F", name, f"complete|{s}")]
            for e, mine, ref in (("lo", iv[s][0], r["lo"]), ("hi", iv[s][1], r["hi"])):
                ck.near(f"V3 {code} {s} items-only {e} redrawn with block F's seed {seed} and B {rev_boot} "
                        f"(6 digits {'equal' if f'{mine:.6g}' == ref else 'differ'})", mine, float(ref), strict=True)


def check_v4(ck: Checks, pools: dict[str, dict[str, rlp.Pool]], res: Result,
             rev: dict[tuple[str, str, str], dict[str, str]], dref: dict[str, dict[str, str]],
             gaps: dict[str, list[float]]) -> None:
    """V4 against review_updates.csv block D and derm_r1.csv rho_pool."""
    for code in CODES[:4]:
        for s in STATS3:
            ck.absd(f"V4 {code} {s} vs review_updates.csv D {s}_pool", pools["V4"][code].point[s],
                    float(rev[("D", NAME[code], f"{s}_pool")]["est"]))
    dm, r = pools["V4"]["dermmiss"], dref["miss"]
    for s, key in (("c2", "c2_pool"), ("rho", "rho_pool")):
        ck.absd(f"V4 dermmiss {s} vs derm_r1.csv {key}", dm.point[s], float(r[key]))
    for e, mine in zip(("lo", "hi"), res.per_pool["dermmiss"]["rho"][1:]):
        ck.near(f"V4 dermmiss rho two-way {e} vs derm_r1.csv rho_pool_twoway_{e} (B {r['boot']})", mine,
                float(r[f"rho_pool_twoway_{e}"]))
    for s in STATS3:
        ck.absd(f"V4 dermmiss {s} equals the item-weighted V0 value (complete design)", dm.point[s],
                pools["V0"]["dermmiss"].point[s], tol=1e-12)
    for code in CODES:
        g = max(gaps[code])
        ck.put(g <= 1e-12, f"V4 {code} (c2_pool - p)/(1 - p) = rho_pool of r1_derm.estimates: max |gap| {g:.1e} "
                           f"over the point and the replicates")


def check_v6_unchanged(ck: Checks, results: list[Result], lv: dict[tuple[str, str, str], dict[str, str]],
                       pools: dict[str, dict[str, rlp.Pool]], specs: dict[str, list[Spec]]) -> None:
    """V6 against the level_pooled.csv minus_* rows; unchanged pools of V1-V5 equal V0."""
    for r in results:
        if r.variant != "V6":
            continue
        code = r.set_name.removeprefix("V6_minus_")
        row = lv[(f"{rlp.SET}_minus_{code}", "-", "mean_rho")]
        ck.rel(f"V6 minus {code} mean_rho point vs level_pooled.csv", r.mean[0], float(row["est"]))
        ck.same10(f"V6 minus {code} mean_rho lo", r.mean[1], row["lo"])
        ck.same10(f"V6 minus {code} mean_rho hi", r.mean[2], row["hi"])
    for v, sl in specs.items():
        for sp in sl:
            if not sp.changed:
                for s in STATS3:
                    ck.absd(f"{v} {sp.code} unchanged: {s} equals V0", pools[v][sp.code].point[s],
                            pools["V0"][sp.code].point[s], tol=1e-12)


def read_boot(path: Path) -> int:
    """B from the first line of a log ('... boot N; ...').

    Raises:
        ValueError: if the first line has no 'boot N'.
    """
    with open(path, encoding="utf-8") as fh:
        head = fh.readline()
    mt = re.search(r"\bboot (\d+)", head)
    if mt is None:
        raise ValueError(f"{path}: no 'boot N' in the first line")
    return int(mt.group(1))


def main() -> None:
    """Draw every variant, run the self-checks, write sens5.csv (only without BAD) and sens5.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--fbi", "--footwear", "--blood", "--latent2025", "--derm", "--ref-level", "--ref-twoway",
              "--ref-policy", "--ref-review", "--ref-review-log", "--ref-derm", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=MAIN_B)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "sens5.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    t0 = time.time()
    B = args.boot
    logger.info("r1_sens5.py; python %s; numpy %s; scipy %s; threads %s; boot %d; %s", sys.version.split()[0],
                np.__version__, scipy.__version__,
                ",".join(f"{v}={os.environ.get(v)}" for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                                               "OMP_NUM_THREADS")), B, time.strftime("%Y-%m-%d %H:%M:%S"))
    ck = Checks(strict_iv=B == MAIN_B)
    if B != MAIN_B:
        logger.info("boot %d is not %d: V0 intervals cannot equal level_pooled.csv; interval comparisons that depend "
                    "on this run's B are INFO only (smoke run)", B, MAIN_B)
    data = {"fbi": rd.load_fbi(str(args.fbi)), "footwear": rd.load_footwear(str(args.footwear)),
            "blood": rd.load_blood(str(args.blood)), "latent2025": rp.load_2025(args.latent2025)}
    D, truth = rdm.load(args.derm)
    Xd, Yd = derm_xy(D, truth, "miss")
    base = {c: rt.build_matrix(data[ds], tw_cell(ds, md, "PRES")) for c, (ds, md) in SPEC.items() if ds != DERM}

    logger.info("== V0 %s: r1_level_pooled.forensic_pool / derm_pool", VARIANT_TITLE["V0"])
    pools: dict[str, dict[str, rlp.Pool]] = {"V0": {
        c: (rlp.derm_pool(c, ds, md, args.derm, B) if ds == DERM else rlp.forensic_pool(c, ds, md, data, B))
        for c, ds, md in rlp.POOLS}}
    defs = {"V0": {c: f"{NAME[c]}/PRES (main analysis)" for c in CODES}}
    specs: dict[str, list[Spec]] = {}
    logger.info("== definitions of V1-V5")
    specs["V1"], v1_mats = specs_v1(data, base, D, Xd, Yd, B, ck)
    specs["V2"] = specs_v2(data, D, Xd, Yd, B, ck)
    specs["V3"], v3_mats = specs_v3(data, base, D, Xd, Yd, B, ck)
    specs["V4"], gaps = specs_v4(base, Xd, Yd, B)
    specs["V5"] = [forensic_spec(c, base[c], f"{NAME[c]}/PRES (V0 definition)", False, B) for c in CODES[:4]]
    specs["V5"].append(derm_spec(Xd, Yd, "derm_kurvers2016/miss/PRES (V0 definition)", False, B))
    for v, sl in specs.items():
        if [sp.code for sp in sl] != list(CODES):
            raise AssertionError(f"{v}: pools out of order")
        pools[v] = {sp.code: make_pool(sp, rt.seed_of("r1_sens5", v, sp.dataset, sp.mode), B) for sp in sl}
        defs[v] = {sp.code: sp.defn for sp in sl}

    results: list[Result] = []
    rows: list[dict[str, object]] = []
    fin0 = np.ones(B, dtype=bool)
    for v in ("V0", "V1", "V2", "V3", "V4", "V5"):
        res, fin = combine(v, v, [pools[v][c] for c in CODES], V5_GROUPS if v == "V5" else SINGLE)
        fin0 = fin if v == "V0" else fin0
        results.append(res)
        rows += result_rows(res, defs[v], {c: pools[v][c].seed for c in CODES}, B, True)
        logger.info("== %s %s", v, VARIANT_TITLE[v])
        log_result(res, defs[v])
    logger.info("== V6 %s (V0 replicates and V0's finite mask; per-pool values are those of V0)", VARIANT_TITLE["V6"])
    for code in CODES:
        keep = [pools["V0"][c] for c in CODES if c != code]
        res, _ = combine("V6", f"V6_minus_{code}", keep, [[j] for j in range(len(keep))], fin0)
        results.append(res)
        rows += result_rows(res, {}, {}, B, False)
        logger.info("-- minus %s", code)
        log_result(res, {})

    lv = {(r["set"], r["level"], r["stat"]): r for r in read_csv(args.ref_level)}
    tw = {(r["dataset"], r["mode"], r["denom"]): r for r in read_csv(args.ref_twoway)}
    pol = {(r["dataset"], r["mode"], r["denom"], r["correct_set"]): r for r in read_csv(args.ref_policy)}
    rev = {(r["block"], r["dataset"], r["stat"]): r for r in read_csv(args.ref_review)}
    dref = {r["mode"]: r for r in read_csv(args.ref_derm)}
    by_v = {r.variant: r for r in results if r.set_name == r.variant}
    check_v0(ck, by_v["V0"], lv)
    check_v1(ck, pools, by_v["V1"], tw, pol, v1_mats)
    check_v2(ck, pools, by_v["V2"], pol)
    check_v3(ck, pools, rev, read_boot(args.ref_review_log), v3_mats)
    check_v4(ck, pools, by_v["V4"], rev, dref, gaps)
    check_v6_unchanged(ck, results, lv, pools, specs)
    n_bad = ck.n_bad()
    n_info = sum(x.startswith("INFO") for x in ck.lines)
    logger.info("== self-checks (%d, %d BAD, %d INFO)", len(ck.lines), n_bad, n_info)
    for x in ck.lines:
        logger.info("  %s", x)
    summary_table(results)
    if n_bad:
        logger.info("FAILED: %d self-checks BAD; sens5.csv not written (%.1f s)", n_bad, time.time() - t0)
        raise SystemExit(f"{n_bad} checks failed")
    rt.write_csv(args.out / "sens5.csv", rows)
    logger.info("wrote sens5.csv (%d rows) in %.1f s; DONE", len(rows), time.time() - t0)


if __name__ == "__main__":
    main()
