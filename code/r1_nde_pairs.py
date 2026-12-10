"""Have Cracks (Lewis et al. 1978) cell matrix: same-base vs different-base pairs, and cross-method pairs.

Input: havecracks_matrix.csv (one row per technician x flaw cell; value 1 = detected, 0 = inspected and missed,
blank = not inspected); row attributes (asterisk, sample, flaw_id) from havecracks_rowtotals_m.csv, where rows with a
blank k or n are not used; method labels from havecracks_datasets.csv. Only misses on confirmed cracks (asterisk 0,
error = a 0 cell), flaws with n_i >= 3 inspections in the matrix.

(A) Same base vs different base, each miss pool. A person is a tech_id within a figure (a tech_id containing '?'
is a person of its own per column; two columns with one tech_id are one person and are never paired); persons
whose base is not two digits are left out (count in the note). For flaw i, ordered pairs of two different persons
who both inspected it are split into same base (N_s,i pairs, M_s,i both missed, F_s,i first missed) and different
base (N_d,i, M_d,i, F_d,i). Flaw-weighted over flaws with N > 0: e2 = mean M/N, p = mean F/N, c2 = e2/p,
rho = (c2 - p)/(1 - p); diff = rho_s - rho_d. Pair-pooled: c2 = sum M/sum F, p = sum F/sum N. Interval: two-way
bootstrap (multinomial weights w_i over flaws and v_p over persons, pair weight v_p v_q, copies of one person never
paired, as r1_twoway.side), 95 % percentile; rho_s, rho_d and diff on the same draws. Pools with fewer than 30
same-base ordered pairs: counts only.

(B) Cross-method pairs within a sample (combinations as r1_nde section 4; flaws matched by row and flaw_id as
r1_nde.cross_block). Per flaw, pairs (a in method 1, b in method 2) who both inspected it: e12 = share both missed,
p1 (p2) = share whose method-1 (method-2) member missed; within-method e1, e2 over ordered pairs of distinct
columns and p1w = mean m1/n1 as in cross_block. Stats as cross_block: p1, p2, P2|1 = e12/p1, P1|2 = e12/p2,
rho_x12, rho_x21, phi = (e12 - p1 p2)/sqrt(p1 q1 p2 q2), rho1, rho2 (from e1, e2, p1w, p2w), r = phi/sqrt(rho1 rho2).
Pair sets: all (equals cross_block fed with the matrix row totals; checked to 1e-9) and excl (pairs whose two
tech_ids are equal dropped; ids with '?' pair with everybody). Intervals: flaw bootstrap (main) and two-way (flaws,
method-1 columns, method-2 columns) for phi; all and excl on the same draws, so excl - all has a paired interval.
The two-way rows (cross_all_twoway, cross_excl_twoway) also carry rho1, rho2 and r of the same
two-way draws (r undefined, rho1 or rho2 <= 0, in the share of draws given in the note).

Self-checks: A all-pairs on columns vs r1_nde.item_terms of the matrix row totals; brute-force loops over cell pairs
(unit weights and one random integer-weight draw) vs the vectorised counts of A and B; B all vs cross_block.
Seeds: zlib.crc32("r1_nde_pairs|<analysis>|<dataset or d1xd2>|<scheme>") % 2**32. No technician id is written.

Run (from spike/; --boot 200 for the smoke run):
    /bin/bash -c \
      'uv run --no-project --python \
      cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with scipy==1.18.1 python -I r1_nde_pairs.py \
      --matrix ../data/nde/havecracks_matrix.csv --rows ../data/nde/havecracks_rowtotals_m.csv \
      --datasets ../data/nde/havecracks_datasets.csv --out nde_pairs.csv --log nde_pairs.log --boot 2000'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ next to the imported script

import argparse
import csv
import itertools
import logging
import os
import platform
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one core

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_nde as rn  # imported, not modified

LOG = logging.getLogger(__name__)
B_DEFAULT = 2000
MIN_N = 3
MIN_PAIRS_S = 30
TOL = 1e-9
CROSS_STATS = ("p1", "p2", "P2|1", "P1|2", "rho_x12", "rho_x21", "phi", "rho1", "rho2", "r")
BASE_RE = re.compile(r"\d\d")


def seed_of(analysis: str, dataset: str, scheme: str) -> int:
    """Seed from the analysis, data set (or d1xd2) and scheme (never Python hash())."""
    return zlib.crc32(f"r1_nde_pairs|{analysis}|{dataset}|{scheme}".encode()) % 2**32


def norm_id(s: str) -> str:
    """Flaw id compared as in r1_nde.cross_block (lower case, no white space)."""
    return "".join(s.lower().split())


def person_key(tech: str, col: int) -> str:
    """Person of a column: the tech_id, or a per-column key when the id contains '?'."""
    return f"?col{col}" if "?" in tech else tech


@dataclass(frozen=True)
class Pool:
    """Confirmed cracks (n_i >= 3) of one data set with its cell matrix by column; ids stay in memory."""

    dataset: str
    figure: str
    sample: str
    items: tuple[rn.Item, ...]
    X: np.ndarray  # (I, C) 1 = inspected
    Y: np.ndarray  # (I, C) 1 = missed
    tech: tuple[str, ...]
    base: tuple[str, ...]


@dataclass
class Out:
    """Collector for the long output table."""

    rows: list[dict[str, object]] = field(default_factory=list)

    def add(self, analysis: str, dataset: str, stat: str, est: float, lo: float = float("nan"),
            hi: float = float("nan"), n_items: int = 0, n_pairs: float = 0, note: str = "") -> None:
        """Append one statistic."""
        self.rows.append({"analysis": analysis, "dataset": dataset, "stat": stat, "est": float(est), "lo": lo,
                          "hi": hi, "n_items": int(n_items), "n_pairs": round(n_pairs), "note": note})


def to_float(s: str) -> float:
    """Parse a size field; NaN when blank or not a number."""
    try:
        return float(s)
    except ValueError:
        return float("nan")


def load(matrix: Path, rows: Path) -> tuple[list[str], dict[str, Pool], Counter]:
    """Read the cell matrix and the row attributes and build the miss pools.

    Args:
        matrix: havecracks_matrix.csv.
        rows: havecracks_rowtotals_m.csv (attributes only; its k and n decide which rows are used).

    Returns:
        Data set order (first appearance in the row totals, as r1_nde), pools by data set, bookkeeping counts.

    Raises:
        ValueError: on an unknown cell value, a duplicate cell, ids that change within a column or a data set
            that differs between the two files.
    """
    attr: dict[tuple[str, int], dict[str, str]] = {}
    order: list[str] = []
    with open(rows, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            attr[(r["figure"], int(r["row"]))] = r
            if r["k"] and r["n"] and r["dataset"] not in order:
                order.append(r["dataset"])
    cell: dict[str, dict[tuple[int, tuple[int, int]], str]] = defaultdict(dict)
    col_id: dict[tuple[str, tuple[int, int]], tuple[str, str]] = {}
    cnt: Counter = Counter()
    seen_rows: set[tuple[str, int]] = set()
    with open(matrix, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            # a column is (pdf_page, col): col restarts on every page of a figure
            fg, c, rw, v = r["figure"], (int(r["pdf_page"]), int(r["col"])), int(r["row"]), r["value"].strip()
            if v not in ("0", "1", ""):
                raise ValueError(f"unknown cell value in figure {fg}, row {rw}")
            if (rw, c) in cell[fg]:
                raise ValueError(f"duplicate cell in figure {fg}, row {rw}")
            cell[fg][(rw, c)] = v
            ident = (r["tech_id"].strip(), r["base"].strip())
            if col_id.setdefault((fg, c), ident) != ident:
                raise ValueError(f"column ids change within figure {fg}")
            a = attr.get((fg, rw))
            if (fg, rw) in seen_rows:
                continue
            seen_rows.add((fg, rw))
            if a is None:
                cnt["matrix rows not in row totals"] += 1
            elif a["dataset"] != r["dataset"]:
                raise ValueError(f"data set differs for figure {fg}, row {rw}")
            elif norm_id(a["flaw_id"]) != norm_id(r["flaw_id"]):
                cnt["matrix rows whose flaw_id differs from the row totals"] += 1
    pools: dict[str, Pool] = {}
    for ds in order:
        keys = sorted((k for k, a in attr.items() if a["dataset"] == ds), key=lambda k: k[1])
        fg = keys[0][0]
        cols = sorted(c for f, c in col_id if f == fg)
        sel: list[tuple[int, dict[str, str], list[str]]] = []
        for _, rw in keys:
            a = attr[(fg, rw)]
            if a["asterisk"] != "0":
                continue
            if not a["k"] or not a["n"]:
                cnt["confirmed rows with blank k or n in the row totals (not used)"] += 1
                continue
            vals = [cell[fg].get((rw, c), "") for c in cols]
            n = sum(v != "" for v in vals)
            if n == 0:
                cnt["confirmed rows absent from the matrix"] += 1
            elif n < MIN_N:
                cnt[f"confirmed rows with n < {MIN_N} in the matrix"] += 1
            else:
                sel.append((rw, a, vals))
        if not sel:
            continue
        X = np.array([[v != "" for v in vals] for _, _, vals in sel], dtype=float)
        Y = np.array([[v == "0" for v in vals] for _, _, vals in sel], dtype=float)
        items = tuple(rn.Item(fg, ds, a["sample"], a["operation"], rw, a["flaw_id"], 0, to_float(a["flaw_size_in"]),
                              int(X[i].sum() - Y[i].sum()), int(X[i].sum()), a["status"])
                      for i, (rw, a, _) in enumerate(sel))
        pools[ds] = Pool(ds, fg, sel[0][1]["sample"], items, X, Y, tuple(col_id[(fg, c)][0] for c in cols),
                         tuple(col_id[(fg, c)][1] for c in cols))
    return order, pools, cnt


def ci(v: np.ndarray) -> tuple[float, float]:
    """Percentile 95 % interval over finite replicates (r1_nde.ci)."""
    return rn.ci(np.asarray(v, dtype=float))


# ---------------------------------------------------------------- (A) same base vs different base

@dataclass(frozen=True)
class Persons:
    """Person-level matrices of one pool (two-digit bases only); keys stay in memory."""

    X: np.ndarray  # (I, P) inspections, can be 2 for one tech_id in two columns
    Y: np.ndarray  # (I, P) misses
    group: np.ndarray  # (P,) base index
    keys: tuple[str, ...]
    counts: dict[str, float]


def persons_a(pool: Pool) -> Persons:
    """Aggregate the active columns of a pool to persons with a two-digit base.

    Raises:
        ValueError: when one person has two different bases.
    """
    active = pool.X.sum(axis=0) > 0
    cols: dict[str, list[int]] = defaultdict(list)
    unknown: set[str] = set()
    for c, (t, b) in enumerate(zip(pool.tech, pool.base)):
        if not active[c]:
            continue
        k = person_key(t, c)
        if BASE_RE.fullmatch(b):
            cols[k].append(c)
        else:
            unknown.add(k)
    keys = tuple(sorted(cols))
    if len(keys) < 2:
        raise ValueError(f"{pool.dataset}: fewer than two persons with a base")
    bases = []
    for k in keys:
        bs = {pool.base[c] for c in cols[k]}
        if len(bs) != 1:
            raise ValueError(f"{pool.dataset}: one person with two bases")
        bases.append(bs.pop())
    X = np.stack([pool.X[:, cols[k]].sum(axis=1) for k in keys], axis=1)
    Y = np.stack([pool.Y[:, cols[k]].sum(axis=1) for k in keys], axis=1)
    _, g = np.unique(np.array(bases), return_inverse=True)
    sizes = np.bincount(g)
    counts = {"n_persons": len(keys), "n_unknown_base": len(unknown), "n_bases": len(sizes),
              "base_size_median": float(np.median(sizes)), "base_size_max": int(sizes.max()),
              "n_bases_ge2": int((sizes >= 2).sum()), "n_multi_col_persons": sum(len(v) > 1 for v in cols.values())}
    return Persons(X, Y, g, keys, counts)


def pair_counts(Xp: np.ndarray, Yp: np.ndarray, group: np.ndarray,
                V: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Weighted ordered pairs of different persons per flaw: (N, M, F), each (B, I), for all/same/diff base.

    Args:
        Xp, Yp: (I, P) person-level inspections and misses.
        group: (P,) base index.
        V: (B, P) person weights.
    """
    def agg(Xs: np.ndarray, Ys: np.ndarray, Vs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        V2 = Vs * Vs
        sx, sy = Vs @ Xs.T, Vs @ Ys.T
        return sx * sx - V2 @ (Xs * Xs).T, sy * sy - V2 @ (Ys * Ys).T, sy * sx - V2 @ (Ys * Xs).T

    tot = agg(Xp, Yp, V)
    same = [np.zeros_like(tot[0]) for _ in range(3)]
    for g in np.unique(group):
        s = group == g
        for j, a in enumerate(agg(Xp[:, s], Yp[:, s], V[:, s])):
            same[j] += a
    return {"all": tot, "same": tuple(same), "diff": tuple(t - s for t, s in zip(tot, same))}


def moments(N: np.ndarray, M: np.ndarray, F: np.ndarray, W: np.ndarray) -> dict[str, np.ndarray]:
    """Flaw-weighted p = mean F/N, e2 = mean M/N over flaws with N > 0; c2 and rho. Shapes (B,)."""
    ok = N > 0.5
    w = W * ok
    sw = w.sum(axis=1)
    safe = np.where(ok, N, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = (w * np.where(ok, F / safe, 0.0)).sum(axis=1) / sw
        e2 = (w * np.where(ok, M / safe, 0.0)).sum(axis=1) / sw
        c2 = e2 / p
        return {"p": p, "e2": e2, "c2": c2, "rho": (c2 - p) / (1 - p)}


def pooled(N: np.ndarray, M: np.ndarray, F: np.ndarray) -> dict[str, float]:
    """Pair-pooled c2 = sum M/sum F, p = sum F/sum N, rho."""
    sn, sm, sf = float(N.sum()), float(M.sum()), float(F.sum())
    if sn <= 0 or sf <= 0:
        return {"p": float("nan"), "c2": float("nan"), "rho": float("nan")}
    p, c2 = sf / sn, sm / sf
    return {"p": p, "c2": c2, "rho": (c2 - p) / (1 - p)}


def brute_a(pool: Pool, vmap: dict[str, float]) -> np.ndarray:
    """Loop over ordered column pairs: per-flaw N, M, F of same-base then different-base pairs, shape (6, I)."""
    I, C = pool.X.shape
    keys = [person_key(t, c) for c, t in enumerate(pool.tech)]
    use = [k in vmap for k in keys]
    res = np.zeros((6, I))
    for i in range(I):
        for a in range(C):
            if not (use[a] and pool.X[i, a]):
                continue
            for c in range(C):
                if not (use[c] and pool.X[i, c]) or keys[c] == keys[a]:
                    continue
                w = vmap[keys[a]] * vmap[keys[c]]
                s = 0 if pool.base[a] == pool.base[c] else 3
                res[s, i] += w
                res[s + 1, i] += w * pool.Y[i, a] * pool.Y[i, c]
                res[s + 2, i] += w * pool.Y[i, a]
    return res


def base_block(out: Out, pool: Pool, b: int, checks: list[tuple[str, str, float]]) -> dict[str, object]:
    """Analysis A for one pool: counts, flaw-weighted and pair-pooled rho_s, rho_d, diff; self-checks.

    Returns:
        Summary for the log table.
    """
    ds = pool.dataset
    per = persons_a(pool)
    I, P = per.X.shape
    one_w = np.ones((1, I))
    pc = pair_counts(per.X, per.Y, per.group, np.ones((1, P)))
    v_chk = np.random.default_rng(seed_of("check", ds, "weights")).integers(0, 4, size=P).astype(float)
    for lab, v in (("unit", np.ones(P)), ("weighted", v_chk)):
        vec = pair_counts(per.X, per.Y, per.group, v[None, :])
        vv = np.vstack([vec["same"][j][0] for j in range(3)] + [vec["diff"][j][0] for j in range(3)])
        checks.append((f"A_brute_{lab}", ds, float(np.abs(brute_a(pool, dict(zip(per.keys, v))) - vv).max())))
    cc = pair_counts(pool.X, pool.Y, np.zeros(pool.X.shape[1], dtype=int), np.ones((1, pool.X.shape[1])))
    mc = moments(*cc["all"], one_w)
    ref = rn.derived(*rn.item_terms(*rn.errors(list(pool.items), "miss")).mean(axis=1))
    checks.append(("A_allpairs_vs_rowtotals", ds, float(max(abs(mc["p"][0] - ref["p"]), abs(mc["e2"][0] - ref["E2"]),
                                                            abs(mc["rho"][0] - ref["rho"])))))
    ns, nd, na = pc["same"][0][0], pc["diff"][0][0], pc["all"][0][0]
    npairs = {"same": float(ns.sum()), "diff": float(nd.sum()), "all": float(na.sum())}
    nitems = {"same": int((ns > 0.5).sum()), "diff": int((nd > 0.5).sum()), "all": int((na > 0.5).sum())}
    cnote = (f"persons with a non-two-digit base left out: {per.counts['n_unknown_base']}; "
             f"one tech_id in two columns (one person, never paired): {per.counts['n_multi_col_persons']}")
    for s, v in per.counts.items():
        out.add("base_counts", ds, s, v, n_items=I, note=cnote)
    for k, lab in (("same", "s"), ("diff", "d")):
        out.add("base_counts", ds, f"pairs_{lab}", npairs[k], n_items=nitems[k], n_pairs=npairs[k],
                note="ordered pairs of two different persons who both inspected the flaw, summed over flaws")
    res: dict[str, object] = {"ds": ds, "I": I, **per.counts, "pairs_s": npairs["same"], "pairs_d": npairs["diff"],
                              "items_s": nitems["same"], "reported": npairs["same"] >= MIN_PAIRS_S}
    if not res["reported"]:
        out.add("base_pairs", ds, "rho_s", float("nan"), n_items=nitems["same"], n_pairs=npairs["same"],
                note=f"fewer than {MIN_PAIRS_S} same-base ordered pairs: counts only")
        LOG.info("A %s: %d same-base ordered pairs, counts only", ds, npairs["same"])
        return res
    pt = {k: moments(*pc[k], one_w) for k in pc}
    pl = {k: pooled(*(a[0] for a in pc[k])) for k in pc}
    sd = seed_of("base", ds, "twoway")
    LOG.info("seed base|%s|twoway = %d", ds, sd)
    rng = np.random.default_rng(sd)
    W = rng.multinomial(I, np.full(I, 1 / I), size=b).astype(float)
    V = rng.multinomial(P, np.full(P, 1 / P), size=b).astype(float)
    bt = {k: moments(*v, W) for k, v in pair_counts(per.X, per.Y, per.group, V).items()}
    nf = {k: float(1 - np.isfinite(bt[k]["rho"]).mean()) for k in bt}
    res["nonfinite_s"] = nf["same"]
    for k, lab in (("same", "s"), ("diff", "d"), ("all", "all")):
        note = (f"flaw-weighted; two-way bootstrap (flaws x persons), 95% percentile over finite draws "
                f"(undefined: {nf[k]:.3f}); base not two digits, left out: {per.counts['n_unknown_base']} persons")
        for s in ("rho", "c2", "p", "e2"):
            lo, hi = ci(bt[k][s])
            out.add("base_pairs", ds, f"{s}_{lab}", pt[k][s][0], lo, hi, nitems[k], npairs[k], note)
            res[f"{s}_{lab}"] = (float(pt[k][s][0]), lo, hi)
        out.add("base_pairs_pooled", ds, f"rho_{lab}", pl[k]["rho"], n_items=nitems[k], n_pairs=npairs[k],
                note="pair-pooled: c2 = sum M/sum F, p = sum F/sum N")
        for s in ("c2", "p"):
            out.add("base_pairs_pooled", ds, f"{s}_{lab}", pl[k][s], n_items=nitems[k], n_pairs=npairs[k])
        res[f"pool_{lab}"] = pl[k]["rho"]
    d_bt = bt["same"]["rho"] - bt["diff"]["rho"]
    lo, hi = ci(d_bt)
    res["diff"] = (float(pt["same"]["rho"][0] - pt["diff"]["rho"][0]), lo, hi)
    out.add("base_pairs", ds, "diff", res["diff"][0], lo, hi, nitems["same"], npairs["same"] + npairs["diff"],
            f"rho_s - rho_d, paired two-way bootstrap (undefined: {float(1 - np.isfinite(d_bt).mean()):.3f})")
    res["pool_diff"] = pl["same"]["rho"] - pl["diff"]["rho"]
    out.add("base_pairs_pooled", ds, "diff", res["pool_diff"], n_items=nitems["same"],
            n_pairs=npairs["same"] + npairs["diff"], note="pair-pooled rho_s - rho_d")
    LOG.info("A %s: non-finite replicates: rho_s %.3f, rho_d %.3f", ds, 1 - np.isfinite(bt["same"]["rho"]).mean(),
             1 - np.isfinite(bt["diff"]["rho"]).mean())
    return res


# ---------------------------------------------------------------- (B) cross-method pairs

def common_flaws(p1: Pool, p2: Pool) -> tuple[list[int], list[int], int]:
    """Flaw indices matched by row and flaw_id (as r1_nde.cross_block); also the row matches with another id."""
    b2 = {it.row: j for j, it in enumerate(p2.items)}
    i1: list[int] = []
    i2: list[int] = []
    bad = 0
    for j, it in enumerate(p1.items):
        o = b2.get(it.row)
        if o is None:
            continue
        if norm_id(it.flaw_id) != norm_id(p2.items[o].flaw_id):
            bad += 1
            continue
        i1.append(j)
        i2.append(o)
    return i1, i2, bad


def id_map(t1: list[str], t2: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Column-to-id indicators (C1, T), (C2, T) over the ids (without '?') present in both methods."""
    shared = sorted({t for t in t1 if "?" not in t} & {t for t in t2 if "?" not in t})
    z1 = np.array([[float(t == s) for s in shared] for t in t1]).reshape(len(t1), len(shared))
    z2 = np.array([[float(t == s) for s in shared] for t in t2]).reshape(len(t2), len(shared))
    return z1, z2


def cross_counts(X1: np.ndarray, Y1: np.ndarray, X2: np.ndarray, Y2: np.ndarray, Z1: np.ndarray, Z2: np.ndarray,
                 V1: np.ndarray, V2: np.ndarray) -> dict[str, np.ndarray]:
    """Weighted per-flaw counts (B, I): within-method pairs of distinct columns; cross pairs, all and excl."""
    def within(X: np.ndarray, Y: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, ...]:
        sx, sy, V2_ = V @ X.T, V @ Y.T, V * V
        return sx, sy, sx * sx - V2_ @ X.T, sy * sy - V2_ @ Y.T

    def by_id(A: np.ndarray, V: np.ndarray, Z: np.ndarray) -> np.ndarray:
        return (V[:, None, :] * A[None, :, :]) @ Z  # (B, I, T)

    c: dict[str, np.ndarray] = {}
    c["s1x"], c["s1y"], c["den1"], c["num1"] = within(X1, Y1, V1)
    c["s2x"], c["s2y"], c["den2"], c["num2"] = within(X2, Y2, V2)
    c["N_all"], c["M_all"] = c["s1x"] * c["s2x"], c["s1y"] * c["s2y"]
    c["F1_all"], c["F2_all"] = c["s1y"] * c["s2x"], c["s1x"] * c["s2y"]
    a1x, a1y, a2x, a2y = by_id(X1, V1, Z1), by_id(Y1, V1, Z1), by_id(X2, V2, Z2), by_id(Y2, V2, Z2)
    c["N_ex"] = c["N_all"] - (a1x * a2x).sum(axis=-1)
    c["M_ex"] = c["M_all"] - (a1y * a2y).sum(axis=-1)
    c["F1_ex"] = c["F1_all"] - (a1y * a2x).sum(axis=-1)
    c["F2_ex"] = c["F2_all"] - (a1x * a2y).sum(axis=-1)
    return c


def xstats(p1w: np.ndarray, p2w: np.ndarray, e1: np.ndarray, e2: np.ndarray, p1: np.ndarray, p2: np.ndarray,
           e12: np.ndarray) -> dict[str, np.ndarray]:
    """The cross_block statistics; p1w, p2w within method (for rho1, rho2), p1, p2 over the cross pairs."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = (e1 - p1w * p1w) / (p1w * (1 - p1w))
        r2 = (e2 - p2w * p2w) / (p2w * (1 - p2w))
        phi = (e12 - p1 * p2) / np.sqrt(p1 * (1 - p1) * p2 * (1 - p2))
        c21, c12 = e12 / p1, e12 / p2
        r = np.where((r1 > 0) & (r2 > 0), phi / np.sqrt(np.abs(r1 * r2)), np.nan)
        return {"p1": p1, "p2": p2, "P2|1": c21, "P1|2": c12, "rho_x12": (c21 - p2) / (1 - p2),
                "rho_x21": (c12 - p1) / (1 - p1), "phi": phi, "rho1": r1, "rho2": r2, "r": r}


def cross_stats(c: dict[str, np.ndarray], W: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Flaw-weighted statistics for the all and excl pair sets on the same flaws (both need kept pairs > 0)."""
    ok = (c["den1"] > 0.5) & (c["den2"] > 0.5) & (c["N_ex"] > 0.5)
    w = W * ok
    sw = w.sum(axis=1)

    def mean(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return (w * np.where(ok, num / np.where(ok, den, 1.0), 0.0)).sum(axis=1) / sw

    p1w, p2w = mean(c["s1y"], c["s1x"]), mean(c["s2y"], c["s2x"])
    e1, e2 = mean(c["num1"], c["den1"]), mean(c["num2"], c["den2"])
    res = {}
    for v in ("all", "ex"):
        res[v] = xstats(p1w, p2w, e1, e2, mean(c[f"F1_{v}"], c[f"N_{v}"]), mean(c[f"F2_{v}"], c[f"N_{v}"]),
                        mean(c[f"M_{v}"], c[f"N_{v}"]))
    res["ex"]["phi_margfix"] = xstats(p1w, p2w, e1, e2, p1w, p2w, mean(c["M_ex"], c["N_ex"]))["phi"]
    return res


COUNT_KEYS = ("N_all", "M_all", "F1_all", "F2_all", "N_ex", "M_ex", "F1_ex", "F2_ex", "den1", "num1", "den2", "num2")


def brute_b(X1: np.ndarray, Y1: np.ndarray, X2: np.ndarray, Y2: np.ndarray, t1: list[str], t2: list[str],
            v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Loop over cell pairs: per-flaw counts in COUNT_KEYS order, shape (12, I)."""
    res = np.zeros((12, X1.shape[0]))
    for i in range(X1.shape[0]):
        for a in range(X1.shape[1]):
            if not X1[i, a]:
                continue
            for c in range(X2.shape[1]):
                if not X2[i, c]:
                    continue
                w = v1[a] * v2[c]
                vals = (w, w * Y1[i, a] * Y2[i, c], w * Y1[i, a], w * Y2[i, c])
                same = "?" not in t1[a] and t1[a] == t2[c]
                for j, x in enumerate(vals):
                    res[j, i] += x
                    res[4 + j, i] += 0.0 if same else x
        for X, Y, v, o in ((X1, Y1, v1, 8), (X2, Y2, v2, 10)):
            for a in range(X.shape[1]):
                for c in range(X.shape[1]):
                    if a != c and X[i, a] and X[i, c]:
                        res[o, i] += v[a] * v[c]
                        res[o + 1, i] += v[a] * v[c] * Y[i, a] * Y[i, c]
    return res


def nan_eq_diff(a: float, b: float) -> float:
    """|a - b|, 0 when both are NaN, inf when only one is."""
    if np.isnan(a) and np.isnan(b):
        return 0.0
    if np.isnan(a) or np.isnan(b):
        return float("inf")
    return abs(a - b)


def cross_pairs_block(out: Out, p1: Pool, p2: Pool, b: int,
                      checks: list[tuple[str, str, float]]) -> dict[str, object] | None:
    """Analysis B for one combination: all and excl pair sets, flaw and two-way bootstrap, self-checks."""
    name = f"{p1.dataset}x{p2.dataset}"
    i1, i2, bad = common_flaws(p1, p2)
    if bad:
        LOG.info("B %s: %d row matches with a different flaw_id excluded", name, bad)
    if len(i1) < 3:
        LOG.info("B %s: %d common flaws, skipped", name, len(i1))
        return None
    X1, Y1, X2, Y2 = p1.X[i1], p1.Y[i1], p2.X[i2], p2.Y[i2]
    a1, a2 = np.flatnonzero(X1.sum(axis=0) > 0), np.flatnonzero(X2.sum(axis=0) > 0)
    X1, Y1, X2, Y2 = X1[:, a1], Y1[:, a1], X2[:, a2], Y2[:, a2]
    t1, t2 = [p1.tech[c] for c in a1], [p2.tech[c] for c in a2]
    Z1, Z2 = id_map(t1, t2)
    I, C1, C2 = X1.shape[0], X1.shape[1], X2.shape[1]
    c0 = cross_counts(X1, Y1, X2, Y2, Z1, Z2, np.ones((1, C1)), np.ones((1, C2)))
    pt = cross_stats(c0, np.ones((1, I)))
    ref = rn.cross_block(rn.Out(), p1.dataset, p2.dataset, list(p1.items), list(p2.items))
    dev = float("inf") if ref is None or ref["n_items"] != I else max(
        nan_eq_diff(float(pt["all"][s][0]), ref[s][0]) for s in CROSS_STATS)
    checks.append(("B_all_vs_cross_block", name, dev))
    rc = np.random.default_rng(seed_of("check", name, "weights"))
    w1, w2 = rc.integers(0, 4, size=C1).astype(float), rc.integers(0, 4, size=C2).astype(float)
    for lab, v1, v2 in (("unit", np.ones(C1), np.ones(C2)), ("weighted", w1, w2)):
        cv = cross_counts(X1, Y1, X2, Y2, Z1, Z2, v1[None, :], v2[None, :])
        vv = np.vstack([cv[k][0] for k in COUNT_KEYS])
        checks.append((f"B_brute_{lab}", name, float(np.abs(brute_b(X1, Y1, X2, Y2, t1, t2, v1, v2) - vv).max())))
    sd = seed_of("cross", name, "items")
    LOG.info("seed cross|%s|items = %d", name, sd)
    W = np.random.default_rng(sd).multinomial(I, np.full(I, 1 / I), size=b).astype(float)
    bt = cross_stats(c0, W)
    sd2 = seed_of("cross", name, "twoway")
    LOG.info("seed cross|%s|twoway = %d", name, sd2)
    rng = np.random.default_rng(sd2)
    W2 = rng.multinomial(I, np.full(I, 1 / I), size=b).astype(float)
    V1 = rng.multinomial(C1, np.full(C1, 1 / C1), size=b).astype(float)
    V2 = rng.multinomial(C2, np.full(C2, 1 / C2), size=b).astype(float)
    bt2 = cross_stats(cross_counts(X1, Y1, X2, Y2, Z1, Z2, V1, V2), W2)
    n_all, n_ex = float(c0["N_all"].sum()), float(c0["N_ex"].sum())
    nq1, nq2 = sum("?" in t for t in t1), sum("?" in t for t in t2)
    res: dict[str, object] = {"name": name, "I": I, "shared": Z1.shape[1], "pairs_all": n_all,
                              "removed": n_all - n_ex, "flaws_removed": int((c0["N_all"] - c0["N_ex"] > 0.5).sum()),
                              "cols1": C1, "cols2": C2, "q1": nq1, "q2": nq2}
    notes = {"all": "all pairs (= cross_block on the matrix row totals); flaw bootstrap",
             "ex": f"pairs of one tech_id dropped; '?' ids pair with everybody ({nq1} + {nq2} columns); p1, p2 over "
                   "the kept pairs; rho1, rho2 within method as cross_block; flaw bootstrap"}
    for v, lab, npv in (("all", "cross_all", n_all), ("ex", "cross_excl", n_ex)):
        for s in CROSS_STATS:
            lo, hi = ci(bt[v][s])
            out.add(lab, name, s, pt[v][s][0], lo, hi, I, npv, notes[v])
            res[f"{s}_{v}"] = (float(pt[v][s][0]), lo, hi)
        lo, hi = ci(bt2[v]["phi"])
        out.add(lab + "_twoway", name, "phi", pt[v]["phi"][0], lo, hi, I, npv,
                "two-way bootstrap: flaws, method-1 columns, method-2 columns")
        res[f"phi2_{v}"] = (float(pt[v]["phi"][0]), lo, hi)
        # rho1, rho2 and r of the same two-way draws (bt2), after the phi row
        for s in ("rho1", "rho2", "r"):
            lo, hi = ci(bt2[v][s])
            note = "two-way bootstrap: flaws, method-1 columns, method-2 columns"
            if s == "r":
                und = float(1 - np.isfinite(bt2[v]["r"]).mean())
                note += f"; r undefined (rho1 or rho2 <= 0) in {und:.3f} of draws, interval over the rest"
                res[f"r2und_{v}"] = und
            out.add(lab + "_twoway", name, s, pt[v][s][0], lo, hi, I, npv, note)
            res[f"{s}2_{v}"] = (float(pt[v][s][0]), lo, hi)
    out.add("cross_excl", name, "phi_margfix", pt["ex"]["phi_margfix"][0], n_items=I, n_pairs=n_ex,
            note="excl e12 with the within-method marginals (sensitivity)")
    for s in ("phi", "r", "rho_x12", "rho_x21"):
        lo, hi = ci(bt["ex"][s] - bt["all"][s])
        dv = float(pt["ex"][s][0] - pt["all"][s][0])
        out.add("cross_diff", name, s, dv, lo, hi, I, n_all - n_ex, "excl - all, paired flaw bootstrap")
        res[f"d_{s}"] = (dv, lo, hi)
    lo, hi = ci(bt2["ex"]["phi"] - bt2["all"]["phi"])
    out.add("cross_diff", name, "phi_twoway", res["d_phi"][0], lo, hi, I, n_all - n_ex,
            "excl - all, paired two-way bootstrap")
    for s, v in (("n_shared_ids", res["shared"]), ("n_pairs_all", n_all), ("n_pairs_removed", n_all - n_ex),
                 ("n_flaws_with_removed", res["flaws_removed"]), ("n_cols_1", C1), ("n_cols_2", C2),
                 ("n_q_cols_1", nq1), ("n_q_cols_2", nq2)):
        out.add("cross_overlap", name, s, v, n_items=I, n_pairs=n_all,
                note="tech_ids (without '?') present in both methods on the common flaws; counts only")
    return res


# ---------------------------------------------------------------- driver

def fmt(v: tuple[float, float, float], d: int = 3) -> str:
    """'est [lo, hi]'."""
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def report(res_a: list[dict[str, object]], res_b: list[dict[str, object]], pools: dict[str, Pool],
           meta: dict[str, dict[str, str]]) -> None:
    """Human-readable tables at the end of the log (counts and estimates only)."""
    L = LOG.info
    L("")
    L("(A) SAME BASE vs DIFFERENT BASE (misses; flaw-weighted; two-way 95% intervals)")
    L("%-4s %-34s %3s %4s %3s %4s %6s %7s %7s  %-22s %-22s %-23s %s", "ds", "method", "I", "pers", "unk", "base",
      "md/mx", "pairs_s", "pairs_d", "rho_s", "rho_d", "diff", "pooled s/d")
    for r in res_a:
        m = meta[pools[str(r["ds"])].figure]
        lab = f"{m['method'][:24]}, {m['operation'][:8]}"
        head = (r["ds"], lab, r["I"], r["n_persons"], r["n_unknown_base"], r["n_bases"],
                f"{r['base_size_median']:g}/{r['base_size_max']}", f"{r['pairs_s']:.0f}", f"{r['pairs_d']:.0f}")
        if r["reported"]:
            L("%-4s %-34s %3d %4d %3d %4d %6s %7s %7s  %-22s %-22s %-23s %.3f/%.3f%s", *head, fmt(r["rho_s"]),
              fmt(r["rho_d"]), fmt(r["diff"]), r["pool_s"], r["pool_d"],
              f"  (rho_s undefined in {r['nonfinite_s']:.0%} of draws)" if r["nonfinite_s"] > 0.05 else "")
        else:
            L("%-4s %-34s %3d %4d %3d %4d %6s %7s %7s  counts only (< %d same-base pairs)", *head, MIN_PAIRS_S)
    rep = [r for r in res_a if r["reported"]]
    if rep:
        d = np.array([r["diff"][0] for r in rep])
        up = sum(r["diff"][1] > 0 for r in rep)
        dn = sum(r["diff"][2] < 0 for r in rep)
        L("A: %d pools reported; diff min %.3f, median %.3f, max %.3f; interval above 0: %d, below 0: %d",
          len(rep), d.min(), float(np.median(d)), d.max(), up, dn)
    L("")
    L("(B) CROSS-METHOD PAIRS (misses; flaw bootstrap; phi2 = two-way interval of phi)")
    L("%-9s %3s %5s %10s %4s  %-22s %-22s %-23s %-22s %-22s %-13s %s", "combo", "I", "ids", "removed", "fl",
      "phi_all", "phi_excl", "d_phi", "phi2_all", "phi2_excl", "r all/excl", "d_r")
    for r in res_b:
        L("%-9s %3d %5d %10s %4d  %-22s %-22s %-23s %-22s %-22s %6.3f/%6.3f %+.3f", r["name"], r["I"], r["shared"],
          f"{r['removed']:.0f}/{r['pairs_all']:.0f}", r["flaws_removed"], fmt(r["phi_all"]), fmt(r["phi_ex"]),
          fmt(r["d_phi"]), fmt(r["phi2_all"]), fmt(r["phi2_ex"]), r["r_all"][0], r["r_ex"][0], r["d_r"][0])
    if res_b:
        d = np.array([r["d_phi"][0] for r in res_b])
        L("B: %d combinations; %d with a shared tech_id; d_phi min %+.4f, max %+.4f", len(res_b),
          sum(r["shared"] > 0 for r in res_b), d.min(), d.max())
        L("")
        L("(B) two-way intervals of rho1, rho2, r (excl pair set; rho1, rho2 are within method, same for all)")
        L("%-9s  %-22s %-22s %-22s %s", "combo", "rho1 (two-way)", "rho2 (two-way)", "r excl (two-way)",
          "r undefined all/excl")
        for r in res_b:
            L("%-9s  %-22s %-22s %-22s %.3f/%.3f", r["name"], fmt(r["rho12_ex"]), fmt(r["rho22_ex"]), fmt(r["r2_ex"]),
              r["r2und_all"], r["r2und_ex"])


def main() -> int:
    """Run A and B, write the long table and the log; exit 1 when a self-check fails."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("matrix", "rows", "datasets", "out", "log"):
        ap.add_argument(f"--{a}", required=True, type=Path)
    ap.add_argument("--boot", type=int, default=B_DEFAULT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.log, mode="w", encoding="utf-8"), logging.StreamHandler()])
    logging.getLogger(rn.__name__).setLevel(logging.WARNING)  # cross_block's own seed lines are not ours
    LOG.info("r1_nde_pairs | python %s | numpy %s | boot %d", platform.python_version(), np.__version__, args.boot)
    order, pools, cnt = load(args.matrix, args.rows)
    with open(args.datasets, encoding="utf-8") as fh:
        meta = {r["figure"]: r for r in csv.DictReader(fh)}
    for k, v in sorted(cnt.items()):
        LOG.info("load: %s: %d", k, v)
    for p in pools.values():
        if meta[p.figure]["sample"] != p.sample:
            raise ValueError(f"{p.dataset}: sample differs between the row totals and the data set table")
    LOG.info("miss pools: %d (%s)", len(pools), ", ".join(pools))
    out = Out()
    checks: list[tuple[str, str, float]] = []
    res_a = [base_block(out, pools[ds], args.boot, checks) for ds in order if ds in pools]
    samples: dict[str, list[str]] = defaultdict(list)
    for ds in order:
        if ds in pools:
            samples[pools[ds].sample].append(ds)
    res_b = []
    for dss in samples.values():
        for d1, d2 in itertools.combinations(dss, 2):
            r = cross_pairs_block(out, pools[d1], pools[d2], args.boot, checks)
            if r is not None:
                res_b.append(r)
    for name, ds, v in checks:
        out.add("check", ds, name, v, note="pass" if v <= TOL else "FAIL")
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["analysis", "dataset", "stat", "est", "lo", "hi", "n_items", "n_pairs",
                                           "note"])
        w.writeheader()
        for row in out.rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    report(res_a, res_b, pools, meta)
    failed = [f"{n} {d} ({v:.3g})" for n, d, v in checks if not v <= TOL]
    worst = max(v for _, _, v in checks)
    LOG.info("")
    LOG.info("CHECKS: %s", f"all {len(checks)} passed (max abs difference {worst:.2e} <= {TOL:g})" if not failed
             else f"{len(failed)} of {len(checks)} FAILED: " + "; ".join(failed))
    LOG.info("DONE")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
