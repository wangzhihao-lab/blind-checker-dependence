"""Have Cracks (Lewis et al. 1978) column totals: the technician side of the inspection data.

One row per technician per figure (havecracks_coltotals_m.csv): k detections out of N listed
sites inspected, F calls at sites not listed in the figure, base = first two digits of the id.

(A) Spread of technician error rates, figure by figure (technicians with N >= 5).
    m = N - k (misses) on samples A, B, C and F; m = k (calls at unconfirmed sites) on sample D.
    Technician-weighted moments, symmetric to the flaw side in r1_nde.py:
    p = mean(m/N), E2 = mean[m(m-1)/(N(N-1))], c = E2/p, rho_person = (c - p)/(1 - p).
    95 % percentile interval resampling technicians. Compared with the flaw-side rho of the
    same data set in nde_r1.csv. Sensitivity: N set to the row count of the figure and k
    rescaled by the technician's own detection rate (rounded).
(B) Bases: one-way ANOVA intra-class correlation of technician error rates (bases with at
    least 2 technicians), permutation of base labels.
(C) Calls at unlisted sites F (all 16 figures; technicians with N >= 0.9 x rows): spread,
    top-10 % share, Gini, variance-to-mean ratio against a common-rate Poisson reference,
    base ICC on ln(F + 1), and Spearman correlation of F with the error rate of (A).
    Permutation share here is the plain count/n_perm.
(C2) Same F with N as exposure, all technicians with N >= 5 and a valid F: lambda = sum F / sum N,
    top-10 % share by F, top-10 % share by F/N, overdispersion sum (F - lambda N)^2/(lambda N)/(J - 1),
    each against F_j ~ Poisson(lambda N_j) (lambda re-estimated per simulation); base ICC of
    ln((F + 0.5)/N) with a permutation test.
(B) and (C2) permutation shares are (count + 1)/(n_perm + 1). (B) reports, instead of a pair-product
    ratio, the extra rho of a same-base pair = max(ICC, 0) x rho_person (additive approximation).
Samples E (Figures 5-12, 5-13) mix 7 confirmed and 20 unconfirmed rows: only (C) without the
Spearman term. Sample F (5-14 to 5-16) mixes 34 confirmed and 9 unconfirmed rows: (A), (B)
are run and tagged 'mixed'. Seeds: zlib.crc32("r1_nde_cols|analysis|figure").
No technician id is written to the outputs.

Run (from spike/):
    /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 \
        --with scipy==1.18.1 python -I r1_nde_cols.py --cols ../data/nde/havecracks_coltotals_m.csv \
        --datasets ../data/nde/havecracks_datasets.csv --rows ../data/nde/havecracks_rowtotals_m.csv \
        --defect nde_r1.csv --out nde_cols_r1.csv --log nde_cols.log'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import logging
import math
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

LOG = logging.getLogger(__name__)
MIN_N = 5
MIN_TECH = 5
F_COVER = 0.9
BAD_KN = {"pending", "conflict", "empty"}
BAD_F = {"pending", "blank", "empty"}
SAMPLE_D = {"5-9", "5-10", "5-11"}
SAMPLE_E = {"5-12", "5-13"}
SAMPLE_F = {"5-14", "5-15", "5-16"}
ROW_NOTE = {
    "A": "rows are confirmed cracks; N - k = misses; one row is not in the teardown table and cannot be removed",
    "B": "rows are confirmed cracks; N - k = misses",
    "C": "rows are confirmed cracks; N - k = misses",
    "D": "10 rows, none confirmed; k = calls at unconfirmed sites (error = call)",
    "E": "27 rows, 20 unconfirmed; k mixes hits and false calls; only the F analysis is run",
    "F": "43 rows, 9 unconfirmed; N - k mixes misses and correct no-calls (tagged mixed)",
}


@dataclass
class Col:
    """One technician column of one figure (the id itself is never stored)."""

    figure: str
    dataset: str
    sample: str
    base: str
    k: int | None
    n: int | None
    f: int | None
    ok_kn: bool
    ok_n: bool
    ok_f: bool


@dataclass
class Out:
    """Collector for the long output table."""

    rows: list[dict[str, object]] = field(default_factory=list)

    def add(self, analysis: str, fig: str, ds: str, stat: str, est: float, lo: float = float("nan"),
            hi: float = float("nan"), n_tech: int = 0, note: str = "") -> None:
        """Append one statistic."""
        self.rows.append({"analysis": analysis, "figure": fig, "dataset": ds, "stat": stat, "est": est, "lo": lo,
                          "hi": hi, "n_tech": n_tech, "note": note})


def seed_for(analysis: str, fig: str) -> int:
    """Seed from the analysis and figure names (never Python hash())."""
    return zlib.crc32(f"r1_nde_cols|{analysis}|{fig}".encode()) % 2**32


def to_int(v: str) -> int | None:
    """Parse an integer field; None for blank or unreadable."""
    v = (v or "").strip()
    try:
        return int(v)
    except ValueError:
        return None


def fig_key(f: str) -> tuple[int, ...]:
    """Sort key for '5-12' style figure numbers."""
    return tuple(int(x) for x in f.split("-"))


def load_cols(path: Path) -> tuple[list[Col], dict[str, Counter]]:
    """Read the merged column totals and count status values.

    Args:
        path: havecracks_coltotals_m.csv.

    Returns:
        Columns and, per status field, a Counter of its values.
    """
    cols: list[Col] = []
    status: dict[str, Counter] = {s: Counter() for s in ("st_id", "st_k", "st_N", "st_F", "st_pct")}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            for s in status:
                status[s][r[s]] += 1
            k, n, f = to_int(r["k"]), to_int(r["N"]), to_int(r["F"])
            ok_kn = r["st_k"] not in BAD_KN and r["st_N"] not in BAD_KN and k is not None and n is not None
            ok_n = r["st_N"] not in BAD_KN and n is not None
            ok_f = r["st_F"] not in BAD_F and f is not None
            cols.append(Col(r["figure"].strip(), r["dataset"].strip(), r["sample"].strip(), r["base"].strip(),
                            k, n, f, ok_kn, ok_n, ok_f))
    return cols, status


def row_counts(path: Path) -> dict[str, int]:
    """Rows of each figure in the merged row totals (blank-total rows included)."""
    c: Counter = Counter()
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            c[r["figure"].strip()] += 1
    return dict(c)


def defect_rho(path: Path) -> dict[tuple[str, str], tuple[float, float, float]]:
    """(analysis, dataset) -> flaw-side rho (est, lo, hi) from nde_r1.csv, for miss and false_call."""
    out: dict[tuple[str, str], tuple[float, float, float]] = {}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["analysis"] in ("miss", "false_call") and r["stat"] == "rho":
                out[(r["analysis"], r["dataset"])] = (float(r["est"]), float(r["lo"]), float(r["hi"]))
    return out


# ---------------------------------------------------------------- statistics

def ci(v: np.ndarray) -> tuple[float, float]:
    """Percentile 95 % interval ignoring undefined replicates."""
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def rho_moments(t1: np.ndarray, t2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """p, E2, c, rho from averaged per-technician terms (works on bootstrap arrays along the last axis)."""
    p, e2 = t1.mean(axis=-1), t2.mean(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = e2 / p
        return p, e2, c, (c - p) / (1 - p)


def person_rho(n: np.ndarray, m: np.ndarray, b: int, seed: int) -> dict[str, tuple[float, float, float]]:
    """Technician-weighted p, E2, c, rho_person with technician-bootstrap intervals."""
    t1 = m / n
    t2 = m * (m - 1) / (n * (n - 1))
    pt = rho_moments(t1, t2)
    idx = np.random.default_rng(seed).integers(0, len(n), size=(b, len(n)))
    bt = rho_moments(t1[idx], t2[idx])
    return {s: (float(pt[i]), *ci(bt[i])) for i, s in enumerate(("p", "E2", "c", "rho_person"))}


def icc_oneway(x: np.ndarray, g: np.ndarray) -> float:
    """One-way ANOVA ICC(1) for unbalanced groups; g holds group codes 0..a-1, every group size >= 2."""
    a = int(g.max()) + 1
    if a < 2:
        return float("nan")
    ni = np.bincount(g, minlength=a).astype(float)
    tot = float(ni.sum())
    mi = np.bincount(g, weights=x, minlength=a) / ni
    grand = x.mean()
    msb = float((ni * (mi - grand) ** 2).sum() / (a - 1))
    msw = float(((x - mi[g]) ** 2).sum() / (tot - a))
    n0 = (tot - float((ni ** 2).sum()) / tot) / (a - 1)
    den = msb + (n0 - 1) * msw
    return (msb - msw) / den if den > 0 else float("nan")


def base_groups(bases: list[str]) -> tuple[np.ndarray, int, int]:
    """Keep technicians whose base has at least 2 technicians in this set.

    Returns:
        Boolean mask over the input, number of kept bases, number dropped for a blank base.
    """
    cnt = Counter(b for b in bases if b)
    keep = np.array([bool(b) and cnt[b] >= 2 for b in bases])
    return keep, sum(1 for v in cnt.values() if v >= 2), sum(1 for b in bases if not b)


def base_block(x: np.ndarray, bases: list[str], n_perm: int, seed: int, plus_one: bool = True) -> dict[str, float]:
    """ICC by base and the permutation share of ICC >= observed.

    Args:
        x: one value per technician.
        bases: base label per technician ('' = unreadable).
        n_perm: label permutations.
        seed: RNG seed.
        plus_one: share = (count + 1)/(n_perm + 1); False keeps the plain count/n_perm (original section C).
    Returns:
        Counts of technicians and bases, ICC, permutation share.
    """
    keep, n_bases, n_blank = base_groups(bases)
    res = {"n_used": float(keep.sum()), "n_bases": float(n_bases), "n_blank": float(n_blank),
           "n_single": float(len(bases) - n_blank - keep.sum()), "icc": float("nan"), "perm_p": float("nan")}
    if n_bases < 2:
        return res
    xs = x[keep]
    labels = [b for b, k in zip(bases, keep) if k]
    codes = {b: i for i, b in enumerate(sorted(set(labels)))}
    g = np.array([codes[b] for b in labels])
    obs = icc_oneway(xs, g)
    rng = np.random.default_rng(seed)
    perm = np.array([icc_oneway(xs, rng.permutation(g)) for _ in range(n_perm)])
    cnt = float(np.sum(perm >= obs - 1e-12))
    res.update(icc=obs, perm_p=(cnt + 1) / (n_perm + 1) if plus_one else cnt / n_perm)
    return res


def top_share(f: np.ndarray) -> np.ndarray:
    """Share of the total held by the top ceil(10 %) of technicians; works row-wise on 2-D input."""
    f2 = np.atleast_2d(f)
    k = math.ceil(0.1 * f2.shape[1])
    s = np.sort(f2, axis=1)[:, ::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return s[:, :k].sum(axis=1) / s.sum(axis=1)


def vmr(f: np.ndarray) -> np.ndarray:
    """Variance (ddof 1) over mean, row-wise."""
    f2 = np.atleast_2d(f).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return f2.var(axis=1, ddof=1) / f2.mean(axis=1)


def gini(f: np.ndarray) -> float:
    """Gini coefficient of non-negative counts."""
    s = np.sort(f.astype(float))
    n, tot = len(s), s.sum()
    if tot <= 0:
        return float("nan")
    return float(2 * (np.arange(1, n + 1) * s).sum() / (n * tot) - (n + 1) / n)


# ---------------------------------------------------------------- analyses

def q5(v: np.ndarray) -> tuple[float, float, float, float, float]:
    """min, lower quartile, median, upper quartile, max."""
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return float(v.min()), float(q1), float(med), float(q3), float(v.max())


def tag(fig: str) -> str:
    """'mixed' for sample F, else ''."""
    return "mixed" if fig in SAMPLE_F else ""


def analysis_a(out: Out, fig: str, ds: str, cs: list[Col], rows: int, dref: dict, b: int,
               usage: dict) -> dict | None:
    """Spread of technician error rates and technician-side rho for one figure (section A)."""
    ok = [c for c in cs if c.ok_kn]
    use = [c for c in ok if c.n is not None and c.n >= MIN_N]
    usage.update(a_total=len(cs), a_bad=len(cs) - len(ok), a_small=len(ok) - len(use), a_used=len(use))
    if len(use) < MIN_TECH:
        return None
    n = np.array([c.n for c in use], float)
    k = np.array([c.k for c in use], float)
    m = k if fig in SAMPLE_D else n - k
    rate = m / n
    note = tag(fig)
    res: dict = {"n": len(use), "q5": q5(rate), "rate": rate, "bases": [c.base for c in use]}
    for s, v in zip(("rate_min", "rate_q1", "rate_median", "rate_q3", "rate_max"), res["q5"]):
        out.add("A_person", fig, ds, s, v, n_tech=len(use), note=note)
    sd = seed_for("A_person", fig)
    LOG.info("seed A_person|%s = %d", fig, sd)
    r = person_rho(n, m, b, sd)
    for s, v in r.items():
        out.add("A_person", fig, ds, s, *v, n_tech=len(use), note=note)
    res.update(r)
    key = ("false_call" if fig in SAMPLE_D else "miss", ds)
    d = dref.get(key, (float("nan"),) * 3)
    res["defect"] = d
    out.add("A_person", fig, ds, "rho_defect", *d, n_tech=len(use), note=f"nde_r1.csv {key[0]} {ds} (flaw bootstrap)"
            + ("; flaw side uses confirmed rows only" if note else ""))
    ratio = r["rho_person"][0] / d[0] if d[0] != 0 else float("nan")
    res["ratio"] = ratio
    out.add("A_person", fig, ds, "ratio_person_defect", ratio, n_tech=len(use),
            note=("flaw-side rho <= 0.03: ratio unstable; " if abs(d[0]) < 0.03 else "") + note)
    ks = np.floor(k / n * rows + 0.5)
    ns = np.full_like(n, float(rows))
    ms = ks if fig in SAMPLE_D else ns - ks
    rs = person_rho(ns, ms, b, seed_for("A_person_sens", fig))
    res["sens"] = rs["rho_person"]
    out.add("A_person_sens", fig, ds, "rho_person", *rs["rho_person"], n_tech=len(use),
            note=f"N set to {rows} rows, k rescaled and rounded; {note}".rstrip("; "))
    out.add("A_person_sens", fig, ds, "p", *rs["p"], n_tech=len(use), note=note)
    out.add("A_person_sens", fig, ds, "n_cols_N_eq_rows", float(np.sum(n == rows)), n_tech=len(use),
            note="columns whose N already equals the row count")
    return res


def analysis_b(out: Out, fig: str, ds: str, a: dict, n_perm: int, usage: dict) -> dict:
    """ICC of technician error rates between bases, permutation test, extra rho of same-base pairs (section B)."""
    sd = seed_for("B_base", fig)
    LOG.info("seed B_base|%s = %d", fig, sd)
    r = base_block(a["rate"], a["bases"], n_perm, sd)
    usage.update(b_blank=int(r["n_blank"]), b_single=int(r["n_single"]), b_used=int(r["n_used"]))
    note = tag(fig)
    nt = int(r["n_used"])
    rp = a["rho_person"][0]
    r["rho_same_base"] = max(r["icc"], 0.0) * rp if np.isfinite(r["icc"]) else float("nan")
    out.add("B_base", fig, ds, "n_bases", r["n_bases"], n_tech=nt, note="bases with >= 2 technicians")
    out.add("B_base", fig, ds, "icc", r["icc"], n_tech=nt, note=("one-way ANOVA ICC(1) of error rate; " + note).strip("; "))
    out.add("B_base", fig, ds, "perm_p", r["perm_p"], n_tech=nt,
            note=f"(count + 1)/({n_perm} + 1) of label permutations with ICC >= observed")
    out.add("B_base", fig, ds, "rho_same_base_extra", r["rho_same_base"], n_tech=nt,
            note=f"max(ICC, 0) x rho_person of section A ({rp:.4g}); additive approximation")
    return r


def analysis_c(out: Out, fig: str, ds: str, cs: list[Col], rows: int, sims: int, n_perm: int,
               rate_by_col: dict[int, float] | None, usage: dict) -> dict | None:
    """Concentration of calls at unlisted sites across technicians (section C)."""
    okf = [c for c in cs if c.ok_f]
    okn = [c for c in okf if c.ok_n]
    use = [c for c in okn if c.n >= F_COVER * rows]
    usage.update(c_total=len(cs), c_badF=len(cs) - len(okf), c_badN=len(okf) - len(okn),
                 c_cover=len(okn) - len(use), c_used=len(use))
    if len(use) < MIN_TECH:
        return None
    f = np.array([c.f for c in use], float)
    n = len(use)
    mu = float(f.mean())
    mn, q1, med, q3, mx = q5(f)
    res: dict = {"n": n, "sum": float(f.sum()), "q5": (mn, q1, med, q3, mx), "zero": float(np.mean(f == 0)),
                 "top": float(top_share(f)[0]), "gini": gini(f), "vmr": float(vmr(f)[0])}
    rng = np.random.default_rng(seed_for("C_poisson", fig))
    sim = rng.poisson(mu, size=(sims, n))
    res["top_pois"] = (float(np.nanmedian(top_share(sim))), *ci(top_share(sim)))
    res["vmr_pois"] = (float(np.nanmedian(vmr(sim))), *ci(vmr(sim)))
    cover = f"N >= {F_COVER:.0%} of {rows} rows"
    for s, v in (("F_sum", res["sum"]), ("F_mean", mu), ("F_min", mn), ("F_q1", q1), ("F_median", med),
                 ("F_q3", q3), ("F_max", mx), ("share_F0", res["zero"]), ("top10_share", res["top"]),
                 ("gini", res["gini"]), ("vmr", res["vmr"])):
        out.add("C_offlist", fig, ds, s, v, n_tech=n, note=cover)
    out.add("C_offlist", fig, ds, "top10_share_poisson", *res["top_pois"], n_tech=n,
            note=f"common-rate Poisson, mean {mu:.3g}, {sims} sims: median [2.5, 97.5 pct]")
    out.add("C_offlist", fig, ds, "vmr_poisson", *res["vmr_pois"], n_tech=n,
            note=f"common-rate Poisson, mean {mu:.3g}, {sims} sims: median [2.5, 97.5 pct]")
    sd = seed_for("C_base", fig)
    LOG.info("seed C_base|%s = %d", fig, sd)
    rb = base_block(np.log(f + 1), [c.base for c in use], n_perm, sd, plus_one=False)  # original C kept as is
    res["base"] = rb
    usage.update(cb_blank=int(rb["n_blank"]), cb_single=int(rb["n_single"]), cb_used=int(rb["n_used"]))
    nb = int(rb["n_used"])
    out.add("C_offlist", fig, ds, "n_bases_lnF", rb["n_bases"], n_tech=nb, note="bases with >= 2 technicians")
    out.add("C_offlist", fig, ds, "icc_lnF", rb["icc"], n_tech=nb, note="one-way ANOVA ICC(1) of ln(F+1)")
    out.add("C_offlist", fig, ds, "perm_p_lnF", rb["perm_p"], n_tech=nb,
            note=f"share of {n_perm} label permutations with ICC >= observed")
    res["sp"] = (float("nan"), float("nan"), 0)
    if rate_by_col is not None:
        pairs = [(c.f, rate_by_col[id(c)]) for c in use if id(c) in rate_by_col]
        if len(pairs) >= MIN_TECH:
            fx, rx = np.array(pairs, float).T
            sp = spearmanr(fx, rx)
            res["sp"] = (float(sp.statistic), float(sp.pvalue), len(pairs))
            what = "rate of calls at the 10 listed sites" if fig in SAMPLE_D else "miss rate (N-k)/N"
            out.add("C_offlist", fig, ds, "spearman_F_rate", res["sp"][0], n_tech=len(pairs),
                    note=f"vs {what}; p = {res['sp'][1]:.3g}; {tag(fig)}".rstrip("; "))
    return res


def exposure_stats(f: np.ndarray, n: np.ndarray, k_top: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-wise top-10 % share by F, top-10 % share by F/N, overdispersion index with exposure N.

    Args:
        f: (S, J) or (J,) counts of calls at unlisted sites.
        n: (J,) exposures N_j.
        k_top: number of technicians in the top 10 %.
    Returns:
        Three arrays of shape (S,); lambda = sum F / sum N is re-estimated per row.
    """
    f2 = np.atleast_2d(f).astype(float)
    tot = f2.sum(axis=1)
    by_f = np.sort(f2, axis=1)[:, ::-1][:, :k_top].sum(axis=1)
    order = np.argsort(-(f2 / n[None, :]), axis=1, kind="stable")
    by_rate = np.take_along_axis(f2, order, axis=1)[:, :k_top].sum(axis=1)
    lam = tot / n.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        ex = lam[:, None] * n[None, :]
        disp = ((f2 - ex) ** 2 / ex).sum(axis=1) / (f2.shape[1] - 1)
        return by_f / tot, by_rate / tot, np.where(lam > 0, disp, np.nan)


def analysis_c2(out: Out, fig: str, ds: str, cs: list[Col], sims: int, n_perm: int, usage: dict) -> dict | None:
    """Calls at unlisted sites with N as exposure (section C2: all technicians with N >= MIN_N and a valid F)."""
    use = [c for c in cs if c.ok_f and c.ok_n and c.n >= MIN_N]
    usage.update(c2_used=len(use))
    if len(use) < MIN_TECH:
        return None
    f = np.array([c.f for c in use], float)
    n = np.array([c.n for c in use], float)
    J = len(use)
    k_top = math.ceil(0.1 * J)
    lam = float(f.sum() / n.sum())
    obs = [float(v[0]) for v in exposure_stats(f, n, k_top)]
    rng = np.random.default_rng(seed_for("C2_poisson", fig))
    sim = rng.poisson(lam * n[None, :], size=(sims, J))
    ref = [(float(np.nanmedian(v)), *ci(v)) for v in exposure_stats(sim, n, k_top)]
    sd = seed_for("C2_base", fig)
    LOG.info("seed C2_base|%s = %d", fig, sd)
    rb = base_block(np.log((f + 0.5) / n), [c.base for c in use], n_perm, sd)
    res = {"n": J, "k_top": k_top, "sumF": float(f.sum()), "sumN": float(n.sum()), "lam": lam,
           "Nq5": q5(n), "obs": obs, "ref": ref, "base": rb}
    note = f"N >= {MIN_N}, valid F; exposure N; top 10% = {k_top} technicians"
    for s, v in (("F_sum", res["sumF"]), ("N_sum", res["sumN"]), ("lambda", lam), ("N_min", res["Nq5"][0]),
                 ("N_median", res["Nq5"][2]), ("N_max", res["Nq5"][4])):
        out.add("C2_offlist_exposure", fig, ds, s, v, n_tech=J, note=note)
    labels = ("top10_share_by_F", "top10_share_by_rate", "dispersion_index")
    for s, v, r in zip(labels, obs, ref):
        out.add("C2_offlist_exposure", fig, ds, s, v, n_tech=J, note=note)
        out.add("C2_offlist_exposure", fig, ds, s + "_poisson", *r, n_tech=J,
                note=f"F_j ~ Poisson(lambda N_j), {sims} sims, lambda re-estimated per sim: median [2.5, 97.5 pct]")
    nb = int(rb["n_used"])
    out.add("C2_offlist_exposure", fig, ds, "n_bases_lnrate", rb["n_bases"], n_tech=nb,
            note="bases with >= 2 technicians")
    out.add("C2_offlist_exposure", fig, ds, "icc_lnrate", rb["icc"], n_tech=nb,
            note="one-way ANOVA ICC(1) of ln((F + 0.5)/N)")
    out.add("C2_offlist_exposure", fig, ds, "perm_p_lnrate", rb["perm_p"], n_tech=nb,
            note=f"(count + 1)/({n_perm} + 1) of label permutations with ICC >= observed")
    return res


# ---------------------------------------------------------------- main and report

def fmt(v: tuple, d: int = 3) -> str:
    """'est [lo, hi]' with d decimals."""
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def main() -> None:
    """Run sections A, B, C for every figure; write the long table and the log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("cols", "datasets", "rows", "defect", "out", "log"):
        ap.add_argument(f"--{a}", required=True, type=Path)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perm", type=int, default=5000)
    ap.add_argument("--sims", type=int, default=5000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.log, mode="w", encoding="utf-8"), logging.StreamHandler()])
    cols, status = load_cols(args.cols)
    nrows = row_counts(args.rows)
    dref = defect_rho(args.defect)
    with open(args.datasets, encoding="utf-8") as fh:
        meta = {r["figure"].strip(): r for r in csv.DictReader(fh)}
    LOG.info("Column totals: %d columns; status counts:", len(cols))
    for s, c in status.items():
        LOG.info("  %-7s %s", s, ", ".join(f"{k or '(blank)'}={v}" for k, v in sorted(c.items(), key=lambda x: -x[1])))
    LOG.info("k, N used when st_k and st_N not in %s; F used when st_F not in %s.", sorted(BAD_KN), sorted(BAD_F))
    LOG.info("Columns with blank base (unreadable id): %d (kept out of base analyses only).",
             sum(1 for c in cols if not c.base))
    LOG.info("B=%d technician bootstrap, %d permutations, %d Poisson simulations; MIN_N=%d, MIN_TECH=%d.",
             args.boot, args.perm, args.sims, MIN_N, MIN_TECH)
    LOG.info("")
    LOG.info("== What the rows of each figure are (decides how a column total reads)")
    by: dict[str, list[Col]] = defaultdict(list)
    for c in cols:
        by[c.figure].append(c)
    figs = sorted(by, key=fig_key)
    for fig in figs:
        m = meta.get(fig, {})
        LOG.info("  %-5s %-5s sample %s, %s, %s, rows=%d: %s", fig, by[fig][0].dataset, by[fig][0].sample,
                 m.get("method", "?"), m.get("operation", "?"), nrows.get(fig, 0), ROW_NOTE[by[fig][0].sample])

    out = Out()
    ra: dict[str, dict] = {}
    rb: dict[str, dict] = {}
    rc: dict[str, dict] = {}
    rc2: dict[str, dict] = {}
    usage: dict[str, dict] = {f: {} for f in figs}
    skipped: list[str] = []
    for fig in figs:
        cs = by[fig]
        ds = cs[0].dataset
        rows = nrows[fig]
        rate_by_col: dict[int, float] | None = None
        if fig not in SAMPLE_E:
            a = analysis_a(out, fig, ds, cs, rows, dref, args.boot, usage[fig])
            if a is None:
                skipped.append(f"{fig} A/B: {usage[fig]['a_used']} columns with N >= {MIN_N} (< {MIN_TECH})")
            else:
                ra[fig] = a
                rb[fig] = analysis_b(out, fig, ds, a, args.perm, usage[fig])
                if rb[fig]["n_bases"] < 2:
                    skipped.append(f"{fig} B: fewer than 2 bases with >= 2 technicians")
            rate_by_col = {}
            for c in cs:
                if c.ok_kn and c.n >= MIN_N:
                    rate_by_col[id(c)] = (c.k if fig in SAMPLE_D else c.n - c.k) / c.n
        c_res = analysis_c(out, fig, ds, cs, rows, args.sims, args.perm, rate_by_col, usage[fig])
        if c_res is None:
            skipped.append(f"{fig} C: {usage[fig]['c_used']} columns with usable F and N >= {F_COVER:.0%} of rows")
        else:
            rc[fig] = c_res
            if c_res["base"]["n_bases"] < 2:
                skipped.append(f"{fig} C base ICC: fewer than 2 bases with >= 2 technicians")
    for fig in figs:
        c2 = analysis_c2(out, fig, by[fig][0].dataset, by[fig], args.sims, args.perm, usage[fig])
        if c2 is None:
            skipped.append(f"{fig} C2: {usage[fig]['c2_used']} columns with valid F and N >= {MIN_N} (< {MIN_TECH})")
        else:
            rc2[fig] = c2
            if c2["base"]["n_bases"] < 2:
                skipped.append(f"{fig} C2 base ICC: fewer than 2 bases with >= 2 technicians")

    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["analysis", "figure", "dataset", "stat", "est", "lo", "hi", "n_tech",
                                           "note"])
        w.writeheader()
        for row in out.rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    report(figs, by, ra, rb, rc, rc2, usage, skipped, args)


def report(figs: list[str], by: dict[str, list[Col]], ra: dict, rb: dict, rc: dict, rc2: dict, usage: dict,
           skipped: list[str], args: argparse.Namespace) -> None:
    """Column usage and the three human-readable tables."""
    L = LOG.info
    L("")
    L("==== Columns used at each step (counts of technician columns; no ids)")
    L("  A: all -> bad k/N status -> N < %d -> used | B: of A used, blank base, base with 1 tech -> used | "
      "C: all -> bad F -> bad N -> N < %.0f%% rows -> used | C base: blank, single -> used", MIN_N, F_COVER * 100)
    L("%-5s %-5s | %4s %4s %4s %4s | %4s %4s %4s | %4s %4s %4s %4s %4s | %4s %4s %4s", "fig", "data", "all", "bad",
      "N<5", "A", "blk", "sgl", "B", "all", "badF", "badN", "cov", "C", "blk", "sgl", "Cb")
    for fig in figs:
        u = usage[fig]
        g = lambda k: str(u[k]) if k in u else "-"  # noqa: E731
        L("%-5s %-5s | %4s %4s %4s %4s | %4s %4s %4s | %4s %4s %4s %4s %4s | %4s %4s %4s", fig, by[fig][0].dataset,
          g("a_total"), g("a_bad"), g("a_small"), g("a_used"), g("b_blank"), g("b_single"), g("b_used"),
          g("c_total"), g("c_badF"), g("c_badN"), g("c_cover"), g("c_used"), g("cb_blank"), g("cb_single"),
          g("cb_used"))
    L("")
    L("==== Table A: technician error rates and technician-side rho (N >= %d; 95%% technician bootstrap B=%d)",
      MIN_N, args.boot)
    L("  error = miss (N-k) on A, B, C, F; = call at the 10 unconfirmed sites (k) on D. F is mixed (9 of 43 rows "
      "unconfirmed). rho_defect from nde_r1.csv (flaw side). sens: N = rows, k rescaled.")
    L("%-5s %-5s %-5s %3s | %-36s | %-22s %-22s %-22s %6s %-22s", "fig", "data", "tag", "n", "rate min/q1/med/q3/max",
      "p", "rho_person", "rho_defect", "ratio", "rho_person (sens)")
    for fig, a in ra.items():
        L("%-5s %-5s %-5s %3d | %-36s | %-22s %-22s %-22s %6.2f %-22s", fig, by[fig][0].dataset, tag(fig), a["n"],
          "/".join(f"{v:.2f}" for v in a["q5"]), fmt(a["p"]), fmt(a["rho_person"]), fmt(a["defect"]), a["ratio"],
          fmt(a["sens"]))
    L("")
    L("==== Table B: bases (technicians in bases with >= 2; ICC(1) of the error rate; %d permutations, "
      "perm p = (count + 1)/(%d + 1))", args.perm, args.perm)
    L("  extra rho same base = max(ICC, 0) x rho_person (Table A): the part of the technician-side rho shared by two "
      "technicians of the same base. Additive approximation: it is added to the flaw-side rho for a same-base pair and")
    L("  assumes the base share of the true error-rate variance equals the ICC of the observed rates (observed rates "
      "include binomial noise, so the ICC is diluted and the product tends to be low).")
    L("%-5s %-5s %-5s %4s %6s %8s %8s %10s %16s", "fig", "data", "tag", "n", "bases", "ICC", "perm p", "rho_person",
      "extra rho same")
    for fig, b in rb.items():
        L("%-5s %-5s %-5s %4d %6d %8.3f %8.4f %10.4f %16.4f", fig, by[fig][0].dataset, tag(fig), int(b["n_used"]),
          int(b["n_bases"]), b["icc"], b["perm_p"], ra[fig]["rho_person"][0], b["rho_same_base"])
    L("")
    L("==== Table C: calls at unlisted sites F (N >= %.0f%% of rows; Poisson reference: common rate, %d sims, "
      "median [95%%])", F_COVER * 100, args.sims)
    L("%-5s %-5s %3s %5s %-24s %5s | %-6s %-22s | %5s | %-7s %-26s | %4s %6s %6s | %-16s", "fig", "data", "n", "sum",
      "min/q1/med/q3/max", "F=0", "top10", "top10 Poisson", "gini", "VMR", "VMR Poisson", "nb", "ICClnF", "perm p",
      "Spearman F~rate")
    for fig, c in rc.items():
        sp = c["sp"]
        sps = f"{sp[0]:+.2f} p={sp[1]:.3f} n={sp[2]}" if sp[2] else "-"
        bb = c["base"]
        L("%-5s %-5s %3d %5d %-24s %5.2f | %-6.3f %-22s | %5.3f | %-7.2f %-26s | %4d %6.3f %6.4f | %-16s", fig,
          by[fig][0].dataset, c["n"], int(c["sum"]), "/".join(f"{v:g}" for v in c["q5"]), c["zero"], c["top"],
          fmt(c["top_pois"]), c["gini"], c["vmr"], fmt(c["vmr_pois"], 2), int(bb["n_bases"]), bb["icc"],
          bb["perm_p"], sps)
    L("")
    L("==== Table C2: calls at unlisted sites F with exposure N (all technicians with N >= %d and a valid F; "
      "lambda = sum F / sum N)", MIN_N)
    L("  top F = share of all F held by the top 10% by F; top rate = share held by the top 10% by F/N; "
      "disp = sum (F - lambda N)^2 / (lambda N) / (J - 1).")
    L("  Poisson: F_j ~ Poisson(lambda N_j), %d sims, lambda re-estimated per sim, median [95%%]. Base ICC of "
      "ln((F + 0.5)/N), %d permutations, perm p = (count + 1)/(%d + 1).", args.sims, args.perm, args.perm)
    L("%-5s %-5s %3s %3s %5s %6s %-11s %7s | %-6s %-20s | %-6s %-20s | %-7s %-20s | %4s %6s %6s", "fig", "data",
      "J", "top", "sumF", "sumN", "N min/med/max", "lambda", "topF", "Poisson", "topR", "Poisson", "disp", "Poisson",
      "nb", "ICC", "perm p")
    for fig, c in rc2.items():
        o, r, bb = c["obs"], c["ref"], c["base"]
        L("%-5s %-5s %3d %3d %5d %6d %-11s %7.4f | %-6.3f %-20s | %-6.3f %-20s | %-7.2f %-20s | %4d %6.3f %6.4f",
          fig, by[fig][0].dataset, c["n"], c["k_top"], int(c["sumF"]), int(c["sumN"]),
          "/".join(f"{c['Nq5'][i]:g}" for i in (0, 2, 4)), c["lam"], o[0], fmt(r[0]), o[1], fmt(r[1]), o[2],
          fmt(r[2], 2), int(bb["n_bases"]), bb["icc"], bb["perm_p"])
    L("  Columns of C2 vs C: C2 uses N >= %d instead of N >= %.0f%% of the rows.", MIN_N, F_COVER * 100)
    for fig in figs:
        u = usage[fig]
        L("    %-5s C %s, C2 %s", fig, u.get("c_used", "-"), u.get("c2_used", "-"))
    L("")
    L("==== Not computed")
    for s in skipped or ["(none)"]:
        L("  %s", s)
    L("  5-12, 5-13 (sample E): A and B not run by design; C run without the Spearman term.")


if __name__ == "__main__":
    main()
