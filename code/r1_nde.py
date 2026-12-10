"""Have Cracks (Lewis et al. 1978) row totals: dependence between independent inspectors.

For each data set (one sample x one inspection method) and each flaw i with n_i >= 3
inspections and m_i errors (misses m = n - k on confirmed cracks, asterisk 0; false calls
m = k on unconfirmed sites, asterisk 1), flaw-weighted moments give
p = mean(m/n), E2 = mean[m(m-1)/(n(n-1))], E3 = mean[m(m-1)(m-2)/(n(n-1)(n-2))],
c2 = E2/p (probability a second independent inspector errs given the first did),
rho = (c2 - p)/(1 - p) (THERP form; equals the intra-class correlation), A2 = c2/p, c3 = E3/E2.
Intervals: percentile 95 %, resampling flaws; seeds from zlib.crc32("r1_nde|analysis|dataset").

Sections: (1) misses, (2) false calls, (3) conditioning on flaw size (tertiles and
beta-binomial regression on ln size, catalogued size and teardown radial length),
(4) cross-method pairs within a sample, (5) join of the teardown sizes (here and below Figures 5 and 7 are
those of the report: the inspection matrices and the teardown tables),
(6) two- and three-inspector miss tables against THERP, (7) summary.

Run (from spike/):
    /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 \
        --with scipy==1.18.1 python -I r1_nde.py --rows ../data/nde/havecracks_rowtotals_m.csv \
        --teardown ../data/nde/havecracks_teardown_fig7.csv \
        --datasets ../data/nde/havecracks_datasets.csv --join-out ../data/nde/havecracks_teardown_join.csv \
        --out nde_r1.csv --log nde.log'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import itertools
import logging
import math
import re
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, expit

LOG = logging.getLogger(__name__)
B_MAIN = 2000
B_BB = 500
MIN_N = 3
MIN_ITEMS_COND = 20
THERP = (("LD", 0.05), ("MD", 1 / 7), ("HD", 0.5))
BERENS = {"AET": (41, 62), "AUT": (41, 54), "AUA": (41, 4), "BET": (52, 94), "BEO": (52, 9), "BRT": (52, 59),
          "CUT": (41, 32), "CPT": (41, 63), "EEH": (6, 107), "EEA": (6, 21), "FEH": (34, 79), "FEA": (34, 13),
          "FUT": (34, 27)}


@dataclass
class Item:
    """One flaw (or unconfirmed site) in one data set."""

    figure: str
    dataset: str
    sample: str
    operation: str
    row: int
    flaw_id: str
    asterisk: int
    size_cat: float
    k: int
    n: int
    status: str
    k_e1: int | None = None
    k_e2: int | None = None
    n_e1: int | None = None
    n_e2: int | None = None
    pending_fields: list[str] = field(default_factory=list)
    radial: float | None = None


def seed_for(analysis: str, dataset: str) -> int:
    """Seed derived from the analysis and data set names (never Python hash())."""
    return zlib.crc32(f"r1_nde|{analysis}|{dataset}".encode()) % 2**32


def to_int(v: str) -> int | None:
    """Parse an integer field; None for blank."""
    v = (v or "").strip()
    return int(v) if v else None


def load_rows(path: Path) -> list[Item]:
    """Read the merged row totals.

    Args:
        path: havecracks_rowtotals_m.csv.

    Returns:
        All rows with k and n present, as Items.
    """
    out: list[Item] = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if not r["k"] or not r["n"]:
                continue
            pend = [s.split("=")[0].strip() for s in r["basis"].split(" | ") if "(pending)" in s]
            out.append(Item(r["figure"], r["dataset"], r["sample"], r["operation"], int(r["row"]), r["flaw_id"],
                            int(r["asterisk"]), float(r["flaw_size_in"]), int(r["k"]), int(r["n"]), r["status"],
                            to_int(r["k_e1"]), to_int(r["k_e2"]), to_int(r["n_e1"]), to_int(r["n_e2"]), pend))
    return out


# ---------------------------------------------------------------- moments and bootstrap

def item_terms(n: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Per-item unbiased terms (m/n, falling-factorial ratios of order 2 and 3); shape (3, I)."""
    t1 = m / n
    t2 = m * (m - 1) / (n * (n - 1))
    t3 = m * (m - 1) * (m - 2) / (n * (n - 1) * (n - 2))
    return np.vstack([t1, t2, t3])


def derived(p: np.ndarray, e2: np.ndarray, e3: np.ndarray) -> dict[str, np.ndarray]:
    """c2, rho, A2, c3 from flaw-averaged moments (works elementwise on bootstrap arrays)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        c2 = e2 / p
        return {"p": p, "E2": e2, "E3": e3, "c2": c2, "rho": (c2 - p) / (1 - p), "A2": c2 / p, "c3": e3 / e2}


def boot_idx(n_items: int, b: int, seed: int) -> np.ndarray:
    """Bootstrap index matrix (b, n_items) for resampling flaws."""
    return np.random.default_rng(seed).integers(0, n_items, size=(b, n_items))


def ci(v: np.ndarray) -> tuple[float, float]:
    """Percentile 95 % interval ignoring undefined replicates."""
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def errors(items: list[Item], kind: str, variant: str = "adj") -> tuple[np.ndarray, np.ndarray]:
    """Arrays (n, m) for misses or false calls; variant 'e1'/'e2' swaps in the entry readings of pending fields."""
    ns, ms = [], []
    for it in items:
        k, n = it.k, it.n
        if variant in ("e1", "e2"):
            if "k" in it.pending_fields:
                k = it.k_e1 if variant == "e1" else it.k_e2
            if "n" in it.pending_fields:
                n = it.n_e1 if variant == "e1" else it.n_e2
        ns.append(n)
        ms.append(n - k if kind == "miss" else k)
    return np.asarray(ns, float), np.asarray(ms, float)


@dataclass
class Out:
    """Collector for the long output table."""

    rows: list[dict[str, object]] = field(default_factory=list)

    def add(self, analysis: str, dataset: str, stat: str, est: float, lo: float = float("nan"),
            hi: float = float("nan"), n_items: int = 0, n_insp: int = 0, note: str = "") -> None:
        """Append one statistic."""
        self.rows.append({"analysis": analysis, "dataset": dataset, "stat": stat, "est": est, "lo": lo, "hi": hi,
                          "n_items": n_items, "n_insp": n_insp, "note": note})


def moment_block(out: Out, analysis: str, ds: str, n: np.ndarray, m: np.ndarray, note: str = "",
                 b: int = B_MAIN) -> dict[str, tuple[float, float, float]]:
    """Point estimates and flaw-bootstrap intervals for p, E2, E3, c2, rho, A2, c3; writes to out.

    Returns:
        stat -> (est, lo, hi).
    """
    t = item_terms(n, m)
    pt = derived(*t.mean(axis=1))
    sd = seed_for(analysis, ds)
    LOG.info("seed %s|%s = %d", analysis, ds, sd)
    idx = boot_idx(len(n), b, sd)
    bt = derived(*(t[:, idx].mean(axis=2)))
    res: dict[str, tuple[float, float, float]] = {}
    for s in ("p", "E2", "E3", "c2", "rho", "A2", "c3"):
        lo, hi = ci(bt[s])
        res[s] = (float(pt[s]), lo, hi)
        out.add(analysis, ds, s, float(pt[s]), lo, hi, len(n), int(n.sum()), note)
    return res


# ---------------------------------------------------------------- beta-binomial

def bb_nll(theta: np.ndarray, n: np.ndarray, m: np.ndarray, x: np.ndarray | None) -> float:
    """Negative beta-binomial log-likelihood (binomial coefficient omitted)."""
    eta = theta[0] + (theta[1] * x if x is not None else 0.0)
    mu = np.clip(expit(eta), 1e-10, 1 - 1e-10)
    s = math.exp(theta[-1])
    a, bb = mu * s, (1 - mu) * s
    return float(-(betaln(m + a, n - m + bb) - betaln(a, bb)).sum())


def bb_fit(n: np.ndarray, m: np.ndarray, x: np.ndarray | None, start: np.ndarray | None = None) -> np.ndarray:
    """Maximum-likelihood fit; returns (alpha, [beta,] log s). log s bounded to [-5, 15]."""
    if start is None:
        p = float(np.clip(m.sum() / n.sum(), 0.01, 0.99))
        start = np.array([math.log(p / (1 - p))] + ([0.0] if x is not None else []) + [math.log(5.0)])
    bounds = [(-30, 30)] + ([(-30, 30)] if x is not None else []) + [(-5, 15)]
    best = minimize(bb_nll, start, args=(n, m, x), method="L-BFGS-B", bounds=bounds)
    if not best.success:
        alt = minimize(bb_nll, best.x, args=(n, m, x), method="Nelder-Mead", options={"maxiter": 4000})
        if alt.fun < best.fun:
            best = alt
    return np.asarray(best.x)


def bb_block(out: Out, analysis: str, ds: str, n: np.ndarray, m: np.ndarray, x: np.ndarray) -> dict[str, tuple]:
    """Beta-binomial with and without ln(size); rho_cond = 1/(1+s); flaw bootstrap B_BB."""
    f1 = bb_fit(n, m, x)
    f0 = bb_fit(n, m, None)
    sd = seed_for(analysis, ds)
    LOG.info("seed %s|%s = %d", analysis, ds, sd)
    idx = boot_idx(len(n), B_BB, sd)
    bs1, bs0 = [], []
    for row in idx:
        g1 = bb_fit(n[row], m[row], x[row], f1)
        g0 = bb_fit(n[row], m[row], None, f0)
        bs1.append(g1)
        bs0.append(g0)
    a1, a0 = np.array(bs1), np.array(bs0)
    rho1 = 1 / (1 + np.exp(f1[2]))
    rho0 = 1 / (1 + np.exp(f0[1]))
    res = {"beta": (f1[1], *ci(a1[:, 1])), "rho_cond": (rho1, *ci(1 / (1 + np.exp(a1[:, 2])))),
           "rho_bb0": (rho0, *ci(1 / (1 + np.exp(a0[:, 1])))), "alpha": (f1[0], *ci(a1[:, 0])),
           "lr": (2 * (bb_nll(f0, n, m, None) - bb_nll(f1, n, m, x)), float("nan"), float("nan"))}
    hit = int(np.sum(np.isclose(a1[:, 2], 15)) + np.sum(np.isclose(a0[:, 1], 15)))
    note = f"log s at upper bound in {hit} bootstrap fits" if hit else ""
    for s, v in res.items():
        out.add(analysis, ds, s, float(v[0]), float(v[1]), float(v[2]), len(n), int(n.sum()), note)
    return res


# ---------------------------------------------------------------- teardown join

def key5(sample: str, fid: str) -> str:
    """Comparable key of a Figure 5 flaw id (see join notes in the log)."""
    s = fid.strip().lower().replace(" ", "")
    if sample in ("A", "C"):
        return s.lstrip("0")
    if sample == "B":
        return s.replace("-", "").lstrip("0")
    if sample in ("E", "F"):
        mm = re.fullmatch(r"[a-z]*(\d)-(\d+)", s)
        return f"{mm.group(1)}-{int(mm.group(2))}" if mm else s
    return s


def key7(sample: str, cid: str) -> str:
    """Comparable key of a Figure 7 crack id: A = 'A'+digit+3 chars, B/C = letter+3 chars,
    E = 'E'+digit+3 digits, F = 'F'+digit+2 digits+suffix letter."""
    s = cid.strip().lower()
    if sample == "A":
        return s[2:].lstrip("0")
    if sample in ("B", "C"):
        return s[1:].lstrip("0")
    pat = {"E": r"e(\d)(\d{3})", "F": r"f(\d)(\d{2})[a-z]"}.get(sample)
    mm = re.fullmatch(pat, s) if pat else None
    return f"{mm.group(1)}-{int(mm.group(2))}" if mm else s


def teardown_join(rows_path: Path, td_path: Path, ds_path: Path, out_path: Path) -> dict[tuple[str, int], float]:
    """Join Figure 7 teardown rows to the confirmed cracks of each Figure 5 data set.

    Matching is by normalised id (j-th occurrence to j-th occurrence); position in the list
    is reported but not used to force a match. Unmatched rows are listed in the log.

    Returns:
        (figure, row) -> radial length (in) for matched rows.
    """
    with open(ds_path, encoding="utf-8") as fh:
        tdfig = {r["figure"].strip(): r["teardown_figure"].strip() for r in csv.DictReader(fh)}
    with open(td_path, encoding="utf-8") as fh:
        td = defaultdict(list)
        for r in csv.DictReader(fh):
            td[r["figure"].strip()].append(r)
    with open(rows_path, encoding="utf-8") as fh:
        f5 = defaultdict(list)
        for r in csv.DictReader(fh):
            if r["asterisk"] == "0":
                f5[r["figure"]].append(r)
    cols = ["figure", "dataset", "sample", "row", "flaw_id", "teardown_figure", "td_row", "td_crack_id",
            "td_asterisk", "td_crack_type", "len_axial_in", "len_radial_in", "area_1e4_in2", "td_legibility",
            "td_note", "match", "note"]
    joined: list[dict[str, object]] = []
    radial: dict[tuple[str, int], float] = {}
    LOG.info("== Teardown join (Figure 7)")
    for fig in sorted(f5, key=lambda f: tuple(int(x) for x in f.split("-"))):
        t7 = tdfig.get(fig, "")
        if not t7:
            continue
        a = sorted(f5[fig], key=lambda r: int(r["row"]))
        b = sorted(td[t7], key=lambda r: int(r["row"]))
        smp = a[0]["sample"]
        occ: dict[str, int] = defaultdict(int)
        kb: dict[tuple[str, int], int] = {}
        for j, r in enumerate(b):
            k = key7(smp, r["crack_id"])
            kb[(k, occ[k])] = j
            occ[k] += 1
        occ = defaultdict(int)
        used: set[int] = set()
        pairs: list[tuple[int, int | None]] = []
        for i, r in enumerate(a):
            k = key5(smp, r["flaw_id"])
            j = kb.get((k, occ[k]))
            occ[k] += 1
            pairs.append((i, j))
            if j is not None:
                used.add(j)
        matched = [(i, j) for i, j in pairs if j is not None]
        mono = all(j1 < j2 for (_, j1), (_, j2) in itertools.pairwise(matched))
        same_pos = sum(1 for i, j in matched if i == j)
        LOG.info("%s (%s) vs %s: Fig5 confirmed rows=%d, Fig7 rows=%d, matched by id=%d (same position %d), "
                 "order preserved=%s", fig, a[0]["dataset"], t7, len(a), len(b), len(matched), same_pos, mono)
        for i, j in pairs:
            r = a[i]
            base = {"figure": fig, "dataset": r["dataset"], "sample": smp, "row": r["row"], "flaw_id": r["flaw_id"],
                    "teardown_figure": t7}
            if j is None:
                hint = b[i]["crack_id"] if i < len(b) and i not in used else "-"
                LOG.info("   unmatched Fig5 %s row %s id=%s (key %s); Fig7 row at same position: %s",
                         fig, r["row"], r["flaw_id"], key5(smp, r["flaw_id"]), hint)
                joined.append({**base, "match": "unmatched", "note": f"position counterpart {hint} (not used)"})
                continue
            t = b[j]
            joined.append({**base, "td_row": t["row"], "td_crack_id": t["crack_id"], "td_asterisk": t["asterisk"],
                           "td_crack_type": t["crack_type"], "len_axial_in": t["len_axial_in"],
                           "len_radial_in": t["len_radial_in"], "area_1e4_in2": t["area_1e4_in2"],
                           "td_legibility": t["legibility"], "td_note": t["note"],
                           "match": "id+position" if i == j else f"id (position {i + 1} vs {j + 1})",
                           "note": ""})
            if t["len_radial_in"].strip():
                radial[(fig, int(r["row"]))] = float(t["len_radial_in"])
        for j, t in enumerate(b):
            if j not in used:
                LOG.info("   unmatched Fig7 %s row %s id=%s (key %s)", t7, t["row"], t["crack_id"],
                         key7(smp, t["crack_id"]))
                joined.append({"figure": fig, "dataset": a[0]["dataset"], "sample": smp, "teardown_figure": t7,
                               "td_row": t["row"], "td_crack_id": t["crack_id"], "td_asterisk": t["asterisk"],
                               "len_radial_in": t["len_radial_in"], "match": "teardown_only",
                               "note": "no Figure 5 confirmed row with this id"})
        stars = sorted({t["asterisk"] for t in b})
        LOG.info("   Fig7 asterisk values in %s: %s (carried as td_asterisk)",
                 t7, stars)
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(joined)
    return radial


# ---------------------------------------------------------------- analyses

def pooled_pair(n: np.ndarray, m: np.ndarray) -> tuple[float, float, float]:
    """Pair-pooled c2 = sum m(m-1)/sum m(n-1), p = sum m/sum n, and the matching rho."""
    c2 = float((m * (m - 1)).sum() / (m * (n - 1)).sum()) if m.sum() > 0 else float("nan")
    p = float(m.sum() / n.sum())
    return c2, p, (c2 - p) / (1 - p)


def tertiles(items: list[Item], size: list[float]) -> list[list[int]]:
    """Indices split into three size bands: sort by (size, row); bands of floor(I/3), remainder to the last."""
    order = sorted(range(len(items)), key=lambda i: (size[i], items[i].row))
    t = len(items) // 3
    return [order[:t], order[t:2 * t], order[2 * t:]]


def within_rho(terms: list[np.ndarray]) -> float:
    """Pooled within-band rho: sum_t w_t (E2_t - p_t^2) / sum_t w_t p_t (1 - p_t), w_t = band size."""
    num = den = 0.0
    for t in terms:
        p, e2 = t[0].mean(), t[1].mean()
        num += t.shape[1] * (e2 - p * p)
        den += t.shape[1] * p * (1 - p)
    return num / den if den > 0 else float("nan")


def size_block(out: Out, kind: str, ds: str, items: list[Item], src: str) -> dict[str, object] | None:
    """Tertiles and beta-binomial on ln(size) for one data set and one size source."""
    sizes = [it.size_cat if src == "catalogued" else it.radial for it in items]
    keep = [i for i, s in enumerate(sizes) if s is not None and s > 0]
    if len(keep) < MIN_ITEMS_COND:
        LOG.info("cond %s %s %s: only %d flaws with size, skipped", kind, src, ds, len(keep))
        return None
    sub = [items[i] for i in keep]
    sz = [float(sizes[i]) for i in keep]
    n, m = errors(sub, kind)
    pre = "" if kind == "miss" else "fa_"
    res: dict[str, object] = {"n_items": len(sub), "all": moment_block(out, f"{pre}cond_{src}_all", ds, n, m)}
    bands = tertiles(sub, sz)
    res["bands"] = []
    terms = []
    for j, bi in enumerate(bands, 1):
        bn, bm = n[bi], m[bi]
        rng = f"{min(sz[i] for i in bi):.3f}-{max(sz[i] for i in bi):.3f} in"
        r = moment_block(out, f"{pre}tertile_{src}_T{j}", ds, bn, bm, note=rng)
        res["bands"].append((rng, len(bi), r["p"], r["rho"]))
        terms.append(item_terms(bn, bm))
    rw = within_rho(terms)
    sd = seed_for(f"{pre}tertile_{src}_within", ds)
    LOG.info("seed %s|%s = %d", f"{pre}tertile_{src}_within", ds, sd)
    rng_ = np.random.default_rng(sd)
    bw = []
    for _ in range(B_MAIN):
        bw.append(within_rho([t[:, rng_.integers(0, t.shape[1], t.shape[1])] for t in terms]))
    lo, hi = ci(np.array(bw))
    out.add(f"{pre}tertile_{src}_within", ds, "rho_within", rw, lo, hi, len(sub), int(n.sum()),
            "band-size weighted, stratified bootstrap")
    res["within"] = (rw, lo, hi)
    res["bb"] = bb_block(out, f"{pre}bb_{src}", ds, n, m, np.log(np.asarray(sz)))
    return res


def cross_block(out: Out, d1: str, d2: str, i1: list[Item], i2: list[Item]) -> dict[str, tuple] | None:
    """Same sample, two methods: conditional miss probability, THERP-form cross rho, phi, and r."""
    b2 = {it.row: it for it in i2}
    pa, pb, bad = [], [], []
    for it in i1:
        o = b2.get(it.row)
        if o is None:
            continue
        if "".join(it.flaw_id.lower().split()) != "".join(o.flaw_id.lower().split()):
            bad.append(f"row {it.row}: {it.flaw_id} vs {o.flaw_id}")
            continue
        pa.append(it)
        pb.append(o)
    if bad:
        LOG.info("cross %s-%s: flaw_id mismatch, rows excluded: %s", d1, d2, "; ".join(bad))
    if len(pa) < 3:
        LOG.info("cross %s-%s: %d common flaws, skipped", d1, d2, len(pa))
        return None
    n1, m1 = errors(pa, "miss")
    n2, m2 = errors(pb, "miss")
    t = np.vstack([m1 / n1, m2 / n2, m1 * (m1 - 1) / (n1 * (n1 - 1)), m2 * (m2 - 1) / (n2 * (n2 - 1)),
                   (m1 / n1) * (m2 / n2)])

    def stats(mean: np.ndarray) -> dict[str, np.ndarray]:
        p1, p2, e1, e2, e12 = mean
        with np.errstate(divide="ignore", invalid="ignore"):
            r1 = (e1 - p1 * p1) / (p1 * (1 - p1))
            r2 = (e2 - p2 * p2) / (p2 * (1 - p2))
            phi = (e12 - p1 * p2) / np.sqrt(p1 * (1 - p1) * p2 * (1 - p2))
            c21, c12 = e12 / p1, e12 / p2
            r = np.where((r1 > 0) & (r2 > 0), phi / np.sqrt(np.abs(r1 * r2)), np.nan)
            return {"p1": p1, "p2": p2, "P2|1": c21, "P1|2": c12, "rho_x12": (c21 - p2) / (1 - p2),
                    "rho_x21": (c12 - p1) / (1 - p1), "phi": phi, "rho1": r1, "rho2": r2, "r": r}

    pt = stats(t.mean(axis=1))
    name = f"{d1}x{d2}"
    sd = seed_for("cross", name)
    LOG.info("seed cross|%s = %d", name, sd)
    bt = stats(t[:, boot_idx(t.shape[1], B_MAIN, sd)].mean(axis=2))
    note = "row totals only: pairs may include one technician doing both methods"
    if not (pt["rho1"] > 0 and pt["rho2"] > 0):
        note += "; r not computed (a same-method rho <= 0)"
    res = {}
    for s in pt:
        lo, hi = ci(np.asarray(bt[s]))
        res[s] = (float(pt[s]), lo, hi)
        out.add("cross", name, s, float(pt[s]), lo, hi, len(pa), int(n1.sum() + n2.sum()), note)
    res["n_items"] = len(pa)
    return res


def fmt(v: tuple, d: int = 3) -> str:
    """'est [lo, hi]' with d decimals."""
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def main() -> None:
    """Run all sections, write the long table and the log with human-readable tables at the end."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("rows", "teardown", "datasets", "join-out", "out", "log"):
        ap.add_argument(f"--{a}", required=True, type=Path)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.log, mode="w", encoding="utf-8"), logging.StreamHandler()])
    out = Out()
    items = load_rows(args.rows)
    order: list[str] = []
    meta: dict[str, Item] = {}
    for it in items:
        if it.dataset not in meta:
            order.append(it.dataset)
            meta[it.dataset] = it
    by: dict[tuple[str, str], list[Item]] = defaultdict(list)
    for it in items:
        if it.n >= MIN_N:
            by[("miss" if it.asterisk == 0 else "fa", it.dataset)].append(it)
    dropped = [f"{it.figure} r{it.row} {it.flaw_id} n={it.n}" for it in items if it.n < MIN_N]
    LOG.info("Rows with k,n: %d; dropped for n < %d: %d (%s)", len(items), MIN_N, len(dropped), "; ".join(dropped))

    # section 5 first: teardown sizes are needed for section 3
    radial = teardown_join(args.rows, args.teardown, args.datasets, args.join_out)
    for it in items:
        it.radial = radial.get((it.figure, it.row))

    # sections 1 and 2
    main_res: dict[tuple[str, str], dict] = {}
    pend_rows: list[str] = []
    for kind, label in (("miss", "miss"), ("fa", "false_call")):
        for ds in order:
            its = by.get((kind, ds), [])
            if not its:
                continue
            n, m = errors(its, kind)
            r = moment_block(out, label, ds, n, m)
            c2p, pp, rp = pooled_pair(n, m)
            for s, v in (("c2_pair", c2p), ("p_pool", pp), ("rho_pair", rp)):
                out.add(label + "_pooled", ds, s, v, n_items=len(its), n_insp=int(n.sum()),
                        note="pair-pooled point estimate")
            r["pooled"] = (c2p, pp, rp)
            r["n_items"], r["n_insp"] = len(its), int(n.sum())
            if any(f in ("k", "n") for it in its for f in it.pending_fields):
                for var in ("e1", "e2"):
                    vn, vm = errors(its, kind, var)
                    d = derived(*item_terms(vn, vm).mean(axis=1))
                    out.add(label + "_pending", ds, f"rho_{var}", float(d["rho"]), n_items=len(its),
                            n_insp=int(vn.sum()), note=f"pending k/n replaced by entry {var[-1]} readings")
                    out.add(label + "_pending", ds, f"diff_{var}", float(d["rho"]) - r["rho"][0], n_items=len(its),
                            note="rho(entry readings) - rho(adjudicated)")
                    r[f"rho_{var}"] = float(d["rho"])
                pr = [f"{it.figure} r{it.row} {it.flaw_id} " + ",".join(
                    f"{f}: adj={getattr(it, f)} e1={getattr(it, f + '_e1')} e2={getattr(it, f + '_e2')}"
                    for f in it.pending_fields if f in ("k", "n")) for it in its
                    if any(f in ("k", "n") for f in it.pending_fields)]
                pend_rows.append(f"{label} {ds}: " + "; ".join(pr))
            main_res[(kind, ds)] = r

    # section 3
    cond: dict[tuple[str, str, str], dict] = {}
    for kind in ("miss", "fa"):
        for ds in order:
            its = by.get((kind, ds), [])
            if len(its) < MIN_ITEMS_COND:
                continue
            for src in (("catalogued", "radial") if kind == "miss" else ("catalogued",)):
                res = size_block(out, kind, ds, its, src)
                if res is not None:
                    cond[(kind, ds, src)] = res

    # section 4
    cross: dict[str, dict] = {}
    samples: dict[str, list[str]] = defaultdict(list)
    for ds in order:
        if ("miss", ds) in main_res:
            samples[meta[ds].sample].append(ds)
    for dss in samples.values():
        for d1, d2 in itertools.combinations(dss, 2):
            res = cross_block(out, d1, d2, by[("miss", d1)], by[("miss", d2)])
            if res is not None:
                cross[f"{d1}x{d2}"] = res

    # section 6
    for ds in order:
        r = main_res.get(("miss", ds))
        if r is None:
            continue
        p = r["p"][0]
        out.add("two_three", ds, "E2_obs", *r["E2"], r["n_items"], r["n_insp"])
        out.add("two_three", ds, "E2_indep", p * p, n_items=r["n_items"])
        out.add("two_three", ds, "E3_obs", *r["E3"], r["n_items"], r["n_insp"])
        out.add("two_three", ds, "E3_indep", p ** 3, n_items=r["n_items"])
        for lab, rho in THERP:
            c = p + rho * (1 - p)
            out.add("two_three", ds, f"E2_{lab}", p * c, n_items=r["n_items"], note=f"THERP rho={rho:.4f}")
            out.add("two_three", ds, f"E3_{lab}", p * c * c, n_items=r["n_items"], note=f"THERP rho={rho:.4f}, p*c*c")

    # section 7
    summ: list[tuple[str, str, list[float]]] = []
    for kind, label in (("miss", "miss"), ("fa", "false_call")):
        groups: dict[str, list[float]] = defaultdict(list)
        for ds in order:
            r = main_res.get((kind, ds))
            if r is not None:
                groups["all"].append(r["rho"][0])
                groups[meta[ds].operation].append(r["rho"][0])
        for g, vals in groups.items():
            v = np.asarray(vals)
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            for s, x in (("n_datasets", len(v)), ("median", med), ("q1", q1), ("q3", q3), ("min", v.min()),
                         ("max", v.max())):
                out.add("summary_" + label, g, s, float(x), note="rho across data sets (flaw-weighted moments)")
            summ.append((label, g, vals))

    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["analysis", "dataset", "stat", "est", "lo", "hi", "n_items", "n_insp",
                                           "note"])
        w.writeheader()
        for row in out.rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    report(main_res, cond, cross, summ, pend_rows, order, meta, by)


def report(main_res: dict, cond: dict, cross: dict, summ: list, pend_rows: list[str], order: list[str],
           meta: dict[str, Item], by: dict) -> None:
    """Human-readable tables and checks at the end of the log."""
    L = LOG.info
    for kind, title in (("miss", "MISSES (confirmed cracks, error = miss)"),
                        ("fa", "FALSE CALLS (unconfirmed sites, error = call)")):
        L("")
        L("==== Table: %s; flaw-weighted, 95%% flaw bootstrap B=%d", title, B_MAIN)
        L("%-6s %-15s %4s %6s %-22s %-22s %-22s %-20s %-22s %s", "data", "operation", "I", "insp", "p", "c2", "rho",
          "A2", "c3", "pair-pooled c2 / p / rho")
        for ds in order:
            r = main_res.get((kind, ds))
            if r is None:
                continue
            c2p, pp, rp = r["pooled"]
            L("%-6s %-15s %4d %6d %-22s %-22s %-22s %-20s %-22s %.3f / %.3f / %.3f", ds, meta[ds].operation,
              r["n_items"], r["n_insp"], fmt(r["p"]), fmt(r["c2"]), fmt(r["rho"]), fmt(r["A2"], 2), fmt(r["c3"]),
              c2p, pp, rp)
    L("")
    L("==== Pending rows: rho with pending k/n replaced by the two entries' original readings")
    for s in pend_rows:
        L("  %s", s)
    for (kind, ds), r in main_res.items():
        if "rho_e1" in r:
            L("  %-10s %-6s rho adj=%.4f entry1=%.4f (diff %+.4f) entry2=%.4f (diff %+.4f)", kind, ds, r["rho"][0],
              r["rho_e1"], r["rho_e1"] - r["rho"][0], r["rho_e2"], r["rho_e2"] - r["rho"][0])
    L("")
    L("==== Table: conditioning on flaw size (tertiles; beta-binomial logit mu = a + b ln size, rho_cond = 1/(1+s))")
    L("%-4s %-6s %-10s %3s %-22s | %-38s | %-38s | %-38s | %-22s | %-22s %-22s %-22s %6s", "kind", "data", "size",
      "I", "rho (same flaws)", "T1 range I p rho", "T2", "T3", "rho within-band", "BB beta", "BB rho_cond",
      "BB rho (no cov)", "LR")
    for (kind, ds, src), r in cond.items():
        bands = [f"{b[0]} {b[1]} {b[2][0]:.2f} {b[3][0]:.3f}" for b in r["bands"]]
        bb = r["bb"]
        L("%-4s %-6s %-10s %3d %-22s | %-38s | %-38s | %-38s | %-22s | %-22s %-22s %-22s %6.1f", kind, ds, src,
          r["n_items"], fmt(r["all"]["rho"]), *bands, fmt(r["within"]), fmt(bb["beta"], 2), fmt(bb["rho_cond"]),
          fmt(bb["rho_bb0"]), bb["lr"][0])
    L("  tertile rho intervals (flaw bootstrap within band):")
    for (kind, ds, src), r in cond.items():
        L("  %-4s %-6s %-10s T1 %s  T2 %s  T3 %s", kind, ds, src, *(fmt(b[3]) for b in r["bands"]))
    L("")
    L("==== Table: cross-method pairs within a sample (misses; same flaws, matched by row and flaw_id)")
    L("  P2|1 = P(method 2 misses | method 1 missed); rho_x12 = (P2|1 - p2)/(1 - p2); phi symmetric; "
      "r = phi/sqrt(rho1 rho2). Row totals only: a pair may be the same technician on both methods.")
    L("%-9s %3s %-22s %-22s %-22s %-22s %-22s %-22s %-22s %-22s %-22s", "pair", "I", "p1", "p2", "P2|1", "rho_x12",
      "rho_x21", "phi", "rho1 (same flaws)", "rho2 (same flaws)", "r")
    for name, r in cross.items():
        L("%-9s %3d %-22s %-22s %-22s %-22s %-22s %-22s %-22s %-22s %-22s", name, r["n_items"], fmt(r["p1"]),
          fmt(r["p2"]), fmt(r["P2|1"]), fmt(r["rho_x12"]), fmt(r["rho_x21"]), fmt(r["phi"]), fmt(r["rho1"]),
          fmt(r["rho2"]), fmt(r["r"]) if np.isfinite(r["r"][0]) else "not computed (rho<=0)")
    L("")
    L("==== Table: two and three inspectors all miss (misses); THERP c = p + rho(1-p), LD .05, MD 1/7, HD .5")
    L("%-6s %6s | %-22s %7s %7s %7s %7s | %-22s %7s %7s %7s %7s", "data", "p", "E2 obs", "p^2", "LD", "MD", "HD",
      "E3 obs", "p^3", "LD", "MD", "HD")
    for ds in order:
        r = main_res.get(("miss", ds))
        if r is None:
            continue
        p = r["p"][0]
        cs = [p + rho * (1 - p) for _, rho in THERP]
        L("%-6s %6.3f | %-22s %7.3f %7.3f %7.3f %7.3f | %-22s %7.3f %7.3f %7.3f %7.3f", ds, p, fmt(r["E2"]), p * p,
          *(p * c for c in cs), fmt(r["E3"]), p ** 3, *(p * c * c for c in cs))
    L("")
    L("==== Summary: rho across data sets")
    for label, g, vals in summ:
        v = np.asarray(vals)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        L("  %-10s %-15s k=%2d median=%.3f IQR=[%.3f, %.3f] min=%.3f max=%.3f", label, g, len(v), med, q1, q3,
          v.min(), v.max())
    L("")
    L("==== Checks")
    r = main_res.get(("miss", "AET"))
    if r is not None:
        L("  AET vs a separate calculation on 42 flaws (p 0.463, c2 0.550, rho 0.162): p=%.3f c2=%.3f rho=%.3f I=%d insp=%d",
          r["p"][0], r["c2"][0], r["rho"][0], r["n_items"], r["n_insp"])
    L("  Berens & Hovey 1981 Table A.1 (flaws x inspections) vs ours (misses, n >= 3):")
    for ds, (bf, bn) in BERENS.items():
        its = by.get(("miss", ds), [])
        if not its:
            L("    %-4s Berens %dx%d; ours: none", ds, bf, bn)
            continue
        ns = sorted(it.n for it in its)
        L("    %-4s Berens %2dx%-3d ours %2d flaws, n median %d (range %d-%d)%s", ds, bf, bn, len(its),
          int(np.median(ns)), ns[0], ns[-1], "" if len(its) == bf else f"  diff flaws {len(its) - bf:+d}")


if __name__ == "__main__":
    main()


