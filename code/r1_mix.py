"""How much does rho change when the mix of easy and hard items changes?

rho = (c2 - p)/(1 - p), c2 = E[theta^2]/E[theta], theta = per-item error probability. rho depends
on how easy and hard items are mixed in the pool. This script re-weights existing results; it reads
no new data and changes no existing script or data file.

Part A (fingerprint 2011, false exclusion on mated pairs): the strata of r1_strata.py (quality,
rating, novalue, q_x_r; data loading and tertiles imported from that module). Per stratum s:
p_s = mean(k/n), E2_s = mean(k(k-1)/(n(n-1))), rho_s. Mix w (sums to 1): p(w) = sum w_s p_s,
E2(w) = sum w_s E2_s, c2(w) = E2(w)/p(w), rho(w) = (c2(w) - p(w))/(1 - p(w)). Mixes: the study's
own (weights = item counts; checked against the ALL row of strata_r1.csv); each stratum alone;
the straight line from the lowest-p stratum to the highest-p stratum, t = 0, 0.1, ..., 1; for
three-stratum splits only, 80/15/5 (easiest/middle/hardest by p_s) and 5/15/80. Intervals for the
single-stratum and 80/15/5 mixes: percentile 95 %, resampling items within strata only (no
resampling of examiners or latents), B = --boot, seed from zlib.crc32.

Part B (Have Cracks misses on confirmed cracks, catalogued flaw size): the beta-binomial
regression of r1_nde.py, mu(s) = expit(alpha + beta ln s), within-size intra-class correlation
rho_c = 1/(1 + exp(log s)), refitted with r1_nde.bb_fit and checked against analysis=bb_catalogued
in nde_r1.csv. E[theta^2 | s] = mu^2 + rho_c mu (1 - mu). For a size distribution:
p = E[mu], E2 = E[mu^2 + rho_c mu(1 - mu)], rho = (E2/p - p)/(1 - p). Distributions: the data
set's own sizes (empirical; printed beside the moment rho of analysis=miss), and lognormal with
median 0.5, 1, 2 times the empirical median and geometric SD g = 1, 1.5, 2, 3 (g = 1 must give
rho = rho_c). Integration: Gauss-Hermite (probabilists', 80 nodes) on ln s, cross-checked with a
20,000-point mid-quantile grid. No intervals in part B.

Run (from spike/):
    /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 \
        --with scipy==1.18.1 --with openpyxl==3.1.5 python -I r1_mix.py \
        --fbi ../data/external/latent2011/fbi_testresponses.txt \
        --lqm ../data/external/latent2011/osf_bb/BlackBox_LQMetricValues.txt \
        --strata-csv strata_r1.csv --rows ../data/nde/havecracks_rowtotals_m.csv \
        --teardown ../data/nde/havecracks_teardown_fig7.csv \
        --datasets ../data/nde/havecracks_datasets.csv --nde-csv nde_r1.csv \
        --out mix_r1.csv --log mix.log --boot 1000'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import importlib.util
import logging
import math
import zlib
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import numpy as np
from scipy.special import expit
from scipy.stats import norm

LOG = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
T_GRID = [round(0.1 * i, 1) for i in range(11)]
MED_FACTORS = (0.5, 1.0, 2.0)
GSDS = (1.0, 1.5, 2.0, 3.0)
GH_NODES = 80
QGRID = 20000
COLS = ["part", "dataset", "stratification", "mix", "p", "c2", "rho", "lo", "hi", "note"]


def load_module(name: str) -> ModuleType:
    """Import a sibling script of spike/ by file path (python -I keeps spike/ off sys.path).

    Args:
        name: module file stem, e.g. 'r1_strata'.

    Returns:
        The loaded module.
    """
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name}.py from {HERE}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def mix_stats(p_s: np.ndarray, e2_s: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(p, c2, rho) of mix w; p_s, e2_s have shape (..., S), w has shape (S,)."""
    p = p_s @ w
    e2 = e2_s @ w
    with np.errstate(divide="ignore", invalid="ignore"):
        c2 = e2 / p
        rho = (c2 - p) / (1 - p)
    return p, c2, rho


def f(v: float, d: int = 4) -> str:
    """Fixed-decimal string; 'nan' for undefined."""
    return "nan" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


# ---------------------------------------------------------------- part A

def read_strata_csv(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """strata_r1.csv -> stratification -> stratum label -> {items, E1, E2}."""
    out: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["stratification"] == "glm":
                continue
            out[r["stratification"]][r["stratum"]] = {"items": float(r["items"]), "E1": float(r["E1"]),
                                                      "E2": float(r["E2"])}
    return out


def part_a(args: argparse.Namespace, rows: list[dict[str, object]]) -> list[str]:
    """Re-weighted rho for the fingerprint strata; returns the summary lines for the log."""
    st = load_module("r1_strata")
    d = st.load(args.fbi, args.lqm)
    q, r, v = st.tertile(d["quality"]), st.tertile(d["rating"]), st.tertile(d["novalue"])
    strat = {"quality": q, "rating": r, "novalue": v, "q_x_r": q * 4 + r}
    base = read_strata_csv(args.strata_csv)
    L = LOG.info
    L("==== PART A: fingerprint 2011 false exclusion (mated pairs, n >= 3), items=%d errors=%d",
      len(d["k"]), int(d["k"].sum()))
    L("  Intervals: 95%% percentile, items resampled within strata only (no examiner or latent resampling), "
      "B=%d", args.boot)
    summary: list[str] = []
    for name, s in strat.items():
        labels = np.unique(s)
        idx = [np.flatnonzero(s == g) for g in labels]
        n_s = np.array([len(i) for i in idx], dtype=float)
        p_s = np.array([d["t1"][i].mean() for i in idx])
        e2_s = np.array([d["t2"][i].mean() for i in idx])
        with np.errstate(divide="ignore", invalid="ignore"):
            rho_s = (e2_s / p_s - p_s) / (1 - p_s)
        seed = zlib.crc32(f"r1_mix|fbi2011_FE|{name}".encode()) % 2**32
        rng = np.random.default_rng(seed)
        bp = np.empty((args.boot, len(labels)))
        be2 = np.empty((args.boot, len(labels)))
        for j, i in enumerate(idx):
            pick = i[rng.integers(0, len(i), size=(args.boot, len(i)))]
            bp[:, j] = d["t1"][pick].mean(axis=1)
            be2[:, j] = d["t2"][pick].mean(axis=1)
        order = np.argsort(p_s, kind="stable")
        L("")
        L("---- stratification %s (strata=%d, seed=%d)", name, len(labels), seed)
        L("  %-8s %5s %7s %8s %8s %8s", "stratum", "items", "errors", "p_s", "E2_s", "rho_s")
        for j, g in enumerate(labels):
            L("  %-8d %5d %7d %8s %8s %8s", g, int(n_s[j]), int(d["k"][idx[j]].sum()), f(p_s[j]), f(e2_s[j], 5),
              f(rho_s[j]))
        mixes: list[tuple[str, np.ndarray, bool, str]] = []
        mixes.append(("study (weights = items)", n_s / n_s.sum(), False, ""))
        for j, g in enumerate(labels):
            w = np.zeros(len(labels))
            w[j] = 1.0
            mixes.append((f"stratum {g} only", w, True, ""))
        lo_j, hi_j = int(order[0]), int(order[-1])
        for t in T_GRID:
            w = np.zeros(len(labels))
            w[lo_j] += 1 - t
            w[hi_j] += t
            mixes.append((f"line t={t:.1f} (stratum {labels[lo_j]} -> {labels[hi_j]})", w, False,
                          "t = share of the highest-p stratum"))
        if len(labels) == 3:
            for lab, ww in (("easy80/mid15/hard5", (0.80, 0.15, 0.05)), ("easy5/mid15/hard80", (0.05, 0.15, 0.80))):
                w = np.zeros(3)
                w[order] = ww
                mixes.append((lab, w, True, f"easy..hard = strata {', '.join(str(labels[o]) for o in order)} by p_s"))
        L("  %-44s %-26s %8s %8s %8s %-20s", "mix", "weights", "p", "c2", "rho", "95% item-only interval")
        rhos: list[float] = []
        for lab, w, want_ci, note in mixes:
            p, c2, rho = (float(x) for x in mix_stats(p_s, e2_s, w))
            lo = hi = float("nan")
            if want_ci:
                _, _, br = mix_stats(bp, be2, w)
                br = br[np.isfinite(br)]
                if br.size:
                    lo, hi = (float(x) for x in np.percentile(br, [2.5, 97.5]))
                nd = args.boot - br.size
                if nd:
                    note = (note + "; " if note else "") + f"{nd} replicates undefined (p=0)"
            if not np.isfinite(rho):
                note = (note + "; " if note else "") + "rho undefined: p = 0 in this mix"
            if want_ci:
                note = (note + "; " if note else "") + "interval: items resampled within strata only"
            rows.append({"part": "A", "dataset": "fbi2011_false_exclusion", "stratification": name, "mix": lab,
                         "p": p, "c2": c2, "rho": rho, "lo": lo, "hi": hi, "note": note})
            if np.isfinite(rho):
                rhos.append(rho)
            wtxt = "/".join(f"{x:.2f}".rstrip("0").rstrip(".") for x in w)
            L("  %-44s %-26s %8s %8s %8s %s", lab, wtxt, f(p), f(c2), f(rho),
              f"[{f(lo)}, {f(hi)}]" if want_ci else "")
        # check 1: study mix against the ALL row of strata_r1.csv
        b = base[name]["ALL"]
        p0, c20, rho0 = (float(x) for x in mix_stats(p_s, e2_s, n_s / n_s.sum()))
        b_rho = (b["E2"] / b["E1"] - b["E1"]) / (1 - b["E1"])
        L("  CHECK study mix vs strata_r1.csv ALL: p diff %.3e, E2 diff %.3e, rho diff %.3e (csv rho %.6f, ours %.6f)",
          p0 - b["E1"], c20 * p0 - b["E2"], rho0 - b_rho, b_rho, rho0)
        for j, g in enumerate(labels):
            bs = base[name].get(str(int(g)))
            if bs is None or int(bs["items"]) != int(n_s[j]):
                L("  CHECK stratum %d: not found or item count differs in strata_r1.csv", g)
            elif abs(bs["E1"] - p_s[j]) > 1e-12 or abs(bs["E2"] - e2_s[j]) > 1e-12:
                L("  CHECK stratum %d: E1/E2 differ from strata_r1.csv (%.3e, %.3e)", g, p_s[j] - bs["E1"],
                  e2_s[j] - bs["E2"])
        L("  CHECK per-stratum items/E1/E2 vs strata_r1.csv: done (only differences are listed above)")
        summary.append(f"A {name:8s}: rho over all mixes min {min(rhos):.4f} max {max(rhos):.4f} "
                       f"(study {rho0:.4f}; undefined mixes excluded)")
    return summary


# ---------------------------------------------------------------- part B

def read_nde_csv(path: Path) -> dict[tuple[str, str, str], float]:
    """nde_r1.csv -> (analysis, dataset, stat) -> est."""
    with open(path, encoding="utf-8") as fh:
        return {(r["analysis"], r["dataset"], r["stat"]): float(r["est"]) for r in csv.DictReader(fh)}


def moments_on(z: np.ndarray, wts: np.ndarray, mu_ln: float, sd_ln: float, a: float, b: float,
               rc: float) -> tuple[float, float, float]:
    """(p, c2, rho) for ln s = mu_ln + sd_ln * z with quadrature weights wts (sum to 1)."""
    mu = expit(a + b * (mu_ln + sd_ln * z))
    p = float(wts @ mu)
    e2 = float(wts @ (mu * mu + rc * mu * (1 - mu)))
    c2 = e2 / p
    return p, c2, (c2 - p) / (1 - p)


def part_b(args: argparse.Namespace, rows: list[dict[str, object]]) -> list[str]:
    """Size-distribution scenarios for the Have Cracks miss regressions; returns summary lines."""
    nd = load_module("r1_nde")
    base = read_nde_csv(args.nde_csv)
    with open(args.datasets, encoding="utf-8") as fh:
        oper = {r["berens_code"].strip(): f"{r['sample']} {r['method']}, {r['operation']}" for r in csv.DictReader(fh)}
    items = nd.load_rows(args.rows)
    order: list[str] = []
    by: dict[str, list] = defaultdict(list)
    for it in items:
        if it.dataset not in order:
            order.append(it.dataset)
        if it.n >= nd.MIN_N and it.asterisk == 0:
            by[it.dataset].append(it)
    gz, gw = np.polynomial.hermite_e.hermegauss(GH_NODES)
    gw = gw / gw.sum()
    qz = norm.ppf((np.arange(QGRID) + 0.5) / QGRID)
    qw = np.full(QGRID, 1.0 / QGRID)
    L = LOG.info
    L("")
    L("==== PART B: Have Cracks misses on confirmed cracks; beta-binomial mu(s) = expit(alpha + beta ln s), "
      "catalogued size (in)")
    L("  Integration: Gauss-Hermite (probabilists', %d nodes) on ln s; cross-check: %d-point mid-quantile grid "
      "(max |rho difference| reported per data set). Teardown file %s not used (catalogued sizes only).",
      GH_NODES, QGRID, args.teardown.name)
    summary: list[str] = []
    for ds in order:
        its = by.get(ds, [])
        if len(its) < nd.MIN_ITEMS_COND:
            continue
        sub = [it for it in its if it.size_cat is not None and it.size_cat > 0]
        if len(sub) < nd.MIN_ITEMS_COND:
            continue
        sz = np.array([it.size_cat for it in sub])
        n, m = nd.errors(sub, "miss")
        fit = nd.bb_fit(n, m, np.log(sz))
        a, b, rc = float(fit[0]), float(fit[1]), float(1 / (1 + math.exp(fit[2])))
        ba, bb_, brc = (base.get(("bb_catalogued", ds, s), float("nan")) for s in ("alpha", "beta", "rho_cond"))
        rho_mom = base.get(("miss", ds, "rho"), float("nan"))
        L("")
        L("---- %s (%s): flaws=%d (of %d with n >= %d), size range %.3f-%.3f in, median %.3f in",
          ds, oper.get(ds, "?"), len(sub), len(its), nd.MIN_N, sz.min(), sz.max(), float(np.median(sz)))
        L("  CHECK refit vs nde_r1.csv bb_catalogued: alpha %.6f vs %.6f (diff %.2e); beta %.6f vs %.6f (diff %.2e); "
          "rho_c %.6f vs %.6f (diff %.2e)", a, ba, a - ba, b, bb_, b - bb_, rc, brc, rc - brc)
        mu = expit(a + b * np.log(sz))
        pe = float(mu.mean())
        e2e = float((mu * mu + rc * mu * (1 - mu)).mean())
        c2e = e2e / pe
        rhoe = (c2e - pe) / (1 - pe)
        L("  empirical sizes: p=%.4f c2=%.4f rho=%.4f | moment rho (nde_r1.csv miss) = %.4f | rho_c = %.4f",
          pe, c2e, rhoe, rho_mom, rc)
        rows.append({"part": "B", "dataset": ds, "stratification": "bb_catalogued ln size", "mix": "empirical sizes",
                     "p": pe, "c2": c2e, "rho": rhoe, "lo": float("nan"), "hi": float("nan"),
                     "note": f"moment rho (nde_r1.csv miss) {rho_mom:.6f}; rho_c {rc:.6f}; alpha {a:.6f}; beta {b:.6f}"})
        med0 = float(np.median(sz))
        L("  %-8s %-6s %8s %8s %8s %8s  %s", "median", "g", "p", "c2", "rho", "rho-rho_c", "mass outside observed range")
        worst = 0.0
        g1_dev = 0.0
        at_g: dict[float, list[float]] = defaultdict(list)
        for fac in MED_FACTORS:
            mln = math.log(med0 * fac)
            for g in GSDS:
                sdl = math.log(g)
                p, c2, rho = moments_on(gz, gw, mln, sdl, a, b, rc)
                rq = moments_on(qz, qw, mln, sdl, a, b, rc)[2]
                worst = max(worst, abs(rho - rq))
                if sdl > 0:
                    out_mass = float(norm.cdf((math.log(sz.min()) - mln) / sdl) + norm.sf((math.log(sz.max()) - mln) / sdl))
                else:
                    out_mass = float(not (sz.min() <= med0 * fac <= sz.max()))
                if g == 1.0:
                    g1_dev = max(g1_dev, abs(rho - rc))
                at_g[g].append(rho)
                lab = f"lognormal median {fac:g}x ({med0 * fac:.3f} in), g={g:g}"
                rows.append({"part": "B", "dataset": ds, "stratification": "bb_catalogued ln size", "mix": lab,
                             "p": p, "c2": c2, "rho": rho, "lo": float("nan"), "hi": float("nan"),
                             "note": f"mass outside observed size range {out_mass:.3f}; Gauss-Hermite {GH_NODES}"})
                L("  %-8s %-6s %8s %8s %8s %+8.4f  %.3f", f"{fac:g}x", f"{g:g}", f(p), f(c2), f(rho), rho - rc, out_mass)
        L("  CHECK g=1 gives rho_c: max |rho - rho_c| = %.2e; Gauss-Hermite vs quantile grid max |diff rho| = %.2e",
          g1_dev, worst)
        summary.append(f"B {ds:4s}: rho_c {rc:.4f}; empirical {rhoe:.4f} (moment {rho_mom:.4f}); "
                       + "; ".join(f"g={g:g}: " + "/".join(f"{x:.4f}" for x in at_g[g]) for g in (1.0, 2.0, 3.0))
                       + " (median 0.5x/1x/2x)")
    return summary


def main() -> None:
    """Write mix_r1.csv and mix.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("fbi", "lqm", "strata-csv", "rows", "teardown", "datasets", "nde-csv", "out", "log"):
        ap.add_argument(f"--{name}", required=True, type=Path)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.log, mode="w", encoding="utf-8"), logging.StreamHandler()])
    rows: list[dict[str, object]] = []
    summ = part_a(args, rows)
    summ += part_b(args, rows)
    LOG.info("")
    LOG.info("==== Summary")
    for s in summ:
        LOG.info("  %s", s)
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
