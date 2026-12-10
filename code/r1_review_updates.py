"""Nine small tables (blocks A-I) computed from the data and the result files of the other scripts.

Estimator (all blocks, items weighted equally): item i with n_i judgements and k_i errors;
p = mean(k/n), E2 = mean[k(k-1)/(n(n-1))], E3 = mean[k(k-1)(k-2)/(n(n-1)(n-2))] over items with n >= 3,
c2 = E2/p, c3 = E3/E2, rho = (c2 - p)/(1 - p).
"Forensic five" = the five PRES miss-type cells of twoway_r1.csv (fbi FE, latent2025 FE, footwear FE_strict,
blood FalsePrompt_D, blood TruePrompt_E), rebuilt with r1_twoway.build_matrix; "NDE 13" = the 13 data sets with
analysis=miss in nde_r1.csv, rebuilt from havecracks_rowtotals_m.csv with r1_nde.load_rows / errors (n >= 3);
"visual" = spencer1996_table8.csv flaws 1-15 (r1_psa_example.spencer_rho logic).

  A out-of-sample predictive check: c2_2025 predicted from rho_2011 (fingerprint false exclusions).
  B three all err: observed E3 against the chain p c2^2, independence p^3 and THERP moderate p c_MD^2.
  C size conditioning in one model: beta-binomial rho without and with ln size (nde_r1.csv bb_catalogued).
  D item-weighted against pair-pooled p, c2, rho.
  E false calls: bias-corrected rho = rho + max(rho,0)/I + rho_person/J.
  F examiners with complete and incomplete answer sets (r1_missing.py threshold), four forensic cells.
  G NDE 13: shifted nominal-99% interval (nde_margins_r1.csv corrected) and its simulated coverage (coverage_bc).
  H A2 = E2/p^2, lognormal equivalent EF (r1_psa_example formulas) and logit-normal moment match.
  I worked example: two-person check with independent verification at p = 0.001, 0.003, 0.01.
Intervals: 95% percentile, items resampled only (forensic: whole clusters as r1_twoway.boot_weights 'items';
NDE and visual: flaws), B = --boot, seeds zlib.crc32("r1_review_updates|<block>|<dataset>|<group>") % 2**32.
Sibling scripts are imported by file path (left untouched). No examiner-level numbers are written.

Run (from spike/):
/bin/bash -c 'uv run --no-project \
  --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with scipy==1.18.1 --with openpyxl==3.1.5 \
  python -I r1_review_updates.py --code-dir . --fbi ../data/external/latent2011/fbi_testresponses.txt \
  --footwear ../data/external/footwear2022/FootBB_PublicData_2021-09-29.xlsx \
  --blood ../data/external/blood2021/data.xlsx \
  --latent2025 ../data/external/latent2025/1-s2.0-S0379073825000957-mmc2.xlsx \
  --twoway twoway_r1.csv --nde nde_r1.csv --margins ../data/derived/nde_margins_r1.csv --nde-cols nde_cols_r1.csv \
  --rows ../data/nde/havecracks_rowtotals_m.csv --cols ../data/nde/havecracks_coltotals_m.csv \
  --spencer ../data/nde/spencer1996_table8.csv --out review_updates.csv --log review_updates.log --boot 2000'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ next to the imported scripts

import argparse
import csv
import importlib.util
import logging
import os
import time
import zlib
from collections import Counter
from pathlib import Path
from types import ModuleType

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # single thread

import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.special import expit, logit

LOG = logging.getLogger(__name__)
NAN = float("nan")
FORENSIC5 = (("fbi", "FE"), ("latent2025", "FE"), ("footwear", "FE_strict"), ("blood", "FalsePrompt_D"),
             ("blood", "TruePrompt_E"))
THERP = {"zero": 0.0, "low": 0.05, "moderate": 1 / 7, "high": 0.5}
BAD_STATUS = {"pending", "conflict", "empty"}  # as r1_nde_cols.py
MIN_N_PERSON_NDE = 5
D_FIGS = {"D-UT": "5-9", "D-EH": "5-10", "D-EX": "5-11"}
RHO_PERSON_EF = (0.18, 0.25)
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(80)
GH_W = GH_W / GH_W.sum()
Data = dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]  # name -> (n, k, cluster index)


def load_module(name: str, path: Path) -> ModuleType:
    """Import a module from its file path (registered in sys.modules so dataclasses resolve).

    Args:
        name: module name to register.
        path: path of the .py file.
    Returns:
        The executed module.
    Raises:
        ImportError: if the file cannot be loaded.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Out:
    """Long output table block,dataset,stat,est,lo,hi,note."""

    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []

    def add(self, block: str, dataset: str, stat: str, est: float, lo: float = NAN, hi: float = NAN,
            note: str = "") -> None:
        """Append one statistic."""
        self.rows.append({"block": block, "dataset": dataset, "stat": stat, "est": est, "lo": lo, "hi": hi,
                          "note": note})

    def write(self, path: Path) -> None:
        """Write all rows (floats with 6 significant digits)."""
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["block", "dataset", "stat", "est", "lo", "hi", "note"])
            w.writeheader()
            for r in self.rows:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def seed_of(*parts: str) -> int:
    """Seed from zlib.crc32 of the '|'-joined parts."""
    return zlib.crc32("|".join(("r1_review_updates",) + parts).encode()) % 2**32


def boot_w(cl: np.ndarray, B: int, seed: int) -> np.ndarray:
    """Item weights (B, I) from whole-cluster multinomial draws (clusters = items when cl is arange)."""
    nc = int(cl.max()) + 1
    rng = np.random.default_rng(seed)
    return rng.multinomial(nc, np.full(nc, 1 / nc), size=B).astype(float)[:, cl]


def moments(n: np.ndarray, k: np.ndarray, W: np.ndarray) -> dict[str, np.ndarray]:
    """Item-weighted moments and derived quantities for weight rows W (B, I); arrays of shape (B,).

    Args:
        n: judgements per item; k: errors per item (n >= 2 everywhere).
        W: item weights, one row per replicate (a single row of ones gives the point estimate).
    Returns:
        p, E2, E3, c2, c3, rho, chain = p c2^2, ratio = E3/chain, diff = E3 - chain, A2 = E2/p^2.
    """
    m3 = (n >= 3).astype(float)
    t1, t2 = k / n, k * (k - 1) / (n * (n - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        t3 = np.where(n >= 3, k * (k - 1) * (k - 2) / (n * (n - 1) * (n - 2)), 0.0)
        sw = W.sum(axis=1)
        p, e2 = W @ t1 / sw, W @ t2 / sw
        e3 = W @ t3 / (W @ m3)
        c2 = e2 / p
        chain = p * c2 * c2
        return {"p": p, "E2": e2, "E3": e3, "c2": c2, "c3": e3 / e2, "rho": (c2 - p) / (1 - p), "chain": chain,
                "ratio": e3 / chain, "diff": e3 - chain, "A2": e2 / (p * p)}


def ci(x: np.ndarray) -> tuple[float, float]:
    """95% percentile interval over finite draws."""
    x = x[np.isfinite(x)]
    if x.size < 2:
        return NAN, NAN
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def point(n: np.ndarray, k: np.ndarray) -> dict[str, float]:
    """Point estimates of moments()."""
    return {s: float(v[0]) for s, v in moments(n, k, np.ones((1, len(n)))).items()}


def boot(n: np.ndarray, k: np.ndarray, cl: np.ndarray, B: int, seed: int) -> dict[str, tuple[float, float]]:
    """Item (cluster) bootstrap intervals of every quantity of moments()."""
    return {s: ci(v) for s, v in moments(n, k, boot_w(cl, B, seed)).items()}


def pooled(n: np.ndarray, k: np.ndarray) -> dict[str, float]:
    """Pair-pooled p = sum k / sum n, c2 = sum k(k-1) / sum k(n-1), rho."""
    p = float(k.sum() / n.sum())
    c2 = float((k * (k - 1)).sum() / (k * (n - 1)).sum())
    return {"p": p, "c2": c2, "rho": (c2 - p) / (1 - p)}


def fci(pt: dict[str, float], bi: dict[str, tuple[float, float]], s: str, d: int = 3) -> str:
    """'est [lo,hi]' of one quantity with d decimals."""
    return f"{pt[s]:.{d}f} [{bi[s][0]:.{d}f},{bi[s][1]:.{d}f}]"


def three(x: np.ndarray) -> tuple[float, float, float]:
    """Min, median, max."""
    return float(np.min(x)), float(np.median(x)), float(np.max(x))


# ---------------------------------------------------------------- data


def forensic_data(rt: ModuleType, data: dict) -> Data:
    """Per-item (n, k, cluster) of the five forensic cells, from r1_twoway.build_matrix."""
    out: Data = {}
    for ds, mode in FORENSIC5:
        c = next(x for x in rt.cells() if x.dataset == ds and x.mode == mode and x.denom == "PRES"
                 and not x.drop_top)
        m = rt.build_matrix(data[ds], c)
        out[f"{ds}/{mode}"] = (m.X.sum(axis=1), m.Y.sum(axis=1), m.cl)
    return out


def nde_data(rn: ModuleType, rows: Path, kind: str) -> tuple[Data, dict[str, list]]:
    """Per-flaw (n, errors) of each Have Cracks data set (misses on confirmed, calls on unconfirmed sites, n >= 3).

    Returns:
        Data keyed by data set in file order, and the Items per data set.
    """
    items = rn.load_rows(rows)
    order: list[str] = []
    by: dict[str, list] = {}
    for it in items:
        if it.n >= rn.MIN_N and it.asterisk == (0 if kind == "miss" else 1):
            if it.dataset not in by:
                order.append(it.dataset)
                by[it.dataset] = []
            by[it.dataset].append(it)
    out: Data = {}
    for ds in order:
        n, m = rn.errors(by[ds], kind)
        out[ds] = (n, m, np.arange(len(n)))
    return out, by


def spencer_data(path: Path, max_flaw: int, cols: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Visual inspection, flaws 1..max_flaw: n = recorded results, k = misses (entries '0'), as r1_psa_example."""
    ns, ks = [], []
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["flaw"]) <= max_flaw:
                v = [r[c] for c in cols if r[c] != ""]
                ns.append(len(v))
                ks.append(sum(1 for x in v if x == "0"))
    n, k = np.asarray(ns, float), np.asarray(ks, float)
    return n, k, np.arange(len(n))


def read_csv(path: Path) -> list[dict[str, str]]:
    """All rows of a CSV file."""
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def nde_get(nde: list[dict[str, str]], analysis: str, ds: str, stat: str) -> tuple[float, float, float, int]:
    """(est, lo, hi, n_items) of one nde_r1.csv row; ValueError when missing or duplicated."""
    hit = [r for r in nde if r["analysis"] == analysis and r["dataset"] == ds and r["stat"] == stat]
    if len(hit) != 1:
        raise ValueError(f"nde_r1.csv {analysis}/{ds}/{stat}: {len(hit)} rows")
    r = hit[0]
    return float(r["est"]), float(r["lo"]), float(r["hi"]), int(r["n_items"])


def techs_n5(cols: list[dict[str, str]], ds: str) -> int:
    """Technicians of a data set with a valid N (status not pending/conflict/empty) and N >= 5."""
    return sum(1 for c in cols if c["dataset"] == ds and c["st_N"] not in BAD_STATUS and c["N"].strip()
               and int(c["N"]) >= MIN_N_PERSON_NDE)


# ---------------------------------------------------------------- blocks A-D


def block_a(out: Out, tw: dict[tuple[str, str], dict[str, str]]) -> None:
    """Predict c2 of fingerprint 2025 false exclusions from rho of fingerprint 2011."""
    r11, r25 = tw[("fbi", "FE")], tw[("latent2025", "FE")]
    rho, rlo, rhi = (float(r11[x]) for x in ("rho", "rho_twoway_lo", "rho_twoway_hi"))
    p25 = float(r25["p"])
    c2, clo, chi = (float(r25[x]) for x in ("c2", "c2_twoway_lo", "c2_twoway_hi"))

    def pred(r: float) -> float:
        return p25 + r * (1 - p25)

    ds = "latent2025/FE"
    out.add("A", "fbi/FE", "rho_2011", rho, rlo, rhi, "twoway_r1.csv, two-way bootstrap 95%")
    out.add("A", ds, "p_2025", p25, note="twoway_r1.csv")
    out.add("A", ds, "pred_c2_from_rho2011", pred(rho), pred(rlo), pred(rhi), "interval: rho_2011 interval ends")
    for lab, r in THERP.items():
        out.add("A", ds, f"pred_c2_{lab}", pred(r), note=f"rho = {r:.4g}")
    out.add("A", ds, "obs_c2", c2, clo, chi, "twoway_r1.csv, two-way bootstrap 95%")
    L = LOG.info
    L("")
    L("==== A  out-of-sample: c2 of fingerprint 2025 false exclusions predicted as p_2025 + rho (1 - p_2025)")
    L("  rho_2011 = %.4f [%.4f, %.4f] (two-way 95%%); p_2025 = %.4f", rho, rlo, rhi, p25)
    L("  %-28s %8s  %s", "source", "c2", "interval / inside observed interval?")
    L("  %-28s %8.4f  [%.4f, %.4f]", "observed 2025", c2, clo, chi)
    L("  %-28s %8.4f  [%.4f, %.4f]  %s", "predicted from rho_2011", pred(rho), pred(rlo), pred(rhi),
      "yes" if clo <= pred(rho) <= chi else "no")
    for lab, r in THERP.items():
        v = pred(r)
        L("  %-28s %8.4f  %s", f"{lab} (rho {r:.4g})", v, "inside" if clo <= v <= chi else "outside")


def block_b(out: Out, sets: dict[str, tuple[str, tuple]], B: int) -> None:
    """Three all err: observed E3 against chain, independence and THERP moderate."""
    L = LOG.info
    L("")
    L("==== B  three independent persons all err: observed E3 vs chain p c2^2 (c2 measured), p^3, THERP MD p c_MD^2")
    L("  intervals: items resampled only, B=%d", B)
    L("  %-24s %4s %6s | %-24s %8s %8s %8s | %-24s %-26s | %-22s %-22s", "data", "I", "p", "E3 obs [95%]", "chain",
      "p^3", "MD", "obs/chain [95%]", "obs-chain [95%]", "c3 [95%]", "c2 [95%]")
    for name, (grp, (n, k, cl)) in sets.items():
        pt = point(n, k)
        bi = boot(n, k, cl, B, seed_of("B", grp, name))
        p = pt["p"]
        c_md = p + THERP["moderate"] * (1 - p)
        out.add("B", name, "E3_obs", pt["E3"], *bi["E3"], f"{grp}; I={len(n)}")
        out.add("B", name, "E3_chain", pt["chain"], *bi["chain"], "p c2^2, c2 measured on the same data")
        out.add("B", name, "E3_indep", p ** 3)
        out.add("B", name, "E3_therp_MD", p * c_md * c_md, note="p (p + (1-p)/7)^2")
        out.add("B", name, "ratio_obs_chain", pt["ratio"], *bi["ratio"])
        out.add("B", name, "diff_obs_chain", pt["diff"], *bi["diff"])
        out.add("B", name, "c3", pt["c3"], *bi["c3"])
        out.add("B", name, "c2", pt["c2"], *bi["c2"])
        out.add("B", name, "p", p, *bi["p"])

        L("  %-24s %4d %6.3f | %-24s %8.4f %8.4f %8.4f | %-24s %-26s | %-22s %-22s", name, len(n), p,
          fci(pt, bi, "E3", 4), pt["chain"], p ** 3, p * c_md * c_md, fci(pt, bi, "ratio", 2), fci(pt, bi, "diff", 4),
          fci(pt, bi, "c3"), fci(pt, bi, "c2"))


def block_c(out: Out, nde: list[dict[str, str]]) -> None:
    """Beta-binomial rho without and with ln size, side by side."""
    dss = list(dict.fromkeys(r["dataset"] for r in nde if r["analysis"] == "bb_catalogued"))
    L = LOG.info
    L("")
    L("==== C  size conditioning in one model (beta-binomial, nde_r1.csv bb_catalogued; intervals as stored, "
      "flaw bootstrap B=500)")
    L("  %-6s %4s | %-26s | %-26s | %8s", "data", "I", "rho_bb0 (no size) [95%]", "rho_cond (ln size) [95%]", "diff")
    v0, v1 = [], []
    for ds in dss:
        a = nde_get(nde, "bb_catalogued", ds, "rho_bb0")
        b = nde_get(nde, "bb_catalogued", ds, "rho_cond")
        out.add("C", ds, "rho_bb0", a[0], a[1], a[2], f"I={a[3]}")
        out.add("C", ds, "rho_cond", b[0], b[1], b[2], f"I={b[3]}")
        out.add("C", ds, "diff_cond_minus_bb0", b[0] - a[0])
        v0.append(a[0])
        v1.append(b[0])
        L("  %-6s %4d | %.3f [%.3f, %.3f]       | %.3f [%.3f, %.3f]       | %+8.3f", ds, a[3], *a[:3], *b[:3],
          b[0] - a[0])
    for lab, v in (("rho_bb0", v0), ("rho_cond", v1)):
        mn, md, mx = three(np.asarray(v))
        for s, x in (("median", md), ("min", mn), ("max", mx)):
            out.add("C", f"all_{len(v)}", f"{lab}_{s}", x)
        L("  %-9s over %d sets: median %.3f, min %.3f, max %.3f", lab, len(v), md, mn, mx)


def block_d(out: Out, sets: dict[str, tuple[str, tuple]], nde: list[dict[str, str]]) -> list[str]:
    """Item-weighted against pair-pooled p, c2, rho; returns check lines (NDE pooled vs nde_r1.csv)."""
    L = LOG.info
    checks: list[str] = []
    L("")
    L("==== D  item-weighted (mean over items) vs pair-pooled (p = sum k/sum n, c2 = sum k(k-1)/sum k(n-1))")
    L("  %-24s %4s | %7s %7s %7s | %7s %7s %7s | %8s %8s %8s", "data", "I", "p_eq", "c2_eq", "rho_eq", "p_pool",
      "c2_pool", "rho_pool", "d p", "d c2", "d rho")
    for name, (grp, (n, k, _)) in sets.items():
        if grp == "visual":
            continue
        e, q = point(n, k), pooled(n, k)
        for s in ("p", "c2", "rho"):
            out.add("D", name, f"{s}_eq", e[s], note=grp)
            out.add("D", name, f"{s}_pool", q[s], note=grp)
            out.add("D", name, f"diff_{s}", q[s] - e[s], note="pooled - item-weighted")
        L("  %-24s %4d | %7.4f %7.4f %7.4f | %7.4f %7.4f %7.4f | %+8.4f %+8.4f %+8.4f", name, len(n), e["p"],
          e["c2"], e["rho"], q["p"], q["c2"], q["rho"], q["p"] - e["p"], q["c2"] - e["c2"], q["rho"] - e["rho"])
        if grp == "nde":
            ref = nde_get(nde, "miss_pooled", name, "rho_pair")[0]
            ok = f"{q['rho']:.6g}" == f"{ref:.6g}"
            checks.append(f"{'OK ' if ok else 'BAD'} D {name} rho_pool {q['rho']:.6g} vs nde_r1.csv miss_pooled "
                          f"rho_pair {ref:.6g}")
    return checks


# ---------------------------------------------------------------- blocks E-I


def block_e(out: Out, nde: list[dict[str, str]], by_fa: dict[str, list], ncols: list[dict[str, str]],
            cols: list[dict[str, str]]) -> list[str]:
    """Bias-corrected false-call rho = rho + max(rho, 0)/I + rho_person/J; returns check lines."""
    L = LOG.info
    checks: list[str] = []
    dss = [r["dataset"] for r in nde if r["analysis"] == "false_call" and r["stat"] == "rho"]
    L("")
    L("==== E  false calls: rho_bc = rho + max(rho,0)/I + rho_person/J (D: rho_person, J from nde_cols_r1.csv "
      "A_person; E, F: J = technicians with N >= 5, rho_person 0.18 and 0.25)")
    L("  %-5s %8s %3s %-14s | %8s %4s | %8s %8s | %-20s", "data", "rho", "I", "insp min/med/max", "rho_P", "J",
      "b_item", "b_person", "rho_bc")
    for ds in dss:
        rho, _, _, I = nde_get(nde, "false_call", ds, "rho")
        ns = np.asarray([it.n for it in by_fa[ds]], float)
        checks.append(f"{'OK ' if len(ns) == I else 'BAD'} E {ds} sites from rows {len(ns)} vs nde_r1.csv I {I}")
        mn, md, mx = three(ns)
        b_item = max(rho, 0.0) / I
        out.add("E", ds, "rho_hat", rho, note="nde_r1.csv false_call")
        out.add("E", ds, "I_sites", float(I))
        for s, v in (("insp_min", mn), ("insp_median", md), ("insp_max", mx)):
            out.add("E", ds, s, v, note="inspections per site, havecracks_rowtotals.csv asterisk 1, n >= 3")
        out.add("E", ds, "b_item", b_item, note="max(rho,0)/I")
        if ds in D_FIGS:
            hit = [r for r in ncols if r["analysis"] == "A_person" and r["figure"] == D_FIGS[ds]
                   and r["dataset"] == ds and r["stat"] == "rho_person"]
            if len(hit) != 1:
                raise ValueError(f"nde_cols_r1.csv A_person {ds}: {len(hit)} rows")
            rp, J = float(hit[0]["est"]), int(hit[0]["n_tech"])
            corr = rho + b_item + rp / J
            out.add("E", ds, "rho_person", rp, float(hit[0]["lo"]), float(hit[0]["hi"]),
                    f"nde_cols_r1.csv A_person Figure {D_FIGS[ds]}")
            out.add("E", ds, "J", float(J), note="technicians in the person moment (n_tech)")
            out.add("E", ds, "b_person", rp / J, note="rho_person/J")
            out.add("E", ds, "rho_bc", corr)
            L("  %-5s %8.4f %3d %4d %5.0f %4d | %8.4f %4d | %8.5f %8.5f | %.4f", ds, rho, I, mn, md, mx, rp, J,
              b_item, rp / J, corr)
        else:
            J = techs_n5(cols, ds)
            v = [rho + b_item + r / J for r in RHO_PERSON_EF]
            out.add("E", ds, "J", float(J), note="technicians with a valid N >= 5 in havecracks_coltotals.csv")
            for r, x in zip(RHO_PERSON_EF, v):
                out.add("E", ds, f"rho_bc_rp{r:g}", x, note=f"rho_person = {r:g} assumed")
            out.add("E", ds, "rho_bc", NAN, v[0], v[1], "range over rho_person 0.18-0.25 (lo, hi)")
            L("  %-5s %8.4f %3d %4d %5.0f %4d | %8s %4d | %8.5f %-8s | %.4f-%.4f", ds, rho, I, mn, md, mx,
              "0.18/.25", J, b_item, f"{RHO_PERSON_EF[0] / J:.4f}-{RHO_PERSON_EF[1] / J:.4f}", *v)
    return checks


def block_f(out: Out, rt: ModuleType, data: dict, B: int) -> None:
    """Complete vs incomplete examiners (0.9 x median answers per examiner, r1_missing.py) in four cells."""
    L = LOG.info
    L("")
    L("==== F  examiners with complete / incomplete answer sets (answers >= 0.9 x dataset median, r1_missing.py); "
      "each group's own answers, items with >= 2 group answers; items (clusters) resampled, B=%d", B)
    L("  all_n2 = both groups together under the same >= 2 rule (the cells of twoway_r1.csv use >= 3)")
    L("  %-26s %-10s %5s %5s %6s | %-24s %-24s %-24s", "cell", "group", "pers", "items", "resp", "p [95%]",
      "c2 [95%]", "rho [95%]")
    for ds, mode in FORENSIC5[1:]:
        items = data[ds]
        c = next(x for x in rt.cells() if x.dataset == ds and x.mode == mode and x.denom == "PRES"
                 and not x.drop_top)
        per_person: Counter[str] = Counter(ex for _, _, lst in items.values() for ex, _ in lst)
        thr = 0.9 * float(np.median(list(per_person.values())))
        comp = {e for e, v in per_person.items() if v >= thr}
        name = f"{ds}/{mode}"
        out.add("F", name, "threshold_answers", thr, note=f"0.9 x median answers per examiner; {len(comp)} of "
                                                         f"{len(per_person)} examiners complete in the dataset")
        for grp in ("complete", "incomplete", "all_n2"):
            ns, ks, cls, pers = [], [], [], set()
            for pid in sorted(items):
                cl, t, lst = items[pid]
                if t != c.truth:
                    continue
                kept = [(ex, cat) for ex, cat in lst if cat not in c.excl
                        and (grp == "all_n2" or (ex in comp) == (grp == "complete"))]
                if len(kept) < 2:
                    continue
                ns.append(len(kept))
                ks.append(sum(cat in c.err for _, cat in kept))
                cls.append(cl)
                pers.update(ex for ex, _ in kept)
            n, k = np.asarray(ns, float), np.asarray(ks, float)
            _, cl_ix = np.unique(np.array(cls), return_inverse=True)
            pt = point(n, k)
            bi = boot(n, k, cl_ix, B, seed_of("F", name, grp))
            note = f"{grp}: persons {len(pers)}, items {len(n)}, responses {int(n.sum())}, errors {int(k.sum())}"
            for s in ("p", "c2", "rho"):
                out.add("F", name, f"{grp}|{s}", pt[s], *bi[s], note)
            for s, v in (("n_persons", len(pers)), ("n_items", len(n)), ("n_resp", int(n.sum())),
                         ("n_err", int(k.sum()))):
                out.add("F", name, f"{grp}|{s}", float(v))

            L("  %-26s %-10s %5d %5d %6d | %-24s %-24s %-24s", name, grp, len(pers), len(n), int(n.sum()),
              fci(pt, bi, "p"), fci(pt, bi, "c2"), fci(pt, bi, "rho"))


def block_g(out: Out, nde: list[dict[str, str]], margins: list[dict[str, str]], by_miss: dict[str, list],
            cols: list[dict[str, str]]) -> None:
    """NDE 13: shifted nominal-99% interval and its simulated coverage."""
    corr = {(r["dataset"], r["stat"]): r for r in margins if r["block"] == "corrected" and r["cell"] == "miss"}
    cov = {(r["dataset"], r["stat"]): r for r in margins if r["block"] == "coverage_bc" and r["cell"] == "miss"}
    dss = [r["dataset"] for r in nde if r["analysis"] == "miss" and r["stat"] == "rho"]
    L = LOG.info
    L("")
    L("==== G  NDE misses: rho, bias-corrected rho with the item-only percentile 99% interval shifted up "
      "(nde_margins_r1.csv corrected), its simulated coverage (coverage_bc), inspections per flaw, technicians N>=5")
    L("  %-5s %7s | %-26s | %-10s | %-14s | %4s %6s", "data", "rho", "rho_bc [shifted 99%]", "coverage",
      "insp min/med/max", "J5", "J_used")
    for ds in dss:
        rho = nde_get(nde, "miss", ds, "rho")[0]
        sh = corr[(ds, "rho_bc_shift99")]
        est, lo, hi = float(sh["est"]), float(sh["lo"]), float(sh["hi"])
        cv = cov.get((ds, "bc_shift99_cover"))
        ns = np.asarray([it.n for it in by_miss[ds]], float)
        mn, md, mx = three(ns)
        j5, jused = techs_n5(cols, ds), int(float(corr[(ds, "J")]["est"]))
        jnote = "sample E: correction uses the item term only (J_used 0)" if jused == 0 else ""
        out.add("G", ds, "rho_hat", rho, note="nde_r1.csv miss")
        out.add("G", ds, "rho_bc_shift99", est, lo, hi, "nde_margins_r1.csv corrected: rho + b, item-only "
                                                         "percentile 99% shifted by b")
        if cv is None:
            out.add("G", ds, "coverage_shift99", NAN, note="not calibrated (no coverage_bc row)")
            cvs = "not calibrated"
        else:
            out.add("G", ds, "coverage_shift99", float(cv["est"]), note="nde_margins_r1.csv coverage_bc "
                                                                       "bc_shift99_cover, nominal 99%")
            cvs = f"{float(cv['est']):.3f}"
        for s, v in (("insp_min", mn), ("insp_median", md), ("insp_max", mx)):
            out.add("G", ds, s, v, note="inspections per flaw, n >= 3")
        out.add("G", ds, "techs_N5", float(j5), note="valid N >= 5 in havecracks_coltotals.csv")
        out.add("G", ds, "J_used_in_correction", float(jused), note=jnote or "valid k and N, N >= 5")
        L("  %-5s %7.4f | %.4f [%.4f, %.4f]   | %-10s | %4d %4.0f %4d | %4d %6d", ds, rho, est, lo, hi, cvs, mn, md,
          mx, j5, jused)


def logitnormal(p: float, e2: float) -> tuple[float, float, float]:
    """mu, sigma of a logit-normal theta with E[theta] = p, E[theta^2] = e2 (Gauss-Hermite); and max |residual|.

    Returns sigma 0 when e2 <= p^2 (no spread to match).
    """
    if e2 <= p * p:
        return float(logit(p)), 0.0, 0.0

    def fun(z: np.ndarray) -> np.ndarray:
        th = expit(z[0] + np.exp(z[1]) * GH_X)
        m1, m2 = GH_W @ th, GH_W @ (th * th)
        return np.array([logit(m1) - logit(p), np.log(m2) - np.log(e2)])

    sol = least_squares(fun, np.array([float(logit(p)), np.log(0.5)]), bounds=([-30.0, -10.0], [30.0, 3.0]),
                        xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return float(sol.x[0]), float(np.exp(sol.x[1])), float(np.max(np.abs(fun(sol.x))))


def block_h(out: Out, sets: dict[str, tuple[str, tuple]], rpe: ModuleType) -> None:
    """A2, lognormal equivalent EF and logit-normal sigma with its 95th percentile / median."""
    L = LOG.info
    L("")
    L("==== H  error factor check: A2 = E2/p^2; lognormal EF = exp(1.645 sqrt(ln A2)) (r1_psa_example); "
      "logit-normal (mu, sigma) matching p and E2, ratio = q95/median = expit(mu+1.645 sigma)/expit(mu)")
    L("  %-24s %7s %7s %7s | %7s | %7s %7s %8s | %s", "data", "p", "rho", "A2", "EF_LN", "sigma", "mu", "q95/med",
      "resid")
    for name, (grp, (n, k, _)) in sets.items():
        pt = point(n, k)
        a2 = pt["A2"]
        ef = rpe.ef_from_cv2(a2 - 1)
        mu, sg, res = logitnormal(pt["p"], pt["E2"])
        ratio = float(expit(mu + rpe.Z95 * sg) / expit(mu))
        out.add("H", name, "p", pt["p"], note=grp)
        out.add("H", name, "A2", a2)
        out.add("H", name, "EF_lognormal", ef, note="A2<=1: EF 1" if a2 <= 1 else "")
        out.add("H", name, "logitnormal_mu", mu)
        out.add("H", name, "logitnormal_sigma", sg, note=f"max |residual| {res:.1e}")
        out.add("H", name, "logitnormal_q95_over_median", ratio)
        L("  %-24s %7.4f %7.4f %7.3f | %7.2f | %7.3f %7.3f %8.3f | %.0e", name, pt["p"], pt["rho"], a2, ef, sg, mu,
          ratio, res)


def block_i(out: Out, rpe: ModuleType) -> None:
    """Two-person check with independent verification: P(both err) and the multiple of p^2."""
    L = LOG.info
    meth: list[tuple[str, object]] = [("independent", lambda p: p * p)]
    for lab in ("low", "moderate"):
        r = THERP[lab]
        meth.append((f"THERP_{lab}", lambda p, r=r: p * (p + r * (1 - p))))
    for ef in (2.0, 3.0, 5.0, 10.0):
        cv2 = rpe.cv2_from_ef(ef)
        meth.append((f"shared_lognormal_EF{ef:g}", lambda p, cv2=cv2: p * p * (1 + cv2)))
        for lab in ("low", "moderate"):
            r = THERP[lab]
            meth.append((f"shared_EF{ef:g}+THERP_{lab}",
                         lambda p, cv2=cv2, r=r: (1 - r) * p * p * (1 + cv2) + r * p))
    for r in (0.02, 0.066, 0.12, 0.25):
        meth.append((f"measured_rho{r:g}", lambda p, r=r: p * (p + r * (1 - p))))
    ps = (0.001, 0.003, 0.01)
    L("")
    L("==== I  two persons both err (independent verification); cell = P  [P/p^2]. Shared draw: lognormal mean p, "
      "P = p^2 (1+CV^2); shared + level: (1-rho) p^2 (1+CV^2) + rho p (r1_psa_example Table C)")
    L("  %-28s" + " %22s" * len(ps), "method", *[f"p={p:g}" for p in ps])
    for name, fn in meth:
        cells = []
        for p in ps:
            v = float(fn(p))  # type: ignore[operator]
            out.add("I", f"p={p:g}", f"P_both|{name}", v)
            out.add("I", f"p={p:g}", f"ratio_to_indep|{name}", v / (p * p))
            cells.append(f"{v:.3e} [{v / p / p:7.2f}]")
        L("  %-28s" + " %22s" * len(ps), name, *cells)


# ---------------------------------------------------------------- main


def main() -> None:
    """Load data and result files, run blocks A-I, write the CSV and the log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--code-dir", "--fbi", "--footwear", "--blood", "--latent2025", "--twoway", "--nde", "--margins",
              "--nde-cols", "--rows", "--cols", "--spencer", "--out", "--log"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.log, mode="w", encoding="utf-8"), logging.StreamHandler()])
    t0 = time.time()
    LOG.info("r1_review_updates.py; python %s; numpy %s; scipy %s; boot %d; threads %s; %s", sys.version.split()[0],
             np.__version__, scipy.__version__, args.boot, os.environ.get("OPENBLAS_NUM_THREADS"),
             time.strftime("%Y-%m-%d %H:%M:%S"))
    code = args.code_dir.resolve()
    rt = load_module("r1_twoway", code / "r1_twoway.py")  # imports r1_dependence, r1_oos2025, r1_policy itself
    rd, rp = sys.modules["r1_dependence"], sys.modules["r1_policy"]
    rn = load_module("r1_nde", code / "r1_nde.py")
    rpe = load_module("r1_psa_example", code / "r1_psa_example.py")
    data = {"fbi": rd.load_fbi(str(args.fbi)), "footwear": rd.load_footwear(str(args.footwear)),
            "blood": rd.load_blood(str(args.blood)), "latent2025": rp.load_2025(args.latent2025)}
    twrows = read_csv(args.twoway)
    tw = {(r["dataset"], r["mode"]): r for r in twrows if r["denom"] == "PRES"}
    nde, margins = read_csv(args.nde), read_csv(args.margins)
    ncols, cols = read_csv(args.nde_cols), read_csv(args.cols)
    fo = forensic_data(rt, data)
    miss, by_miss = nde_data(rn, args.rows, "miss")
    _, by_fa = nde_data(rn, args.rows, "fa")
    vis = spencer_data(args.spencer, rpe.SPENCER_MAX_FLAW, rpe.SPENCER_COLS)
    sets: dict[str, tuple[str, tuple]] = {k: ("forensic", v) for k, v in fo.items()}
    sets.update({k: ("nde", v) for k, v in miss.items()})
    sets["visual/spencer1-15"] = ("visual", vis)

    checks: list[str] = []
    for name, (n, k, _) in fo.items():
        ref = tw[tuple(name.split("/"))]  # type: ignore[index]
        pt = point(n, k)
        for s in ("p", "c2", "rho"):
            d = abs(pt[s] - float(ref[s]))
            checks.append(f"{'OK ' if d < 1e-9 else 'BAD'} {name} {s} {pt[s]:.10g} vs twoway_r1.csv {ref[s]} "
                          f"|d| {d:.1e}")
    if len(miss) != 13:
        checks.append(f"BAD NDE miss data sets {len(miss)} (want 13)")
    for ds, (n, k, _) in miss.items():
        pt = point(n, k)
        for s in ("rho", "E3"):
            ref = nde_get(nde, "miss", ds, s)[0]
            checks.append(f"{'OK ' if f'{pt[s]:.6g}' == f'{ref:.6g}' else 'BAD'} NDE {ds} {s} {pt[s]:.6g} vs "
                          f"nde_r1.csv {ref:.6g}")
    sp = rpe.spencer_rho(args.spencer)
    pv = point(vis[0], vis[1])
    checks.append(f"{'OK ' if abs(pv['rho'] - sp[2]) < 1e-12 else 'BAD'} visual rho {pv['rho']:.10g} vs "
                  f"r1_psa_example.spencer_rho {sp[2]:.10g} (flaws {sp[3]})")

    out = Out()
    block_a(out, tw)
    block_b(out, sets, args.boot)
    block_c(out, nde)
    checks += block_d(out, sets, nde)
    checks += block_e(out, nde, by_fa, ncols, cols)
    block_f(out, rt, data, args.boot)
    block_g(out, nde, margins, by_miss, cols)
    block_h(out, sets, rpe)
    block_i(out, rpe)
    out.write(args.out)
    n_bad = sum(x.startswith("BAD") for x in checks)
    LOG.info("")
    LOG.info("==== checks (%d, %d BAD)", len(checks), n_bad)
    for x in checks:
        LOG.info("  %s", x)
    LOG.info("wrote %s (%d rows); done in %.1f s", args.out, len(out.rows), time.time() - t0)
    if n_bad:
        raise SystemExit(f"{n_bad} checks failed")


if __name__ == "__main__":
    main()
