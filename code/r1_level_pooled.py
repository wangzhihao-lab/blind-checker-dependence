"""Pool the five low-error miss pools: can the low THERP level (rho = 0.05) be excluded, is moderate (1/7) inside?

Pools (miss errors, error rate below 0.2; codes as in r1_level_score / level_score.csv):
  latenta   - fbi / FE / PRES          (2011 latent prints, false exclusion)
  latentb   - latent2025 / FE / PRES   (2025 latent prints, false exclusion)
  footwear  - footwear / FE_strict / PRES
  bloodmiss - blood / TruePrompt_E / PRES  (bloodstain, erroneous exclusion)
  dermmiss  - derm_kurvers2016 / miss / PRES (dermoscopy, missed melanoma)
For each pool, B two-way bootstrap replicates (items and persons resampled independently) of (p, c2, rho) are
drawn with the main analysis' own functions: r1_twoway.cells / build_matrix / boot_weights / estimates for the
four forensic pools, r1_derm.load / boot_weights / estimates for dermoscopy (neither script is changed). Seeds:
zlib.crc32("r1_level_pooled|<dataset>|<mode>") % 2**32. The five studies are unrelated, so the pools are
resampled independently and replicate b of a pooled quantity combines replicate b of every pool.

Pooled quantities (set miss_lowp5), 95% percentile intervals over the replicates unless stated:
  mean_rho       - simple mean of the five rho;
  ivw_rho        - inverse-variance weighted mean, weights 1/var_k from the bootstrap variance (fixed);
  re_rho_normal, re_rho_t4 - DerSimonian-Laird random-effects mean with normal / t(4) intervals (analytic,
                   v_k = bootstrap variance); tau, Q and the chi2(4) p value of Q;
  gm_ratio       - per THERP level L, geometric mean over pools of r_k = (p_k + rho_L (1 - p_k)) / c2_k;
  share_within125 - share of replicates whose gm_ratio lies in [0.8, 1.25];
  p_mean_le_low, p_mean_ge_mod - share of replicates with mean_rho <= 0.05, >= 1/7;
per pool: rho with its interval and whether the interval contains 0.05 and 1/7; leave-one-out mean_rho
(set miss_lowp5_minus_<code>).

Prediction interval and threshold sensitivity (the last rows of the output):
  miss_lowp5 / pred_t - t prediction interval for the coefficient of a new task, over the five per-pool points:
                   mean +- t(0.975, k-1) s sqrt(1 + 1/k), k = 5, s the sample standard deviation (n - 1);
  set miss_lowp30 - threshold sensitivity: the miss pools of level_score.csv (error_type miss) with p < 0.3 instead
                   of p < 0.2, from their stored points (6 decimals; no bootstrap):
                   npools (est = k, note = the pool codes), t_rho (est = mean of the k rho, interval
                   mean +- t(0.975, k-1) s / sqrt(k), pools taken as a sample of tasks), pred_t (as above, k pools),
                   gm_ratio per THERP level (point only: geometric mean over pools of (p + rho_L (1 - p)) / c2).
  Self-check: the same selection with p < 0.2 gives exactly the five pools of POOLS, and its mean rho and level
  ratios equal the in-memory points (1e-6 and 1e-4 relative; level_score.csv stores 6 decimals).

Self-checks (the script stops on any BAD): point p, c2, rho equal twoway_r1.csv / derm_r1.csv (relative 1e-9);
replicate 2.5% / 97.5% quantiles of rho within 0.01 of the stored rho_twoway_lo / hi; point p, rho and the level
ratios equal level_score.csv (6 decimals). No examiner or reader ids are written.

Run (from spike/):
/bin/bash -c \
  'OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
  OMP_NUM_THREADS=4 uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 \
  --with scipy==1.18.1 --with openpyxl==3.1.5 python -I r1_level_pooled.py \
  --fbi ../data/external/latent2011/fbi_testresponses.txt \
  --footwear ../data/external/footwear2022/FootBB_PublicData_2021-09-29.xlsx \
  --blood ../data/external/blood2021/data.xlsx \
  --latent2025 ../data/external/latent2025/1-s2.0-S0379073825000957-mmc2.xlsx \
  --derm ../data/external/kurvers2016/pnas.1601827113.sd01.xlsx \
  --ref-twoway twoway_r1.csv --ref-derm derm_r1.csv --ref-level level_score.csv --out . --boot 4000'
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
from scipy import stats as sst

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_dependence as rd
import r1_derm as rdm
import r1_policy as rp
import r1_twoway as rt

logger = logging.getLogger(__name__)
SET = "miss_lowp5"
LEVELS: tuple[tuple[str, float], ...] = (("zero", 0.0), ("low", 0.05), ("mod", 1.0 / 7.0), ("high", 0.5))
LOW, MOD = 0.05, 1.0 / 7.0
WITHIN = (0.8, 1.25)
POOLS: tuple[tuple[str, str, str], ...] = (("latenta", "fbi", "FE"), ("latentb", "latent2025", "FE"),
                                           ("footwear", "footwear", "FE_strict"),
                                           ("bloodmiss", "blood", "TruePrompt_E"),
                                           ("dermmiss", "derm_kurvers2016", "miss"))
DENOM = "PRES"
REL_TOL = 1e-9
Q_TOL = 0.01
THR_MAIN, THR_WIDE = 0.2, 0.3  # error-rate thresholds of the miss pools: main set, sensitivity set
SET_WIDE = "miss_lowp30"


@dataclass(frozen=True)
class Pool:
    """Point estimates and two-way bootstrap replicates of one pool."""

    code: str
    dataset: str
    mode: str
    seed: int
    point: dict[str, float]
    reps: dict[str, np.ndarray]


def forensic_pool(code: str, dataset: str, mode: str, data: dict[str, rd.Items], B: int) -> Pool:
    """Replicates of one forensic pool with r1_twoway's own matrix, weights and estimator.

    Raises:
        LookupError: if the cell is not among r1_twoway.cells().
    """
    hits = [c for c in rt.cells() if (c.dataset, c.mode, c.denom, c.drop_top) == (dataset, mode, DENOM, False)]
    if len(hits) != 1:
        raise LookupError(f"{dataset}/{mode}/{DENOM}: {len(hits)} matching cells in r1_twoway.cells()")
    m = rt.build_matrix(data[dataset], hits[0])
    I, J = m.X.shape
    pt = {s: float(v[0]) for s, v in rt.estimates(m, m.Y, np.ones((1, I)), np.ones((1, J))).items()}
    seed = rt.seed_of("r1_level_pooled", dataset, mode)
    bs = rt.estimates(m, m.Y, *rt.boot_weights(m, "twoway", B, np.random.default_rng(seed)))
    logger.info("%-9s %s/%s/%s: items %d (clusters %d) persons %d resp %d err %d; seed %d", code, dataset, mode,
                DENOM, I, m.n_clusters, J, int(m.X.sum()), int(m.Y.sum()), seed)
    return Pool(code, dataset, mode, seed, pt, {s: bs[s] for s in ("p", "c2", "rho")})


def derm_pool(code: str, dataset: str, mode: str, path: Path, B: int) -> Pool:
    """Replicates of the dermoscopy pool with r1_derm's own loader, weights and estimator."""
    D, truth = rdm.load(path)
    _, t, err_dec = next(x for x in rdm.MODES if x[0] == mode)
    sel = truth == t
    X = np.ones((int(sel.sum()), D.shape[1]))
    Y = (D[sel] == err_dec).astype(float)
    I, J = X.shape
    pt = {s: float(v[0]) for s, v in rdm.estimates(X, Y, np.ones((1, I)), np.ones((1, J))).items()}
    seed = rt.seed_of("r1_level_pooled", dataset, mode)
    bs = rdm.estimates(X, Y, *rdm.boot_weights(I, J, "twoway", B, np.random.default_rng(seed)))
    logger.info("%-9s %s/%s/%s: items %d persons %d resp %d err %d; seed %d", code, dataset, mode, DENOM, I, J,
                int(X.sum()), int(Y.sum()), seed)
    return Pool(code, dataset, mode, seed, pt, {s: bs[s] for s in ("p", "c2", "rho")})


def pct(x: np.ndarray) -> tuple[float, float]:
    """95% percentile interval (numpy's default linear rule, as r1_twoway.summarise)."""
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def checks(pools: list[Pool], ref_rows: dict[tuple[str, str, str], dict[str, str]],
           level_rows: dict[tuple[str, str], dict[str, str]]) -> list[str]:
    """Self-checks against the stored result files; one line per comparison, starting with OK or BAD."""
    out: list[str] = []
    for pl in pools:
        row = ref_rows[(pl.dataset, pl.mode, DENOM)]
        for s in ("p", "c2", "rho"):
            ref = float(row[s])
            d = abs(pl.point[s] - ref)
            ok = d <= REL_TOL * max(abs(ref), 1e-12)
            out.append(f"{'OK ' if ok else 'BAD'} {pl.code} point {s}: mine {pl.point[s]:.12g} stored {ref:.12g} "
                       f"|d| {d:.1e}")
        lo, hi = pct(pl.reps["rho"])
        for name, mine, ref in (("lo", lo, float(row["rho_twoway_lo"])), ("hi", hi, float(row["rho_twoway_hi"]))):
            d = abs(mine - ref)
            out.append(f"{'OK ' if d <= Q_TOL else 'BAD'} {pl.code} rho two-way {name}: mine {mine:.4f} stored "
                       f"{ref:.4f} (B {row['boot']}) |d| {d:.4f}")
        p, rho = pl.point["p"], pl.point["rho"]
        for lv, r in LEVELS:
            lr = level_rows[(pl.code, lv)]
            mine = {"p": p, "rho": rho, "ratio": (p + r * (1 - p)) / pl.point["c2"]}
            for s, v in mine.items():
                d = abs(v - float(lr[s]))
                if s != "ratio" and lv != "zero":
                    continue  # p and rho once per pool
                out.append(f"{'OK ' if d <= 6e-7 else 'BAD'} {pl.code} level_score.csv {lv} {s}: mine {v:.6f} "
                           f"stored {lr[s]} |d| {d:.1e}")
    return out


def dl(y: np.ndarray, v: np.ndarray) -> dict[str, float]:
    """DerSimonian-Laird random-effects mean of estimates y with within-study variances v."""
    w = 1.0 / v
    fe = float((w * y).sum() / w.sum())
    q = float((w * (y - fe) ** 2).sum())
    k = y.size
    cst = float(w.sum() - (w * w).sum() / w.sum())
    tau2 = max(0.0, (q - (k - 1)) / cst)
    ws = 1.0 / (v + tau2)
    re = float((ws * y).sum() / ws.sum())
    return {"fe": fe, "fe_se": float(np.sqrt(1.0 / w.sum())), "q": q, "q_p": float(sst.chi2.sf(q, k - 1)),
            "tau2": tau2, "tau": float(np.sqrt(tau2)), "re": re, "re_se": float(np.sqrt(1.0 / ws.sum())),
            "i2": max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0}


def gm_ratio(p: np.ndarray, c2: np.ndarray, r: float) -> np.ndarray:
    """Geometric mean over pools (axis 0) of (p + r (1 - p)) / c2."""
    return np.exp(np.log((p + r * (1 - p)) / c2).mean(axis=0))


def pooled_rows(pools: list[Pool]) -> tuple[list[dict[str, object]], list[str]]:
    """All output rows and the summary lines of the log."""
    P = np.vstack([pl.reps["p"] for pl in pools])
    C = np.vstack([pl.reps["c2"] for pl in pools])
    R = np.vstack([pl.reps["rho"] for pl in pools])
    fin = np.isfinite(P).all(axis=0) & np.isfinite(C).all(axis=0) & np.isfinite(R).all(axis=0)
    P, C, R = P[:, fin], C[:, fin], R[:, fin]
    p0 = np.array([pl.point["p"] for pl in pools])
    c0 = np.array([pl.point["c2"] for pl in pools])
    r0 = np.array([pl.point["rho"] for pl in pools])
    var = R.var(axis=1, ddof=1)
    w = 1.0 / var
    rows: list[dict[str, object]] = []
    lines = [f"replicates used {int(fin.sum())} of {fin.size} (non-finite in any pool dropped)"]

    def add(set_: str, level: str, stat: str, est: float, lo: float = float("nan"), hi: float = float("nan"),
            note: str = "") -> None:
        rows.append({"set": set_, "level": level, "stat": stat, "est": est, "lo": lo, "hi": hi, "note": note})

    def flags(lo: float, hi: float) -> str:
        return f"contains_low={int(lo <= LOW <= hi)};contains_mod={int(lo <= MOD <= hi)}"

    mean_b = R.mean(axis=0)
    lo, hi = pct(mean_b)
    add(SET, "-", "mean_rho", float(r0.mean()), lo, hi, flags(lo, hi) + f";boot_se={mean_b.std(ddof=1):.6f}")
    ivw_b = (w[:, None] * R).sum(axis=0) / w.sum()
    lo_i, hi_i = pct(ivw_b)
    d = dl(r0, var)
    add(SET, "-", "ivw_rho", float((w * r0).sum() / w.sum()), lo_i, hi_i,
        flags(lo_i, hi_i) + f";weights_fixed;analytic_se={d['fe_se']:.6f}")
    z, t4 = float(sst.norm.ppf(0.975)), float(sst.t.ppf(0.975, len(pools) - 1))
    for name, qv in (("re_rho_normal", z), ("re_rho_t4", t4)):
        a, b = d["re"] - qv * d["re_se"], d["re"] + qv * d["re_se"]
        add(SET, "-", name, d["re"], a, b, flags(a, b) + f";se={d['re_se']:.6f};quantile={qv:.4f}")
    add(SET, "-", "re_tau", d["tau"], note=f"tau2={d['tau2']:.6g};I2={d['i2']:.4f}")
    add(SET, "-", "re_Q", d["q"], note=f"df={len(pools) - 1}")
    add(SET, "-", "re_Q_p", d["q_p"], note="chi2 upper tail")
    add(SET, "-", "p_mean_le_low", float((mean_b <= LOW).mean()), note="share of replicates with mean_rho <= 0.05")
    add(SET, "-", "p_mean_ge_mod", float((mean_b >= MOD).mean()), note="share of replicates with mean_rho >= 1/7")
    gm = {}
    for lv, r in LEVELS:
        g_b = gm_ratio(P, C, r)
        g0 = float(gm_ratio(p0[:, None], c0[:, None], r)[0])
        lo_g, hi_g = pct(g_b)
        share = float(((g_b >= WITHIN[0]) & (g_b <= WITHIN[1])).mean())
        gm[lv] = (g0, lo_g, hi_g, share)
        add(SET, lv, "gm_ratio", g0, lo_g, hi_g, f"rho_level={r:.6f}")
        add(SET, lv, "share_within125", share, note="share of replicates with gm_ratio in [0.8, 1.25]")
    for k, pl in enumerate(pools):
        lo_k, hi_k = pct(R[k])
        add(pl.code, "-", "rho", float(r0[k]), lo_k, hi_k,
            flags(lo_k, hi_k) + f";pool={pl.dataset}/{pl.mode}/{DENOM};boot_se={np.sqrt(var[k]):.6f};"
            f"ivw_weight_share={w[k] / w.sum():.4f}")
        for s, M in (("p", P), ("c2", C)):
            a, b = pct(M[k])
            add(pl.code, "-", s, pl.point[s], a, b, f"pool={pl.dataset}/{pl.mode}/{DENOM}")
    loo = {}
    for k, pl in enumerate(pools):
        keep = np.arange(len(pools)) != k
        m_b = R[keep].mean(axis=0)
        a, b = pct(m_b)
        loo[pl.code] = (float(r0[keep].mean()), a, b)
        add(f"{SET}_minus_{pl.code}", "-", "mean_rho", float(r0[keep].mean()), a, b, flags(a, b))

    lines.append("== per pool (two-way bootstrap of this script)")
    lines.append(f"{'pool':<10} {'p':>7} {'c2':>7} {'rho':>7} {'95% interval':<18} {'se':>7} {'w share':>7} low mod")
    for k, pl in enumerate(pools):
        a, b = pct(R[k])
        lines.append(f"{pl.code:<10} {p0[k]:7.4f} {c0[k]:7.4f} {r0[k]:7.4f} [{a:.4f}, {b:.4f}]   {np.sqrt(var[k]):7.4f} "
                     f"{w[k] / w.sum():7.3f}  {'in ' if a <= LOW <= b else 'out'} {'in ' if a <= MOD <= b else 'out'}")
    lines.append("== pooled (set miss_lowp5)")
    for r in rows:
        if r["set"] == SET and r["level"] == "-":
            iv = "" if np.isnan(r["lo"]) else f"[{r['lo']:.4f}, {r['hi']:.4f}]"
            lines.append(f"{r['stat']:<15} {r['est']:9.4f} {iv:<18} {r['note']}")
    lines.append("== THERP levels: geometric mean over the five pools of (p + rho_L (1 - p)) / c2")
    for lv, (g0, a, b, share) in gm.items():
        lines.append(f"{lv:<5} gm_ratio {g0:6.3f} [{a:.3f}, {b:.3f}]  share in [0.8, 1.25] {share:.3f}")
    lines.append("== leave one pool out: mean_rho of the other four")
    for code, (e, a, b) in loo.items():
        lines.append(f"minus {code:<10} {e:7.4f} [{a:.4f}, {b:.4f}]  low {'in ' if a <= LOW <= b else 'out'} "
                     f"mod {'in ' if a <= MOD <= b else 'out'}")
    return rows, lines


def t_interval(v: np.ndarray, predict: bool) -> tuple[float, float, float, float, float]:
    """Mean of v with its t interval (predict False: s / sqrt(k)) or t prediction interval (s sqrt(1 + 1/k)).

    Returns:
        (mean, lo, hi, s, t quantile), t on k - 1 degrees of freedom.
    """
    k = v.size
    m, s = float(v.mean()), float(v.std(ddof=1))
    q = float(sst.t.ppf(0.975, k - 1))
    half = q * s * (np.sqrt(1.0 + 1.0 / k) if predict else 1.0 / np.sqrt(k))
    return m, m - half, m + half, s, q


def miss_pools_below(path: Path, thr: float) -> list[dict[str, float | str]]:
    """Miss pools of level_score.csv with p < thr (file order): code, p, c2, rho from the 'zero' rows.

    Raises:
        LookupError: if a pool code occurs twice.
    """
    out: list[dict[str, float | str]] = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["level"] == "zero" and r["error_type"] == "miss" and float(r["p"]) < thr:
                out.append({"code": r["code"], "p": float(r["p"]), "c2": float(r["c2"]), "rho": float(r["rho"])})
    codes = [str(x["code"]) for x in out]
    if len(set(codes)) != len(codes):
        raise LookupError(f"{path}: duplicate pool codes {codes}")
    return out


def threshold_check(pools: list[Pool], path: Path) -> list[str]:
    """The p < 0.2 selection of level_score.csv must be the five pools of POOLS with the same points."""
    sel = miss_pools_below(path, THR_MAIN)
    codes = sorted(str(x["code"]) for x in sel)
    out = [f"{'OK ' if codes == sorted(c for c, _, _ in POOLS) else 'BAD'} threshold {THR_MAIN}: level_score.csv "
           f"miss pools {codes}"]
    r_ls = np.array([float(x["rho"]) for x in sel])
    r0 = np.array([pl.point["rho"] for pl in pools])
    d = abs(r_ls.mean() - r0.mean())
    out.append(f"{'OK ' if d <= 1e-6 else 'BAD'} threshold {THR_MAIN}: mean rho from level_score.csv "
               f"{r_ls.mean():.8f} vs points {r0.mean():.8f} |d| {d:.1e}")
    p1, c1 = np.array([float(x["p"]) for x in sel]), np.array([float(x["c2"]) for x in sel])
    p0, c0 = np.array([pl.point["p"] for pl in pools]), np.array([pl.point["c2"] for pl in pools])
    for lv, r in LEVELS:
        a = float(gm_ratio(p1[:, None], c1[:, None], r)[0])
        b = float(gm_ratio(p0[:, None], c0[:, None], r)[0])
        rel = abs(a - b) / b
        out.append(f"{'OK ' if rel <= 1e-4 else 'BAD'} threshold {THR_MAIN}: gm_ratio {lv} from level_score.csv "
                   f"{a:.6f} vs points {b:.6f} rel {rel:.1e}")
    return out


def added_rows(pools: list[Pool], path: Path) -> tuple[list[dict[str, object]], list[str]]:
    """Last rows of the output: prediction interval of the five pools; the p < 0.3 threshold set."""
    rows: list[dict[str, object]] = []
    lines: list[str] = []

    def add(set_: str, level: str, stat: str, est: float, lo: float = float("nan"), hi: float = float("nan"),
            note: str = "") -> None:
        rows.append({"set": set_, "level": level, "stat": stat, "est": est, "lo": lo, "hi": hi, "note": note})

    def flags(lo: float, hi: float) -> str:
        return f"contains_low={int(lo <= LOW <= hi)};contains_mod={int(lo <= MOD <= hi)}"

    r0 = np.array([pl.point["rho"] for pl in pools])
    m, lo, hi, s, q = t_interval(r0, predict=True)
    add(SET, "-", "pred_t", m, lo, hi, flags(lo, hi) + f";mean +- t(0.975, {r0.size - 1}) sd sqrt(1 + 1/{r0.size}) "
        f"over the per-pool points (a new task);sd={s:.8f};t={q:.6f}")
    lines.append(f"== {SET} pred_t {m:.4f} [{lo:.4f}, {hi:.4f}] (sd {s:.4f}, t {q:.4f})")

    sel = miss_pools_below(path, THR_WIDE)
    codes = ";".join(str(x["code"]) for x in sel)
    p = np.array([float(x["p"]) for x in sel])
    c2 = np.array([float(x["c2"]) for x in sel])
    rho = np.array([float(x["rho"]) for x in sel])
    k = rho.size
    src = f"level_score.csv miss pools with p < {THR_WIDE}"
    add(SET_WIDE, "-", "npools", float(k), note=f"{src}: {codes}")
    m, lo, hi, s, q = t_interval(rho, predict=False)
    add(SET_WIDE, "-", "t_rho", m, lo, hi, flags(lo, hi) + f";mean +- t(0.975, {k - 1}) sd / sqrt({k}) over the "
        f"per-pool points (pools taken as a sample of tasks);sd={s:.8f};t={q:.6f}")
    lines.append(f"== {SET_WIDE} ({src}): k {k}: {codes}")
    lines.append(f"t_rho  {m:.4f} [{lo:.4f}, {hi:.4f}] (sd {s:.4f}, t {q:.4f})")
    m, lo, hi, s, q = t_interval(rho, predict=True)
    add(SET_WIDE, "-", "pred_t", m, lo, hi, flags(lo, hi) + f";mean +- t(0.975, {k - 1}) sd sqrt(1 + 1/{k}) over "
        f"the per-pool points (a new task);sd={s:.8f};t={q:.6f}")
    lines.append(f"pred_t {m:.4f} [{lo:.4f}, {hi:.4f}]")
    for lv, r in LEVELS:
        g = float(gm_ratio(p[:, None], c2[:, None], r)[0])
        add(SET_WIDE, lv, "gm_ratio", g, note=f"rho_level={r:.6f};point only (stored points, no bootstrap)")
        lines.append(f"{lv:<5} gm_ratio {g:.4f}")
    for x in sel:
        lines.append(f"  {str(x['code']):<10} p {float(x['p']):.6f} c2 {float(x['c2']):.6f} rho {float(x['rho']):.6f}")
    return rows, lines


def main() -> None:
    """Draw the replicates, run the self-checks, write level_pooled.csv and level_pooled.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--fbi", "--footwear", "--blood", "--latent2025", "--derm", "--ref-twoway", "--ref-derm",
              "--ref-level", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "level_pooled.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    t0 = time.time()
    logger.info("r1_level_pooled.py; python %s; numpy %s; scipy %s; threads %s; boot %d; %s",
                sys.version.split()[0], np.__version__, scipy.__version__,
                ",".join(f"{v}={os.environ.get(v)}" for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                                               "OMP_NUM_THREADS")),
                args.boot, time.strftime("%Y-%m-%d %H:%M:%S"))
    data = {"fbi": rd.load_fbi(str(args.fbi)), "footwear": rd.load_footwear(str(args.footwear)),
            "blood": rd.load_blood(str(args.blood)), "latent2025": rp.load_2025(args.latent2025)}
    pools = [derm_pool(code, ds, md, args.derm, args.boot) if ds == "derm_kurvers2016"
             else forensic_pool(code, ds, md, data, args.boot) for code, ds, md in POOLS]
    ref: dict[tuple[str, str, str], dict[str, str]] = {}
    for path in (args.ref_twoway, args.ref_derm):
        with open(path) as fh:
            ref.update({(r["dataset"], r["mode"], r["denom"]): r for r in csv.DictReader(fh)})
    with open(args.ref_level) as fh:
        lev = {(r["code"], r["level"]): r for r in csv.DictReader(fh)}
    chk = checks(pools, ref, lev) + threshold_check(pools, args.ref_level)
    rows, lines = pooled_rows(pools)
    rows_new, lines_new = added_rows(pools, args.ref_level)
    rows += rows_new
    lines += lines_new
    rt.write_csv(args.out / "level_pooled.csv", rows)
    n_bad = sum(x.startswith("BAD") for x in chk)
    logger.info("== self-checks (%d, %d BAD)", len(chk), n_bad)
    for x in chk:
        logger.info("  %s", x)
    logger.info("wrote level_pooled.csv (%d rows) in %.1f s", len(rows), time.time() - t0)
    for x in lines:
        logger.info("%s", x)
    if n_bad:
        logger.info("FAILED: %d self-checks", n_bad)
        raise SystemExit(f"{n_bad} checks failed")
    logger.info("DONE")


if __name__ == "__main__":
    main()
