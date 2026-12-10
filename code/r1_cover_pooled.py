"""Coverage of the two-way intervals of the pooled quantities of the five low-error miss pools.

r1_level_pooled.py pools five miss pools (set miss_lowp5) and reports, with 95% percentile intervals over two-way
bootstrap replicates combined across pools (replicate b of every pool): mean_rho, the simple mean of the five
item-side rho; gm_ratio per THERP level L, the geometric mean over pools of (p_k + rho_L (1 - p_k)) / c2_k. Only
the coverage of single-pool intervals is checked in r1_twoway and r1_cover_extra. This script checks the pooled
quantities, for rho_L = 0 (gm_zero), 0.05 (gm_low) and 1/7 (gm_mod).

Model (as r1_twoway.cover_rows): per pool, the crossed logit-normal model logit pi_ij = mu + a_i + b_j,
a ~ N(0, s_a^2), b ~ N(0, s_b^2), calibrated with r1_twoway.calibrate to the stored point estimates p, rho,
rho_person (twoway_r1.csv, derm_r1.csv); model truths p_k, c2_k, rho_k from r1_twoway.model_truth. Truths:
mean_rho = mean_k rho_k; gm_L = exp(mean_k log((p_k + rho_L (1 - p_k)) / c2_k)); pool rho = rho_k.
Each simulated set: every pool draws Y on its real answered pattern X exactly as r1_twoway.simulate
(a, b, then uniforms, Y = (U < expit(mu + a_i + b_j)) X); the item-side estimator of the main analysis
(r1_twoway.side, the p / c2 / rho part of r1_twoway.estimates) gives the point values; B two-way replicates per
pool (r1_twoway.boot_weights(..., "twoway", ...); dermoscopy lesions are their own clusters, which makes it equal to
r1_derm.boot_weights); replicates are combined across pools as in r1_level_pooled.pooled_rows (replicates
non-finite in any pool dropped; mean of the five rho per replicate; r1_level_pooled.gm_ratio; r1_level_pooled.pct).
Seeds: one numpy Generator per pool, zlib.crc32("r1_cover_pooled|<dataset>|<mode>") % 2**32, drawing set after set.

Output cover_pooled.csv, one row per (quantity, stat): quantity in mean_rho, gm_zero, gm_low, gm_mod, rho_<pool>;
stat in true, coverage, miss_below, miss_above, mean_width, mean_est, bias. Convention of r1_twoway: miss_below is
the share of sets whose interval lies entirely below the truth (truth > hi), miss_above entirely above (truth < lo);
an undefined interval counts as a miss in coverage.

Self-checks (exit non-zero on any BAD):
  1. calibration max |residual| <= 1e-8 per pool; model p, rho, rho_person equal the observed values (1e-6);
  2. set 0 = the observed data with r1_level_pooled's seeds and B = 4000: per-pool points equal the stored ones
     (relative 1e-9), mean_rho with its interval and the three gm_ratio with theirs equal level_pooled.csv
     (relative 1e-8);
  3. with --ref-truth (a previous cover_pooled.csv, read before it is overwritten): every "true" row identical.
Loaders from r1_dependence / r1_policy / r1_derm; matrices from r1_twoway.build_matrix and r1_cover_extra.derm_mats;
no script or stored result is modified; no examiner or reader ids are written.

Short run (from spike/; a second run with --ref-truth exercises check 3):
/bin/bash -c \
  'uv run --no-project \
  --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with scipy==1.18.1 --with openpyxl==3.1.5 \
  python -I r1_cover_pooled.py --fbi ../data/external/latent2011/fbi_testresponses.txt \
  --footwear ../data/external/footwear2022/FootBB_PublicData_2021-09-29.xlsx \
  --blood ../data/external/blood2021/data.xlsx \
  --latent2025 ../data/external/latent2025/1-s2.0-S0379073825000957-mmc2.xlsx \
  --derm ../data/external/kurvers2016/pnas.1601827113.sd01.xlsx \
  --ref-twoway twoway_r1.csv --ref-derm derm_r1.csv --ref-level level_pooled.csv --out . --sets 20 --boot 200'

Full run: the same command with
  --sets 1000 --boot 1000 --ref-truth cover_pooled.csv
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
    os.environ.setdefault(_v, "1")  # one core unless the caller sets more

import numpy as np
import scipy
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_cover_extra as rce
import r1_dependence as rd
import r1_level_pooled as lp
import r1_policy as rp
import r1_twoway as rt

logger = logging.getLogger(__name__)
GM_LEVELS: tuple[tuple[str, float], ...] = (("gm_zero", 0.0), ("gm_low", 0.05), ("gm_mod", 1.0 / 7.0))
STATS_OUT = ("true", "coverage", "miss_below", "miss_above", "mean_width", "mean_est", "bias")
CALIB_TOL = 1e-8
TRUTH_TOL = 1e-6
POINT_REL = 1e-9
LEVEL_REL = 1e-8
LEVEL_BOOT = 4000


@dataclass(frozen=True)
class PoolSim:
    """One pool: its matrices, observed values, calibrated model and truths."""

    code: str
    dataset: str
    mode: str
    m: rt.Mat
    obs: dict[str, float]
    mu: float
    sa: float
    sb: float
    note: str
    resid: float
    truth: dict[str, float]
    seed: int


def item_side(m: rt.Mat, Y: np.ndarray, W: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
    """p, c2, rho of the item side: the first half of r1_twoway.estimates."""
    p, c2, rho = rt.side(m.X, Y, V, W, np.ones(m.X.shape[0], dtype=bool))
    return {"p": p, "c2": c2, "rho": rho}


def build_mats(args: argparse.Namespace) -> dict[str, rt.Mat]:
    """Matrices of the five pools in r1_level_pooled.POOLS order.

    Raises:
        LookupError: if a forensic pool is not a unique cell of r1_twoway.cells().
    """
    data = {"fbi": rd.load_fbi(str(args.fbi)), "footwear": rd.load_footwear(str(args.footwear)),
            "blood": rd.load_blood(str(args.blood)), "latent2025": rp.load_2025(args.latent2025)}
    derm = rce.derm_mats(args.derm)
    out: dict[str, rt.Mat] = {}
    for code, ds, md in lp.POOLS:
        if ds == rce.DERM:
            out[code] = derm[md][1]
            continue
        hits = [c for c in rt.cells() if (c.dataset, c.mode, c.denom, c.drop_top) == (ds, md, lp.DENOM, False)]
        if len(hits) != 1:
            raise LookupError(f"{ds}/{md}/{lp.DENOM}: {len(hits)} matching cells in r1_twoway.cells()")
        out[code] = rt.build_matrix(data[ds], hits[0])
    return out


def calibrate_pools(mats: dict[str, rt.Mat], ref: dict[tuple[str, str, str], dict[str, str]],
                    checks: list[str]) -> list[PoolSim]:
    """Calibrate each pool to its stored p, rho, rho_person; self-check 1 and the point part of self-check 2."""
    pools: list[PoolSim] = []
    for code, ds, md in lp.POOLS:
        m = mats[code]
        row = ref[(ds, md, lp.DENOM)]
        obs = {s: float(row[s]) for s in ("p", "c2", "rho", "rho_person")}
        I, J = m.X.shape
        pt = {s: float(v[0]) for s, v in rt.estimates(m, m.Y, np.ones((1, I)), np.ones((1, J))).items()}
        for s, v in obs.items():
            d = abs(pt[s] - v)
            checks.append(f"{'OK ' if d <= POINT_REL * max(abs(v), 1e-12) else 'BAD'} [2] {code} observed {s}: "
                          f"mine {pt[s]:.12g} stored {v:.12g} |d| {d:.1e}")
        mu, sa, sb, note, resid = rt.calibrate(obs["p"], obs["rho"], obs["rho_person"])
        tr = rt.model_truth(mu, sa, sb)
        checks.append(f"{'OK ' if resid <= CALIB_TOL else 'BAD'} [1] {code} calibration max|resid| {resid:.1e}")
        for s in ("p", "rho", "rho_person"):
            if s != "p" and obs[s] <= 0:
                # as r1_twoway: sigma fixed small, the model value is ~0 and is not compared
                checks.append(f"OK  [1] {code} model {s} {tr[s]:.3g} not compared: observed {obs[s]:.4g} <= 0 ({note})")
                continue
            d = abs(tr[s] - obs[s])
            checks.append(f"{'OK ' if d <= TRUTH_TOL else 'BAD'} [1] {code} model {s} {tr[s]:.10g} observed "
                          f"{obs[s]:.10g} |d| {d:.1e}")
        seed = rt.seed_of("r1_cover_pooled", ds, md)
        logger.info("%-9s %s/%s/%s: items %d (clusters %d) persons %d resp %d err %d; mu %.6f s_a %.6f s_b %.6f "
                    "(%s); %s; truth p %.6f c2 %.6f rho %.6f; seed %d", code, ds, md, lp.DENOM, I, m.n_clusters, J,
                    int(m.X.sum()), int(m.Y.sum()), mu, sa, sb, note or "all free",
                    rce.boundary_note(sa, sb, note), tr["p"], tr["c2"], tr["rho"], seed)
        pools.append(PoolSim(code, ds, md, m, obs, mu, sa, sb, note, resid, tr, seed))
    return pools


def combine(reps: list[dict[str, np.ndarray]], pts: list[dict[str, float]]) -> dict[str, tuple[float, float, float]]:
    """Point value and 95% interval of every quantity, replicates combined across pools as r1_level_pooled."""
    P = np.vstack([r["p"] for r in reps])
    C = np.vstack([r["c2"] for r in reps])
    R = np.vstack([r["rho"] for r in reps])
    fin = np.isfinite(P).all(axis=0) & np.isfinite(C).all(axis=0) & np.isfinite(R).all(axis=0)
    P, C, R = P[:, fin], C[:, fin], R[:, fin]
    p0 = np.array([x["p"] for x in pts])
    c0 = np.array([x["c2"] for x in pts])
    r0 = np.array([x["rho"] for x in pts])
    nan2 = (float("nan"), float("nan"))
    out: dict[str, tuple[float, float, float]] = {}
    out["mean_rho"] = (float(r0.mean()), *(lp.pct(R.mean(axis=0)) if fin.sum() >= 2 else nan2))
    for name, r in GM_LEVELS:
        g0 = float(lp.gm_ratio(p0[:, None], c0[:, None], r)[0])
        out[name] = (g0, *(lp.pct(lp.gm_ratio(P, C, r)) if fin.sum() >= 2 else nan2))
    for k, (code, _, _) in enumerate(lp.POOLS):
        lo, hi, _, _ = rt.summarise(np.vstack([x["rho"] for x in reps])[k])
        out[f"rho_{code}"] = (float(r0[k]), lo, hi)
    return out


def check_set0(pools: list[PoolSim], level_path: Path, checks: list[str]) -> None:
    """Self-check 2: the observed data with r1_level_pooled's seeds and B = 4000 reproduce level_pooled.csv."""
    reps, pts = [], []
    for pl in pools:
        I, J = pl.m.X.shape
        pts.append({s: float(v[0]) for s, v in item_side(pl.m, pl.m.Y, np.ones((1, I)), np.ones((1, J))).items()})
        rng = np.random.default_rng(rt.seed_of("r1_level_pooled", pl.dataset, pl.mode))
        reps.append(item_side(pl.m, pl.m.Y, *rt.boot_weights(pl.m, "twoway", LEVEL_BOOT, rng)))
    got = combine(reps, pts)
    with open(level_path) as fh:
        lev = {(r["set"], r["level"], r["stat"]): r for r in csv.DictReader(fh)}
    targets = [("mean_rho", (lp.SET, "-", "mean_rho"))]
    targets += [(name, (lp.SET, name[3:], "gm_ratio")) for name, _ in GM_LEVELS]
    targets += [(f"rho_{code}", (code, "-", "rho")) for code, _, _ in lp.POOLS]
    for q, key in targets:
        row = lev[key]
        for i, col in enumerate(("est", "lo", "hi")):
            ref = float(row[col])
            d = abs(got[q][i] - ref)
            ok = d <= LEVEL_REL * max(abs(ref), 1e-12)
            checks.append(f"{'OK ' if ok else 'BAD'} [2] set 0 {q} {col}: mine {got[q][i]:.10g} level_pooled.csv "
                          f"{row[col]} |d| {d:.1e}")


def truths(pools: list[PoolSim]) -> dict[str, float]:
    """Model truths of every quantity."""
    p = np.array([pl.truth["p"] for pl in pools])
    c2 = np.array([pl.truth["c2"] for pl in pools])
    rho = np.array([pl.truth["rho"] for pl in pools])
    out = {"mean_rho": float(rho.mean())}
    for name, r in GM_LEVELS:
        out[name] = float(np.exp(np.log((p + r * (1 - p)) / c2).mean()))
    for pl in pools:
        out[f"rho_{pl.code}"] = pl.truth["rho"]
    return out


def simulate(pools: list[PoolSim], n_sets: int, B: int) -> tuple[dict[str, np.ndarray], list[float]]:
    """(n_sets, 3) array of point, lo, hi per quantity, and the seconds taken by each set."""
    rngs = [np.random.default_rng(pl.seed) for pl in pools]
    names = ["mean_rho", *(n for n, _ in GM_LEVELS), *(f"rho_{pl.code}" for pl in pools)]
    res = {q: np.full((n_sets, 3), np.nan) for q in names}
    secs: list[float] = []
    for s in range(n_sets):
        ts = time.time()
        reps, pts = [], []
        for pl, rng in zip(pools, rngs):
            m = pl.m
            I, J = m.X.shape
            a, b = rng.normal(0.0, pl.sa, I), rng.normal(0.0, pl.sb, J)
            Y = (rng.random((I, J)) < expit(pl.mu + a[:, None] + b[None, :])) * m.X
            pts.append({k: float(v[0]) for k, v in item_side(m, Y, np.ones((1, I)), np.ones((1, J))).items()})
            reps.append(item_side(m, Y, *rt.boot_weights(m, "twoway", B, rng)))
        for q, v in combine(reps, pts).items():
            res[q][s] = v
        secs.append(time.time() - ts)
        if s in (0, 4) or (s + 1) % 100 == 0:
            logger.info("set %d done; mean %.3f s per set so far", s + 1, float(np.mean(secs)))
    return res, secs


def cover_rows(res: dict[str, np.ndarray], tr: dict[str, float], n_sets: int, B: int) -> list[dict[str, object]]:
    """One row per (quantity, stat)."""
    rows: list[dict[str, object]] = []
    for q, a in res.items():
        t = tr[q]
        est, lo, hi = a[:, 0], a[:, 1], a[:, 2]
        ok = np.isfinite(lo) & np.isfinite(hi)
        e = est[np.isfinite(est)]
        vals = {"true": t, "coverage": float((ok & (lo <= t) & (t <= hi)).mean()),
                "miss_below": float((ok & (hi < t)).mean()), "miss_above": float((ok & (lo > t)).mean()),
                "mean_width": float((hi - lo)[ok].mean()) if ok.any() else float("nan"),
                "mean_est": float(e.mean()) if e.size else float("nan"),
                "bias": float(e.mean() - t) if e.size else float("nan")}
        notes = {"true": "model truth (crossed logit-normal, calibrated per pool)",
                 "coverage": f"95% percentile, two-way; undefined intervals {int((~ok).sum())} counted as misses",
                 "miss_below": "interval entirely below the truth (truth > hi)",
                 "miss_above": "interval entirely above the truth (truth < lo)",
                 "mean_width": "mean of hi - lo over defined intervals",
                 "mean_est": f"mean point estimate over {e.size} finite sets", "bias": "mean_est - true"}
        for st in STATS_OUT:
            rows.append({"quantity": q, "stat": st, "value": vals[st], "n_sets": n_sets, "boot": B, "note": notes[st]})
    return rows


def check_ref_truth(path: Path, tr: dict[str, float], checks: list[str]) -> None:
    """Self-check 3: model truths identical (10 significant digits, as written) to a previous cover_pooled.csv."""
    with open(path) as fh:
        old = {r["quantity"]: r["value"] for r in csv.DictReader(fh) if r["stat"] == "true"}
    for q, v in tr.items():
        ok = rt.fmt(v) == old.get(q)
        checks.append(f"{'OK ' if ok else 'BAD'} [3] truth {q}: {rt.fmt(v)} vs {path.name} {old.get(q)}")


def main() -> None:
    """Calibrate, run the self-checks, simulate, write cover_pooled.csv and cover_pooled.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--fbi", "--footwear", "--blood", "--latent2025", "--derm", "--ref-twoway", "--ref-derm",
              "--ref-level", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--ref-truth", type=Path, default=None, help="previous cover_pooled.csv for self-check 3")
    ap.add_argument("--sets", type=int, default=1000)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    checks: list[str] = []
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "cover_pooled.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    t0 = time.time()
    logger.info("r1_cover_pooled.py; python %s; numpy %s; scipy %s; threads %s; sets %d; boot %d; %s",
                sys.version.split()[0], np.__version__, scipy.__version__,
                ",".join(f"{v}={os.environ.get(v)}" for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                                               "OMP_NUM_THREADS")),
                args.sets, args.boot, time.strftime("%Y-%m-%d %H:%M:%S"))
    ref: dict[tuple[str, str, str], dict[str, str]] = {}
    for path in (args.ref_twoway, args.ref_derm):
        with open(path) as fh:
            ref.update({(r["dataset"], r["mode"], r["denom"]): r for r in csv.DictReader(fh)})
    pools = calibrate_pools(build_mats(args), ref, checks)
    tc = time.time()
    check_set0(pools, args.ref_level, checks)
    logger.info("set 0 (observed data, B %d) in %.1f s", LEVEL_BOOT, time.time() - tc)
    tr = truths(pools)
    if args.ref_truth is not None:  # read here, before cover_pooled.csv is overwritten at the end
        check_ref_truth(args.ref_truth, tr, checks)
    else:
        checks.append("OK  [3] no --ref-truth given: truths written for the next run to compare against")
    res, secs = simulate(pools, args.sets, args.boot)
    rows = cover_rows(res, tr, args.sets, args.boot)
    rt.write_csv(args.out / "cover_pooled.csv", rows)
    logger.info("simulation: %d sets x B %d in %.1f s; per set mean %.3f s, median %.3f s, max %.3f s",
                args.sets, args.boot, sum(secs), float(np.mean(secs)), float(np.median(secs)), float(np.max(secs)))
    n_bad = sum(x.startswith("BAD") for x in checks)
    logger.info("== self-checks (%d, %d BAD)", len(checks), n_bad)
    for x in checks:
        logger.info("  %s", x)
    val = {(r["quantity"], r["stat"]): r["value"] for r in rows}
    logger.info("== coverage of nominal 95%% two-way percentile intervals (%d sets, B %d); "
                "below = interval below the truth, above = interval above the truth", args.sets, args.boot)
    logger.info("%-15s %9s %9s %9s | %8s %6s %6s %8s", "quantity", "true", "mean est", "bias", "coverage", "below",
                "above", "width")
    for q in res:
        logger.info("%-15s %9.5f %9.5f %9.5f | %8.3f %6.3f %6.3f %8.4f", q, *(val[(q, s)] for s in
                    ("true", "mean_est", "bias", "coverage", "miss_below", "miss_above", "mean_width")))
    logger.info("wrote cover_pooled.csv (%d rows); done in %.1f s", len(rows), time.time() - t0)
    if n_bad:
        logger.info("FAILED: %d self-checks", n_bad)
        raise SystemExit(f"{n_bad} checks failed")
    logger.info("DONE")


if __name__ == "__main__":
    main()
