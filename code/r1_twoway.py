"""Item-side and examiner-side dependence with two-way (item x examiner) bootstrap intervals.

Per cell (dataset x error mode x denominator, items of the mode's truth with n_i >= 3 kept answers) build two
item x examiner 0/1 matrices: X (examiner answered the item, answer inside the denominator) and Y (answer in the
error set E). Item side (as in r1_dependence / r1_oos2025 / r1_policy): p = mean_i k_i/n_i,
c2 = mean_i k_i(k_i-1)/(n_i(n_i-1)) / p, rho = (c2 - p)/(1 - p). Examiner side (roles swapped, examiners with
n_j >= 3): q, d2, rho_person. Intervals: 95% percentile bootstrap, B draws, three schemes:
  items   - whole-cluster multinomial weights w (clusters as in r1_dependence / r1_oos2025; 2025 pair = own cluster);
  persons - multinomial weights v over examiners;
  twoway  - w and v drawn independently, cell weight w_i v_j (Owen 2007, pigeonhole bootstrap).
Weighted item moments: n_i = sum_j v_j X_ij, k_i = sum_j v_j Y_ij, t1 = k/n, t2 = (k^2 - sum v^2 Y)/(n^2 - sum v^2 X)
(ordered pairs of distinct examiners), items with a positive pair denominator, averaged with weights w_i; the
examiner side is symmetric. Seeds: zlib.crc32("r1_twoway|<dataset>|<mode>|<denom>|<scheme>") % 2**32.

Coverage check: keep X of five cells, draw Y from logit pi_ij = mu + a_i + b_j, a ~ N(0, s_a^2), b ~ N(0, s_b^2),
calibrated so that the model's p, rho and rho_person (Gauss-Hermite) equal the observed point estimates; report
bias and the coverage and width of the three intervals. Loaders are imported from r1_dependence.py, r1_oos2025.py
and r1_policy.py (left untouched). No examiner ids are written anywhere.

Run (from this directory):
/bin/bash -c 'OPENBLAS_NUM_THREADS=4 \
  VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4 uv run --no-project --python cpython-3.12-macos-aarch64-none \
  --with numpy==2.5.4 --with openpyxl==3.1.5 --with scipy python -I r1_twoway.py \
  --fbi ../data/external/latent2011/fbi_testresponses.txt \
  --footwear ../data/external/footwear2022/FootBB_PublicData_2021-09-29.xlsx \
  --blood ../data/external/blood2021/data.xlsx \
  --latent2025 ../data/external/latent2025/1-s2.0-S0379073825000957-mmc2.xlsx \
  --ref-r1 results_r1.csv --ref-oos oos2025_results.csv --ref-policy policy_r1.csv \
  --out . --boot 2000 --sets 300 --sim-boot 500'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ next to the imported scripts

import argparse
import csv
import logging
import os
import time
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "4")  # at most 4 cores (local-machine rule)

import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_dependence as rd
import r1_oos2025 as ro
import r1_policy as rp

logger = logging.getLogger(__name__)
f = frozenset
STATS = ("p", "c2", "rho", "q", "d2", "rho_person")
SCHEMES = ("items", "persons", "twoway")
SIGMA_SMALL = 1e-3  # used for s_a or s_b when the observed rho (or rho_person) is <= 0
GH_NODES = 80


@dataclass(frozen=True)
class Cell:
    """One dataset x error mode x denominator; drop_top removes the examiner with most errors in the cell."""

    dataset: str
    mode: str
    denom: str
    truth: int
    err: frozenset[str]
    excl: frozenset[str]
    drop_top: bool = False


def cells() -> list[Cell]:
    """All cells of the table (variants last)."""
    out = [Cell("fbi", "FE", "PRES", 1, f({"EXC"}), f()), Cell("fbi", "FE", "COMP", 1, f({"EXC"}), f({"NV"})),
           Cell("fbi", "FI", "PRES", 0, f({"ID"}), f()),
           Cell("latent2025", "FE", "PRES", 1, f({"Excl"}), f()),
           Cell("latent2025", "FE", "COMP", 1, f({"Excl"}), f({"NV_lat", "NV_ex"})),
           Cell("latent2025", "FI", "PRES", 0, f({"ID"}), f()),
           Cell("footwear", "FE_strict", "PRES", 1, f({"Excl"}), f()),
           Cell("footwear", "FE_wide", "PRES", 1, f({"Excl", "NonAssn"}), f()),
           Cell("footwear", "FI_strict", "PRES", 0, f({"ID"}), f()),
           Cell("footwear", "FI_wide", "PRES", 0, f({"ID", "HighAssn"}), f()),
           Cell("blood", "FalsePrompt_D", "PRES", 0, f({"D"}), f()),
           Cell("blood", "TruePrompt_E", "PRES", 1, f({"E"}), f())]
    out += [Cell("fbi", "FI", "PRES", 0, f({"ID"}), f(), True), Cell("latent2025", "FI", "PRES", 0, f({"ID"}), f(), True)]
    return out


COVER_CELLS = (("fbi", "FE", "PRES"), ("latent2025", "FE", "PRES"), ("footwear", "FE_strict", "PRES"),
               ("blood", "TruePrompt_E", "PRES"), ("latent2025", "FI", "PRES"))


def mode_name(c: Cell) -> str:
    """Mode label used in outputs and seeds."""
    return c.mode + ("_dropTop1" if c.drop_top else "")


@dataclass(frozen=True)
class Mat:
    """Item x examiner matrices of one cell and the bookkeeping around them."""

    X: np.ndarray
    Y: np.ndarray
    cl: np.ndarray
    n_clusters: int
    pmask: np.ndarray
    dropped: int
    dropped_err: int


def build_matrix(items: rd.Items, c: Cell) -> Mat:
    """Item x examiner X, Y for one cell (items of the truth with n_i >= 3 kept answers).

    Args:
        items: loaded data of the cell's dataset.
        c: the cell.
    Returns:
        The matrices, cluster index per item and the examiner mask n_j >= 3.
    Raises:
        ValueError: on a duplicate (examiner, item) answer.
    """
    def kept(drop: str | None) -> dict[str, tuple[str, list[tuple[str, str]]]]:
        out = {}
        for pid in sorted(items):
            cl, t, lst = items[pid]
            if t != c.truth:
                continue
            k = [(ex, cat) for ex, cat in lst if cat not in c.excl and ex != drop]
            if len(k) >= 3:
                out[pid] = (cl, k)
        return out

    sel = kept(None)
    drop, drop_err = None, 0
    if c.drop_top:
        errs = Counter(ex for _, k in sel.values() for ex, cat in k if cat in c.err)
        drop, drop_err = min(errs.items(), key=lambda kv: (-kv[1], kv[0]))
        sel = kept(drop)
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
    return Mat(X, Y, cl, int(cl.max()) + 1, X.sum(axis=0) >= 3, int(drop is not None), drop_err)


def side(A: np.ndarray, Bm: np.ndarray, U: np.ndarray, W: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, ...]:
    """Weighted first and second moments for the units of one side.

    Args:
        A: (units, others) 0/1 answered matrix; Bm: (units, others) 0/1 error matrix.
        U: (B, others) weights of the other side; W: (B, units) weights of the units.
        mask: (units,) eligible units.
    Returns:
        p, c2, rho, each of shape (B,).
    """
    U2 = U * U
    n, k = U @ A.T, U @ Bm.T
    n2, k2 = U2 @ A.T, U2 @ Bm.T
    den = n * n - n2
    ok = (den > 0.5) & mask[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(ok, k / np.where(ok, n, 1.0), 0.0)
        t2 = np.where(ok, (k * k - k2) / np.where(ok, den, 1.0), 0.0)
        wm = W * ok
        sw = wm.sum(axis=1)
        p = (wm * t1).sum(axis=1) / sw
        e2 = (wm * t2).sum(axis=1) / sw
        c2 = e2 / p
        rho = (c2 - p) / (1 - p)
    return p, c2, rho


def estimates(m: Mat, Y: np.ndarray, W: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
    """Item- and examiner-side estimates for item weights W (B, I) and examiner weights V (B, J)."""
    p, c2, rho = side(m.X, Y, V, W, np.ones(m.X.shape[0], dtype=bool))
    q, d2, rp_ = side(m.X.T, Y.T, W, V, m.pmask)
    return {"p": p, "c2": c2, "rho": rho, "q": q, "d2": d2, "rho_person": rp_}


def boot_weights(m: Mat, scheme: str, B: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Item weights (B, I) and examiner weights (B, J) for one scheme."""
    I, J = m.X.shape
    W = np.ones((B, I))
    V = np.ones((B, J))
    if scheme in ("items", "twoway"):
        W = rng.multinomial(m.n_clusters, np.full(m.n_clusters, 1 / m.n_clusters), size=B).astype(float)[:, m.cl]
    if scheme in ("persons", "twoway"):
        V = rng.multinomial(J, np.full(J, 1 / J), size=B).astype(float)
    return W, V


def summarise(x: np.ndarray) -> tuple[float, float, float, float]:
    """95% percentile interval, bootstrap SE over finite draws, and the share of non-finite draws."""
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return float("nan"), float("nan"), float("nan"), float(1 - ok.mean())
    lo, hi = np.percentile(x[ok], [2.5, 97.5])
    return float(lo), float(hi), float(np.std(x[ok], ddof=1)), float(1 - ok.mean())


def seed_of(*parts: str) -> int:
    """Seed from zlib.crc32 of the '|'-joined parts."""
    return zlib.crc32("|".join(parts).encode()) % 2**32


def ref_checks(c: Cell, st: dict[str, float], m: Mat, data: dict[str, rd.Items],
               raw2025: list[tuple[str, str, str, str]], refs: dict[str, dict]) -> list[str]:
    """Compare item-side point estimates and counts with the existing code and stored CSVs.

    Args:
        c: the cell (not a drop_top variant).
        st: point estimates of this cell.
        m: its matrices.
        data: loaded Items per dataset.
        raw2025: raw 2025 rows for r1_oos2025.items.
        refs: results_r1.csv rows, oos2025_results.csv item values, policy_r1.csv rows (C_narrow).
    Returns:
        One line per comparison, starting with OK or BAD.
    """
    tag = f"{c.dataset}/{c.mode}/{c.denom}"
    lines: list[str] = []
    counts = {"n_items": m.X.shape[0], "n_resp": int(m.X.sum()), "n_err": int(m.Y.sum())}

    def num(label: str, mine: float, ref: float) -> None:
        ok = abs(mine - ref) <= 1e-9
        lines.append(f"{'OK ' if ok else 'BAD'} {tag} {label}: mine {mine:.12g} ref {ref:.12g} |d| {abs(mine - ref):.1e}")

    def s6(label: str, mine: float, ref: str) -> None:
        ok = f"{mine:.6g}" == ref
        lines.append(f"{'OK ' if ok else 'BAD'} {tag} {label}: mine %.6g {mine:.6g} vs stored {ref}")

    if c.dataset == "latent2025":
        name = f"{c.mode}_{c.denom.lower()}"
        n, k = ro.items(raw2025, next(x for x in ro.MODES if x.name == name))
        old = {x: float(v) for x, v in ro.stats(n, k, np.ones(len(n))).items()}
        oos = refs["oos"]
        rho_ref = (float(oos[(name, "c2")]) - float(oos[(name, "E1")])) / (1 - float(oos[(name, "E1")]))
        num("p vs r1_oos2025.stats E1", st["p"], old["E1"])
        num("c2 vs r1_oos2025.stats c2", st["c2"], old["c2"])
        num("rho vs r1_oos2025.stats (c2-E1)/(1-E1)", st["rho"], (old["c2"] - old["E1"]) / (1 - old["E1"]))
        num("p vs oos2025_results.csv E1", st["p"], float(oos[(name, "E1")]))
        num("c2 vs oos2025_results.csv c2", st["c2"], float(oos[(name, "c2")]))
        num("rho vs oos2025_results.csv (c2-E1)/(1-E1)", st["rho"], rho_ref)
        for mine, ref in (("n_items", "items"), ("n_resp", "responses"), ("n_err", "errors")):
            lines.append(f"{'OK ' if str(counts[mine]) == oos[(name, ref)] else 'BAD'} {tag} {mine} {counts[mine]} "
                         f"vs oos2025_results.csv {ref} {oos[(name, ref)]}")
    else:
        mode = rd.Mode(c.dataset, c.mode, c.denom, c.truth, c.err, c.excl, f())
        cons, flag, cuts = rd.conservatism(data[c.dataset], c.dataset)
        d = rd.build(data[c.dataset], mode, cons, flag, cuts)
        old = {x: float(v) for x, v in rd.stats(d, np.ones(len(d["n"]))).items()}
        num("p vs r1_dependence.stats E1", st["p"], old["E1"])
        num("c2 vs r1_dependence.stats c2", st["c2"], old["c2"])
        num("rho vs r1_dependence.stats w", st["rho"], old["w"])
        row = refs["r1"][(c.dataset, c.mode, c.denom)]
        for mine, ref in (("p", "E1"), ("c2", "c2"), ("rho", "w")):
            s6(f"{mine} vs results_r1.csv {ref}", st[mine], row[ref])
        for x in ("n_items", "n_resp", "n_err"):
            lines.append(f"{'OK ' if str(counts[x]) == row[x] else 'BAD'} {tag} {x} {counts[x]} vs results_r1.csv {row[x]}")
    pol = refs["policy"].get((c.dataset, c.mode, c.denom))
    if pol is not None:
        for mine, ref in (("p", "p_A"), ("c2", "c_A"), ("rho", "rho_A")):
            s6(f"{mine} vs policy_r1.csv {ref}", st[mine], pol[ref])
    return lines


def model_truth(mu: float, sa: float, sb: float) -> dict[str, float]:
    """p, c2, rho, q, d2, rho_person of the crossed logit-normal model by Gauss-Hermite quadrature."""
    x, wx = np.polynomial.hermite_e.hermegauss(GH_NODES)
    wx = wx / wx.sum()
    P = expit(mu + sa * x[:, None] + sb * x[None, :])  # rows: item effect, columns: examiner effect
    theta, phi = P @ wx, wx @ P
    p = float(wx @ theta)
    c2, d2 = float(wx @ theta**2) / p, float(wx @ phi**2) / p
    return {"p": p, "c2": c2, "rho": (c2 - p) / (1 - p), "q": p, "d2": d2, "rho_person": (d2 - p) / (1 - p)}


def calibrate(p: float, rho: float, rhop: float) -> tuple[float, float, float, str, float]:
    """Solve (mu, s_a, s_b) so that the model's p, rho, rho_person equal the observed values.

    Returns:
        mu, s_a, s_b, a note on fixed sigmas, and the largest absolute residual.
    """
    free_a, free_b = rho > 0, rhop > 0

    def unpack(z: np.ndarray) -> tuple[float, float, float]:
        i = 1
        sa = sb = SIGMA_SMALL
        if free_a:
            sa, i = float(np.exp(z[i])), i + 1
        if free_b:
            sb = float(np.exp(z[i]))
        return float(z[0]), sa, sb

    def fun(z: np.ndarray) -> np.ndarray:
        t = model_truth(*unpack(z))
        r = [logit(t["p"]) - logit(p)]
        r += [t["rho"] - rho] if free_a else []
        r += [t["rho_person"] - rhop] if free_b else []
        return np.array(r)

    z0 = np.array([logit(p)] + [0.0] * (int(free_a) + int(free_b)))
    lo = [-30.0] + [-8.0] * (len(z0) - 1)
    hi = [10.0] + [3.0] * (len(z0) - 1)
    sol = least_squares(fun, z0, bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    note = ";".join(x for x, ok in (("s_a fixed small (rho<=0)", free_a), ("s_b fixed small (rho_person<=0)", free_b))
                    if not ok)
    return *unpack(sol.x), note, float(np.max(np.abs(fun(sol.x))))


def simulate(m: Mat, mu: float, sa: float, sb: float, n_sets: int, B: int,
             rng: np.random.Generator) -> tuple[dict[str, np.ndarray], dict[tuple[str, str], np.ndarray]]:
    """Point estimates (n_sets,) and intervals (n_sets, 2) per scheme for data drawn from the model on X."""
    I, J = m.X.shape
    est = {s: np.full(n_sets, np.nan) for s in STATS}
    iv = {(sch, s): np.full((n_sets, 2), np.nan) for sch in SCHEMES for s in STATS}
    one_i, one_j = np.ones((1, I)), np.ones((1, J))
    for r in range(n_sets):
        a, b = rng.normal(0.0, sa, I), rng.normal(0.0, sb, J)
        Y = (rng.random((I, J)) < expit(mu + a[:, None] + b[None, :])) * m.X
        for s, v in estimates(m, Y, one_i, one_j).items():
            est[s][r] = v[0]
        for sch in SCHEMES:
            bs = estimates(m, Y, *boot_weights(m, sch, B, rng))
            for s in STATS:
                lo, hi, _, _ = summarise(bs[s])
                iv[(sch, s)][r] = lo, hi
    return est, iv


def fmt(v: object) -> object:
    """CSV formatting: floats with 10 significant digits."""
    return f"{v:.10g}" if isinstance(v, float) else v


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows (union of keys, first-seen order)."""
    fields: list[str] = []
    for r in rows:
        fields += [x for x in r if x not in fields]
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for r in rows:
            wr.writerow({x: fmt(v) for x, v in r.items()})


def cell_table(c: Cell, m: Mat, boot: int) -> dict[str, object]:
    """Point estimates and the three bootstrap intervals of one cell."""
    I, J = m.X.shape
    pt = {s: float(v[0]) for s, v in estimates(m, m.Y, np.ones((1, I)), np.ones((1, J))).items()}
    row: dict[str, object] = {
        "dataset": c.dataset, "mode": mode_name(c), "denom": c.denom, "E": "+".join(sorted(c.err)),
        "excluded": "+".join(sorted(c.excl)), "dropped_examiners": m.dropped, "dropped_examiner_errors": m.dropped_err,
        "n_items": I, "n_clusters": m.n_clusters, "n_persons": J, "n_persons_ge3": int(m.pmask.sum()),
        "n_resp": int(m.X.sum()), "n_err": int(m.Y.sum()), **pt}
    for sch in SCHEMES:
        seed = seed_of("r1_twoway", c.dataset, mode_name(c), c.denom, sch)
        bs = estimates(m, m.Y, *boot_weights(m, sch, boot, np.random.default_rng(seed)))
        for s in STATS:
            lo, hi, se, nanf = summarise(bs[s])
            row.update({f"{s}_{sch}_lo": lo, f"{s}_{sch}_hi": hi, f"{s}_{sch}_se": se, f"{s}_{sch}_nanfrac": nanf})
        row[f"seed_{sch}"] = seed
    row["boot"] = boot
    return row


def cover_rows(c: Cell, m: Mat, row: dict[str, object], n_sets: int, B: int) -> list[dict[str, object]]:
    """Calibrate the crossed model to one cell, simulate, and return one row per (statistic, scheme)."""
    mu, sa, sb, note, resid = calibrate(float(row["p"]), float(row["rho"]), float(row["rho_person"]))
    tr = model_truth(mu, sa, sb)
    seed = seed_of("r1_twoway", "cover", c.dataset, mode_name(c), c.denom)
    t0 = time.time()
    est, iv = simulate(m, mu, sa, sb, n_sets, B, np.random.default_rng(seed))
    logger.info("cover %s/%s/%s: mu %.4f s_a %.4f s_b %.4f (%s) max|resid| %.1e; truth p %.5f rho %.4f "
                "rho_person %.4f; %d sets x B %d in %.1f s, seed %d", c.dataset, c.mode, c.denom, mu, sa, sb,
                note or "all free", resid, tr["p"], tr["rho"], tr["rho_person"], n_sets, B, time.time() - t0, seed)
    out = []
    for s in STATS:
        e = est[s][np.isfinite(est[s])]
        for sch in SCHEMES:
            lo, hi = iv[(sch, s)][:, 0], iv[(sch, s)][:, 1]
            ok = np.isfinite(lo) & np.isfinite(hi)
            hit = ok & (lo <= tr[s]) & (tr[s] <= hi)
            out.append({"dataset": c.dataset, "mode": c.mode, "denom": c.denom, "n_sets": n_sets, "boot": B,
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


def main() -> None:
    """Build every cell, write twoway_r1.csv, run the coverage check, write twoway_cover.csv and twoway.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--fbi", "--footwear", "--blood", "--latent2025", "--ref-r1", "--ref-oos", "--ref-policy", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--sets", type=int, default=300)
    ap.add_argument("--sim-boot", type=int, default=500)
    ap.add_argument("--max-sim-min", type=float, default=15.0, help="drop to 200 sets if the projection exceeds this")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "twoway.log", mode="w"), logging.StreamHandler()])
    t0 = time.time()
    logger.info("r1_twoway.py; python %s; numpy %s; scipy %s; threads %s; boot %d; sets %d; sim boot %d; %s",
                sys.version.split()[0], np.__version__, scipy.__version__,
                ",".join(f"{v}={os.environ.get(v)}" for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                                               "OMP_NUM_THREADS")),
                args.boot, args.sets, args.sim_boot, time.strftime("%Y-%m-%d %H:%M:%S"))
    raw2025 = ro.load(args.latent2025)
    data = {"fbi": rd.load_fbi(str(args.fbi)), "footwear": rd.load_footwear(str(args.footwear)),
            "blood": rd.load_blood(str(args.blood)), "latent2025": rp.load_2025(args.latent2025)}
    with open(args.ref_r1) as fh:
        r1 = {(r["dataset"], r["mode"], r["denom"]): r for r in csv.DictReader(fh)}
    with open(args.ref_oos) as fh:
        oos = {(r["mode"], r["metric"]): r["value"] for r in csv.DictReader(fh) if r["section"] == "item"}
    with open(args.ref_policy) as fh:
        pol = {(r["dataset"], r["mode"], r["denom"]): r for r in csv.DictReader(fh) if r["C_scope"] == "C_narrow"}
    refs = {"r1": r1, "oos": oos, "policy": pol}
    rows: list[dict[str, object]] = []
    mats: dict[tuple[str, str, str], tuple[Cell, Mat]] = {}
    checks: list[str] = []
    for c in cells():
        m = build_matrix(data[c.dataset], c)
        row = cell_table(c, m, args.boot)
        rows.append(row)
        mats[(c.dataset, mode_name(c), c.denom)] = (c, m)
        logger.info("== %s/%s/%s: items %d clusters %d examiners %d (n_j>=3: %d) resp %d err %d%s; seeds %s",
                    c.dataset, mode_name(c), c.denom, row["n_items"], row["n_clusters"], row["n_persons"],
                    row["n_persons_ge3"], row["n_resp"], row["n_err"],
                    f"; dropped 1 examiner with {m.dropped_err} errors" if m.dropped else "",
                    "/".join(str(row[f"seed_{s}"]) for s in SCHEMES))
        if not c.drop_top:
            checks += ref_checks(c, {s: float(row[s]) for s in STATS}, m, data, raw2025, refs)
    write_csv(args.out / "twoway_r1.csv", rows)
    logger.info("wrote twoway_r1.csv (%d rows) at %.1f s", len(rows), time.time() - t0)

    n_sets = args.sets
    _, m0 = mats[COVER_CELLS[0]]
    tp = time.time()
    simulate(m0, -3.0, 1.0, 1.0, 3, args.sim_boot, np.random.default_rng(seed_of("r1_twoway", "pilot")))
    per = (time.time() - tp) / 3 / m0.X.size
    proj = per * n_sets * sum(mats[k][1].X.size for k in COVER_CELLS) / 60
    logger.info("coverage pilot: projected %.1f min for %d sets", proj, n_sets)
    if proj > args.max_sim_min and n_sets > 200:
        n_sets = 200
        logger.info("projection above %.0f min: sets reduced to 200", args.max_sim_min)
    cov: list[dict[str, object]] = []
    for key in COVER_CELLS:
        c, m = mats[key]
        row = next(r for r in rows if (r["dataset"], r["mode"], r["denom"]) == key)
        cov += cover_rows(c, m, row, n_sets, args.sim_boot)
    write_csv(args.out / "twoway_cover.csv", cov)
    summary(rows, cov)
    n_bad = sum(x.startswith("BAD") for x in checks)
    logger.info("== checks (%d, %d BAD)", len(checks), n_bad)
    for x in checks:
        logger.info("%s", x)
    logger.info("done in %.1f s", time.time() - t0)
    if n_bad:
        raise SystemExit(f"{n_bad} checks failed")


def summary(rows: list[dict[str, object]], cov: list[dict[str, object]]) -> None:
    """Log the two human-readable tables."""
    def iv(r: dict[str, object], s: str, sch: str) -> str:
        return f"[{r[f'{s}_{sch}_lo']:.3f},{r[f'{s}_{sch}_hi']:.3f}]"

    logger.info("== table 1: rho (item side) and rho_person (examiner side), 95% percentile intervals; "
                "I = items/clusters, P = examiners, 2 = two-way")
    logger.info("%-34s %4s %4s %5s %7s | %7s %-16s %-16s %-16s | %7s %-16s %-16s %-16s", "cell", "I", "P", "err", "p",
                "rho", "I", "P", "2", "rho_P", "I", "P", "2")
    for r in rows:
        cell = f"{r['dataset']}/{r['mode']}/{r['denom']}"
        logger.info("%-34s %4d %4d %5d %7.4f | %7.3f %-16s %-16s %-16s | %7.3f %-16s %-16s %-16s", cell,
                    r["n_items"], r["n_persons"], r["n_err"], r["p"], r["rho"], iv(r, "rho", "items"),
                    iv(r, "rho", "persons"), iv(r, "rho", "twoway"), r["rho_person"], iv(r, "rho_person", "items"),
                    iv(r, "rho_person", "persons"), iv(r, "rho_person", "twoway"))
    logger.info("-- nan share of draws (rho, two-way) and SE of rho per scheme")
    for r in rows:
        logger.info("%-34s nan %.3f | se I %.4f P %.4f 2 %.4f", f"{r['dataset']}/{r['mode']}/{r['denom']}",
                    r["rho_twoway_nanfrac"], r["rho_items_se"], r["rho_persons_se"], r["rho_twoway_se"])
    logger.info("== table 2: coverage of nominal 95% intervals (undefined interval counts as a miss) and mean width")
    logger.info("%-28s %-10s %8s %9s | %6s %6s %6s | %7s %7s %7s | %s", "cell", "stat", "true", "bias", "cov I",
                "cov P", "cov 2", "wid I", "wid P", "wid 2", "sets / undefined I,P,2")
    for i in range(0, len(cov), len(SCHEMES)):
        g = cov[i:i + len(SCHEMES)]
        if g[0]["stat"] not in ("c2", "rho", "rho_person"):
            continue
        logger.info("%-28s %-10s %8.4f %9.5f | %6.3f %6.3f %6.3f | %7.4f %7.4f %7.4f | %d / %s",
                    f"{g[0]['dataset']}/{g[0]['mode']}/{g[0]['denom']}", g[0]["stat"], g[0]["true"], g[0]["bias"],
                    *(x["coverage_all"] for x in g), *(x["mean_width"] for x in g), g[0]["n_sets"],
                    ",".join(str(x["n_ci_undefined"]) for x in g))


if __name__ == "__main__":
    main()
