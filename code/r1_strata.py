"""Stratified check: does conditioning on observable difficulty remove the amplification?

Error mode: false exclusion on mated latent-print pairs (FBI/Noblis 2011), all presentations.
Items are stratified by observable indicators of difficulty:
  quality   - LQMetric overall quality of the latent (tertiles over items)
  rating    - mean difficulty rating given by the examiners who compared the pair (tertiles; items
              nobody rated form their own stratum)
  novalue   - share of examiners who judged the latent to be of no value (tertiles)
  q_x_r     - quality tertile crossed with rating stratum
For each stratification the script reports, per stratum, E[theta], E[theta^2], c2 and kappa, and the
residual amplification kappa_within = E[theta^2] / E[p_s^2], where p_s is the stratum mean error rate,
i.e. what remains if the analyst conditions the error probability on the stratum.
A binomial logistic regression of the item error rate on the three indicators gives an item-level
prediction p_hat_i and kappa_glm = E[theta^2] / E[p_hat^2] (fitted in sample, so it is a lower bound on
what remains unexplained).
Intervals: cluster bootstrap over latents.

Run: uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 \
       python -I r1_strata.py --fbi <fbi_testresponses.txt> --lqm <BlackBox_LQMetricValues.txt> --out . --boot 1000
"""
from __future__ import annotations

import argparse
import csv
import logging
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)
DIFF = {"A_Obvious": 1, "B_Easy": 2, "C_Medium": 3, "D_Difficult": 4, "E_VeryDifficult": 5}


def load(fbi: Path, lqm: Path) -> dict[str, np.ndarray]:
    """Per mated pair with at least three responses: counts, cluster and difficulty indicators."""
    n: dict[str, int] = defaultdict(int)
    k: dict[str, int] = defaultdict(int)
    nv: dict[str, int] = defaultdict(int)
    dsum: dict[str, int] = defaultdict(int)
    dcnt: dict[str, int] = defaultdict(int)
    mated: dict[str, bool] = {}
    with open(fbi, encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pid = row["Pair_ID"]
            mated[pid] = row["Mating"] == "Mates"
            n[pid] += 1
            k[pid] += int(row["Compare_Value"] == "Exclusion")
            nv[pid] += int(row["Latent_Value"] == "NV")
            if row["Difficulty"] in DIFF:
                dsum[pid] += DIFF[row["Difficulty"]]
                dcnt[pid] += 1
    qual: dict[str, float] = {}
    with open(lqm, encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qual[row["Pair_ID"]] = float(row["LQMetric OverallQuality"])
    pids = sorted(p for p in n if mated[p] and n[p] >= 3)
    missing = [p for p in pids if p not in qual]
    if missing:
        LOG.warning("%d mated pairs have no LQMetric value and are dropped", len(missing))
        pids = [p for p in pids if p in qual]
    nn = np.array([n[p] for p in pids], dtype=float)
    kk = np.array([k[p] for p in pids], dtype=float)
    rating = np.array([dsum[p] / dcnt[p] if dcnt[p] else np.nan for p in pids])
    _, cl = np.unique(np.array([p[1:4] for p in pids]), return_inverse=True)
    return {"n": nn, "k": kk, "t1": kk / nn, "t2": kk * (kk - 1) / (nn * (nn - 1)),
            "quality": np.array([qual[p] for p in pids]), "rating": rating,
            "novalue": np.array([nv[p] / n[p] for p in pids]), "cl": cl}


def tertile(x: np.ndarray) -> np.ndarray:
    """Tertile index 0..2 over finite values; NaN goes to stratum 3."""
    out = np.full(len(x), 3, dtype=int)
    ok = np.isfinite(x)
    lo, hi = np.quantile(x[ok], [1 / 3, 2 / 3])
    out[ok] = (x[ok] > lo).astype(int) + (x[ok] > hi).astype(int)
    return out


def kappa_within(d: dict[str, np.ndarray], s: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(kappa overall, kappa within strata) for weights w of shape (B, I)."""
    e1 = (w @ d["t1"]) / w.sum(axis=1)
    e2 = (w @ d["t2"]) / w.sum(axis=1)
    den = np.zeros(w.shape[0])
    for g in np.unique(s):
        m = (s == g).astype(float)
        wg = w * m
        tot = wg.sum(axis=1)
        ps = np.divide(wg @ d["t1"], tot, out=np.zeros_like(tot), where=tot > 0)
        den += tot * ps**2
    return e2 / e1**2, e2 / (den / w.sum(axis=1))


def glm_kappa(d: dict[str, np.ndarray], w: np.ndarray) -> float:
    """kappa after an item-level binomial logistic fit on the three indicators (in sample)."""
    r = np.where(np.isfinite(d["rating"]), d["rating"], np.nanmean(d["rating"]))
    x = np.column_stack([np.ones(len(r)), d["quality"] / 100.0, r, d["novalue"], 1.0 * ~np.isfinite(d["rating"])])
    y, m = d["k"], d["n"] * w
    beta = np.zeros(x.shape[1])
    for _ in range(60):
        eta = np.clip(x @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        h = x.T @ (x * (m * p * (1 - p))[:, None]) + 1e-8 * np.eye(x.shape[1])
        step = np.linalg.solve(h, x.T @ (w * y - m * p))
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    p = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
    return float((w @ d["t2"]) / (w @ p**2))


def main() -> None:
    """Write strata_r1.csv and strata.log with the stratified amplification."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fbi", type=Path, required=True)
    ap.add_argument("--lqm", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(a.out / "strata.log", mode="w"), logging.StreamHandler()])
    d = load(a.fbi, a.lqm)
    seed = zlib.crc32(b"r1|strata|fbi|FE") % 2**32
    rng = np.random.default_rng(seed)
    ncl = int(d["cl"].max()) + 1
    mult = rng.multinomial(ncl, np.full(ncl, 1 / ncl), size=a.boot)[:, d["cl"]].astype(float)
    ones = np.ones((1, len(d["k"])))
    q, r, v = tertile(d["quality"]), tertile(d["rating"]), tertile(d["novalue"])
    strat = {"quality": q, "rating": r, "novalue": v, "q_x_r": q * 4 + r}
    LOG.info("items=%d clusters=%d responses=%d errors=%d seed=%d boot=%d", len(d["k"]), ncl, int(d["n"].sum()),
             int(d["k"].sum()), seed, a.boot)
    rows: list[dict[str, object]] = []
    for name, s in strat.items():
        k_all, k_in = kappa_within(d, s, ones)
        b_all, b_in = kappa_within(d, s, mult)
        lo, hi = np.nanquantile(b_in, [0.025, 0.975])
        share = np.nanmean((b_in - 1) / (b_all - 1))
        LOG.info("%-8s kappa_all=%.2f kappa_within=%.2f [%.2f, %.2f]  share of (kappa-1) left=%.2f (boot mean %.2f)",
                 name, k_all[0], k_in[0], lo, hi, (k_in[0] - 1) / (k_all[0] - 1), share)
        rows.append({"stratification": name, "stratum": "ALL", "items": len(s), "E1": float(np.mean(d["t1"])),
                     "E2": float(np.mean(d["t2"])), "kappa": float(k_all[0]), "kappa_within": float(k_in[0]),
                     "kw_lo": float(lo), "kw_hi": float(hi)})
        for g in np.unique(s):
            m = s == g
            e1, e2 = float(np.mean(d["t1"][m])), float(np.mean(d["t2"][m]))
            LOG.info("   stratum %2d: items=%3d errors=%3d E1=%.4f c2=%.4f kappa=%.2f", g, int(m.sum()),
                     int(d["k"][m].sum()), e1, e2 / e1 if e1 else float("nan"), e2 / e1**2 if e1 else float("nan"))
            rows.append({"stratification": name, "stratum": int(g), "items": int(m.sum()), "E1": e1, "E2": e2,
                         "kappa": e2 / e1**2 if e1 else float("nan"), "kappa_within": "", "kw_lo": "", "kw_hi": ""})
    kg = glm_kappa(d, np.ones(len(d["k"])))
    bg = np.array([glm_kappa(d, mult[b]) for b in range(min(a.boot, 300))])
    LOG.info("glm      kappa_glm=%.2f [%.2f, %.2f] (in-sample fit; 300 refits)", kg, *np.nanquantile(bg, [0.025, 0.975]))
    rows.append({"stratification": "glm", "stratum": "ALL", "items": len(d["k"]), "E1": float(np.mean(d["t1"])),
                 "E2": float(np.mean(d["t2"])), "kappa": "", "kappa_within": kg,
                 "kw_lo": float(np.nanquantile(bg, 0.025)), "kw_hi": float(np.nanquantile(bg, 0.975))})
    with open(a.out / "strata_r1.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
