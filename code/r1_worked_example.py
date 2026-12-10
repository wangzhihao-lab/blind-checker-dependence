"""Worked example of Section 5: an HFE that needs a performer and a blind verifier to miss the same indication.

For a basic HEP p of the performer and of the verifier (p = 1e-2 and 1e-3), the HFE probability is p * c2, where
c2 is the probability that the verifier misses given that the performer missed, and the reduction factor credited
to the check is p / (p c2) = 1 / c2. Treatments of the check (rows):
  zero, low, moderate, high - THERP levels, rho = 0, 1/20, 1/7, 1/2 and c2 = p + rho (1 - p);
  meas5   - mean item-side coefficient of the five miss pools with error rates below 20% (level_pooled.csv, rows
            set = latenta, latentb, footwear, bloodmiss, dermmiss, stat = rho), with the t interval on four degrees
            of freedom (mean +/- t_{0.975,4} s / sqrt(5)), the interval used in the paper for a sample of tasks;
  cond    - coefficient after conditioning on crack size (review_updates.csv block C, rho_cond of the 11 pools):
            median, with the smallest and largest value as the range;
  shared  - no dependence level; p varies between task instances as a log-normal with mean p and error factor
            EF = 5 (range EF 2 to 10), one instance drawn for both people: c2 = E[theta^2] / p = p (1 + CV^2),
            sigma = ln(EF) / 1.645 (as r1_psa_example.py), CV^2 = exp(sigma^2) - 1;
  modshared - moderate dependence on top of the same log-normal (EF 5) drawn once for both people:
            joint = E[theta (theta + rho (1 - theta))] = (1 - rho) p^2 (1 + CV^2) + rho p. If the distribution
            expresses the analyst's uncertainty about one fixed p this is the state-of-knowledge correlation;
            if it expresses variation between instances it counts the dependence twice.
Cut set: the HFE together with an initiating event of 0.1 per year and a hardware failure of probability 1e-2,
frequency = 1e-3 * joint. Floors: minimum joint HEPs of 1e-5 and 1e-6 quoted in Section 2 of the paper.

Self-checks (stop on BAD): the five pool coefficients and their mean equal level_pooled.csv (mean_rho, 1e-12);
ratios joint / p^2 equal review_updates.csv block I where the same cell exists (THERP low and moderate,
shared_lognormal_EF2/EF10, measured_rho0.25 at p = 1e-3; relative 1e-5); a Monte Carlo draw of 2,000,000
log-normal values reproduces the shared and modshared joint probabilities (relative 1%); the CSV stores 10 significant digits, hence 1e-9 for the mean.

Outputs (--out): worked_example.csv (row, p, stat, value), worked_example.log (last line DONE).

Run (from spike/):
/bin/bash -c \
  'uv run --no-project \
  --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with scipy==1.18.1 python -I \
  r1_worked_example.py --pooled level_pooled.csv --review review_updates.csv --out .'
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import statistics
import zlib
from pathlib import Path

import numpy as np
from scipy import stats as sst

logger = logging.getLogger(__name__)

PS: tuple[float, ...] = (1e-2, 1e-3)
LEVELS: tuple[tuple[str, float], ...] = (("zero", 0.0), ("low", 0.05), ("moderate", 1.0 / 7.0), ("high", 0.5))
POOLS: tuple[str, ...] = ("latenta", "latentb", "footwear", "bloodmiss", "dermmiss")
EF_MAIN, EF_LO, EF_HI = 5.0, 2.0, 10.0
Z95 = 1.645  # as r1_psa_example.py, whose error factors the paper quotes
IE_FREQ, HW_PROB = 0.1, 1e-2
FLOORS: tuple[float, ...] = (1e-5, 1e-6)
MC_DRAWS = 2_000_000


def cv2(ef: float) -> float:
    """Squared coefficient of variation of a log-normal with error factor ef (95th percentile / median)."""
    sigma = math.log(ef) / Z95
    return math.expm1(sigma * sigma)


def c2_level(p: float, rho: float) -> float:
    """Conditional probability of the second failure under the dependence equation."""
    return p + rho * (1.0 - p)


def joint_modshared(p: float, rho: float, ef: float) -> float:
    """E[theta (theta + rho (1 - theta))] for a log-normal theta with mean p and error factor ef."""
    return (1.0 - rho) * p * p * (1.0 + cv2(ef)) + rho * p


def read_rows(path: Path) -> list[dict[str, str]]:
    """All rows of a CSV file."""
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def five_rho(rows: list[dict[str, str]]) -> tuple[list[float], float]:
    """The five pool coefficients and the stored mean of level_pooled.csv.

    Raises:
        LookupError: if a pool or the mean is missing.
    """
    vals = []
    for code in POOLS:
        hit = [r for r in rows if r["set"] == code and r["level"] == "-" and r["stat"] == "rho"]
        if len(hit) != 1:
            raise LookupError(f"level_pooled.csv: {len(hit)} rho rows for {code}")
        vals.append(float(hit[0]["est"]))
    mean = [r for r in rows if r["set"] == "miss_lowp5" and r["level"] == "-" and r["stat"] == "mean_rho"]
    if len(mean) != 1:
        raise LookupError("level_pooled.csv: mean_rho row")
    return vals, float(mean[0]["est"])


def block(rows: list[dict[str, str]], blk: str, dataset: str, stat: str) -> float:
    """One value of review_updates.csv.

    Raises:
        LookupError: if the row is missing or ambiguous.
    """
    hit = [r for r in rows if r["block"] == blk and r["dataset"] == dataset and r["stat"] == stat]
    if len(hit) != 1:
        raise LookupError(f"review_updates.csv: {len(hit)} rows for {blk}/{dataset}/{stat}")
    return float(hit[0]["est"])


def treatments(rho5: list[float], cond: list[float]) -> list[tuple[str, str, float, float, float]]:
    """(row, kind, central, lower, upper): kind 'level' uses rho; 'shared' uses error factors."""
    m = statistics.fmean(rho5)
    half = float(sst.t.ppf(0.975, len(rho5) - 1)) * statistics.stdev(rho5) / math.sqrt(len(rho5))
    out = [(name, "level", r, r, r) for name, r in LEVELS]
    out.append(("meas5", "level", m, m - half, m + half))
    out.append(("cond", "level", statistics.median(cond), min(cond), max(cond)))
    out.append(("shared", "shared", EF_MAIN, EF_LO, EF_HI))
    out.append(("modshared", "modshared", EF_MAIN, EF_MAIN, EF_MAIN))
    return out


def values(kind: str, p: float, x: float) -> tuple[float, float]:
    """c2 and joint probability for one treatment parameter x (rho or error factor)."""
    if kind == "level":
        c = c2_level(p, x)
        return c, p * c
    if kind == "shared":
        j = p * p * (1.0 + cv2(x))
        return j / p, j
    j = joint_modshared(p, 1.0 / 7.0, x)
    return j / p, j


def main() -> None:
    """Compute the table, run the self-checks, write worked_example.csv and worked_example.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--pooled", "--review", "--out"):
        ap.add_argument(a, type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "worked_example.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    pooled, review = read_rows(args.pooled), read_rows(args.review)
    rho5, stored_mean = five_rho(pooled)
    cond = [block(review, "C", ds, "rho_cond") for ds in
            ("AET", "AUT", "AUA", "BET", "BEO", "BRT", "CUT", "CPT", "FEH", "FEA", "FUT")]
    checks: list[str] = []

    def chk(label: str, mine: float, ref: float, rel: float) -> None:
        d = abs(mine - ref) / max(abs(ref), 1e-300)
        checks.append(f"{'OK ' if d <= rel else 'BAD'} {label}: mine {mine:.10g} ref {ref:.10g} rel {d:.1e}")

    chk("mean of five rho vs level_pooled.csv mean_rho", statistics.fmean(rho5), stored_mean, 1e-9)
    chk("cond median vs block C all_11 rho_cond_median", statistics.median(cond),
        block(review, "C", "all_11", "rho_cond_median"), 1e-9)
    chk("cond max vs block C all_11 rho_cond_max", max(cond), block(review, "C", "all_11", "rho_cond_max"), 1e-9)
    chk("cond min vs block C all_11 rho_cond_min", min(cond), block(review, "C", "all_11", "rho_cond_min"), 1e-9)
    rows: list[dict[str, object]] = []
    table = treatments(rho5, cond)
    for name, kind, x, lo, hi in table:
        for p in PS:
            c, j = values(kind, p, x)
            c_lo, j_lo = values(kind, p, lo)
            c_hi, j_hi = values(kind, p, hi)
            if kind == "shared":  # a larger error factor gives a larger c2; keep lo <= hi in c2
                c_lo, c_hi, j_lo, j_hi = min(c_lo, c_hi), max(c_lo, c_hi), min(j_lo, j_hi), max(j_lo, j_hi)
            stats_ = {"param": x, "param_lo": lo, "param_hi": hi, "c2": c, "c2_lo": c_lo, "c2_hi": c_hi,
                      "joint": j, "joint_lo": j_lo, "joint_hi": j_hi, "ratio_p2": j / (p * p),
                      "reduction": 1.0 / c, "reduction_lo": 1.0 / max(c_lo, c_hi), "reduction_hi": 1.0 / min(c_lo, c_hi),
                      "cutset": IE_FREQ * HW_PROB * j, "cutset_lo": IE_FREQ * HW_PROB * j_lo,
                      "cutset_hi": IE_FREQ * HW_PROB * j_hi}
            for fl in FLOORS:
                stats_[f"joint_over_floor_{fl:.0e}"] = j / fl
            for s, v in stats_.items():
                rows.append({"row": name, "p": f"{p:.0e}", "stat": s, "value": v})
    by = {(r["row"], r["p"], r["stat"]): float(r["value"]) for r in rows}
    sokc = {p: by[("modshared", f"{p:.0e}", "joint")] / by[("moderate", f"{p:.0e}", "joint")] - 1.0 for p in PS}
    for p, v in sokc.items():
        rows.append({"row": "modshared_vs_moderate", "p": f"{p:.0e}", "stat": "rel_increase", "value": v})
    for ref_name, mine_key in (("THERP_low", ("low", "1e-03")), ("THERP_moderate", ("moderate", "1e-03"))):
        chk(f"ratio_to_indep|{ref_name} p=0.001 vs block I", by[(*mine_key, "ratio_p2")],
            block(review, "I", "p=0.001", f"ratio_to_indep|{ref_name}"), 1e-5)
    for ef, ref_name in ((EF_LO, "shared_lognormal_EF2"), (EF_HI, "shared_lognormal_EF10")):
        chk(f"ratio_to_indep|{ref_name} p=0.001 vs block I", 1.0 + cv2(ef),
            block(review, "I", "p=0.001", f"ratio_to_indep|{ref_name}"), 1e-5)
    chk("ratio_to_indep|measured_rho0.25 p=0.001 vs block I", values("level", 1e-3, 0.25)[1] / 1e-6,
        block(review, "I", "p=0.001", "ratio_to_indep|measured_rho0.25"), 1e-5)
    chk("ratio_to_indep|shared_EF5+THERP_moderate p=0.001 vs block I", by[("modshared", "1e-03", "ratio_p2")],
        block(review, "I", "p=0.001", "ratio_to_indep|shared_EF5+THERP_moderate"), 1e-5)
    rng = np.random.default_rng(zlib.crc32(b"r1_worked_example|mc") % 2**32)
    sigma = math.log(EF_MAIN) / Z95
    for p in PS:
        th = p * np.exp(sigma * rng.standard_normal(MC_DRAWS) - 0.5 * sigma * sigma)  # mean p
        chk(f"Monte Carlo shared joint p={p:.0e}", float(np.mean(th * th)), by[("shared", f"{p:.0e}", "joint")], 0.01)
        mc = float(np.mean(th * (th + (1.0 / 7.0) * (1.0 - th))))
        chk(f"Monte Carlo modshared joint p={p:.0e}", mc, by[("modshared", f"{p:.0e}", "joint")], 0.01)
    with open(args.out / "worked_example.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["row", "p", "stat", "value"])
        wr.writeheader()
        for r in rows:
            wr.writerow({**r, "value": f"{float(r['value']):.10g}"})
    n_bad = sum(c.startswith("BAD") for c in checks)
    logger.info("r1_worked_example.py; five rho %s; t interval half-width from t_{0.975,%d}",
                ", ".join(f"{v:.4f}" for v in rho5), len(rho5) - 1)
    logger.info("== self-checks (%d, %d BAD)", len(checks), n_bad)
    for c in checks:
        logger.info("  %s", c)
    logger.info("== table: c2 [range], joint HEP [range], reduction factor 1/c2 [range], cut set per year")
    for name, _, x, lo, hi in table:
        for p in PS:
            k = (name, f"{p:.0e}")
            logger.info("%-10s p=%s param %.4g [%.4g, %.4g]  c2 %.4g [%.4g, %.4g]  joint %.3e [%.3e, %.3e]  "
                        "reduction %.3g [%.3g, %.3g]  cutset %.2e", name, k[1], x, lo, hi, by[(*k, "c2")],
                        by[(*k, "c2_lo")], by[(*k, "c2_hi")], by[(*k, "joint")], by[(*k, "joint_lo")],
                        by[(*k, "joint_hi")], by[(*k, "reduction")], by[(*k, "reduction_lo")],
                        by[(*k, "reduction_hi")], by[(*k, "cutset")])
    for p, v in sokc.items():
        logger.info("modshared over moderate at p=%.0e: +%.2f%%", p, 100 * v)
    if n_bad:
        raise SystemExit(f"{n_bad} checks failed")
    logger.info("DONE")


if __name__ == "__main__":
    main()
