"""PSA worked example: error factors vs rho, joint failure of two-person checks, double counting, two-inspector POD.

Notation (independent, unaware second person): theta = per-instance error probability, p = E[theta],
rho = Var(theta) / (p (1 - p)), c = p + rho (1 - p), J = E[theta^2] = p c = p^2 + rho p (1 - p),
A2 = E[theta^2] / p^2 = 1 + CV^2. Lognormal with error factor EF: sigma = ln(EF) / 1.645,
CV^2 = exp(sigma^2) - 1.

Tables
  A1  rho implied by "mean p, lognormal EF" when both persons share one draw: rho = CV^2 p / (1 - p).
  A2  CV^2 and equivalent EF implied by THERP low / moderate / high dependence at each p.
  A3  equivalent EF of the measured data (forensic PRES cells from twoway_r1.csv; NDE misses and false
      calls from nde_r1.csv with flaw-bootstrap intervals of A2 mapped to EF).
  B   joint failure J of a two-person check, and J / p^2, under several dependence assumptions;
      ratio of "rho constant" to "dispersion constant" extrapolation.
  C   double counting: correlated sampling of a lognormal and a THERP level applied on top;
      Monte Carlo check of one cell.
  D   two-inspector probability of detection under measured rho.

The rho and A2 values used in Tables B and D are computed at run time (derive_inputs):
  - miss-type rho quartiles over 19 values: five forensic PRES cells of twoway_r1.csv (FORENSIC_MISS),
    13 NDE rows of nde_r1.csv with analysis=miss, stat=rho, and the visual-inspection row recomputed from
    spencer1996_table8.csv (flaws 1-15, the same estimator); quantiles by numpy's default
    linear interpolation;
  - rare-error rho: nde_r1.csv analysis=summary_false_call, dataset=all, stat=median;
  - forensic A2 = c2 / p of the five forensic cells: minimum, median, maximum;
  - Table D: median of nde_r1.csv bb_catalogued rho_cond (size-conditioned), median of the 13 miss rho,
    and the BRT values of both.

Run (from spike/):
    /bin/bash -c 'uv run --no-project \
        --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 python -I r1_psa_example.py \
        --twoway twoway_r1.csv --nde nde_r1.csv --spencer ../data/nde/spencer1996_table8.csv \
        --out psa_example.csv --log psa_example.log'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import logging
import math
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)

Z95 = 1.645
THERP = {"zero": 0.0, "low": 0.05, "moderate": 1 / 7, "high": 0.5}

# The five forensic pools of twoway_r1.csv (dataset, mode).
FORENSIC_MISS = [("fbi", "FE"), ("latent2025", "FE"), ("footwear", "FE_strict"), ("blood", "FalsePrompt_D"),
                 ("blood", "TruePrompt_E")]
SPENCER_MAX_FLAW = 15
SPENCER_COLS = [f"Ins{i}" for i in range(1, 13)]
# Approximate reference values, only for the comparison printed at the top of the log, never used in any calculation.
PREV_QUOTED = {"rho_miss_Q1": 0.08, "rho_miss_med": 0.14, "rho_miss_Q3": 0.19, "rho_rare": 0.01,
               "A2_min": 2.4, "A2_mid": 2.9, "A2_max": 3.4, "cond_median": 0.066, "uncond_median": 0.16,
               "RT_cond": 0.25, "RT_uncond": 0.43}

P_GRID_A = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
EF_GRID = [3.0, 5.0, 10.0]
P_GRID_B = [0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
P_GRID_C = [0.1, 0.03, 0.01, 0.003, 0.001]
RHO_GRID_C = {"0.05": 0.05, "1/7": 1 / 7}
POD_GRID = [0.5, 0.7, 0.8, 0.9, 0.95]
MC_N = 1_000_000


def cv2_from_ef(ef: float) -> float:
    """CV^2 of a lognormal with error factor ef (95th percentile / median).

    Args:
        ef: error factor (>= 1).

    Returns:
        exp(sigma^2) - 1 with sigma = ln(ef) / 1.645.
    """
    s = math.log(ef) / Z95
    return math.expm1(s * s)


def ef_from_cv2(cv2: float) -> float:
    """Error factor of the lognormal with the given CV^2 (1 when cv2 <= 0).

    Args:
        cv2: squared coefficient of variation.

    Returns:
        exp(1.645 sqrt(ln(1 + cv2))).
    """
    if cv2 <= 0:
        return 1.0
    return math.exp(Z95 * math.sqrt(math.log1p(cv2)))


def lognormal_tail_above_one(p: float, ef: float) -> float:
    """P(theta > 1) for a lognormal with mean p and error factor ef.

    Args:
        p: mean.
        ef: error factor.

    Returns:
        Upper-tail probability beyond 1.
    """
    s = math.log(ef) / Z95
    mu = math.log(p) - s * s / 2
    z = (0.0 - mu) / s
    return 0.5 * math.erfc(z / math.sqrt(2))


class Out:
    """Collects long-format rows (table, row, col, value, note)."""

    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []

    def add(self, table: str, row: str, col: str, value: float, note: str = "") -> None:
        """Append one cell."""
        self.rows.append({"table": table, "row": row, "col": col, "value": value, "note": note})

    def write(self, path: Path) -> None:
        """Write all rows to a CSV file."""
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["table", "row", "col", "value", "note"])
            w.writeheader()
            for r in self.rows:
                v = r["value"]
                w.writerow({**r, "value": f"{v:.6g}" if isinstance(v, float) else v})


def table_a1(out: Out) -> None:
    """Rho implied by fully correlated sampling of a lognormal (mean p, error factor EF)."""
    L = LOG.info
    L("")
    L("==== Table A1: rho(p, EF) = CV^2 p / (1 - p) when both persons share one lognormal draw")
    L("%-6s %-8s" + " %14s" * len(P_GRID_A), "EF", "CV^2", *[f"p={p:g}" for p in P_GRID_A])
    for ef in EF_GRID:
        cv2 = cv2_from_ef(ef)
        cells = []
        for p in P_GRID_A:
            rho = cv2 * p / (1 - p)
            tail = lognormal_tail_above_one(p, ef)
            flag = rho > 1
            note = f"P(theta>1)={tail:.2e}" + ("; rho>1: lognormal not a valid probability model" if flag else "")
            out.add("A1", f"EF={ef:g}", f"p={p:g}", rho, note)
            cells.append(f"{rho:.4f}{'*' if flag else ' '}")
        L("%-6g %-8.3f" + " %14s" * len(P_GRID_A), ef, cv2, *cells)
    L("  * rho > 1 (impossible for a probability; lognormal invalid at this p). CV^2 by EF: "
      + ", ".join(f"EF {ef:g}: {cv2_from_ef(ef):.3f}" for ef in EF_GRID))


def table_a2(out: Out) -> None:
    """CV^2 and equivalent EF implied by THERP levels at each p."""
    L = LOG.info
    L("")
    L("==== Table A2: THERP levels as instance-to-instance spread: CV^2 = rho (1-p)/p, EF_eq")
    L("%-9s %-7s" + " %20s" * len(P_GRID_A), "level", "rho", *[f"p={p:g}" for p in P_GRID_A])
    for lvl in ("low", "moderate", "high"):
        rho = THERP[lvl]
        cells = []
        for p in P_GRID_A:
            cv2 = rho * (1 - p) / p
            ef = ef_from_cv2(cv2)
            out.add("A2", lvl, f"p={p:g}|CV2", cv2)
            out.add("A2", lvl, f"p={p:g}|EF", ef)
            cells.append(f"{cv2:9.3f} / {ef:7.2f}")
        L("%-9s %-7.4f" + " %20s" * len(P_GRID_A), lvl, rho, *cells)
    L("  cells: CV^2 / equivalent EF")


def read_twoway(path: Path) -> list[dict[str, str]]:
    """Forensic PRES cells, excluding the drop-examiner variants."""
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return [r for r in rows if r["denom"] == "PRES" and "drop" not in r["mode"].lower()]


def read_nde(path: Path) -> dict[tuple[str, str], dict[str, tuple[float, float, float]]]:
    """NDE rows of analyses 'miss' and 'false_call': {(analysis, dataset): {stat: (est, lo, hi)}}."""
    res: dict[tuple[str, str], dict[str, tuple[float, float, float]]] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["analysis"] not in ("miss", "false_call") or r["stat"] not in ("p", "c2", "A2", "rho"):
                continue
            key = (r["analysis"], r["dataset"])
            res.setdefault(key, {})[r["stat"]] = (float(r["est"]), float(r["lo"]), float(r["hi"]))
    return res


@dataclass(frozen=True)
class Inputs:
    """Dependence values used in Tables B and D, computed from the result files."""

    rho_miss_q: dict[str, float]
    rho_rare: float
    a2_forensic: dict[str, float]
    rho_pod: dict[str, float]
    detail: dict[str, str]


def spencer_rho(path: Path) -> tuple[float, float, float, int]:
    """Visual-inspection miss rho from Spencer 1996 Table 8, flaws 1-15.

    Per flaw: n = inspectors with a recorded result, m = misses (entries "0").
    p = mean(m/n), c2 = mean(m(m-1)/(n(n-1))) / p, rho = (c2 - p)/(1 - p).

    Args:
        path: spencer1996_table8.csv.

    Returns:
        (p, c2, rho, number of flaws).
    """
    items: list[tuple[int, int]] = []
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["flaw"]) <= SPENCER_MAX_FLAW:
                v = [r[c] for c in SPENCER_COLS if r[c] != ""]
                items.append((len(v), sum(1 for x in v if x == "0")))
    e1 = sum(m / n for n, m in items) / len(items)
    e2 = sum(m * (m - 1) / (n * (n - 1)) for n, m in items) / len(items)
    return e1, e2 / e1, (e2 / e1 - e1) / (1 - e1), len(items)


def derive_inputs(twoway: Path, nde: Path, spencer: Path) -> Inputs:
    """Compute the rho and A2 values of Tables B and D from the result files.

    Args:
        twoway: twoway_r1.csv.
        nde: nde_r1.csv.
        spencer: spencer1996_table8.csv.

    Returns:
        Inputs.

    Raises:
        ValueError: if an expected row is missing or duplicated.
    """
    with open(twoway, encoding="utf-8", newline="") as fh:
        tw = [r for r in csv.DictReader(fh) if r["denom"] == "PRES"]
    fo: list[dict[str, str]] = []
    for ds, mode in FORENSIC_MISS:
        hit = [r for r in tw if r["dataset"] == ds and r["mode"] == mode]
        if len(hit) != 1:
            raise ValueError(f"twoway_r1.csv: expected one PRES row for {ds}/{mode}, found {len(hit)}")
        fo.append(hit[0])
    rho_fo = [float(r["rho"]) for r in fo]
    a2_fo = [float(r["c2"]) / float(r["p"]) for r in fo]
    with open(nde, encoding="utf-8", newline="") as fh:
        nd = list(csv.DictReader(fh))
    miss = {r["dataset"]: float(r["est"]) for r in nd if r["analysis"] == "miss" and r["stat"] == "rho"}
    cond = {r["dataset"]: float(r["est"]) for r in nd if r["analysis"] == "bb_catalogued" and r["stat"] == "rho_cond"}
    rare = [float(r["est"]) for r in nd if r["analysis"] == "summary_false_call" and r["dataset"] == "all"
            and r["stat"] == "median"]
    if len(miss) != 13 or len(rare) != 1 or "BRT" not in cond:
        raise ValueError(f"nde_r1.csv: miss rows {len(miss)} (want 13), false-call median rows {len(rare)}, "
                         f"BRT in rho_cond {'BRT' in cond}")
    sp_p, sp_c2, sp_rho, sp_n = spencer_rho(spencer)
    all19 = np.array(rho_fo + list(miss.values()) + [sp_rho])
    q1, med, q3 = (float(x) for x in np.quantile(all19, [0.25, 0.5, 0.75]))
    a2 = np.array(a2_fo)
    detail = {
        "forensic_rho": ", ".join(f"{d}/{m} {v:.4f}" for (d, m), v in zip(FORENSIC_MISS, rho_fo)),
        "forensic_A2": ", ".join(f"{d}/{m} {v:.4f}" for (d, m), v in zip(FORENSIC_MISS, a2_fo)),
        "nde_miss_rho": ", ".join(f"{k} {v:.4f}" for k, v in miss.items()),
        "nde_rho_cond": ", ".join(f"{k} {v:.4f}" for k, v in cond.items()),
        "spencer": f"flaws 1-{SPENCER_MAX_FLAW} (n={sp_n}): p={sp_p:.4f} c2={sp_c2:.4f} rho={sp_rho:.4f}",
        "n_values": f"{len(all19)} miss-type rho (forensic {len(rho_fo)}, NDE {len(miss)}, visual 1); "
                    f"{len(cond)} size-conditioned rho",
    }
    return Inputs(
        rho_miss_q={"rho_miss_Q1": q1, "rho_miss_med": med, "rho_miss_Q3": q3},
        rho_rare=rare[0],
        a2_forensic={"A2_min": float(a2.min()), "A2_mid": float(np.median(a2)), "A2_max": float(a2.max())},
        rho_pod={"cond_median": float(np.median(list(cond.values()))),
                 "uncond_median": float(np.median(list(miss.values()))),
                 "RT_cond": cond["BRT"], "RT_uncond": miss["BRT"]},
        detail=detail,
    )


def log_inputs(inp: Inputs) -> None:
    """Log the computed inputs beside the approximate reference values."""
    L = LOG.info
    new = {**inp.rho_miss_q, "rho_rare": inp.rho_rare, **inp.a2_forensic, **inp.rho_pod}
    L("")
    L("==== Inputs of Tables B and D: approximate reference value -> computed from result files")
    L("%-15s %10s %12s %10s", "name", "reference", "computed", "difference")
    for k, v in new.items():
        old = PREV_QUOTED[k]
        L("%-15s %10.4g -> %10.4f %+9.1f%%", k, old, v, 100 * (v - old) / old)
    L("  quartiles and medians: numpy default (linear interpolation).")
    for k, v in inp.detail.items():
        L("  %s: %s", k, v)


def table_a3(out: Out, twoway: Path, nde: Path) -> None:
    """Equivalent EF of measured data."""
    L = LOG.info
    L("")
    L("==== Table A3: measured dispersion as an equivalent lognormal EF (A2 = c2/p, CV^2 = A2 - 1)")
    L("%-34s %8s %8s %7s %22s %7s %18s %s", "data set", "p", "c2", "rho", "A2 (95% CI)", "EF", "EF (95% CI)", "note")
    for r in read_twoway(twoway):
        p, c2 = float(r["p"]), float(r["c2"])
        a2 = c2 / p
        cv2 = a2 - 1
        ef = ef_from_cv2(cv2)
        note = "A2<=1: EF set to 1" if a2 <= 1 else ""
        rid = f"forensic|{r['dataset']}|{r['mode']}|{r['E']}"
        for col, v in (("p", p), ("c2", c2), ("A2", a2), ("CV2", cv2), ("EF", ef)):
            out.add("A3", rid, col, v, note)
        L("%-34s %8.4f %8.4f %7.3f %22s %7.2f %18s %s", rid, p, c2, float(r["rho"]), f"{a2:.3f}", ef, "point only",
          note)
    stored_gap = 0.0
    for (an, ds), st in read_nde(nde).items():
        p, c2, a2s = st["p"][0], st["c2"][0], st["A2"]
        a2 = c2 / p
        stored_gap = max(stored_gap, abs(a2 - a2s[0]) / a2s[0])
        ef = ef_from_cv2(a2 - 1)
        ef_lo, ef_hi = ef_from_cv2(a2s[1] - 1), ef_from_cv2(a2s[2] - 1)
        notes = []
        if a2 <= 1:
            notes.append("A2<=1: EF set to 1")
        if a2s[1] <= 1:
            notes.append("A2 lower bound <=1: EF lower bound 1")
        note = "; ".join(notes)
        rid = f"nde|{an}|{ds}"
        for col, v in (("p", p), ("c2", c2), ("A2", a2), ("A2_lo", a2s[1]), ("A2_hi", a2s[2]), ("CV2", a2 - 1),
                       ("EF", ef), ("EF_lo", ef_lo), ("EF_hi", ef_hi)):
            out.add("A3", rid, col, v, note)
        L("%-34s %8.4f %8.4f %7.3f %22s %7.2f %18s %s", rid, p, c2, st["rho"][0],
          f"{a2:.3f} ({a2s[1]:.3f}-{a2s[2]:.3f})", ef, f"{ef_lo:.2f}-{ef_hi:.2f}", note)
    L("  NDE: A2 recomputed as c2/p; max relative gap to stored A2 = %.2e. Intervals: flaw bootstrap of A2 "
      "(r1_nde.py), mapped to EF monotonically.", stored_gap)


def table_b(out: Out, inp: Inputs) -> None:
    """Joint failure of a two-person check under several dependence assumptions."""
    L = LOG.info
    cols: list[tuple[str, str, float]] = [("independent", "rho", 0.0), ("THERP_low", "rho", THERP["low"]),
                                          ("THERP_moderate", "rho", THERP["moderate"]),
                                          ("THERP_high", "rho", THERP["high"])]
    cols += [(k, "rho", v) for k, v in inp.rho_miss_q.items()]
    cols += [("rho_rare", "rho", inp.rho_rare)]
    cols += [(k, "A2", v) for k, v in inp.a2_forensic.items()]
    rho_med, a2_mid = inp.rho_miss_q["rho_miss_med"], inp.a2_forensic["A2_mid"]
    L("")
    L("==== Table B: joint failure J = P(both err) of a two-person check; cell = J  [J/p^2]")
    L("  rho columns: J = p^2 + rho p (1-p). A2 columns ('dispersion constant'): J = p^2 A2, n/a when A2 p > 1.")
    L("%-7s" + " %19s" * len(cols) + " %12s", "p", *[f"{c[0]}={c[2]:.3g}" for c in cols],
      f"J(rho {rho_med:.3g})/J(A2 {a2_mid:.3g})")
    for p in P_GRID_B:
        cells = []
        for name, kind, v in cols:
            if kind == "rho":
                j = p * p + v * p * (1 - p)
                note = ""
            else:
                j = p * p * v
                note = "not applicable: A2 p > 1" if v * p > 1 else ""
            out.add("B", f"p={p:g}", f"{name}|J", j, note)
            out.add("B", f"p={p:g}", f"{name}|J_over_p2", j / (p * p), note)
            cells.append(("n/a" if note else f"{j:.3e} [{j / p / p:6.2f}]"))
        ratio = (p * p + rho_med * p * (1 - p)) / (p * p * a2_mid)
        out.add("B", f"p={p:g}", "ratio_rho_med_over_A2_mid", ratio,
                f"J under rho constant {rho_med:.4f} / J under A2 constant {a2_mid:.4f}")
        L("%-7g" + " %19s" * len(cols) + " %12.2f", p, *cells, ratio)


def table_c(out: Out) -> None:
    """Double counting: correlated lognormal sampling plus a THERP level on top."""
    L = LOG.info
    L("")
    L("==== Table C: double counting. S = sampling only p^2(1+CV^2); D = level only p^2 + rho p(1-p);")
    L("     B = both (1-rho) p^2 (1+CV^2) + rho p; ratios B/S and B/D. Closed form, no truncation at 1.")
    L("%-6s %-5s %-5s %11s %11s %11s %8s %8s", "p", "EF", "rho", "S", "D", "B", "B/S", "B/D")
    for p in P_GRID_C:
        for ef in EF_GRID:
            cv2 = cv2_from_ef(ef)
            for rl, rho in RHO_GRID_C.items():
                s = p * p * (1 + cv2)
                d = p * p + rho * p * (1 - p)
                b = (1 - rho) * p * p * (1 + cv2) + rho * p
                rid = f"p={p:g}|EF={ef:g}|rho={rl}"
                for col, v in (("sampling_only", s), ("level_only", d), ("both", b), ("both_over_sampling", b / s),
                               ("both_over_level", b / d)):
                    out.add("C", rid, col, v)
                L("%-6g %-5g %-5s %11.3e %11.3e %11.3e %8.2f %8.2f", p, ef, rl, s, d, b, b / s, b / d)


def mc_check(out: Out) -> None:
    """Monte Carlo check of Table C at p = 0.01, EF = 5, rho = 1/7 (draws truncated at 1)."""
    L = LOG.info
    p, ef, rho = 0.01, 5.0, 1 / 7
    seed = zlib.crc32("|".join(map(str, ["r1_psa_example", "mc", p, ef, "1/7", MC_N])).encode()) % 2**32
    rng = np.random.default_rng(seed)
    sig = math.log(ef) / Z95
    mu = math.log(p) - sig * sig / 2
    th = rng.lognormal(mean=mu, sigma=sig, size=MC_N)
    trunc = float(np.mean(th > 1))
    th = np.minimum(th, 1.0)
    cv2 = cv2_from_ef(ef)
    closed = {"sampling_only": p * p * (1 + cv2), "both": (1 - rho) * p * p * (1 + cv2) + rho * p,
              "mean_theta": p}
    sims = {"sampling_only": th * th, "both": th * (th + rho * (1 - th)), "mean_theta": th}
    L("")
    L("==== Monte Carlo check (Table C cell p=0.01, EF=5, rho=1/7): n=%d, seed=%d (zlib.crc32)", MC_N, seed)
    L("  truncated draws (theta>1, set to 1): fraction %.2e", trunc)
    out.add("C_MC", "p=0.01|EF=5|rho=1/7", "truncated_fraction", trunc, f"seed={seed}; n={MC_N}")
    for k, arr in sims.items():
        m = float(arr.mean())
        se = float(arr.std(ddof=1) / math.sqrt(MC_N))
        rel = (m - closed[k]) / closed[k]
        L("  %-14s closed %.6e  MC %.6e (SE %.2e)  relative error %+.4f  (%.1f SE)", k, closed[k], m, se, rel,
          (m - closed[k]) / se)
        out.add("C_MC", "p=0.01|EF=5|rho=1/7", f"{k}|closed", closed[k])
        out.add("C_MC", "p=0.01|EF=5|rho=1/7", f"{k}|mc", m, f"SE={se:.3e}")
        out.add("C_MC", "p=0.01|EF=5|rho=1/7", f"{k}|rel_err", rel)


def table_d(out: Out, inp: Inputs) -> None:
    """Two-inspector probability of detection under measured rho."""
    L = LOG.info
    L("")
    L("==== Table D: two independent inspectors, P(at least one detects); cell = POD2  [both-miss / q^2]")
    L("  independent 1 - q^2; dependent 1 - q[q + rho(1-q)], q = 1 - POD.")
    rho_pod = inp.rho_pod
    L("%-6s %16s" + " %22s" * len(rho_pod), "POD", "independent", *[f"{k}={v:.3g}" for k, v in rho_pod.items()])
    for pod in POD_GRID:
        q = 1 - pod
        ind = 1 - q * q
        out.add("D", f"POD={pod:g}", "independent|POD2", ind)
        cells = []
        for k, rho in rho_pod.items():
            both = q * (q + rho * (1 - q))
            out.add("D", f"POD={pod:g}", f"{k}|POD2", 1 - both)
            out.add("D", f"POD={pod:g}", f"{k}|bothmiss_over_indep", both / (q * q))
            cells.append(f"{1 - both:.4f} [{both / q / q:5.2f}]")
        L("%-6g %16.4f" + " %22s" * len(rho_pod), pod, ind, *cells)


def main() -> None:
    """Parse arguments, compute the four tables and the Monte Carlo check, write CSV and log."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--twoway", type=Path, required=True)
    ap.add_argument("--nde", type=Path, required=True)
    ap.add_argument("--spencer", type=Path, required=True, help="spencer1996_table8.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(a.log, mode="w", encoding="utf-8"), logging.StreamHandler()])
    LOG.info("r1_psa_example: twoway=%s nde=%s spencer=%s; numpy %s", a.twoway, a.nde, a.spencer, np.__version__)
    inp = derive_inputs(a.twoway, a.nde, a.spencer)
    log_inputs(inp)
    out = Out()
    table_a1(out)
    table_a2(out)
    table_a3(out, a.twoway, a.nde)
    table_b(out, inp)
    table_c(out)
    mc_check(out)
    table_d(out, inp)
    out.write(a.out)
    LOG.info("")
    LOG.info("wrote %d rows to %s", len(out.rows), a.out)


if __name__ == "__main__":
    main()
