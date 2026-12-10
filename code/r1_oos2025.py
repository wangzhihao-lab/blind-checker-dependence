"""Out-of-sample check on the 2025 latent print black box data (LatentBB22).

Hicklin, Richetelli, Taylor, Buscaglia 2025, Forensic Science International 370:112457, supplementary mmc2.xlsx,
sheet ComparisonResponses (one row per participant x image pair). Item = image pair (PacketId); the workbook has no
latent id, so the cluster unit is the image pair. theta_i is the chance that a random examiner errs on item i;
t_r = k^(r)/n^(r) (falling factorials) are unbiased for theta^r. E_r = item mean of t_r, p = E1, c2 = E2/E1,
kappa = E2/E1^2, c3 = E3/E2. Out-of-sample prediction uses the shape a = 0.425 fixed on the 2011/2021/2022 data:
c2_pred = p(1+a)/(a+p). Also: the paper's ordered-pair repeat share sum k(k-1)/sum k(n-1), a Beta-binomial and a
binomial check for erroneous IDs, and examiner-side concentration. Bootstrap: 1,000 whole-cluster resamples, seeds
zlib.crc32(b"r1|oos2025|" + mode) % 2**32 (examiner-side: b"r1|oos2025|examiner|" + mode).

Logic for falling factorials copied from r1_dependence.py (not imported; that file is left untouched).

Run (from this directory):
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with openpyxl==3.1.5 \
  python -I r1_oos2025.py --data <path to 1-s2.0-S0379073825000957-mmc2.xlsx> --out . --boot 1000
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import time
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

logger = logging.getLogger(__name__)

A_FIXED = 0.425  # shape fixed before this data was opened
MULT_2011 = 2.93  # kappa of 2011 latent false exclusions
CONC_MAP = {"A_EX": "Excl", "B_INC": "Inc", "C_ID": "ID"}


@dataclass(frozen=True)
class Mode:
    """One error definition: truth of the items, error category, categories dropped from the denominator."""

    name: str
    mating: str
    err: str
    drop: frozenset[str]


MODES = (
    Mode("FE_pres", "M", "Excl", frozenset()),
    Mode("FE_comp", "M", "Excl", frozenset({"NV_lat", "NV_ex"})),
    Mode("FI_pres", "N", "ID", frozenset()),
)


def load(path: Path) -> list[tuple[str, str, str, str]]:
    """Read (examiner, pair, mating, category) rows; category in Excl/Inc/ID/NV_lat/NV_ex.

    Args:
        path: mmc2.xlsx (opened read-only, values only).
    Returns:
        One tuple per response.
    Raises:
        ValueError: on an unexpected header or category.
    """
    wb = load_workbook(path, read_only=True, data_only=True)
    rows = wb["ComparisonResponses"].iter_rows(values_only=True)
    head = next(rows)
    col = {h: j for j, h in enumerate(head)}
    need = ("AnonId", "PacketId", "Mating", "LPIP-01_LATVAL", "LPIP-03_EXEMVAL", "LPIP-04_CONC")
    if any(h not in col for h in need):
        raise ValueError(f"unexpected header {head}")
    out = []
    for r in rows:
        conc, lat, exv = r[col["LPIP-04_CONC"]], r[col["LPIP-01_LATVAL"]], r[col["LPIP-03_EXEMVAL"]]
        if conc is not None:
            cat = CONC_MAP[conc]
        elif lat == "C_NOVAL":
            cat = "NV_lat"
        elif exv == "C_NOVAL":
            cat = "NV_ex"
        else:
            raise ValueError(f"no conclusion and no NoValue: {r[:6]}")
        out.append((str(r[col["AnonId"]]), str(r[col["PacketId"]]), str(r[col["Mating"]]), cat))
    wb.close()
    return out


def falling(k: np.ndarray, r: int) -> np.ndarray:
    """Falling factorial k(k-1)...(k-r+1) as float."""
    out = np.ones_like(k, dtype=float)
    for j in range(r):
        out *= k - j
    return out


def items(data: list[tuple[str, str, str, str]], m: Mode) -> tuple[np.ndarray, np.ndarray]:
    """Per-pair n and k for one mode (pairs of the mode's truth with n >= 3 after dropping)."""
    by: dict[str, list[str]] = defaultdict(list)
    for _, pid, mat, cat in data:
        if mat == m.mating and cat not in m.drop:
            by[pid].append(cat)
    nk = [(len(v), sum(c == m.err for c in v)) for _, v in sorted(by.items()) if len(v) >= 3]
    a = np.array(nk, dtype=float)
    return a[:, 0], a[:, 1]


def stats(n: np.ndarray, k: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
    """Weighted item statistics; w has shape (I,) or (B, I)."""
    sw = w.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        e1 = (w @ (k / n)) / sw
        e2 = (w @ (falling(k, 2) / falling(n, 2))) / sw
        e3 = (w @ (falling(k, 3) / falling(n, 3))) / sw
        c2 = e2 / e1
        out = {"E1": e1, "E2": e2, "E3": e3, "c2": c2, "kappa": e2 / e1**2, "c3": e3 / e2,
               "pooled": (w @ k) / (w @ n), "pair_repeat": (w @ (k * (k - 1))) / (w @ (k * (n - 1))),
               "a_hat": e1 * (1 - c2) / (c2 - e1)}
        for name, f in rules().items():
            out[f"pred_{name}"] = f(e1)
            out[f"diff_{name}"] = c2 - f(e1)
    return out


def rules() -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Prediction rules for c2 as functions of p."""
    a = A_FIXED
    return {"beta_a0425": lambda p: p * (1 + a) / (a + p), "ZD": lambda p: p, "THERP_LD": lambda p: (1 + 19 * p) / 20,
            "THERP_MD": lambda p: (1 + 6 * p) / 7, "x2011": lambda p: MULT_2011 * p}


def boot_weights(n_clusters: int, boot: int, seed: int) -> np.ndarray:
    """(boot, n_clusters) multiplicities from whole-cluster resampling with replacement."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(boot, n_clusters))
    return np.stack([np.bincount(r, minlength=n_clusters) for r in idx]).astype(float)


def ci(x: np.ndarray) -> tuple[float, float, int]:
    """95% percentile interval ignoring non-finite draws, and the count of non-finite draws."""
    ok = np.isfinite(x)
    if not ok.any():
        return float("nan"), float("nan"), int((~ok).sum())
    lo, hi = np.percentile(x[ok], [2.5, 97.5])
    return float(lo), float(hi), int((~ok).sum())


def lbeta(x: float, y: float) -> float:
    """log Beta function."""
    return math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)


def bb_le1(n: int, a: float, b: float) -> float:
    """P(K <= 1) for K ~ BetaBinomial(n, a, b)."""
    p0 = math.exp(lbeta(a, n + b) - lbeta(a, b))
    p1 = n * math.exp(lbeta(1 + a, n - 1 + b) - lbeta(a, b))
    return p0 + p1


def examiner_side(data: list[tuple[str, str, str, str]], m: Mode, p_item: float,
                  boot: int) -> dict[str, tuple[float, float, float]]:
    """Examiner-side analogue of c2 over examiners with m_j >= 2 responses on the mode's pairs.

    Args:
        data: response rows.
        m: error mode (same denominator rule as the item analysis).
        p_item: the item-level p (E1) of the mode, held fixed in the ratio ex_c2 / p.
        boot: examiner bootstrap draws.
    Returns:
        metric -> (value, 95% low, 95% high); counts carry nan bounds.
    """
    em: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for ex, _, mat, cat in data:
        if mat == m.mating and cat not in m.drop:
            em[ex][0] += 1
            em[ex][1] += int(cat == m.err)
    a = np.array([v for v in em.values() if v[0] >= 2], dtype=float)
    mm, ee = a[:, 0], a[:, 1]
    seed = zlib.crc32(b"r1|oos2025|examiner|" + m.name.encode()) % 2**32
    w = np.vstack([np.ones(len(mm)), boot_weights(len(mm), boot, seed)])
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = (w @ (ee / mm)) / w.sum(axis=1)
        r2 = (w @ (ee * (ee - 1) / (mm * (mm - 1)))) / w.sum(axis=1)
        c_ex = r2 / r1
    nan = float("nan")
    return {"n_examiners": (float(len(mm)), nan, nan), "n_examiners_with_err": (float((ee > 0).sum()), nan, nan),
            "ex_mean_rate": (float(r1[0]), *ci(r1[1:])[:2]), "ex_c2": (float(c_ex[0]), *ci(c_ex[1:])[:2]),
            "ex_c2_over_p": (float(c_ex[0] / p_item), *(x / p_item for x in ci(c_ex[1:])[:2])),
            "ex_c2_over_exmean": (float(c_ex[0] / r1[0]), *ci((c_ex / r1)[1:])[:2])}


def fi_model_checks(n: np.ndarray, p: float) -> dict[str, float]:
    """Expected repeated ordered pairs and P(no pair has >= 2 errors) under Beta(a=0.425) and zero correlation."""
    a = A_FIXED
    b = a * (1 - p) / p
    nn = n.astype(int)
    e_theta2_beta = p * p * (1 + a) / (a + p)
    p_beta = math.exp(sum(math.log(bb_le1(int(x), a, b)) for x in nn))
    p_zd = math.exp(sum(math.log((1 - p) ** x + x * p * (1 - p) ** (x - 1)) for x in nn))
    return {"exp_repeat_pairs_beta": float(np.sum(n * (n - 1)) * e_theta2_beta),
            "P_no_double_beta": p_beta, "beta_b": b,
            "exp_repeat_pairs_ZD": float(np.sum(n * (n - 1)) * p * p), "P_no_double_ZD": p_zd}


def reconcile(data: list[tuple[str, str, str, str]], rows: list[list[object]]) -> None:
    """Log counts to compare with the paper's summary numbers and add them to the output rows."""
    ex = {r[0] for r in data}
    mat = {r[1]: r[2] for r in data}
    n_by_pair = Counter(r[1] for r in data)
    resp = Counter(r[2] for r in data)
    cats = Counter((r[2], r[3]) for r in data)
    rec = {"examiners": len(ex), "pairs_M": sum(v == "M" for v in mat.values()),
           "pairs_N": sum(v == "N" for v in mat.values()), "responses": len(data),
           "responses_M": resp["M"], "responses_N": resp["N"]}
    rec.update({f"count_{m}_{c}": v for (m, c), v in sorted(cats.items())})
    for m in ("M", "N"):
        ns = [v for p, v in n_by_pair.items() if mat[p] == m]
        rec[f"n_per_pair_{m}_min"], rec[f"n_per_pair_{m}_max"] = min(ns), max(ns)
        rec[f"n_per_pair_{m}_mean"] = round(float(np.mean(ns)), 2)
        rec[f"ordered_pairs_{m}"] = sum(x * (x - 1) for x in ns)
    rec["ordered_pairs_all"] = rec["ordered_pairs_M"] + rec["ordered_pairs_N"]
    rec["FNR_PRES"] = cats[("M", "Excl")] / resp["M"]
    rec["FNR_COMP"] = cats[("M", "Excl")] / (resp["M"] - cats[("M", "NV_lat")] - cats[("M", "NV_ex")])
    rec["FPR_PRES"] = cats[("N", "ID")] / resp["N"]
    per_ex = Counter(r[0] for r in data)
    rec["responses_per_examiner_min"], rec["responses_per_examiner_max"] = min(per_ex.values()), max(per_ex.values())
    for k, v in rec.items():
        logger.info("recon %s = %s", k, v)
        rows.append(["recon", "", k, v, "", "", ""])


def fi_detail(data: list[tuple[str, str, str, str]], m: Mode, rows: list[list[object]]) -> None:
    """Distribution of erroneous IDs over pairs and over examiners (counts only, no ids)."""
    by_pair = Counter(r[1] for r in data if r[2] == m.mating and r[3] == m.err)
    by_ex = Counter(r[0] for r in data if r[2] == m.mating and r[3] == m.err)
    d_pair = sorted(Counter(by_pair.values()).items())
    d_ex = sorted(Counter(by_ex.values()).items())
    top = max(by_ex.values()) if by_ex else 0
    logger.info("%s: %d errors on %d pairs; errors-per-pair distribution %s", m.name, sum(by_pair.values()),
                len(by_pair), d_pair)
    logger.info("%s: %d examiners; errors-per-examiner distribution %s; top examiner %d (%.1f%%)", m.name,
                len(by_ex), d_ex, top, 100 * top / max(1, sum(by_ex.values())))
    rows.append(["detail", m.name, "pairs_with_error", len(by_pair), "", "", ""])
    rows.append(["detail", m.name, "errors_per_pair_dist", str(d_pair), "", "", "{errors: number of pairs}"])
    rows.append(["detail", m.name, "examiners_with_error", len(by_ex), "", "", ""])
    rows.append(["detail", m.name, "errors_per_examiner_dist", str(d_ex), "", "", "{errors: number of examiners}"])
    rows.append(["detail", m.name, "top_examiner_errors", top, "", "", ""])


def main() -> None:
    """Run reconciliation, item statistics with bootstrap, predictions, FI checks and examiner-side ratios."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "oos2025.log", mode="w"), logging.StreamHandler()])
    t0 = time.time()
    logger.info("data %s; boot %d; a fixed %.3f; numpy %s", args.data.name, args.boot, A_FIXED, np.__version__)
    data = load(args.data)
    rows: list[list[object]] = []
    reconcile(data, rows)
    keys = ["E1", "pooled", "E2", "E3", "c2", "kappa", "c3", "pair_repeat", "a_hat"]
    keys += [f"{x}_{r}" for r in rules() for x in ("pred", "diff")]
    for m in MODES:
        n, k = items(data, m)
        pt = {x: float(v) for x, v in stats(n, k, np.ones(len(n))).items()}
        seed = zlib.crc32(b"r1|oos2025|" + m.name.encode()) % 2**32
        bs = stats(n, k, boot_weights(len(n), args.boot, seed))
        logger.info("== %s: items %d, responses %d, errors %d, seed %d", m.name, len(n), int(n.sum()), int(k.sum()), seed)
        for x, v in (("items", len(n)), ("responses", int(n.sum())), ("errors", int(k.sum())),
                     ("ordered_pairs_after_error", int((k * (n - 1)).sum())),
                     ("repeated_ordered_pairs", int((k * (k - 1)).sum()))):
            rows.append(["item", m.name, x, v, "", "", ""])
            logger.info("%s %s = %s", m.name, x, v)
        for x in keys:
            lo, hi, bad = ci(bs[x])
            note = f"non-finite draws {bad}" if bad else ""
            if x.startswith("pred_"):
                note = (note + "; " if note else "") + f"in c2 CI: {ci(bs['c2'])[0] <= pt[x] <= ci(bs['c2'])[1]}"
            if x.startswith("diff_"):
                note = (note + "; " if note else "") + f"CI contains 0: {lo <= 0 <= hi}"
            rows.append(["item", m.name, x, pt[x], lo, hi, note])
            logger.info("%s %-16s %.6g  [%.6g, %.6g] %s", m.name, x, pt[x], lo, hi, note)
        for x, (v, lo, hi) in examiner_side(data, m, pt["E1"], args.boot).items():
            rows.append(["examiner", m.name, x, v, lo, hi, ""])
            logger.info("%s examiner %-18s %.6g  [%.6g, %.6g]", m.name, x, v, lo, hi)
        if m.err == "ID":
            fi_detail(data, m, rows)
            for x, v in fi_model_checks(n, pt["E1"]).items():
                rows.append(["fi_model", m.name, x, v, "", "", "p = E1 of this mode"])
                logger.info("%s model %-22s %.6g", m.name, x, v)
    with open(args.out / "oos2025_results.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["section", "mode", "metric", "value", "ci_lo", "ci_hi", "note"])
        wr.writerows(rows)
    logger.info("done in %.1f s", time.time() - t0)


if __name__ == "__main__":
    main()
