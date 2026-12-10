"""SACADA public release (NRC, data to March 2019): context-level lower bound on the item-side coefficient.

Data: five Excel files, one per macrocognitive function (detecting alarms, reading indications, diagnosing,
deciding, implementing actions). Each row is a context, a combination of performance influencing factors; the last
two columns are UNSAT# (unsatisfactory crew performances) and Opportunity# (trials). Row 0 is the header and row 1
the code legend. The quantification unit of SACADA is the training objective element (TOE), and the release gives no
TOE or crew identifiers.

Estimator (per function and for all five together): with K_c unsatisfactory ratings among N_c trials of context c,
  p   = sum K / sum N                                   (trial-weighted error rate)
  E2  = sum_c N_c K_c (K_c - 1) / (N_c (N_c - 1)) / sum_c N_c,   c2 = E2 / p,   rho = (c2 - p) / (1 - p).
If every TOE lies within one context and crews perform a TOE independently given its difficulty theta_t, then for a
context with TOE trial counts m_t, N_c E[K_c (K_c - 1)/(N_c (N_c - 1))] = (N_c^2 thetabar_c^2 - S_c)/(N_c - 1) <= S_c
= sum_t m_t theta_t^2 (Cauchy-Schwarz), so E2 is at most the TOE-level second moment and rho is a lower bound on
the TOE-level item-side coefficient (equality when all TOEs of a context are equally difficult). A variant weights
the contexts equally. Intervals: 95% percentile over --boot resamples of the context rows (within each function;
the combined set resamples within each function), which do not allow for the sampling of crews; resamples without
any unsatisfactory rating (p = 0) have no c2 and are dropped, their number is in the note.
Level ratios: c_L / c2 with c_L = p + rho_L (1 - p); because c2 is a lower bound these ratios are upper bounds.

Self-checks (stop on BAD): every row has N >= 2 and 0 <= K <= N; the legend row is text; totals per file are printed;
the trial-weighted estimator equals a direct pair count on synthetic rows; bootstrap replicate 0 (no resampling)
reproduces the point estimates.

Outputs (--out): sacada_r1.csv (set, stat, est, lo, hi, note), sacada.log (last line DONE). No identifiers exist.

Run (from spike/):
/bin/bash -c \
  'uv run --no-project \
  --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with xlrd==2.0.1 python -I r1_sacada.py \
  --dir ../data/external/sacada --out . --boot 4000'
"""
from __future__ import annotations

import argparse
import csv
import logging
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xlrd

logger = logging.getLogger(__name__)

FILES: tuple[tuple[str, str], ...] = (
    ("alarms", "sacada-alarmspsfs-201904.xls"),
    ("indications", "sacada-indicatorpsfs-201904.xls"),
    ("diagnosing", "sacada-understandingpsfs-201904.xls"),
    ("deciding", "sacada-decidingpsfs-201904.xls"),
    ("actions", "sacada-actionpsfs-201904.xls"),
)
LEVELS: tuple[tuple[str, float], ...] = (("zero", 0.0), ("low", 0.05), ("mod", 1.0 / 7.0), ("high", 0.5))


@dataclass(frozen=True)
class Rows:
    """Unsatisfactory counts and trials of the context rows of one function."""

    name: str
    k: np.ndarray
    n: np.ndarray


def load(path: Path, name: str) -> Rows:
    """Read UNSAT# and Opportunity# of every context row.

    Raises:
        ValueError: if the columns are missing, the legend row is not text, or a count is out of range.
    """
    sh = xlrd.open_workbook(str(path)).sheet_by_index(0)
    hdr = [str(sh.cell_value(0, c)).strip() for c in range(sh.ncols)]
    if "UNSAT#" not in hdr or "Opportunity#" not in hdr:
        raise ValueError(f"{path.name}: columns UNSAT# / Opportunity# not found")
    ku, kn = hdr.index("UNSAT#"), hdr.index("Opportunity#")
    if not isinstance(sh.cell_value(1, 0), str) or ":" not in sh.cell_value(1, 0):
        raise ValueError(f"{path.name}: row 1 is not the code legend")
    k = np.array([float(sh.cell_value(r, ku)) for r in range(2, sh.nrows)])
    n = np.array([float(sh.cell_value(r, kn)) for r in range(2, sh.nrows)])
    if np.any(n < 2) or np.any(k < 0) or np.any(k > n) or np.any(k != np.round(k)) or np.any(n != np.round(n)):
        raise ValueError(f"{path.name}: count out of range")
    return Rows(name, k, n)


def estimate(k: np.ndarray, n: np.ndarray, w: np.ndarray | None = None) -> dict[str, float]:
    """p, c2 and rho; w are row weights for the second moment (default: trials)."""
    t2 = k * (k - 1) / (n * (n - 1))
    if w is None:
        p = k.sum() / n.sum()
        e2 = (n * t2).sum() / n.sum()
    else:
        p = (w * k / n).sum() / w.sum()
        e2 = (w * t2).sum() / w.sum()
    c2 = e2 / p
    return {"p": p, "c2": c2, "rho": (c2 - p) / (1 - p)}


def boot(rows: list[Rows], B: int, seed: int, equal: bool) -> dict[str, np.ndarray]:
    """Replicates of p, c2, rho for the rows of one or several functions (resampling within each function)."""
    rng = np.random.default_rng(seed)
    out = {s: np.empty(B) for s in ("p", "c2", "rho")}
    for b in range(B):
        ks, ns = [], []
        for r in rows:
            ix = rng.integers(0, r.n.size, r.n.size) if b else np.arange(r.n.size)
            ks.append(r.k[ix])
            ns.append(r.n[ix])
        k, n = np.concatenate(ks), np.concatenate(ns)
        e = estimate(k, n, np.ones_like(n) if equal else None)
        for s in out:
            out[s][b] = e[s]
    return out


def selftest() -> list[str]:
    """Trial-weighted E2 against a direct count of same-context ordered pairs on synthetic rows."""
    k = np.array([0, 2, 5, 1]); n = np.array([13, 12, 26, 14])
    pairs_same = sum(int(kk) * (int(kk) - 1) for kk in k)
    direct = sum(nn * (kk * (kk - 1)) / (nn * (nn - 1)) for kk, nn in zip(k, n)) / n.sum()
    mine = estimate(k.astype(float), n.astype(float))["c2"] * (k.sum() / n.sum())
    ok = abs(mine - direct) < 1e-15 and pairs_same == 2 + 20
    return [f"{'OK ' if ok else 'BAD'} synthetic E2: mine {mine:.12g} direct {direct:.12g}"]


def main() -> None:
    """Estimate per function and in total, write sacada_r1.csv and sacada.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "sacada.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    rows = [load(args.dir / f, name) for name, f in FILES]
    checks = selftest()
    out: list[dict[str, object]] = []
    sets = [(r.name, [r]) for r in rows] + [("all", rows)]
    logger.info("%-12s %5s %6s %4s %7s | %-28s | %-28s | %s", "set", "rows", "N", "K", "p%", "c2% (95%)", "rho (95%)",
                "rho, rows equally weighted (95%)")
    for name, rs in sets:
        k = np.concatenate([r.k for r in rs]); n = np.concatenate([r.n for r in rs])
        seed = zlib.crc32(f"r1_sacada|{name}".encode()) % 2**32
        res = {}
        for tag, equal in (("trial", False), ("equal", True)):
            with np.errstate(divide="ignore", invalid="ignore"):
                bs = boot(rs, args.boot, seed, equal)
            pt = estimate(k, n, np.ones_like(n) if equal else None)
            for s in ("p", "c2", "rho"):
                checks.append(f"{'OK ' if abs(bs[s][0] - pt[s]) < 1e-12 else 'BAD'} {name} {tag} replicate 0 = point {s}")
                rep = bs[s][1:]
                fin = rep[np.isfinite(rep)]  # a resample without any unsatisfactory rating has p = 0 and no c2
                lo, hi = np.percentile(fin, [2.5, 97.5])
                out.append({"set": name, "weights": tag, "stat": s, "est": pt[s], "lo": float(lo), "hi": float(hi),
                            "note": f"rows {n.size}; N {int(n.sum())}; K {int(k.sum())}; boot {args.boot}; seed {seed}; "
                                    f"non-finite replicates {rep.size - fin.size} (dropped)"})
                res[(tag, s)] = (pt[s], float(lo), float(hi))
        p, c2 = res[("trial", "p")][0], res[("trial", "c2")][0]
        for lv, r in LEVELS:
            out.append({"set": name, "weights": "trial", "stat": f"ratio_{lv}_upper", "est": (p + r * (1 - p)) / c2,
                        "lo": float("nan"), "hi": float("nan"), "note": "c_L / c2; an upper bound because c2 is a lower bound"})
        n_round = int(((n >= 12) & (n <= 16)).sum())
        out.append({"set": name, "weights": "-", "stat": "rows_n12to16", "est": float(n_round), "lo": float("nan"),
                    "hi": float("nan"), "note": f"of {n.size} rows"})
        out.append({"set": name, "weights": "-", "stat": "n_rows", "est": float(n.size), "lo": float("nan"),
                    "hi": float("nan"), "note": ""})
        out.append({"set": name, "weights": "-", "stat": "N", "est": float(n.sum()), "lo": float("nan"),
                    "hi": float("nan"), "note": ""})
        out.append({"set": name, "weights": "-", "stat": "K", "est": float(k.sum()), "lo": float("nan"),
                    "hi": float("nan"), "note": ""})
        t = res[("trial", "c2")]; rr = res[("trial", "rho")]; re_ = res[("equal", "rho")]
        logger.info("%-12s %5d %6d %4d %7.3f | %6.2f (%5.2f, %6.2f)       | %6.4f (%6.4f, %6.4f)     | %6.4f (%6.4f, %6.4f)",
                    name, n.size, int(n.sum()), int(k.sum()), 100 * p, 100 * t[0], 100 * t[1], 100 * t[2],
                    rr[0], rr[1], rr[2], re_[0], re_[1], re_[2])
    with open(args.out / "sacada_r1.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["set", "weights", "stat", "est", "lo", "hi", "note"])
        wr.writeheader()
        for r in out:
            wr.writerow({**r, **{c: f"{r[c]:.10g}" for c in ("est", "lo", "hi")}})
    n_bad = sum(c.startswith("BAD") for c in checks)
    logger.info("== self-checks (%d, %d BAD)", len(checks), n_bad)
    for c in checks:
        if c.startswith("BAD"):
            logger.info("  %s", c)
    if n_bad:
        raise SystemExit(f"{n_bad} checks failed")
    logger.info("DONE")


if __name__ == "__main__":
    main()
