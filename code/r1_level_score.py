"""Score each THERP dependence level against the measured repeat probability, pool by pool.

For each of the 29 item pools of Figure 3 (codes and error types from ``numbers_map.SUMMARY_LABEL``),
p = ``Pools.p(code)`` and rho = ``Pools.rho(code)`` are read from the stored result files, and the
measured probability that a second blind person repeats an error is c2 = p + rho (1 - p). For each
THERP level L (zero 0, low 0.05, moderate 1/7, high 0.5, complete 1) the level's value is
c2_L = p + rho_L (1 - p) and ratio = c2_L / c2 (below 1: the level underestimates; above 1: it
overestimates). ``inside`` says whether rho_L lies in the pool's interval [lo, hi] of
``pools_summary.csv`` (ends included); ``interval_kind`` is copied from that file (twoway; uncal for the
visual pool).

Outputs:
  * ``level_score.csv``: one row per pool and level (code, pool, error_type, p, rho, c2, level,
    rho_level, c2_level, ratio, inside, interval_kind).
  * ``level_score.log``: the per-pool table, then for each error type and level: min and max ratio,
    pools within 1.25x and 1.5x, pools whose interval contains the level (all, and only twoway or
    calib intervals), pools whose interval lies wholly above and wholly below the level; the same for
    the miss pools with p < 0.2 and for the manual-inspection false-call pools (``numbers_map.FC_MANUAL``).
    For the miss pools the script stops unless the reference values are reproduced: the ratios
    (moderate 0.76-1.28, zero minimum 0.29, high maximum 3.70) and the counts of
    intervals containing each level (9, 12, 14, 2 for zero to high).

Run (from ``spike/``):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 python -I r1_level_score.py --root .. --out level_score.csv --log level_score.log'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import logging
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numbers_map as nm

LOG = logging.getLogger(__name__)

LEVELS: tuple[tuple[str, float], ...] = (("zero", 0.0), ("low", 0.05), ("mod", 1.0 / 7.0), ("high", 0.5),
                                         ("complete", 1.0))
WITHIN = (1.25, 1.5)
LOWP = 0.2
CALIBRATED_KINDS = ("twoway", "calib")
FIELDS = ["code", "pool", "error_type", "p", "rho", "c2", "level", "rho_level", "c2_level", "ratio", "inside",
          "interval_kind"]


@dataclass(frozen=True)
class Score:
    """One pool scored at one level."""

    code: str
    pool: str
    etype: str
    p: float
    rho: float
    c2: float
    level: str
    rho_level: float
    c2_level: float
    ratio: float
    lo: float
    hi: float
    kind: str

    @property
    def inside(self) -> bool:
        """The level's coefficient lies in the pool's interval (ends included)."""
        return self.lo <= self.rho_level <= self.hi


def summary_row(src: nm.Sources, code: str) -> dict[str, str]:
    """Return the pool's row of pools_summary.csv, under its label or an alias of it.

    Raises:
        LookupError: if no single row matches.
    """
    label, etype = nm.SUMMARY_LABEL[code]
    names = [label] + [old for old, new in nm.pool_name_aliases(src).items() if new == label]
    for name in names:
        hits = src.select(nm.SUMMARY, {"pool": name, "error_type": etype})
        if len(hits) == 1:
            return hits[0]
    raise LookupError(f"{nm.SUMMARY}: no single row for {names} ({etype})")


def score_pools(root: Path) -> list[Score]:
    """Score every pool at every level.

    Args:
        root: Project root.

    Returns:
        One Score per pool and level, in SUMMARY_LABEL order.
    """
    src = nm.Sources(root)
    pools = nm.Pools(src)
    out: list[Score] = []
    for code, (label, etype) in nm.SUMMARY_LABEL.items():
        p, rho = pools.p(code), pools.rho(code)
        c2 = p + rho * (1.0 - p)
        row = summary_row(src, code)
        lo, hi = float(row["lo"]), float(row["hi"])
        for level, r in LEVELS:
            c2l = p + r * (1.0 - p)
            out.append(Score(code, label, etype, p, rho, c2, level, r, c2l, c2l / c2, lo, hi, row["interval_kind"]))
    return out


def within(ratio: float, factor: float) -> bool:
    """True if ratio lies in [1/factor, factor]."""
    return 1.0 / factor <= ratio <= factor


def group_lines(name: str, scores: list[Score]) -> tuple[list[str], dict[str, dict[str, float]]]:
    """Summary lines and numbers per level for one group of pools."""
    lines = [f"-- {name} (n = {len({s.code for s in scores})})"]
    res: dict[str, dict[str, float]] = {}
    for level, _ in LEVELS:
        ss = [s for s in scores if s.level == level]
        rs = [s.ratio for s in ss]
        d = {
            "min": min(rs), "max": max(rs),
            "w125": sum(within(r, WITHIN[0]) for r in rs), "w15": sum(within(r, WITHIN[1]) for r in rs),
            "inside": sum(s.inside for s in ss),
            "inside_cal": sum(s.inside for s in ss if s.kind in CALIBRATED_KINDS),
            "n_cal": sum(s.kind in CALIBRATED_KINDS for s in ss),
            "above": sum(s.lo > s.rho_level for s in ss), "below": sum(s.hi < s.rho_level for s in ss),
            "maxfactor": max(max(r, 1.0 / r) for r in rs),
        }
        res[level] = d
        lines.append(f"   {level:<8} ratio {d['min']:.2f}-{d['max']:.2f} (largest factor {d['maxfactor']:.2f}) | "
                     f"within x1.25: {d['w125']}, x1.5: {d['w15']} | interval contains level: {d['inside']} "
                     f"(twoway/calib: {d['inside_cal']} of {d['n_cal']}) | interval wholly above: {d['above']}, "
                     f"wholly below: {d['below']}")
    return lines, res


def check_spike(res: dict[str, dict[str, float]]) -> None:
    """Stop unless the miss pools reproduce the reference values (ratios and counts).

    Raises:
        SystemExit: on any difference.
    """
    want = {("mod", "min"): 0.76, ("mod", "max"): 1.28, ("zero", "min"): 0.29, ("high", "max"): 3.70}
    bad = [f"{k}: {res[k[0]][k[1]]:.4f} vs {v}" for k, v in want.items() if round(res[k[0]][k[1]], 2) != v]
    counts = {"zero": 9, "low": 12, "mod": 14, "high": 2}
    bad += [f"{lv} inside {res[lv]['inside']} vs {n}" for lv, n in counts.items() if res[lv]["inside"] != n]
    if bad:
        raise SystemExit("reference check failed: " + "; ".join(bad))


def main() -> None:
    """Score the pools, write the csv and the log."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True, help="project root")
    ap.add_argument("--out", type=Path, required=True, help="output csv")
    ap.add_argument("--log", type=Path, required=True, help="output log")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.log, mode="w", encoding="utf-8"), logging.StreamHandler()])
    scores = score_pools(args.root.resolve())
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for s in scores:
            w.writerow([s.code, s.pool, s.etype, f"{s.p:.6f}", f"{s.rho:.6f}", f"{s.c2:.6f}", s.level,
                        f"{s.rho_level:.6f}", f"{s.c2_level:.6f}", f"{s.ratio:.6f}", int(s.inside), s.kind])
    LOG.info("ratio = (p + rho_L (1 - p)) / (p + rho (1 - p)); inside: rho_L in [lo, hi] of pools_summary.csv")
    for etype in ("miss", "false_alarm"):
        ss = [s for s in scores if s.etype == etype]
        LOG.info("\n=== %s pools ===", etype)
        LOG.info("%-9s %6s %6s %6s %6s %6s %-6s | %s", "code", "p", "rho", "c2", "lo", "hi", "kind",
                 "  ".join(f"{lv:>8}" for lv, _ in LEVELS))
        for code in dict.fromkeys(s.code for s in ss):
            row = [s for s in ss if s.code == code]
            r0 = row[0]
            LOG.info("%-9s %6.3f %6.3f %6.3f %6.3f %6.3f %-6s | %s", code, r0.p, r0.rho, r0.c2, r0.lo, r0.hi, r0.kind,
                     "  ".join(f"{s.ratio:7.2f}{'*' if s.inside else ' '}" for s in row))
        LOG.info("(* = interval contains the level)")
    LOG.info("\n=== Summary ===")
    groups = [
        ("miss pools", [s for s in scores if s.etype == "miss"]),
        ("miss pools with p < 0.2", [s for s in scores if s.etype == "miss" and s.p < LOWP]),
        ("false-alarm pools", [s for s in scores if s.etype == "false_alarm"]),
        ("false-alarm pools, manual inspection (FC_MANUAL)", [s for s in scores if s.code in nm.FC_MANUAL]),
        ("false-alarm pools with p < 0.2", [s for s in scores if s.etype == "false_alarm" and s.p < LOWP]),
    ]
    results = {}
    for name, ss in groups:
        lines, res = group_lines(name, ss)
        results[name] = res
        for line in lines:
            LOG.info(line)
    lowp = sorted({s.code for s in groups[1][1]})
    LOG.info("miss pools with p < 0.2: %s", ", ".join(lowp))
    check_spike(results["miss pools"])
    LOG.info("reference check (miss pools; ratios and inside counts): OK")


if __name__ == "__main__":
    main()
