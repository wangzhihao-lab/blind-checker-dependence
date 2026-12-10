"""Summary of the item-side rho over the 29 object pools of Figure 3 by error type: 19 misses, 10 false alarms.

The error type of each pool is ``Row.etype``, set from ``fig2_rho_pools.ERROR_TYPE``: misses are a target
that is there but not confirmed (false exclusions, bloodstain ``TruePrompt_E``, missed melanoma, missed
cracks, the visual-inspection flaws); false alarms are a target that is not there but confirmed
(bloodstain ``FalsePrompt_D``, a definitive answer on a false prompt; false positives on non-melanoma
skin lesions; inspection false calls). No number is written here: every value is read from a stored
result file.

Sources:
  * forensic and dermoscopy pools: the row objects of ``fig2_rho_pools.py`` (``forensic_rows``,
    ``derm_rows``: point value and two-way 95% interval), person side from ``fig3_item_person.py``
    (``forensic_points``, ``derm_points``);
  * the 21 inspection pools (13 misses, 8 false calls): ``nde_twoway_r1.csv``: point value ``rho``
    (the uncorrected moment estimate, false calls included; no bias term is added), item-side two-way
    95% interval ``rho_twoway_lo/hi``, person side ``rho_person`` with ``rho_person_twoway_lo/hi``;
  * the visual-inspection pool: ``fig2_rho_pools.visual_row`` (review_updates.csv block B, flaw bootstrap).

``person_side`` says whether ``fig3_item_person.py`` draws the pool in Figure 4 as it stands (``fig3``, after the file name),
whether a person-side value exists but is not drawn there (``available_not_in_fig3``; every inspection
pool has one), or neither (``none``: the visual pool). The person-side columns are filled for every
pool that has a value.

Outputs:
  * ``pools_summary.csv``: one row per pool, in Figure 3 order (domain, pool, error_type, rho_item,
    lo, hi, interval_kind, point_kind, person_side, rho_person, rho_person_lo, rho_person_hi).
  * ``pools_summary.log``: for misses, false alarms and all pools: count, median, quartiles
    (numpy.percentile, method "linear", numpy's default), min and max; checks that the counts are
    19, 10 and 29. For misses and false alarms apart: how many point values fall below 0.05, in
    [0.05, 1/7), in [1/7, 0.5) and at or above 0.5 (THERP zero-to-low, low, moderate, high); how
    many intervals have a lower end above 0; which intervals contain 0. The medians under an alternative grouping
    (bloodstain ``FalsePrompt_D`` counted as a miss, skin lesions left out), which must equal those
    in OLD_MEDIANS or the script stops. And a check that the 21 inspection pools have the same p and
    rho in ``nde_twoway_r1.csv`` and ``nde_r1.csv`` (both from the cell margins; stops otherwise).

Run (from ``spike/``):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with matplotlib python -I r1_pools_summary.py --twoway twoway_r1.csv --ndetwoway nde_twoway_r1.csv --review review_updates.csv --nde nde_r1.csv --spencer ../data/nde/spencer1996_table8.csv --derm derm_r1.csv --out .'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import logging
import math
from pathlib import Path

# python -I leaves the script directory off sys.path; the two figure modules live beside this one
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import fig2_rho_pools as f2
import fig3_item_person as f3

LOG = logging.getLogger(__name__)

# forensic Row.key ("dataset/mode") -> fig3 key
FORENSIC_KEY = {f"{d}/{m}": v[0] for (d, m), v in f3.FORENSIC_CELLS.items()}
FIELDS = ["domain", "pool", "error_type", "rho_item", "lo", "hi", "interval_kind", "point_kind",
          "person_side", "rho_person", "rho_person_lo", "rho_person_hi"]
EXPECTED = {f2.MISS: 19, f2.FALSE_ALARM: 10}
EXPECTED_NDE = {"miss": 13, "false_call": 8}
# THERP bands for the point values: (name, low end inclusive, high end exclusive)
BANDS: list[tuple[str, float, float]] = [("< 0.05", -np.inf, 0.05), ("[0.05, 1/7)", 0.05, 1 / 7),
                                         ("[1/7, 0.5)", 1 / 7, 0.5), (">= 0.5", 0.5, np.inf)]
# alternative grouping, for comparison: bloodstain FalsePrompt_D as a miss, skin lesions out; (count, median)
OLD_MEDIANS = {"miss": (19, 0.1433), "false_alarm": (8, 0.0122)}
# nde_r1.csv stores 6 significant digits: allowed |difference| relative to its value (half a unit of the 6th
# digit is at most 5e-6 of the value)
SAME_TOL = 5.01e-6


def nde_key(dataset: str, mode: str) -> str:
    """Row.key of an inspection pool: the data set code for misses, ``fc/<code>`` for false calls."""
    return dataset if mode == "miss" else f"fc/{dataset}"


def nde_rows(path: Path) -> tuple[list[f2.Row], dict[str, tuple[float, float, float]]]:
    """The 21 inspection pools: Figure 3 rows and person-side values.

    Args:
        path: ``nde_twoway_r1.csv``.

    Returns:
        (rows with the uncorrected point value and the item-side two-way interval,
        key -> (rho_person, lo, hi)).

    Raises:
        ValueError: if the pool counts are not 13 misses and 8 false calls.
    """
    rows: list[f2.Row] = []
    person: dict[str, tuple[float, float, float]] = {}
    counts = {m: 0 for m in EXPECTED_NDE}
    for r in f2.read_csv(path):
        code, mode = r["dataset"], r["mode"]
        key = nde_key(code, mode)
        label, method, auto = f2.NDE_SETS[code]
        rows.append(f2.Row(f2.NDE_PREFIX + label, method, auto, f2._f(r["rho"]), None, f2._f(r["rho_twoway_lo"]),
                           f2._f(r["rho_twoway_hi"]), "twoway", key, "aircraft inspection", f2.ERROR_TYPE[key]))
        person[key] = (f2._f(r["rho_person"]), f2._f(r["rho_person_twoway_lo"]), f2._f(r["rho_person_twoway_hi"]))
        counts[mode] += 1
    if counts != EXPECTED_NDE:
        raise ValueError(f"{path}: inspection pools {counts}, expected {EXPECTED_NDE}")
    return rows, person


def person_lookup(twoway: Path, derm: Path, nde_person: dict[str, tuple[float, float, float]]
                  ) -> tuple[dict[str, tuple[float, float, float]], set[str]]:
    """Person-side values of every pool that has one, and the keys drawn in Figure 4.

    Args:
        twoway: ``twoway_r1.csv``.
        derm: ``derm_r1.csv``.
        nde_person: Inspection person-side values from ``nde_rows``.

    Returns:
        (key -> (rho_person, lo, hi), keys of the pools that fig3_item_person.py draws).
    """
    out: dict[str, tuple[float, float, float]] = {}
    for p in f3.forensic_points(twoway) + f3.derm_points(derm):
        out[p.key] = (p.x, p.x_lo, p.x_hi)
    plotted = set(out) | set(f3.NDE_MISS) | {nde_key(c, "false_call") for c in f3.NDE_FALSE}
    out.update(nde_person)
    return out, plotted


def person_key(r: f2.Row) -> str:
    """Key of a Figure 3 row in the person-side lookup (fig3 key for forensic cells, else Row.key)."""
    if r.domain == "forensic":
        return FORENSIC_KEY[r.key]
    return r.key


def pool_records(rows: list[f2.Row], person: dict[str, tuple[float, float, float]],
                 plotted: set[str]) -> list[dict[str, object]]:
    """One record per plotted pool.

    Args:
        rows: Figure 3 rows in plotting order.
        person: Person-side values keyed by person_key.
        plotted: Keys that Figure 4 draws.

    Returns:
        Records with the FIELDS keys.
    """
    recs: list[dict[str, object]] = []
    for r in rows:
        key = person_key(r)
        pv = person.get(key)
        if key in plotted:
            ps_flag = "fig3"
        elif pv is not None:
            ps_flag = "available_not_in_fig3"
        else:
            ps_flag = "none"
        recs.append({
            "domain": r.domain, "pool": r.label, "error_type": r.etype,
            "rho_item": r.centre, "lo": r.lo, "hi": r.hi, "interval_kind": r.kind,
            "point_kind": "estimate" if r.est is not None else
            f"range_centre[{r.rng[0]:.6g},{r.rng[1]:.6g}]" if r.rng else "",
            "person_side": ps_flag,
            "rho_person": pv[0] if pv else "", "rho_person_lo": pv[1] if pv else "",
            "rho_person_hi": pv[2] if pv else "",
        })
    return recs


def describe(name: str, vals: list[float]) -> str:
    """One summary line: n, median, quartiles (numpy linear), min, max."""
    a = np.asarray(vals, dtype=float)
    q1, med, q3 = np.percentile(a, [25, 50, 75], method="linear")
    return (f"{name:<34} n={a.size:2d}  median={med:.4f}  Q1={q1:.4f}  Q3={q3:.4f}  "
            f"min={a.min():.4f}  max={a.max():.4f}")


def band_lines(name: str, recs: list[dict[str, object]]) -> list[str]:
    """Counts by THERP band, intervals above 0, and the pools whose interval contains 0.

    Args:
        name: Group name for the header line.
        recs: Records of one error type.

    Returns:
        Log lines.
    """
    v = [float(r["rho_item"]) for r in recs]
    out = [f"{name} ({len(recs)} pools):"]
    out.append("  point value " + "; ".join(f"{b}: {sum(1 for x in v if lo <= x < hi)}" for b, lo, hi in BANDS))
    above = [r for r in recs if float(r["lo"]) > 0]
    zero = [r for r in recs if float(r["lo"]) <= 0 <= float(r["hi"])]
    below = [r for r in recs if float(r["hi"]) < 0]
    out.append(f"  interval lower end > 0: {len(above)}; interval contains 0: {len(zero)}"
               + (f"; interval entirely below 0: {len(below)} ("
                  + "; ".join(f"{r['pool']} [{float(r['lo']):.4f}, {float(r['hi']):.4f}]" for r in below) + ")"
                  if below else ""))
    for r in zero:
        out.append(f"    contains 0: {r['pool']}  {float(r['rho_item']):.4f} "
                   f"[{float(r['lo']):.4f}, {float(r['hi']):.4f}] ({r['interval_kind']})")
    return out


def old_grouping_trace(recs: list[dict[str, object]]) -> list[str]:
    """Medians under the alternative grouping, checked against OLD_MEDIANS.

    Args:
        recs: All records.

    Returns:
        Log lines.

    Raises:
        ValueError: if a count or median differs from OLD_MEDIANS.
    """
    old_d = f2.FORENSIC_CELLS[("blood", "FalsePrompt_D")]
    sub = [r for r in recs if r["domain"] != "skin lesions"]
    groups = {"miss": [float(r["rho_item"]) for r in sub if r["error_type"] == f2.MISS or r["pool"] == old_d],
              "false_alarm": [float(r["rho_item"]) for r in sub
                              if r["error_type"] == f2.FALSE_ALARM and r["pool"] != old_d]}
    out = [("Alternative grouping (bloodstain FalsePrompt_D counted as a miss, skin lesions left out), "
            "for comparison:")]
    for et, vals in groups.items():
        n_exp, med_exp = OLD_MEDIANS[et]
        med = float(np.median(vals))
        ok = len(vals) == n_exp and round(med, 4) == med_exp
        out.append(f"  {describe(et + ' (alternative grouping)', vals)}  expected n={n_exp} median={med_exp}: "
                   f"{'OK' if ok else 'MISMATCH'}")
        if not ok:
            raise ValueError(f"alternative grouping, {et}: n={len(vals)} median={med:.4f}, expected {n_exp} {med_exp}")
    return out


def same_as_nde_r1(ndetw: Path, nde: Path) -> list[str]:
    """Check that p and rho of the 21 inspection pools agree between nde_twoway_r1.csv and nde_r1.csv.

    Args:
        ndetw: ``nde_twoway_r1.csv``.
        nde: ``nde_r1.csv`` (analyses miss and false_call).

    Returns:
        Log lines.

    Raises:
        ValueError: if a pool is missing from nde_r1.csv or a value differs by more than SAME_TOL (relative).
    """
    ref = {(r["dataset"], r["analysis"], r["stat"]): float(r["est"]) for r in f2.read_csv(nde)
           if r["analysis"] in EXPECTED_NDE and r["stat"] in ("p", "rho")}
    worst = 0.0
    for r in f2.read_csv(ndetw):
        for stat in ("p", "rho"):
            k = (r["dataset"], r["mode"], stat)
            if k not in ref:
                raise ValueError(f"nde_r1.csv has no {k}")
            d = abs(float(r[stat]) - ref[k]) / abs(ref[k])
            if not math.isfinite(d) or d > SAME_TOL:
                raise ValueError(f"{k}: nde_twoway_r1 {r[stat]} vs nde_r1 {ref[k]}")
            worst = max(worst, d)
    line = ("Check: p and rho of the 21 inspection pools, nde_twoway_r1.csv vs nde_r1.csv (6 significant digits): "
            f"largest relative difference {worst:.2e} (<= {SAME_TOL:g}): OK")
    return [line]


def main() -> None:
    """Build the pool table, write CSV and log."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("twoway", "ndetwoway", "review", "nde", "spencer", "derm"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    a = ap.parse_args()

    nrows, nde_person = nde_rows(a.ndetwoway)
    rows_all = (f2.forensic_rows(a.twoway) + f2.derm_rows(a.derm) + nrows
                + [f2.visual_row(a.review, a.spencer)])
    blocks = f2.build_blocks(rows_all)
    rows = [r for _, domains in blocks for d in domains for r in d]
    person, plotted = person_lookup(a.twoway, a.derm, nde_person)
    recs = pool_records(rows, person, plotted)

    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "pools_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in recs:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

    by_type = {et: [r for r in recs if r["error_type"] == et] for et in EXPECTED}
    counts = {et: len(v) for et, v in by_type.items()}
    ok = counts == EXPECTED and len(recs) == 29
    lines = ["Item-side rho over the item pools of Figure 3, by error type",
             ("Quartiles: numpy.percentile(..., method='linear') (numpy default), i.e. linear "
              "interpolation between order statistics at position (n-1)q."),
             ("Point values: the uncorrected moment estimate for every pool (false calls included). "
              "Intervals: two-way 95% (forensic, dermoscopy, inspection: nde_twoway_r1.csv); "
              "visual inspection: flaw bootstrap."), "",
             (f"Check: {counts[f2.MISS]} misses, {counts[f2.FALSE_ALARM]} false alarms, {len(recs)} in all "
              f"(expected 19, 10, 29): {'OK' if ok else 'MISMATCH'}")]
    if not ok:
        raise ValueError(f"pool counts {counts} (total {len(recs)}) are not 19, 10, 29")
    lines += same_as_nde_r1(a.ndetwoway, a.nde)
    miss = [float(r["rho_item"]) for r in by_type[f2.MISS]]
    fa = [float(r["rho_item"]) for r in by_type[f2.FALSE_ALARM]]
    lines += ["  " + describe("misses", miss), "  " + describe("false alarms", fa),
              "  " + describe("all", miss + fa), ""]
    lines += ["THERP bands of the point values (zero-to-low < 0.05 <= low < 1/7 <= moderate < 0.5 <= high);",
              "intervals as in pools_summary.csv (two-way, or flaw bootstrap for visual inspection)."]
    lines += band_lines("Misses", by_type[f2.MISS]) + band_lines("False alarms", by_type[f2.FALSE_ALARM])

    allv = sorted(((float(r["rho_item"]), r["pool"]) for r in recs), reverse=True)
    lines += ["", "Largest item-side values: " + "; ".join(f"{p} {v:.4f}" for v, p in allv[:4]), ""]
    lines += old_grouping_trace(recs)
    fc = [float(r["rho_item"]) for r in recs if r["domain"] == "aircraft inspection"
          and r["error_type"] == f2.FALSE_ALARM]
    lines += ["", "Inspection false calls (uncorrected, the values used above):",
              "  " + describe("inspection false calls (8)", fc)]
    lines.append("Person side: " + ", ".join(f"{r['pool']} ({r['error_type']})={r['person_side']}" for r in recs
                                              if r["person_side"] != "fig3"))
    text = "\n".join(lines) + "\n"
    (a.out / "pools_summary.log").write_text(text, encoding="utf-8")
    LOG.info("%s", text)


if __name__ == "__main__":
    main()
