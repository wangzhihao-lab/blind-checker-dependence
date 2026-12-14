"""Figure 3 (file fig2_rho_pools): item-side dependence coefficient rho for every object pool, misses and false alarms apart.

The pools are drawn in two blocks by error type (table ERROR_TYPE below): misses (a target that is
there is not confirmed) and false alarms (a target that is not there is confirmed). Within a block
the rows are grouped by domain (forensic, skin lesions, aircraft inspection, visual inspection,
with a small gap between domains) and sorted by point value, largest first.

Rows (all numbers read from stored result files, none written in this script):
  * Forensic examination, 5 cells (4 misses, 1 false alarm: bloodstain ``FalsePrompt_D``, a
    definitive answer on a false prompt): ``twoway_r1.csv``, ``denom == PRES`` and
    (dataset, mode) in the five cells below; point ``rho``, interval
    ``rho_twoway_lo``/``rho_twoway_hi`` (item x examiner two-way bootstrap).
  * Aircraft inspection (the 1978 Air Force report, from the transcribed cell matrix), 21 pools:
    ``nde_twoway_r1.csv``, ``mode == miss`` (13 data sets, missed cracks) and ``mode ==
    false_call`` (8 data sets, calls at sites where teardown confirmed no crack); point ``rho``
    (the uncorrected moment estimate, false calls included: no bias term is added), interval
    ``rho_twoway_lo``/``rho_twoway_hi`` (flaw x inspector two-way bootstrap, 95%).
  * Visual inspection: ``review_updates.csv`` block B, dataset ``visual/spencer1-15``,
    stats ``p`` and ``c2``; rho = (c2 - p)/(1 - p). Interval: 2000 bootstrap replicates
    over flaws 1-15 of ``spencer1996_table8.csv`` (95% percentile).
  * Dermoscopy (Kurvers et al. 2016, 40 dermatologists x 108 lesions), 2 rows:
    ``derm_r1.csv``, ``denom == PRES``, ``mode == miss`` (missed melanoma) and ``mode == fp``
    (false positive on a non-melanoma lesion); point ``rho``, interval ``rho_twoway_lo``/
    ``rho_twoway_hi`` (lesion x dermatologist two-way bootstrap, 95%).

Interval line styles (two kinds, one legend entry each): solid in the colour of the task, two-way
resampling (95%; forensic, dermoscopy and the 21 aircraft inspection pools); thin grey dotted,
flaws resampled only (95%; the visual inspection pool, the one interval that could not be
checked by simulation). An interval end beyond the x axis (-0.15 to 0.60) is cut at the axis edge and
marked with an outward arrow head. Hollow markers mean automatic or semi-automatic operation only.

Error rate after each row label: every row label ends with the pool's error rate
p as a whole percentage, rounded half up, e.g. ``Aircraft sample B, radiographic (64%)``. p is read
from the same file row as rho (``p`` of twoway_r1.csv, nde_twoway_r1.csv and derm_r1.csv; stat ``p``
of review_updates.csv block B for visual inspection). The printed percentage is checked against
``p`` of ``--pools pools_summary.csv`` when that file has such a column,
and against ``--nde nde_r1.csv`` for the 21 inspection pools and the visual p recomputed from
Spencer's Table 8; the script stops on a difference. The forensic and dermoscopy rates have no second file
with the same (item-equal-weight) definition: ``results_r1.csv`` holds the pooled rate. The labels of ``Row`` (read by ``r1_pools_summary.py``) carry no rate.

The five miss pools with error rates below 20% (forensic and skin lesions) lie on a light neutral band
across the labels and the plot; right below them, on the band, a summary row "Mean of these five pools"
draws their mean rho as a dark grey diamond spanning its 95% interval, with the mean printed beside it.
Mean and interval are read from ``--pooled level_pooled.csv`` (set ``miss_lowp5``, level ``-``, stat
``mean_rho``, columns est/lo/hi: the row behind ``pooled.lowp.mean*`` of ``numbers_map.py``); the script
checks that the five pools are exactly the miss pools below 20%, that their rho equal the per-pool rows
of that file and average to its mean, and that the three values print as 0.13, 0.09 and 0.18. The
THERP line of the moderate level is a little darker and thicker than the others.

The figure height grows with the number of rows (fixed inches per row, fixed margins; the summary row
counts as one); the left margin follows the longest row label; the legend sits below the axis in
several columns. Width 7 in (504 pt); height 5.43 in (391.2 pt) with the summary row.

Run (from ``spike/``):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with matplotlib python -I fig2_rho_pools.py --twoway twoway_r1.csv --ndetwoway nde_twoway_r1.csv --review review_updates.csv --spencer ../data/nde/spencer1996_table8.csv --derm derm_r1.csv --pools pools_summary.csv --nde nde_r1.csv --pooled level_pooled.csv --out ../figs/fig2_rho_pools'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import logging
import math
import random
import zlib
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

LOG = logging.getLogger(__name__)

FONT = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
}
PALETTE = ["#332288", "#117733", "#44AA99", "#88CCEE", "#DDCC77", "#CC6677", "#AA4499", "#882255"]

# method -> (colour, marker); shared with fig3_item_person.py by convention
METHOD_STYLE: dict[str, tuple[str, str]] = {
    "forensic examination": (PALETTE[0], "o"),
    "eddy current": (PALETTE[1], "s"),
    "ultrasonic": (PALETTE[2], "^"),
    "radiographic": (PALETTE[3], "D"),
    "penetrant": (PALETTE[4], "v"),
    "visual": (PALETTE[5], "p"),
    "dermoscopy": (PALETTE[6], "h"),
}
EDGE_DARK = "#333333"  # marker edge for the two light palette colours

# THERP dependence levels (conditional-probability formula c = p + rho (1 - p))
THERP_LEVELS: list[tuple[float, str]] = [(0.0, "zero"), (0.05, "low"), (1.0 / 7.0, "moderate"), (0.5, "high")]
LEVEL_LINE = ("#b0b0b0", 0.6)        # colour and width of the THERP level lines
MODERATE_LINE = ("#949494", 0.85)    # the moderate level, a little darker and thicker

# the miss pools with error rates below LOW_P get a light band and a summary row (the mean of their rho, with the
# 95% interval of level_pooled.csv, set miss_lowp5: the numbers of pooled.lowp.mean* in numbers_map.py)
LOW_P = 0.20
LOW_P_DOMAINS = ("forensic", "skin lesions")   # where these pools must come from (checked)
LOW_P_SET = "miss_lowp5"
LOW_P_SHOWN = ("0.13", "0.09", "0.18")         # mean, lower, upper as the text prints them (checked, not drawn)
SUMMARY_LABEL = "Mean of these five pools"
BAND_FACE = "#ECEFF3"                          # one step darker than the panel boxes of Figure 1 (#F4F6F8), for print
SUMMARY_GREY = "#4D4D4D"
SUMMARY_HALF_H = 0.32                          # half-height of the summary diamond, in rows

# forensic cells: (dataset, mode) -> label
FORENSIC_CELLS: dict[tuple[str, str], str] = {
    ("fbi", "FE"): "Latent prints 2011, false exclusion",
    ("latent2025", "FE"): "Latent prints 2025, false exclusion",
    ("footwear", "FE_strict"): "Footwear, false exclusion",
    ("blood", "FalsePrompt_D"): "Bloodstain, erroneous definitive",
    ("blood", "TruePrompt_E"): "Bloodstain, erroneous excluded",
}

# inspection data sets: code -> (label, method, automatic); the row label is NDE_PREFIX + label
NDE_PREFIX = "Aircraft sample "
NDE_SETS: dict[str, tuple[str, str, bool]] = {
    "AET": ("A, eddy current", "eddy current", False),
    "AUT": ("A, ultrasonic", "ultrasonic", False),
    "AUA": ("A, ultrasonic, semi-automatic", "ultrasonic", True),
    "BET": ("B, eddy current", "eddy current", False),
    "BEO": ("B, eddy current, overhead", "eddy current", False),
    "BRT": ("B, radiographic", "radiographic", False),
    "CUT": ("C, ultrasonic", "ultrasonic", False),
    "CPT": ("C, penetrant", "penetrant", False),
    "EEH": ("E, eddy current", "eddy current", False),
    "EEA": ("E, eddy current, automatic", "eddy current", True),
    "FEH": ("F, eddy current", "eddy current", False),
    "FEA": ("F, eddy current, automatic", "eddy current", True),
    "FUT": ("F, ultrasonic", "ultrasonic", False),
    "D-UT": ("D, ultrasonic", "ultrasonic", False),
    "D-EH": ("D, eddy current", "eddy current", False),
    "D-EX": ("D, eddy current, operation not stated", "eddy current", False),
}
# skin-lesion cells: mode -> label (derm_r1.csv, denom == PRES)
DERM_CELLS: dict[str, str] = {
    "miss": "Dermoscopy, missed melanoma",
    "fp": "Dermoscopy, false positive",
}
# aliases of the dermoscopy pool names: figures that look a pool up by its label in pools_summary.csv accept both
POOL_NAME_ALIASES: dict[str, str] = {
    "Skin lesions, missed melanoma": DERM_CELLS["miss"],
    "Skin lesions, false positive": DERM_CELLS["fp"],
}
FALSE_CALL_SETS = ["D-UT", "D-EH", "D-EX", "EEH", "EEA", "FEH", "FEA", "FUT"]
VISUAL_KEY = "visual/spencer1-15"
VISUAL_LABEL = "Visual inspection, Spencer 1996, flaws 1–15"

# Error type of every pool, keyed by Row.key ("dataset/mode" for forensic cells, "derm_<mode>" for
# skin lesions, the data set code for inspection, VISUAL_KEY for visual inspection).
# miss: a target that is there is not confirmed; false_alarm: a target that is not there is confirmed.
MISS, FALSE_ALARM = "miss", "false_alarm"
ERROR_TYPE: dict[str, str] = {
    "fbi/FE": MISS, "latent2025/FE": MISS, "footwear/FE_strict": MISS,
    "blood/TruePrompt_E": MISS,           # true prompt answered no: the true source not confirmed
    "blood/FalsePrompt_D": FALSE_ALARM,   # false prompt answered definitive: a wrong category confirmed
    "derm_miss": MISS, "derm_fp": FALSE_ALARM,
    **{code: MISS for code in ("AET", "AUT", "AUA", "BET", "BEO", "BRT", "CUT", "CPT", "EEH", "EEA", "FEH",
                               "FEA", "FUT")},
    VISUAL_KEY: MISS,
    **{f"fc/{code}": FALSE_ALARM for code in FALSE_CALL_SETS},
}
EXPECTED_COUNTS = {MISS: 19, FALSE_ALARM: 10}  # with skin lesions; 18 and 9 without
# domains in top-to-bottom order within a block; blocks in top-to-bottom order
DOMAIN_ORDER = ["forensic", "skin lesions", "aircraft inspection", "visual inspection"]
BLOCKS: list[tuple[str, str]] = [(MISS, "Misses"), (FALSE_ALARM, "False alarms")]

X_LIM = (-0.15, 0.60)
ARROW_DX = 0.025  # length of the outward arrow head at an interval end beyond the axis, in data units
LS_TWOWAY = "-"
LS_UNCAL = (0, (1.0, 1.4))
GREY_UNCAL = "#666666"
LW_UNCAL = 1.0
# inspection pools in nde_twoway_r1.csv: mode -> expected count
EXPECTED_NDE = {"miss": 13, "false_call": 8}


@dataclass(frozen=True)
class Row:
    """One plotted row.

    Attributes:
        label: Row label.
        method: Key into METHOD_STYLE.
        hollow: Hollow marker (automatic or semi-automatic operation).
        est: Point estimate, or None when the point is a range.
        rng: (low, high) of a range drawn as a thick bar, or None (no pool has one);
            ``r1_pools_summary.py`` reads the field.
        lo: Interval lower end.
        hi: Interval upper end.
        kind: Interval kind: "twoway" (two-way resampling, 95%) or "uncal" (flaws resampled only,
            not checked by simulation: the visual inspection pool).
        key: Pool identifier, the key into ERROR_TYPE.
        domain: One of DOMAIN_ORDER.
        etype: "miss" or "false_alarm", from ERROR_TYPE.
    """

    label: str
    method: str
    hollow: bool
    est: float | None
    rng: tuple[float, float] | None
    lo: float
    hi: float
    kind: str
    key: str
    domain: str
    etype: str

    @property
    def centre(self) -> float:
        """Value used for sorting and marker placement."""
        if self.est is not None:
            return self.est
        assert self.rng is not None
        return 0.5 * (self.rng[0] + self.rng[1])


def _f(x: str) -> float:
    """Parse a CSV number; 'nan' and '' become NaN."""
    return float(x) if x not in ("", "nan") else math.nan


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of dicts.

    Args:
        path: CSV path.

    Returns:
        Rows.
    """
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def forensic_rows(path: Path) -> list[Row]:
    """Five forensic cells with two-way bootstrap intervals.

    Args:
        path: ``twoway_r1.csv``.

    Returns:
        Rows in the order of FORENSIC_CELLS.

    Raises:
        KeyError: if a cell is missing.
    """
    found: dict[tuple[str, str], Row] = {}
    for r in read_csv(path):
        key = (r["dataset"], r["mode"])
        if r["denom"] == "PRES" and key in FORENSIC_CELLS:
            k = f"{key[0]}/{key[1]}"
            found[key] = Row(FORENSIC_CELLS[key], "forensic examination", False, _f(r["rho"]), None,
                             _f(r["rho_twoway_lo"]), _f(r["rho_twoway_hi"]), "twoway", k, "forensic",
                             ERROR_TYPE[k])
    return [found[k] for k in FORENSIC_CELLS]


def nde_rows(path: Path) -> list[Row]:
    """The 21 inspection pools (13 misses, 8 false calls) with two-way bootstrap intervals.

    Args:
        path: ``nde_twoway_r1.csv``.

    Returns:
        Rows in file order; the key is the data set code for misses and ``fc/<code>`` for false calls.

    Raises:
        ValueError: if the pool counts are not 13 misses and 8 false calls, or a mode is unknown.
    """
    rows: list[Row] = []
    counts = {m: 0 for m in EXPECTED_NDE}
    for r in read_csv(path):
        code, mode = r["dataset"], r["mode"]
        if mode not in EXPECTED_NDE:
            raise ValueError(f"{path}: unknown mode {mode!r} for {code}")
        key = code if mode == "miss" else f"fc/{code}"
        label, method, auto = NDE_SETS[code]
        rows.append(Row(NDE_PREFIX + label, method, auto, _f(r["rho"]), None, _f(r["rho_twoway_lo"]),
                        _f(r["rho_twoway_hi"]), "twoway", key, "aircraft inspection", ERROR_TYPE[key]))
        counts[mode] += 1
    if counts != EXPECTED_NDE:
        raise ValueError(f"{path}: inspection pools {counts}, expected {EXPECTED_NDE}")
    return rows


def spencer_items(path: Path) -> list[tuple[int, int]]:
    """Per-flaw (inspections, misses) for Spencer 1996 flaws 1-15.

    Args:
        path: ``spencer1996_table8.csv``.

    Returns:
        List of (n, misses).
    """
    cols = [f"Ins{i}" for i in range(1, 13)]
    out = []
    for r in read_csv(path):
        if int(r["flaw"]) <= 15:
            v = [r[c] for c in cols if r[c] != ""]
            out.append((len(v), sum(1 for x in v if x == "0")))
    return out


def rho_items(items: list[tuple[int, int]]) -> tuple[float, float, float]:
    """Item-equal-weight (p, c2, rho) from per-item (n, errors)."""
    e1 = sum(m / n for n, m in items) / len(items)
    e2 = sum(m * (m - 1) / (n * (n - 1)) for n, m in items) / len(items)
    return e1, e2 / e1, (e2 / e1 - e1) / (1 - e1)


def visual_row(review: Path, spencer: Path) -> Row:
    """Visual inspection row: point from review_updates block B, flaw bootstrap interval.

    Args:
        review: ``review_updates.csv``.
        spencer: ``spencer1996_table8.csv``.

    Returns:
        The row.
    """
    vals = {r["stat"]: _f(r["est"]) for r in read_csv(review) if r["block"] == "B" and r["dataset"] == VISUAL_KEY}
    p, c2 = vals["p"], vals["c2"]
    rho = (c2 - p) / (1 - p)
    items = spencer_items(spencer)
    p_chk, c2_chk, rho_chk = rho_items(items)
    LOG.info("visual: p=%.6f c2=%.6f rho=%.6f (recomputed from Table 8: p=%.6f c2=%.6f rho=%.6f)",
             p, c2, rho, p_chk, c2_chk, rho_chk)
    if abs(rho - rho_chk) > 1e-5:
        raise ValueError("visual rho in review_updates.csv does not match spencer1996_table8.csv")
    rng = random.Random(zlib.crc32(b"r1|rho|Spencer 1-15") % 2**32)
    bs = sorted(rho_items([items[rng.randrange(len(items))] for _ in items])[2] for _ in range(2000))
    LOG.info("visual: flaw bootstrap 2000, 95%% percentile [%.4f, %.4f]", bs[50], bs[1949])
    return Row(VISUAL_LABEL, "visual", False, rho, None, bs[50], bs[1949], "uncal", VISUAL_KEY,
               "visual inspection", ERROR_TYPE[VISUAL_KEY])


def derm_rows(path: Path) -> list[Row]:
    """Two skin-lesion cells with two-way bootstrap intervals.

    Args:
        path: ``derm_r1.csv``.

    Returns:
        Rows in the order of DERM_CELLS.

    Raises:
        KeyError: if a cell is missing.
    """
    found: dict[str, Row] = {}
    for r in read_csv(path):
        if r["denom"] == "PRES" and r["mode"] in DERM_CELLS:
            k = f"derm_{r['mode']}"
            found[r["mode"]] = Row(DERM_CELLS[r["mode"]], "dermoscopy", False, _f(r["rho"]), None,
                                   _f(r["rho_twoway_lo"]), _f(r["rho_twoway_hi"]), "twoway", k, "skin lesions",
                                   ERROR_TYPE[k])
    return [found[k] for k in DERM_CELLS]


def pct(p: float) -> int:
    """Error rate as a whole percentage, rounded half up (as printed after a row label)."""
    return math.floor(100.0 * p + 0.5)


def pool_rates(twoway: Path, ndetwoway: Path, review: Path, derm: Path | None) -> dict[str, float]:
    """Error rate p of every pool, from the same file row as its rho.

    Args:
        twoway: ``twoway_r1.csv`` (column ``p``).
        ndetwoway: ``nde_twoway_r1.csv`` (column ``p``).
        review: ``review_updates.csv`` (block B, visual data set, stat ``p``).
        derm: ``derm_r1.csv`` (column ``p``), or None.

    Returns:
        Row.key -> p.
    """
    out: dict[str, float] = {}
    for r in read_csv(twoway):
        if r["denom"] == "PRES" and (r["dataset"], r["mode"]) in FORENSIC_CELLS:
            out[f"{r['dataset']}/{r['mode']}"] = _f(r["p"])
    for r in read_csv(ndetwoway):
        out[r["dataset"] if r["mode"] == "miss" else f"fc/{r['dataset']}"] = _f(r["p"])
    for r in read_csv(review):
        if r["block"] == "B" and r["dataset"] == VISUAL_KEY and r["stat"] == "p":
            out[VISUAL_KEY] = _f(r["est"])
    if derm is not None:
        for r in read_csv(derm):
            if r["denom"] == "PRES" and r["mode"] in DERM_CELLS:
                out[f"derm_{r['mode']}"] = _f(r["p"])
    return out


def check_rates(rows: list[Row], rates: dict[str, float], pools: Path | None, nde: Path | None,
                spencer: Path) -> None:
    """The percentage printed after each row label must equal the error rate in the other result files.

    Checks, each on the whole percentage (``pct``): ``p`` of ``pools_summary.csv`` (matched by pool
    label and error type) when that file has a ``p`` column; ``nde_r1.csv`` (``analysis`` miss or
    false_call, ``stat == p``) for the 21 inspection pools; the visual p recomputed from
    ``spencer1996_table8.csv``. A p within 0.01 percentage points of a rounding boundary is logged.
    ``results_r1.csv`` is not used: its ``p`` is the pooled rate n_err / n_resp, while the figure and
    Table 3 print the item-equal-weight p of ``twoway_r1.csv`` (bloodstain, erroneous definitive:
    8.5% against 8.4%).

    Args:
        rows: Output of ``build_rows``.
        rates: Output of ``pool_rates``.
        pools: ``pools_summary.csv`` or None.
        nde: ``nde_r1.csv`` or None.
        spencer: ``spencer1996_table8.csv``.

    Raises:
        ValueError: if a pool has no error rate, or a printed percentage differs from another file.
    """
    missing = [r.key for r in rows if r.key not in rates or math.isnan(rates[r.key])]
    if missing:
        raise ValueError(f"no error rate for {missing}")
    ref: dict[str, list[tuple[str, float]]] = {r.key: [] for r in rows}
    if pools is not None:
        prow = read_csv(pools)
        if prow and "p" in prow[0]:
            by_name = {(POOL_NAME_ALIASES.get(x["pool"], x["pool"]), x["error_type"]): _f(x["p"]) for x in prow}
            for r in rows:
                ref[r.key].append(("pools_summary.csv", by_name[(r.label, r.etype)]))
        else:
            LOG.warning("%s has no column p: the printed rates are checked against the other files only", pools)
    if nde is not None:
        for x in read_csv(nde):
            if x["stat"] == "p" and x["analysis"] in ("miss", "false_call"):
                k = x["dataset"] if x["analysis"] == "miss" else f"fc/{x['dataset']}"
                if k in ref:
                    ref[k].append(("nde_r1.csv", _f(x["est"])))
    ref[VISUAL_KEY].append(("spencer1996_table8.csv", rho_items(spencer_items(spencer))[0]))
    for r in rows:
        p = rates[r.key]
        if abs((100.0 * p) % 1.0 - 0.5) < 0.01:
            LOG.warning("%s: p = %.6f is near a rounding boundary", r.label, p)
        for src, q in ref[r.key]:
            if pct(q) != pct(p):
                raise ValueError(f"{r.label}: printed {pct(p)}% but {src} gives p = {q}")
        LOG.info("rate %-56s %3d%% (p = %.6f); checked against %s", r.label, pct(p), p,
                 ", ".join(s for s, _ in ref[r.key]) or "no other file")


def build_rows(twoway: Path, ndetwoway: Path, review: Path, spencer: Path, derm: Path | None) -> list[Row]:
    """All pools, unordered.

    Args:
        twoway: ``twoway_r1.csv``.
        ndetwoway: ``nde_twoway_r1.csv``.
        review: ``review_updates.csv``.
        spencer: ``spencer1996_table8.csv``.
        derm: ``derm_r1.csv``, or None to leave the skin-lesion pools out.

    Returns:
        Rows.

    Raises:
        ValueError: if the pool counts by error type are not the expected ones.
    """
    rows = forensic_rows(twoway) + (derm_rows(derm) if derm is not None else [])
    rows += nde_rows(ndetwoway) + [visual_row(review, spencer)]
    missing = 1 if derm is None else 0  # one skin-lesion pool of each type
    for et, n in EXPECTED_COUNTS.items():
        got = sum(1 for r in rows if r.etype == et)
        if got != n - missing:
            raise ValueError(f"{et}: {got} pools, expected {n - missing}")
    return rows


def build_blocks(rows: list[Row]) -> list[tuple[str, list[list[Row]]]]:
    """Split rows into the two error-type blocks, each a list of domain groups in plotting order.

    Args:
        rows: Output of ``build_rows``.

    Returns:
        (block title with its pool count, [rows of one domain sorted largest first, ...]) pairs,
        top to bottom; empty domains are left out.
    """
    blocks = []
    for et, name in BLOCKS:
        sub = [r for r in rows if r.etype == et]
        doms = [sorted((r for r in sub if r.domain == d), key=lambda r: -r.centre) for d in DOMAIN_ORDER]
        blocks.append((f"{name} ({len(sub)} item pools)", [d for d in doms if d]))
    return blocks


def build_groups(twoway: Path, ndetwoway: Path, review: Path, spencer: Path,
                 derm: Path | None) -> list[tuple[str, list[list[Row]]]]:
    """All plotted blocks in top-to-bottom order (``build_blocks`` of ``build_rows``).

    Args:
        twoway: ``twoway_r1.csv``.
        ndetwoway: ``nde_twoway_r1.csv``.
        review: ``review_updates.csv``.
        spencer: ``spencer1996_table8.csv``.
        derm: ``derm_r1.csv``, or None to leave the skin-lesion pools out.

    Returns:
        (block title, domain groups of rows) pairs.
    """
    return build_blocks(build_rows(twoway, ndetwoway, review, spencer, derm))


# vertical layout, in inches: the 27-row version was 4.6 in tall with 34.05 data units
IN_PER_UNIT = 4.6 * (0.94 - 0.085) / 34.05
TOP_IN = 4.6 * (1 - 0.94)
BOTTOM_IN = 4.6 * 0.085  # x tick labels and axis label
LEGEND_IN = 0.62          # legend rows below the axis label
FIG_W = 7.0
BLOCK_GAP = 1.55          # data units before a block title (the first block: 1.0)
DOMAIN_GAP = 0.45         # extra data units between two domains inside a block


def low_p_summary(blocks: list[tuple[str, list[list[Row]]]], rates: dict[str, float],
                  pooled: Path) -> tuple[frozenset[str], tuple[float, float, float]]:
    """The miss pools with error rates below LOW_P and the mean of their rho with its 95% interval.

    The mean and the interval are the row ``set == miss_lowp5, level == -, stat == mean_rho`` of
    ``level_pooled.csv`` (columns est, lo, hi), the row that ``pooled.lowp.mean``, ``.lo`` and ``.hi`` of
    ``numbers_map.py`` read.

    Args:
        blocks: Output of ``build_blocks``.
        rates: Output of ``pool_rates``.
        pooled: ``level_pooled.csv``.

    Returns:
        (keys of the low-rate miss pools, (mean, lower, upper)).

    Raises:
        ValueError: if the low-rate miss pools are not the forensic and skin-lesion groups at the top of the miss
            block, if their rho differ from the per-pool rows of ``level_pooled.csv`` or do not average to its mean,
            or if the mean and interval do not round to LOW_P_SHOWN.
    """
    groups = next(g for title, g in blocks if title.startswith(dict(BLOCKS)[MISS]))
    low = [r for g in groups for r in g if rates[r.key] < LOW_P]
    top = [r for g in groups[:len(LOW_P_DOMAINS)] for r in g]
    if [r.key for r in low] != [r.key for r in top] or {r.domain for r in low} != set(LOW_P_DOMAINS):
        raise ValueError(f"miss pools below {LOW_P:.0%}: {[r.label for r in low]}; expected the groups {LOW_P_DOMAINS}")
    tab = read_csv(pooled)
    hit = [x for x in tab if x["set"] == LOW_P_SET and x["level"] == "-" and x["stat"] == "mean_rho"]
    if len(hit) != 1:
        raise ValueError(f"{pooled}: {len(hit)} rows for {LOW_P_SET}/-/mean_rho")
    mean, lo, hi = (_f(hit[0][c]) for c in ("est", "lo", "hi"))
    per_pool = sorted(_f(x["est"]) for x in tab
                      if x["level"] == "-" and x["stat"] == "rho" and not x["set"].startswith(LOW_P_SET))
    mine = sorted(r.centre for r in low)
    if len(per_pool) != len(mine) or max(abs(a - b) for a, b in zip(per_pool, mine)) > 1e-6:
        raise ValueError(f"{pooled}: per-pool rho {per_pool} differ from the figure rows {mine}")
    if abs(sum(mine) / len(mine) - mean) > 1e-6:
        raise ValueError(f"{pooled}: mean_rho {mean} is not the mean of the five rho {mine}")
    shown = tuple(f"{v:.2f}" for v in (mean, lo, hi))
    if shown != LOW_P_SHOWN:
        raise ValueError(f"{pooled}: mean and interval print as {shown}, expected {LOW_P_SHOWN}")
    LOG.info("summary row: %d miss pools below %.0f%%; mean rho %.6f [%.6f, %.6f] from %s (%s/-/mean_rho)",
             len(low), 100 * LOW_P, mean, lo, hi, pooled, LOW_P_SET)
    return frozenset(r.key for r in low), (mean, lo, hi)


def draw(blocks: list[tuple[str, list[list[Row]]]], out: Path, rates: dict[str, float] | None = None,
         low_keys: frozenset[str] = frozenset(), summary: tuple[float, float, float] | None = None) -> None:
    """Draw and save the figure as PDF and SVG.

    Args:
        blocks: Output of ``build_blocks``.
        out: Output path without suffix.
        rates: Row.key -> error rate (``pool_rates``); each row label then ends with `` (NN%)``.
            None draws the labels without rates.
        low_keys: Pools drawn on a light band (the miss pools with error rates below LOW_P).
        summary: (mean, lower, upper) drawn as a diamond on a row of its own right below the banded pools;
            None leaves the row out.
    """
    plt.rcParams.update({**FONT, "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7.5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 0})

    ticks: list[float] = []
    labels: list[str] = []
    rows_at: list[tuple[float, Row]] = []
    headers: list[tuple[float, str]] = []
    band: list[float] = []
    summary_y: float | None = None
    y = 0.0
    for bi, (title, domains) in enumerate(blocks):
        y += 1.0 if bi == 0 else BLOCK_GAP
        headers.append((y - 0.05, title))
        y += 0.15
        for di, rows in enumerate(domains):
            if di > 0:
                y += DOMAIN_GAP
            for r in rows:
                y += 1.0
                ticks.append(y)
                labels.append(r.label if rates is None else f"{r.label} ({pct(rates[r.key])}%)")
                rows_at.append((y, r))
                if r.key in low_keys:
                    band.append(y)
            nxt = domains[di + 1] if di + 1 < len(domains) else []
            if summary is not None and rows and all(r.key in low_keys for r in rows) \
                    and not any(r.key in low_keys for r in nxt):
                y += 1.0
                summary_y = y
                ticks.append(y)
                labels.append(SUMMARY_LABEL)
    ymax = y + 0.8
    bottom_in = BOTTOM_IN + LEGEND_IN
    height = ymax * IN_PER_UNIT + TOP_IN + bottom_in
    fig, ax = plt.subplots(figsize=(FIG_W, height))
    fig.subplots_adjust(left=0.3, right=0.985, top=1 - TOP_IN / height, bottom=bottom_in / height)

    for yy, r in rows_at:
        _draw_row(ax, yy, r)
    if summary is not None and summary_y is not None:
        mean, lo, hi = summary
        h = SUMMARY_HALF_H
        ax.add_patch(Polygon([(lo, summary_y), (mean, summary_y - h), (hi, summary_y), (mean, summary_y + h)],
                             closed=True, fc=SUMMARY_GREY, ec=SUMMARY_GREY, lw=0.5, zorder=3))
        ax.text(hi + 0.012, summary_y, f"{mean:.2f}", ha="left", va="center", fontsize=7.5)
    for x, name in THERP_LEVELS:
        colour, width = MODERATE_LINE if name == "moderate" else LEVEL_LINE
        ax.axvline(x, color=colour, lw=width, zorder=0)
        ax.text(x, 1.008, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5)
    ax.text(X_LIM[0], 1.008, "THERP level:", transform=ax.get_xaxis_transform(), ha="left", va="bottom",
            fontsize=7.5)

    ax.set_xlim(*X_LIM)
    ax.set_ylim(ymax, 0.0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.tick_params(axis="y", pad=3)
    ax.set_xticks([-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_xlabel(r"Item-side dependence coefficient $\rho$", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # left margin: longest tick label plus the tick pad plus a small indent for the block titles;
    # Agg measures Times about 4% narrower than the PDF prints it, hence the factor
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    lab_w = max(t.get_window_extent(rend).width for t in ax.get_yticklabels()) / fig.dpi
    left = (1.05 * lab_w + 3 / 72 + 0.10) / FIG_W
    fig.subplots_adjust(left=left)
    head_tf = matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData)
    if band:  # light band behind the low-rate pools and their summary row, across the labels and the plot
        y0, y1 = min(band) - 0.5, max(band + ([summary_y] if summary_y is not None else [])) + 0.5
        x1 = ax.get_position().x1
        ax.add_patch(Rectangle((0.003, y0), x1 - 0.003, y1 - y0, transform=head_tf, fc=BAND_FACE, ec="none",
                               zorder=-1, clip_on=False))
    for yh, title in headers:
        ax.text(0.008, yh, title, transform=head_tf, ha="left", va="center", fontsize=8)

    has_derm = any(r.method == "dermoscopy" for _, r in rows_at)
    handles = _legend_handles(has_derm)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.004), ncol=4, fontsize=7,
               frameon=False, handlelength=2.6, columnspacing=1.2, labelspacing=0.35, borderpad=0.2)

    out.parent.mkdir(parents=True, exist_ok=True)
    for suf in (".pdf", ".svg"):
        fig.savefig(out.with_suffix(suf))
        LOG.info("wrote %s", out.with_suffix(suf))
    plt.close(fig)


def _marker_kw(method: str, hollow: bool, size: float = 4.6) -> dict[str, object]:
    """Marker keyword arguments for a method, filled or hollow."""
    col, mk = METHOD_STYLE[method]
    light = col in (PALETTE[3], PALETTE[4])
    if hollow:
        return {"marker": mk, "markersize": size, "markerfacecolor": "white", "markeredgecolor": col,
                "markeredgewidth": 1.1, "linestyle": "none"}
    return {"marker": mk, "markersize": size, "markerfacecolor": col,
            "markeredgecolor": EDGE_DARK if light else col, "markeredgewidth": 0.5, "linestyle": "none"}


def _draw_row(ax: plt.Axes, y: float, r: Row) -> None:
    """Draw the interval line, optional range bar and marker of one row.

    An interval end beyond X_LIM is cut at the axis edge and marked with an outward arrow head (as in
    Figure S4); each such end is logged.
    """
    col = METHOD_STYLE[r.method][0]
    if r.kind == "uncal":
        style = {"color": GREY_UNCAL, "lw": LW_UNCAL, "ls": LS_UNCAL}
    elif r.kind == "twoway":
        style = {"color": col, "lw": 1.1, "ls": LS_TWOWAY}
    else:
        raise ValueError(f"{r.label}: unknown interval kind {r.kind!r}")
    lo, hi = max(r.lo, X_LIM[0]), min(r.hi, X_LIM[1])
    ax.plot([lo, hi], [y, y], solid_capstyle="butt", zorder=1, **style)
    for end, edge, sign in ((r.lo, X_LIM[0], -1.0), (r.hi, X_LIM[1], 1.0)):
        if sign * (end - edge) > 0:
            LOG.info("%s: interval end %.4f beyond the axis (%.2f); cut there, arrow head drawn", r.label, end, edge)
            ax.annotate("", xy=(edge, y), xytext=(edge - sign * ARROW_DX, y), annotation_clip=False,
                        arrowprops={"arrowstyle": "-|>,head_length=0.4,head_width=0.18", "color": style["color"],
                                    "lw": style["lw"], "shrinkA": 0, "shrinkB": 0}, zorder=2)
    if r.rng is not None:
        ax.plot(list(r.rng), [y, y], color=col, lw=3.2, solid_capstyle="butt", zorder=2)
    ax.plot([r.centre], [y], zorder=3, **_marker_kw(r.method, r.hollow))


def _legend_handles(has_derm: bool) -> list[Line2D]:
    """Legend handles: methods, operation, the two interval kinds.

    Args:
        has_derm: Add the dermoscopy entry.

    Returns:
        Handles.
    """
    h: list[Line2D] = []
    for m in ("forensic examination", "eddy current", "ultrasonic", "radiographic", "penetrant", "visual"):
        h.append(Line2D([], [], label=m.capitalize(), **_marker_kw(m, False)))
    if has_derm:
        h.append(Line2D([], [], label="Dermoscopy", **_marker_kw("dermoscopy", False)))
    h.append(Line2D([], [], label="Automatic or semi-automatic", **_marker_kw("eddy current", True)))
    # with four columns of three rows filled top to bottom, blank entries put the two interval kinds
    # at the top of the last column
    while len(h) % 3:
        h.append(Line2D([], [], linestyle="none", label=" "))
    h.append(Line2D([], [], color="black", lw=1.1, ls=LS_TWOWAY, label="Two-way resampling (95%)"))
    h.append(Line2D([], [], color=GREY_UNCAL, lw=LW_UNCAL, ls=LS_UNCAL, label="Flaws resampled (95%)"))
    return h


def main() -> None:
    """Parse arguments, read the result files, draw Figure 3."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--twoway", type=Path, required=True)
    ap.add_argument("--ndetwoway", type=Path, required=True, help="nde_twoway_r1.csv")
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--spencer", type=Path, required=True)
    ap.add_argument("--derm", type=Path, default=None, help="derm_r1.csv; omit to leave the two skin-lesion pools out")
    ap.add_argument("--pools", type=Path, default=None,
                    help="pools_summary.csv; its column p, if present, is checked against the printed rates")
    ap.add_argument("--nde", type=Path, default=None, help="nde_r1.csv; checks the printed inspection rates")
    ap.add_argument("--pooled", type=Path, required=True,
                    help="level_pooled.csv; mean and 95%% interval of the summary row (set miss_lowp5)")
    ap.add_argument("--out", type=Path, required=True, help="output path without suffix")
    a = ap.parse_args()

    rows = build_rows(a.twoway, a.ndetwoway, a.review, a.spencer, a.derm)
    rates = pool_rates(a.twoway, a.ndetwoway, a.review, a.derm)
    check_rates(rows, rates, a.pools, a.nde, a.spencer)
    blocks = build_blocks(rows)
    for title, domains in blocks:
        for rows in domains:
            for r in rows:
                LOG.info("%-28s | %-19s | %-52s est=%s rng=%s [%.4f, %.4f] %s", title, r.domain, r.label,
                         f"{r.est:.4f}" if r.est is not None else "-", r.rng, r.lo, r.hi, r.kind)
    low_keys, summary = low_p_summary(blocks, rates, a.pooled)
    draw(blocks, a.out, rates, low_keys, summary)


if __name__ == "__main__":
    main()
