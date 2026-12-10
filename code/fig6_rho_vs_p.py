"""Figure 8 (file fig6_rho_vs_p): item-side dependence coefficient rho against the error rate p.

All 29 item pools of Figure 3 (19 misses, 10 false alarms) plus the four forensic erroneous-
identification cells and the two handwriting cells that the paper only counts. Every number is read from a stored result
file; none is written in this script.

Points:
  * Forensic examination, 5 cells: ``twoway_r1.csv``, ``denom == PRES`` and (dataset, mode) in
    FORENSIC_CELLS of ``fig2_rho_pools.py``; columns ``p`` and ``rho``. Bloodstain
    ``FalsePrompt_D`` (a definitive answer on a false prompt) is a false alarm and drawn as a cross.
  * Aircraft inspection, missed cracks, 13 data sets: ``nde_r1.csv``, ``analysis == miss``,
    ``stat == p`` and ``stat == rho`` (``est``).
  * Visual inspection: ``review_updates.csv`` block B, dataset ``visual/spencer1-15``, stats
    ``p`` and ``c2``; rho = (c2 - p)/(1 - p).
  * Dermoscopy, 2 cells: ``derm_r1.csv``, ``denom == PRES``, ``mode`` in (miss, fp);
    columns ``p`` and ``rho``. The false positive is a false alarm (cross).
  * Aircraft inspection, false calls, 8 data sets (crosses): ``nde_r1.csv``, ``analysis ==
    false_call``, ``stat == p`` and ``stat == rho`` (``est``): the uncorrected moment estimate, as
    for every other pool.
  * Forensic identification-type cells (hollow circles): ``twoway_r1.csv``, ``denom == PRES``,
    modes FI, FI_strict, FI_wide (all PRES cells with p < 0.02 except the ``FI_dropTop1``
    sensitivity rows, which repeat the same object pool with one examiner removed).
  * Handwriting comparison, two cells too rare for a pool: ``handwriting_r1.csv``
    (``r1_handwriting.py``), ``denom == PRES``, modes in HW_POINTS, columns ``p`` and ``rho``; points
    only, no interval. FP (erroneous "written by", an identification-type error) is drawn like the
    identification cells, a hollow circle. FN (erroneous "not written by") is a miss: the forensic
    circle, hollow because it is counted only, with a dot in the middle so that it is not read as an
    identification-type error; it has its own legend entry. Both points lie in the shaded region (p < 0.04),
    outside the inset; the log prints the distance at print size from each to its nearest markers.
  * Published counts, another person (Section 4.6; hollow diamonds in PALETTE[7], the one palette
    colour not used by the other points), seven values:
      - data entry, Kawado 2003, another operator: ``published_lowp.csv`` rows ``p`` and
        ``other.rho`` (value, lo, hi); point and 95% interval. It is a lower bound (the note of row
        ``other.c2``, checked by the script; the sign >= in Table 7), so the
        arrow of the Harris & French point (same length, head, width and colour) is drawn above the
        upper end of the interval, 1.5 pt clear of it;
      - simulator training, SACADA: a capped bar, no point. Its two ends come from
        different sources. The lower end is the lower bound from the public SACADA data released by the
        NRC (``sacada_r1.csv`` of ``r1_sacada.py``, set ``all``, weights ``trial``, stat ``rho``, ``est``;
        rho computed at the level of contexts, which bounds the rho of training elements from below),
        and the bar stands at the p of that same row (stat ``p``). The upper end is the upper bound
        derived from the summary counts of Groth 2018 (``published_lowp.csv`` row ``rho`` kind
        upper_bound). The two sources have different data cut-off dates; Groth's own p (0.0080, row
        ``p``) differs from the public-data p (0.0082) by less than 1 pt at print size and is only
        logged;
      - medical coding, Harris & French 1980: ``published_lowp.csv`` rows ``p`` and ``rho`` (kind
        lower_bound); the lower bound as a point with a short upward arrow ("at least");
      - both lower-bound arrows (1 and 4) have a dashed shaft and a solid head, so
        that they do not read as interval lines, which are solid: the arrow of 4 (p 0.0427) runs 1.8 pt
        right of the bullets interval of 3 (p 0.0396). They are 17.0 pt long so that the
        dashes show and the shaft of 4 reaches above the upper end of that interval (PUB_ARROW_* constants);
        the arrow length has no meaning;
      - firearms, Monson 2023, different examiners, false elimination, bullets and cartridge cases:
        ``published_r1.csv`` rows with pairing ``different`` and error_mode starting with ``false
        elimination`` (p, rho, rho_lo, rho_hi); points and intervals. Their p is checked against the
        ``Monson 2023`` p rows of ``published_lowp.csv``.
      - firearms, Monson 2023, different examiners, false identification, bullets and cartridge cases:
        ``published_r1.csv`` rows with pairing ``different`` and error_mode starting with ``false
        identification`` (p, rho); points only. Neither has a repeated error (0 pairs), rho is about
        -p/(1 - p) and the stored interval (rho_lo, rho_hi) is a negative stub about 1 pt long at
        print size that would sit inside the diamond, so it is not drawn. ``published_lowp.csv`` has
        no p row for them, so the cross-file p check does not apply. The two diamonds are 2 pt apart
        at print size and overlap; they are drawn where they are, below the lower cap of the SACADA
        bar (p = 0.0082) with the EF = 2 curve running across their tops.
    Same-operator and same-examiner values and the HRA empirical study (its error rate is not low)
    are not drawn. Each value is named by a small number in its colour (7 pt) right next to its
    marker, or next to the middle of the SACADA bar, without leaders; the caption says what the
    numbers mean: 1 data entry, 2 simulator training, 3 firearms (all four points), 4 medical coding.
    Sides and offsets are in PUB_NUMBER; the two false-identification 3s sit below the pair, one on
    the left of the bullets diamond and one on the right of the cartridge-case diamond.
  Every pool's rho is checked against ``rho_item`` of ``pools_summary.csv`` (equal within the six
  significant digits printed there; the script stops otherwise). Negative values are drawn where
  they are: the y axis starts below the smallest one (and below the lowest firearms interval end).

Marker conventions are those of Figures 3 and 4: the method sets shape and colour, automatic or
semi-automatic operation is hollow, false alarms are crosses in the colour of their task. The
visual-inspection point lies almost on Sample B eddy current (1 pt apart at print size); it is
drawn one size larger underneath that square and named with a short leader. The crowded corner
p 0.11-0.34, rho -0.031-0.062 (seven points; the false-call value of sample D, eddy current,
operation not stated, rho -0.05, lies just below it) is outlined and drawn again, enlarged, in an inset
over the empty upper part of the shaded region (same scales, same markers), above the upper end of
the SACADA bar.

Curves (definitions, not results): equal-dispersion lines rho = CV^2 p / (1 - p) with
CV^2 = exp(sigma^2) - 1 and sigma = ln(EF)/1.645 (as in ``r1_psa_example.py``), EF = 2, 5, 10,
drawn only where rho <= 0.6. Reference lines: THERP low 0.05, moderate 1/7, high 0.5.

Run (from ``spike/``):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with matplotlib python -I fig6_rho_vs_p.py --twoway twoway_r1.csv --nde nde_r1.csv --review review_updates.csv --derm derm_r1.csv --pools pools_summary.csv --lowp published_lowp.csv --published published_r1.csv --sacada sacada_r1.csv --handwriting handwriting_r1.csv --out ../figs/fig6_rho_vs_p'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script directory
from fig2_rho_pools import (
    DERM_CELLS,
    FALSE_CALL_SETS,
    FONT,
    FORENSIC_CELLS,
    METHOD_STYLE,
    NDE_PREFIX,
    NDE_SETS,
    PALETTE,
    POOL_NAME_ALIASES,
    VISUAL_KEY,
    VISUAL_LABEL,
)

LOG = logging.getLogger(__name__)

EDGE_DARK = "#333333"
NEUTRAL = "#777777"  # legend colour of the false-alarm cross (as in fig3_item_person.py)
FALSE_ALARM_MARKER = "X"

THERP_REF: list[tuple[float, str]] = [(0.05, "low"), (1.0 / 7.0, "moderate"), (0.5, "high")]
EF_CURVES = [2.0, 5.0, 10.0]
Z95 = 1.645
RHO_MAX = 0.6
Y_MIN = -0.068  # below the lowest end of the firearms intervals (-0.037); kept from the labelled version
P_MIN, P_MAX = 1e-3, 1.0
X_LEFT = 8e-4  # axis starts a little left of 0.001 so the leftmost marker is not cut by the spine
NO_MISS_BELOW = 0.04

FALSE_ALARM_FORENSIC = {("blood", "FalsePrompt_D")}
DERM_FALSE_ALARM = {"fp"}
ID_P_LIMIT = 0.02
ID_EXCLUDE_SUFFIX = "_dropTop1"
MISS, FALSE_ALARM = "miss", "false_alarm"
EXPECTED = {MISS: 19, FALSE_ALARM: 10}
IDENT, RARE_MISS = "identification", "rare_miss"
# handwriting cells drawn (mode of handwriting_r1.csv -> kind of point); make_tables.py reads the keys of this
# dict as text to check that Table 3 prints the same two handwriting rows
HW_POINTS: dict[str, str] = {
    "FN": RARE_MISS,
    "FP": IDENT,
}
RARE_MISS_DOT = 1.5  # marker size of the dot in the middle of the hollow circle of a rare miss
RARE_MISS_LABEL = "Erroneous “not written by” (handwriting)"
FIG_H = 3.48 + 0.13  # figure height, inches: axes box and legend

SIZE_FILLED, SIZE_HOLLOW, SIZE_CROSS = 4.4, 4.8, 5.2
SIZE_UNDER = 6.4  # the visual-inspection pentagon, drawn under the Sample B eddy-current square
# drawing order for points that overlap: higher is on top (default 4)
Z_ORDER = {"visual": 3, "AUA": 6}
# enlarged inset of the crowded corner (seven points; p, rho limits) and its place in the axes
# (axes fraction: x0, y0, width, height), over the empty part of the shaded region
ZOOM_P = (0.11, 0.34)
ZOOM_RHO = (-0.031, 0.062)
# high enough that the published-count bars below it stay clear
ZOOM_AT = (0.115, 0.64, 0.33, 0.28)  # its 0.05 tick label clear of the THERP high line
ZOOM_EDGE = "#555555"

# published counts, another person (Section 4.6): one colour not used elsewhere in this figure
PUB_COLOUR = PALETTE[7]
PUB_MARKER = "D"
SIZE_PUB = 4.2
PUB_LW = 1.0  # as the interval lines of Figure 6
PUB_CAP = 2.0  # half-width of the end caps of the SACADA bounds, points
PUB_ARROW_START = 3.5  # Harris & French lower bound: the arrow starts this many points above the marker
# Kawado 2003 is a lower bound too (first-entry errors are those that any of four verification passes
# revealed): its 95% interval line stays and the same arrow (same length, head, width, colour) starts
# PUB_ARROW_GAP points above the upper end of that interval, so it neither hides the interval nor
# touches the number 1 on the left of the marker
PUB_LOWER_INTERVAL = {"kawado"}
PUB_ARROW_GAP = 1.5
# The shaft of a lower-bound arrow is dashed and its head solid, so that it does not read as an interval
# line (solid): the Harris & French arrow at p 0.0427 runs 1.8 pt right of the bullets interval at
# p 0.0396. The shaft is PUB_ARROW_DASHES dashes of PUB_ARROW_DASH (on, off) points, so it
# starts and ends with a dash; the head ("-|>", head_length 0.4 x mutation_scale) follows. With
# five dashes the arrow is 17.0 pt long, so the Harris shaft also shows above the
# upper end of the bullets interval (12.1 pt above the Harris marker). The length has no meaning.
PUB_ARROW_SCALE = 5.5  # mutation_scale of the head
PUB_ARROW_HEAD = 0.4 * PUB_ARROW_SCALE
PUB_ARROW_DASH = (2.0, 1.2)
PUB_ARROW_DASHES = 5
PUB_ARROW_SHAFT = PUB_ARROW_DASHES * PUB_ARROW_DASH[0] + (PUB_ARROW_DASHES - 1) * PUB_ARROW_DASH[1]
PUB_LABEL_FS = 7.0
# Monson 2023, different examiners: error_mode prefix -> (key suffix, kind). The false identifications
# have no repeat (0 pairs) and an interval that is a short negative stub inside the diamond: drawn as
# points only. Their p has no row in published_lowp.csv, so the cross-file p check covers the false
# eliminations only.
FIREARMS_MODES: dict[str, tuple[str, str]] = {
    "false elimination": ("", "interval"),
    "false identification": ("_fi", "point"),
}
# Each published value is named by a small number next to its marker (the caption says which is
# which), no leaders: key -> (number, side, dx, dy). dx, dy in points from the marker centre (from the
# middle of the bar for SACADA); side "left" sets the right edge of the number at dx, "right" its left
# edge. Near p = 0.04 the Harris & French diamond sits 2 pt right of the bullets bar: its 4 is on the
# left of it, the bullets 3 on the right of its diamond (the EF = 5 curve passes 4 pt right of 4's
# marker). The cartridge-case 3 sits a little low on the left, clear of the EF = 10 curve above it.
PUB_NUMBER: dict[str, tuple[str, str, float, float]] = {
    "kawado": ("1", "left", -3.6, 0.0),
    "sacada": ("2", "right", 3.0, 0.0),
    "firearms_cartridge_cases": ("3", "left", -3.6, -1.2),
    "firearms_bullets": ("3", "right", 3.6, 0.0),
    "firearms_bullets_fi": ("3", "left", -3.2, -3.4),
    "firearms_cartridge_cases_fi": ("3", "right", 3.2, -3.4),
    "harris": ("4", "left", -5.0, 0.0),
}


@dataclass(frozen=True)
class Point:
    """One plotted point.

    Attributes:
        key: Short identifier.
        label: Pool name as in ``pools_summary.csv`` (empty for identification-type cells).
        method: Key into METHOD_STYLE.
        hollow: Hollow marker (automatic or semi-automatic operation, or identification-type cell).
        etype: "miss", "false_alarm", or for the counted-only cells "identification" (erroneous
            identifications, handwriting "written by") and "rare_miss" (handwriting "not written by").
        p: Error rate.
        rho: Item-side dependence coefficient.
        source: Where p and rho come from (for the log).
    """

    key: str
    label: str
    method: str
    hollow: bool
    etype: str
    p: float
    rho: float
    source: str


def _f(x: str) -> float:
    """Parse a CSV number; 'nan' and '' become NaN."""
    return float(x) if x not in ("", "nan") else math.nan


def _rounding_tol(text: str) -> float:
    """Half a unit in the last printed digit of a CSV number, and at least 1e-7."""
    mant = text.lower().split("e")[0]
    exp = int(text.lower().split("e")[1]) if "e" in text.lower() else 0
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    return max(1e-7, 0.5 * 10.0 ** (exp - decimals))


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of dicts.

    Args:
        path: CSV path.

    Returns:
        Rows.
    """
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def forensic_points(path: Path) -> tuple[list[Point], list[Point]]:
    """Five forensic pools and the identification-type cells with p < ID_P_LIMIT.

    Args:
        path: ``twoway_r1.csv``.

    Returns:
        (pool points, identification-type points).

    Raises:
        KeyError: if a pool cell is missing.
    """
    pools: dict[tuple[str, str], Point] = {}
    ident: list[Point] = []
    for r in read_csv(path):
        if r["denom"] != "PRES":
            continue
        key = (r["dataset"], r["mode"])
        p, rho = _f(r["p"]), _f(r["rho"])
        src = f"twoway_r1.csv denom=PRES dataset={key[0]} mode={key[1]} (p, rho)"
        if key in FORENSIC_CELLS:
            et = FALSE_ALARM if key in FALSE_ALARM_FORENSIC else MISS
            pools[key] = Point(f"{key[0]}/{key[1]}", FORENSIC_CELLS[key], "forensic examination", False, et, p, rho,
                               src)
        elif p < ID_P_LIMIT:
            if r["mode"].endswith(ID_EXCLUDE_SUFFIX):
                LOG.info("not plotted (sensitivity row, same pool minus one examiner): %s p=%.6f rho=%.6f", src,
                         p, rho)
                continue
            ident.append(Point(f"{key[0]}/{key[1]}", "", "forensic examination", True, "identification", p, rho,
                               f"{src}; E={r['E']} n_err={r['n_err']}"))
        else:
            LOG.info("not plotted (not one of the pools, p >= %.2f): %s p=%.6f", ID_P_LIMIT, src, p)
    return [pools[k] for k in FORENSIC_CELLS], ident


def handwriting_points(path: Path) -> list[Point]:
    """The two handwriting cells of HW_POINTS (counted only: both error rates below the 4% pool rule).

    Args:
        path: ``handwriting_r1.csv`` (``r1_handwriting.py``).

    Returns:
        Points in the order of HW_POINTS.

    Raises:
        ValueError: if a mode is missing or repeated, or its p is not below NO_MISS_BELOW.
    """
    rows = [r for r in read_csv(path) if r["denom"] == "PRES"]
    pts = []
    for mode, kind in HW_POINTS.items():
        hit = [r for r in rows if r["mode"] == mode]
        if len(hit) != 1:
            raise ValueError(f"handwriting_r1.csv: {len(hit)} rows for mode {mode}, PRES")
        p, rho = _f(hit[0]["p"]), _f(hit[0]["rho"])
        if not p < NO_MISS_BELOW:
            raise ValueError(f"handwriting {mode}: p {p} is not below {NO_MISS_BELOW} (it would be a pool)")
        pts.append(Point(f"hw/{mode}", "", "forensic examination", True, kind, p, rho,
                         f"handwriting_r1.csv denom=PRES mode={mode} (p, rho); E={hit[0]['E']} "
                         f"n_err={hit[0]['n_err']} n_resp={hit[0]['n_resp']}"))
    return pts


def nde_miss_points(path: Path) -> list[Point]:
    """Thirteen inspection miss data sets.

    Args:
        path: ``nde_r1.csv``.

    Returns:
        Points.

    Raises:
        KeyError: if a data set lacks p or rho, or the count is not 13.
    """
    vals: dict[str, dict[str, float]] = {}
    for r in read_csv(path):
        if r["analysis"] == "miss" and r["stat"] in ("p", "rho"):
            vals.setdefault(r["dataset"], {})[r["stat"]] = _f(r["est"])
    pts = []
    for code in sorted(vals):
        label, method, auto = NDE_SETS[code]
        v = vals[code]
        pts.append(Point(code, NDE_PREFIX + label, method, auto, MISS, v["p"], v["rho"],
                         f"nde_r1.csv analysis=miss dataset={code} stat=p, stat=rho (est)"))
    if len(pts) != 13:
        raise KeyError(f"expected 13 miss data sets, found {len(pts)}")
    return pts


def visual_point(path: Path) -> Point:
    """Visual inspection point from review_updates block B.

    Args:
        path: ``review_updates.csv``.

    Returns:
        The point.
    """
    vals = {r["stat"]: _f(r["est"]) for r in read_csv(path) if r["block"] == "B" and r["dataset"] == VISUAL_KEY}
    p, c2 = vals["p"], vals["c2"]
    rho = (c2 - p) / (1 - p)
    return Point("visual", VISUAL_LABEL, "visual", False, MISS, p, rho,
                 f"review_updates.csv block=B dataset={VISUAL_KEY} stat=p, stat=c2 (c2={c2:.6f}); "
                 "rho=(c2-p)/(1-p)")


def derm_points(path: Path) -> list[Point]:
    """Two skin-lesion pools.

    Args:
        path: ``derm_r1.csv``.

    Returns:
        Points in the order of DERM_CELLS.

    Raises:
        KeyError: if a mode is missing.
    """
    found: dict[str, Point] = {}
    for r in read_csv(path):
        if r["denom"] == "PRES" and r["mode"] in DERM_CELLS:
            m = r["mode"]
            found[m] = Point(f"derm_{m}", DERM_CELLS[m], "dermoscopy", False,
                             FALSE_ALARM if m in DERM_FALSE_ALARM else MISS, _f(r["p"]), _f(r["rho"]),
                             f"derm_r1.csv denom=PRES mode={m} (p, rho)")
    return [found[k] for k in DERM_CELLS]


def false_call_points(nde: Path) -> list[Point]:
    """Eight inspection false-call data sets: error rate and uncorrected moment estimate of rho.

    Args:
        nde: ``nde_r1.csv`` (``analysis == false_call``, stats p and rho).

    Returns:
        Points.

    Raises:
        KeyError: if a data set lacks p or rho.
    """
    vals: dict[str, dict[str, float]] = {}
    for r in read_csv(nde):
        if r["analysis"] == "false_call" and r["stat"] in ("p", "rho"):
            vals.setdefault(r["dataset"], {})[r["stat"]] = _f(r["est"])
    pts = []
    for code in FALSE_CALL_SETS:
        label, method, auto = NDE_SETS[code]
        v = vals[code]
        pts.append(Point(f"fc/{code}", NDE_PREFIX + label, method, auto, FALSE_ALARM, v["p"], v["rho"],
                         f"nde_r1.csv analysis=false_call dataset={code} stat=p, stat=rho (est)"))
    return pts


@dataclass(frozen=True)
class PubPoint:
    """One value folded from a published count (another person; Section 4.6).

    Attributes:
        key: Short identifier.
        label: Number printed next to the marker (1 data entry, 2 simulator training, 3 firearms,
            4 medical coding).
        kind: "interval" (point and 95% interval), "point" (point only, interval not drawn), "bounds"
            (lower to upper bound, no point) or "lower" (lower bound: point with an upward arrow).
        p: Error rate.
        rho: Point estimate (the lower bound for "lower"; NaN for "bounds").
        lo: Lower end (interval or bound).
        hi: Upper end (interval or bound; NaN for "lower").
        source: Where the numbers come from (for the log).
    """

    key: str
    label: str
    kind: str
    p: float
    rho: float
    lo: float
    hi: float
    source: str


def published_points(lowp: Path, pairs: Path, sacada: Path) -> list[PubPoint]:
    """Values folded from published counts, another person only.

    Kawado 2003 (another operator) and Harris & French 1980 (lower bound) from ``published_lowp.csv``;
    SACADA: the lower end and p from the public data (``sacada_r1.csv``, set all, weights trial), the
    upper end from Groth 2018 (``published_lowp.csv`` rho upper_bound); Monson 2023 firearms, different
    examiners, false elimination and false identification (bullets, cartridge cases) from
    ``published_r1.csv``.

    Args:
        lowp: ``published_lowp.csv``.
        pairs: ``published_r1.csv``.
        sacada: ``sacada_r1.csv`` (``r1_sacada.py``).

    Returns:
        Points in the order Kawado, SACADA, Harris & French, then the four firearms rows in file order.

    Raises:
        ValueError: if a row is missing or repeated, or the firearms error rates in the two files differ.
    """
    rows = read_csv(lowp)

    def one(source: str, quantity: str, kind: str | None = None) -> dict[str, str]:
        hit = [r for r in rows if r["source"] == source and r["quantity"] == quantity
               and (kind is None or r["kind"] == kind)]
        if len(hit) != 1:
            raise ValueError(f"published_lowp.csv: {len(hit)} rows for {source}/{quantity}/{kind}")
        return hit[0]

    pts: list[PubPoint] = []
    k_p, k_r = one("Kawado 2003", "p"), one("Kawado 2003", "other.rho")
    if "lower bound" not in one("Kawado 2003", "other.c2")["note"]:  # the arrow of PUB_LOWER_INTERVAL
        raise ValueError("published_lowp.csv: Kawado 2003 other.c2 is not marked as a lower bound")
    pts.append(PubPoint("kawado", "1", "interval", _f(k_p["value"]), _f(k_r["value"]), _f(k_r["lo"]),
                        _f(k_r["hi"]), "published_lowp.csv Kawado 2003 p; other.rho (value, lo, hi)"))
    # lower end from the public SACADA data, upper end from Groth's summary
    sac = read_csv(sacada)

    def sac_one(stat: str) -> dict[str, str]:
        hit = [r for r in sac if r["set"] == "all" and r["weights"] == "trial" and r["stat"] == stat]
        if len(hit) != 1:
            raise ValueError(f"sacada_r1.csv: {len(hit)} rows for set=all, weights=trial, stat={stat}")
        return hit[0]

    s_p, s_r = _f(sac_one("p")["est"]), _f(sac_one("rho")["est"])
    g_p = _f(one("Groth 2018", "p")["value"])
    g_hi = one("Groth 2018", "rho", "upper_bound")
    if not s_r < _f(g_hi["value"]):
        raise ValueError(f"SACADA lower end {s_r} is not below Groth's upper bound {g_hi['value']}")
    LOG.info("sacada bar: x = public-data p %.6f (Groth 2018 p %.6f, ratio %.4f, not drawn); lower end %.6f "
             "(public data), upper end %.6f (Groth 2018)", s_p, g_p, s_p / g_p, s_r, _f(g_hi["value"]))
    pts.append(PubPoint("sacada", "2", "bounds", s_p, math.nan, s_r, _f(g_hi["value"]),
                        "sacada_r1.csv set=all weights=trial p, rho (est) [lower end]; published_lowp.csv "
                        "Groth 2018 rho upper_bound [upper end]"))
    h_p, h_r = one("Harris & French 1980", "p"), one("Harris & French 1980", "rho", "lower_bound")
    pts.append(PubPoint("harris", "4", "lower", _f(h_p["value"]), _f(h_r["value"]), _f(h_r["value"]),
                        math.nan, "published_lowp.csv Harris & French 1980 p; rho lower_bound"))

    monson = [r for r in read_csv(pairs) if r["source"] == "Monson 2023" and r["pairing"] == "different"]
    for mode, (suffix, kind) in FIREARMS_MODES.items():
        fire = [r for r in monson if r["error_mode"].startswith(mode)]
        if len(fire) != 2:
            raise ValueError(f"published_r1.csv: {len(fire)} firearms rows (different, {mode}), expected 2")
        for r in fire:
            p = _f(r["p"])
            if kind == "interval":  # the false eliminations: p must equal the published_lowp.csv row
                check = one("Monson 2023", f"{r['domain']}.p")
                if abs(p - _f(check["value"])) > _rounding_tol(check["value"]):
                    raise ValueError(f"{r['domain']}: p {p} in published_r1.csv, {check['value']} in published_lowp.csv")
            pts.append(PubPoint(r["domain"].replace(" ", "_") + suffix, "3", kind, p, _f(r["rho"]), _f(r["rho_lo"]),
                                _f(r["rho_hi"]), f"published_r1.csv Monson 2023 {r['domain']}, different, "
                                f"{r['error_mode']} (p, rho, rho_lo, rho_hi)"))
    return pts


def check_against_summary(points: list[Point], pools: dict[tuple[str, str], str]) -> None:
    """Every pool's rho must equal ``rho_item`` of ``pools_summary.csv`` within its printed digits.

    Args:
        points: The 29 pool points.
        pools: ``pools_summary.csv`` rho_item text keyed by (pool, error_type).

    Raises:
        ValueError: on a mismatch, a pool missing from the summary, or the wrong pool counts.
    """
    for et, n in EXPECTED.items():
        got = sum(1 for pt in points if pt.etype == et)
        if got != n:
            raise ValueError(f"{et}: {got} pools, expected {n}")
    seen = set()
    for pt in points:
        k = (pt.label, pt.etype)
        if k not in pools:
            raise ValueError(f"pool {k} not in pools_summary.csv")
        diff = abs(pt.rho - float(pools[k]))
        if diff > _rounding_tol(pools[k]):
            raise ValueError(f"pool {k}: rho {pt.rho} differs from pools_summary {pools[k]}")
        seen.add(k)
    if seen != set(pools):
        raise ValueError(f"pools_summary.csv rows not plotted: {sorted(set(pools) - seen)}")
    LOG.info("all %d pool coefficients equal rho_item of pools_summary.csv within its 6 significant digits",
             len(points))


def cv2_from_ef(ef: float) -> float:
    """CV^2 of a lognormal with error factor ef, as in r1_psa_example.py.

    Args:
        ef: Error factor (95th percentile / median).

    Returns:
        exp(sigma^2) - 1 with sigma = ln(ef)/1.645.
    """
    s = math.log(ef) / Z95
    return math.expm1(s * s)


def _marker_kw(method: str, hollow: bool, false_alarm: bool = False, size: float | None = None,
               colour: str | None = None) -> dict[str, object]:
    """Marker keyword arguments in the conventions of Figures 2 and 3.

    Args:
        method: Key into METHOD_STYLE.
        hollow: Hollow marker (white face, coloured edge).
        false_alarm: Cross in the method colour (overrides ``hollow``).
        size: Marker size; the default depends on the kind of marker.
        colour: Colour in place of the method colour (legend entries).

    Returns:
        Keyword arguments for ``Axes.plot``.
    """
    col, mk = METHOD_STYLE[method]
    col = colour or col
    if false_alarm:
        return {"marker": FALSE_ALARM_MARKER, "markersize": size or SIZE_CROSS, "markerfacecolor": col,
                "markeredgecolor": "white", "markeredgewidth": 0.4, "linestyle": "none"}
    if hollow:
        return {"marker": mk, "markersize": size or SIZE_HOLLOW, "markerfacecolor": "white", "markeredgecolor": col,
                "markeredgewidth": 1.0, "linestyle": "none"}
    light = col in (PALETTE[3], PALETTE[4])
    return {"marker": mk, "markersize": size or SIZE_FILLED, "markerfacecolor": col,
            "markeredgecolor": EDGE_DARK if light else col, "markeredgewidth": 0.5, "linestyle": "none"}


def _dot_kw(method: str) -> dict[str, object]:
    """The dot in the middle of the hollow circle of a rare miss (handwriting "not written by")."""
    col = METHOD_STYLE[method][0]
    return {"marker": "o", "markersize": RARE_MISS_DOT, "markerfacecolor": col, "markeredgecolor": col,
            "markeredgewidth": 0.0, "linestyle": "none"}


def _plot_point(ax: plt.Axes, pt: Point, size: float | None = None) -> None:
    """One pool or counted-only point; a rare miss gets its dot on top of the hollow circle."""
    z = Z_ORDER.get(pt.key, 4)
    ax.plot([pt.p], [pt.rho], zorder=z, clip_on=False,
            **_marker_kw(pt.method, pt.hollow, pt.etype == FALSE_ALARM, size))
    if pt.etype == RARE_MISS:
        ax.plot([pt.p], [pt.rho], zorder=z + 0.1, clip_on=False, **_dot_kw(pt.method))


def _log_neighbours(fig: plt.Figure, ax: plt.Axes, points: list[Point], pub: list[PubPoint]) -> None:
    """Distance at print size (pt) from each handwriting point to its nearest markers and published intervals.

    Args:
        fig: Figure (dpi).
        ax: Main axes, scales and limits already set.
        points: All pool and counted-only points.
        pub: Published-count values (markers; vertical intervals and bars as segments).
    """
    def at(p: float, y: float) -> np.ndarray:
        return ax.transData.transform((p, y)) * 72.0 / fig.dpi

    for hw in (pt for pt in points if pt.key.startswith("hw/")):
        h = at(hw.p, hw.rho)
        near: list[tuple[float, str]] = []
        for pt in points:
            if pt is not hw:
                near.append((float(np.hypot(*(at(pt.p, pt.rho) - h))), f"marker {pt.key}"))
        for q in pub:
            if not math.isnan(q.rho):
                near.append((float(np.hypot(*(at(q.p, q.rho) - h))), f"marker published {q.key}"))
            if q.kind in ("interval", "bounds"):
                lo, hi = at(q.p, q.lo), at(q.p, q.hi)
                dy = 0.0 if lo[1] <= h[1] <= hi[1] else min(abs(h[1] - lo[1]), abs(h[1] - hi[1]))
                near.append((float(np.hypot(h[0] - lo[0], dy)), f"vertical line published {q.key}"))
        near.sort()
        LOG.info("%s (p %.4f, rho %.4f) at print size: nearest %s", hw.key, hw.p, hw.rho,
                 "; ".join(f"{name} {d:.1f} pt" for d, name in near[:4]))


def _draw_zoom(ax: plt.Axes, points: list[Point]) -> None:
    """Enlarged inset of the crowded corner ZOOM_P x ZOOM_RHO, outlined in the main axes.

    Args:
        ax: Main axes.
        points: All points; those inside the corner are drawn again in the inset.
    """
    p0, p1 = ZOOM_P
    r0, r1 = ZOOM_RHO
    ax.add_patch(matplotlib.patches.Rectangle((p0, r0), p1 - p0, r1 - r0, fill=False, ec=ZOOM_EDGE, lw=0.6,
                                              zorder=7))
    axin = ax.inset_axes(ZOOM_AT, zorder=8)
    axin.set_facecolor("white")
    axin.set_xscale("log")
    axin.set_xlim(p0, p1)
    axin.set_ylim(r0, r1)
    axin.axhline(0.0, color="#d0d0d0", lw=0.5, zorder=1)
    axin.axhline(THERP_REF[0][0], color="#b0b0b0", lw=0.6, zorder=1)
    ps = np.logspace(math.log10(p0), math.log10(p1), 200)
    for ef in EF_CURVES:
        axin.plot(ps, cv2_from_ef(ef) * ps / (1 - ps), color="#555555", lw=0.8, ls=(0, (3.0, 1.5)), zorder=2)
    inside = [pt for pt in points if p0 < pt.p < p1 and r0 < pt.rho < r1]
    for pt in inside:
        axin.plot([pt.p], [pt.rho], zorder=Z_ORDER.get(pt.key, 4),
                  **_marker_kw(pt.method, pt.hollow, pt.etype == FALSE_ALARM))
        if pt.etype == RARE_MISS:
            axin.plot([pt.p], [pt.rho], zorder=Z_ORDER.get(pt.key, 4) + 0.1, **_dot_kw(pt.method))
    LOG.info("inset (p %.2f-%.2f, rho %.3f-%.3f): %s", p0, p1, r0, r1, ", ".join(pt.key for pt in inside))
    axin.set_xticks([0.15, 0.2, 0.3])
    axin.set_xticklabels(["0.15", "0.2", "0.3"])
    axin.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axin.set_yticks([0.0, 0.05])
    axin.set_yticklabels(["0", "0.05"])
    axin.tick_params(labelsize=7, length=2.0, width=0.5, pad=1.5)
    for s in axin.spines.values():
        s.set_edgecolor(ZOOM_EDGE)
        s.set_linewidth(0.6)


def _pub_marker_kw() -> dict[str, object]:
    """Hollow diamond of the published-count points."""
    return {"marker": PUB_MARKER, "markersize": SIZE_PUB, "markerfacecolor": "white",
            "markeredgecolor": PUB_COLOUR, "markeredgewidth": 1.0, "linestyle": "none"}


def _draw_number(ax: plt.Axes, pt: PubPoint, y: float) -> None:
    """Small number next to a published-count marker (PUB_NUMBER), in the marker colour, no leader.

    Args:
        ax: Main axes.
        pt: The point.
        y: Height of the anchor (the marker, or the middle of the SACADA bar).
    """
    num, side, dx, dy = PUB_NUMBER[pt.key]
    if num != pt.label:
        raise ValueError(f"{pt.key}: number {num} in PUB_NUMBER, {pt.label} in the point")
    ax.annotate(num, xy=(pt.p, y), xytext=(dx, dy), textcoords="offset points",
                ha="right" if side == "left" else "left", va="center", fontsize=PUB_LABEL_FS, color=PUB_COLOUR,
                zorder=6)


def _draw_lower_arrow(fig: plt.Figure, ax: plt.Axes, p: float, y: float, start: float) -> float:
    """Upward lower-bound arrow at (p, y): dashed shaft from ``start`` points above y, then a solid head.

    Args:
        fig: Figure (for point offsets).
        ax: Main axes.
        p: Error rate (x).
        y: Height the offsets are measured from (the marker, or the upper end of an interval).
        start: Start of the shaft, points above y.

    Returns:
        The tip of the head, points above y.
    """
    neck = start + PUB_ARROW_SHAFT
    tip = neck + PUB_ARROW_HEAD

    def at(pt: float) -> mtransforms.Transform:
        return mtransforms.offset_copy(ax.transData, fig=fig, x=0.0, y=pt, units="points")

    ax.annotate("", xy=(p, y), xycoords=at(neck), xytext=(p, y), textcoords=at(start),
                arrowprops={"arrowstyle": "-", "lw": PUB_LW, "color": PUB_COLOUR, "linestyle": (0, PUB_ARROW_DASH),
                            "capstyle": "butt", "shrinkA": 0.0, "shrinkB": 0.0}, zorder=5)
    ax.annotate("", xy=(p, y), xycoords=at(tip), xytext=(p, y), textcoords=at(neck),
                arrowprops={"arrowstyle": "-|>", "lw": PUB_LW, "color": PUB_COLOUR, "mutation_scale": PUB_ARROW_SCALE,
                            "shrinkA": 0.0, "shrinkB": 0.0}, zorder=5)
    return tip


def _draw_published(fig: plt.Figure, ax: plt.Axes, pts: list[PubPoint]) -> None:
    """Published counts, another person: intervals, bounds, markers and their small numbers.

    Args:
        fig: Figure (for point offsets).
        ax: Main axes.
        pts: Points from ``published_points``.
    """
    if {pt.key for pt in pts} != set(PUB_NUMBER):
        raise ValueError(f"published points {sorted(pt.key for pt in pts)} do not match PUB_NUMBER")
    for pt in pts:
        if pt.kind not in ("bounds", "interval", "point", "lower"):
            raise ValueError(f"{pt.key}: unknown kind {pt.kind}")
        if pt.kind == "bounds":
            mid = (pt.lo + pt.hi) / 2
            ax.errorbar([pt.p], [mid], yerr=[[(pt.hi - pt.lo) / 2], [(pt.hi - pt.lo) / 2]],
                        fmt="none", ecolor=PUB_COLOUR, elinewidth=PUB_LW, capsize=PUB_CAP, capthick=PUB_LW,
                        zorder=3)
            _draw_number(ax, pt, mid)
            continue
        if pt.kind == "interval":
            ax.plot([pt.p, pt.p], [pt.lo, pt.hi], color=PUB_COLOUR, lw=PUB_LW, solid_capstyle="butt", zorder=3)
            if pt.key in PUB_LOWER_INTERVAL:  # lower bound with an interval: arrow above the interval
                tip = _draw_lower_arrow(fig, ax, pt.p, pt.hi, PUB_ARROW_GAP)
                LOG.info("%s: lower bound, arrow %.1f-%.1f pt above the interval end %.4f (dashed shaft to %.1f)",
                         pt.key, PUB_ARROW_GAP, tip, pt.hi, PUB_ARROW_GAP + PUB_ARROW_SHAFT)
        elif pt.kind == "lower":  # lower bound: upward arrow, under the forensic markers it passes
            tip = _draw_lower_arrow(fig, ax, pt.p, pt.rho, PUB_ARROW_START)
            LOG.info("%s: lower bound, arrow %.1f-%.1f pt above the marker %.4f (dashed shaft to %.1f)", pt.key,
                     PUB_ARROW_START, tip, pt.rho, PUB_ARROW_START + PUB_ARROW_SHAFT)
        ax.plot([pt.p], [pt.rho], zorder=5, clip_on=False, **_pub_marker_kw())
        _draw_number(ax, pt, pt.rho)


def draw(pools: list[Point], ident: list[Point], pub: list[PubPoint], out: Path) -> None:
    """Draw and save the figure as PDF and SVG.

    Args:
        pools: The 29 pool points.
        ident: Identification-type forensic cells (hollow circles).
        pub: Values folded from published counts, another person.
        out: Output path without suffix.
    """
    plt.rcParams.update({**FONT, "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7.5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.width": 0.4,
                         "xtick.minor.size": 1.5})
    # axes box 0.66 x 3.2 in tall, its top margin 0.025 x 3.2 in; the rest of the height is the legend below
    fig_h = FIG_H
    axes_in, top_in = 0.66 * 3.2, 0.025 * 3.2
    fig, ax = plt.subplots(figsize=(3.4, fig_h))
    fig.subplots_adjust(left=0.135, right=0.845, top=1 - top_in / fig_h, bottom=1 - (top_in + axes_in) / fig_h)

    ax.axvspan(X_LEFT, NO_MISS_BELOW, color="#efefef", lw=0, zorder=0)
    ax.text(math.sqrt(X_LEFT * NO_MISS_BELOW), 0.585, "no item pools", ha="center", va="top", fontsize=7,
            color="#555555")
    ax.axhline(0.0, color="#d0d0d0", lw=0.5, zorder=1)
    for y, name in THERP_REF:
        ax.axhline(y, color="#b0b0b0", lw=0.6, zorder=1)
        ax.text(1.02, y, name, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5)

    ps = np.logspace(math.log10(P_MIN), math.log10(P_MAX), 800)[:-1]
    for ef in EF_CURVES:
        cv2 = cv2_from_ef(ef)
        rho = cv2 * ps / (1 - ps)
        keep = rho <= RHO_MAX
        ax.plot(ps[keep], rho[keep], color="#555555", lw=0.8, ls=(0, (3.0, 1.5)), zorder=2)
        y_lab = 0.53
        x_lab = y_lab / (cv2 + y_lab)  # p where the curve reaches y_lab
        ax.text(x_lab / 1.12, y_lab, f"EF = {ef:g}", ha="right", va="center", fontsize=7, color="#333333")
        LOG.info("curve EF=%g: CV^2=%.4f, reaches rho=%.1f at p=%.4f", ef, cv2, RHO_MAX,
                 RHO_MAX / (cv2 + RHO_MAX))

    for pt in pools + ident:
        if not (Y_MIN < pt.rho < RHO_MAX):
            raise ValueError(f"{pt.key}: rho {pt.rho} outside the axis")
        _plot_point(ax, pt, SIZE_UNDER if pt.key == "visual" else None)
    _draw_published(fig, ax, pub)
    _draw_zoom(ax, pools + ident)
    vis = next(pt for pt in pools if pt.key == "visual")
    ax.annotate("visual", xy=(vis.p, vis.rho), xytext=(0.105, 0.205), textcoords="data", ha="right", va="center",
                fontsize=7, arrowprops={"arrowstyle": "-", "lw": 0.45, "color": "#555555", "shrinkA": 1.0,
                                        "shrinkB": 3.4})

    ax.set_xscale("log")
    ax.set_xlim(X_LEFT, P_MAX)
    ax.set_ylim(Y_MIN, RHO_MAX)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1"])
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.set_xlabel("Error rate $p$", fontsize=8)
    ax.set_ylabel(r"Item-side dependence coefficient $\rho$", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    _log_neighbours(fig, ax, pools + ident, pub)

    h: list[object] = []
    for m in ("forensic examination", "eddy current", "ultrasonic", "radiographic", "penetrant", "visual",
              "dermoscopy"):
        h.append(Line2D([], [], label=m.capitalize(), **_marker_kw(m, False)))
    h.append(Line2D([], [], label="Automatic or semi-automatic", **_marker_kw("eddy current", True)))
    h.append(Line2D([], [], label="False alarms (colour as task)",
                    **_marker_kw("eddy current", False, True, colour=NEUTRAL)))
    h.append(Line2D([], [], label="Erroneous identifications (forensic)",
                    **_marker_kw("forensic examination", True)))
    if any(pt.etype == RARE_MISS for pt in ident):  # the handwriting rare miss (hollow circle + dot)
        h.append((Line2D([], [], **_marker_kw("forensic examination", True)),
                  Line2D([], [], **_dot_kw("forensic examination"))))
    h.append(Line2D([], [], label="Published counts (numbered), another person", **_pub_marker_kw()))
    h.append(Line2D([], [], color="#555555", lw=0.8, ls=(0, (3.0, 1.5)),
                    label=r"Equal dispersion, $\rho = \mathrm{CV}^2 p/(1-p)$"))
    labels = [x.get_label() if isinstance(x, Line2D) else RARE_MISS_LABEL for x in h]
    fig.legend(handles=h, labels=labels, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=2, fontsize=7,
               frameon=False, handlelength=2.0, columnspacing=0.8, labelspacing=0.35, handletextpad=0.4)

    out.parent.mkdir(parents=True, exist_ok=True)
    for suf in (".pdf", ".svg"):
        fig.savefig(out.with_suffix(suf))
        LOG.info("wrote %s", out.with_suffix(suf))
    plt.close(fig)


def main() -> None:
    """Parse arguments, read the result files, draw the figure."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--twoway", type=Path, required=True)
    ap.add_argument("--nde", type=Path, required=True)
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--derm", type=Path, required=True)
    ap.add_argument("--pools", type=Path, required=True, help="pools_summary.csv")
    ap.add_argument("--lowp", type=Path, required=True, help="published_lowp.csv")
    ap.add_argument("--published", type=Path, required=True, help="published_r1.csv")
    ap.add_argument("--sacada", type=Path, required=True, help="sacada_r1.csv (r1_sacada.py)")
    ap.add_argument("--handwriting", type=Path, required=True, help="handwriting_r1.csv (r1_handwriting.py)")
    ap.add_argument("--out", type=Path, required=True, help="output path without suffix")
    a = ap.parse_args()

    summary = {(POOL_NAME_ALIASES.get(r["pool"], r["pool"]), r["error_type"]): r["rho_item"]
               for r in read_csv(a.pools)}
    forensic, ident = forensic_points(a.twoway)
    ident += handwriting_points(a.handwriting)
    pools = (forensic + derm_points(a.derm) + nde_miss_points(a.nde) + [visual_point(a.review)]
             + false_call_points(a.nde))
    check_against_summary(pools, summary)
    for pt in pools + ident:
        LOG.info("point %-14s %-15s p=%.6f rho=%+.6f | %s", pt.key, pt.etype, pt.p, pt.rho, pt.source)
    for et in (MISS, FALSE_ALARM):
        sub = [pt for pt in pools if pt.etype == et]
        LOG.info("%s pools: %d; median rho %.4f; p range %.4f-%.4f", et, len(sub),
                 float(np.median([pt.rho for pt in sub])), min(pt.p for pt in sub), max(pt.p for pt in sub))
    LOG.info("counted-only cells: %d (%d identification-type, %d rare miss); p range %.6f-%.6f", len(ident),
             sum(pt.etype == IDENT for pt in ident), sum(pt.etype == RARE_MISS for pt in ident),
             min(pt.p for pt in ident), max(pt.p for pt in ident))
    LOG.info("points drawn: %d pools + %d counted-only cells = %d", len(pools), len(ident),
             len(pools) + len(ident))
    pub = published_points(a.lowp, a.published, a.sacada)
    for q in pub:
        LOG.info("published %-26s %-8s p=%.6f rho=%+.6f lo=%+.6f hi=%+.6f | %s", q.key, q.kind, q.p, q.rho, q.lo,
                 q.hi, q.source)
        if not (Y_MIN < q.lo and (math.isnan(q.hi) or q.hi < RHO_MAX) and X_LEFT < q.p < P_MAX):
            raise ValueError(f"{q.key}: outside the axes")
    draw(pools, ident, pub, a.out)


if __name__ == "__main__":
    main()
