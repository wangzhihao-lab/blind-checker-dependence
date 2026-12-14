"""Figure 8 (file fig6_rho_vs_p): item-side dependence coefficient rho against the error rate p, two panels.

Layout: double column, 504 x 198.7 pt (7.0 x FIG_H in), two panels side by side with a shared y axis (rho from Y_MIN to
Y_MAX = 0.55, y label once on the left, THERP level names once at the right of panel b), panel titles on a
short line above the panels. Legend: the five symbols that appear only in panel b (erroneous identifications,
erroneous "not written by", published counts, 95% interval, lower bound) sit in the empty upper left of panel
b, below the 'high' line (LEGEND_B_TOP); the other ten (the seven methods, automatic, false alarms, equal
dispersion) are in two rows of five columns below the panels. Fonts: ticks 7.5 pt, labels and legends 7 pt,
axis labels and panel titles 8 pt.
  (a) Item pools: the 29 item pools of Figure 3 (19 misses, 10 false alarms), points only, x 0.033-1.
  (b) Rare errors and published counts: the forensic cells too rare for an interval (erroneous
      identifications; handwriting "not written by") and the published counts below 5% with their 95%
      intervals and lower-bound arrows, x 0.0009-0.06. Each published count is named next to it by the task
      of its row in Table 7 (PUB_LABELS); each firearms label names two points, bullets and cartridge cases
      (said in the caption); the false identifications are named to their lower left, the medical-coding
      label starts just left of its arrow so that it stays right of the EF = 10 curve. Positions are data and
      are not moved.
Both panels carry the THERP lines and the equal-dispersion curves. With 1.5 decades on the x axis of panel a the
crowded false-call group has room. Every number is read from a
stored result file; none is written in this script.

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
  * Forensic identification-type cells (hollow circles, panel b): ``twoway_r1.csv``, ``denom == PRES``,
    modes FI, FI_strict, FI_wide (all PRES cells with p < 0.02 except the ``FI_dropTop1``
    sensitivity rows, which repeat the same object pool with one examiner removed).
  * Handwriting comparison, two cells too rare for a pool (panel b): ``handwriting_r1.csv``
    (``r1_handwriting.py``), ``denom == PRES``, modes in HW_POINTS, columns ``p`` and ``rho``; points
    only. FP (erroneous "written by", an identification-type error) is a hollow circle like the
    identification cells. FN (erroneous "not written by") is a miss: the forensic circle, hollow because
    it is counted only, with a dot in the middle; it has its own legend entry. The log prints the distance
    at print size from each to its nearest markers.
  * Published counts, another person (Section 4.6; hollow diamonds in PALETTE[7], the one palette
    colour not used by the other points; panel b), seven values:
      - data entry, Kawado 2003, another operator: ``published_lowp.csv`` rows ``p`` and
        ``other.rho`` (value, lo, hi); point and 95% interval. It is a lower bound (the note of row
        ``other.c2``, checked by the script; the sign >= in Table 7), so the lower-bound arrow is drawn
        above the upper end of the interval, PUB_ARROW_GAP points clear of it;
      - simulator training, SACADA: drawn like the data-entry point. All three numbers come from the public
        SACADA data released by the NRC (``sacada_r1.csv`` of ``r1_sacada.py``, set ``all``, weights
        ``trial``, stats ``p`` and ``rho``, columns ``est``, ``lo``, ``hi``; rho computed at the level of
        contexts, a lower bound for the rho of training elements if crews are rated independently given
        the element). Groth's 2018 bounds are in Table 7 only;
      - medical coding, Harris & French 1980: ``published_lowp.csv`` rows ``p`` and ``rho`` (kind
        lower_bound); the lower bound as a point with an upward arrow ("at least");
      - the lower-bound arrows have a dashed shaft and a solid head, so that they do not read as interval
        lines, which are solid (PUB_ARROW_* constants); the arrow length has no meaning;
      - firearms, Monson 2023, different examiners, false elimination, bullets and cartridge cases:
        ``published_r1.csv`` rows with pairing ``different`` and error_mode starting with ``false
        elimination`` (p, rho, rho_lo, rho_hi); points and intervals. Their p is checked against the
        ``Monson 2023`` p rows of ``published_lowp.csv``. One label below both intervals names them;
      - firearms, Monson 2023, different examiners, false identification, bullets and cartridge cases:
        ``published_r1.csv`` rows with pairing ``different`` and error_mode starting with ``false
        identification`` (p, rho); points only. Neither has a repeated error (0 pairs), rho is about
        -p/(1 - p) and the stored interval (rho_lo, rho_hi) is a negative stub inside the diamond, so it
        is not drawn. ``published_lowp.csv`` has no p row for them, so the cross-file p check does not
        apply. The two diamonds overlap at print size and are named once.
    Same-operator and same-examiner values and the HRA empirical study (its error rate is not low)
    are not drawn.
  Every pool's rho is checked against ``rho_item`` of ``pools_summary.csv`` (equal within the six
  significant digits printed there; the script stops otherwise). Negative values are drawn where
  they are: the y axis starts below the smallest one and leaves room for the firearms labels.

Marker conventions are those of Figures 3 and 4: the method sets shape and colour, automatic or
semi-automatic operation is hollow, false alarms are crosses in the colour of their task. Every marker has a
thin white halo (MARKER_HALO) so that touching markers stay apart. The visual-inspection point lies almost on
Sample B eddy current (2 pt apart at print size); it is drawn on top of that square and named with a short
leader.

Curves (definitions, not results): equal-dispersion lines rho = CV^2 p / (1 - p) with
CV^2 = exp(sigma^2) - 1 and sigma = ln(EF)/1.645 (as in ``r1_psa_example.py``), EF = 2, 5, 10,
computed up to rho = 0.6 and clipped at the top of the axes (Y_MAX); labelled in the strip between the 'high'
line and the top of panel a (EF_LABEL_Y_A) and at their right ends in panel b.
Reference lines: THERP low 0.05, moderate 1/7, high 0.5.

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
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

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
CURVE_COLOUR = "#555555"
CURVE_DASH = (0, (3.0, 1.5))
FALSE_ALARM_MARKER = "X"

THERP_REF: list[tuple[float, str]] = [(0.05, "low"), (1.0 / 7.0, "moderate"), (0.5, "high")]
EF_CURVES = [2.0, 5.0, 10.0]
Z95 = 1.645
RHO_MAX = 0.6  # the equal-dispersion curves are computed up to here (the axis stops at Y_MAX and clips them)
Y_MIN = -0.088  # below the lowest end of the firearms intervals (-0.037), with room for the firearms labels
Y_MAX = 0.55  # above the THERP 'high' line (0.5), with a strip for the curve labels of panel a
Y_TICKS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
EF_LABEL_Y_A = 0.525  # height of the curve labels in panel a: in the strip between 'high' and the top
NO_MISS_BELOW = 0.04  # every item pool has p >= this; the handwriting cells must lie below it

# panels: x range (log scale), ticks, and width in inches; the widths give about the same scale per decade
P_RANGE_A = (0.033, 1.0)
P_RANGE_B = (9e-4, 0.06)
TICKS_A: list[tuple[float, str]] = [(0.05, "0.05"), (0.1, "0.1"), (0.2, "0.2"), (0.5, "0.5"), (1.0, "1")]
TICKS_B: list[tuple[float, str]] = [(0.001, "0.001"), (0.002, "0.002"), (0.005, "0.005"), (0.01, "0.01"),
                                    (0.02, "0.02"), (0.05, "0.05")]
TITLE_A = "(a) Item pools"
TITLE_B = "(b) Rare errors and published counts"
# figure layout in inches: 7.0 in wide (double column, as Figure 3), at most 200 pt tall
FIG_W = 7.0
LEFT_IN, RIGHT_IN, GAP_IN = 0.50, 0.50, 0.17
TOP_IN, AX_H_IN, XLAB_IN, LEGEND_IN = 0.15, 1.92, 0.36, 0.33
FIG_H = TOP_IN + AX_H_IN + XLAB_IN + LEGEND_IN
W_A_IN = 0.43 * (FIG_W - LEFT_IN - RIGHT_IN - GAP_IN)
W_B_IN = FIG_W - LEFT_IN - RIGHT_IN - GAP_IN - W_A_IN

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

SIZE_FILLED, SIZE_HOLLOW, SIZE_CROSS = 4.4, 4.8, 5.2
SIZE_VISUAL = 5.0  # the visual-inspection pentagon, drawn on top of the Sample B eddy-current square
MARKER_HALO = 0.8  # white halo around every marker: stroke this much wider than the marker edge (points)
# drawing order for points that overlap: higher is on top (default 4)
Z_ORDER = {"visual": 6, "AUA": 5}
# leader of the visual-inspection label: text offset from the pentagon, points
VISUAL_TEXT_AT = (-16.0, 13.0)

# published counts, another person (Section 4.6): one colour not used elsewhere in this figure
PUB_COLOUR = PALETTE[7]
PUB_MARKER = "D"
SIZE_PUB = 3.8  # the medical-coding diamond sits about 4.3 pt right of the interval of the bullets point
PUB_LW = 1.0  # as the interval lines of Figure 6
PUB_ARROW_START = 3.5  # Harris & French lower bound: the arrow starts this many points above the marker
# Kawado 2003 and SACADA are lower bounds with an interval: the same arrow starts PUB_ARROW_GAP points above
# the upper end of the interval
PUB_LOWER_INTERVAL = {"kawado", "sacada"}
PUB_ARROW_GAP = 1.5
# The shaft of a lower-bound arrow is dashed and its head solid, so that it does not read as an interval
# line (solid). The shaft is PUB_ARROW_DASHES dashes of PUB_ARROW_DASH (on, off) points, so it starts and
# ends with a dash; the head ("-|>", head_length 0.4 x mutation_scale) follows. The length has no meaning.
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
# Names of the published counts, printed next to them in panel b (the task of the row in Table 7):
# (keys, text, anchor, dx, dy, ha, va). The text without line breaks and without " (2)" must equal the
# label of every point named. Anchors: "marker" the marker; "left" the leftmost marker of the group; "tip"
# the tip of the lower-bound arrow; "below" the lowest of the lower interval ends (or markers) at the
# geometric mean of the p values. dx, dy in points.
PUB_LABELS: list[tuple[tuple[str, ...], str, str, float, float, str, str]] = [
    (("kawado",), "data entry", "marker", -4.5, 0.0, "right", "center"),
    (("sacada",), "simulator training", "tip", 0.0, 1.2, "center", "bottom"),
    (("harris",), "medical\ncoding", "tip", -2.0, 1.2, "left", "bottom"),  # right of the EF = 10 curve
    (("firearms_cartridge_cases", "firearms_bullets"), "firearms, false elimination", "below", 0.0, -2.5,
     "center", "top"),
    (("firearms_bullets_fi", "firearms_cartridge_cases_fi"), "firearms, false\nidentification", "left",
     -4.0, -9.5, "right", "center"),
]
LEADER_LW, LEADER_COLOUR = 0.45, "#555555"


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
        label: Name printed next to the marker in panel b (the task of its row in Table 7; PUB_LABELS
            places it).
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
        raise ValueError("published_lowp.csv: Kawado 2003 other.c2 is no longer marked as a lower bound")
    pts.append(PubPoint("kawado", "data entry", "interval", _f(k_p["value"]), _f(k_r["value"]), _f(k_r["lo"]),
                        _f(k_r["hi"]), "published_lowp.csv Kawado 2003 p; other.rho (value, lo, hi)"))
    # lower end from the public SACADA data, upper end from Groth's summary
    sac = read_csv(sacada)

    def sac_one(stat: str) -> dict[str, str]:
        hit = [r for r in sac if r["set"] == "all" and r["weights"] == "trial" and r["stat"] == stat]
        if len(hit) != 1:
            raise ValueError(f"sacada_r1.csv: {len(hit)} rows for set=all, weights=trial, stat={stat}")
        return hit[0]

    s_rho = sac_one("rho")
    s_p, s_r, s_lo, s_hi = _f(sac_one("p")["est"]), _f(s_rho["est"]), _f(s_rho["lo"]), _f(s_rho["hi"])
    if not s_lo < s_r < s_hi:
        raise ValueError(f"SACADA interval ({s_lo}, {s_hi}) does not contain the estimate {s_r}")
    LOG.info("sacada: p %.6f, lower bound %.6f with 95%% interval %.6f-%.6f (public data, contexts resampled)",
             s_p, s_r, s_lo, s_hi)
    pts.append(PubPoint("sacada", "simulator training", "interval", s_p, s_r, s_lo, s_hi,
                        "sacada_r1.csv set=all weights=trial p (est), rho (est, lo, hi); lower bound"))
    h_p, h_r = one("Harris & French 1980", "p"), one("Harris & French 1980", "rho", "lower_bound")
    pts.append(PubPoint("harris", "medical coding", "lower", _f(h_p["value"]), _f(h_r["value"]), _f(h_r["value"]),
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
            pts.append(PubPoint(r["domain"].replace(" ", "_") + suffix, f"firearms, {mode}", kind, p, _f(r["rho"]),
                                _f(r["rho_lo"]), _f(r["rho_hi"]), f"published_r1.csv Monson 2023 {r['domain']}, "
                                f"different, {r['error_mode']} (p, rho, rho_lo, rho_hi)"))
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


def _halo(mew: float) -> list[patheffects.AbstractPathEffect]:
    """Thin white halo around a marker whose edge is ``mew`` points wide (MARKER_HALO points wider in all)."""
    return [patheffects.withStroke(linewidth=mew + MARKER_HALO, foreground="white")]


def _plot_point(ax: plt.Axes, pt: Point, size: float | None = None) -> None:
    """One pool or counted-only point with a white halo; a rare miss gets its dot on top of the hollow circle."""
    z = Z_ORDER.get(pt.key, 4)
    kw = _marker_kw(pt.method, pt.hollow, pt.etype == FALSE_ALARM, size)
    ax.plot([pt.p], [pt.rho], zorder=z, clip_on=False, path_effects=_halo(float(kw["markeredgewidth"])), **kw)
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


def _pub_marker_kw() -> dict[str, object]:
    """Hollow diamond of the published-count points."""
    return {"marker": PUB_MARKER, "markersize": SIZE_PUB, "markerfacecolor": "white",
            "markeredgecolor": PUB_COLOUR, "markeredgewidth": 1.0, "linestyle": "none"}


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


def _draw_published(fig: plt.Figure, ax: plt.Axes, pts: list[PubPoint]) -> dict[str, tuple[float, float]]:
    """Published counts, another person: intervals, lower-bound arrows and markers (panel b).

    Args:
        fig: Figure (for point offsets).
        ax: Panel b.
        pts: Points from ``published_points``.

    Returns:
        For each lower bound: key -> (height the arrow offsets are measured from, tip of the arrow in points
        above that height).

    Raises:
        ValueError: on an unknown kind of point.
    """
    tips: dict[str, tuple[float, float]] = {}
    for pt in pts:
        if pt.kind not in ("interval", "point", "lower"):
            raise ValueError(f"{pt.key}: unknown kind {pt.kind}")
        if pt.kind == "interval":
            ax.plot([pt.p, pt.p], [pt.lo, pt.hi], color=PUB_COLOUR, lw=PUB_LW, solid_capstyle="butt", zorder=3)
            if pt.key in PUB_LOWER_INTERVAL:  # lower bound with an interval: arrow above the interval
                tip = _draw_lower_arrow(fig, ax, pt.p, pt.hi, PUB_ARROW_GAP)
                tips[pt.key] = (pt.hi, tip)
                LOG.info("%s: lower bound, arrow %.1f-%.1f pt above the interval end %.4f (dashed shaft to %.1f)",
                         pt.key, PUB_ARROW_GAP, tip, pt.hi, PUB_ARROW_GAP + PUB_ARROW_SHAFT)
        elif pt.kind == "lower":  # lower bound: upward arrow above the marker
            tip = _draw_lower_arrow(fig, ax, pt.p, pt.rho, PUB_ARROW_START)
            tips[pt.key] = (pt.rho, tip)
            LOG.info("%s: lower bound, arrow %.1f-%.1f pt above the marker %.4f (dashed shaft to %.1f)", pt.key,
                     PUB_ARROW_START, tip, pt.rho, PUB_ARROW_START + PUB_ARROW_SHAFT)
        kw = _pub_marker_kw()
        ax.plot([pt.p], [pt.rho], zorder=5, clip_on=False, path_effects=_halo(float(kw["markeredgewidth"])), **kw)
    return tips


def _draw_pub_labels(ax: plt.Axes, pts: list[PubPoint], tips: dict[str, tuple[float, float]]) -> None:
    """Name every published count next to it (PUB_LABELS), in the marker colour.

    Args:
        ax: Panel b.
        pts: Points from ``published_points``.
        tips: Arrow tips from ``_draw_published``.

    Raises:
        ValueError: if PUB_LABELS does not name every point exactly once, a printed name differs from the
            label of a point, or an anchor is unknown.
    """
    by_key = {pt.key: pt for pt in pts}
    named = sorted(k for keys, *_ in PUB_LABELS for k in keys)
    if named != sorted(by_key):
        raise ValueError(f"PUB_LABELS names {named}, the published points are {sorted(by_key)}")
    for keys, text, anchor, dx, dy, ha, va in PUB_LABELS:
        group = [by_key[k] for k in keys]
        plain = text.replace("\n", " ").replace(" (2)", "")
        for q in group:
            if q.label != plain:
                raise ValueError(f"{q.key}: label {q.label!r}, PUB_LABELS prints {text!r}")
        if anchor == "marker" and len(group) == 1:
            xy, off = (group[0].p, group[0].rho), (dx, dy)
        elif anchor == "left":
            first = min(group, key=lambda q: q.p)
            xy, off = (first.p, first.rho), (dx, dy)
        elif anchor == "tip" and len(group) == 1:
            base, tip = tips[group[0].key]
            xy, off = (group[0].p, base), (dx, tip + dy)
        elif anchor == "below":
            x = math.exp(sum(math.log(q.p) for q in group) / len(group))
            xy, off = (x, min(q.lo if q.kind == "interval" else q.rho for q in group)), (dx, dy)
        else:
            raise ValueError(f"{keys}: anchor {anchor} with {len(group)} points")
        ax.annotate(text, xy=xy, xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=PUB_LABEL_FS,
                    color=PUB_COLOUR, linespacing=1.0, multialignment="center", zorder=6)


def _decorate(ax: plt.Axes, p_range: tuple[float, float], ticks: list[tuple[float, str]]) -> None:
    """Zero line, THERP lines and equal-dispersion curves over the x range of a panel; scale, ticks, spines.

    Args:
        ax: Panel.
        p_range: x limits.
        ticks: Labelled x ticks (value, text).
    """
    ax.axhline(0.0, color="#d0d0d0", lw=0.5, zorder=1)
    for y, _ in THERP_REF:
        ax.axhline(y, color="#b0b0b0", lw=0.6, zorder=1)
    ps = np.logspace(math.log10(p_range[0]), math.log10(p_range[1]), 600)
    ps = ps[ps < 1.0]
    for ef in EF_CURVES:
        rho = cv2_from_ef(ef) * ps / (1 - ps)
        keep = rho <= RHO_MAX
        ax.plot(ps[keep], rho[keep], color=CURVE_COLOUR, lw=0.8, ls=CURVE_DASH, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(*p_range)
    ax.set_xticks([t for t, _ in ticks])
    ax.set_xticklabels([lab for _, lab in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Error rate $p$", fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _check_range(name: str, p: float, lo: float, hi: float, p_range: tuple[float, float]) -> None:
    """Stop if a point, interval or bound lies outside the panel it is drawn in."""
    if not (p_range[0] < p < p_range[1] and Y_MIN < lo and (math.isnan(hi) or hi < Y_MAX)):
        raise ValueError(f"{name}: p {p}, rho {lo}-{hi} outside the panel {p_range} x ({Y_MIN}, {Y_MAX})")


def _draw_panel_a(ax: plt.Axes, pools: list[Point]) -> None:
    """Panel a: the item pools, the visual-inspection label and the curve labels above the 'high' line."""
    for pt in pools:
        _check_range(pt.key, pt.p, pt.rho, pt.rho, P_RANGE_A)
        _plot_point(ax, pt, SIZE_VISUAL if pt.key == "visual" else None)
    vis = next(pt for pt in pools if pt.key == "visual")
    ax.annotate("visual", xy=(vis.p, vis.rho), xytext=VISUAL_TEXT_AT, textcoords="offset points", ha="right",
                va="center", fontsize=7, arrowprops={"arrowstyle": "-", "lw": LEADER_LW, "color": LEADER_COLOUR,
                                                     "shrinkA": 1.0, "shrinkB": 3.6})
    y_lab = EF_LABEL_Y_A
    for ef in EF_CURVES:
        cv2 = cv2_from_ef(ef)
        x_lab = y_lab / (cv2 + y_lab)  # p where the curve reaches y_lab
        ax.text(x_lab / 1.12, y_lab, f"EF = {ef:g}", ha="right", va="center", fontsize=7, color="#333333")
        LOG.info("curve EF=%g: CV^2=%.4f, reaches rho=%.1f at p=%.4f", ef, cv2, RHO_MAX, RHO_MAX / (cv2 + RHO_MAX))
    ax.set_title(TITLE_A, loc="left", fontsize=8, pad=2)


def _draw_panel_b(fig: plt.Figure, ax: plt.Axes, ident: list[Point], pub: list[PubPoint]) -> None:
    """Panel b: rare forensic errors, published counts and their names; curve and THERP names at the right."""
    for pt in ident:
        _check_range(pt.key, pt.p, pt.rho, pt.rho, P_RANGE_B)
        _plot_point(ax, pt)
    for q in pub:
        _check_range(q.key, q.p, q.lo, q.hi, P_RANGE_B)
    tips = _draw_published(fig, ax, pub)
    _draw_pub_labels(ax, pub, tips)
    p1 = P_RANGE_B[1]
    for ef in EF_CURVES:  # each curve leaves the panel at its right edge, below RHO_MAX
        ax.text(1.02, cv2_from_ef(ef) * p1 / (1 - p1), f"EF = {ef:g}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=7, color="#333333")
    for y, name in THERP_REF:
        ax.text(1.02, y, name, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5)
    ax.tick_params(labelleft=False)
    ax.set_title(TITLE_B, loc="left", fontsize=8, pad=2)


class _LowerBoundHandler(HandlerBase):
    """Legend key of a lower bound: a vertical dashed shaft with a solid head, as in panel b."""

    def create_artists(self, legend: object, orig_handle: object, xdescent: float, ydescent: float, width: float,
                       height: float, fontsize: float, trans: mtransforms.Transform) -> list[object]:
        """Shaft of two dashes and the head, centred in the key box (units: points)."""
        x = 0.5 * width - xdescent
        shaft = 2 * PUB_ARROW_DASH[0] + PUB_ARROW_DASH[1]
        y0 = 0.5 * height - ydescent - 0.5 * (shaft + PUB_ARROW_HEAD)
        neck = y0 + shaft
        half = 0.2 * PUB_ARROW_SCALE  # half-width of the "-|>" head (head_width 0.2 x mutation_scale)
        line = Line2D([x, x], [y0, neck], color=PUB_COLOUR, lw=PUB_LW, linestyle=(0, PUB_ARROW_DASH),
                      dash_capstyle="butt", transform=trans)
        head = Polygon([[x - half, neck], [x + half, neck], [x, neck + PUB_ARROW_HEAD]], closed=True,
                       facecolor=PUB_COLOUR, edgecolor=PUB_COLOUR, lw=0.5, transform=trans)
        return [line, head]


LEGEND_B_TOP = 0.485  # top of the legend inside panel b (rho), just below the THERP 'high' line


def _legend(fig: plt.Figure, ax_b: plt.Axes, ident: list[Point]) -> None:
    """Two legends: the symbols of panel b only in its empty upper left, the rest in two rows below both panels.

    Args:
        fig: Figure.
        ax_b: Panel b (limits set).
        ident: Counted-only points (the rare-miss entry is shown only if there is one).
    """
    hb: list[object] = [Line2D([], [], label="Erroneous identifications (forensic)",
                               **_marker_kw("forensic examination", True))]
    if any(pt.etype == RARE_MISS for pt in ident):  # the handwriting rare miss (hollow circle + dot)
        hb.append((Line2D([], [], **_marker_kw("forensic examination", True)),
                   Line2D([], [], **_dot_kw("forensic examination"))))
    hb.append(Line2D([], [], label="Published counts, another person", **_pub_marker_kw()))
    hb.append(Line2D([], [], label="95% interval", color=PUB_COLOUR, marker="|", markersize=8.0,
                     markeredgewidth=PUB_LW, linestyle="none"))
    lower = Line2D([], [], label="Lower bound")
    hb.append(lower)
    labels_b = [x.get_label() if isinstance(x, Line2D) else RARE_MISS_LABEL for x in hb]
    y0, y1 = ax_b.get_ylim()
    ax_b.legend(handles=hb, labels=labels_b, loc="upper left", bbox_to_anchor=(0.0, (LEGEND_B_TOP - y0) / (y1 - y0)),
                fontsize=7, frameon=False, handlelength=2.0, labelspacing=0.35, handletextpad=0.4, borderpad=0.0,
                borderaxespad=0.0, handler_map={lower: _LowerBoundHandler()})

    h: list[object] = []
    for m in ("forensic examination", "eddy current", "ultrasonic", "radiographic", "penetrant", "visual",
              "dermoscopy"):
        h.append(Line2D([], [], label=m.capitalize(), **_marker_kw(m, False)))
    h.append(Line2D([], [], label="Automatic or semi-automatic", **_marker_kw("eddy current", True)))
    h.append(Line2D([], [], label="False alarms (colour as task)",
                    **_marker_kw("eddy current", False, True, colour=NEUTRAL)))
    # the square is the character U+00B2, not a mathtext superscript: a superscript would be set at 70% of 7 pt
    h.append(Line2D([], [], color=CURVE_COLOUR, lw=0.8, ls=CURVE_DASH,
                    label=r"Equal dispersion, $\rho = \mathrm{CV}² p/(1-p)$"))
    fig.legend(handles=h, loc="lower left", ncol=5, fontsize=7, frameon=False,
               bbox_to_anchor=(0.2 * LEFT_IN / FIG_W, 0.01, 1 - 0.2 * LEFT_IN / FIG_W - 0.01, LEGEND_IN / FIG_H),
               mode="expand", handlelength=2.0, labelspacing=0.35, handletextpad=0.4, borderpad=0.2,
               borderaxespad=0.0)


def draw(pools: list[Point], ident: list[Point], pub: list[PubPoint], out: Path) -> None:
    """Draw and save the figure as PDF and SVG.

    Args:
        pools: The 29 pool points (panel a).
        ident: Counted-only forensic cells: erroneous identifications and the handwriting cells (panel b).
        pub: Values folded from published counts, another person (panel b).
        out: Output path without suffix.
    """
    plt.rcParams.update({**FONT, "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7.5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.width": 0.4,
                         "xtick.minor.size": 1.5})
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    bottom, height = (XLAB_IN + LEGEND_IN) / FIG_H, AX_H_IN / FIG_H
    ax_a = fig.add_axes((LEFT_IN / FIG_W, bottom, W_A_IN / FIG_W, height))
    ax_b = fig.add_axes(((LEFT_IN + W_A_IN + GAP_IN) / FIG_W, bottom, W_B_IN / FIG_W, height), sharey=ax_a)
    _decorate(ax_a, P_RANGE_A, TICKS_A)
    _decorate(ax_b, P_RANGE_B, TICKS_B)
    ax_a.set_ylim(Y_MIN, Y_MAX)
    ax_a.set_yticks(Y_TICKS)
    ax_a.set_ylabel(r"Item-side dependence coefficient $\rho$", fontsize=8)
    _draw_panel_a(ax_a, pools)
    _draw_panel_b(fig, ax_b, ident, pub)
    for ax, (p0, p1) in ((ax_a, P_RANGE_A), (ax_b, P_RANGE_B)):
        w_pt = ax.get_position().width * FIG_W * 72.0
        LOG.info("panel %s: %.1f pt wide, %.1f pt per decade of p", "a" if ax is ax_a else "b", w_pt,
                 w_pt / math.log10(p1 / p0))
    _log_neighbours(fig, ax_b, ident, pub)
    _legend(fig, ax_b, ident)

    out.parent.mkdir(parents=True, exist_ok=True)
    for suf in (".pdf", ".svg"):
        fig.savefig(out.with_suffix(suf))
        LOG.info("wrote %s (%.1f x %.1f pt)", out.with_suffix(suf), FIG_W * 72.0, FIG_H * 72.0)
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
    draw(pools, ident, pub, a.out)


if __name__ == "__main__":
    main()
