"""Figure 4 (file fig3_item_person): item-side against person-side dependence coefficient of each object pool, misses and false alarms.

Layout: two panels side by side, 504 x
207.4 pt (7.0 x 2.88 in, double column, as fig2_rho_pools.py; FIG_W, AX_H and the margins below), each
panel 230.4 x 155.5 pt: (a) misses, (b) false alarms, with the same axis ranges (X_LIM, Y_LIM) and scales
in both. The aspect is not equal (the panels fill the width), so the equal-coefficient line rises at
about 35 degrees on the page. (b) shares the item axis of (a): tick marks without tick labels, and a narrow
gap. The panel titles sit inside the axes at the upper left. Each panel has the dashed line of equal
coefficients and the two region labels set along it, "errors tied to the item" above and "errors tied to
the person" below, offset at right angles to the line as drawn. One legend in two rows (ncol 5) spanning
the panels sits under them; it lists every symbol and line drawn. Font sizes: ticks 7.5 pt, axis labels
and panel titles 8 pt, point, group and region labels and the legend 7 pt.

Pools drawn: every pool with both coefficients and more than PERSONS_MIN (10) people. The person count is
``n_persons_ge3`` (people with at least three answers in the pool, the ones that enter the person-side
moment) where the result file has it, else ``n_persons`` (dermoscopy: all 40 readers judged every lesion).
With the cell matrix of the Air Force report every pool except the visual inspection one has a
person side; the rule leaves out the semi-automatic ultrasonic misses of sample A (4 inspectors) and the
false calls of sample D, eddy current, operation not stated (9 inspectors), so 26 pools are drawn:
5 forensic, 2 dermoscopy and 19 aircraft inspection pools (12 misses, 7 false calls). Panel (a) holds the
17 miss pools, panel (b) the 9 false-alarm pools. The script stops if the rule applied to the data does not
give the inspection pools listed in NDE_MISS and NDE_FALSE (``r1_pools_summary.py`` reads those two tables
to mark the pools drawn here).

Points (all numbers read from stored result files, none written in this script):
  * Forensic examination, 5 cells (bloodstain ``FalsePrompt_D``, a definitive answer on a false
    prompt, is a false alarm and drawn as a cross; the other four are misses): ``twoway_r1.csv``,
    ``denom == PRES``;
    item side ``rho`` with ``rho_twoway_lo``/``rho_twoway_hi``; person side ``rho_person``
    with ``rho_person_twoway_lo``/``rho_person_twoway_hi`` (two-way bootstrap, 95%).
  * Aircraft inspection (the 1978 Air Force report, cell matrix): ``nde_twoway_r1.csv``, ``mode ==
    miss`` (missed cracks) and ``mode == false_call`` (calls at sites where teardown confirmed no
    crack; crosses); item side ``rho`` (the uncorrected moment estimate) with ``rho_twoway_lo``/
    ``rho_twoway_hi``, person side ``rho_person`` with ``rho_person_twoway_lo``/
    ``rho_person_twoway_hi`` (flaw x inspector two-way bootstrap, 95%).
  * Dermoscopy (Kurvers et al. 2016), missed melanoma and false positive on a
    non-melanoma lesion: ``derm_r1.csv``, ``denom == PRES``, ``mode`` in (miss, fp); item side
    ``rho`` with ``rho_twoway_lo``/``rho_twoway_hi``, person side ``rho_person`` with
    ``rho_person_twoway_lo``/``rho_person_twoway_hi`` (two-way bootstrap, 95%).

Drawing: the 95% two-way intervals are thin light-grey lines (INTERVAL_GREY, INTERVAL_LW) under the markers. The axis
ranges fit the points, not the intervals (the person axis runs from -0.12, to leave room for the labels of the
forensic points left of them, to 0.46, for the label of ultrasonic sample C); an interval that passes an axis
limit is cut there and ends in a small outward arrow head, as in fig2_rho_pools.py (each such end is logged).
Markers are drawn on top with thin white edges (the two light task colours keep the dark edge they have in
fig2_rho_pools.py). Positions are the data and are never jittered; where two markers coincide the shape with
the smaller area is drawn on top (MARKER_RANK), so the ultrasonic triangle of sample F stays visible on the
eddy-current square of sample B, overhead (0.002 apart). False alarms are crosses in the colour of their task
(the legend shows the cross in grey); misses under automatic operation are hollow, as in fig2_rho_pools.py and
fig6_rho_vs_p.py. Points are labelled directly with short names and thin leaders (LABELS); the labels are
plain text drawn over the light interval lines (no white halo or box, which would turn them into outlines or
hide interval ends); the seven inspection false-call crosses share one group label without a leader. The
script stops if a label, a region label, a panel title or a leader touches a marker, another label or leader,
the equal-coefficient line or the axes edge (CLEAR_PAD_PT clear); crossings of interval lines are logged only.
With ``--no-strict`` it reports such clashes and still writes the figure (for moving labels).

Run (from ``spike/``):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with matplotlib python -I fig3_item_person.py --twoway twoway_r1.csv --ndetwoway nde_twoway_r1.csv --derm derm_r1.csv --out ../figs/fig3_item_person'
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
import matplotlib.pyplot as plt
import matplotlib.text
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation

LOG = logging.getLogger(__name__)

FONT = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
}
PALETTE = ["#332288", "#117733", "#44AA99", "#88CCEE", "#DDCC77", "#CC6677", "#AA4499", "#882255"]

# same colours and shapes as fig2_rho_pools.py
METHOD_STYLE: dict[str, tuple[str, str]] = {
    "forensic examination": (PALETTE[0], "o"),
    "eddy current": (PALETTE[1], "s"),
    "ultrasonic": (PALETTE[2], "^"),
    "radiographic": (PALETTE[3], "D"),
    "penetrant": (PALETTE[4], "v"),
    "dermoscopy": (PALETTE[6], "h"),
}
FALSE_CALL_MARKER = "X"

# pools drawn: more than this many people (n_persons_ge3, or n_persons where there is no such column)
PERSONS_MIN = 10

# forensic cells: (dataset, mode) -> (key, false_call)
FORENSIC_CELLS: dict[tuple[str, str], tuple[str, bool]] = {
    ("fbi", "FE"): ("fbi2011", False),
    ("latent2025", "FE"): ("latent2025", False),
    ("footwear", "FE_strict"): ("footwear", False),
    ("blood", "FalsePrompt_D"): ("bloodD", True),  # false prompt answered definitive: a false alarm
    ("blood", "TruePrompt_E"): ("bloodE", False),
}
# inspection data sets: code -> (method, automatic or semi-automatic)
NDE_SETS: dict[str, tuple[str, bool]] = {
    "AET": ("eddy current", False),
    "AUT": ("ultrasonic", False),
    "AUA": ("ultrasonic", True),
    "BET": ("eddy current", False),
    "BEO": ("eddy current", False),
    "BRT": ("radiographic", False),
    "CUT": ("ultrasonic", False),
    "CPT": ("penetrant", False),
    "EEH": ("eddy current", False),
    "EEA": ("eddy current", True),
    "FEH": ("eddy current", False),
    "FEA": ("eddy current", True),
    "FUT": ("ultrasonic", False),
    "D-UT": ("ultrasonic", False),
    "D-EH": ("eddy current", False),
    "D-EX": ("eddy current", False),
}
# inspection pools with more than PERSONS_MIN inspectors (n_persons_ge3 of nde_twoway_r1.csv), as the rule
# gives them on the cell matrix; the script checks the rule against these lists. Left out: AUA misses
# (4 inspectors) and D-EX false calls (9). r1_pools_summary.py reads both lists.
NDE_MISS: tuple[str, ...] = ("AET", "AUT", "BET", "BEO", "BRT", "CUT", "CPT", "EEH", "EEA", "FEH", "FEA", "FUT")
NDE_FALSE: tuple[str, ...] = ("D-UT", "D-EH", "EEH", "EEA", "FEH", "FEA", "FUT")
# skin-lesion cells: mode -> (key, false_call)
DERM_CELLS: dict[str, tuple[str, bool]] = {
    "miss": ("derm_miss", False),
    "fp": ("derm_fp", True),
}


@dataclass(frozen=True)
class Point:
    """One object pool.

    Attributes:
        key: Short identifier (inspection: the data set code for misses, ``fc/<code>`` for false calls).
        method: Key into METHOD_STYLE.
        false_call: True for false-alarm pools (drawn with a cross).
        x: Person-side rho.
        x_lo: Lower end of its interval.
        x_hi: Upper end of its interval.
        y: Item-side rho.
        y_lo: Lower end of its interval.
        y_hi: Upper end of its interval.
        n_persons: People counted for the PERSONS_MIN rule.
        hollow: Hollow marker (automatic or semi-automatic operation; misses only).
    """

    key: str
    method: str
    false_call: bool
    x: float
    x_lo: float
    x_hi: float
    y: float
    y_lo: float
    y_hi: float
    n_persons: int
    hollow: bool = False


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


def _sides(r: dict[str, str]) -> tuple[float, float, float, float, float, float]:
    """(person rho, lo, hi, item rho, lo, hi) of a two-way result row."""
    return (_f(r["rho_person"]), _f(r["rho_person_twoway_lo"]), _f(r["rho_person_twoway_hi"]),
            _f(r["rho"]), _f(r["rho_twoway_lo"]), _f(r["rho_twoway_hi"]))


def forensic_points(path: Path) -> list[Point]:
    """Five forensic cells (four misses, one false alarm), both sides with two-way bootstrap intervals.

    Args:
        path: ``twoway_r1.csv``.

    Returns:
        Points.

    Raises:
        KeyError: if a cell is missing.
    """
    out: dict[str, Point] = {}
    for r in read_csv(path):
        key = (r["dataset"], r["mode"])
        if r["denom"] == "PRES" and key in FORENSIC_CELLS:
            k, fc = FORENSIC_CELLS[key]
            out[k] = Point(k, "forensic examination", fc, *_sides(r), int(r["n_persons_ge3"]))
    return [out[k] for k, _ in FORENSIC_CELLS.values()]


def nde_points(path: Path) -> list[Point]:
    """All 21 inspection pools (13 misses, 8 false calls), both sides with two-way bootstrap intervals.

    Args:
        path: ``nde_twoway_r1.csv``.

    Returns:
        Points in file order.

    Raises:
        ValueError: if a mode is unknown or the counts are not 13 and 8.
    """
    out: list[Point] = []
    for r in read_csv(path):
        code, mode = r["dataset"], r["mode"]
        if mode not in ("miss", "false_call"):
            raise ValueError(f"{path}: unknown mode {mode!r} for {code}")
        method, auto = NDE_SETS[code]
        fc = mode == "false_call"
        out.append(Point(f"fc/{code}" if fc else code, method, fc, *_sides(r), int(r["n_persons_ge3"]),
                         auto and not fc))
    n_fc = sum(p.false_call for p in out)
    if (len(out) - n_fc, n_fc) != (13, 8):
        raise ValueError(f"{path}: {len(out) - n_fc} misses and {n_fc} false calls, expected 13 and 8")
    return out


def derm_points(path: Path) -> list[Point]:
    """Two skin-lesion cells, both sides with two-way bootstrap intervals.

    Args:
        path: ``derm_r1.csv``.

    Returns:
        Points in the order of DERM_CELLS.

    Raises:
        KeyError: if a cell is missing.
    """
    out: dict[str, Point] = {}
    for r in read_csv(path):
        if r["denom"] == "PRES" and r["mode"] in DERM_CELLS:
            k, fc = DERM_CELLS[r["mode"]]
            out[k] = Point(k, "dermoscopy", fc, *_sides(r), int(r["n_persons"]))
    return [out[k] for k, _ in DERM_CELLS.values()]


def select(points: list[Point]) -> list[Point]:
    """Pools with more than PERSONS_MIN people, checked against NDE_MISS and NDE_FALSE.

    Args:
        points: Every pool with both coefficients.

    Returns:
        The pools to draw, in input order.

    Raises:
        ValueError: if a drawn pool lacks a coefficient, or the inspection pools kept by the rule differ
            from NDE_MISS / NDE_FALSE.
    """
    keep = [p for p in points if p.n_persons > PERSONS_MIN]
    for p in points:
        LOG.info("%-11s people %4d -> %s", p.key, p.n_persons, "drawn" if p in keep else "left out")
    bad = [p.key for p in keep if any(math.isnan(v) for v in (p.x, p.x_lo, p.x_hi, p.y, p.y_lo, p.y_hi))]
    if bad:
        raise ValueError(f"pools to draw without both coefficients and intervals: {bad}")
    want = set(NDE_MISS) | {f"fc/{c}" for c in NDE_FALSE}
    got = {p.key for p in keep if p.method not in ("forensic examination", "dermoscopy")}
    if got != want:
        raise ValueError(f"inspection pools with more than {PERSONS_MIN} people {sorted(got)} differ from "
                         f"NDE_MISS / NDE_FALSE {sorted(want)}")
    return keep



# --- drawing -------------------------------------------------------------------------------------------
EDGE_DARK = "#333333"   # edge of the two light task colours, as in fig2_rho_pools.py
NEUTRAL = "#777777"     # legend colour of the false-alarm cross
INTERVAL_GREY = "#BDBDBD"
INTERVAL_LW = 0.55
DIAG_COLOUR = "#7A7A7A"
DIAG_DASH = (0, (3.0, 2.0))
LEADER_COLOUR = "#555555"
LEADER_LW = 0.45
REGION_COLOUR = "#4D4D4D"
MS_FILLED = 5.4
MS_HOLLOW = 4.9
MS_CROSS = 6.2
# draw order where markers coincide: larger shapes first, so the smaller one stays visible on top
MARKER_RANK: dict[str, int] = {"s": 0, "h": 1, "o": 2, "D": 3, "^": 4, "v": 4}
X_LIM = (-0.12, 0.46)  # room left of the forensic points for their labels
Y_LIM = (-0.05, 0.50)
X_TICKS = (0.0, 0.1, 0.2, 0.3, 0.4)
Y_TICKS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
ARROW_D = 0.012  # shaft of the arrow head at an interval end beyond an axis limit, data units
# layout in inches: figure width, axes height, margins; the two axes share the rest of the width (no equal
# aspect: the panels are wider than tall, so the equal-coefficient line rises at less than 45 degrees)
FIG_W = 7.0
AX_H = 2.16
LEFT_IN = 0.46
GAP_IN = 0.10         # (b) shares the item axis of (a): ticks without labels
RIGHT_IN = 0.04
TOP_IN = 0.06
BELOW_IN = 0.36
LEGEND_IN = 0.30
TITLE_AT = (0.012, 0.985)  # panel title inside the axes, upper left (axes fraction)
REGION_AT = 0.33     # point of the equal-coefficient line where the region labels are centred
REGION_OFF_PT = 2.5   # gap between the line and the region labels
LABEL_PT = 7.0
# labels are plain text over the light interval lines: a path-effect halo would turn them into outlines in
# the PDF and SVG, and a white box would hide interval ends in the crowded region of the forensic points
CLEAR_PAD_PT = 1.0
TEXT_WIDEN = 0.04      # Agg measures Times about 4% narrower than the PDF prints it (fig2_rho_pools.py)
MARKER_HALF_PT = 3.1  # half the largest marker (the 6.2 pt cross), for the clearance check


@dataclass(frozen=True)
class Label:
    """Direct label of one point, or of a group of points.

    Attributes:
        key: Point key; empty for a group label.
        text: Label text (short forms of the pool names in Tables 3 and 4).
        at: Text anchor in data units.
        ha: Horizontal alignment of the text at ``at``.
        va: Vertical alignment of the text at ``at``.
        leader: Draw a thin leader from the text to the point.
        relpos: Where on the text box the leader starts ((0, 0) lower left, (1, 1) upper right); None
            for the centre (the leader then leaves the box towards the point).
    """

    key: str
    text: str
    at: tuple[float, float]
    ha: str = "left"
    va: str = "center"
    leader: bool = True
    relpos: tuple[float, float] | None = None


# labels per panel (False: misses, True: false alarms); positions found by eye and checked by _check. The
# forensic misses lie in the wedge between the item axis and the equal-coefficient line, so their labels sit
# left of them in the bands free of markers (X_LIM starts at -0.12 for this), with leaders that do not
# cross: latent prints 2025 (the lower left of the two touching circles) from below left, latent prints 2011
# from above left, footwear from above right. Labels of pools below the line sit below it.
LABELS: dict[bool, tuple[Label, ...]] = {
    False: (
        Label("latent2025", "latent prints 2025", (0.022, 0.068), "right", relpos=(0.9, 1.0)),
        Label("fbi2011", "latent prints 2011", (0.020, 0.160), "right", relpos=(1.0, 0.0)),
        Label("footwear", "footwear", (0.065, 0.168), relpos=(0.1, 0.0)),
        Label("bloodE", "bloodstain, erroneous excluded", (-0.040, 0.268), relpos=(0.2, 0.0)),
        Label("derm_miss", "dermoscopy, missed melanoma", (0.060, -0.030), relpos=(0.3, 1.0)),
        Label("BRT", "radiographic, sample B", (0.112, 0.465)),
        Label("CPT", "penetrant, sample C", (0.232, 0.312), "right"),
        Label("CUT", "ultrasonic, sample C", (0.303, 0.008), relpos=(0.0, 0.5)),
    ),
    True: (
        Label("derm_fp", "dermoscopy, false positive", (0.049, 0.343), leader=False),
        Label("bloodD", "bloodstain, erroneous definitive", (-0.072, 0.218), relpos=(0.75, 0.0)),
        Label("", "inspection false calls", (0.265, 0.075), leader=False),
    ),
}
PANEL_TITLE = {False: "(a) Misses", True: "(b) False alarms"}

Poly = list[tuple[float, float]]


def _marker_kw(method: str, false_call: bool, colour: str | None = None, hollow: bool = False) -> dict[str, object]:
    """Marker keyword arguments; false alarms get a cross in the method colour (or ``colour``).

    Args:
        method: Key into METHOD_STYLE.
        false_call: Cross (overrides ``hollow``).
        colour: Colour in place of the method colour (legend entries).
        hollow: White face, coloured edge (automatic or semi-automatic operation).

    Returns:
        Keyword arguments for ``Axes.plot``.
    """
    col, mk = METHOD_STYLE[method]
    col = colour or col
    if false_call:
        return {"marker": FALSE_CALL_MARKER, "markersize": MS_CROSS, "markerfacecolor": col,
                "markeredgecolor": "white", "markeredgewidth": 0.45, "linestyle": "none"}
    if hollow:
        return {"marker": mk, "markersize": MS_HOLLOW, "markerfacecolor": "white", "markeredgecolor": col,
                "markeredgewidth": 1.0, "linestyle": "none"}
    light = col in (PALETTE[3], PALETTE[4])
    return {"marker": mk, "markersize": MS_FILLED, "markerfacecolor": col,
            "markeredgecolor": EDGE_DARK if light else "white", "markeredgewidth": 0.5, "linestyle": "none"}


def _interval_segments(p: Point) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """The two interval lines of a point, cut at the axis limits, in data units."""
    return [((max(p.x_lo, X_LIM[0]), p.y), (min(p.x_hi, X_LIM[1]), p.y)),
            ((p.x, max(p.y_lo, Y_LIM[0])), (p.x, min(p.y_hi, Y_LIM[1])))]


def _draw_intervals(ax: plt.Axes, p: Point) -> None:
    """Draw both intervals of a point; an end beyond an axis limit is cut there and gets an arrow head.

    Args:
        ax: Panel axes.
        p: The point.
    """
    for (x0, y0), (x1, y1) in _interval_segments(p):
        ax.plot([x0, x1], [y0, y1], color=INTERVAL_GREY, lw=INTERVAL_LW, solid_capstyle="butt", zorder=1)
    for horizontal, lo, hi, at, lim in ((True, p.x_lo, p.x_hi, p.y, X_LIM), (False, p.y_lo, p.y_hi, p.x, Y_LIM)):
        for end, edge, sign in ((lo, lim[0], -1.0), (hi, lim[1], 1.0)):
            if sign * (end - edge) <= 0:
                continue
            LOG.info("%-11s %s-side interval end %.4f beyond the axis limit %.2f: cut there, arrow head drawn",
                     p.key, "person" if horizontal else "item", end, edge)
            tip = (edge, at) if horizontal else (at, edge)
            tail = (edge - sign * ARROW_D, at) if horizontal else (at, edge - sign * ARROW_D)
            ax.annotate("", xy=tip, xytext=tail, annotation_clip=False, zorder=1,
                        arrowprops={"arrowstyle": "-|>,head_length=0.4,head_width=0.18", "color": INTERVAL_GREY,
                                    "lw": INTERVAL_LW, "shrinkA": 0, "shrinkB": 0})


def _draw_points(ax: plt.Axes, pts: list[Point]) -> None:
    """Draw the markers, larger shapes first and crosses last (positions as given, never moved)."""
    order = sorted(pts, key=lambda p: (p.false_call, MARKER_RANK[METHOD_STYLE[p.method][1]]))
    for i, p in enumerate(order):
        ax.plot([p.x], [p.y], zorder=3 + 0.01 * i, **_marker_kw(p.method, p.false_call, hollow=p.hollow))


def _draw_labels(ax: plt.Axes, pts: list[Point], labels: tuple[Label, ...]) -> list[matplotlib.text.Text]:
    """Draw the direct labels with leaders, and the group label of the inspection false calls.

    Args:
        ax: Panel axes.
        pts: Points of the panel.
        labels: Labels of the panel.

    Returns:
        The text artists, in the order of ``labels``.

    Raises:
        KeyError: if a label names a point that is not drawn in the panel.
        ValueError: if the group label's pools are not those of NDE_FALSE.
    """
    by_key = {p.key: p for p in pts}
    out: list[matplotlib.text.Text] = []
    for lab in labels:
        if lab.key:
            p = by_key[lab.key]
            arrow = ({"arrowstyle": "-", "lw": LEADER_LW, "color": LEADER_COLOUR, "shrinkA": 1.0,
                      "shrinkB": MARKER_HALF_PT + 0.4} if lab.leader else None)
            if arrow is not None and lab.relpos is not None:
                arrow["relpos"] = lab.relpos
            t = ax.annotate(lab.text, xy=(p.x, p.y), xytext=lab.at, textcoords="data", ha=lab.ha, va=lab.va,
                            fontsize=LABEL_PT, arrowprops=arrow, zorder=5)
        else:
            group = sorted(p.key for p in pts if p.key.startswith("fc/"))
            if group != sorted(f"fc/{c}" for c in NDE_FALSE):
                raise ValueError(f"inspection false calls drawn {group}, expected NDE_FALSE")
            t = ax.text(*lab.at, lab.text, ha=lab.ha, va=lab.va, fontsize=LABEL_PT, zorder=5)
        out.append(t)
    return out


def _draw_regions(fig: plt.Figure, ax: plt.Axes) -> list[tuple[matplotlib.text.Text, float]]:
    """Set the two region labels along the equal-coefficient line, item side above, person side below.

    Returns:
        (text, side) per label; side is +1 above the line, -1 below.
    """
    (ax0, ay0), (ax1, ay1) = ax.transData.transform([(0.0, 0.0), (1.0, 1.0)])
    ang = math.atan2(ay1 - ay0, ax1 - ax0)  # slope of the line on the page (axes placed, limits set)
    off = REGION_OFF_PT / 72.0
    out = []
    for text, side, va in (("errors tied to the item", 1.0, "bottom"), ("errors tied to the person", -1.0, "top")):
        tr = ax.transData + ScaledTranslation(-side * off * math.sin(ang), side * off * math.cos(ang),
                                              fig.dpi_scale_trans)
        t = ax.text(REGION_AT, REGION_AT, text, transform=tr, rotation=45, transform_rotates_text=True,
                    rotation_mode="anchor", ha="center", va=va, fontsize=LABEL_PT, style="italic",
                    color=REGION_COLOUR, zorder=5)
        out.append((t, side))
    return out


def _rect(x0: float, y0: float, x1: float, y1: float) -> Poly:
    """Axis-aligned rectangle as a polygon (display units)."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _overlap(a: Poly, b: Poly) -> bool:
    """Whether two convex polygons (a segment counts as a two-point polygon) overlap; separating-axis test."""
    for poly in (a, b):
        n = len(poly)
        edges = [(poly[i], poly[(i + 1) % n]) for i in range(n)] if n > 2 else [(poly[0], poly[1])]
        for (x0, y0), (x1, y1) in edges:
            dirs = [(y0 - y1, x1 - x0)] + ([(x1 - x0, y1 - y0)] if n == 2 else [])
            for ux, uy in dirs:
                if ux == 0 and uy == 0:
                    continue
                pa = [ux * x + uy * y for x, y in a]
                pb = [ux * x + uy * y for x, y in b]
                if max(pa) < min(pb) or max(pb) < min(pa):
                    return False
    return True


def _text_poly(fig: plt.Figure, ax: plt.Axes, t: matplotlib.text.Text, pad: float, side: float = 0.0) -> Poly:
    """Box of a label's text in display units, widened by ``pad``; region labels (``side`` != 0) are rotated.

    Args:
        fig: Figure, drawn once.
        ax: Axes of the text.
        t: The text.
        pad: Clearance added on every side, display units.
        side: 0 for a horizontal label; +1 or -1 for a region label above or below the line.

    Returns:
        Corners of the box.
    """
    renderer = fig.canvas.get_renderer()
    if not side:
        bb = matplotlib.text.Text.get_window_extent(t, renderer)  # the text alone, without a leader
        wx = pad + 0.5 * TEXT_WIDEN * bb.width
        return _rect(bb.x0 - wx, bb.y0 - pad, bb.x1 + wx, bb.y1 + pad)
    probe = ax.text(0, 0, t.get_text(), fontsize=t.get_fontsize(), style=t.get_style())
    bb = probe.get_window_extent(renderer)
    probe.remove()
    w, h = (1.0 + TEXT_WIDEN) * bb.width + 2 * pad, bb.height + 2 * pad
    (ax0, ay0), (ax1, ay1) = ax.transData.transform([(0.0, 0.0), (1.0, 1.0)])
    ang = math.atan2(ay1 - ay0, ax1 - ax0)
    off = REGION_OFF_PT * fig.dpi / 72.0
    cx, cy = ax.transData.transform((REGION_AT, REGION_AT))
    cx, cy = cx - side * off * math.sin(ang), cy + side * off * math.cos(ang)
    y_lo, y_hi = (-pad, h - pad) if side > 0 else (pad - h, pad)
    out = []
    for u, v in ((-w / 2, y_lo), (w / 2, y_lo), (w / 2, y_hi), (-w / 2, y_hi)):
        out.append((cx + u * math.cos(ang) - v * math.sin(ang), cy + u * math.sin(ang) + v * math.cos(ang)))
    return out


def _check(fig: plt.Figure, ax: plt.Axes, pts: list[Point], labels: tuple[Label, ...],
           texts: list[matplotlib.text.Text], regions: list[tuple[matplotlib.text.Text, float]],
           title: matplotlib.text.Text) -> list[str]:
    """What the labels, leaders and the panel title of one panel touch; interval crossings are logged only.

    Everything is compared in display units: a label box (the panel title counts as a label) widened by
    CLEAR_PAD_PT against markers (squares of half-side MARKER_HALF_PT), other labels, leaders, the
    equal-coefficient line and the axes edge; each leader against markers other than its own, other leaders
    and the equal-coefficient line. Interval lines that pass under a label are logged.

    Returns:
        One entry per clash; empty if the panel is clear.
    """
    pad = CLEAR_PAD_PT * fig.dpi / 72.0
    r = MARKER_HALF_PT * fig.dpi / 72.0
    tr = ax.transData.transform
    markers = {p.key: _rect(*(tr((p.x, p.y)) - r), *(tr((p.x, p.y)) + r)) for p in pts}
    intervals = [(p.key, [tuple(tr(a)), tuple(tr(b))]) for p in pts for a, b in _interval_segments(p)]
    lo, hi = max(X_LIM[0], Y_LIM[0]), min(X_LIM[1], Y_LIM[1])
    diagonal: Poly = [tuple(tr((lo, lo))), tuple(tr((hi, hi)))]
    items: list[tuple[str, str, Poly, Poly | None]] = []  # (name, own point key, text box, leader)
    for lab, t in zip(labels, texts):
        leader = None
        if isinstance(t, matplotlib.text.Annotation) and t.arrow_patch is not None:
            v = t.arrow_patch.get_path().vertices
            leader = [tuple(v[0]), tuple(v[-1])]
        items.append((lab.text, lab.key, _text_poly(fig, ax, t, pad), leader))
    for t, side in regions:
        items.append((t.get_text(), "", _text_poly(fig, ax, t, pad, side), None))
    items.append((title.get_text(), "", _text_poly(fig, ax, title, pad), None))
    ab = ax.get_window_extent(fig.canvas.get_renderer())
    out: list[str] = []
    for i, (name, own, box, leader) in enumerate(items):
        hits = [f"marker {k}" for k, m in markers.items() if _overlap(box, m)]
        hits += [f"label {o[0]!r}" for j, o in enumerate(items) if j != i and _overlap(box, o[2])]
        hits += [f"leader of {o[0]!r}" for j, o in enumerate(items) if j != i and o[3] and _overlap(box, o[3])]
        if _overlap(box, diagonal):
            hits.append("equal-coefficient line")
        if not all(ab.x0 <= x <= ab.x1 and ab.y0 <= y <= ab.y1 for x, y in box):
            hits.append("axes edge")
        if leader:
            hits += [f"its leader crosses marker {k}" for k, m in markers.items() if k != own and _overlap(leader, m)]
            hits += [f"its leader crosses the leader of {o[0]!r}" for j, o in enumerate(items)
                     if j != i and o[3] and _overlap(leader, o[3])]
            if _overlap(leader, diagonal):
                hits.append("its leader crosses the equal-coefficient line")
        crossed = sorted({k for k, seg in intervals if _overlap(box, seg)})
        LOG.info("label %-34r %s; crosses interval lines of %s", name, "; ".join(hits) if hits else "clear",
                 ", ".join(crossed) if crossed else "none")
        out += [f"{name!r} touches {h}" for h in hits]
    return out


def draw(points: list[Point], out: Path, strict: bool = True) -> None:
    """Draw both panels and the legend; save the figure as PDF and SVG.

    Args:
        points: Points to draw.
        out: Output path without suffix.
        strict: Stop if a label or leader touches anything (see _check).

    Raises:
        ValueError: if ``strict`` and a label or leader touches a marker, a label, a leader, the
            equal-coefficient line or the axes edge.
    """
    plt.rcParams.update({**FONT, "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7.5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    ax_w = (FIG_W - LEFT_IN - GAP_IN - RIGHT_IN) / 2.0
    fig_h = TOP_IN + AX_H + BELOW_IN + LEGEND_IN
    fig = plt.figure(figsize=(FIG_W, fig_h))
    bottom = (BELOW_IN + LEGEND_IN) / fig_h
    axes = {False: fig.add_axes((LEFT_IN / FIG_W, bottom, ax_w / FIG_W, AX_H / fig_h))}
    axes[True] = fig.add_axes(((LEFT_IN + ax_w + GAP_IN) / FIG_W, bottom, ax_w / FIG_W, AX_H / fig_h),
                              sharey=axes[False])
    LOG.info("figure %.1f x %.1f pt; each panel %.1f x %.1f pt", 72 * FIG_W, 72 * fig_h, 72 * ax_w, 72 * AX_H)

    panels = {}
    for fc, ax in axes.items():
        pts = [p for p in points if p.false_call == fc]
        ax.set_xlim(*X_LIM)
        ax.set_ylim(*Y_LIM)
        lo, hi = max(X_LIM[0], Y_LIM[0]), min(X_LIM[1], Y_LIM[1])
        ax.plot([lo, hi], [lo, hi], color=DIAG_COLOUR, lw=0.6, ls=DIAG_DASH, zorder=2)
        for p in pts:
            _draw_intervals(ax, p)
        _draw_points(ax, pts)
        texts = _draw_labels(ax, pts, LABELS[fc])
        regions = _draw_regions(fig, ax)
        ax.set_xlim(*X_LIM)
        ax.set_ylim(*Y_LIM)
        ax.set_xticks(X_TICKS)
        ax.set_yticks(Y_TICKS)
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel(r"Person-side coefficient $\rho_{\mathrm{person}}$", fontsize=8)
        if fc:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel(r"Item-side coefficient $\rho$", fontsize=8)
        title = ax.text(*TITLE_AT, PANEL_TITLE[fc], transform=ax.transAxes, ha="left", va="top", fontsize=8,
                        zorder=5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        panels[fc] = (pts, texts, regions, title)
        LOG.info("panel %s: %d pools", PANEL_TITLE[fc], len(pts))

    present = {p.method for p in points}
    handles = [Line2D([], [], label=m.capitalize(), **_marker_kw(m, False)) for m in METHOD_STYLE if m in present]
    if any(p.hollow for p in points):
        handles.append(Line2D([], [], label="Automatic", **_marker_kw("eddy current", False, hollow=True)))
    handles.append(Line2D([], [], label="False alarms (colour as task)",
                          **_marker_kw("eddy current", True, NEUTRAL)))
    handles.append(Line2D([], [], label="95% two-way interval", color=INTERVAL_GREY, lw=INTERVAL_LW))
    handles.append(Line2D([], [], label="Equal coefficients", color=DIAG_COLOUR, lw=0.6, ls=DIAG_DASH))
    x_mid = 0.5 * (axes[False].get_position().x0 + axes[True].get_position().x1)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(x_mid, 0.02 / fig_h), ncol=5, fontsize=7,
               frameon=False, handlelength=1.8, borderpad=0.2, labelspacing=0.35, handletextpad=0.5,
               columnspacing=1.6)

    fig.canvas.draw()
    clashes = []
    for fc, (pts, texts, regions, title) in panels.items():
        clashes += [f"{PANEL_TITLE[fc]}: {c}" for c in _check(fig, axes[fc], pts, LABELS[fc], texts, regions,
                                                              title)]
    if clashes and strict:
        raise ValueError("labels touch other elements: " + "; ".join(clashes))
    for c in clashes:
        LOG.warning("%s", c)

    out.parent.mkdir(parents=True, exist_ok=True)
    for suf in (".pdf", ".svg"):
        fig.savefig(out.with_suffix(suf))
        LOG.info("wrote %s", out.with_suffix(suf))
    plt.close(fig)


def main() -> None:
    """Parse arguments, read the result files, select the pools, draw Figure 4."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--twoway", type=Path, required=True)
    ap.add_argument("--ndetwoway", type=Path, required=True, help="nde_twoway_r1.csv")
    ap.add_argument("--derm", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output path without suffix")
    ap.add_argument("--no-strict", action="store_true", help="report label clashes instead of stopping")
    a = ap.parse_args()

    points = select(forensic_points(a.twoway) + derm_points(a.derm) + nde_points(a.ndetwoway))
    for p in points:
        LOG.info("%-11s %-20s fc=%-5s hollow=%-5s person=%.4f [%.4f, %.4f]  item=%.4f [%.4f, %.4f]", p.key,
                 p.method, p.false_call, p.hollow, p.x, p.x_lo, p.x_hi, p.y, p.y_lo, p.y_hi)
    n_fc = sum(p.false_call for p in points)
    n_forensic = sum(p.method == "forensic examination" for p in points)
    n_derm = sum(p.method == "dermoscopy" for p in points)
    LOG.info("pools drawn: %d (forensic %d, dermoscopy %d, aircraft inspection %d: %d misses, %d false calls); "
             "misses %d, false alarms %d", len(points), n_forensic, n_derm, len(points) - n_forensic - n_derm,
             len(NDE_MISS), len(NDE_FALSE), len(points) - n_fc, n_fc)
    draw(points, a.out, strict=not a.no_strict)


if __name__ == "__main__":
    main()
