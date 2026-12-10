"""Figure 4 (file fig3_item_person): person-side against item-side dependence coefficient for each object pool.

Pools drawn: every pool with both coefficients and more than PERSONS_MIN (10) people. The person count is
``n_persons_ge3`` (people with at least three answers in the pool, the ones that enter the person-side
moment) where the result file has it, else ``n_persons`` (dermoscopy: all 40 readers judged every lesion).
Every pool except the visual inspection one has a
person side; the rule leaves out the semi-automatic ultrasonic misses of sample A (4 inspectors) and the
false calls of sample D, eddy current, operation not stated (9 inspectors), so 26 pools are drawn:
5 forensic, 2 dermoscopy and 19 aircraft inspection pools (12 misses, 7 false calls). The script stops if
the rule applied to the data does not give the inspection pools listed in NDE_MISS and NDE_FALSE
(``r1_pools_summary.py`` reads those two tables to mark the pools drawn here).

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

False alarms are drawn as crosses in the colour of their task (the legend shows the cross in grey); the
markers of misses under automatic or semi-automatic operation are hollow, as in Figures 3, 5 and 8 (the
crosses stay filled, as in Figure 8). Interval bars run to the axis edge where they go beyond it (each
such end is logged).

The forensic points lie within a few hundredths of each other near the item axis. They are outlined
by a grey box and drawn again in an enlarged inset (same markers, numbered 1-5); the numbers are
explained in a key under the legend. Two inspection points also fall in the box (sample B eddy current
overhead and sample F ultrasonic, misses; 0.002 apart) and are drawn there unnumbered. The other labels use
straight leaders, except "inspection false calls": it names all seven inspection
false-call crosses, so it has no leader and sits just right of their row along item side 0 (GROUP_LABEL);
the script stops if it, or the "ultrasonic, sample C" label, touches a marker, a bar, a line or another
label.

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
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.text
from matplotlib.lines import Line2D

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
EDGE_DARK = "#333333"
FALSE_CALL_MARKER = "X"
NEUTRAL = "#777777"  # legend colour of the false-alarm cross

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
        return {"marker": FALSE_CALL_MARKER, "markersize": 5.2, "markerfacecolor": col,
                "markeredgecolor": "white", "markeredgewidth": 0.4, "linestyle": "none"}
    if hollow:
        return {"marker": mk, "markersize": 4.4, "markerfacecolor": "white", "markeredgecolor": col,
                "markeredgewidth": 1.0, "linestyle": "none"}
    light = col in (PALETTE[3], PALETTE[4])
    return {"marker": mk, "markersize": 4.4, "markerfacecolor": col,
            "markeredgecolor": EDGE_DARK if light else col, "markeredgewidth": 0.5, "linestyle": "none"}


# annotation: point key -> (text, text position in data units, ha); straight leaders. Right of x = 0.33
# and below the inset the horizontal bars leave free bands; the texts sit there: "ultrasonic, sample C"
# between the bars at item side 0.042 and 0.081 (the place below zero holds
# GROUP_LABEL), and the corner note "errors tied to the person" (drawn in draw) between the bars at 0.081
# and 0.122. "dermoscopy, false positive" sits right of the vertical bars near the item axis.
ANNOTATIONS: dict[str, tuple[str, tuple[float, float], str]] = {
    "BRT": ("radiographic", (0.115, 0.455), "left"),
    "CPT": ("penetrant", (0.255, 0.385), "left"),
    "CUT": ("ultrasonic, sample C", (0.330, 0.0615), "left"),
    "derm_fp": ("dermoscopy,\nfalse positive", (0.125, 0.330), "left"),
}
# label of the whole group of inspection false calls (the seven crosses of NDE_FALSE), not of one of
# them, so it has no leader: text, position
# in data units, ha. It sits below all bars (item side < 0), just right of the row of crosses along item
# side 0, between the ultrasonic C bar (person side 0.287) and the axis edge. In the band at 0.042-0.081
# it would sit right under the sample E eddy-current square and read as its label. The script stops if
# it touches a marker, a bar, the equal-coefficient line, another label or leader, or the inset
# (CLEAR_PAD_PT clear).
GROUP_LABEL: tuple[str, tuple[float, float], str] = ("inspection false calls", (0.297, -0.019), "left")
CLEAR_PAD_PT = 1.0
MARKER_HALF_PT = 2.8  # half the largest marker (the 5.2 pt cross), for the clearance check
PERSON_NOTE_Y = 0.1015  # item-side height of "errors tied to the person"
# enlarged inset of the forensic points: limits in data units, place in data units of the main axes,
# and per point (number, label in the key, offset of the number in points). The inset sits in the empty
# region right of the penetrant bar and below the equal-coefficient line, above the false-call bars.
ZOOM_X = (0.006, 0.066)
ZOOM_Y = (0.092, 0.258)
ZOOM_AT = (0.400, 0.160, 0.190, 0.185)  # x0, y0, width, height in main-axes data units
ZOOM_YTICKS = (0.1, 0.15, 0.2)
ZOOM_EDGE = "#555555"
ZOOM_NUMBERS: dict[str, tuple[str, str, tuple[float, float]]] = {
    "fbi2011": ("1", "latent prints 2011, false exclusion", (5.0, -2.0)),
    "latent2025": ("2", "latent prints 2025, false exclusion", (-5.5, 0.0)),
    "footwear": ("3", "footwear, false exclusion", (5.0, 0.0)),
    "bloodD": ("4", "bloodstain, erroneous definitive", (-5.5, 0.0)),
    "bloodE": ("5", "bloodstain, erroneous excluded", (5.0, 0.0)),
}
LIM = (-0.05, 0.60)
LEGEND_IN = 0.62  # legend rows below the axis label
KEY_IN = 0.56     # key to the inset numbers below the legend


def _draw_zoom(ax: plt.Axes, points: list[Point]) -> None:
    """Outline the forensic cluster and draw it again, enlarged and numbered, in an inset.

    Args:
        ax: Main axes.
        points: All points; those inside ZOOM_X x ZOOM_Y are drawn in the inset.

    Raises:
        ValueError: if a numbered point is not inside the box.
    """
    x0, x1 = ZOOM_X
    y0, y1 = ZOOM_Y
    ax.add_patch(matplotlib.patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=ZOOM_EDGE, lw=0.6,
                                              zorder=4))
    axin = ax.inset_axes(ZOOM_AT, transform=ax.transData, zorder=6)
    axin.set_facecolor("white")
    axin.set_xlim(x0, x1)
    axin.set_ylim(y0, y1)
    inside = [p for p in points if x0 < p.x < x1 and y0 < p.y < y1]
    for p in inside:
        axin.plot([p.x], [p.y], zorder=3, **_marker_kw(p.method, p.false_call, hollow=p.hollow))
        if p.key in ZOOM_NUMBERS:
            num, _, (dx, dy) = ZOOM_NUMBERS[p.key]
            axin.annotate(num, xy=(p.x, p.y), xytext=(dx, dy), textcoords="offset points", fontsize=7,
                          ha="left" if dx > 0 else "right", va="center")
    LOG.info("inset (person %.3f-%.3f, item %.3f-%.3f): %s", x0, x1, y0, y1, ", ".join(p.key for p in inside))
    missing = [k for k in ZOOM_NUMBERS if k not in {p.key for p in inside}]
    if missing:
        raise ValueError(f"numbered points outside the inset: {missing}")
    axin.set_xticks([0.02, 0.04, 0.06])
    axin.set_xticklabels(["0.02", "0.04", "0.06"])
    axin.set_yticks(list(ZOOM_YTICKS))
    axin.set_yticklabels([f"{t:g}" for t in ZOOM_YTICKS])
    axin.tick_params(labelsize=7, length=2.0, width=0.5, pad=1.5)
    for sp in axin.spines.values():
        sp.set_edgecolor(ZOOM_EDGE)
        sp.set_linewidth(0.6)


def _log_cut(points: list[Point]) -> None:
    """Log every interval end beyond the axis limits (the bar runs to the axis edge there)."""
    for p in points:
        for side, lo, hi in (("person", p.x_lo, p.x_hi), ("item", p.y_lo, p.y_hi)):
            for end in (lo, hi):
                if not LIM[0] <= end <= LIM[1]:
                    LOG.info("%-11s %s-side interval end %.4f beyond the axis (%.2f to %.2f), bar cut at the edge",
                             p.key, side, end, *LIM)


def _clashes(fig: plt.Figure, ax: plt.Axes, text: plt.Text, points: list[Point]) -> list[str]:
    """What a label touches: markers, interval bars, the equal-coefficient line, other labels, leaders, inset.

    Everything is compared in display units with the label box widened by CLEAR_PAD_PT on each side.

    Args:
        fig: Figure (drawn once, so that the layout is final).
        ax: Main axes.
        text: The label.
        points: Points drawn in ``ax``.

    Returns:
        One entry per thing touched; empty if the label is clear.
    """
    renderer = fig.canvas.get_renderer()
    pad = CLEAR_PAD_PT * fig.dpi / 72.0
    # Text's own extent: Annotation.get_window_extent would include the leader
    bb = matplotlib.text.Text.get_window_extent(text, renderer)
    x0, x1, y0, y1 = bb.x0 - pad, bb.x1 + pad, bb.y0 - pad, bb.y1 + pad
    tr = ax.transData.transform
    r = MARKER_HALF_PT * fig.dpi / 72.0
    out: list[str] = []

    def box_hit(a0: float, a1: float, b0: float, b1: float) -> bool:
        return a0 <= x1 and a1 >= x0 and b0 <= y1 and b1 >= y0

    for p in points:
        (xa, yc), (xb, _) = tr([(max(p.x_lo, LIM[0]), p.y), (min(p.x_hi, LIM[1]), p.y)])
        (xc, ya), (_, yb) = tr([(p.x, max(p.y_lo, LIM[0])), (p.x, min(p.y_hi, LIM[1]))])
        if box_hit(xa, xb, yc, yc):
            out.append(f"{p.key} person-side bar")
        if box_hit(xc, xc, ya, yb):
            out.append(f"{p.key} item-side bar")
        if box_hit(xc - r, xc + r, yc - r, yc + r):
            out.append(f"{p.key} marker")
    (u0, v0), (u1, v1) = ax.transData.inverted().transform([(x0, y0), (x1, y1)])
    if u0 <= v1 and v0 <= u1:
        out.append("equal-coefficient line")
    for other in ax.texts:
        if other is text:
            continue
        ob = matplotlib.text.Text.get_window_extent(other, renderer)
        if box_hit(ob.x0, ob.x1, ob.y0, ob.y1):
            out.append(f"label {other.get_text()!r}")
        if isinstance(other, matplotlib.text.Annotation):
            (ax0, ay0), (ax1, ay1) = tr([other.xy, other.xyann])
            for t in [i / 200.0 for i in range(201)]:
                if box_hit(*(2 * [ax0 + t * (ax1 - ax0)]), *(2 * [ay0 + t * (ay1 - ay0)])):
                    out.append(f"leader of {other.get_text()!r}")
                    break
    for child in ax.child_axes:
        cb = child.get_window_extent(renderer)
        if box_hit(cb.x0, cb.x1, cb.y0, cb.y1):
            out.append("inset")
    ab = ax.get_window_extent(renderer)
    if not (ab.x0 <= x0 and x1 <= ab.x1 and ab.y0 <= y0 and y1 <= ab.y1):
        out.append("axes edge")
    return out


def draw(points: list[Point], out: Path) -> None:
    """Draw and save the figure as PDF and SVG.

    Args:
        points: Points to draw.
        out: Output path without suffix.
    """
    plt.rcParams.update({**FONT, "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7.5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    # axes box as in the 3.4 x 3.3 in version; the legend and the key add LEGEND_IN + KEY_IN below it
    height = 3.3 + LEGEND_IN + KEY_IN
    fig, ax = plt.subplots(figsize=(3.4, height))
    fig.subplots_adjust(left=0.15, right=0.97, top=1 - 0.03 * 3.3 / height,
                        bottom=(0.13 * 3.3 + LEGEND_IN + KEY_IN) / height)
    ax.plot(LIM, LIM, color="#888888", lw=0.6, ls=(0, (3.0, 2.0)), zorder=0)

    _log_cut(points)
    for p in points:
        col = METHOD_STYLE[p.method][0]
        ax.plot([p.x_lo, p.x_hi], [p.y, p.y], color=col, lw=0.6, alpha=0.8, zorder=1)
        ax.plot([p.x, p.x], [p.y_lo, p.y_hi], color=col, lw=0.6, alpha=0.8, zorder=1)
    for p in points:
        ax.plot([p.x], [p.y], zorder=3, **_marker_kw(p.method, p.false_call, hollow=p.hollow))

    by_key = {p.key: p for p in points}
    labels: dict[str, plt.Text] = {}
    for key, (text, (tx, ty), ha) in ANNOTATIONS.items():
        if key not in by_key:
            raise KeyError(f"annotated pool {key} is not drawn")
        p = by_key[key]
        labels[key] = ax.annotate(text, xy=(p.x, p.y), xytext=(tx, ty), textcoords="data", ha=ha, va="center",
                                  fontsize=7, arrowprops={"arrowstyle": "-", "lw": 0.45, "color": "#555555",
                                                          "shrinkA": 1.5, "shrinkB": 3.0})
    _draw_zoom(ax, points)

    ax.text(0.03, 0.985, "errors tied to the item", transform=ax.transAxes, ha="left", va="top",
            fontsize=7)
    ax.text(0.97, PERSON_NOTE_Y, "errors tied to the person", transform=ax.get_yaxis_transform(), ha="right",
            va="center", fontsize=7)
    group = [p for p in points if p.key.startswith("fc/")]
    if sorted(p.key for p in group) != sorted(f"fc/{c}" for c in NDE_FALSE):
        raise ValueError(f"inspection false calls drawn {sorted(p.key for p in group)}, expected NDE_FALSE")
    g_text, (gx, gy), g_ha = GROUP_LABEL
    group_label = ax.text(gx, gy, g_text, ha=g_ha, va="center", fontsize=7)
    LOG.info("group label %r at (%.3f, %.4f), no leader; its %d crosses span person side %.3f-%.3f, item side "
             "%.3f-%.3f", g_text, gx, gy, len(group), min(p.x for p in group), max(p.x for p in group),
             min(p.y for p in group), max(p.y for p in group))

    ax.set_xlim(*LIM)
    ax.set_ylim(*LIM)
    ax.set_aspect("equal")
    ticks = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=7.5)
    ax.set_xlabel(r"Person-side coefficient $\rho$", fontsize=8)
    ax.set_ylabel(r"Item-side coefficient $\rho$", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    present = {p.method for p in points}
    handles = [Line2D([], [], label=m.capitalize(), **_marker_kw(m, False)) for m in METHOD_STYLE if m in present]
    if any(p.hollow for p in points):
        handles.append(Line2D([], [], label="Automatic", **_marker_kw("eddy current", False, hollow=True)))
    handles.append(Line2D([], [], label="False alarms (colour as task)",
                          **_marker_kw("eddy current", True, NEUTRAL)))
    pos = ax.get_position()
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5 * (pos.x0 + pos.x1), KEY_IN / height),
               ncol=2, fontsize=7, frameon=False, handlelength=1.2, borderpad=0.2, labelspacing=0.35,
               handletextpad=0.5, columnspacing=1.2)
    key = [f"{n}  {lab}" for n, lab, _ in ZOOM_NUMBERS.values()]
    key_top = (KEY_IN - 0.04) / height
    fig.text(0.04, key_top, "Numbers in the enlarged box:", ha="left", va="top", fontsize=7)
    line_h = 0.118 / height
    for i, k in enumerate(key):
        col, row = divmod(i, 3)
        fig.text(0.04 + 0.50 * col, key_top - line_h * (row + 1), k, ha="left", va="top", fontsize=7)

    # these two labels must not touch anything; the others are logged only
    fig.canvas.draw()
    for name, t in [("group", group_label)] + list(labels.items()):
        hits = _clashes(fig, ax, t, points)
        LOG.info("label %-8s %r: %s", name, t.get_text(), "; ".join(hits) if hits else "clear")
        if hits and t in (group_label, labels["CUT"]):
            raise ValueError(f"label {t.get_text()!r} touches {hits}")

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
    draw(points, a.out)


if __name__ == "__main__":
    main()
