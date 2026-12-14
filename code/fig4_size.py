"""Figure 5 (file fig4_size): rho without and with crack size; Figure S1: rho over log-normal size distributions.

``--panel a`` (default) draws panel (a) below as ``figs/fig4_size`` (Figure 5), ``--panel b`` panel (b) as
Supplementary Figure S1 (``figs/figS1_sizemix``), its legend naming sample and method in words. Neither figure has a
panel letter.

Layout of Figure 5. Figures 5, 6 and 7 stand side by side in one row across the full text width (522 pt), each in its
own minipage at its natural size: Figure 5 is 163.5 x 160 pt (2.2708 x 2.2222 in), Figure 6 174 x 160 pt, Figure 7
163.5 x 160 pt (163.5 + 174 + 163.5 = 501 pt, plus two 10.5 pt gaps). The three axes tops lie 21 pt below the figure
tops. Figure 6 needs more than an equal third (167 pt) so that its THERP level names fit inside its axes at the right
end with its pool names at least 4 pt apart. Font sizes: ticks 7.5 pt, axis label 8 pt, legend and notes 7 pt.
Figure 5 is drawn sideways: one row per pool (11 pools, the largest unadjusted coefficient at the top), row labels on
the left, the coefficient along x (0 to 0.45, ticks every 0.1). In each row the unadjusted point and its interval sit
0.25 row above the row centre and the adjusted ones 0.25 row below (DY). The THERP lines are vertical, named "low" and
"moderate" above the top of the axes; the legend ("Unadjusted", "Adjusted for crack size") is one row above the level
names, right-aligned with the axes; "Median of 11 pools: 0.16 -> 0.07" is a two-line note in the lower right, between
rows 8 and 9, where the eighth to eleventh pools leave the band right of x = 0.07 empty. The x label is centred under
the axes unless it would reach the right edge of the figure, then shifted left just enough. The script stops if a text
leaves the figure, two texts overlap or the median note comes within 1 pt of a data line, marker or arrow.

Panels (all numbers read from stored result files, none written in this script):
  (a) = Figure 5. ``review_updates.csv`` block C, 11 inspection data sets: ``stat == rho_bb0``
      (beta-binomial, no covariate) and ``stat == rho_cond`` (with ln crack size), each with
      ``lo``/``hi``. Data sets sorted by ``rho_bb0`` from large to small. Both points of a data
      set use its Figure 3 marker (the method sets shape and colour; automatic or semi-automatic
      operation is hollow, as in Figures 3, 4 and 8); the point with ln crack size is one size
      smaller and drawn in a lighter tint of the same colour (tint 0.62, interval 0.7 pt instead of 0.9 pt; a filled
      adjusted point keeps an outline in the full colour), and a thin grey arrow with a slim head runs from the point
      without size to the point with size. No arrow is drawn where the change along x is smaller than the marker (the
      arrow would be shorter than its own head). The two medians of the note are the ``numbers_map.py`` keys
      ``cond.median.without`` and ``cond.median.with`` (median of ``est`` over the block C rows with ``stat ==
      rho_bb0`` resp. ``rho_cond``, ``dataset != all_11``), rounded half-up to two decimals; the script stops if
      there are not 11 pools or the printed values are not 0.16 and 0.07.
  (b) = Figure S1. ``mix_r1.csv`` part B, data sets AET, BRT, CUT, CPT, mixes
      ``lognormal median 1x (...), g=<g>`` for g = 1, 1.5, 2, 3: column ``rho`` against g. The legend is in two
      columns in the strip above the "high" line; the script stops if it touches that line or a point.
Reference lines are the THERP dependence levels (definitions, not results): in Figure 5 vertical, named above the
axes; in Figure S1 horizontal, named at the right.

Run (from ``spike/``). Figure 5, panel (a):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with matplotlib python -I fig4_size.py --review review_updates.csv --out ../figs/fig4_size'
Figure S1, panel (b):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with matplotlib python -I fig4_size.py --panel b --mix mix_r1.csv --out ../figs/figS1_sizemix'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import logging
import math
import re
import statistics
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox, ScaledTranslation, blended_transform_factory

LOG = logging.getLogger(__name__)

FONT = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
}
PALETTE = ["#332288", "#117733", "#44AA99", "#88CCEE", "#DDCC77", "#CC6677", "#AA4499", "#882255"]

# same colours and shapes as fig2_rho_pools.py
METHOD_STYLE: dict[str, tuple[str, str]] = {
    "eddy current": (PALETTE[1], "s"),
    "ultrasonic": (PALETTE[2], "^"),
    "radiographic": (PALETTE[3], "D"),
    "penetrant": (PALETTE[4], "v"),
}
EDGE_DARK = "#333333"
GREY_REF = "#b0b0b0"

# inspection data sets: code -> (short name, method, automatic or semi-automatic)
NDE_SETS: dict[str, tuple[str, str, bool]] = {
    "AET": ("A ET", "eddy current", False),
    "AUT": ("A UT", "ultrasonic", False),
    "AUA": ("A UT semi-auto", "ultrasonic", True),
    "BET": ("B ET", "eddy current", False),
    "BEO": ("B ET overhead", "eddy current", False),
    "BRT": ("B RT", "radiographic", False),
    "CUT": ("C UT", "ultrasonic", False),
    "CPT": ("C PT", "penetrant", False),
    "FEH": ("F ET", "eddy current", False),
    "FEA": ("F ET auto", "eddy current", True),
    "FUT": ("F UT", "ultrasonic", False),
}
SIZE_BIG, SIZE_SMALL = 4.8, 3.4  # marker sizes without and with ln crack size
TINT = 0.62  # share of white mixed into the colour of the point with ln crack size
# offset of the two points of a pool from its row, in row units: unadjusted above, adjusted below
DY = 0.25
LW_BEFORE, LW_AFTER = 0.9, 0.7  # interval line widths without and with ln crack size
ARROW_STYLE = "-|>,head_length=0.30,head_width=0.10"  # slim arrow heads
MEDIAN_EXPECT = ("0.16", "0.07")  # medians as printed in the paper (cond.median.without, cond.median.with)
ARROW_GREY = "#777777"
MIX_SETS = ["AET", "BRT", "CUT", "CPT"]
# legend of Figure S1: sample and method in words (no method codes)
MIX_LABEL: dict[str, str] = {"AET": "Sample A, eddy current", "BRT": "Sample B, radiographic",
                             "CUT": "Sample C, ultrasonic", "CPT": "Sample C, penetrant"}
MIX_YMAX = 0.62  # room for the legend above the curves
G_VALUES = [1.0, 1.5, 2.0, 3.0]
# Figure 5 in the row of Figures 5, 6 and 7: widths 163.5 + 174 + 163.5 = 501 pt plus two 10.5 pt gaps fill
# the 522 pt text width; all three 160 pt high, axes tops 21 pt below the figure top. Layout in points.
ROW_H_PT, ROW_TOP_PT = 160.0, 21.0
SIZE_W_PT = 163.5
SIZE_LEFT_PT, SIZE_RIGHT_PT, SIZE_BOTTOM_PT = 52.0, 1.5, 26.0  # row labels; right edge; x ticks and x label
SIZE_XMAX = 0.45
SIZE_XTICKS = [0.0, 0.1, 0.2, 0.3, 0.4]
ROW_PAD = 0.55  # rows of empty space above the top row and below the bottom row
NAME_LIFT_PT = 1.5  # level names this far above the axes top
LEGEND_LIFT_PT = 11.0  # legend (one row) this far above the axes top, above the level names
MEDIAN_ROW = 8.5  # the two-line median note is centred between rows 8 and 9 (right of their short intervals)
FIG_EDGE_PT = 0.5  # every text stays at least this far inside the figure
# layout in inches (S4): (width, height) and margins (left, bottom, right, top)
MIX_FIG, MIX_MARGINS = (3.5, 2.6), (0.46, 0.40, 0.44, 0.08)
MIX_RE = re.compile(r"^lognormal median 1x \([^)]*\), g=([0-9.]+)$")

LOW, MODERATE, HIGH = 0.05, 1.0 / 7.0, 0.5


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


def block_c(path: Path) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Block C of ``review_updates.csv``: rho without and with ln crack size.

    Args:
        path: ``review_updates.csv``.

    Returns:
        dataset -> {"bb0": (est, lo, hi), "cond": (est, lo, hi)}.

    Raises:
        KeyError: if a data set lacks either statistic or the count is not 11.
    """
    out: dict[str, dict[str, tuple[float, float, float]]] = {}
    for r in read_csv(path):
        if r["block"] != "C" or r["stat"] not in ("rho_bb0", "rho_cond") or r["dataset"] not in NDE_SETS:
            continue
        key = "bb0" if r["stat"] == "rho_bb0" else "cond"
        out.setdefault(r["dataset"], {})[key] = (_f(r["est"]), _f(r["lo"]), _f(r["hi"]))
        LOG.info("block C, dataset == %s, stat == %s -> est %.4f [%.4f, %.4f]", r["dataset"], r["stat"],
                 _f(r["est"]), _f(r["lo"]), _f(r["hi"]))
    if len(out) != 11 or any(len(v) != 2 for v in out.values()):
        raise KeyError(f"block C: expected 11 data sets with two statistics, found {sorted(out)}")
    return out


def _round_half_up(value: float, decimals: int) -> str:
    """Round as the numbers in the text of the paper are rounded: from repr, once, half-up.

    Args:
        value: Stored value.
        decimals: Decimals to print.

    Returns:
        The printed string.
    """
    return str(Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def c_medians(path: Path) -> tuple[str, str]:
    """Medians of rho without and with ln crack size, as numbers_map.py keys cond.median.without / .with.

    Args:
        path: ``review_updates.csv``.

    Returns:
        The two medians, printed to two decimals.

    Raises:
        ValueError: if there are not 11 pools per statistic or the printed values differ from the paper's.
    """
    rows = read_csv(path)
    vals: dict[str, list[float]] = {}
    for stat in ("rho_bb0", "rho_cond"):
        vals[stat] = [float(r["est"]) for r in rows
                      if r["block"] == "C" and r["stat"] == stat and r["dataset"] != "all_11"]
        if len(vals[stat]) != 11:
            raise ValueError(f"block C {stat}: {len(vals[stat])} pools, expected 11")
    med = tuple(_round_half_up(statistics.median(vals[s]), 2) for s in ("rho_bb0", "rho_cond"))
    LOG.info("block C medians over 11 pools: rho_bb0 %.6f -> %s, rho_cond %.6f -> %s",
             statistics.median(vals["rho_bb0"]), med[0], statistics.median(vals["rho_cond"]), med[1])
    if med != MEDIAN_EXPECT:
        raise ValueError(f"block C medians print as {med}, the paper has {MEDIAN_EXPECT}")
    return med  # type: ignore[return-value]


def mix_curves(path: Path) -> dict[str, list[tuple[float, float]]]:
    """Part B of ``mix_r1.csv``: rho against the geometric SD g, median 1x.

    Args:
        path: ``mix_r1.csv``.

    Returns:
        dataset -> [(g, rho)] sorted by g.

    Raises:
        KeyError: if a data set lacks one of the g values.
    """
    out: dict[str, list[tuple[float, float]]] = {d: [] for d in MIX_SETS}
    for r in read_csv(path):
        if r["part"] != "B" or r["dataset"] not in out:
            continue
        m = MIX_RE.match(r["mix"])
        if m is None:
            continue
        g = float(m.group(1))
        out[r["dataset"]].append((g, _f(r["rho"])))
        LOG.info("mix part B, dataset == %s, mix == %r -> rho %.4f", r["dataset"], r["mix"], _f(r["rho"]))
    for d, v in out.items():
        v.sort()
        if [g for g, _ in v] != G_VALUES:
            raise KeyError(f"mix {d}: g values {[g for g, _ in v]}, expected {G_VALUES}")
    return out


def _tint(colour: str, share: float) -> str:
    """Mix a hex colour with white.

    Args:
        colour: ``#rrggbb``.
        share: Share of white, 0 (unchanged) to 1 (white).

    Returns:
        The mixed colour as ``#rrggbb``.
    """
    rgb = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(c + (255 - c) * share):02x}" for c in rgb)


def _marker_kw(method: str, hollow: bool, size: float = 4.6, tint: float = 0.0,
               full_edge: bool = False) -> dict[str, object]:
    """Marker keyword arguments for a method, filled or hollow (as in fig2_rho_pools.py).

    Args:
        method: Key into METHOD_STYLE.
        hollow: Hollow marker (automatic or semi-automatic operation).
        size: Marker size in points.
        tint: Share of white mixed into face and edge colours (0 keeps the Figure 2 colours).
        full_edge: Filled marker only: outline in the untinted colour (darker edge for the light colours), so a
            light point stays visible against the white background.

    Returns:
        Keyword arguments for ``Axes.plot``.
    """
    col, mk = METHOD_STYLE[method]
    light = col in (PALETTE[3], PALETTE[4])
    col_t = _tint(col, tint)
    if hollow:
        return {"marker": mk, "markersize": size, "markerfacecolor": "white", "markeredgecolor": col_t,
                "markeredgewidth": 1.1, "linestyle": "none"}
    if full_edge:
        return {"marker": mk, "markersize": size, "markerfacecolor": col_t,
                "markeredgecolor": EDGE_DARK if light else col, "markeredgewidth": 0.6, "linestyle": "none"}
    return {"marker": mk, "markersize": size, "markerfacecolor": col_t,
            "markeredgecolor": _tint(EDGE_DARK, tint) if light else col_t, "markeredgewidth": 0.5,
            "linestyle": "none"}


def _ref_lines(ax: plt.Axes, levels: list[tuple[float, str]]) -> None:
    """Horizontal THERP reference lines, named at the right end."""
    for y, name in levels:
        ax.axhline(y, color=GREY_REF, lw=0.6, zorder=0)
        ax.text(1.02, y, name, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7)


def _style_axes(ax: plt.Axes) -> None:
    """Common axis styling."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7.5)


def _rc() -> None:
    """Fonts and line widths (global figure rules: Times New Roman, STIX for mathematics)."""
    plt.rcParams.update({**FONT, "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7.5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def _axes_in(fig: plt.Figure, left: float, bottom: float, right: float, top: float) -> plt.Axes:
    """Axes with the given margins in inches."""
    w, h = fig.get_size_inches()
    return fig.add_axes((left / w, bottom / h, (w - left - right) / w, (h - bottom - top) / h))


def _save(fig: plt.Figure, out: Path) -> None:
    """Write PDF and SVG."""
    out.parent.mkdir(parents=True, exist_ok=True)
    for suf in (".pdf", ".svg"):
        fig.savefig(out.with_suffix(suf))
        LOG.info("wrote %s", out.with_suffix(suf))
    plt.close(fig)


def _pt(fig: plt.Figure) -> float:
    """Points per display unit of the figure."""
    return 72.0 / fig.dpi


def _data_hits(ax: plt.Axes, box: Bbox, pad: float) -> list[str]:
    """Data lines, markers and arrows of the axes that touch a display box.

    Args:
        ax: Axes whose ``lines`` drawn in data coordinates and arrow annotations are tested (reference lines drawn
            with ``axvline`` are not data and are skipped).
        box: Box in display units.
        pad: Clearance in display units added around the box.

    Returns:
        A short description of every element that touches the box.
    """
    b = Bbox.from_extents(box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad)
    hits = []
    for ln in ax.lines:
        if ln.get_transform() != ax.transData:
            continue
        tpath = ln.get_transform().transform_path(ln.get_path())
        if ln.get_linestyle() not in ("None", "", " ") and len(tpath.vertices) > 1 and tpath.intersects_bbox(b, False):
            hits.append(f"line {ln.get_xydata().tolist()}")
        if ln.get_marker() not in (None, "None", "", " "):
            r = (ln.get_markersize() + ln.get_markeredgewidth()) / 2 / _pt(ax.figure)  # outer edge of the outline
            for x, y in tpath.vertices:  # distance from the marker centre to the padded box
                if math.hypot(max(b.x0 - x, 0.0, x - b.x1), max(b.y0 - y, 0.0, y - b.y1)) < r:
                    hits.append(f"marker {ln.get_xydata().tolist()}")
    for t in ax.texts:
        if getattr(t, "arrow_patch", None) is not None and t.arrow_patch.get_window_extent().overlaps(b):
            hits.append(f"arrow from {t.xyann} to {t.xy}")
    return hits


def _check_size_layout(fig: plt.Figure, ax: plt.Axes, leg: plt.Legend, names: list[plt.Text],
                       median: plt.Text) -> None:
    """Stop unless every text of Figure 5 lies inside the figure, no two texts overlap and the notes miss the data.

    Args:
        fig: The figure, drawn.
        ax: Its axes.
        leg: The legend above the axes.
        names: The two level names above the axes.
        median: The median note inside the axes.

    Raises:
        ValueError: on the first problem found.
    """
    edge = FIG_EDGE_PT / _pt(fig)
    fb = fig.bbox
    texts = ([t for t in ax.get_xticklabels() + ax.get_yticklabels() if t.get_text()]
             + [ax.xaxis.label] + names + [median])
    boxes = [(t.get_text(), t.get_window_extent()) for t in texts] + [("legend", leg.get_window_extent())]
    for name, b in boxes:
        if b.x0 < fb.x0 + edge or b.x1 > fb.x1 - edge or b.y0 < fb.y0 + edge or b.y1 > fb.y1 - edge:
            raise ValueError(f"Figure 5: {name!r} reaches the figure edge ({b.bounds})")
    for i, (n1, b1) in enumerate(boxes):
        for n2, b2 in boxes[i + 1:]:
            if b1.overlaps(b2):
                raise ValueError(f"Figure 5: {n1!r} overlaps {n2!r}")
    hits = _data_hits(ax, median.get_window_extent(), 1.0 / _pt(fig))
    if hits:
        raise ValueError(f"Figure 5: the median note touches {hits}")
    LOG.info("Figure 5 layout: %d texts inside the figure, none overlapping; median note clear of the data by 1 pt",
             len(boxes))


def draw_size(c: dict[str, dict[str, tuple[float, float, float]]], medians: tuple[str, str], out: Path) -> None:
    """Draw Figure 5 (panel (a)) sideways for the row of Figures 5-7, and save as PDF and SVG.

    One row per pool, the largest unadjusted coefficient at the top; the coefficient runs along x.

    Args:
        c: Block C values.
        medians: Medians without and with ln crack size, printed (``c_medians``).
        out: Output path without suffix.

    Raises:
        ValueError: if a text leaves the figure, two texts overlap or the median note touches the data.
    """
    _rc()
    fig = plt.figure(figsize=(SIZE_W_PT / 72.0, ROW_H_PT / 72.0))
    ax_w = SIZE_W_PT - SIZE_LEFT_PT - SIZE_RIGHT_PT
    ax_h = ROW_H_PT - SIZE_BOTTOM_PT - ROW_TOP_PT
    ax_a = fig.add_axes((SIZE_LEFT_PT / SIZE_W_PT, SIZE_BOTTOM_PT / ROW_H_PT, ax_w / SIZE_W_PT, ax_h / ROW_H_PT))
    order = sorted(c, key=lambda d: -c[d]["bb0"][0])  # row 0 (top) has the largest unadjusted coefficient
    ax_a.set_xlim(0.0, SIZE_XMAX)
    ax_a.set_ylim(len(order) - 1 + ROW_PAD, -ROW_PAD)
    pt_per_unit = ax_w / SIZE_XMAX  # points per unit of rho
    for i, d in enumerate(order):
        _, method, auto = NDE_SETS[d]
        col = METHOD_STYLE[method][0]
        e0, l0, h0 = c[d]["bb0"]
        e1, l1, h1 = c[d]["cond"]
        ax_a.plot([l0, h0], [i - DY, i - DY], color=col, lw=LW_BEFORE, solid_capstyle="butt", zorder=1)
        ax_a.plot([l1, h1], [i + DY, i + DY], color=_tint(col, TINT), lw=LW_AFTER, solid_capstyle="butt", zorder=1)
        drop_pt = abs(e0 - e1) * pt_per_unit
        if drop_pt >= SIZE_BIG:  # a smaller change would leave an arrow shorter than its head
            ax_a.annotate("", xy=(e1, i + DY), xytext=(e0, i - DY),
                          arrowprops={"arrowstyle": ARROW_STYLE, "color": ARROW_GREY, "lw": 0.5,
                                      "shrinkA": SIZE_BIG / 2 + 0.6, "shrinkB": SIZE_SMALL / 2 + 0.6}, zorder=2)
        else:
            LOG.info("%s: change %.4f (%.1f pt) smaller than the marker, no arrow", d, e0 - e1, drop_pt)
        ax_a.plot([e0], [i - DY], zorder=3, **_marker_kw(method, auto, SIZE_BIG))
        ax_a.plot([e1], [i + DY], zorder=3, **_marker_kw(method, auto, SIZE_SMALL, TINT, full_edge=True))
    # THERP levels (definitions): vertical lines, named at the top of the axes
    names = []
    for x, name in ((LOW, "low"), (MODERATE, "moderate")):
        ax_a.axvline(x, color=GREY_REF, lw=0.6, zorder=0)
        names.append(ax_a.annotate(name, xy=(x, 1.0), xycoords=("data", "axes fraction"), xytext=(0.0, NAME_LIFT_PT),
                                   textcoords="offset points", ha="center", va="bottom", fontsize=7,
                                   annotation_clip=False))
    ax_a.set_yticks(range(len(order)))
    ax_a.set_yticklabels([NDE_SETS[d][0] for d in order], fontsize=7.5)
    ax_a.tick_params(axis="y", length=0, pad=3)
    ax_a.set_xticks(SIZE_XTICKS)
    ax_a.set_xlabel(r"Item-side dependence coefficient $\rho$", fontsize=8)
    _style_axes(ax_a)
    grey, grey_t = "#555555", _tint("#555555", TINT)
    # legend in one row above the level names, right-aligned with the axes
    leg = ax_a.legend(handles=[
        Line2D([], [], marker="o", markersize=SIZE_BIG, markerfacecolor=grey, markeredgecolor=grey,
               markeredgewidth=0.5, linestyle="none", label="Unadjusted"),
        Line2D([], [], marker="o", markersize=SIZE_SMALL, markerfacecolor=grey_t, markeredgecolor=grey,
               markeredgewidth=0.6, linestyle="none", label="Adjusted for crack size"),
    ], loc="lower right", bbox_to_anchor=(1.0, 1.0),
        bbox_transform=ax_a.transAxes + ScaledTranslation(0.0, LEGEND_LIFT_PT / 72.0, fig.dpi_scale_trans),
        ncol=2, fontsize=7, frameon=False, handlelength=1.0, borderpad=0.0, borderaxespad=0.0, handletextpad=0.4,
        columnspacing=1.2)
    # the overall result in two lines, right-aligned with the axes, between rows 8 and 9: right of x = 0.07 the rows
    # from the eighth pool (intervals up to 0.23) to the last (up to 0.19) leave this band empty
    median = ax_a.text(1.0, MEDIAN_ROW, f"Median of 11 pools:\n{medians[0]} " + r"$\rightarrow$" + f" {medians[1]}",
                       transform=blended_transform_factory(ax_a.transAxes, ax_a.transData), ha="right", va="center",
                       multialignment="left", fontsize=7)
    fig.canvas.draw()
    # the x label is wider than the axes: centred under them unless that would reach the right edge of the figure
    lab = ax_a.xaxis.label.get_window_extent()
    over = lab.x1 - (fig.bbox.x1 - (FIG_EDGE_PT + 0.25) / _pt(fig))  # 0.25 pt more than the check asks
    if over > 0:
        ax_a.xaxis.label.set_x(0.5 - over / ax_a.bbox.width)
        fig.canvas.draw()
        LOG.info("Figure 5: x label moved %.2f pt left of the axes centre to stay inside the figure", over * _pt(fig))
    _check_size_layout(fig, ax_a, leg, names, median)
    LOG.info("Figure 5: %.1f x %.1f pt, axes %.1f x %.1f pt, %.1f pt per row", SIZE_W_PT, ROW_H_PT, ax_w, ax_h,
             ax_h / (len(order) - 1 + 2 * ROW_PAD))
    _save(fig, out)


def draw_mix(mix: dict[str, list[tuple[float, float]]], out: Path) -> None:
    """Draw panel (b) (Supplementary Figure S1) and save as PDF and SVG.

    The legend names sample and method in words, so the figure does not rely on the method codes of Figure 5.

    Args:
        mix: Mixing curves.
        out: Output path without suffix.
    """
    _rc()
    fig = plt.figure(figsize=MIX_FIG)
    ax_b = _axes_in(fig, *MIX_MARGINS)
    handles: list[Line2D] = []
    for d in MIX_SETS:
        _, method, _ = NDE_SETS[d]
        col = METHOD_STYLE[method][0]
        gs = [g for g, _ in mix[d]]
        rs = [r for _, r in mix[d]]
        ax_b.plot(gs, rs, color=col, lw=1.0, zorder=2)
        ax_b.plot(gs, rs, zorder=3, **_marker_kw(method, False))
        handles.append(Line2D([], [], color=col, lw=1.0, label=MIX_LABEL[d],
                              **{k: v for k, v in _marker_kw(method, False).items() if k != "linestyle"}))
    _ref_lines(ax_b, [(LOW, "low"), (MODERATE, "moderate"), (HIGH, "high")])
    ax_b.set_xlim(0.9, 3.1)
    ax_b.set_ylim(0.0, MIX_YMAX)
    ax_b.set_xticks(G_VALUES)
    ax_b.set_xticklabels(["1", "1.5", "2", "3"])
    ax_b.set_xlabel("Geometric standard deviation of crack size", fontsize=8)
    ax_b.set_ylabel(r"Item-side dependence coefficient $\rho$", fontsize=8)
    _style_axes(ax_b)
    # two columns in the strip above the "high" line; the script checks that the legend stays above the line and clear of every point
    leg = ax_b.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7, frameon=True,
                      framealpha=1.0, edgecolor="#cccccc", handlelength=1.8, borderpad=0.35, labelspacing=0.3,
                      handletextpad=0.5, columnspacing=0.9, borderaxespad=0.15)
    fig.canvas.draw()
    lb = leg.get_window_extent()
    y_high = ax_b.transData.transform((1.0, HIGH))[1]
    pts = [ax_b.transData.transform((g, r)) for d in MIX_SETS for g, r in mix[d]]
    if lb.y0 <= y_high or any(lb.x0 <= x <= lb.x1 and lb.y0 - 4 <= y <= lb.y1 for x, y in pts):
        raise ValueError("Figure S1: the legend overlaps the high line or a point")
    LOG.info("Figure S1 legend: %.1f pt above the high line", (lb.y0 - y_high) * 72 / fig.dpi)
    _save(fig, out)


def main() -> None:
    """Parse arguments, read the result files, draw Figure 5 (panel a) or Figure S1 (``--panel b``)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--panel", choices=("a", "b"), default="a",
                    help="a: Figure 5, panel (a) (default); b: panel (b), Figure S1")
    ap.add_argument("--review", type=Path, help="review_updates.csv (panel a)")
    ap.add_argument("--mix", type=Path, help="mix_r1.csv (panel b)")
    ap.add_argument("--out", type=Path, required=True, help="output path without suffix")
    a = ap.parse_args()
    if a.panel == "a":
        if a.review is None:
            ap.error("--panel a needs --review")
        c = block_c(a.review)
        b0 = sorted(v["bb0"][0] for v in c.values())
        b1 = sorted(v["cond"][0] for v in c.values())
        LOG.info("block C summary: rho_bb0 median %.4f (%.4f-%.4f); rho_cond median %.4f (%.4f-%.4f); "
                 "every set lower with size: %s", b0[5], b0[0], b0[-1], b1[5], b1[0], b1[-1],
                 all(v["cond"][0] < v["bb0"][0] for v in c.values()))
        draw_size(c, c_medians(a.review), a.out)
    else:
        if a.mix is None:
            ap.error("--panel b needs --mix")
        draw_mix(mix_curves(a.mix), a.out)


if __name__ == "__main__":
    main()
