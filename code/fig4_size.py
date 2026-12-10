"""Figure 5 (file fig4_size): rho without and with crack size; Figure S1: rho over log-normal size distributions.

``--panel a`` (default) draws panel (a) below as ``figs/fig4_size`` (Figure 5), ``--panel b`` panel (b) as
Supplementary Figure S1 (``figs/figS1_sizemix``), its legend naming sample and method in words. Each figure is one
column wide (3.5 in) and has no panel letter.

Panels (all numbers read from stored result files, none written in this script):
  (a) = Figure 5. ``review_updates.csv`` block C, 11 inspection data sets: ``stat == rho_bb0``
      (beta-binomial, no covariate) and ``stat == rho_cond`` (with ln crack size), each with
      ``lo``/``hi``. Data sets sorted by ``rho_bb0`` from large to small. Both points of a data
      set use its Figure 3 marker (the method sets shape and colour; automatic or semi-automatic
      operation is hollow, as in Figures 3, 4 and 8); the point with ln crack size is one size
      smaller and drawn in a lighter tint of the same colour, and a thin grey arrow runs from the
      point without size to the point with size.
  (b) = Figure S1. ``mix_r1.csv`` part B, data sets AET, BRT, CUT, CPT, mixes
      ``lognormal median 1x (...), g=<g>`` for g = 1, 1.5, 2, 3: column ``rho`` against g.
Reference lines are the THERP dependence levels (definitions, not results), named at the right.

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
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
TINT = 0.5  # share of white mixed into the colour of the point with ln crack size
ARROW_GREY = "#777777"
MIX_SETS = ["AET", "BRT", "CUT", "CPT"]
# legend of Figure S1: sample and method in words (no method codes)
MIX_LABEL: dict[str, str] = {"AET": "Sample A, eddy current", "BRT": "Sample B, radiographic",
                             "CUT": "Sample C, ultrasonic", "CPT": "Sample C, penetrant"}
MIX_YMAX = 0.62  # room for the legend above the curves
G_VALUES = [1.0, 1.5, 2.0, 3.0]
# layout in inches: (width, height) and margins (left, bottom, right, top)
SIZE_FIG, SIZE_MARGINS = (3.5, 2.75), (0.46, 0.55, 0.44, 0.08)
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


def _marker_kw(method: str, hollow: bool, size: float = 4.6, tint: float = 0.0) -> dict[str, object]:
    """Marker keyword arguments for a method, filled or hollow (as in fig2_rho_pools.py).

    Args:
        method: Key into METHOD_STYLE.
        hollow: Hollow marker (automatic or semi-automatic operation).
        size: Marker size in points.
        tint: Share of white mixed into face and edge colours (0 keeps the Figure 3 colours).

    Returns:
        Keyword arguments for ``Axes.plot``.
    """
    col, mk = METHOD_STYLE[method]
    light = col in (PALETTE[3], PALETTE[4])
    col_t = _tint(col, tint)
    if hollow:
        return {"marker": mk, "markersize": size, "markerfacecolor": "white", "markeredgecolor": col_t,
                "markeredgewidth": 1.1, "linestyle": "none"}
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
    """Fonts and line widths (Times New Roman, STIX for mathematics)."""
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


def draw_size(c: dict[str, dict[str, tuple[float, float, float]]], out: Path) -> None:
    """Draw panel (a), one column wide (Figure 5), and save as PDF and SVG.

    Args:
        c: Block C values.
        out: Output path without suffix.
    """
    _rc()
    fig = plt.figure(figsize=SIZE_FIG)
    ax_a = _axes_in(fig, *SIZE_MARGINS)
    order = sorted(c, key=lambda d: -c[d]["bb0"][0])
    dx = 0.2
    for i, d in enumerate(order):
        _, method, auto = NDE_SETS[d]
        col = METHOD_STYLE[method][0]
        e0, l0, h0 = c[d]["bb0"]
        e1, l1, h1 = c[d]["cond"]
        ax_a.plot([i - dx, i - dx], [l0, h0], color=col, lw=0.9, solid_capstyle="butt", zorder=1)
        ax_a.plot([i + dx, i + dx], [l1, h1], color=_tint(col, TINT), lw=0.9, solid_capstyle="butt", zorder=1)
        ax_a.annotate("", xy=(i + dx, e1), xytext=(i - dx, e0),
                      arrowprops={"arrowstyle": "-|>,head_length=0.35,head_width=0.16", "color": ARROW_GREY,
                                  "lw": 0.5, "shrinkA": SIZE_BIG / 2 + 0.6, "shrinkB": SIZE_SMALL / 2 + 0.6},
                      zorder=2)
        ax_a.plot([i - dx], [e0], zorder=3, **_marker_kw(method, auto, SIZE_BIG))
        ax_a.plot([i + dx], [e1], zorder=3, **_marker_kw(method, auto, SIZE_SMALL, TINT))
    _ref_lines(ax_a, [(LOW, "low"), (MODERATE, "moderate")])
    ax_a.set_xlim(-0.6, len(order) - 0.4)
    ax_a.set_ylim(0.0, 0.45)
    ax_a.set_xticks(range(len(order)))
    ax_a.set_xticklabels([NDE_SETS[d][0] for d in order], rotation=35, ha="right", rotation_mode="anchor",
                         fontsize=7.5)
    ax_a.tick_params(axis="x", length=0)
    ax_a.set_ylabel(r"Item-side dependence coefficient $\rho$", fontsize=8)
    _style_axes(ax_a)
    grey, grey_t = "#555555", _tint("#555555", TINT)
    ax_a.legend(handles=[
        Line2D([], [], marker="o", markersize=SIZE_BIG, markerfacecolor=grey, markeredgecolor=grey,
               markeredgewidth=0.5, linestyle="none", label="Without crack size"),
        Line2D([], [], marker="o", markersize=SIZE_SMALL, markerfacecolor=grey_t, markeredgecolor=grey_t,
               markeredgewidth=0.5, linestyle="none", label="With ln crack size"),
    ], loc="upper right", fontsize=7, frameon=True, framealpha=1.0, edgecolor="#cccccc", handlelength=1.2,
        borderpad=0.4, labelspacing=0.35, handletextpad=0.5)
    _save(fig, out)


def draw_mix(mix: dict[str, list[tuple[float, float]]], out: Path) -> None:
    """Draw panel (b) alone (Supplementary Figure S1) and save as PDF and SVG.

    The legend names sample and method in words.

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
    ax_b.legend(handles=handles, loc="upper left", fontsize=7, frameon=True, framealpha=1.0,
                edgecolor="#cccccc", handlelength=1.8, borderpad=0.4, labelspacing=0.35, handletextpad=0.5)
    _save(fig, out)


def main() -> None:
    """Parse arguments, read the result files, draw Figure 5 (panel a) or Figure S1 (``--panel b``)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--panel", choices=("a", "b"), default="a",
                    help="a: Figure 5, rho without and with crack size (default); b: Figure S1, size distributions")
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
        draw_size(c, a.out)
    else:
        if a.mix is None:
            ap.error("--panel b needs --mix")
        draw_mix(mix_curves(a.mix), a.out)


if __name__ == "__main__":
    main()
