"""Figure 6 (file fig7_contrasts): rho under two review rules; Figure S3: same or different person; Figure S2: methods.

``--panel a`` (default) draws panel (a) below as ``figs/fig7_contrasts`` (Figure 6), ``--panel b`` panel (b) as
Supplementary Figure S3 (``figs/figS3_sameperson``) and ``--panel c`` panel (c), two methods on the same flaws, as
Supplementary Figure S2 (``figs/figS2_cross``), with the method codes ET, UT, RT, PT spelt out in its legend.
Figures 6 and S3 are one column wide (3.5 in); no figure has a panel letter.

Panels (all numbers read from stored result files, none written in this script):
  (a) Points: ``policy_r1.csv``, ``denom == PRES`` and (dataset, mode, C_scope) in POLICY_CELLS
      (footwear: strict false exclusion, correct conclusion = identification, ``C_scope ==
      C_narrow``); rule A ``rho_A``, rule B ``rho_B``. Intervals: ``policy_twoway.csv`` (item x
      examiner two-way bootstrap, 95%), ``denom == PRES`` and (dataset, mode, C) in TWOWAY_CELLS
      (footwear ``FE_strict`` with ``C == ID``); ``rhoA_twoway_lo``/``hi`` and ``rhoB_twoway_lo``/``hi``.
      The script checks that ``rhoA``/``rhoB`` of policy_twoway.csv equal the points of policy_r1.csv.
  (b) Latent prints 2011 retest: ``selfcheck_r1.csv``, ``scope == FalseNeg``, ``name ==
      rho_self_p169`` (same person, about 7 months later) and ``name == rho_other169_p169``
      (another examiner, all 169). Firearms: ``published_r1.csv``, ``source == Monson 2023``,
      ``error_mode`` starting with ``false elimination``, domain bullets or cartridge cases,
      ``pairing`` same or different; ``rho`` (``rho_lo``, ``rho_hi``).
  (c) = Figure S2. ``nde_pairs.csv`` (cell matrix of the Air Force report), ``analysis == cross_excl`` (pairs of
      two columns with the same technician dropped), datasets in CROSS_PAIRS (five pairs; in FEAxFUT
      ``rho1`` is the automatic eddy current, drawn hollow); ``rho1`` and ``rho2`` (points only,
      marker by method) and ``phi``. The interval of ``phi`` is two-way (``lo``, ``hi`` of
      ``analysis == cross_excl_twoway``, ``stat == phi``: flaws, method-1 columns and method-2
      columns resampled, 95%); its point is checked to equal the ``cross_excl`` point. A short grey
      horizontal line marks sqrt(rho1 * rho2), the geometric mean of the two per-method coefficients.
Reference lines (definitions): THERP low 0.05, moderate 1/7, high 0.5, named at the right of every panel.

Run (from ``spike/``). Figure 6, panel (a):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with matplotlib python -I fig7_contrasts.py --panel a --policy policy_r1.csv --policy-twoway policy_twoway.csv --out ../figs/fig7_contrasts'
Figure S3, panel (b):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with matplotlib python -I fig7_contrasts.py --panel b --selfcheck selfcheck_r1.csv --published published_r1.csv --out ../figs/figS3_sameperson'
Figure S2, panel (c):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with matplotlib python -I fig7_contrasts.py --panel c --pairs nde_pairs.csv --out ../figs/figS2_cross'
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
import matplotlib.transforms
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
}
EDGE_DARK = "#333333"
CROSS_COLOUR = PALETTE[6]
LINK_GREY = "#9a9a9a"
GEO_GREY = "#6e6e6e"

THERP_REF: list[tuple[float, str]] = [(0.05, "low"), (1.0 / 7.0, "moderate"), (0.5, "high")]
Y_LIM = (-0.05, 0.72)

# (dataset, mode, C_scope) -> tick label
POLICY_CELLS: dict[tuple[str, str, str], str] = {
    ("fbi", "FE", "C_narrow"): "Latent\n2011",
    ("latent2025", "FE", "C_narrow"): "Latent\n2025",
    ("footwear", "FE_strict", "C_narrow"): "Footwear",
    ("blood", "TruePrompt_E", "C_narrow"): "erroneous\nexcluded",
    ("blood", "FalsePrompt_D", "C_narrow"): "erroneous\ndefinitive",
}
# the two bloodstain cells in the order of Tables 3 and 6: erroneous excluded first
# the two bloodstain ticks share a group label "Bloodstain" under a thin bracket (a full
# "Bloodstain, ..." tick label is wider than one category)
BLOOD_GROUP = ("Bloodstain", 3, 4)  # label, first and last category index in panel (a)
# policy_twoway.csv (dataset, mode, C) for each POLICY_CELLS key, same order
TWOWAY_CELLS: list[tuple[str, str, str]] = [
    ("fbi", "FE", "ID"),
    ("latent2025", "FE", "ID"),
    ("footwear", "FE_strict", "ID"),
    ("blood", "TruePrompt_E", "D"),
    ("blood", "FalsePrompt_D", "E"),
]
POINT_TOL = 5e-7  # policy_r1.csv stores six decimals
SELF_NAMES = {"same": "rho_self_p169", "different": "rho_other169_p169"}
SELF_SCOPE = "FalseNeg"
FIREARM_DOMAINS: dict[str, str] = {"firearms bullets": "Firearms,\nbullets",
                                   "firearms cartridge cases": "Firearms,\ncartridge cases"}
LATENT_RETEST_LABEL = "Latent prints,\nretest"
# pair code -> (tick label, method of rho1, method of rho2, rho1 automatic)
CROSS_PAIRS: dict[str, tuple[str, str, str, bool]] = {
    "AETxAUT": ("Sample A\nET × UT", "eddy current", "ultrasonic", False),
    "BETxBRT": ("Sample B\nET × RT", "eddy current", "radiographic", False),
    "CUTxCPT": ("Sample C\nUT × PT", "ultrasonic", "penetrant", False),
    "FEHxFUT": ("Sample F\nET × UT", "eddy current", "ultrasonic", False),
    "FEAxFUT": ("Sample F\nET auto × UT", "eddy current", "ultrasonic", True),
}
# method -> code used in the tick labels of Figure S2 (spelt out in its legend)
METHOD_CODE: dict[str, str] = {"eddy current": "ET", "ultrasonic": "UT", "radiographic": "RT", "penetrant": "PT"}

# layout in inches: a one-column frame with the axes of (a) above those of (b), from which the two single-panel
# figures take their axes; Figure S2 on its own
TICK_PT = 7.5  # tick labels; legends and level names 7 pt, axis labels and panel letters 8 pt
MAIN_SIZE = (3.5, 4.45)
MAIN_LEFT, MAIN_RIGHT = 0.46, 0.44  # y label and ticks; THERP level names
MAIN_AX_H = 1.42
MAIN_B_BOTTOM = 0.40  # two-line tick labels of (b)
MAIN_A_BOTTOM = MAIN_B_BOTTOM + MAIN_AX_H + 0.32 + 0.55  # legend of (b), then tick labels and bracket of (a)
BLOOD_LINE_PT = 22  # bracket of the two bloodstain ticks, points below the axis
# single-panel figures: axes width and height (inches) of that frame; the top margin is the one above (a) there (its
# legend), the bottom margins those below each panel
TOP_IN = MAIN_SIZE[1] - MAIN_A_BOTTOM - MAIN_AX_H  # 0.34 in: legend above the axes
A_BOTTOM_IN = 0.55 + 0.03  # tick labels and bloodstain bracket of (a) (0.55 in the frame, plus a margin)
B_BOTTOM_IN = MAIN_B_BOTTOM
CROSS_SIZE = (4.3, 3.0)
CROSS_LEFT, CROSS_RIGHT = 0.46, 0.44
CROSS_BOTTOM, CROSS_AX_H = 0.40, 1.95
GEO_HALF = 0.09  # half width of the geometric-mean line, in category units
CROSS_ANALYSIS = "cross_excl"  # nde_pairs.csv: pairs of one technician dropped
CROSS_TWOWAY = "cross_excl_twoway"  # same pair set, two-way bootstrap (interval of phi)


@dataclass(frozen=True)
class Est:
    """A point estimate with an optional interval.

    Attributes:
        est: Point estimate.
        lo: Interval lower end (NaN if none).
        hi: Interval upper end (NaN if none).
    """

    est: float
    lo: float = math.nan
    hi: float = math.nan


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


def policy_data(path: Path, twoway: Path) -> list[tuple[str, Est, Est]]:
    """Rule A and rule B rho for the five forensic cells, with two-way bootstrap intervals.

    Args:
        path: ``policy_r1.csv`` (points).
        twoway: ``policy_twoway.csv`` (intervals; its points are checked against ``path``).

    Returns:
        (label, rule A, rule B) in the order of POLICY_CELLS.

    Raises:
        KeyError: if a cell is missing.
        ValueError: if a point differs between the two files.
    """
    tw: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in read_csv(twoway):
        key3 = (r["dataset"], r["mode"], r["C"])
        if r["denom"] == "PRES" and key3 in TWOWAY_CELLS:
            tw[key3] = r
    found: dict[tuple[str, str, str], tuple[str, Est, Est]] = {}
    for r in read_csv(path):
        key = (r["dataset"], r["mode"], r["C_scope"])
        if r["denom"] != "PRES" or key not in POLICY_CELLS:
            continue
        t = tw[TWOWAY_CELLS[list(POLICY_CELLS).index(key)]]
        for rule in ("A", "B"):
            if abs(_f(r[f"rho_{rule}"]) - _f(t[f"rho{rule}"])) > POINT_TOL:
                raise ValueError(f"{key} rule {rule}: policy_r1 {r[f'rho_{rule}']} != policy_twoway {t[f'rho{rule}']}")
        a = Est(_f(r["rho_A"]), _f(t["rhoA_twoway_lo"]), _f(t["rhoA_twoway_hi"]))
        b = Est(_f(r["rho_B"]), _f(t["rhoB_twoway_lo"]), _f(t["rhoB_twoway_hi"]))
        found[key] = (POLICY_CELLS[key], a, b)
        LOG.info("policy dataset=%s mode=%s C_scope=%s C=%s -> rule A %.6f (twoway %.6f, %.6f); "
                 "rule B %.6f (twoway %.6f, %.6f); policy_twoway points %s %s", *key, r["C"], a.est, a.lo, a.hi,
                 b.est, b.lo, b.hi, t["rhoA"], t["rhoB"])
    return [found[k] for k in POLICY_CELLS]


def person_data(selfcheck: Path, published: Path) -> list[tuple[str, Est, Est]]:
    """Same person against different person: latent prints retest and two firearms sets.

    Args:
        selfcheck: ``selfcheck_r1.csv``.
        published: ``published_r1.csv``.

    Returns:
        (label, same person, different person) for three groups.

    Raises:
        KeyError: if a row is missing.
    """
    sc: dict[str, Est] = {}
    for r in read_csv(selfcheck):
        if r["scope"] == SELF_SCOPE and r["name"] in SELF_NAMES.values():
            sc[r["name"]] = Est(_f(r["est"]), _f(r["lo"]), _f(r["hi"]))
            LOG.info("selfcheck_r1.csv scope=%s name=%s -> %.4f (%.4f, %.4f) n_events=%s", SELF_SCOPE, r["name"],
                     _f(r["est"]), _f(r["lo"]), _f(r["hi"]), r["n_events"])
    out = [(LATENT_RETEST_LABEL, sc[SELF_NAMES["same"]], sc[SELF_NAMES["different"]])]
    fa: dict[tuple[str, str], Est] = {}
    for r in read_csv(published):
        if (r["source"] == "Monson 2023" and r["error_mode"].startswith("false elimination")
                and r["domain"] in FIREARM_DOMAINS and r["pairing"] in ("same", "different")):
            fa[(r["domain"], r["pairing"])] = Est(_f(r["rho"]), _f(r["rho_lo"]), _f(r["rho_hi"]))
            LOG.info("published_r1.csv source=Monson 2023 domain=%s error_mode=%s pairing=%s -> p=%s rho=%.4f "
                     "(%.4f, %.4f) n_pairs=%s", r["domain"], r["error_mode"], r["pairing"], r["p"], _f(r["rho"]),
                     _f(r["rho_lo"]), _f(r["rho_hi"]), r["n_pairs"])
    for dom, lab in FIREARM_DOMAINS.items():
        out.append((lab, fa[(dom, "same")], fa[(dom, "different")]))
    return out


def cross_data(path: Path) -> list[tuple[str, str, str, bool, Est, Est, Est]]:
    """Per-method rho and cross-method phi for the pairs in CROSS_PAIRS.

    Args:
        path: ``nde_pairs.csv`` (rows with ``analysis == CROSS_ANALYSIS``).

    Returns:
        (label, method 1, method 2, method 1 automatic, rho1, rho2, phi) in the order of CROSS_PAIRS.

    Raises:
        KeyError: if a statistic is missing.
    """
    v: dict[tuple[str, str, str], Est] = {}
    for r in read_csv(path):
        if (r["analysis"] in (CROSS_ANALYSIS, CROSS_TWOWAY) and r["dataset"] in CROSS_PAIRS
                and r["stat"] in ("rho1", "rho2", "phi")):
            key = (r["analysis"], r["dataset"], r["stat"])
            if key in v:
                raise KeyError(f"{path}: {key} appears twice")
            v[key] = Est(_f(r["est"]), _f(r["lo"]), _f(r["hi"]))
    out = []
    for code, (lab, m1, m2, auto1) in CROSS_PAIRS.items():
        r1, r2 = v[(CROSS_ANALYSIS, code, "rho1")], v[(CROSS_ANALYSIS, code, "rho2")]
        p_items, p_two = v[(CROSS_ANALYSIS, code, "phi")], v[(CROSS_TWOWAY, code, "phi")]
        if abs(p_items.est - p_two.est) > POINT_TOL:
            raise ValueError(f"{code}: phi point {CROSS_TWOWAY} {p_two.est} != {CROSS_ANALYSIS} {p_items.est}")
        ph = Est(p_items.est, p_two.lo, p_two.hi)
        LOG.info("nde_pairs.csv analysis=%s dataset=%s -> rho1=%.4f rho2=%.4f phi=%.4f; phi two-way (%s) "
                 "(%.4f, %.4f), flaws only (%.4f, %.4f); sqrt(rho1*rho2)=%.4f", CROSS_ANALYSIS, code, r1.est,
                 r2.est, ph.est, CROSS_TWOWAY, ph.lo, ph.hi, p_items.lo, p_items.hi, math.sqrt(r1.est * r2.est))
        out.append((lab, m1, m2, auto1, r1, r2, ph))
    return out


def _marker_kw(method: str, hollow: bool, size: float = 4.6) -> dict[str, object]:
    """Marker keyword arguments for a method, filled or hollow (as in fig2_rho_pools.py)."""
    col, mk = METHOD_STYLE[method]
    light = col in (PALETTE[3], PALETTE[4])
    if hollow:
        return {"marker": mk, "markersize": size, "markerfacecolor": "white", "markeredgecolor": col,
                "markeredgewidth": 1.1, "linestyle": "none"}
    return {"marker": mk, "markersize": size, "markerfacecolor": col,
            "markeredgecolor": EDGE_DARK if light else col, "markeredgewidth": 0.5, "linestyle": "none"}


def _cross_kw(size: float = 5.0) -> dict[str, object]:
    """Marker keyword arguments for the cross-method coefficient."""
    return {"marker": "x", "markersize": size, "markeredgecolor": CROSS_COLOUR, "markeredgewidth": 1.2,
            "linestyle": "none"}


def _interval(ax: plt.Axes, x: float, e: Est, colour: str) -> None:
    """Vertical interval line at x."""
    if not (math.isnan(e.lo) or math.isnan(e.hi)):
        ax.plot([x, x], [e.lo, e.hi], color=colour, lw=1.0, solid_capstyle="butt", zorder=2)


def _pair(ax: plt.Axes, x: float, left: Est, right: Est, kw_left: dict[str, object],
          kw_right: dict[str, object], colour: str, dx: float = 0.14) -> None:
    """Two points with intervals and a thin connecting line."""
    ax.plot([x - dx, x + dx], [left.est, right.est], color=LINK_GREY, lw=0.6, zorder=1)
    _interval(ax, x - dx, left, colour)
    _interval(ax, x + dx, right, colour)
    ax.plot([x - dx], [left.est], zorder=3, **kw_left)
    ax.plot([x + dx], [right.est], zorder=3, **kw_right)


def _setup(ax: plt.Axes, labels: list[str], letter: str = "") -> None:
    """Common axis formatting: category ticks, THERP reference lines named at the right, panel letter."""
    for y, name in THERP_REF:
        ax.axhline(y, color="#b0b0b0", lw=0.6, zorder=0)
        ax.text(1.02, y, name, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7)
    ax.axhline(0.0, color="#d8d8d8", lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=TICK_PT)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(*Y_LIM)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", labelsize=TICK_PT)
    ax.set_ylabel("Dependence coefficient", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if letter:
        ax.text(0.02, 0.985, letter, transform=ax.transAxes, ha="left", va="top", fontsize=8)


def _legend_above(ax: plt.Axes, handles: list[Line2D], ncol: int = 1) -> None:
    """Legend in the space above the axes, flush with its left edge."""
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=ncol, fontsize=7, frameon=False,
              handletextpad=0.3, borderaxespad=0.0, labelspacing=0.3, columnspacing=1.0)


def _rc() -> None:
    """Fonts and line widths of all panels (Times New Roman, STIX for mathematics)."""
    plt.rcParams.update({**FONT, "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": TICK_PT,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def _axes_in(fig: plt.Figure, left: float, bottom: float, width: float, height: float) -> plt.Axes:
    """Axes placed in inches from the lower left corner of the figure."""
    w, h = fig.get_size_inches()
    return fig.add_axes((left / w, bottom / h, width / w, height / h))


def _save(fig: plt.Figure, out: Path) -> None:
    """Write PDF and SVG."""
    out.parent.mkdir(parents=True, exist_ok=True)
    for suf in (".pdf", ".svg"):
        fig.savefig(out.with_suffix(suf))
        LOG.info("wrote %s", out.with_suffix(suf))
    plt.close(fig)


def draw_policy(policy: list[tuple[str, Est, Est]], out: Path) -> None:
    """Draw panel (a) alone (Figure 6), without a panel letter, and save as PDF and SVG.

    Args:
        policy: Panel (a) data.
        out: Output path without suffix.
    """
    _rc()
    size = (MAIN_SIZE[0], A_BOTTOM_IN + MAIN_AX_H + TOP_IN)
    fig = plt.figure(figsize=size)
    ax_a = _axes_in(fig, MAIN_LEFT, A_BOTTOM_IN, MAIN_SIZE[0] - MAIN_LEFT - MAIN_RIGHT, MAIN_AX_H)
    fc = METHOD_STYLE["forensic examination"][0]

    _setup(ax_a, [p[0] for p in policy])
    for i, (_, a, b) in enumerate(policy):
        _pair(ax_a, i, a, b, _marker_kw("forensic examination", False), _marker_kw("forensic examination", True), fc)
    name, i0, i1 = BLOOD_GROUP
    tf = ax_a.get_xaxis_transform()
    line_off = matplotlib.transforms.ScaledTranslation(0, -BLOOD_LINE_PT / 72, fig.dpi_scale_trans)
    text_off = matplotlib.transforms.ScaledTranslation(0, -(BLOOD_LINE_PT + 2) / 72, fig.dpi_scale_trans)
    ax_a.plot([i0 - 0.38, i1 + 0.38], [0, 0], transform=tf + line_off, color="#555555", lw=0.5, clip_on=False)
    ax_a.text(0.5 * (i0 + i1), 0, name, transform=tf + text_off, ha="center", va="top", fontsize=TICK_PT)
    _legend_above(ax_a, [
        Line2D([], [], label="Rule A: repeat of the same error", **_marker_kw("forensic examination", False)),
        Line2D([], [], label="Rule B: no correct conclusive answer", **_marker_kw("forensic examination", True)),
    ])
    LOG.info("Figure 6 (panel a): %.2f x %.2f in", *size)
    _save(fig, out)


def draw_person(person: list[tuple[str, Est, Est]], out: Path) -> None:
    """Draw panel (b) alone (Supplementary Figure S3), without a panel letter, and save as PDF and SVG.

    Args:
        person: Panel (b) data.
        out: Output path without suffix.
    """
    _rc()
    size = (MAIN_SIZE[0], B_BOTTOM_IN + MAIN_AX_H + TOP_IN)
    fig = plt.figure(figsize=size)
    ax_b = _axes_in(fig, MAIN_LEFT, B_BOTTOM_IN, MAIN_SIZE[0] - MAIN_LEFT - MAIN_RIGHT, MAIN_AX_H)
    fc = METHOD_STYLE["forensic examination"][0]
    _setup(ax_b, [p[0] for p in person])
    for i, (_, same, diff) in enumerate(person):
        _pair(ax_b, i, same, diff, _marker_kw("forensic examination", False), _marker_kw("forensic examination", True),
              fc)
    _legend_above(ax_b, [
        Line2D([], [], label="Same person", **_marker_kw("forensic examination", False)),
        Line2D([], [], label="Different person", **_marker_kw("forensic examination", True)),
    ])
    LOG.info("Figure S3 (panel b): %.2f x %.2f in", *size)
    _save(fig, out)


def draw_cross(cross: list[tuple[str, str, str, bool, Est, Est, Est]], out: Path) -> None:
    """Draw panel (c) alone (Supplementary Figure S2) and save as PDF and SVG.

    The method codes of the tick labels are spelt out in the legend.

    Args:
        cross: Panel (c) data.
        out: Output path without suffix.
    """
    _rc()
    fig = plt.figure(figsize=CROSS_SIZE)
    ax = _axes_in(fig, CROSS_LEFT, CROSS_BOTTOM, CROSS_SIZE[0] - CROSS_LEFT - CROSS_RIGHT, CROSS_AX_H)
    _setup(ax, [p[0] for p in cross])
    dx = 0.2
    for i, (_, m1, m2, auto1, r1, r2, ph) in enumerate(cross):
        ax.plot([i - dx, i, i + dx], [r1.est, ph.est, r2.est], color=LINK_GREY, lw=0.6, zorder=1)
        geo = math.sqrt(r1.est * r2.est)
        ax.plot([i - GEO_HALF, i + GEO_HALF], [geo, geo], color=GEO_GREY, lw=1.4, solid_capstyle="butt", zorder=2)
        _interval(ax, i, ph, CROSS_COLOUR)
        ax.plot([i - dx], [r1.est], zorder=3, **_marker_kw(m1, auto1))
        ax.plot([i + dx], [r2.est], zorder=3, **_marker_kw(m2, False))
        ax.plot([i], [ph.est], zorder=4, **_cross_kw())
    h = [Line2D([], [], label=f"{m.capitalize()} ({code})", **_marker_kw(m, False))
         for m, code in METHOD_CODE.items()]
    h.append(Line2D([], [], label="Eddy current, automatic (ET auto)", **_marker_kw("eddy current", True)))
    h.append(Line2D([], [], label=r"Cross-method $\varphi_{12}$, 95% interval", **_cross_kw()))
    h.append(Line2D([], [], color=GEO_GREY, lw=1.4, solid_capstyle="butt",
                    label=r"Geometric mean $\sqrt{\rho_1 \rho_2}$"))
    _legend_above(ax, h, ncol=2)
    _save(fig, out)


def main() -> None:
    """Parse arguments, read the result files, draw Figure 6 (``--panel a``), S3 (``--panel b``) or S2 (``--panel c``)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--panel", choices=("a", "b", "c"), default="a",
                    help="a: Figure 6, two review rules (default); b: Figure S3, same or different person; "
                         "c: Figure S2, two methods")
    ap.add_argument("--policy", type=Path, help="policy_r1.csv (panel a)")
    ap.add_argument("--policy-twoway", type=Path, help="policy_twoway.csv (panel a)")
    ap.add_argument("--selfcheck", type=Path, help="selfcheck_r1.csv (panel b)")
    ap.add_argument("--published", type=Path, help="published_r1.csv (panel b)")
    ap.add_argument("--pairs", type=Path, help="nde_pairs.csv (panel c)")
    ap.add_argument("--out", type=Path, required=True, help="output path without suffix")
    a = ap.parse_args()
    need = {"a": ("policy", "policy_twoway"), "b": ("selfcheck", "published"), "c": ("pairs",)}[a.panel]
    missing = [n for n in need if getattr(a, n) is None]
    if missing:
        ap.error(f"--panel {a.panel} needs " + ", ".join("--" + n.replace("_", "-") for n in missing))
    if a.panel == "a":
        draw_policy(policy_data(a.policy, a.policy_twoway), a.out)
    elif a.panel == "b":
        draw_person(person_data(a.selfcheck, a.published), a.out)
    else:
        draw_cross(cross_data(a.pairs), a.out)


if __name__ == "__main__":
    main()
