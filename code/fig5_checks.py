"""Figure 7 (file fig5_checks): out-of-sample prediction; Figure S4 (figS4_chain): three-person errors.

``--panel a`` (default) draws Figure 7 (``figs/fig5_checks``), ``--panel b`` Supplementary Figure S4
(``figs/figS4_chain``), each without a panel letter.

Figure 7 (``--panel a``). Figures 5, 6 and 7 stand side by side in one row across the full text width (522 pt), each
in its own minipage at its natural size: Figure 5 163.5 x 160 pt, Figure 6 174 x 160 pt, Figure 7 163.5 x 160 pt
(2.2708 x 2.2222 in; 501 pt in all plus two 10.5 pt gaps); the three axes tops lie 21 pt below the figure tops.
Figure 7 is laid out horizontally (row labels 7.5 pt, values 7 pt, x label 8 pt): five rows (one line each, the 2011
row two lines), the observed line and band, the filled 2011 point with its interval and the open THERP points. The
row-label column is 63.5 pt wide, the axes 98.5 x 95 pt, x from 0 to 0.55 (ticks to 0.5). A header "Predicted with"
and the value "observed 14.1%" stand just above the axes top. The middle row reads "the 2011 coefficient (rho =
...)". Values printed beside the marks: "observed 14.1%" by the observed line, "14.6%" above the filled point, and the
four level predictions by their open circles (zero and low above their circles, zero 1.5 pt right of centre, clear of
the y axis, low 1 pt left, off the observed line; moderate above and 5.5 pt right of its circle; high left of its
circle); the values above circles and above the filled point are 7.5 pt up, so they keep 1 pt from the marks. The
values are block A of ``review_updates.csv``, ``latent2025/FE``, stats ``obs_c2``, ``pred_c2_from_rho2011``,
``pred_c2_zero``, ``pred_c2_low``, ``pred_c2_moderate``, ``pred_c2_high`` (``est``), as ``numbers_map.py`` keys
``oos.*`` (percent), rounded once, half-up, from repr, to the decimals the paper prints; the script stops unless they
print as 14.1, 14.6, 4.1, 8.9, 17.8 and 52. The x label has three lines, "Probability that another examiner / repeats
the false exclusion / (2025 study)", centred under the axes unless it would reach the right edge of the figure, then
shifted left just enough (about 6 pt). The script stops if a text leaves the figure, two texts overlap or a printed
value comes within 1 pt of the observed line, the interval or a marker.

Figure S4 (``--panel b``) has its group titles and legend; the direction of the ratio (observed / chain prediction,
``r1_review_updates.py``: ratio = E3 / chain) is named above the axes either side of the reference line at 1,
"<- prediction too high" left and "prediction too low ->" right.

Panels (all numbers read from stored result files, none written in this script):
  (a) ``review_updates.csv`` block A: dataset ``latent2025/FE``, stats ``pred_c2_zero``,
      ``pred_c2_low``, ``pred_c2_moderate``, ``pred_c2_high`` (points) and
      ``pred_c2_from_rho2011`` (point with lo/hi); observed ``obs_c2`` (est, lo, hi: two-way
      bootstrap) drawn as a vertical line with a band; ``fbi/FE`` ``rho_2011`` labels the row.
  (b) ``review_updates.csv`` block B, ``stat == ratio_obs_chain`` (est, lo, hi) for the five
      forensic cells and the visual data set (its interval: flaws resampled); grouped, sorted within
      group from large to small; log x axis. Every two-way interval is a solid line in the colour of
      its task with the same line width; the visual interval (flaws resampled only) is the thin grey
      dotted line of Figure 3 (style constants imported from ``fig2_rho_pools.py``), named by a grey note "flaws resampled (95%)" right of its upper end
      (the words of the Figure 3 legend entry; the legend beside the inspection rows has no room for
      line entries without covering intervals). An end beyond the axis range is clipped at that
      edge, drawn with an outward arrow head, and logged.
      The 13 inspection miss data sets (Air Force report, cell matrix) come from
      ``--nde-extra nde_twoway_extra.csv``: ``analysis == chain``, ``mode == miss``, ``stat ==
      ratio`` (est; lo, hi: flaw x inspector two-way bootstrap, 95%); each point must equal its block B
      point within the rounding of ``review_updates.csv`` (6 significant digits), else the script
      stops.
      Optional ``--chain-twoway chain_twoway.csv``: the five forensic intervals are replaced by the
      item x person two-way bootstrap ones (``ratio_twoway_lo``, ``ratio_twoway_hi``; row picked by
      ``dataset``, ``mode``, ``denom == PRES``); its ``ratio`` must equal the block B point within the
      rounding of ``review_updates.csv`` (6 significant digits), else the script stops. Without it the
      forensic intervals are the item-only bootstrap of block B.
      Optional ``--derm derm_r1.csv``: a dermoscopy group (Kurvers et al. 2016) with two rows,
      ``denom == PRES``, ``mode`` in (miss, fp): point ``ratio``, interval ``ratio_twoway_lo``,
      ``ratio_twoway_hi`` (lesion x dermatologist two-way bootstrap); labels, colour and marker
      imported from ``fig2_rho_pools.py``.

Run (from ``spike/``). Figure 7, panel (a):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with matplotlib python -I fig5_checks.py --panel a --review review_updates.csv --chain-twoway chain_twoway.csv --nde-extra nde_twoway_extra.csv --derm derm_r1.csv --out ../figs/fig5_checks'
Figure S4, panel (b):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with matplotlib python -I fig5_checks.py --panel b --review review_updates.csv --chain-twoway chain_twoway.csv --nde-extra nde_twoway_extra.csv --derm derm_r1.csv --out ../figs/figS4_chain'
Both panels read the same files and run the same checks, so either run logs every check.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import logging
import math
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.transforms
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script directory
from fig2_rho_pools import DERM_CELLS, GREY_UNCAL, LS_TWOWAY, LS_UNCAL, LW_UNCAL
from fig2_rho_pools import METHOD_STYLE as FIG2_METHOD_STYLE

LOG = logging.getLogger(__name__)

FONT = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
}
PALETTE = ["#332288", "#117733", "#44AA99", "#88CCEE", "#DDCC77", "#CC6677", "#AA4499", "#882255"]

# same colours and shapes as fig2_rho_pools.py
METHOD_STYLE: dict[str, tuple[str, str]] = {
    "forensic comparison": (PALETTE[0], "o"),
    "eddy current": (PALETTE[1], "s"),
    "ultrasonic": (PALETTE[2], "^"),
    "radiographic": (PALETTE[3], "D"),
    "penetrant": (PALETTE[4], "v"),
    "visual": (PALETTE[5], "p"),
    "dermoscopy": FIG2_METHOD_STYLE["dermoscopy"],
}
EDGE_DARK = "#333333"
GREY_REF = "#b0b0b0"
THERP_GREY = "#555555"

# block A rows, top to bottom: (stat, label), under the header A_HEADER; the measured row gets rho_2011 appended
A_ROWS: list[tuple[str, str]] = [
    ("pred_c2_zero", r"zero ($\rho$ = 0)"),
    ("pred_c2_low", r"low ($\rho$ = 0.05)"),
    ("pred_c2_from_rho2011", "the 2011 coefficient"),
    ("pred_c2_moderate", r"moderate ($\rho$ = 1/7)"),
    ("pred_c2_high", r"high ($\rho$ = 0.5)"),
]

A_HEADER = "Predicted with"
# printed values of Figure 7: stat -> (decimals, value the paper prints); percent of the stored est (oos.* keys)
A_VALUES: dict[str, tuple[int, str]] = {
    "obs_c2": (1, "14.1"), "pred_c2_from_rho2011": (1, "14.6"), "pred_c2_zero": (1, "4.1"),
    "pred_c2_low": (1, "8.9"), "pred_c2_moderate": (1, "17.8"), "pred_c2_high": (0, "52"),
}
# where each open-circle value goes, in points from the marker centre: (dx, dy, ha). The observed line runs 18 pt
# right of the zero circle: zero and low above their circles (zero nudged right, clear of the y axis; low nudged left,
# off the observed line), moderate above and nudged right off the observed line, high left of its circle
A_VALUE_POS: dict[str, tuple[float, float, str]] = {
    "pred_c2_zero": (1.5, 7.5, "center"), "pred_c2_low": (-1.0, 7.5, "center"),
    "pred_c2_moderate": (5.5, 7.5, "center"), "pred_c2_high": (-5.0, 0.0, "right"),
}
# Figure 7 in the row of Figures 5, 6 and 7: 163.5 x 160 pt (Figure 6 is 174 pt wide; 501 pt in all plus
# two 10.5 pt gaps fill the 522 pt text width); axes top 21 pt below the figure top, as in Figures 5 and 6, with the
# header and the observed value above it. Layout in points.
ROW_H_PT, ROW_TOP_PT = 160.0, 21.0
A_W_PT = 163.5
A_LEFT_PT, A_RIGHT_PT, A_BOTTOM_PT = 63.5, 1.5, 44.0  # row labels; right edge; x ticks and the three-line x label
A_XMAX = 0.55  # the high prediction (0.52) and its circle stay inside
A_XTICKS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
A_YLIM = (len(A_ROWS) - 1 + 0.45, -0.62)  # rows top to bottom; the room above the top row holds the zero value
A_XLABEL = "Probability that another examiner\nrepeats the false exclusion\n(2025 study)"
HEAD_LIFT_PT = 1.5  # header and observed value this far above the axes top
OBS_DX_PT = 2.0  # observed value this far right of the observed line
FIG_EDGE_PT = 0.5  # every text stays at least this far inside the figure
S4_TOP_EXTRA_IN = 0.16  # room above the axes of Figure S4 for the two direction labels

FORENSIC_CELLS: dict[str, str] = {
    "fbi/FE": "Latent prints 2011, false exclusion",
    "latent2025/FE": "Latent prints 2025, false exclusion",
    "footwear/FE_strict": "Footwear, false exclusion",
    "blood/FalsePrompt_D": "Bloodstain, erroneous definitive",
    "blood/TruePrompt_E": "Bloodstain, erroneous excluded",
}
# inspection data sets: code -> (short name, method, automatic)
NDE_SETS: dict[str, tuple[str, str, bool]] = {
    "AET": ("A ET", "eddy current", False),
    "AUT": ("A UT", "ultrasonic", False),
    "AUA": ("A UT semi-auto", "ultrasonic", True),
    "BET": ("B ET", "eddy current", False),
    "BEO": ("B ET overhead", "eddy current", False),
    "BRT": ("B RT", "radiographic", False),
    "CUT": ("C UT", "ultrasonic", False),
    "CPT": ("C PT", "penetrant", False),
    "EEH": ("E ET", "eddy current", False),
    "EEA": ("E ET auto", "eddy current", True),
    "FEH": ("F ET", "eddy current", False),
    "FEA": ("F ET auto", "eddy current", True),
    "FUT": ("F UT", "ultrasonic", False),
}
VISUAL_KEY = "visual/spencer1-15"
GROUP_TITLES = {
    "forensic": "Forensic examination",
    "derm": "Dermoscopy",
    "nde": "Aircraft inspection, misses",
    "visual": "Visual inspection",
}
X_MIN, X_MAX = 0.5, 4.0
# interval line width in panel (b); 1.2 pt so that thin rows do not look thinner than the rest when
# a viewer rasterises the page at low resolution (all rows are drawn alike in the PDF and SVG)
INTERVAL_LW = 1.2
# text beside the dotted visual interval (the legend entry of the same line in Figure 3)
VISUAL_NOTE = "flaws resampled (95%)"
# group titles of panel (b) start this far left of its axes (0.190 of 7.0 in)
HEAD_IN = 0.190 * 7.0
# layout of (b) in inches: space for row labels and group titles, axes width 0.310 x 7.0 in, right margin
# 0.020 x 7.0 in. Panel (a) is laid out in points (A_W_PT and the rest above)
B_LEFT_IN, B_AX_W_IN, B_RIGHT_IN = (0.670 - 0.190 - 0.245) * 7.0 + 0.04, 0.310 * 7.0, 0.020 * 7.0


@dataclass(frozen=True)
class Row:
    """One row of panel (b).

    Attributes:
        label: Row label.
        method: Key into METHOD_STYLE.
        hollow: Hollow marker (automatic or semi-automatic operation).
        est: Observed / chain-prediction ratio.
        lo: Interval lower end.
        hi: Interval upper end.
    """

    label: str
    method: str
    hollow: bool
    est: float
    lo: float
    hi: float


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


def block_a(rows: list[dict[str, str]]) -> dict[str, tuple[float, float, float]]:
    """Block A statistics.

    Args:
        rows: All rows of ``review_updates.csv``.

    Returns:
        stat -> (est, lo, hi), for ``latent2025/FE`` plus ``rho_2011`` from ``fbi/FE``.

    Raises:
        KeyError: if a needed statistic is missing.
    """
    out: dict[str, tuple[float, float, float]] = {}
    for r in rows:
        if r["block"] != "A":
            continue
        if (r["dataset"], r["stat"]) == ("fbi/FE", "rho_2011") or r["dataset"] == "latent2025/FE":
            out[r["stat"]] = (_f(r["est"]), _f(r["lo"]), _f(r["hi"]))
            LOG.info("block A, dataset == %s, stat == %s -> est %.4f [%s, %s]", r["dataset"], r["stat"],
                     _f(r["est"]), r["lo"], r["hi"])
    need = [s for s, _ in A_ROWS] + ["obs_c2", "rho_2011"]
    missing = [s for s in need if s not in out]
    if missing:
        raise KeyError(f"block A: missing {missing}")
    return out


def a_printed(a: dict[str, tuple[float, float, float]]) -> dict[str, str]:
    """Printed percentages of Figure 7, checked against the paper.

    Rounded once, half-up, from the stored value as printed by repr and multiplied by 100.

    Args:
        a: Block A statistics (``block_a``).

    Returns:
        stat -> printed number, without the percent sign.

    Raises:
        ValueError: if a value does not print as in the paper.
    """
    out: dict[str, str] = {}
    for stat, (dec, expect) in A_VALUES.items():
        d = Decimal(repr(float(a[stat][0]))) * 100
        out[stat] = str(d.quantize(Decimal(1).scaleb(-dec), rounding=ROUND_HALF_UP))
        LOG.info("Figure 7 value: latent2025/FE %s est %s -> %s%%", stat, repr(a[stat][0]), out[stat])
        if out[stat] != expect:
            raise ValueError(f"Figure 7: {stat} prints as {out[stat]}, the paper has {expect}")
    return out


def _rounding_tol(text: str) -> float:
    """Half a unit in the last printed digit of a CSV number, and at least 1e-6."""
    mant = text.lower().split("e")[0]
    exp = int(text.lower().split("e")[1]) if "e" in text.lower() else 0
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    return max(1e-6, 0.5 * 10.0 ** (exp - decimals))


def chain_twoway_intervals(path: Path, review_rows: list[dict[str, str]]) -> dict[str, tuple[float, float]]:
    """Two-way bootstrap intervals of the forensic ratios, checked against block B.

    Args:
        path: ``chain_twoway.csv``.
        review_rows: All rows of ``review_updates.csv``.

    Returns:
        Forensic cell key (``dataset/mode``) -> (``ratio_twoway_lo``, ``ratio_twoway_hi``).

    Raises:
        KeyError: if a forensic cell is missing from the file.
        ValueError: if a point differs from block B beyond its rounding.
    """
    est_text = {r["dataset"]: r["est"] for r in review_rows
                if r["block"] == "B" and r["stat"] == "ratio_obs_chain"}
    found: dict[str, tuple[float, float]] = {}
    for r in read_csv(path):
        k = f"{r['dataset']}/{r['mode']}"
        if r["denom"] != "PRES" or k not in FORENSIC_CELLS:
            continue
        pt, lo, hi = _f(r["ratio"]), _f(r["ratio_twoway_lo"]), _f(r["ratio_twoway_hi"])
        diff = abs(pt - float(est_text[k]))
        tol = _rounding_tol(est_text[k])
        LOG.info("chain_twoway, dataset == %s, mode == %s, denom == PRES -> ratio %.6f [%.4f, %.4f]; "
                 "block B est %s, |diff| %.2e (tolerance %.1e)", r["dataset"], r["mode"], pt, lo, hi,
                 est_text[k], diff, tol)
        if diff > tol:
            raise ValueError(f"chain_twoway {k}: ratio {pt} differs from block B {est_text[k]}")
        found[k] = (lo, hi)
    missing = [k for k in FORENSIC_CELLS if k not in found]
    if missing:
        raise KeyError(f"chain_twoway: missing {missing}")
    return found


def nde_chain_ratios(path: Path, review_rows: list[dict[str, str]]) -> dict[str, tuple[float, float, float]]:
    """Observed / chain ratio of the 13 inspection miss pools with two-way bootstrap intervals.

    Args:
        path: ``nde_twoway_extra.csv``.
        review_rows: All rows of ``review_updates.csv`` (block B points, for the check).

    Returns:
        Data set code -> (ratio, lo, hi).

    Raises:
        KeyError: if a data set of NDE_SETS is missing or appears twice.
        ValueError: if a point differs from block B beyond its rounding.
    """
    est_text = {r["dataset"]: r["est"] for r in review_rows
                if r["block"] == "B" and r["stat"] == "ratio_obs_chain"}
    found: dict[str, tuple[float, float, float]] = {}
    for r in read_csv(path):
        if r["analysis"] != "chain" or r["mode"] != "miss" or r["stat"] != "ratio":
            continue
        code = r["dataset"]
        if code in found:
            raise KeyError(f"{path}: chain ratio of {code} appears twice")
        pt, lo, hi = _f(r["est"]), _f(r["lo"]), _f(r["hi"])
        diff = abs(pt - float(est_text[code]))
        tol = _rounding_tol(est_text[code])
        LOG.info("nde_twoway_extra, analysis == chain, dataset == %s, mode == miss, stat == ratio -> %.6f "
                 "[%.4f, %.4f]; block B est %s, |diff| %.2e (tolerance %.1e)", code, pt, lo, hi, est_text[code],
                 diff, tol)
        if diff > tol:
            raise ValueError(f"nde_twoway_extra {code}: ratio {pt} differs from block B {est_text[code]}")
        found[code] = (pt, lo, hi)
    if set(found) != set(NDE_SETS):
        raise KeyError(f"nde_twoway_extra: chain ratios for {sorted(found)}, expected {sorted(NDE_SETS)}")
    return found


def derm_rows(path: Path) -> list[Row]:
    """Two skin-lesion rows with two-way bootstrap intervals.

    Args:
        path: ``derm_r1.csv``.

    Returns:
        Rows in the order of DERM_CELLS.

    Raises:
        KeyError: if a mode is missing.
    """
    found: dict[str, Row] = {}
    for r in read_csv(path):
        if r["denom"] == "PRES" and r["mode"] in DERM_CELLS:
            row = Row(DERM_CELLS[r["mode"]], "dermoscopy", False, _f(r["ratio"]), _f(r["ratio_twoway_lo"]),
                      _f(r["ratio_twoway_hi"]))
            LOG.info("derm, denom == PRES, mode == %s -> ratio %.6f [%.4f, %.4f]", r["mode"], row.est, row.lo,
                     row.hi)
            found[r["mode"]] = row
    missing = [k for k in DERM_CELLS if k not in found]
    if missing:
        raise KeyError(f"derm: missing modes {missing}")
    return [found[k] for k in DERM_CELLS]


def block_b(rows: list[dict[str, str]], chain_twoway: dict[str, tuple[float, float]] | None = None,
            derm: list[Row] | None = None,
            nde_extra: dict[str, tuple[float, float, float]] | None = None) -> list[tuple[str, list[Row]]]:
    """Block B ratio rows, grouped.

    Args:
        rows: All rows of ``review_updates.csv``.
        chain_twoway: Two-way intervals for the forensic cells, or None to keep block B's.
        derm: Skin-lesion rows, or None to leave the group out.
        nde_extra: Inspection ratios with two-way intervals (``nde_chain_ratios``), or None to keep
            block B's.

    Returns:
        (group title, rows sorted large to small) for forensic, skin lesions (if given),
        inspection, visual.

    Raises:
        KeyError: if a data set is missing.
    """
    ratio = {r["dataset"]: (_f(r["est"]), _f(r["lo"]), _f(r["hi"])) for r in rows
             if r["block"] == "B" and r["stat"] == "ratio_obs_chain"}
    for k, v in ratio.items():
        LOG.info("block B, dataset == %s, stat == ratio_obs_chain -> est %.4f [%.4f, %.4f]", k, *v)
    forensic = []
    for k, lab in FORENSIC_CELLS.items():
        est, lo, hi = ratio[k]
        if chain_twoway is not None:
            lo, hi = chain_twoway[k]
        forensic.append(Row(lab, "forensic comparison", False, est, lo, hi))
    nde_src = nde_extra if nde_extra is not None else ratio
    nde = [Row(lab, m, auto, *nde_src[k]) for k, (lab, m, auto) in NDE_SETS.items()]
    visual = [Row("Spencer 1996, flaws 1–15", "visual", False, *ratio[VISUAL_KEY])]
    if len(ratio) != len(forensic) + len(nde) + len(visual):
        raise KeyError(f"block B: {len(ratio)} ratio rows, unexpected data sets {sorted(ratio)}")
    groups = [(GROUP_TITLES["forensic"], forensic)]
    if derm is not None:
        groups.append((GROUP_TITLES["derm"], derm))
    groups += [(GROUP_TITLES["nde"], nde), (GROUP_TITLES["visual"], visual)]
    return [(t, sorted(g, key=lambda r: -r.est)) for t, g in groups]


def _marker_kw(method: str, hollow: bool, size: float = 4.6) -> dict[str, object]:
    """Marker keyword arguments for a method, filled or hollow (as in fig2_rho_pools.py)."""
    col, mk = METHOD_STYLE[method]
    light = col in (PALETTE[3], PALETTE[4])
    if hollow:
        return {"marker": mk, "markersize": size, "markerfacecolor": "white", "markeredgecolor": col,
                "markeredgewidth": 1.1, "linestyle": "none"}
    return {"marker": mk, "markersize": size, "markerfacecolor": col,
            "markeredgecolor": EDGE_DARK if light else col, "markeredgewidth": 0.5, "linestyle": "none"}


def draw_a(ax: plt.Axes, a: dict[str, tuple[float, float, float]]) -> list[plt.Text]:
    """Panel (a): predictions under each dependence level against the observed value, values printed.

    Args:
        ax: The axes, already placed.
        a: Block A statistics.

    Returns:
        The header, the observed value and the five printed predictions (for the layout check).
    """
    shown = a_printed(a)
    obs, olo, ohi = a["obs_c2"]
    ax.axvspan(olo, ohi, color=PALETTE[3], alpha=0.25, lw=0, zorder=0)
    ax.axvline(obs, color=PALETTE[0], lw=1.0, zorder=1)
    # observed value just above the top of its line, header of the row labels just above the top of the axes,
    # right-aligned with the row labels (tick label pad 3 pt)
    notes = [ax.annotate(f"observed {shown['obs_c2']}%", xy=(obs, 1.0), xycoords=("data", "axes fraction"),
                         xytext=(OBS_DX_PT, HEAD_LIFT_PT), textcoords="offset points", ha="left", va="bottom",
                         fontsize=7, color=PALETTE[0], annotation_clip=False),
             ax.annotate(A_HEADER, xy=(0.0, 1.0), xycoords="axes fraction", xytext=(-3.0, HEAD_LIFT_PT),
                         textcoords="offset points", ha="right", va="bottom", fontsize=7.5, annotation_clip=False)]
    labels = []
    for i, (stat, label) in enumerate(A_ROWS):
        est, lo, hi = a[stat]
        if stat == "pred_c2_from_rho2011":
            ax.plot([lo, hi], [i, i], color=PALETTE[0], lw=1.1, solid_capstyle="butt", zorder=2)
            ax.plot([est], [i], zorder=3, **_marker_kw("forensic comparison", False, 5.0))
            label = rf"{label}" + "\n" + rf"($\rho$ = {a['rho_2011'][0]:.3f})"
            # above the point, its left end just right of the observed line (which runs through the point); 7.5 pt up,
            # like the values of the open circles
            notes.append(ax.annotate(f"{shown[stat]}%", xy=(obs, i), xytext=(2.5, 7.5), textcoords="offset points",
                                     ha="left", va="center", fontsize=7, color=PALETTE[0], zorder=4))
        else:
            ax.plot([est], [i], marker="o", markersize=4.6, markerfacecolor="white",
                    markeredgecolor=THERP_GREY, markeredgewidth=1.1, linestyle="none", zorder=3)
            dx, dy, ha = A_VALUE_POS[stat]
            notes.append(ax.annotate(f"{shown[stat]}%", xy=(est, i), xytext=(dx, dy), textcoords="offset points",
                                     ha=ha, va="center", fontsize=7, color=THERP_GREY, zorder=4))
        labels.append(label)
    ax.set_yticks(range(len(A_ROWS)))
    ax.set_yticklabels(labels, fontsize=7.5)
    for t in ax.get_yticklabels():
        t.set_multialignment("right")
    ax.set_ylim(*A_YLIM)
    ax.set_xlim(0.0, A_XMAX)
    ax.set_xticks(A_XTICKS)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlabel(A_XLABEL, fontsize=8)
    return notes


def draw_b(ax: plt.Axes, groups: list[tuple[str, list[Row]]], fig: plt.Figure) -> None:
    """Panel (b): observed three-person error over the chained prediction, log scale."""
    ticks: list[float] = []
    labels: list[str] = []
    headers: list[tuple[float, str]] = []
    y = 0.0
    for gi, (title, rows) in enumerate(groups):
        y += 0.9 if gi == 0 else 1.45
        headers.append((y - 0.05, title))
        y += 0.1
        for r in rows:
            y += 1.0
            ticks.append(y)
            labels.append(r.label)
            col = METHOD_STYLE[r.method][0]
            lo, hi = r.lo, r.hi
            # every row: interval in the colour of its task, width INTERVAL_LW, solid (two-way
            # resampling); the visual inspection row (flaws resampled only) in the thin grey dotted
            # style of Figure 3 (fig2_rho_pools.py); an end beyond the axis is clipped at the edge and
            # marked with an arrow head pointing outwards
            if r.method == "visual":
                line = {"color": GREY_UNCAL, "lw": LW_UNCAL, "ls": LS_UNCAL}
            else:
                line = {"color": col, "lw": INTERVAL_LW, "ls": LS_TWOWAY}
            if lo <= X_MIN:
                LOG.info("panel (b): %s lower end %.4f at or below %.2f, clipped to the axis edge", r.label,
                         r.lo, X_MIN)
                lo = X_MIN
                ax.annotate("", xy=(X_MIN, y), xytext=(X_MIN * 1.18, y),
                            arrowprops={"arrowstyle": "->", "color": line["color"], "lw": line["lw"],
                                        "shrinkA": 0, "shrinkB": 0}, zorder=2)
            if hi >= X_MAX:
                LOG.info("panel (b): %s upper end %.4f at or above %.2f, clipped to the axis edge", r.label,
                         r.hi, X_MAX)
                hi = X_MAX
                ax.annotate("", xy=(X_MAX, y), xytext=(X_MAX / 1.18, y),
                            arrowprops={"arrowstyle": "->", "color": line["color"], "lw": line["lw"],
                                        "shrinkA": 0, "shrinkB": 0}, zorder=2, annotation_clip=False)
            ax.plot([lo, hi], [y, y], solid_capstyle="butt", zorder=1, **line)
            ax.plot([r.est], [y], zorder=3, **_marker_kw(r.method, r.hollow))
            if r.method == "visual":  # name the interval kind beside the one dotted line (the legend
                # beside the inspection rows has no room for line entries)
                ax.annotate(VISUAL_NOTE, xy=(hi, y), xytext=(4.0, 0.0), textcoords="offset points", ha="left",
                            va="center", fontsize=7, color=GREY_UNCAL)
    ax.axvline(1.0, color="#888888", lw=0.7, ls=(0, (3.0, 2.0)), zorder=0)
    # direction of the ratio (observed / chain prediction), above the axes either side of the line at 1
    for dx, ha, text in ((-4.0, "right", r"$\leftarrow$ prediction too high"),
                         (4.0, "left", r"prediction too low $\rightarrow$")):
        ax.annotate(text, xy=(1.0, 1.0), xycoords=("data", "axes fraction"), xytext=(dx, 3.0),
                    textcoords="offset points", ha=ha, va="bottom", fontsize=7, color="#555555",
                    annotation_clip=False)
    ax.set_xscale("log")
    ax.set_xlim(X_MIN, X_MAX)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.5, 1.0, 2.0, 4.0]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.5", "1", "2", "4"]))
    ax.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator([0.6, 0.7, 0.8, 0.9, 1.5, 3.0]))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(axis="x", which="minor", length=1.5, width=0.5)
    ax.set_ylim(y + 0.7, 0.0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlabel(r"Observed $\div$ chain prediction $p\,c_2^{\,2}$", fontsize=8)
    left = ax.get_position().x0
    head_tf = matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData)
    head_x = left - HEAD_IN / fig.get_size_inches()[0]  # 0.190 of 7.0 in
    for yh, title in headers:
        ax.text(head_x, yh, title, transform=head_tf, ha="left", va="center", fontsize=7.5)
    names = {"forensic comparison": "Forensic"}
    methods = ["forensic comparison"]
    if any(r.method == "dermoscopy" for _, rows in groups for r in rows):
        methods.append("dermoscopy")
    methods += ["eddy current", "ultrasonic", "radiographic", "penetrant"]
    handles = [Line2D([], [], label=names.get(m, m.capitalize()), **_marker_kw(m, False)) for m in methods]
    handles.append(Line2D([], [], label="Visual", **_marker_kw("visual", False)))
    handles.append(Line2D([], [], label="Automatic", **_marker_kw("eddy current", True)))
    # legend beside the inspection rows, its top at the inspection group title: the
    # semi-automatic ultrasonic row (last inspection row) has an interval across the whole axis, which a
    # legend in the lower right corner would cover; the other inspection intervals end below 1.6
    y_nde = next(yh for yh, title in headers if title == GROUP_TITLES["nde"])
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, y_nde),
              bbox_transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData),
              fontsize=7, frameon=True, framealpha=1.0, edgecolor="#cccccc", handlelength=1.2, borderpad=0.4,
              labelspacing=0.3, handletextpad=0.5)


def _span(counts: list[int]) -> float:
    """Height of panel (b) in row units, as laid out by draw_b, for the given rows per group."""
    return sum((0.9 if gi == 0 else 1.45) + 0.1 + n for gi, n in enumerate(counts)) + 0.7


SPAN_BASE = _span([5, 13, 1])  # original layout: forensic, inspection, visual


def _rc() -> None:
    """Fonts and line widths (global figure rules: Times New Roman, STIX for mathematics)."""
    plt.rcParams.update({**FONT, "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7.5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 0})


def _finish(ax: plt.Axes) -> None:
    """Spines and x tick labels as in the two-panel figure."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", labelsize=7.5)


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


def _line_hits(ax: plt.Axes, box: matplotlib.transforms.Bbox, pad: float) -> list[str]:
    """Lines and markers of the axes (the observed line included) that touch a display box.

    Args:
        ax: Axes whose ``lines`` are tested.
        box: Box in display units.
        pad: Clearance in display units added around the box.

    Returns:
        A short description of every element that touches the box.
    """
    b = matplotlib.transforms.Bbox.from_extents(box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad)
    hits = []
    for ln in ax.lines:
        tpath = ln.get_transform().transform_path(ln.get_path())
        if ln.get_linestyle() not in ("None", "", " ") and len(tpath.vertices) > 1 and tpath.intersects_bbox(b, False):
            hits.append(f"line {ln.get_xydata().tolist()}")
        if ln.get_marker() not in (None, "None", "", " "):
            r = (ln.get_markersize() + ln.get_markeredgewidth()) / 2 / _pt(ax.figure)  # outer edge of the outline
            for x, y in tpath.vertices:  # distance from the marker centre to the padded box
                if math.hypot(max(b.x0 - x, 0.0, x - b.x1), max(b.y0 - y, 0.0, y - b.y1)) < r:
                    hits.append(f"marker {ln.get_xydata().tolist()}")
    return hits


def _check_a_layout(fig: plt.Figure, ax: plt.Axes, notes: list[plt.Text]) -> None:
    """Stop unless every text of Figure 7 lies inside the figure, no two texts overlap and the printed values miss
    the observed line, the interval and every marker.

    Args:
        fig: The figure, drawn.
        ax: Its axes.
        notes: Header, observed value and the five printed predictions (``draw_a``).

    Raises:
        ValueError: on the first problem found.
    """
    edge = FIG_EDGE_PT / _pt(fig)
    fb = fig.bbox
    texts = [t for t in ax.get_xticklabels() + ax.get_yticklabels() if t.get_text()] + [ax.xaxis.label] + notes
    boxes = [(t.get_text(), t.get_window_extent()) for t in texts]
    for name, b in boxes:
        if b.x0 < fb.x0 + edge or b.x1 > fb.x1 - edge or b.y0 < fb.y0 + edge or b.y1 > fb.y1 - edge:
            raise ValueError(f"Figure 7: {name!r} reaches the figure edge ({b.bounds})")
    for i, (n1, b1) in enumerate(boxes):
        for n2, b2 in boxes[i + 1:]:
            if b1.overlaps(b2):
                raise ValueError(f"Figure 7: {n1!r} overlaps {n2!r}")
    for t in notes:
        hits = _line_hits(ax, t.get_window_extent(), 1.0 / _pt(fig))
        if hits:
            raise ValueError(f"Figure 7: {t.get_text()!r} touches {hits}")
    LOG.info("Figure 7 layout: %d texts inside the figure, none overlapping; printed values clear of lines and "
             "markers by 1 pt", len(boxes))


def draw_panel_a(a: dict[str, tuple[float, float, float]], out: Path) -> None:
    """Draw Figure 7 (panel (a)) for the row of Figures 5-7, without a panel letter, as PDF and SVG.

    Args:
        a: Block A statistics.
        out: Output path without suffix.

    Raises:
        ValueError: if a text leaves the figure, two texts overlap or a printed value touches a line or marker.
    """
    _rc()
    fig = plt.figure(figsize=(A_W_PT / 72.0, ROW_H_PT / 72.0))
    ax_w = A_W_PT - A_LEFT_PT - A_RIGHT_PT
    ax_h = ROW_H_PT - A_BOTTOM_PT - ROW_TOP_PT
    ax = fig.add_axes((A_LEFT_PT / A_W_PT, A_BOTTOM_PT / ROW_H_PT, ax_w / A_W_PT, ax_h / ROW_H_PT))
    notes = draw_a(ax, a)
    _finish(ax)
    fig.canvas.draw()
    # the x label is wider than the axes: centred under them unless that would reach the right edge of the figure
    lab = ax.xaxis.label.get_window_extent()
    over = lab.x1 - (fig.bbox.x1 - (FIG_EDGE_PT + 0.25) / _pt(fig))  # 0.25 pt more than the check asks
    if over > 0:
        ax.xaxis.label.set_x(0.5 - over / ax.bbox.width)
        fig.canvas.draw()
        LOG.info("Figure 7: x label moved %.2f pt left of the axes centre to stay inside the figure", over * _pt(fig))
    _check_a_layout(fig, ax, notes)
    LOG.info("Figure 7 (panel a): %.1f x %.1f pt, axes %.1f x %.1f pt, %.1f pt per row", A_W_PT, ROW_H_PT,
             ax_w, ax_h, ax_h / (A_YLIM[0] - A_YLIM[1]))
    _save(fig, out)


def draw_panel_b(groups: list[tuple[str, list[Row]]], out: Path) -> None:
    """Draw panel (b) (Figure S4), without a panel letter, and save as PDF and SVG.

    Args:
        groups: Block B rows.
        out: Output path without suffix.
    """
    _rc()
    # panel (b) keeps the row spacing of the 19-row, three-group layout (3.2 in tall); extra rows
    # make the figure taller, with the same bottom and top margins in inches
    bottom, top_b = 0.56, 0.16 + S4_TOP_EXTRA_IN
    b_height = 2.48 * _span([len(g) for _, g in groups]) / SPAN_BASE
    size = (B_LEFT_IN + B_AX_W_IN + B_RIGHT_IN, bottom + b_height + top_b)
    fig = plt.figure(figsize=size)
    ax = fig.add_axes((B_LEFT_IN / size[0], bottom / size[1], B_AX_W_IN / size[0], b_height / size[1]))
    LOG.info("Figure S4 (panel b): %.2f x %.2f in (axes %.2f in high)", *size, b_height)
    draw_b(ax, groups, fig)
    _finish(ax)
    _save(fig, out)


def main() -> None:
    """Parse arguments, read the result files, run the checks, draw Figure 7 (``--panel a``) or S4 (``--panel b``)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--panel", choices=("a", "b"), default="a",
                    help="a: Figure 7, out-of-sample prediction (default); b: Figure S4, three-person errors")
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--chain-twoway", type=Path, default=None,
                    help="chain_twoway.csv; omit to keep the item-only intervals of the forensic rows")
    ap.add_argument("--nde-extra", type=Path, default=None,
                    help="nde_twoway_extra.csv; omit to keep the flaw-only intervals of the inspection rows")
    ap.add_argument("--derm", type=Path, default=None, help="derm_r1.csv; omit to leave the skin-lesion rows out")
    ap.add_argument("--out", type=Path, required=True, help="output path without suffix")
    args = ap.parse_args()

    rows = read_csv(args.review)
    a = block_a(rows)
    tw = chain_twoway_intervals(args.chain_twoway, rows) if args.chain_twoway is not None else None
    if tw is None:
        LOG.info("panel (b): forensic intervals are the item-only bootstrap of block B")
    else:
        LOG.info("panel (b): forensic intervals are the two-way bootstrap of %s", args.chain_twoway)
    nx = nde_chain_ratios(args.nde_extra, rows) if args.nde_extra is not None else None
    LOG.info("panel (b): inspection intervals are %s", "the flaw-only bootstrap of block B" if nx is None
             else f"the two-way bootstrap of {args.nde_extra}")
    groups = block_b(rows, tw, derm_rows(args.derm) if args.derm is not None else None, nx)
    obs, olo, ohi = a["obs_c2"]
    inside = [s for s, _ in A_ROWS if olo <= a[s][0] <= ohi]
    LOG.info("panel (a): observed %.4f [%.4f, %.4f]; predictions inside the observed interval: %s",
             obs, olo, ohi, inside)
    for title, g in groups:
        ests = [r.est for r in g]
        LOG.info("panel (b): %s ratio %.3f-%.3f; intervals containing 1: %s", title, min(ests), max(ests),
                 [r.label for r in g if r.lo <= 1.0 <= r.hi])
    if args.panel == "a":
        draw_panel_a(a, args.out)
    else:
        draw_panel_b(groups, args.out)


if __name__ == "__main__":
    main()
