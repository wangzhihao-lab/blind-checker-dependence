"""Figure 1 (file ``fig1_overview``): from a blind check to a dependence level.

Three panels read from left to right, and one arrow that leads back to the start:
  (a) a blind check: two people judge the same item, the second without seeing the first result, and the dependence
      equation c = p + rho (1 - p) gives the probability that the second errs too;
  (b) the data: the item pools of the three domains and, drawn cell by cell from ``havecracks_matrix.csv``, the two
      pools of misses with the highest and the lowest coefficient, radiography of sample B and ultrasonic inspection of
      sample C. Rows (cracks) and columns (inspectors) are sorted by miss rate. The split bar gives the shares of the
      variance of the misses that lie between cracks (the item-side coefficient rho) and between inspectors (the
      person-side coefficient), the white rest labelled "remaining variance" (or "remaining" where that does not fit);
      below it are the miss rate p and the probability c of a second miss;
  (c) the THERP levels on the scale of rho, named flush right and joined to the scale by faint dashed lines; the two
      pools of (b) are large dots on the scale, and every other pool of misses is a small mark beside it at its height,
      moved sideways only where marks would overlap: a diamond for the five forensic and skin-lesion pools, a dot for
      the aircraft pools (domain column of ``pools_summary.csv``).

The figure is drawn in points at the width of the single-column text block (6.3 in), so a size given here is the size
on paper; no text is smaller than 8 pt. Colours: an error is indigo, the item side green, the person side rose; these
three keep their meaning in all panels. The item and the two people in (a) and the aircraft in (b) are drawn here as
flat two-tone vector shapes after reference pictures the authors chose, in the other palette colours (light blue, teal,
sand) with their tints, so that no icon takes a colour that means something. The fingerprint and the skin lesion in (b)
are third-party pictures (free icons, ``fingerprint.png`` and ``irritation.png``), embedded in their own colours at
their own resolution from the folder passed with ``--icons``. They are not part of this package; without ``--icons``
the two pictures are left out and the rest of the figure is unchanged.

Numbers come from ``numbers_map.py`` (``pool.brt.*``, ``pool.cut.*``) and ``pools_summary.csv`` (pools per domain).
Self-checks (the script stops on a mismatch): each drawn matrix has the number of items and people of its pool, the
moment estimates computed from the drawn cells equal the registered ones, and the two pools are the highest and the
lowest of the miss pools. Inspector codes are used only to group
the cells; none is drawn.

Run (from ``spike/``):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with matplotlib python -I fig1_overview.py --root .. --out ../figs/fig1_overview [--icons <folder with the two pictures>]'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script directory off sys.path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath

import numbers_map
from fig2_rho_pools import FONT

LOG = logging.getLogger(__name__)

def mix(a: str, b: str, f: float) -> str:
    """Colour a mixed with colour b, f being the share of a."""
    ca, cb = ([int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (a, b))
    return "#" + "".join(f"{round(f * x + (1 - f) * y):02X}" for x, y in zip(ca, cb))


def tint(c: str, f: float) -> str:
    """Colour c lightened towards white, f being the share of c."""
    return mix(c, "#FFFFFF", f)


W, H = 453.6, 270.0                        # figure size, pt
FS, FS_HEAD, FS_TITLE, FS_EQ = 8.0, 8.5, 9.5, 11.5
INK, GREY, EDGE, FACE = "#1F2328", "#555B62", "#DADFE5", "#F4F6F8"
ARROW, RULE, FRAME = "#868D95", "#CDD3D9", "#8E959D"   # neutral arrows, separator lines, frames of matrix and bar
AXIS = "#3D434A"                           # the scale in (c)
ERROR, FOUND, BLANK = "#332288", "#D3D8DE", "#FFFFFF"
ITEM, PERSON, REST = "#117733", "#CC6677", "#FFFFFF"
LIGHT_BLUE, TEAL, SAND = "#88CCEE", "#44AA99", "#DDCC77"   # palette colours left for the drawn icons
SLATE = mix(LIGHT_BLUE, "#000000", 0.55)  # dark detail of the light-blue icons (engines, lens ring)
SKIN = tint(mix(PERSON, SAND, 0.5), 0.45)  # faces and the hand: a light tint between rose and sand
SHIRTS = (TEAL, SAND)                      # the first and the second person
IMAGE_DOMAINS = ("forensic", "skin lesions")  # miss pools drawn as diamonds in (c); the rest are aircraft
PICTURES = {"forensic": "fingerprint.png", "skin lesions": "irritation.png"}  # third-party icons, read from --icons
LEVELS = (("zero", "0", 0.0), ("low", "0.05", 0.05), ("moderate", "0.14", 1.0 / 7.0), ("high", "0.5", 0.5),
          ("complete", "1", 1.0))
TOP, BOTTOM = 18.0, 250.0                  # panels
A0, A1, B0, B1, C0, C1 = 0.6, 108.0, 121.0, 347.0, 367.0, 453.0
ROW_Y = (67.0, 154.0)                      # headings of the two pools in (b)
M_W, M_H = 100.0, 60.0                     # size of a matrix
RHO_Y = 4.5 + 33.0                         # line with rho below the heading of its pool
ZERO_Y = 238.0                             # zero dependence on the scale in (c)
DIAMOND_H = 2.2                            # half-diagonal of a forensic or skin-lesion mark in (c)


@dataclass(frozen=True)
class Pool:
    """One item pool drawn as a matrix: 1 = missed, 0 = found, nan = not inspected."""

    code: str
    name: str
    says: str
    cells: np.ndarray
    rho: float
    rhop: float
    p: float
    c: float


def registered(root: Path, keys: tuple[str, ...]) -> dict[str, float]:
    """Values of the given keys of the number registry (the literal when a key has one, else the computed value)."""
    reg = numbers_map.build_registry(root)
    return {k: float(reg[k].literal) if reg[k].literal is not None else float(reg[k].get()) for k in keys}


def load_cells(root: Path, dataset: str) -> np.ndarray:
    """Miss matrix of the confirmed cracks of one data set, rows and columns sorted by decreasing miss rate.

    Args:
        root: Project root.
        dataset: Code in the ``dataset`` column of the transcribed tables.

    Returns:
        Array of cracks by inspectors: 1 missed, 0 found, nan not inspected.
    """
    with open(root / "data/nde/havecracks_rowtotals_m.csv", encoding="utf-8") as fh:
        crack = {r["row"] for r in csv.DictReader(fh) if r["dataset"] == dataset and r["asterisk"] == "0"}
    cell: dict[tuple[str, tuple[str, str]], float] = {}
    with open(root / "data/nde/havecracks_matrix.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["dataset"] == dataset and r["row"] in crack:
                cell[(r["row"], (r["pdf_page"], r["col"]))] = math.nan if r["value"] == "" else 1.0 - float(r["value"])
    rows = sorted({k[0] for k in cell}, key=int)
    cols = sorted({k[1] for k in cell}, key=lambda c: (int(c[0]), int(c[1])))
    m = np.full((len(rows), len(cols)), math.nan)
    for (r, c), v in cell.items():
        m[rows.index(r), cols.index(c)] = v
    m = m[:, ~np.isnan(m).all(axis=0)]
    m = m[np.argsort(-np.nanmean(m, axis=1), kind="stable")]
    return m[:, np.argsort(-np.nanmean(m, axis=0), kind="stable")]


def check_pool(p: Pool, nitems: float, npersons: float) -> None:
    """Stop if the drawn cells do not give the size and the item-side coefficient of the pool."""
    k, n = np.nansum(p.cells, axis=1), np.sum(~np.isnan(p.cells), axis=1)
    prob, second = np.mean(k / n), np.mean(k * (k - 1) / (n * (n - 1)))
    rho = (second / prob - prob) / (1 - prob)
    if p.cells.shape != (int(nitems), int(npersons)) or max(abs(rho - p.rho), abs(prob - p.p), abs(second / prob - p.c)) > 1e-8:
        raise ValueError(f"{p.code}: drawn {p.cells.shape}, rho {rho:.8f}; registered ({nitems}, {npersons}), {p.rho:.8f}")
    LOG.info("OK %s: %d cracks x %d inspectors, p %.4f, rho %.6f equal to the registered value", p.code,
             *p.cells.shape, prob, rho)


def pool_counts(root: Path) -> tuple[dict[str, int], list[float], list[bool]]:
    """Item pools per domain, the item-side coefficients of all miss pools, and for each miss pool whether it is a
    forensic or skin-lesion pool (the image pools, drawn as diamonds in (c)), from ``pools_summary.csv``."""
    n: dict[str, int] = {}
    misses: list[float] = []
    images: list[bool] = []
    with open(root / "spike/pools_summary.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d = "aircraft" if r["domain"] in ("aircraft inspection", "visual inspection") else r["domain"]
            n[d] = n.get(d, 0) + 1
            if r["error_type"] == "miss":
                misses.append(float(r["rho_item"]))
                images.append(d in IMAGE_DOMAINS)
    LOG.info("item pools per domain: %s; %d miss pools, %d of them forensic or skin lesions", n, len(misses),
             sum(images))
    return n, misses, images


class Pen:
    """Drawing helpers on one axes that covers the figure, in points from the upper left corner."""

    def __init__(self, fig: plt.Figure) -> None:
        self.fig = fig
        self.ax = fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(H, 0)
        self.ax.axis("off")
        self.sizes: list[float] = []

    def text(self, x: float, y: float, s: str, size: float = FS, color: str = INK, ha: str = "left",
             weight: str = "normal", rot: float = 0.0, style: str = "normal", va: str = "baseline") -> float:
        """Write a string with its baseline at y; return its width in pt."""
        self.sizes.append(size)
        t = self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, rotation=rot,
                         fontstyle=style, rotation_mode="anchor", zorder=6)
        box = t.get_window_extent(self.fig.canvas.get_renderer())
        return float((box.height if rot else box.width) / self.fig.dpi * 72.0)

    def pieces(self, x: float, y: float, parts: list[tuple[str, dict]]) -> float:
        """Write differently styled pieces one after the other; return the x where the last one ends."""
        for s, kw in parts:
            x += self.text(x, y, s, **kw)
        return x

    def measure(self, s: str, **kw: object) -> float:
        """Width of a string in pt, without leaving it on the figure."""
        n = len(self.ax.texts)
        w = self.text(0, -50, s, **kw)
        self.ax.texts[n].remove()
        self.sizes.pop()
        return w

    def panel(self, x0: float, x1: float, letter: str, title: str) -> None:
        """Rounded panel with its letter and bold title above."""
        self.ax.add_patch(FancyBboxPatch((x0, TOP), x1 - x0, BOTTOM - TOP, boxstyle="round,pad=0,rounding_size=4",
                                         fc=FACE, ec=EDGE, lw=0.7, zorder=1))
        self.pieces(x0 + 0.5, 11.5, [(f"({letter}) ", {"size": FS_TITLE}), (title, {"size": FS_TITLE, "weight": "bold"})])

    def rect(self, x: float, y: float, w: float, h: float, fc: str, ec: str = "none", lw: float = 0.0,
             z: float = 3.0, ls: str = "-") -> None:
        """Filled rectangle."""
        self.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))

    def line(self, pts: list[tuple[float, float]], color: str = GREY, lw: float = 0.8, ls: str = "-", z: float = 2.5,
             cap: str = "butt") -> None:
        """Polyline."""
        self.ax.plot(*zip(*pts), color=color, lw=lw, ls=ls, zorder=z, solid_capstyle=cap, solid_joinstyle="round")

    def arrow(self, pts: list[tuple[float, float]], color: str = GREY, lw: float = 1.1, z: float = 4.0) -> None:
        """Polyline with rounded corners and a filled head at its end."""
        codes, verts = [MPath.MOVETO], [pts[0]]
        for a, b, c in zip(pts, pts[1:], pts[2:]):
            r = 5.0
            la, lc = math.dist(a, b), math.dist(b, c)
            verts += [(b[0] + (a[0] - b[0]) * min(r / la, 0.5), b[1] + (a[1] - b[1]) * min(r / la, 0.5)), b,
                      (b[0] + (c[0] - b[0]) * min(r / lc, 0.5), b[1] + (c[1] - b[1]) * min(r / lc, 0.5))]
            codes += [MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
        verts.append(pts[-1])
        codes.append(MPath.LINETO)
        self.ax.add_patch(FancyArrowPatch(path=MPath(verts, codes), arrowstyle="-|>,head_length=4,head_width=2.1",
                                          mutation_scale=1.0, color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0,
                                          capstyle="butt", joinstyle="miter"))

    def shape(self, pts: list[tuple[float, float]], fc: str, z: float = 3.0, alpha: float = 1.0) -> Polygon:
        """Filled polygon without an edge; returned so that it can clip other shapes."""
        patch = Polygon(pts, closed=True, fc=fc, ec="none", zorder=z, alpha=alpha)
        self.ax.add_patch(patch)
        return patch

    def stroke(self, pts: list[tuple[float, float]], color: str, lw: float, z: float = 3.0, cap: str = "round",
               join: str = "round", clip: Polygon | FancyBboxPatch | None = None) -> None:
        """Polyline for an icon, optionally clipped to a shape."""
        ln = Line2D(*zip(*pts), color=color, lw=lw, zorder=z, solid_capstyle=cap, solid_joinstyle=join)
        self.ax.add_line(ln)
        if clip is not None:
            ln.set_clip_path(clip)


# Icons. Each is drawn in a square of side s with its upper left corner at (x, y); shapes are given in the unit square
# with v pointing down, as in the reference pictures.

def unit(x: float, y: float, s: float) -> Callable[[float, float], tuple[float, float]]:
    """Map (u, v) in the unit square onto the icon square."""
    return lambda u, v: (x + u * s, y + v * s)


def capsule(u0: float, u1: float, w: float, n: int = 10) -> list[tuple[float, float]]:
    """Outline of a capsule along the u axis from u0 to u1 with half-width w, in local coordinates."""
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    nose = [(u1 - w + w * math.cos(a), w * math.sin(a)) for a in t]
    tail = [(u0 + w - w * math.cos(a), -w * math.sin(a)) for a in t]
    return nose + tail


def person(p: Pen, x: float, y: float, s: float, shirt: str) -> None:
    """Head and shoulders: a round face over a shirt with a neckline and two light straps."""
    P = unit(x, y, s)
    v = [P(0.06, 1.0), P(0.06, 0.82), P(0.06, 0.665), P(0.175, 0.585), P(0.33, 0.585), P(0.67, 0.585),
         P(0.825, 0.585), P(0.94, 0.665), P(0.94, 0.82), P(0.94, 1.0), P(0.06, 1.0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4,
             MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CLOSEPOLY]
    p.ax.add_patch(PathPatch(MPath(v, codes), fc=shirt, ec="none", zorder=3))
    for u in (0.27, 0.73):
        p.stroke([P(u, 0.84), P(u, 0.965)], tint(shirt, 0.45), 0.055 * s, z=3.1)
    p.ax.add_patch(Ellipse(P(0.5, 0.6), 0.32 * s, 0.17 * s, fc=FACE, ec="none", zorder=3.2))
    p.ax.add_patch(Ellipse(P(0.5, 0.275), 0.42 * s, 0.47 * s, fc=SKIN, ec="none", zorder=3.3))


CRACKS = (  # polylines of the cracked panel, from the point of impact to the edges
    ((0.50, 0.47), (0.42, 0.33), (0.42, 0.21), (0.30, 0.11), (0.30, -0.05)),
    ((0.42, 0.33), (0.24, 0.29), (0.15, 0.15)),
    ((0.56, 0.45), (0.62, 0.25), (0.75, 0.15), (0.75, -0.05)),
    ((0.62, 0.25), (0.86, 0.25)),
    ((0.59, 0.50), (0.80, 0.42), (1.05, 0.36)),
    ((0.57, 0.56), (0.72, 0.72), (0.86, 0.78), (1.05, 0.98)),
    ((0.72, 0.72), (0.69, 0.88), (0.73, 1.05)),
    ((0.50, 0.58), (0.44, 0.75), (0.30, 0.83), (0.24, 1.05)),
    ((0.46, 0.53), (0.26, 0.61), (0.13, 0.69), (-0.05, 0.69)),
    ((0.26, 0.61), (0.17, 0.46), (-0.05, 0.42)),
)
IMPACT = ((0.47, 0.46), (0.57, 0.42), (0.61, 0.53), (0.51, 0.60), (0.44, 0.53))


def cracked_panel(p: Pen, x: float, y: float, s: float) -> None:
    """The item: a cracked panel, light on the left and in shadow on the right."""
    P = unit(x, y, s)
    tile = FancyBboxPatch((x, y), s, s, boxstyle=f"round,pad=0,rounding_size={0.06 * s}", fc=LIGHT_BLUE, ec="none",
                          zorder=3)
    p.ax.add_patch(tile)
    for ray in CRACKS:
        p.stroke([P(u, v) for u, v in ray], mix(LIGHT_BLUE, SLATE, 0.45), 0.062 * s, z=3.1, cap="butt", join="miter",
                 clip=tile)
    p.shape([P(u, v) for u, v in IMPACT], SLATE, z=3.2)
    shadow = Rectangle(P(0.5, 0.0), 0.5 * s, s, fc="#1C3F5E", ec="none", alpha=0.15, zorder=3.3)
    p.ax.add_patch(shadow)
    shadow.set_clip_path(tile)


def plane(p: Pen, x: float, y: float, s: float) -> None:
    """Airliner seen from above, flying to the upper right: two-tone fuselage, light wings, dark engines."""
    cx, cy, k = x + s / 2, y + s / 2, math.sqrt(0.5)

    def T(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Local (u towards the nose, v towards the right wing) to the page."""
        return [(cx + s * k * (u + v), cy + s * k * (v - u)) for u, v in pts]

    for side in (1, -1):
        wing_c = tint(LIGHT_BLUE, 0.75 if side > 0 else 0.58)
        p.shape(T([(0.11, 0.06 * side), (-0.07, 0.47 * side), (-0.19, 0.47 * side), (-0.12, 0.06 * side)]), wing_c, z=3)
        p.shape(T([(-0.28, 0.05 * side), (-0.38, 0.21 * side), (-0.46, 0.21 * side), (-0.41, 0.05 * side)]), wing_c, z=3)
        for u, v in ((0.055, 0.22), (-0.015, 0.35)):
            p.shape(T([(a + u, b + v * side) for a, b in capsule(-0.06, 0.06, 0.036)]), SLATE, z=2.9)
    body = capsule(-0.47, 0.47, 0.098, 16)
    p.shape(T(body), LIGHT_BLUE, z=3.1)
    p.shape(T([(a, b) for a, b in body if b >= -1e-9]), mix(LIGHT_BLUE, SLATE, 0.8), z=3.2)
    t = np.radians(np.linspace(-150, -100, 8))
    p.stroke(T([(0.36 + 0.07 * math.cos(a), 0.07 * math.sin(a) * 0.55) for a in t]), "white", 0.035 * s, z=3.3)


def picture(p: Pen, img: np.ndarray, x: float, y: float, s: float) -> None:
    """A downloaded icon (square RGBA picture), embedded at its own resolution in its own colours."""
    p.ax.imshow(img, extent=(x, x + s, y + s, y), interpolation="none", aspect="auto", zorder=3)


def load_pictures(folder: Path | None) -> dict[str, np.ndarray]:
    """The icons named in ``PICTURES`` from ``folder``; empty, with a warning, when no folder is given."""
    if folder is None:
        LOG.warning("no --icons folder: the fingerprint and skin-lesion icons are left out")
        return {}
    out = {}
    for key, name in PICTURES.items():
        img = plt.imread(folder / name)
        if img.ndim != 3 or img.shape[0] != img.shape[1]:
            raise ValueError(f"{name}: expected a square colour picture, got shape {img.shape}")
        out[key] = img
    LOG.info("pictures: %s", ", ".join(f"{k} {v.shape[0]} px" for k, v in out.items()))
    return out


def panel_a(p: Pen) -> None:
    """A blind check."""
    p.panel(A0, A1, "a", "A blind check")
    mid, x1, x2 = (A0 + A1) / 2, A0 + 26.0, A1 - 26.0
    p.text(mid, 31, "the same item", ha="center")
    cracked_panel(p, mid - 16, 35.5, 32)
    p.arrow([(mid - 13, 70.5), (x1 + 5, 89)], ARROW, lw=0.9)
    p.arrow([(mid + 13, 70.5), (x2 - 5, 89)], ARROW, lw=0.9)
    for x, who, shirt in ((x1, "first person", SHIRTS[0]), (x2, "second person", SHIRTS[1])):
        person(p, x - 12, 90.5, 24, shirt)
        p.text(x, 124, who, ha="center")
    top, end = 82.0, 160.0                  # the screen between the two people
    p.ax.add_patch(FancyBboxPatch((mid - 1.6, top), 3.2, end - top, boxstyle="round,pad=0,rounding_size=1.6", fc=RULE,
                                  ec="none", zorder=2.6))
    s = 16.0
    p.rect(x1 - s / 2, 131, s, s, ERROR)
    p.text(x1, 157.5, "misses it", ha="center", color=ERROR)
    p.rect(x2 - s / 2, 131, s, s, "white", ERROR, 1.0, ls=(0, (2.2, 1.4)))
    p.text(x2, 143.2, "?", size=12, ha="center", color=ERROR, weight="bold")
    p.text(x2, 157.5, "misses it too?", ha="center", color=ERROR)
    p.text(mid, 171.5, "first result not shown", ha="center")
    p.line([(A0 + 9, 178), (A1 - 9, 178)], RULE, 0.7)
    parts = [("$c = p +$", {"size": FS_EQ}, 0.6), (r"$\rho$", {"size": FS_EQ + 1.0, "color": ITEM}, 1.3),
             (r"$(1 - p)$", {"size": FS_EQ}, 0.0)]
    n = len(p.ax.texts)
    width = sum(p.text(0, -50, a, **kw) + gap for a, kw, gap in parts)
    for q in p.ax.texts[n:]:
        q.remove()
    x = mid - width / 2
    for a, kw, gap in parts:
        x += p.text(x, 194, a, **kw) + gap
    p.text(A0 + 10, 209, "$p$: chance of a miss")
    p.text(A0 + 10, 218.5, "$c$: chance of a miss when")
    p.text(A0 + 18.5, 228, "the first has missed")
    p.text(mid, 243, r"How large is $\rho$?", size=FS_HEAD, ha="center", color=ITEM, weight="bold")


def runs(row: np.ndarray) -> list[tuple[int, int]]:
    """Start and end (exclusive) of the runs of True in a row."""
    e = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(int), [0]))))
    return list(zip(e[::2], e[1::2]))


def matrix(p: Pen, m: np.ndarray, x: float, y: float, w: float, h: float) -> None:
    """Cells of one pool; neighbouring cells of one kind in a row are drawn as one rectangle."""
    nr, nc = m.shape
    dy, dx = h / nr, w / nc
    p.rect(x, y, w, h, FOUND)
    for value, color, z in ((None, BLANK, 3.1), (1.0, ERROR, 3.2)):
        verts: list[tuple[float, float]] = []
        codes: list[int] = []
        for i in range(nr):
            mask = np.isnan(m[i]) if value is None else m[i] == value
            for a, b in runs(mask):
                y0, y1 = y + i * dy, min(y + (i + 1) * dy + 0.06, y + h)
                verts += [(x + a * dx, y0), (x + b * dx, y0), (x + b * dx, y1), (x + a * dx, y1), (x + a * dx, y0)]
                codes += [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.LINETO, MPath.CLOSEPOLY]
        p.ax.add_patch(PathPatch(MPath(verts, codes), fc=color, ec="none", lw=0, zorder=z))
    p.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=FRAME, lw=0.5, zorder=3.5))


def panel_b(p: Pen, pools: tuple[Pool, Pool], domains: dict[str, int], pics: dict[str, np.ndarray]) -> list[float]:
    """Item pools of the three domains and the two extreme pools of misses; returns the x where each rho line ends."""
    p.panel(B0, B1, "b", "Many people judge the same items")
    p.text(B0 + 9, 31, f"{sum(domains.values())} item")
    p.text(B0 + 9, 40.5, "pools:")
    for x, name in ((B0 + 45, "aircraft"), (B0 + 103, "forensic"), (B0 + 161, "skin lesions")):
        if name == "aircraft":
            plane(p, x, 24.5, 16)
        elif name in pics:
            picture(p, pics[name], x, 24.5, 16)
        p.text(x + 19.5, 31, name)
        p.text(x + 19.5, 40.5, f"{domains[name]}")
    mid = (B0 + B1) / 2
    half = p.text(mid, 54, r"pools of misses with the highest and the lowest $\rho$", ha="center") / 2 + 4
    p.line([(B0 + 8, 51.2), (mid - half, 51.2)], RULE, 0.7)
    p.line([(mid + half, 51.2), (B1 - 8, 51.2)], RULE, 0.7)
    x, out = B0 + 18.0, []
    # the white segment of each bar is labelled "remaining variance" where that fits in both bars, else "remaining"
    white = min(92.0 * (1 - q.rho - q.rhop) for q in pools)
    rest = "remaining variance" if p.measure("remaining variance", color=GREY) + 6.0 <= white else "remaining"
    LOG.info("white segment of the bars at least %.1f pt: labelled %r", white, rest)
    for pool, top in zip(pools, ROW_Y):
        p.pieces(x, top, [(pool.name, {"size": FS_HEAD, "weight": "bold"}), ("  " + pool.says, {})])
        y = top + 4.5
        matrix(p, pool.cells, x, y, M_W, M_H)
        nr, nc = pool.cells.shape
        p.text(x - 4, y + M_H / 2, f"{nr} cracks", ha="center", rot=90, color=GREY)
        p.text(x + M_W / 2, y + M_H + 9, f"{nc} inspectors", ha="center", color=GREY)
        tx, bw, by = x + M_W + 9.0, 92.0, y + 11.0
        p.text(tx, y + 7, "variance of the misses")
        p.rect(tx, by, bw, 10, REST)
        p.rect(tx, by, bw * pool.rho, 10, ITEM, z=3.3)
        p.rect(tx + bw * pool.rho, by, bw * pool.rhop, 10, PERSON, z=3.2)
        p.ax.add_patch(Rectangle((tx, by), bw, 10, fc="none", ec=FRAME, lw=0.5, zorder=3.5))
        p.text(tx + bw * (1 + pool.rho + pool.rhop) / 2, by + 7.6, rest, ha="center", color=GREY)
        base = top + RHO_Y
        out.append(tx + p.text(tx, base, rf"between cracks: $\rho$ = {pool.rho:.2f}", color=ITEM, weight="bold"))
        p.text(tx, base + 10.5, f"between inspectors: {pool.rhop:.2f}", color=PERSON)
        p.text(tx, base + 24.5, f"$p$ = {pool.p:.2f},  $c$ = {pool.c:.2f}")
    lx = x
    for color, edge, s in ((ERROR, "none", "missed"), (FOUND, "none", "found"), (BLANK, FRAME, "not inspected")):
        p.rect(lx, 237, 7, 7, color, edge, 0.5)
        lx += 10 + p.text(lx + 10, 243.3, s) + 9
    sort_note = "rows and columns sorted by miss rate"
    if lx + p.measure(sort_note) + 8.0 <= B1 - 7:
        p.text(B1 - 7, 243.3, sort_note, ha="right")
    else:  # too long for the legend row: two right-aligned lines at its end, the second on the row
        p.text(B1 - 7, 233.8, "rows and columns", ha="right")
        p.text(B1 - 7, 243.3, "sorted by miss rate", ha="right")
    return out


def level_y(rho: float, unit: float) -> float:
    """Height of a coefficient on the scale of panel (c): linear up to 0.5, then a break."""
    return ZERO_Y - unit * rho if rho <= 0.5 + 1e-9 else 43.0


def swarm(ys: list[float], fixed: dict[int, tuple[float, float]], x0: float, step: float, r: float) -> dict[int, float]:
    """x of each dot of a one-sided swarm: dots keep their height and move right, column by column, until they
    overlap no dot placed before them. ``fixed`` gives the dots that do not move, as (x, radius)."""
    placed = {i: (x, rad) for i, (x, rad) in fixed.items()}
    for i in sorted((i for i in range(len(ys)) if i not in fixed), key=lambda i: ys[i]):
        k = 0
        while any(math.hypot(x0 + k * step - x, ys[i] - ys[j]) < r + rad + 0.3 for j, (x, rad) in placed.items()):
            k += 1
        placed[i] = (x0 + k * step, r)
    return {i: x for i, (x, _) in placed.items() if i not in fixed}


def diamond(p: Pen, cx: float, cy: float, h: float, z: float = 4.8) -> None:
    """Small filled diamond of half-diagonal h in the item colour, with the thin white edge of the dots."""
    p.ax.add_patch(Polygon([(cx, cy - h), (cx + h, cy), (cx, cy + h), (cx - h, cy)], closed=True, fc=ITEM, ec="white",
                           lw=0.5, zorder=z))


def panel_c(p: Pen, pools: tuple[Pool, Pool], ends: list[float], misses: list[float], images: list[bool]) -> None:
    """THERP levels on the scale of rho, with every pool of misses as a mark beside it.

    The two pools of (b) are the large dots on the scale, where the arrows from (b) end; the first arrow is level,
    which sets the unit of the scale. The other pools stand to the right of the scale at their height, moved sideways
    only where they would overlap: the forensic and skin-lesion pools (``images``) as diamonds, the aircraft pools as
    dots. Level names stand flush right, joined to the scale by faint dashed lines.
    """
    p.panel(C0, C1, "c", "THERP levels")
    x, unit, right = C0 + 14.0, (ZERO_Y - ROW_Y[0] - RHO_Y + 2.7) / pools[0].rho, C1 - 4.0
    p.line([(x, ZERO_Y), (x, 64)], AXIS, 0.9, z=3)
    p.line([(x, 58), (x, 38)], AXIS, 0.9, z=3)
    for y in (58, 64):
        p.line([(x - 3.5, y + 1.6), (x + 3.5, y - 1.6)], AXIS, 0.8, z=3)
    p.text(x, 33, r"$\rho$", size=FS_EQ, color=ITEM, ha="center")
    for name, num, v in LEVELS:
        y = level_y(v, unit)
        start = right - p.measure(name) - p.measure(" " + num, color=GREY)
        p.pieces(start, y + 2.7, [(name, {}), (" " + num, {"color": GREY})])
        p.line([(x - 2.8, y), (x + 2.8, y)], AXIS, 0.9, z=3)
        p.line([(x + 2.8, y), (start - 3.0, y)], RULE, 0.6, ls=(0, (1.5, 1.5)), z=2.6)
    ys = [level_y(v, unit) for v in misses]
    big = {i: (x, 3.1) for i, v in enumerate(misses) if any(abs(v - q.rho) < 1e-5 for q in pools)}
    if len(big) != len(pools):
        raise ValueError(f"the drawn pools are not among the miss pools: {sorted(misses)}")
    for i, sx in swarm(ys, big, x + 5.0, 3.9, 1.75).items():
        if images[i]:
            diamond(p, sx, ys[i], DIAMOND_H)
        else:
            p.ax.add_patch(Circle((sx, ys[i]), 1.75, fc=ITEM, ec="white", lw=0.5, zorder=4.8))
    if any(images[i] for i in big):
        raise ValueError("a pool drawn large in (c) is a forensic or skin-lesion pool; the key below assumes aircraft")
    key, tx = level_y(0.24, unit) - 12.0 - 2 * 9.5, x + 18.0
    p.text(tx, key, f"{len(misses)} pools", color=GREY)
    p.text(tx, key + 9.5, "of misses:", color=GREY)
    for k, (mark, s) in enumerate(((True, "forensic and"), (None, "skin lesions"), (False, "aircraft")), start=2):
        y = key + 9.5 * k
        if mark is True:
            diamond(p, tx + 2.0, y - 2.7, DIAMOND_H)
        elif mark is False:
            p.ax.add_patch(Circle((tx + 2.0, y - 2.7), 1.75, fc=ITEM, ec="white", lw=0.5, zorder=4.8))
        p.text(tx + 6.0, y, s, color=GREY)
    LOG.info("(c): %d diamonds (forensic, skin lesions), %d dots", sum(images), len(images) - sum(images))
    turn = (B1 + C0) / 2
    for pool, ex, top in zip(pools, ends, ROW_Y):
        y0, y = top + RHO_Y - 2.7, level_y(pool.rho, unit)
        p.arrow([(ex + 3, y0), (x - 4.0, y)] if abs(y0 - y) < 0.1 else [(ex + 3, y0), (turn, y0), (turn, y), (x - 4.0, y)],
                ITEM, 1.2, z=4.5)
        p.ax.add_patch(Circle((x, y), 3.1, fc=ITEM, ec="white", lw=0.8, zorder=5))


def loop(p: Pen) -> None:
    """The level found in (c) sets the credit given to the check in (a)."""
    y = 262.5
    p.arrow([((C0 + C1) / 2, BOTTOM + 1), ((C0 + C1) / 2, y), ((A0 + A1) / 2, y), ((A0 + A1) / 2, BOTTOM + 1.5)], ARROW, 0.9)
    s = r"$\rho$ sets the credit given to the second check"
    n = len(p.ax.texts)
    width = p.text(0, -50, s)
    p.ax.texts[n].remove()
    cx = (B0 + B1) / 2
    p.rect(cx - width / 2 - 5, y - 6, width + 10, 12, "white", z=5)
    p.text(cx, y + 2.6, s, ha="center")


def draw(root: Path, out: Path, icon_dir: Path | None) -> None:
    """Draw the figure and save it as PDF and SVG."""
    plt.rcParams.update({**FONT, "svg.fonttype": "none", "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "image.composite_image": False})  # keep each picture at its own resolution
    pics = load_pictures(icon_dir)
    v = registered(root, tuple(f"pool.{c}.{s}" for c in ("brt", "cut") for s in ("rho", "rhop", "p", "ctwo", "nitems",
                                                                                 "npersons")))
    pools = tuple(Pool(c, name, says, load_cells(root, c.upper()), *(v[f"pool.{c}.{s}"] for s in ("rho", "rhop", "p", "ctwo")))
                  for c, name, says in (("brt", "Radiography", "misses follow the crack"),
                                        ("cut", "Ultrasonic inspection", "misses follow the inspector")))
    for q in pools:
        check_pool(q, v[f"pool.{q.code}.nitems"], v[f"pool.{q.code}.npersons"])
    domains, misses, images = pool_counts(root)
    if abs(max(misses) - pools[0].rho) > 1e-5 or abs(min(misses) - pools[1].rho) > 1e-5:
        raise ValueError(f"the two pools are not the extremes of the misses: {min(misses)}, {max(misses)}")
    fig = plt.figure(figsize=(W / 72.0, H / 72.0))
    p = Pen(fig)
    panel_a(p)
    ends = panel_b(p, pools, domains, pics)
    panel_c(p, pools, ends, misses, images)
    p.arrow([(A1 + 1.5, 237.7), (B0 - 1.5, 237.7)], ITEM, 1.2)
    loop(p)
    p.ax.set_xlim(0, W)
    p.ax.set_ylim(H, 0)
    LOG.info("smallest text %.1f pt; size %.2f x %.2f in", min(p.sizes), W / 72.0, H / 72.0)
    for ext in ("pdf", "svg"):
        fig.savefig(out.with_suffix("." + ext))
        LOG.info("wrote %s", out.with_suffix("." + ext))
    plt.close(fig)


def main() -> None:
    """Parse arguments and draw."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True, help="project root (holds data/ and spike/)")
    ap.add_argument("--out", type=Path, required=True, help="output path without suffix")
    ap.add_argument("--icons", type=Path, default=None,
                    help="folder with fingerprint.png and irritation.png (not included); without it these two are left out")
    a = ap.parse_args()
    draw(a.root, a.out, a.icons)


if __name__ == "__main__":
    main()
