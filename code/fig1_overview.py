"""Figure 1 (file ``fig1_overview``): from a blind check to a dependence level.

Three panels read from left to right, and one arrow that leads back to the start:
  (a) a blind check: two people judge the same item, the second without seeing the first result, and the dependence
      equation c = p + rho (1 - p) gives the probability that the second errs too;
  (b) the data: the item pools of the three domains and, drawn cell by cell from ``havecracks_matrix.csv``, the two
      pools of misses with the highest and the lowest coefficient, radiography of sample B and ultrasonic inspection of
      sample C. Rows (cracks) and columns (inspectors) are sorted by miss rate. The split bar gives the shares of the
      variance of the misses that lie between cracks (the item-side coefficient rho) and between inspectors (the
      person-side coefficient); below it are the miss rate p and the probability c of a second miss;
  (c) the THERP levels on the scale of rho, with the two pools as dots and every pool of misses as a short tick.

The figure is drawn in points at the width of the single-column text block (6.3 in), so a size given here is the size
on paper; no text is smaller than 8 pt. Colours: an error is indigo, the item side green, the person side rose.

Numbers come from ``numbers_map.py`` (``pool.brt.*``, ``pool.cut.*``) and ``pools_summary.csv`` (pools per domain).
Self-checks (the script stops on a mismatch): each drawn matrix has the number of items and people of its pool, the
moment estimates computed from the drawn cells equal the registered ones, and the two pools are the highest and the
lowest of the miss pools. Inspector codes are used only to group
the cells; none is drawn.

Run (from ``spike/``):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with matplotlib python -I fig1_overview.py --root .. --out ../figs/fig1_overview'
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

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script directory off sys.path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath

import numbers_map
from fig2_rho_pools import FONT

LOG = logging.getLogger(__name__)

W, H = 453.6, 270.0                        # figure size, pt
FS, FS_HEAD, FS_TITLE, FS_EQ = 8.0, 8.5, 9.5, 11.5
INK, GREY, EDGE, FACE = "#1A1A1A", "#404040", "#A8A8A8", "#F7F7F7"
ERROR, FOUND, BLANK = "#332288", "#C6C6C6", "#FFFFFF"
ITEM, PERSON, REST = "#117733", "#CC6677", "#FFFFFF"
ICON = "#5A5A5A"
LEVELS = (("zero", "0", 0.0), ("low", "0.05", 0.05), ("moderate", "0.14", 1.0 / 7.0), ("high", "0.5", 0.5),
          ("complete", "1", 1.0))
TOP, BOTTOM = 18.0, 250.0                  # panels
A0, A1, B0, B1, C0, C1 = 0.6, 108.0, 121.0, 347.0, 367.0, 453.0
ROW_Y = (67.0, 154.0)                      # headings of the two pools in (b)
M_W, M_H = 100.0, 60.0                     # size of a matrix
RHO_Y = 4.5 + 33.0                         # line with rho below the heading of its pool
ZERO_Y = 238.0                             # zero dependence on the scale in (c)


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


def pool_counts(root: Path) -> tuple[dict[str, int], list[float]]:
    """Item pools per domain, and the item-side coefficients of all miss pools, from ``pools_summary.csv``."""
    n: dict[str, int] = {}
    misses: list[float] = []
    with open(root / "spike/pools_summary.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d = "aircraft" if r["domain"] in ("aircraft inspection", "visual inspection") else r["domain"]
            n[d] = n.get(d, 0) + 1
            if r["error_type"] == "miss":
                misses.append(float(r["rho_item"]))
    LOG.info("item pools per domain: %s; %d miss pools", n, len(misses))
    return n, misses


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

    def poly(self, pts: list[tuple[float, float]], fc: str, z: float = 3.0) -> None:
        """Filled polygon."""
        self.ax.add_patch(Polygon(pts, closed=True, fc=fc, ec="none", zorder=z))


def person(p: Pen, cx: float, y: float, s: float, color: str = ICON) -> None:
    """Head and shoulders in a box of height s centred on cx."""
    p.ax.add_patch(Circle((cx, y + 0.27 * s), 0.21 * s, fc=color, ec="none", zorder=3))
    v = [(cx - 0.42 * s, y + s), (cx - 0.42 * s, y + 0.52 * s), (cx + 0.42 * s, y + 0.52 * s), (cx + 0.42 * s, y + s),
         (cx - 0.42 * s, y + s)]
    p.ax.add_patch(PathPatch(MPath(v, [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]),
                             fc=color, ec="none", zorder=3))


def plane(p: Pen, x: float, y: float, s: float) -> None:
    """Aircraft seen from above, flying to the upper right."""
    half = [(0.0, -0.50), (0.05, -0.44), (0.07, -0.34), (0.07, -0.14), (0.48, 0.12), (0.48, 0.21), (0.07, 0.08),
            (0.055, 0.30), (0.20, 0.41), (0.20, 0.48), (0.0, 0.43)]
    pts = half + [(-a, b) for a, b in reversed(half)]
    c = math.cos(math.radians(45))
    p.poly([(x + s / 2 + s * 1.05 * c * (a - b), y + s / 2 + s * 1.05 * c * (a + b)) for a, b in pts], ICON)


def fingerprint(p: Pen, x: float, y: float, s: float) -> None:
    """Nested ridges around a core, the outer ones shorter."""
    cx, cy = x + 0.5 * s, y + 0.47 * s
    for r, left, right in ((0.07, 0.36, 0.22), (0.165, 0.44, 0.40), (0.26, 0.34, 0.46), (0.355, 0.22, 0.34), (0.45, 0.06, 0.16)):
        a = np.radians(np.linspace(0, 180, 41))
        arc = [(cx + s * r * math.cos(v), cy - 1.04 * s * r * math.sin(v)) for v in a]
        p.line([(arc[0][0] - 0.05 * s * r, cy + right * s)] + arc + [(arc[-1][0] + 0.05 * s * r, cy + left * s)], ICON, 0.95,
               cap="round", z=3)


def lesion(p: Pen, x: float, y: float, s: float) -> None:
    """Skin lesion under a hand lens."""
    cx, cy, r = x + 0.42 * s, y + 0.42 * s, 0.36 * s
    p.line([(cx + 0.74 * r, cy + 0.74 * r), (x + 0.95 * s, y + 0.95 * s)], ICON, 2.3, cap="round", z=3)
    p.ax.add_patch(Circle((cx, cy), r, fc="white", ec=ICON, lw=1.1, zorder=3.2))
    t = np.linspace(0, 2 * np.pi, 60)
    q = 0.19 * s * (1 + 0.16 * np.sin(3 * t + 0.6) + 0.10 * np.cos(5 * t))
    p.poly(list(zip(cx + q * np.cos(t), cy + 0.9 * q * np.sin(t))), ICON, 3.4)


def plate(p: Pen, x: float, y: float, w: float, h: float) -> None:
    """Riveted sheet with a crack that starts at a rivet hole: the item that both people judge."""
    p.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc="#DDE2E7", ec=ICON, lw=0.9,
                                  zorder=3))
    p.line([(x + 0.8, y + 0.30 * h), (x + w - 0.8, y + 0.30 * h)], "#B4BBC2", 0.7, z=3.1)
    p.line([(x + 0.8, y + 0.86 * h), (x + w - 0.8, y + 0.86 * h)], "#B4BBC2", 0.7, z=3.1)
    for fy in (0.15,):
        for k in range(7):
            p.ax.add_patch(Circle((x + (k + 0.5) * w / 7, y + fy * h), 1.5, fc="#7B858F", ec="none", zorder=3.2))
    cx, cy = x + 3.5 * w / 7, y + 0.15 * h
    path = [(cx + a * w, cy + b * h) for a, b in ((0.0, 0.05), (0.03, 0.15), (-0.015, 0.24), (0.045, 0.36), (0.015, 0.46),
                                                  (0.085, 0.60))]
    p.line(path[:4], INK, 1.5, z=3.3, cap="round")
    p.line(path[3:], INK, 0.9, z=3.3, cap="round")
    p.line([path[3], (path[3][0] + 0.10 * w, path[3][1] + 0.07 * h)], INK, 0.8, z=3.3, cap="round")


def panel_a(p: Pen) -> None:
    """A blind check."""
    p.panel(A0, A1, "a", "A blind check")
    mid, x1, x2 = (A0 + A1) / 2, A0 + 26.0, A1 - 26.0
    p.text(mid, 31, "the same item", ha="center")
    plate(p, mid - 27, 35.5, 54, 32)
    p.arrow([(mid - 13, 70.5), (x1 + 5, 89)], lw=0.9)
    p.arrow([(mid + 13, 70.5), (x2 - 5, 89)], lw=0.9)
    for x, who in ((x1, "first person"), (x2, "second person")):
        person(p, x, 91.5, 23)
        p.text(x, 124, who, ha="center")
    top, end = 82.0, 160.0                  # the screen between the two people
    p.rect(mid - 1.7, top, 3.4, end - top, "#D4D4D4", z=2.6)
    for k in range(int((end - top) / 4)):
        p.line([(mid - 1.7, top + 4 * k + 3.4), (mid + 1.7, top + 4 * k)], "#9A9A9A", 0.5, z=2.7)
    s = 16.0
    p.rect(x1 - s / 2, 131, s, s, ERROR)
    p.text(x1, 157.5, "misses it", ha="center", color=ERROR)
    p.rect(x2 - s / 2, 131, s, s, "white", ERROR, 1.0, ls=(0, (2.2, 1.4)))
    p.text(x2, 143.2, "?", size=12, ha="center", color=ERROR, weight="bold")
    p.text(x2, 157.5, "misses it too?", ha="center", color=ERROR)
    p.text(mid, 171.5, "first result not shown", ha="center")
    p.line([(A0 + 9, 178), (A1 - 9, 178)], "#C4C4C4", 0.7)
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
    p.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="#7A7A7A", lw=0.5, zorder=3.5))


def panel_b(p: Pen, pools: tuple[Pool, Pool], domains: dict[str, int]) -> list[float]:
    """Item pools of the three domains and the two extreme pools of misses; returns the x where each rho line ends."""
    p.panel(B0, B1, "b", "Many people judge the same items")
    p.text(B0 + 9, 31, f"{sum(domains.values())} item")
    p.text(B0 + 9, 40.5, "pools:")
    for x, icon, name in ((B0 + 45, plane, "aircraft"), (B0 + 103, fingerprint, "forensic"), (B0 + 161, lesion, "skin lesions")):
        icon(p, x + 1.5, 25.5, 14)
        p.text(x + 19.5, 31, name)
        p.text(x + 19.5, 40.5, f"{domains[name]}")
    mid = (B0 + B1) / 2
    half = p.text(mid, 54, r"pools of misses with the highest and the lowest $\rho$", ha="center") / 2 + 4
    p.line([(B0 + 8, 51.2), (mid - half, 51.2)], "#C4C4C4", 0.7)
    p.line([(mid + half, 51.2), (B1 - 8, 51.2)], "#C4C4C4", 0.7)
    x, out = B0 + 18.0, []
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
        p.ax.add_patch(Rectangle((tx, by), bw, 10, fc="none", ec="#7A7A7A", lw=0.5, zorder=3.5))
        p.text(tx + bw * (1 + pool.rho + pool.rhop) / 2, by + 7.6, "rest", ha="center", color=GREY)
        base = top + RHO_Y
        out.append(tx + p.text(tx, base, rf"between cracks: $\rho$ = {pool.rho:.2f}", color=ITEM, weight="bold"))
        p.text(tx, base + 10.5, f"between inspectors: {pool.rhop:.2f}", color=PERSON)
        p.text(tx, base + 24.5, f"$p$ = {pool.p:.2f},  $c$ = {pool.c:.2f}")
    lx = x
    for color, edge, s in ((ERROR, "none", "missed"), (FOUND, "none", "found"), (BLANK, "#7A7A7A", "not inspected")):
        p.rect(lx, 237, 7, 7, color, edge, 0.5)
        lx += 10 + p.text(lx + 10, 243.3, s) + 9
    p.text(B1 - 7, 243.3, "sorted by miss rate", ha="right")
    return out


def level_y(rho: float, unit: float) -> float:
    """Height of a coefficient on the scale of panel (c): linear up to 0.5, then a break."""
    return ZERO_Y - unit * rho if rho <= 0.5 + 1e-9 else 43.0


def panel_c(p: Pen, pools: tuple[Pool, Pool], ends: list[float], misses: list[float]) -> None:
    """THERP levels on the scale of rho, with the two pools (dots) and all miss pools (short ticks).

    The first arrow is level, which sets the unit of the scale.
    """
    p.panel(C0, C1, "c", "THERP levels")
    x, unit = C0 + 25.0, (ZERO_Y - ROW_Y[0] - RHO_Y + 2.7) / pools[0].rho
    p.line([(x, ZERO_Y), (x, 64)], INK, 1.0, z=3)
    p.line([(x, 58), (x, 38)], INK, 1.0, z=3)
    for y in (58, 64):
        p.line([(x - 4, y + 1.8), (x + 4, y - 1.8)], INK, 0.9, z=3)
    for name, num, v in LEVELS:
        y = level_y(v, unit)
        p.line([(x - 3, y), (x + 3, y)], INK, 1.0, z=3)
        p.pieces(x + 7, y + 2.7, [(name, {}), (" " + num, {"color": GREY})])
    p.text(x, 33, r"$\rho$", size=FS_EQ, color=ITEM, ha="center")
    for v in misses:
        p.line([(x - 9.5, level_y(v, unit)), (x - 3.8, level_y(v, unit))], ITEM, 0.8, z=3)
    key = level_y(0.30, unit)
    p.line([(x + 8, key - 2.6), (x + 13.7, key - 2.6)], ITEM, 0.8, z=3)
    p.text(x + 16, key, f"each of the")
    p.text(x + 8, key + 9.5, f"{len(misses)} pools of")
    p.text(x + 8, key + 19, "misses")
    turn = (B1 + C0) / 2
    for pool, ex, top in zip(pools, ends, ROW_Y):
        y0, y = top + RHO_Y - 2.7, level_y(pool.rho, unit)
        p.arrow([(ex + 3, y0), (x - 4.0, y)] if abs(y0 - y) < 0.1 else [(ex + 3, y0), (turn, y0), (turn, y), (x - 4.0, y)],
                ITEM, 1.2, z=4.5)
        p.ax.add_patch(Circle((x, y), 3.1, fc=ITEM, ec="white", lw=0.7, zorder=5))


def loop(p: Pen) -> None:
    """The level found in (c) sets the credit given to the check in (a)."""
    y = 262.5
    p.arrow([((C0 + C1) / 2, BOTTOM + 1), ((C0 + C1) / 2, y), ((A0 + A1) / 2, y), ((A0 + A1) / 2, BOTTOM + 1.5)], "#6E6E6E", 0.9)
    s = r"$\rho$ sets the credit given to the second check"
    n = len(p.ax.texts)
    width = p.text(0, -50, s)
    p.ax.texts[n].remove()
    cx = (B0 + B1) / 2
    p.rect(cx - width / 2 - 5, y - 6, width + 10, 12, "white", z=5)
    p.text(cx, y + 2.6, s, ha="center")


def draw(root: Path, out: Path) -> None:
    """Draw the figure and save it as PDF and SVG."""
    plt.rcParams.update({**FONT, "svg.fonttype": "none", "pdf.fonttype": 42, "axes.linewidth": 0.6})
    v = registered(root, tuple(f"pool.{c}.{s}" for c in ("brt", "cut") for s in ("rho", "rhop", "p", "ctwo", "nitems",
                                                                                 "npersons")))
    pools = tuple(Pool(c, name, says, load_cells(root, c.upper()), *(v[f"pool.{c}.{s}"] for s in ("rho", "rhop", "p", "ctwo")))
                  for c, name, says in (("brt", "Radiography", "misses follow the crack"),
                                        ("cut", "Ultrasonic inspection", "misses follow the inspector")))
    for q in pools:
        check_pool(q, v[f"pool.{q.code}.nitems"], v[f"pool.{q.code}.npersons"])
    domains, misses = pool_counts(root)
    if abs(max(misses) - pools[0].rho) > 1e-5 or abs(min(misses) - pools[1].rho) > 1e-5:
        raise ValueError(f"the two pools are not the extremes of the misses: {min(misses)}, {max(misses)}")
    fig = plt.figure(figsize=(W / 72.0, H / 72.0))
    p = Pen(fig)
    panel_a(p)
    ends = panel_b(p, pools, domains)
    panel_c(p, pools, ends, misses)
    p.arrow([(A1 + 1.5, 237.7), (B0 - 1.5, 237.7)], ITEM, 1.2)
    loop(p)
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
    a = ap.parse_args()
    draw(a.root, a.out)


if __name__ == "__main__":
    main()
