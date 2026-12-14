"""Figure 2 (file fig_item_rates): per-item error rates in four object pools, against the spread expected if all items were equally difficult.

Each panel is one object pool. For every item (a crack, a same-source print pair, a skin lesion) the error rate is
the number of people who erred on it divided by the number who judged it; the histogram counts items in 20 equal
bins on [0, 1]. The grey dashed step line is the expected number of items per bin if every item in the pool had the
same error probability p (the item-equal-weight mean error rate of the pool; legend "Expected if all items were
equally difficult"), drawn with a thin white halo so that it stays visible over any bar colour: for item i with n_i judgements the
error count is Binomial(n_i, p), and the expected bin counts are the sum over items of the binomial probabilities
that fall in each bin. Bins are assigned in integer arithmetic (bin = floor(20 m / n), the last bin closed), the same
rule for the observed and the expected counts, so that rates such as 6/40 = 0.15 do not slip into the lower bin
through floating-point edges.

Pools and readers (all imported, no data reading written here):
  (a) Radiography, sample B, misses on confirmed cracks: ``r1_nde.load_rows`` on ``havecracks_rowtotals_m.csv``
      (row totals counted in the transcribed cell matrix), data set BRT, rows with asterisk 0 and n >= ``r1_nde.MIN_N``; misses
      ``r1_nde.errors(.., "miss")`` = n - k.
  (b) Ultrasonic, sample C, misses on confirmed cracks: as (a), data set CUT.
  (c) Latent prints 2011, false exclusions on mated pairs: ``r1_dependence.load_fbi`` and
      ``r1_twoway.build_matrix`` with the cell (fbi, FE, PRES): mated pairs, all presented answers, pairs with at
      least 3 answers; error = exclusion.
  (d) Dermoscopy, false positives on non-melanoma lesions: ``r1_derm.load`` (Kurvers et al. 2016), lesions with
      truth 0, all 40 readers; error = classified as melanoma.

Colours and shapes come from ``fig2_rho_pools`` (same colour per method as Figure 3). The y axis is linear in (a),
(b) and (d) (41 to 81 items, counts up to 34); panel (c) has 519 items with counts from 1 to 346 in one panel, so its
y axis is symmetric-logarithmic (linear below 1, logarithmic above), which keeps the single items in the tail and the
large zero bin readable at the same time; the panel says "log scale" beside the top of its y axis.

The log (``--log``) records, per panel, the number of items and judgements, p and rho from the per-item counts, the
observed and expected bin counts, and the checks of p and rho against ``pools_summary.csv``, ``twoway_r1.csv``,
``derm_r1.csv`` and ``nde_r1.csv`` (tolerance 1e-6; the script stops on a mismatch). No person identifiers are read
out or written.

Run (from ``spike/``):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with openpyxl==3.1.5 --with matplotlib --with scipy==1.18.1 python -I fig_item_rates.py --rows ../data/nde/havecracks_rowtotals_m.csv --fbi ../data/external/latent2011/fbi_testresponses.txt --derm-data ../data/external/kurvers2016/pnas.1601827113.sd01.xlsx --pools pools_summary.csv --twoway twoway_r1.csv --derm derm_r1.csv --nde nde_r1.csv --out ../figs/fig_item_rates --log fig_item_rates.log'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ next to the imported scripts

import argparse
import csv
import logging
from dataclasses import dataclass
from pathlib import Path

# python -I leaves the script directory off sys.path; the reading functions live beside this file
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator
from scipy.stats import binom

import fig2_rho_pools as f2
import r1_dependence as rd
import r1_derm as rdm
import r1_nde as rn
import r1_twoway as rt

LOG = logging.getLogger(__name__)

N_BINS = 20
TOL = 1e-6
REF_COLOUR = "#666666"
REF_DASH = (0, (3.0, 1.6))
# a thin white halo under each dash keeps the reference line visible over any bar colour, also in greyscale
REF_HALO = [patheffects.withStroke(linewidth=0.9 + 1.4, foreground="white")]
FIG_W, FIG_H = 7.0, 2.35
FBI_CELL = rt.Cell("fbi", "FE", "PRES", 1, frozenset({"EXC"}), frozenset())


@dataclass(frozen=True)
class Pool:
    """One panel.

    Attributes:
        key: Short key used in the log.
        title: Panel title, two lines.
        method: Key into ``fig2_rho_pools.METHOD_STYLE``.
        n: Judgements per item.
        m: Errors per item.
        symlog: Symmetric-log y axis.
        refs: (file label, value name, stored value) for the checks of p and rho.
    """

    key: str
    title: str
    method: str
    n: np.ndarray
    m: np.ndarray
    symlog: bool
    refs: tuple[tuple[str, str, float], ...]


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of dicts.

    Args:
        path: CSV path.

    Returns:
        Rows.
    """
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def moments(n: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    """Item-equal-weight error rate p and item-side rho (as in r1_nde / r1_twoway / r1_derm).

    Args:
        n: Judgements per item (all >= 2).
        m: Errors per item.

    Returns:
        (p, rho).
    """
    p = float((m / n).mean())
    c2 = float((m * (m - 1) / (n * (n - 1))).mean()) / p
    return p, (c2 - p) / (1 - p)


def bin_of(m: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Bin index of the rate m/n in N_BINS equal bins on [0, 1], last bin closed, in integer arithmetic.

    Args:
        m: Error counts (integers stored as floats).
        n: Judgement counts.

    Returns:
        Integer bin indices.
    """
    mi, ni = np.rint(m).astype(np.int64), np.rint(n).astype(np.int64)
    return np.minimum((N_BINS * mi) // ni, N_BINS - 1)


def observed(n: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Number of items per bin.

    Args:
        n: Judgements per item.
        m: Errors per item.

    Returns:
        Counts, length N_BINS.
    """
    return np.bincount(bin_of(m, n), minlength=N_BINS).astype(float)


def expected(n: np.ndarray, p: float) -> np.ndarray:
    """Expected items per bin if every item had error probability p.

    Args:
        n: Judgements per item.
        p: Common error probability.

    Returns:
        Expected counts, length N_BINS.
    """
    out = np.zeros(N_BINS)
    for ni in np.rint(n).astype(np.int64):
        ms = np.arange(ni + 1)
        out += np.bincount(bin_of(ms.astype(float), np.full(ni + 1, float(ni))),
                           weights=binom.pmf(ms, ni, p), minlength=N_BINS)
    return out


def summary_value(pools: list[dict[str, str]], pool: str) -> float:
    """rho_item of one pool in ``pools_summary.csv``.

    Args:
        pools: Rows of ``pools_summary.csv``.
        pool: Pool name as written there.

    Returns:
        The stored value.

    Raises:
        KeyError: if the pool is not there exactly once.
    """
    hits = [float(r["rho_item"]) for r in pools if f2.POOL_NAME_ALIASES.get(r["pool"], r["pool"]) == pool]
    if len(hits) != 1:
        raise KeyError(f"pools_summary.csv: {len(hits)} rows for {pool!r}")
    return hits[0]


def nde_value(rows: list[dict[str, str]], ds: str, stat: str) -> float:
    """Stored estimate ``analysis == miss`` of one data set and statistic in ``nde_r1.csv``.

    Raises:
        KeyError: if the row is not there exactly once.
    """
    hits = [float(r["est"]) for r in rows if r["analysis"] == "miss" and r["dataset"] == ds and r["stat"] == stat]
    if len(hits) != 1:
        raise KeyError(f"nde_r1.csv: {len(hits)} rows for miss/{ds}/{stat}")
    return hits[0]


def cell_row(rows: list[dict[str, str]], dataset: str, mode: str, name: str) -> dict[str, str]:
    """The PRES row of one (dataset, mode) in a two-way result file.

    Raises:
        KeyError: if the row is not there exactly once.
    """
    hits = [r for r in rows if r["dataset"] == dataset and r["mode"] == mode and r["denom"] == "PRES"]
    if len(hits) != 1:
        raise KeyError(f"{name}: {len(hits)} rows for {dataset}/{mode}/PRES")
    return hits[0]


def build_pools(a: argparse.Namespace) -> list[Pool]:
    """Read the four pools and attach the stored values they are checked against.

    Args:
        a: Parsed arguments.

    Returns:
        Pools in panel order.
    """
    summ, nde = read_csv(a.pools), read_csv(a.nde)
    tw, dm = read_csv(a.twoway), read_csv(a.derm)
    out: list[Pool] = []

    items = rn.load_rows(a.rows)
    for code, title, method in (("BRT", "Radiography,\nsample B", "radiographic"),
                                ("CUT", "Ultrasonic,\nsample C", "ultrasonic")):
        its = [it for it in items if it.dataset == code and it.asterisk == 0 and it.n >= rn.MIN_N]
        n, m = rn.errors(its, "miss")
        label = f2.NDE_PREFIX + f2.NDE_SETS[code][0]
        refs = (("nde_r1.csv miss/" + code, "p", nde_value(nde, code, "p")),
                ("nde_r1.csv miss/" + code, "rho", nde_value(nde, code, "rho")),
                ("pools_summary.csv " + label, "rho", summary_value(summ, label)))
        out.append(Pool(code, title, method, n, m, False, refs))

    mat = rt.build_matrix(rd.load_fbi(str(a.fbi)), FBI_CELL)
    row = cell_row(tw, "fbi", "FE", "twoway_r1.csv")
    label = f2.FORENSIC_CELLS[("fbi", "FE")]
    refs = (("twoway_r1.csv fbi/FE/PRES", "p", float(row["p"])),
            ("twoway_r1.csv fbi/FE/PRES", "rho", float(row["rho"])),
            ("twoway_r1.csv fbi/FE/PRES", "n_items", float(row["n_items"])),
            ("pools_summary.csv " + label, "rho", summary_value(summ, label)))
    out.append(Pool("fbi_FE", "Latent prints 2011,\nfalse exclusion", "forensic examination",
                    mat.X.sum(axis=1), mat.Y.sum(axis=1), True, refs))

    dec, truth = rdm.load(a.derm_data)
    sel = truth == 0
    row = cell_row(dm, "derm_kurvers2016", "fp", "derm_r1.csv")
    label = f2.DERM_CELLS["fp"]
    refs = (("derm_r1.csv fp/PRES", "p", float(row["p"])), ("derm_r1.csv fp/PRES", "rho", float(row["rho"])),
            ("derm_r1.csv fp/PRES", "n_items", float(row["n_items"])),
            ("pools_summary.csv " + label, "rho", summary_value(summ, label)))
    out.append(Pool("derm_fp", "Dermoscopy,\nfalse positive", "dermoscopy",
                    np.full(int(sel.sum()), float(dec.shape[1])), (dec[sel] == 1).sum(axis=1).astype(float), False, refs))
    return out


def check(pool: Pool, p: float, rho: float) -> int:
    """Compare p, rho and the item count with the stored values; log each comparison.

    Args:
        pool: The pool.
        p: Recomputed error rate.
        rho: Recomputed item-side rho.

    Returns:
        Number of mismatches. ``pools_summary.csv`` stores 6 significant digits, so its tolerance is
        half a unit in the sixth digit (at most 5e-7 for these values), within TOL.
    """
    mine = {"p": p, "rho": rho, "n_items": float(len(pool.n))}
    bad = 0
    for src, name, stored in pool.refs:
        d = abs(mine[name] - stored)
        ok = d <= TOL
        bad += not ok
        LOG.info("  %s %-8s recomputed %.10f  stored (%s) %.10f  |d| %.1e", "OK " if ok else "BAD", name,
                 mine[name], src, stored, d)
    return bad


def draw(pools: list[Pool], out: Path) -> None:
    """Draw the four panels and save PDF and SVG.

    Args:
        pools: Pools in panel order.
        out: Output path without suffix.
    """
    plt.rcParams.update({**f2.FONT, "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7.5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    fig, axes = plt.subplots(1, 4, figsize=(FIG_W, FIG_H))
    fig.subplots_adjust(left=0.058, right=0.992, top=0.80, bottom=0.165, wspace=0.30)
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    for idx, (ax, pool) in enumerate(zip(axes, pools)):
        p, rho = moments(pool.n, pool.m)
        obs, exp = observed(pool.n, pool.m), expected(pool.n, p)
        col = f2.METHOD_STYLE[pool.method][0]
        ax.bar(edges[:-1], obs, width=1.0 / N_BINS, align="edge", color=col, edgecolor=f2.EDGE_DARK,
               linewidth=0.35, zorder=2)
        ax.stairs(exp, edges, baseline=None, color=REF_COLOUR, lw=0.9, ls=REF_DASH, zorder=3, path_effects=REF_HALO)
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        top = max(obs.max(), exp.max())
        if pool.symlog:
            ax.set_yscale("symlog", linthresh=1.0, linscale=0.6)
            ax.set_ylim(0.0, top * 6.0)
            ticks = [0, 1, 10, 100]
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.set_yticklabels([str(t) for t in ticks])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.text(0.04, 0.99, "log scale", transform=ax.transAxes, ha="left", va="top", fontsize=7,
                    color=REF_COLOUR, style="italic")
        else:
            ax.set_ylim(0.0, top * 1.42)
            ax.yaxis.get_major_locator().set_params(integer=True, nbins=5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.text(0.0, 1.03, f"({'abcd'[idx]}) {pool.title}", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=7.5, linespacing=1.15)
        p_txt = f"{p:.2f}" if p >= 0.1 else f"{p:.3f}"
        ax.text(0.98, 0.98, f"$p$ = {p_txt}\n$\\rho$ = {rho:.2f}", transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, linespacing=1.3)
    axes[0].set_ylabel("Number of items", fontsize=8)
    fig.text(0.5, 0.015, "Share of people who erred on the item", ha="center", va="bottom", fontsize=8)
    handle = Line2D([], [], color=REF_COLOUR, lw=0.9, ls=REF_DASH, path_effects=REF_HALO,
                    label="Expected if all items were equally difficult")
    fig.legend(handles=[handle], loc="lower right", bbox_to_anchor=(0.992, 0.0), fontsize=7, frameon=False,
               handlelength=2.6, borderpad=0.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    for suf in (".pdf", ".svg"):
        fig.savefig(out.with_suffix(suf))
        LOG.info("wrote %s", out.with_suffix(suf))
    plt.close(fig)


def main() -> None:
    """Parse arguments, read the pools, check them against the stored results, draw the figure.

    Raises:
        SystemExit: if any recomputed value differs from its stored value by more than TOL.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("rows", "fbi", "derm-data", "pools", "twoway", "derm", "nde", "log"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output path without suffix")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(a.log, mode="w", encoding="utf-8"), logging.StreamHandler()])
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    LOG.info("fig_item_rates.py; python %s; numpy %s; matplotlib %s", sys.version.split()[0], np.__version__,
             matplotlib.__version__)
    pools = build_pools(a)
    bad = 0
    for pool in pools:
        p, rho = moments(pool.n, pool.m)
        obs, exp = observed(pool.n, pool.m), expected(pool.n, p)
        LOG.info("== %s: %d items, %d judgements (per item %d-%d), %d errors; p = %.6f, rho = %.6f (shown %s / %.2f)",
                 pool.key, len(pool.n), int(pool.n.sum()), int(pool.n.min()), int(pool.n.max()), int(pool.m.sum()),
                 p, rho, f"{p:.2f}" if p >= 0.1 else f"{p:.3f}", rho)
        LOG.info("  items with no error %d; observed per bin %s", int((pool.m == 0).sum()),
                 " ".join(str(int(v)) for v in obs))
        LOG.info("  expected per bin     %s (sum %.4f)", " ".join(f"{v:.1f}" for v in exp), exp.sum())
        if abs(exp.sum() - len(pool.n)) > 1e-9 or obs.sum() != len(pool.n):
            LOG.info("  BAD bin totals do not equal the item count")
            bad += 1
        bad += check(pool, p, rho)
    if bad:
        raise SystemExit(f"{bad} checks failed; figure not drawn")
    LOG.info("all checks passed")
    draw(pools, a.out)


if __name__ == "__main__":
    main()
