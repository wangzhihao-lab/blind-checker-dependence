"""Crack sizes in each of the 13 Have Cracks miss pools (supplementary Table S6).

The flaws and sizes are exactly those of the size conditioning in ``r1_nde.py`` (section 3, size source
``catalogued``): rows of ``havecracks_rowtotals_m.csv`` read by ``r1_nde.load_rows`` (rows with k and n),
confirmed cracks only (asterisk 0), at least ``r1_nde.MIN_N`` inspections, and a catalogued size
``flaw_size_in`` > 0 (the size column of the report's Figure 5, in inches). ``load_rows`` and ``MIN_N`` are imported from
``r1_nde.py``, so the selection cannot drift from the analysis. For each pool: number of cracks with a size,
minimum, median (numpy.median), maximum, and the geometric standard deviation exp(sd(ln size)), with the
sample standard deviation (ddof = 1). Sizes are given in inches (as printed in the report) and in mm
(x 25.4). A size printed as "<.02" is stored by the build as 0.02 in and flagged ``size_censored``; the
count of such cracks is written per pool.

Check: the crack count of every pool equals ``n_items`` of the ``cond_catalogued_all`` and ``bb_catalogued``
rows of ``nde_r1.csv`` (the conditioning analysis). The two sample-E pools have fewer than
``r1_nde.MIN_ITEMS_COND`` (20) flaws and no conditioning rows; their count is checked against the ``miss``
rows of ``nde_r1.csv`` instead. Any mismatch stops the script with exit code 1 (no csv written).

Outputs: ``--out`` (pool_sizes.csv) and ``--log`` (pool_sizes.log).

Run (from spike/):
    /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 \
        --with scipy==1.18.1 python -I r1_pool_sizes.py --rows ../data/nde/havecracks_rowtotals_m.csv \
        --nde nde_r1.csv --out pool_sizes.csv --log pool_sizes.log'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ next to the imported script

import argparse
import csv
import logging
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_nde as rn

LOG = logging.getLogger(__name__)
MM_PER_IN = 25.4
# the 13 miss pools in the order of Table 4
MISS_CODES = ["AET", "AUT", "AUA", "BET", "BEO", "BRT", "CUT", "CPT", "EEH", "EEA", "FEH", "FEA", "FUT"]
FIELDS = ["dataset", "n_cracks", "n_censored", "min_in", "median_in", "max_in", "min_mm", "median_mm", "max_mm",
          "sd_ln", "geo_sd", "check_source", "check_n_items"]


def censored_rows(path: Path) -> set[tuple[str, int]]:
    """(figure, row) of the rows whose catalogued size is censored ("<.02").

    Args:
        path: havecracks_rowtotals_m.csv.

    Returns:
        Set of (figure, row) keys.
    """
    with path.open(encoding="utf-8", newline="") as fh:
        return {(r["figure"], int(r["row"])) for r in csv.DictReader(fh) if r["size_censored"] == "1"}


def nde_counts(path: Path) -> dict[tuple[str, str], int]:
    """``n_items`` of nde_r1.csv by (analysis, dataset), for the analyses used in the check.

    Raises:
        ValueError: if one (analysis, dataset) carries two different n_items.
    """
    out: dict[tuple[str, str], int] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["analysis"] in ("cond_catalogued_all", "bb_catalogued", "miss") and r["n_items"]:
                key, n = (r["analysis"], r["dataset"]), int(float(r["n_items"]))
                if out.setdefault(key, n) != n:
                    raise ValueError(f"nde_r1.csv {key}: n_items {out[key]} and {n}")
    return out


def main() -> None:
    """Compute the size summary of each miss pool, check the counts and write csv and log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=Path, required=True, help="data/nde/havecracks_rowtotals_m.csv")
    ap.add_argument("--nde", type=Path, required=True, help="spike/nde_r1.csv")
    ap.add_argument("--out", type=Path, required=True, help="pool_sizes.csv")
    ap.add_argument("--log", type=Path, required=True, help="pool_sizes.log")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(a.log, mode="w", encoding="utf-8"), logging.StreamHandler()])
    LOG.info("r1_pool_sizes.py; python %s; numpy %s; rows %s; MIN_N %d (from r1_nde.py)", sys.version.split()[0],
             np.__version__, a.rows, rn.MIN_N)
    items = rn.load_rows(a.rows)
    cens = censored_rows(a.rows)
    counts = nde_counts(a.nde)
    rows: list[dict[str, object]] = []
    bad: list[str] = []
    LOG.info("%-4s %6s %4s | %8s %8s %8s | %6s %6s %6s | %6s %6s | check", "pool", "cracks", "cens", "min in",
             "med in", "max in", "min mm", "med mm", "max mm", "sd ln", "geoSD")
    for ds in MISS_CODES:
        # selection of r1_nde.main (sections 1 and 3): confirmed cracks with n >= MIN_N, then size > 0
        pool = [it for it in items if it.dataset == ds and it.asterisk == 0 and it.n >= rn.MIN_N]
        sized = [it for it in pool if it.size_cat is not None and it.size_cat > 0]
        if len(sized) != len(pool):
            LOG.info("NOTE %s: %d of %d cracks have no catalogued size", ds, len(pool) - len(sized), len(pool))
        sz = np.array([it.size_cat for it in sized], float)
        ln = np.log(sz)
        sd = float(ln.std(ddof=1))
        ncens = sum((it.figure, it.row) in cens for it in sized)
        src = next((s for s in ("cond_catalogued_all", "bb_catalogued") if (s, ds) in counts), "miss")
        ref = counts.get((src, ds))
        for s in ("cond_catalogued_all", "bb_catalogued"):
            if (s, ds) in counts and counts[(s, ds)] != len(sized):
                bad.append(f"{ds}: {len(sized)} cracks with size, nde_r1.csv {s} n_items {counts[(s, ds)]}")
        if ref != len(sized):
            bad.append(f"{ds}: {len(sized)} cracks with size, nde_r1.csv {src} n_items {ref}")
        row = {"dataset": ds, "n_cracks": len(sized), "n_censored": ncens,
               "min_in": float(sz.min()), "median_in": float(np.median(sz)), "max_in": float(sz.max()),
               "min_mm": float(sz.min()) * MM_PER_IN, "median_mm": float(np.median(sz)) * MM_PER_IN,
               "max_mm": float(sz.max()) * MM_PER_IN, "sd_ln": sd, "geo_sd": float(np.exp(sd)),
               "check_source": src, "check_n_items": ref}
        rows.append(row)
        LOG.info("%-4s %6d %4d | %8.3f %8.3f %8.3f | %6.2f %6.2f %6.2f | %6.3f %6.3f | %s n_items %s %s", ds,
                 len(sized), ncens, row["min_in"], row["median_in"], row["max_in"], row["min_mm"], row["median_mm"],
                 row["max_mm"], sd, row["geo_sd"], src, ref, "OK" if ref == len(sized) else "MISMATCH")
    if bad:
        for b in bad:
            LOG.error("MISMATCH %s", b)
        LOG.error("stopped: crack counts differ from the conditioning analysis; no csv written")
        sys.exit(1)
    LOG.info("all 13 crack counts agree with nde_r1.csv (11 against cond_catalogued_all and bb_catalogued, "
             "%d against miss)", sum(r["check_source"] == "miss" for r in rows))
    LOG.info("geometric SD = exp(sample SD of ln size, ddof = 1); sizes censored at '<.02' are taken as 0.02 in, "
             "as in r1_nde.py")
    with a.out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    LOG.info("wrote %s (%d rows)", a.out, len(rows))


if __name__ == "__main__":
    main()
