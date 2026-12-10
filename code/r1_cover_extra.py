"""Coverage of the item / person / two-way bootstrap intervals for three more object pools.

r1_twoway.py checked the coverage of its percentile intervals on five cells (twoway_cover.csv). This script
runs the identical check, by calling r1_twoway's own functions (build_matrix, estimates, calibrate via
cover_rows, model_truth, simulate, boot_weights), on three further pools of the paper:
  blood/FalsePrompt_D/PRES      - bloodstain, definitive "yes" on a false prompt (items clustered by sample);
  derm_kurvers2016/miss/PRES    - 27 melanomas x 40 dermatologists, complete matrix (each lesion own cluster);
  derm_kurvers2016/fp/PRES      - 81 non-melanomas x 40 dermatologists, complete matrix (each lesion own cluster).
For each: calibrate the crossed logit model logit pi_ij = mu + a_i + b_j, a ~ N(0, s_a^2), b ~ N(0, s_b^2), so
that the model's p, rho and rho_person equal the observed point estimates; draw n_sets data sets on the cell's
real answered pattern X; for each set draw B bootstrap replicates per scheme (items only, persons only, two-way)
and record whether the 95% percentile interval covers the model truth. The bootstrap is the one used in the
paper for that pool: blood resamples whole samples (r1_twoway clusters), skin lesions resample lesions (cluster
index = lesion index, which makes r1_twoway.boot_weights identical to r1_derm.boot_weights).
Seeds follow r1_twoway.cover_rows: zlib.crc32("r1_twoway|cover|<dataset>|<mode>|<denom>") % 2**32.

Reproducibility check: blood/TruePrompt_E/PRES, already in twoway_cover.csv, is re-run with the same sets, B and
seed rule, and its coverages are compared with the stored rows (written to the log only, not to the CSV).
Point estimates are checked against twoway_r1.csv and derm_r1.csv. Loaders come from r1_dependence.py and
r1_derm.py; no script or stored result is modified; no examiner or reader ids are written.

Run (from spike/):
/bin/bash -c 'uv run --no-project \
  --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with openpyxl==3.1.5 --with scipy==1.18.1 \
  python -I r1_cover_extra.py --blood ../data/external/blood2021/data.xlsx \
  --derm ../data/external/kurvers2016/pnas.1601827113.sd01.xlsx --ref-twoway twoway_r1.csv \
  --ref-derm derm_r1.csv --ref-cover twoway_cover.csv --out . --sets 300 --sim-boot 500'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ next to the imported scripts

import argparse
import csv
import logging
import os
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one core

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_dependence as rd
import r1_derm as rdm
import r1_twoway as rt

logger = logging.getLogger(__name__)
DERM = "derm_kurvers2016"
REPRO = ("blood", "TruePrompt_E", "PRES")
NEW = (("blood", "FalsePrompt_D", "PRES"), (DERM, "miss", "PRES"), (DERM, "fp", "PRES"))
LOG_A, HIGH_A = -8.0, 3.0  # bounds of log sigma in r1_twoway.calibrate
REPRO_TOL = 0.03  # largest tolerated |coverage difference| in the reproducibility check (about 2 SE at 300 sets)


def derm_mats(path: Path) -> dict[str, tuple[rt.Cell, rt.Mat]]:
    """Skin-lesion cells as r1_twoway Cell / Mat objects (each lesion its own cluster).

    Args:
        path: the Kurvers 2016 Dataset S1 workbook.
    Returns:
        mode name -> (cell, matrices) for "miss" and "fp".
    """
    D, truth = rdm.load(path)
    out = {}
    for name, t, err_dec in rdm.MODES:
        sel = truth == t
        X = np.ones((int(sel.sum()), D.shape[1]))
        Y = (D[sel] == err_dec).astype(float)
        I = X.shape[0]
        m = rt.Mat(X, Y, np.arange(I), I, X.sum(axis=0) >= 3, 0, 0)
        out[name] = (rt.Cell(DERM, name, "PRES", t, frozenset(), frozenset()), m)
    return out


def point(m: rt.Mat) -> dict[str, float]:
    """Unweighted point estimates of one cell (r1_twoway.estimates with unit weights)."""
    I, J = m.X.shape
    return {s: float(v[0]) for s, v in rt.estimates(m, m.Y, np.ones((1, I)), np.ones((1, J))).items()}


def check_points(key: tuple[str, str, str], pt: dict[str, float], m: rt.Mat, ref: dict[tuple[str, str, str], dict],
                 checks: list[str]) -> None:
    """Compare point estimates and counts with the stored twoway_r1.csv / derm_r1.csv row (10 significant digits)."""
    row = ref[key]
    tag = "/".join(key)
    for s in ("p", "c2", "rho", "q", "d2", "rho_person"):
        ok = f"{pt[s]:.10g}" == row[s]
        checks.append(f"{'OK ' if ok else 'BAD'} {tag} {s}: {pt[s]:.10g} vs stored {row[s]}")
    for s, v in (("n_items", m.X.shape[0]), ("n_persons", m.X.shape[1]), ("n_resp", int(m.X.sum())),
                 ("n_err", int(m.Y.sum()))):
        checks.append(f"{'OK ' if str(v) == row[s] else 'BAD'} {tag} {s}: {v} vs stored {row[s]}")


def boundary_note(sa: float, sb: float, note: str) -> str:
    """Flag a sigma fixed small or sitting at a bound of r1_twoway.calibrate."""
    flags = [note] if note else []
    for name, s in (("s_a", sa), ("s_b", sb)):
        if s == rt.SIGMA_SMALL:
            continue
        if abs(np.log(s) - LOG_A) < 1e-6 or abs(np.log(s) - HIGH_A) < 1e-6:
            flags.append(f"{name} at bound ({s:.4g})")
    return "; ".join(flags) or "all free, interior"


def log_cell(rows: list[dict[str, object]], secs: float) -> None:
    """Log calibration and the coverage table (with miss counts) of one cell."""
    r0 = rows[0]
    n = int(r0["n_sets"])
    logger.info("-- %s/%s/%s: mu %.6f s_a %.6f s_b %.6f; calibration: %s; max|resid| %.1e; seed %d; %d sets x B %d; "
                "%.1f s", r0["dataset"], r0["mode"], r0["denom"], r0["mu"], r0["sigma_a"], r0["sigma_b"],
                boundary_note(float(r0["sigma_a"]), float(r0["sigma_b"]), str(r0["sigma_note"])),
                r0["calib_max_resid"], r0["seed"], n, r0["boot"], secs)
    logger.info("   %-10s %9s %9s | %-7s %8s %6s %6s %6s %8s", "stat", "true", "bias", "scheme", "coverage", "undef",
                "t>hi", "t<lo", "width")
    for r in rows:
        logger.info("   %-10s %9.5f %9.5f | %-7s %8.3f %6d %6d %6d %8.4f", r["stat"], r["true"], r["bias"], r["scheme"],
                    r["coverage_all"], r["n_ci_undefined"], round(float(r["miss_below"]) * n),
                    round(float(r["miss_above"]) * n), r["mean_width"])


def repro_check(mine: list[dict[str, object]], ref_path: Path, checks: list[str]) -> None:
    """Compare the re-run of a stored cell with twoway_cover.csv, statistic by statistic and scheme by scheme."""
    with open(ref_path) as fh:
        ref = {(r["stat"], r["scheme"]): r for r in csv.DictReader(fh)
               if (r["dataset"], r["mode"], r["denom"]) == REPRO}
    worst = 0.0
    exact = 0
    for r in mine:
        o = ref[(str(r["stat"]), str(r["scheme"]))]
        d = abs(float(r["coverage_all"]) - float(o["coverage_all"]))
        worst = max(worst, d)
        exact += rt.fmt(r["coverage_all"]) == o["coverage_all"] and rt.fmt(r["true"]) == o["true"]
        logger.info("   repro %-10s %-7s coverage %.4f vs stored %s |d| %.4f; seed %s vs %s", r["stat"], r["scheme"],
                    r["coverage_all"], o["coverage_all"], d, r["seed"], o["seed"])
    tag = "/".join(REPRO)
    checks.append(f"{'OK ' if worst <= REPRO_TOL else 'BAD'} {tag} reproducibility: max |coverage diff| {worst:.4f} "
                  f"(tolerance {REPRO_TOL}); {exact}/{len(mine)} rows identical to stored (coverage and truth)")


def main() -> None:
    """Run the coverage check on the three pools and the reproducibility cell; write cover_extra.csv and .log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--blood", "--derm", "--ref-twoway", "--ref-derm", "--ref-cover", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--sets", type=int, default=300)
    ap.add_argument("--sim-boot", type=int, default=500)
    ap.add_argument("--log-name", default="cover_extra.log")
    ap.add_argument("--csv-name", default="cover_extra.csv")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / args.log_name, mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    t0 = time.time()
    logger.info("r1_cover_extra.py; python %s; numpy %s; scipy %s; threads %s; sets %d; sim boot %d; %s",
                sys.version.split()[0], np.__version__, scipy.__version__,
                ",".join(f"{v}={os.environ.get(v)}" for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                                               "OMP_NUM_THREADS")),
                args.sets, args.sim_boot, time.strftime("%Y-%m-%d %H:%M:%S"))
    blood = rd.load_blood(str(args.blood))
    mats: dict[tuple[str, str, str], tuple[rt.Cell, rt.Mat]] = {}
    for c in rt.cells():
        key = (c.dataset, rt.mode_name(c), c.denom)
        if key in (REPRO, *NEW):
            mats[key] = (c, rt.build_matrix(blood, c))
    for name, cm in derm_mats(args.derm).items():
        mats[(DERM, name, "PRES")] = cm
    with open(args.ref_twoway) as fh:
        ref = {(r["dataset"], r["mode"], r["denom"]): r for r in csv.DictReader(fh)}
    with open(args.ref_derm) as fh:
        ref.update({(DERM, r["mode"], r["denom"]): r for r in csv.DictReader(fh)})
    checks: list[str] = []
    order = (REPRO, *NEW)
    pts = {}
    for key in order:
        c, m = mats[key]
        pts[key] = point(m)
        check_points(key, pts[key], m, ref, checks)
        I, J = m.X.shape
        logger.info("== %s: items %d clusters %d persons %d (n_j>=3: %d) resp %d err %d; p %.5f rho %.4f "
                    "rho_person %.4f; cover seed %d", "/".join(key), I, m.n_clusters, J, int(m.pmask.sum()),
                    int(m.X.sum()), int(m.Y.sum()), pts[key]["p"], pts[key]["rho"], pts[key]["rho_person"],
                    rt.seed_of("r1_twoway", "cover", c.dataset, rt.mode_name(c), c.denom))
    out: list[dict[str, object]] = []
    for key in order:
        c, m = mats[key]
        ts = time.time()
        rows = rt.cover_rows(c, m, pts[key], args.sets, args.sim_boot)
        secs = time.time() - ts
        log_cell(rows, secs)
        if key == REPRO:
            repro_check(rows, args.ref_cover, checks)
        else:
            out += rows
    with open(args.ref_cover) as fh:
        ref_fields = next(csv.reader(fh))
    if list(out[0]) != ref_fields:
        checks.append(f"BAD column names differ from {args.ref_cover.name}")
    else:
        checks.append(f"OK  column names identical to {args.ref_cover.name} ({len(ref_fields)} columns)")
    rt.write_csv(args.out / args.csv_name, out)
    logger.info("== summary: coverage of nominal 95% intervals for rho (item side) and rho_person (person side)")
    logger.info("%-30s %-10s %8s | %6s %6s %6s", "cell", "stat", "true", "cov I", "cov P", "cov 2")
    for i in range(0, len(out), len(rt.SCHEMES)):
        g = out[i:i + len(rt.SCHEMES)]
        if g[0]["stat"] in ("rho", "rho_person"):
            logger.info("%-30s %-10s %8.4f | %6.3f %6.3f %6.3f", f"{g[0]['dataset']}/{g[0]['mode']}/{g[0]['denom']}",
                        g[0]["stat"], g[0]["true"], *(x["coverage_all"] for x in g))
    n_bad = sum(x.startswith("BAD") for x in checks)
    logger.info("== checks (%d, %d BAD)", len(checks), n_bad)
    for x in checks:
        logger.info("  %s", x)
    logger.info("wrote %s (%d rows); done in %.1f s", args.csv_name, len(out), time.time() - t0)
    if n_bad:
        raise SystemExit(f"{n_bad} checks failed")


if __name__ == "__main__":
    main()
