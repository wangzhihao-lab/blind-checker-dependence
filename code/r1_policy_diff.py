"""Intervals for the paired difference rho_B - rho_A of the two review rules (r1_policy_twoway.py).

For every row of policy_twoway.csv (cell x correct-conclusion set C) the item x examiner matrices, the bootstrap
weights and the policy statistics are those of r1_policy_twoway.py (imported: matrices, policy_stats; and from
r1_twoway: boot_weights, summarise, seed_of), with the same seeds and the same draw order: one generator per
cell and scheme, seeded with r1_twoway.seed_of("r1_twoway", dataset, mode, denom, scheme), B = --boot draws.
In each draw drho = rho_B - rho_A is formed from the two statistics of that same draw, and the 95% percentile
interval is taken over the finite draws (items only, examiners only, two-way).

Check (log): the points rho_A, rho_B and the intervals of rho_A and rho_B of all three schemes, recomputed from
the same draws, must equal policy_twoway.csv as written there (10 significant digits). Any mismatch stops the run
before policy_diff.csv is written. No examiner-level numbers are written.

Run (from spike/):
/bin/bash -c \
  'uv run --no-project \
  --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with openpyxl==3.1.5 --with scipy==1.18.1 \
  python -I r1_policy_diff.py \
  --fbi ../data/external/latent2011/fbi_testresponses.txt \
  --footwear ../data/external/footwear2022/FootBB_PublicData_2021-09-29.xlsx \
  --blood ../data/external/blood2021/data.xlsx \
  --latent2025 ../data/external/latent2025/1-s2.0-S0379073825000957-mmc2.xlsx \
  --ref policy_twoway.csv --out . --boot 2000'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ next to the imported scripts

import argparse
import csv
import logging
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_dependence as rd
import r1_policy as rp
import r1_policy_twoway as pt
import r1_twoway as rt

logger = logging.getLogger(__name__)
SCHEMES = ("items", "persons", "twoway")


def fmt(v: object) -> object:
    """CSV formatting: floats with 10 significant digits (as policy_twoway.csv)."""
    return f"{v:.10g}" if isinstance(v, float) else v


def check(tag: str, label: str, mine: float, ref: str, lines: list[str]) -> bool:
    """Compare one value, formatted as in policy_twoway.csv, with the stored string; log the result."""
    s = f"{mine:.10g}"
    ok = s == ref
    lines.append(f"{'OK ' if ok else 'BAD'} {tag} {label}: mine {s} policy_twoway {ref}")
    return ok


def main() -> None:
    """All rows of policy_twoway.csv: write policy_diff.csv and policy_diff.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--fbi", "--footwear", "--blood", "--latent2025", "--ref", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "policy_diff.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    t0 = time.time()
    logger.info("r1_policy_diff.py; python %s; numpy %s; boot %d; %s", sys.version.split()[0], np.__version__,
                args.boot, time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(args.ref, newline="") as fh:
        ref = {(r["dataset"], r["mode"], r["denom"], r["correct_set"]): r for r in csv.DictReader(fh)}
    data = {"fbi": rd.load_fbi(str(args.fbi)), "footwear": rd.load_footwear(str(args.footwear)),
            "blood": rd.load_blood(str(args.blood)), "latent2025": rp.load_2025(args.latent2025)}
    lines: list[str] = []
    rows: list[dict[str, object]] = []
    n_bad = 0
    for c in rp.cells():
        cats_kept = [g for g in rp.CATEGORIES[c.dataset] if g not in c.excl]
        seeds = {sch: rt.seed_of("r1_twoway", c.dataset, c.mode, c.denom, sch) for sch in SCHEMES}
        for ctag, cset in c.c_sets:
            key = (c.dataset, c.mode, c.denom, ctag)
            tag = "/".join(key)
            rf = ref[key]
            if int(rf["boot"]) != args.boot or any(int(rf[f"seed_{s}"]) != seeds[s] for s in SCHEMES):
                raise SystemExit(f"{tag}: boot or seeds differ from policy_twoway.csv")
            m, M = pt.matrices(data[c.dataset], c, cats_kept, cset)
            I, J = m.X.shape
            p0 = pt.policy_stats(m.X, m.Y, M, np.ones((1, I)), np.ones((1, J)))
            rhoA, rhoB = float(p0["rho_A"][0]), float(p0["rho_B"][0])
            ok = check(tag, "rhoA point", rhoA, rf["rhoA"], lines) & check(tag, "rhoB point", rhoB, rf["rhoB"], lines)
            row: dict[str, object] = {"dataset": c.dataset, "mode": c.mode, "denom": c.denom, "correct_set": ctag,
                                      "rhoA": rhoA, "rhoB": rhoB, "drho": rhoB - rhoA}
            for sch in SCHEMES:
                bs = pt.policy_stats(m.X, m.Y, M, *rt.boot_weights(m, sch, args.boot,
                                                                   np.random.default_rng(seeds[sch])))
                for s, k in (("rho_A", "rhoA"), ("rho_B", "rhoB")):
                    lo, hi, _, _ = rt.summarise(bs[s])
                    ok &= check(tag, f"{k} {sch} lo", lo, rf[f"{k}_{sch}_lo"], lines)
                    ok &= check(tag, f"{k} {sch} hi", hi, rf[f"{k}_{sch}_hi"], lines)
                lo, hi, _, nanf = rt.summarise(bs["rho_B"] - bs["rho_A"])
                row[f"drho_{sch}_lo"], row[f"drho_{sch}_hi"] = lo, hi
                if nanf:
                    row[f"drho_{sch}_nanfrac"] = nanf
            row["boot"] = args.boot
            row.update({f"seed_{s}": seeds[s] for s in SCHEMES})
            rows.append(row)
            n_bad += not ok
            logger.info("%-34s rhoA %.4f rhoB %.4f drho %.4f  items [%.3f, %.3f]  persons [%.3f, %.3f]  "
                        "twoway [%.3f, %.3f]  checks %s", tag, rhoA, rhoB, row["drho"], row["drho_items_lo"],
                        row["drho_items_hi"], row["drho_persons_lo"], row["drho_persons_hi"], row["drho_twoway_lo"],
                        row["drho_twoway_hi"], "OK" if ok else "BAD")
    logger.info("== checks against policy_twoway.csv (%d lines, %d BAD)", len(lines),
                sum(x.startswith("BAD") for x in lines))
    for x in lines:
        logger.info("  %s", x)
    if n_bad or len(rows) != len(ref):
        raise SystemExit(f"{n_bad} rows failed the check against policy_twoway.csv ({len(rows)} of {len(ref)} rows); "
                         "policy_diff.csv not written")
    fields: list[str] = []
    for r in rows:
        fields += [x for x in r if x not in fields]
    with open(args.out / "policy_diff.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for r in rows:
            wr.writerow({x: fmt(v) for x, v in r.items()})
    logger.info("wrote policy_diff.csv (%d rows); done in %.1f s", len(rows), time.time() - t0)


if __name__ == "__main__":
    main()
