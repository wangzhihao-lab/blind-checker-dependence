"""Two-way bootstrap intervals for "three all err / chain prediction" in the five forensic pools.

Pools (item side, PRES denominator): fbi FE, latent2025 FE, footwear FE_strict, blood TruePrompt_E,
blood FalsePrompt_D. For each pool the statistics are those of r1_derm.py: p, E2, E3, c2 = E2/p, c3 = E3/E2,
rho = (c2 - p)/(1 - p), chain = p c2^2, ratio = E3/chain. Weighted moments over ordered pairs / triples of distinct
examiners are computed by r1_derm.side (imported, not copied): with n = sum v X, k = sum v Y, n_r = sum v^r X,
k_r = sum v^r Y, t2 = (k^2 - k_2)/(n^2 - n_2), t3 = (k^3 - 3 k k_2 + 2 k_3)/(n^3 - 3 n n_2 + 2 n_3), items averaged
with weights w_i (an item enters E3 only when its triple denominator is positive in that draw).

Data, item x examiner matrices, clusters and bootstrap weights come from r1_twoway.py (imported): cells(),
build_matrix(), boot_weights(), i.e. items = whole-cluster multinomial weights, persons = multinomial weights over
examiners, twoway = both drawn independently (cell weight w_i v_j). 95% percentile intervals over finite draws,
B = --boot. Seeds: zlib.crc32("r1_twoway|<dataset>|<mode>|<denom>|<scheme>") % 2**32, the same strings and the
same draw order as r1_twoway.py, so the rho intervals reproduce twoway_r1.csv digit for digit.

Checks (log): (1) p, c2, rho points against twoway_r1.csv (relative 1e-9) and the rho intervals of all three
schemes against twoway_r1.csv (identical draws, so equal to the stored 10 digits); (2) ratio point against
review_updates.csv block B ratio_obs_chain (equal at the stored 6 significant digits, i.e. relative error
below about 5e-6), the items-only interval against
block B lo/hi (different seed: resampling error), and, as an exact reproduction, the items-only interval redrawn
with block B's own seed (crc32("r1_review_updates|B|forensic|<dataset>/<mode>")), which must equal the stored
6 digits; (3) the skin-lesion false-positive cell of Kurvers 2016 run through this script's pipeline with
r1_derm.py's seeds (crc32("r1_derm|derm|fp|PRES|<scheme>")), whose E3, chain, ratio and c3 intervals must equal
derm_r1.csv (same draws). No examiner-level numbers are written.

Run (from spike/):
/bin/bash -c 'uv run --no-project \
  --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with openpyxl==3.1.5 --with scipy==1.18.1 \
  python -I r1_chain_twoway.py \
  --fbi ../data/external/latent2011/fbi_testresponses.txt \
  --footwear ../data/external/footwear2022/FootBB_PublicData_2021-09-29.xlsx \
  --blood ../data/external/blood2021/data.xlsx \
  --latent2025 ../data/external/latent2025/1-s2.0-S0379073825000957-mmc2.xlsx \
  --derm ../data/external/kurvers2016/pnas.1601827113.sd01.xlsx \
  --ref-twoway twoway_r1.csv --ref-review review_updates.csv --ref-derm derm_r1.csv --out . --boot 2000'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ next to the imported scripts

import argparse
import csv
import logging
import os
import time
import zlib
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one core

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_dependence as rd
import r1_derm as rde
import r1_policy as rp
import r1_twoway as rt

logger = logging.getLogger(__name__)
POOLS = (("fbi", "FE"), ("latent2025", "FE"), ("footwear", "FE_strict"), ("blood", "TruePrompt_E"),
         ("blood", "FalsePrompt_D"))
SCHEMES = ("items", "persons", "twoway")
STATS = ("p", "E2", "E3", "c2", "c3", "rho", "chain", "ratio")
OUT_STATS = ("E3", "chain", "ratio", "c3", "p", "c2", "rho")


def seed_of(*parts: str) -> int:
    """Seed from zlib.crc32 of the '|'-joined parts."""
    return zlib.crc32("|".join(parts).encode()) % 2**32


def item_stats(m: rt.Mat, W: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
    """Item-side p, E2, E3, c2, c3, rho, chain, ratio for item weights W (B, I) and examiner weights V (B, J)."""
    return rde.side(m.X, m.Y, V, W)


def intervals(m: rt.Mat, seeds: dict[str, int], boot: int,
              schemes: tuple[str, ...] = SCHEMES) -> dict[str, object]:
    """Point estimates and 95% percentile intervals (three schemes) of STATS for one matrix.

    Args:
        m: item x examiner matrices with cluster index.
        seeds: seed per scheme.
        boot: number of bootstrap draws.
        schemes: the schemes to run.
    Returns:
        Flat dict: <stat>, <stat>_<scheme>_lo/hi/se/nanfrac.
    """
    I, J = m.X.shape
    row: dict[str, object] = {s: float(v[0]) for s, v in item_stats(m, np.ones((1, I)), np.ones((1, J))).items()}
    for sch in schemes:
        bs = item_stats(m, *rt.boot_weights(m, sch, boot, np.random.default_rng(seeds[sch])))
        for s in STATS:
            lo, hi, se, nanf = rt.summarise(bs[s])
            row.update({f"{s}_{sch}_lo": lo, f"{s}_{sch}_hi": hi, f"{s}_{sch}_se": se, f"{s}_{sch}_nanfrac": nanf})
    return row


def read_csv(path: Path) -> list[dict[str, str]]:
    """All rows of a CSV file."""
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def rel(a: float, b: float) -> float:
    """Relative difference |a - b| / max(|b|, 1e-300)."""
    return abs(a - b) / max(abs(b), 1e-300)


def check_twoway(tag: str, row: dict[str, object], ref: dict[str, str], lines: list[str]) -> None:
    """p, c2, rho points (relative 1e-9) and rho intervals (same 10 digits) against twoway_r1.csv."""
    for s in ("p", "c2", "rho"):
        r = rel(float(row[s]), float(ref[s]))
        lines.append(f"{'OK ' if r <= 1e-9 else 'BAD'} [1] {tag} {s}: mine {row[s]:.12g} twoway_r1 {ref[s]} rel {r:.1e}")
    for sch in SCHEMES:
        for e in ("lo", "hi"):
            key = f"rho_{sch}_{e}"
            mine = f"{row[key]:.10g}"
            lines.append(f"{'OK ' if mine == ref[key] else 'BAD'} [1] {tag} {key}: mine {mine} twoway_r1 {ref[key]}"
                         f" |d| {abs(float(row[key]) - float(ref[key])):.1e}")


def check_review(tag: str, row: dict[str, object], rep: dict[str, object], ref: dict[str, tuple[float, float, float]],
                 lines: list[str]) -> None:
    """Ratio and c3 against review_updates.csv block B: point, own-seed items interval, block-B-seed reproduction."""
    for s, bkey in (("ratio", "ratio_obs_chain"), ("c3", "c3"), ("E3", "E3_obs"), ("chain", "E3_chain")):
        est, lo, hi = ref[bkey]
        r = rel(float(row[s]), est)
        ok = f"{float(row[s]):.6g}" == f"{est:.6g}"
        lines.append(f"{'OK ' if ok else 'BAD'} [2] {tag} {s} point: mine {row[s]:.8g} block B {est:.6g} "
                     f"(equal at the stored 6 digits: {ok}) rel {r:.1e}")
        mlo, mhi = float(row[f"{s}_items_lo"]), float(row[f"{s}_items_hi"])
        lines.append(f"INFO [2] {tag} {s} items-only interval (r1_twoway seed): mine [{mlo:.6g}, {mhi:.6g}] block B "
                     f"[{lo:.6g}, {hi:.6g}] diff ends {mlo - lo:+.3g} / {mhi - hi:+.3g}")
        rlo, rhi = f"{float(rep[f'{s}_items_lo']):.6g}", f"{float(rep[f'{s}_items_hi']):.6g}"
        ok = rlo == f"{lo:.6g}" and rhi == f"{hi:.6g}"
        lines.append(f"{'OK ' if ok else 'BAD'} [2] {tag} {s} items-only interval with block B seed: "
                     f"[{rlo}, {rhi}] vs stored [{lo:.6g}, {hi:.6g}]")


def derm_check(path: Path, ref_path: Path, boot: int, lines: list[str]) -> None:
    """Run the skin-lesion false-positive cell through this pipeline with r1_derm's seeds; compare with derm_r1.csv."""
    D, truth = rde.load(path)
    sel = truth == 0
    X = np.ones((int(sel.sum()), D.shape[1]))
    Y = (D[sel] == 1).astype(float)
    I = X.shape[0]
    m = rt.Mat(X, Y, np.arange(I), I, X.sum(axis=0) >= 3, 0, 0)
    seeds = {sch: seed_of("r1_derm", "derm", "fp", "PRES", sch) for sch in SCHEMES}
    row = intervals(m, seeds, boot)
    ref = next(r for r in read_csv(ref_path) if r["mode"] == "fp")
    if int(ref["boot"]) != boot:
        lines.append(f"INFO [3] derm fp: derm_r1.csv has boot {ref['boot']}, this run {boot}; exact equality "
                     "of intervals not expected")
    logger.info("derm fp check: lesions %d readers %d; seeds %s", I, D.shape[1],
                "/".join(str(seeds[s]) for s in SCHEMES))
    for s in ("E3", "chain", "ratio", "c3", "p", "c2", "rho"):
        r = rel(float(row[s]), float(ref[s]))
        lines.append(f"{'OK ' if r <= 1e-9 else 'BAD'} [3] derm fp {s} point: mine {row[s]:.10g} derm_r1 {ref[s]} "
                     f"rel {r:.1e}")
        for sch in SCHEMES:
            for e in ("lo", "hi"):
                key = f"{s}_{sch}_{e}"
                mine = f"{row[key]:.10g}"
                d = abs(float(row[key]) - float(ref[key]))
                tag = "OK " if mine == ref[key] else ("BAD" if int(ref["boot"]) == boot else "INFO")
                lines.append(f"{tag} [3] derm fp {key}: mine {mine} derm_r1 {ref[key]} |d| {d:.1e}")


def fmt(v: object) -> object:
    """CSV formatting: floats with 10 significant digits."""
    return f"{v:.10g}" if isinstance(v, float) else v


def main() -> None:
    """Five forensic pools: write chain_twoway.csv and chain_twoway.log; run the three checks."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--fbi", "--footwear", "--blood", "--latent2025", "--derm", "--ref-twoway", "--ref-review", "--ref-derm",
              "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "chain_twoway.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    t0 = time.time()
    logger.info("r1_chain_twoway.py; python %s; numpy %s; boot %d; threads %s; %s", sys.version.split()[0],
                np.__version__, args.boot, os.environ.get("OPENBLAS_NUM_THREADS"), time.strftime("%Y-%m-%d %H:%M:%S"))
    data = {"fbi": rd.load_fbi(str(args.fbi)), "footwear": rd.load_footwear(str(args.footwear)),
            "blood": rd.load_blood(str(args.blood)), "latent2025": rp.load_2025(args.latent2025)}
    tw = {(r["dataset"], r["mode"], r["denom"]): r for r in read_csv(args.ref_twoway)}
    bref: dict[str, dict[str, tuple[float, float, float]]] = {}
    for r in read_csv(args.ref_review):
        if r["block"] == "B":
            bref.setdefault(r["dataset"], {})[r["stat"]] = (float(r["est"]), float(r["lo"]), float(r["hi"]))
    lines: list[str] = []
    rows: list[dict[str, object]] = []
    for ds, mode in POOLS:
        c = next(x for x in rt.cells() if x.dataset == ds and x.mode == mode and x.denom == "PRES" and not x.drop_top)
        m = rt.build_matrix(data[ds], c)
        seeds = {sch: rt.seed_of("r1_twoway", ds, mode, "PRES", sch) for sch in SCHEMES}
        ts = time.time()
        st = intervals(m, seeds, args.boot)
        I, J = m.X.shape
        row: dict[str, object] = {"dataset": ds, "mode": mode, "denom": "PRES", "n_items": I,
                                  "n_clusters": m.n_clusters, "n_persons": J, "n_resp": int(m.X.sum()),
                                  "n_err": int(m.Y.sum())}
        for s in OUT_STATS:
            row[s] = st[s]
            for sch in SCHEMES:
                row[f"{s}_{sch}_lo"], row[f"{s}_{sch}_hi"] = st[f"{s}_{sch}_lo"], st[f"{s}_{sch}_hi"]
                row[f"{s}_{sch}_nanfrac"] = st[f"{s}_{sch}_nanfrac"]
        for sch in SCHEMES:
            row[f"seed_{sch}"] = seeds[sch]
        row["seed"] = "/".join(str(seeds[s]) for s in SCHEMES)
        row["boot"] = args.boot
        rows.append(row)
        logger.info("== %s/%s/PRES: items %d clusters %d examiners %d resp %d err %d; seeds items/persons/twoway %s "
                    "(crc32 of 'r1_twoway|%s|%s|PRES|<scheme>'); %.1f s", ds, mode, I, m.n_clusters, J,
                    row["n_resp"], row["n_err"], row["seed"], ds, mode, time.time() - ts)
        tag = f"{ds}/{mode}"
        check_twoway(tag, st, tw[(ds, mode, "PRES")], lines)
        rep_seed = seed_of("r1_review_updates", "B", "forensic", tag)
        rep = intervals(m, {"items": rep_seed}, args.boot, ("items",))
        check_review(tag, st, rep, bref[tag], lines)
    fields: list[str] = []
    for r in rows:
        fields += [x for x in r if x not in fields]
    with open(args.out / "chain_twoway.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for r in rows:
            wr.writerow({x: fmt(v) for x, v in r.items()})
    derm_check(args.derm, args.ref_derm, args.boot, lines)
    summary(rows)
    n_bad = sum(x.startswith("BAD") for x in lines)
    logger.info("== checks (%d lines, %d BAD)", len(lines), n_bad)
    for x in lines:
        logger.info("  %s", x)
    logger.info("wrote chain_twoway.csv (%d rows); done in %.1f s", len(rows), time.time() - t0)
    if n_bad:
        raise SystemExit(f"{n_bad} checks failed")


def summary(rows: list[dict[str, object]]) -> None:
    """Log the human-readable table."""
    def iv(r: dict[str, object], s: str, sch: str, d: int = 3) -> str:
        return f"[{r[f'{s}_{sch}_lo']:.{d}f},{r[f'{s}_{sch}_hi']:.{d}f}]"

    logger.info("== table: 95%% percentile intervals; I = items (clusters) only, P = examiners only, 2 = two-way "
                "(B=%d)", rows[0]["boot"])
    logger.info("%-26s %7s %7s %-15s %-15s %-15s | %6s %-13s | %8s %8s", "pool", "p", "ratio", "I", "P", "2",
                "c3", "c3 2", "E3", "chain")
    for r in rows:
        logger.info("%-26s %7.4f %7.3f %-15s %-15s %-15s | %6.3f %-13s | %8.5f %8.5f",
                    f"{r['dataset']}/{r['mode']}", r["p"], r["ratio"], iv(r, "ratio", "items"),
                    iv(r, "ratio", "persons"), iv(r, "ratio", "twoway"), r["c3"], iv(r, "c3", "twoway"), r["E3"],
                    r["chain"])
    below = [f"{r['dataset']}/{r['mode']}" for r in rows if float(r["ratio_twoway_lo"]) < 1]
    logger.info("pools whose two-way ratio interval reaches below 1: %s", ", ".join(below) if below else "none")
    for r in rows:
        logger.info("%-26s nan share of draws (ratio) I %.3f P %.3f 2 %.3f", f"{r['dataset']}/{r['mode']}",
                    r["ratio_items_nanfrac"], r["ratio_persons_nanfrac"], r["ratio_twoway_nanfrac"])


if __name__ == "__main__":
    main()
