"""Two-way (item x examiner) bootstrap intervals for the two review policies of r1_policy.py.

Cells and their correct-conclusion sets C are those of r1_policy.cells() (imported, one output row per cell x C
scope, 14 rows). Policy A: a miss means the second answer is in the error set E. Policy B: a miss means the second
answer is not in C. For each cell three item x examiner 0/1 matrices are built with r1_twoway.build_matrix
(imported): X (answered, answer inside the denominator), Y (answer in E) and M (answer not in C; built by calling
build_matrix with E replaced by the kept categories outside C, so rows and columns are in the same order; X is
checked to be identical). With examiner weights v and n = sum v X, k = sum v Y, m = sum v M, ordered pairs of
distinct examiners (an examiner drawn twice is not paired with its own copy, as in r1_twoway.side):
  t1A = k/n, t2A = (k^2 - sum v^2 Y)/(n^2 - sum v^2 X)        -> p_A, c_A = mean t2A / p_A, rho_A
  t1B = m/n, t2B = (k m - sum v^2 Y M)/(n^2 - sum v^2 X)       -> p_B, c_B = mean t2B / p_A, rho_B = (c_B-p_B)/(1-p_B)
items averaged with weights w_i over items whose pair denominator is positive in the draw. Policy-A values come
from r1_twoway.side itself (so they are bit-identical to twoway_r1.csv); policy B uses the same mask. With v = 1
these reduce to r1_policy.stats (k(m-1)/(n(n-1)) etc.); checked against r1_policy.stats and policy_r1.csv.

Intervals: 95% percentile over finite draws, B = --boot, three schemes from r1_twoway.boot_weights: items
(whole-cluster multinomial weights), persons (multinomial over examiners), twoway (both, independent). Seeds:
r1_twoway.seed_of("r1_twoway", dataset, mode, denom, scheme), the strings and draw order of r1_twoway.py, so the
policy-A rho intervals reproduce twoway_r1.csv for the cells it has; footwear COMP cells are not in twoway_r1.csv
and use the same rule. The two C scopes of a footwear cell share one set of draws.

Checks (log): [1] points against r1_policy.stats (abs 1e-12) and policy_r1.csv (6 significant digits);
[2] policy-A rho, c2, p intervals of all three schemes against twoway_r1.csv (10 digits, same draws);
[3] items-only intervals redrawn with r1_policy's own seed crc32("r1_policy|<dataset>|<mode>|<denom>") against the
intervals stored in policy_r1.csv (6 digits, same draws), plus the difference between the r1_twoway-seed items-only
interval and the stored one (resampling error). No examiner-level numbers are written.

Run (from spike/):
/bin/bash -c \
  'uv run --no-project \
  --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with openpyxl==3.1.5 --with scipy==1.18.1 \
  python -I r1_policy_twoway.py \
  --fbi ../data/external/latent2011/fbi_testresponses.txt \
  --footwear ../data/external/footwear2022/FootBB_PublicData_2021-09-29.xlsx \
  --blood ../data/external/blood2021/data.xlsx \
  --latent2025 ../data/external/latent2025/1-s2.0-S0379073825000957-mmc2.xlsx \
  --ref-policy policy_r1.csv --ref-twoway twoway_r1.csv --out . --boot 2000'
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
import r1_policy as rp
import r1_twoway as rt

logger = logging.getLogger(__name__)
SCHEMES = ("items", "persons", "twoway")
STATS = ("p_A", "c_A", "rho_A", "p_B", "c_B", "rho_B")
OUT_KEYS = {"p_A": "pA", "c_A": "cA", "rho_A": "rhoA", "p_B": "pB", "c_B": "cB", "rho_B": "rhoB"}
IV_STATS = ("rho_A", "rho_B", "c_B", "p_B")


def policy_stats(X: np.ndarray, Y: np.ndarray, M: np.ndarray, W: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
    """Item-side policy A and B statistics for item weights W (B, I) and examiner weights V (B, J).

    Args:
        X: (I, J) answered within the denominator; Y: (I, J) answer in E; M: (I, J) answer not in C.
        W: item weights; V: examiner weights.
    Returns:
        p_A, c_A, rho_A (from r1_twoway.side), p_B, c_B, rho_B, each of shape (B,).
    """
    pA, cA, rhoA = rt.side(X, Y, V, W, np.ones(X.shape[0], dtype=bool))
    V2 = V * V
    n, k, m = V @ X.T, V @ Y.T, V @ M.T
    n2, ym2 = V2 @ X.T, V2 @ (Y * M).T
    den = n * n - n2
    ok = den > 0.5  # the mask of r1_twoway.side (all items eligible on the item side)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(ok, m / np.where(ok, n, 1.0), 0.0)
        t2 = np.where(ok, (k * m - ym2) / np.where(ok, den, 1.0), 0.0)
        wm = W * ok
        sw = wm.sum(axis=1)
        pB = (wm * t1).sum(axis=1) / sw
        cB = (wm * t2).sum(axis=1) / sw / pA
        rhoB = (cB - pB) / (1 - pB)
    return {"p_A": pA, "c_A": cA, "rho_A": rhoA, "p_B": pB, "c_B": cB, "rho_B": rhoB}


def matrices(items: rd.Items, c: rp.Cell, cats_kept: list[str], cset: frozenset[str]) -> tuple[rt.Mat, np.ndarray]:
    """r1_twoway matrices X, Y of the cell and the matching 'answer not in C' matrix M.

    Raises:
        ValueError: if the two builds disagree on the answered matrix or M does not contain Y.
    """
    base = rt.Cell(c.dataset, c.mode, c.denom, c.truth, c.err, c.excl)
    m = rt.build_matrix(items, base)
    notc = frozenset(g for g in cats_kept if g not in cset)
    mm = rt.build_matrix(items, rt.Cell(c.dataset, c.mode, c.denom, c.truth, notc, c.excl))
    if mm.X.shape != m.X.shape or not np.array_equal(mm.X, m.X) or not np.array_equal(mm.cl, m.cl):
        raise ValueError(f"{c.dataset}/{c.mode}/{c.denom}: matrix builds disagree")
    if np.any(m.Y > mm.Y):
        raise ValueError(f"{c.dataset}/{c.mode}/{c.denom}: an error answer lies inside C")
    return m, mm.Y


def run_scheme(m: rt.Mat, M: np.ndarray, sch: str, boot: int, seed: int) -> dict[str, tuple[float, float, float]]:
    """Percentile interval and non-finite share per statistic for one scheme and seed."""
    bs = policy_stats(m.X, m.Y, M, *rt.boot_weights(m, sch, boot, np.random.default_rng(seed)))
    out = {}
    for s in STATS:
        lo, hi, _, nanf = rt.summarise(bs[s])
        out[s] = (lo, hi, nanf)
    return out


def read_csv(path: Path) -> list[dict[str, str]]:
    """All rows of a CSV file."""
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def fmt(v: object) -> object:
    """CSV formatting: floats with 10 significant digits."""
    return f"{v:.10g}" if isinstance(v, float) else v


def main() -> None:
    """All policy cells: write policy_twoway.csv and policy_twoway.log; run the three checks."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--fbi", "--footwear", "--blood", "--latent2025", "--ref-policy", "--ref-twoway", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "policy_twoway.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    t0 = time.time()
    logger.info("r1_policy_twoway.py; python %s; numpy %s; boot %d; threads %s; %s", sys.version.split()[0],
                np.__version__, args.boot, os.environ.get("OPENBLAS_NUM_THREADS"), time.strftime("%Y-%m-%d %H:%M:%S"))
    data = {"fbi": rd.load_fbi(str(args.fbi)), "footwear": rd.load_footwear(str(args.footwear)),
            "blood": rd.load_blood(str(args.blood)), "latent2025": rp.load_2025(args.latent2025)}
    pol = {(r["dataset"], r["mode"], r["denom"], r["C_scope"]): r for r in read_csv(args.ref_policy)}
    tw = {(r["dataset"], r["mode"], r["denom"]): r for r in read_csv(args.ref_twoway)}
    lines: list[str] = []
    rows: list[dict[str, object]] = []
    for c in rp.cells():
        cats_kept = [g for g in rp.CATEGORIES[c.dataset] if g not in c.excl]
        d = rp.build(data[c.dataset], c, cats_kept)
        old = {x: float(v) for x, v in rp.stats(d, c, cats_kept, np.ones(len(d["n"]))).items()}
        seeds = {sch: rt.seed_of("r1_twoway", c.dataset, c.mode, c.denom, sch) for sch in SCHEMES}
        pseed = zlib.crc32(f"r1_policy|{c.dataset}|{c.mode}|{c.denom}".encode()) % 2**32
        for ctag, cset in c.c_sets:
            ts = time.time()
            m, M = matrices(data[c.dataset], c, cats_kept, cset)
            I, J = m.X.shape
            pt = {s: float(v[0]) for s, v in policy_stats(m.X, m.Y, M, np.ones((1, I)), np.ones((1, J))).items()}
            row: dict[str, object] = {
                "dataset": c.dataset, "mode": c.mode, "denom": c.denom, "correct_set": ctag,
                "C": "+".join(sorted(cset)), "E": "+".join(sorted(c.err)), "excluded": "+".join(sorted(c.excl)),
                "n_items": I, "n_clusters": m.n_clusters, "n_persons": J, "n_resp": int(m.X.sum()),
                "n_err": int(m.Y.sum()), "n_notC": int(M.sum())}
            row.update({OUT_KEYS[s]: pt[s] for s in STATS})
            ivs = {sch: run_scheme(m, M, sch, args.boot, seeds[sch]) for sch in SCHEMES}
            for s in IV_STATS:
                for sch in SCHEMES:
                    lo, hi, nanf = ivs[sch][s]
                    row[f"{OUT_KEYS[s]}_{sch}_lo"], row[f"{OUT_KEYS[s]}_{sch}_hi"] = lo, hi
                    if nanf:
                        row[f"{OUT_KEYS[s]}_{sch}_nanfrac"] = nanf
            for sch in SCHEMES:
                row[f"seed_{sch}"] = seeds[sch]
            row["boot"] = args.boot
            rows.append(row)
            tag = f"{c.dataset}/{c.mode}/{c.denom}/{ctag}"
            logger.info("== %s: E=%s C=%s items %d clusters %d examiners %d resp %d err %d notC %d; seeds "
                        "items/persons/twoway %d/%d/%d (crc32 of 'r1_twoway|%s|%s|%s|<scheme>'); %.1f s", tag,
                        row["E"], row["C"], I, m.n_clusters, J, row["n_resp"], row["n_err"], row["n_notC"],
                        *(seeds[s] for s in SCHEMES), c.dataset, c.mode, c.denom, time.time() - ts)
            check_points(tag, ctag, pt, old, pol[(c.dataset, c.mode, c.denom, ctag)], lines)
            check_twoway(tag, m, M, ivs, tw.get((c.dataset, c.mode, c.denom)), args.boot, lines)
            rep = run_scheme(m, M, "items", args.boot, pseed)
            check_policy_iv(tag, rep, ivs["items"], pol[(c.dataset, c.mode, c.denom, ctag)], pseed, args.boot, lines)
    fields: list[str] = []
    for r in rows:
        fields += [x for x in r if x not in fields]
    with open(args.out / "policy_twoway.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for r in rows:
            wr.writerow({x: fmt(v) for x, v in r.items()})
    summary(rows)
    n_bad = sum(x.startswith("BAD") for x in lines)
    logger.info("== checks (%d lines, %d BAD)", len(lines), n_bad)
    for x in lines:
        logger.info("  %s", x)
    logger.info("wrote policy_twoway.csv (%d rows); done in %.1f s", len(rows), time.time() - t0)
    if n_bad:
        raise SystemExit(f"{n_bad} checks failed")


def check_points(tag: str, ctag: str, pt: dict[str, float], old: dict[str, float], pol: dict[str, str],
                 lines: list[str]) -> None:
    """[1] Points against r1_policy.stats (abs 1e-12) and policy_r1.csv (6 significant digits)."""
    for s in STATS:
        key = s if s.endswith("_A") else f"{ctag}:{s}"
        d = abs(pt[s] - old[key])
        lines.append(f"{'OK ' if d <= 1e-12 else 'BAD'} [1] {tag} {s} vs r1_policy.stats: mine {pt[s]:.12g} "
                     f"ref {old[key]:.12g} |d| {d:.1e}")
        same = f"{pt[s]:.6g}" == pol[s]
        lines.append(f"{'OK ' if same else 'BAD'} [1] {tag} {s} vs policy_r1.csv: mine %.6g {pt[s]:.6g} "
                     f"stored {pol[s]}")


def check_twoway(tag: str, m: rt.Mat, M: np.ndarray, ivs: dict[str, dict[str, tuple[float, float, float]]],
                 ref: dict[str, str] | None, boot: int, lines: list[str]) -> None:
    """[2] Policy-A p, c2, rho intervals of all schemes against twoway_r1.csv (10 digits, same draws)."""
    if ref is None:
        lines.append(f"INFO [2] {tag}: cell not in twoway_r1.csv; no reference for the policy-A intervals")
        return
    if int(ref["boot"]) != boot:
        lines.append(f"INFO [2] {tag}: twoway_r1.csv has boot {ref['boot']}, this run {boot}; equality not expected")
    for mine_s, ref_s in (("p_A", "p"), ("c_A", "c2"), ("rho_A", "rho")):
        for sch in SCHEMES:
            for e, idx in (("lo", 0), ("hi", 1)):
                key = f"{ref_s}_{sch}_{e}"
                mine = f"{ivs[sch][mine_s][idx]:.10g}"
                ok = mine == ref[key]
                flag = "OK " if ok else ("BAD" if int(ref["boot"]) == boot else "INFO")
                lines.append(f"{flag} [2] {tag} {mine_s} {sch} {e}: mine {mine} twoway_r1 {ref[key]} "
                             f"|d| {abs(ivs[sch][mine_s][idx] - float(ref[key])):.1e}")


def check_policy_iv(tag: str, rep: dict[str, tuple[float, float, float]],
                    own: dict[str, tuple[float, float, float]], pol: dict[str, str], pseed: int, boot: int,
                    lines: list[str]) -> None:
    """[3] Items-only intervals: r1_policy seed reproduces policy_r1.csv; r1_twoway seed differs by resampling."""
    exact = int(pol["boot"]) == boot and int(pol["seed"]) == pseed
    for s in STATS:
        rlo, rhi = f"{rep[s][0]:.6g}", f"{rep[s][1]:.6g}"
        ok = rlo == pol[f"{s}_lo"] and rhi == pol[f"{s}_hi"]
        flag = "OK " if ok else ("BAD" if exact else "INFO")
        lines.append(f"{flag} [3] {tag} {s} items-only with r1_policy seed {pseed}: [{rlo}, {rhi}] vs stored "
                     f"[{pol[f'{s}_lo']}, {pol[f'{s}_hi']}]")
        dlo, dhi = own[s][0] - float(pol[f"{s}_lo"]), own[s][1] - float(pol[f"{s}_hi"])
        flag = "OK " if max(abs(dlo), abs(dhi)) <= 0.02 else "WARN"
        lines.append(f"{flag} [3] {tag} {s} items-only with r1_twoway seed: [{own[s][0]:.6g}, {own[s][1]:.6g}] "
                     f"vs stored, ends differ {dlo:+.4f} / {dhi:+.4f}")


def summary(rows: list[dict[str, object]]) -> None:
    """Log the human-readable table."""
    def iv(r: dict[str, object], s: str, sch: str) -> str:
        return f"[{r[f'{s}_{sch}_lo']:.3f},{r[f'{s}_{sch}_hi']:.3f}]"

    logger.info("== table: 95%% percentile intervals; I = items (clusters) only, P = examiners only, 2 = two-way "
                "(B=%d)", rows[0]["boot"])
    logger.info("%-36s %6s %6s %-15s | %6s %6s %6s %-15s %-15s %-15s", "cell", "pA", "rhoA", "rhoA 2", "pB", "cB",
                "rhoB", "rhoB I", "rhoB P", "rhoB 2")
    for r in rows:
        logger.info("%-36s %6.4f %6.3f %-15s | %6.4f %6.3f %6.3f %-15s %-15s %-15s",
                    f"{r['dataset']}/{r['mode']}/{r['denom']}/{str(r['correct_set'])[2:]}", r["pA"], r["rhoA"],
                    iv(r, "rhoA", "twoway"), r["pB"], r["cB"], r["rhoB"], iv(r, "rhoB", "items"),
                    iv(r, "rhoB", "persons"), iv(r, "rhoB", "twoway"))
    nan_cols = sorted({k for r in rows for k in r if k.endswith("_nanfrac")})
    logger.info("non-finite draws: %s", ", ".join(nan_cols) if nan_cols else "none")


if __name__ == "__main__":
    main()
