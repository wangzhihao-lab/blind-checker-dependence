"""How often does a second independent examiner repeat the first examiner's error?

Eckhardt-Lee view of forensic black box data: theta(x) is the chance that a randomly drawn examiner errs on
comparison x. Two independent examiners both err with probability E[theta^2] >= (E[theta])^2. Per dataset and
error mode this script estimates p, E[theta^k] (unbiased, from k(k-1).../(n(n-1)...)), c2 = E[t^2]/E[t],
A2 = E[t^2]/E[t]^2, c3 = E[t^3]/E[t^2], the THERP dependence band of c2, the concentration of errors, Beta and
zero-inflated Beta moment fits, the "second not correct" conditional probability, examiner-pairing diversity by
conservatism tercile, and cluster bootstrap 95% intervals.

Datasets (read only): FBI/Noblis 2011 latent prints, FBI 2022 footwear (first response of repeated
comparisons only), Noblis 2021 bloodstain pattern classification prompts with PromptGT True/False.

Run (from this directory):
uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with openpyxl==3.1.5 \
  python -I r1_dependence.py --fbi <fbi_testresponses.txt> --footwear <FootBB_PublicData_2021-09-29.xlsx> \
  --blood <blood2021/data.xlsx> --out . --boot 1000
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# item id -> (cluster, truth 1 = mated / true prompt, list of (examiner, category))
Items = dict[str, tuple[str, int, list[tuple[str, str]]]]


@dataclass(frozen=True)
class Mode:
    """One error mode: which truth it applies to, which answers are errors, which leave the denominator."""

    dataset: str
    name: str
    denom: str
    truth: int
    err: frozenset[str]
    excl: frozenset[str]
    correct: frozenset[str]


def load_fbi(path: str) -> Items:
    """FBI/Noblis 2011 latent prints; category = Compare_Value (NA means latent judged of no value).

    Cluster = latent number (digits 1-3 of Pair_ID), as in c2_e1.clusters_for.
    """
    items: Items = {}
    seen: set[tuple[str, str]] = set()
    dup = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            pid, ex = r["Pair_ID"], r["Examiner_ID"]
            if (ex, pid) in seen:
                dup += 1
                continue
            seen.add((ex, pid))
            cat = {"Individualization": "ID", "Exclusion": "EXC", "Inconclusive": "INC", "NA": "NV"}[r["Compare_Value"]]
            if pid not in items:
                items[pid] = (pid[1:4], 1 if r["Mating"] == "Mates" else 0, [])
            items[pid][2].append((ex, cat))
    logger.info("fbi: %d responses, %d pairs, %d duplicate (examiner, pair) dropped",
                sum(len(v[2]) for v in items.values()), len(items), dup)
    return items


def load_footwear(path: str) -> Items:
    """FBI 2022 footwear; keep RepeatOrder 0 or first of a repeated pair ('1st'; 1 also accepted).

    QKRset already merges the two presentations of a repeated comparison. Cluster = questioned impression
    ('Q num' in the sample info sheet), as in c2_e1.load_footwear_fixed.
    """
    import openpyxl  # local import: only the xlsx datasets need it

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    info = wb["QKRset sample info (n=269)"].iter_rows(values_only=True)
    jdx = {h: i for i, h in enumerate(next(info))}
    cluster = {r[jdx["QKRset"]]: f"Q{r[jdx['Q num']]}" for r in info if r[jdx["QKRset"]] is not None}
    rows = wb["Responses (n=6610)"].iter_rows(values_only=True)
    idx = {h: i for i, h in enumerate(next(rows))}
    items: Items = {}
    seen: set[tuple[str, str]] = set()
    dup = kept = 0
    for r in rows:
        if r[idx["RepeatOrder (AnonID)"]] not in (0, 1, "1st"):
            continue
        pid, ex = r[idx["QKRset"]], r[idx["AnonID"]]
        if (ex, pid) in seen:
            dup += 1
            continue
        seen.add((ex, pid))
        kept += 1
        if pid not in items:
            items[pid] = (cluster.get(pid, pid), 1 if r[idx["Mating"]] == "Mated" else 0, [])
        items[pid][2].append((ex, r[idx["Conclusion"]]))
    nomap = sum(1 for p in items if p not in cluster)
    logger.info("footwear: %d first responses, %d comparisons, %d clusters, %d unmapped, %d duplicates dropped",
                kept, len(items), len({v[0] for v in items.values()}), nomap, dup)
    return items


def load_blood(path: str) -> Items:
    """Noblis 2021 bloodstain classification prompts with PromptGT True/False; responses D, I, E.

    Item = SamplePnum (sample + prompt, e.g. 107C1); cluster = sample number before 'C'.
    """
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = wb["ClassResponses"].iter_rows(values_only=True)
    idx = {h: i for i, h in enumerate(next(rows))}
    items: Items = {}
    seen: set[tuple[str, str]] = set()
    dup = 0
    for r in rows:
        gt, resp = r[idx["PromptGT"]], r[idx["Response"]]
        if not isinstance(gt, bool) or resp not in ("D", "I", "E"):
            continue
        pid, ex = str(r[idx["SamplePnum"]]), str(r[idx["AnonID"]])
        if (ex, pid) in seen:
            dup += 1
            continue
        seen.add((ex, pid))
        if pid not in items:
            items[pid] = (pid.split("C")[0], int(gt), [])
        items[pid][2].append((ex, resp))
    logger.info("blood: %d responses, %d prompts, %d samples, %d duplicates dropped",
                sum(len(v[2]) for v in items.values()), len(items), len({v[0] for v in items.values()}), dup)
    return items


def modes() -> list[Mode]:
    """All (dataset, error mode, denominator) cells of the design."""
    f = frozenset
    out: list[Mode] = []
    for den, ex in (("PRES", f()), ("COMP", f({"NV"}))):
        out.append(Mode("fbi", "FE", den, 1, f({"EXC"}), ex, f({"ID"})))
        out.append(Mode("fbi", "FI", den, 0, f({"ID"}), ex, f({"EXC"})))
    for den, ex in (("PRES", f()), ("COMP", f({"NotSuitable"}))):
        out.append(Mode("footwear", "FE_strict", den, 1, f({"Excl"}), ex, f({"ID"})))
        out.append(Mode("footwear", "FE_wide", den, 1, f({"Excl", "NonAssn"}), ex, f({"ID"})))
        out.append(Mode("footwear", "FI_strict", den, 0, f({"ID"}), ex, f({"Excl"})))
        out.append(Mode("footwear", "FI_wide", den, 0, f({"ID", "HighAssn"}), ex, f({"Excl"})))
    out.append(Mode("blood", "FalsePrompt_D", "PRES", 0, f({"D"}), f(), f({"E"})))
    out.append(Mode("blood", "TruePrompt_E", "PRES", 1, f({"E"}), f(), f({"D"})))
    return out


CONSERVATIVE = {"fbi": {"INC", "NV"}, "footwear": {"Inc", "LimitedAssn", "NotSuitable"}, "blood": {"I"}}


def conservatism(items: Items, dataset: str) -> tuple[dict[str, tuple[int, int]], dict[tuple[str, str], int], tuple[float, float]]:
    """Per-examiner (conservative count, total) over all items, per-response flag, and tercile cuts."""
    tot: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    flag: dict[tuple[str, str], int] = {}
    for pid, (_, _, lst) in items.items():
        for ex, cat in lst:
            c = int(cat in CONSERVATIVE[dataset])
            tot[ex][0] += c
            tot[ex][1] += 1
            flag[(ex, pid)] = c
    props = np.array([c / n for c, n in tot.values()])
    lo, hi = np.quantile(props, [1 / 3, 2 / 3])
    return {e: (v[0], v[1]) for e, v in tot.items()}, flag, (float(lo), float(hi))


def group_of(ex: str, pid: str, cons: dict[str, tuple[int, int]], flag: dict[tuple[str, str], int],
             cuts: tuple[float, float]) -> int:
    """Leave-this-item-out conservatism group: 0 conservative (top third), 1 middle, 2 aggressive."""
    c, n = cons[ex]
    c -= flag[(ex, pid)]
    n -= 1
    prop = c / n if n > 0 else 0.0
    return 0 if prop > cuts[1] else (2 if prop <= cuts[0] else 1)


def falling(k: np.ndarray, r: int) -> np.ndarray:
    """Falling factorial k(k-1)...(k-r+1) as float."""
    out = np.ones_like(k, dtype=float)
    for j in range(r):
        out *= k - j
    return out


def build(items: Items, m: Mode, cons: dict[str, tuple[int, int]], flag: dict[tuple[str, str], int],
          cuts: tuple[float, float]) -> dict[str, np.ndarray]:
    """Per-item arrays for one mode (items of the mode's truth with n >= 3 after exclusions)."""
    rows: list[list[float]] = []
    clus: list[str] = []
    for pid in sorted(items):
        cl, t, lst = items[pid]
        if t != m.truth:
            continue
        kept = [(ex, c) for ex, c in lst if c not in m.excl]
        n = len(kept)
        if n < 3:
            continue
        k = sum(c in m.err for _, c in kept)
        nc = sum(c not in m.correct for _, c in kept)
        ng = [0, 0, 0]
        kg = [0, 0, 0]
        for ex, c in kept:
            g = group_of(ex, pid, cons, flag, cuts)
            ng[g] += 1
            kg[g] += int(c in m.err)
        rows.append([n, k, nc, *ng, *kg])
        clus.append(cl)
    a = np.array(rows, dtype=float)
    n, k, nc = a[:, 0], a[:, 1], a[:, 2]
    ng, kg = a[:, 3:6], a[:, 6:9]
    same_den = (ng * (ng - 1)).sum(axis=1)
    cross_den = ng[:, 0] * ng[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        d: dict[str, np.ndarray] = {
            "n": n, "k": k, "t1": k / n, "t2": falling(k, 2) / falling(n, 2), "t3": falling(k, 3) / falling(n, 3),
            "t4": np.where(n >= 4, falling(k, 4) / np.where(n >= 4, falling(n, 4), 1), 0.0), "ge4": (n >= 4) * 1.0,
            "tnc": k * (nc - 1) / falling(n, 2), "pk_nc": k * (nc - 1), "pk_n": k * (n - 1), "pk_k": k * (k - 1),
            "s_val": np.where(same_den > 0, (kg * (kg - 1)).sum(axis=1) / np.where(same_den > 0, same_den, 1), 0.0),
            "s_def": (same_den > 0) * 1.0,
            "x_val": np.where(cross_den > 0, kg[:, 0] * kg[:, 2] / np.where(cross_den > 0, cross_den, 1), 0.0),
            "x_def": (cross_den > 0) * 1.0,
        }
    for g, tag in ((0, "cc"), (1, "mm"), (2, "aa")):
        den = ng[:, g] * (ng[:, g] - 1)
        d[f"{tag}_def"] = (den > 0) * 1.0
        d[f"{tag}_val"] = np.where(den > 0, kg[:, g] * (kg[:, g] - 1) / np.where(den > 0, den, 1), 0.0)
        d[f"ng{g}"], d[f"kg{g}"] = ng[:, g], kg[:, g]
    _, d["cl"] = np.unique(np.array(clus), return_inverse=True)
    return d


def stats(d: dict[str, np.ndarray], w: np.ndarray) -> dict[str, np.ndarray]:
    """Weighted statistics; w has shape (I,) or (B, I) (bootstrap multiplicities)."""
    sw = w.sum(axis=-1)

    def mean(x: str, mask: str | None = None) -> np.ndarray:
        if mask is None:
            return (w @ d[x]) / sw
        return (w @ (d[x] * d[mask])) / (w @ d[mask])

    with np.errstate(divide="ignore", invalid="ignore"):
        e1, e2, e3 = mean("t1"), mean("t2"), mean("t3")
        c2 = e2 / e1
        p = (w @ d["k"]) / (w @ d["n"])
        return {"p": p, "E1": e1, "E2": e2, "E3": e3, "E4": mean("t4", "ge4"), "c2": c2, "A2": e2 / e1**2,
                "c3": e3 / e2, "w": (c2 - e1) / (1 - e1), "w_p": (c2 - p) / (1 - p),
                "c_notcorrect": mean("tnc") / e1,
                "pool_notcorrect": (w @ d["pk_nc"]) / (w @ d["pk_n"]), "pool_same": (w @ d["pk_k"]) / (w @ d["pk_n"]),
                "P_same_group": mean("s_val", "s_def"), "P_cons_aggr": mean("x_val", "x_def"),
                "P_cc": mean("cc_val", "cc_def"), "P_mm": mean("mm_val", "mm_def"), "P_aa": mean("aa_val", "aa_def")}


def beta_moments(a: float, s: float, r: int) -> float:
    """r-th raw moment of Beta(a, s - a)."""
    return math.prod((a + j) / (s + j) for j in range(r))


def fits(d: dict[str, np.ndarray], st: dict[str, float]) -> dict[str, float]:
    """Concentration, Beta and zero-inflated Beta moment fits and their higher-moment predictions."""
    nan = float("nan")
    k = d["k"]
    e1, e2, e3, e4 = st["E1"], st["E2"], st["E3"], st["E4"]
    top = int(math.ceil(0.1 * len(k)))
    out = {"frac_items_err": float(np.mean(k > 0)),
           "top10_share": float(np.sort(k)[::-1][:top].sum() / k.sum()) if k.sum() > 0 else nan}
    out.update({x: nan for x in ("beta_a", "beta_b", "beta_pred_E3", "beta_ratio_E3", "beta_pred_E4",
                                 "beta_ratio_E4", "zib3_pi0", "zib3_a", "zib3_b", "zib3_pred_E4", "zib3_ratio_E4",
                                 "zibz_pi0", "zibz_a", "zibz_b", "zibz_pred_E3", "zibz_ratio_E3", "zibz_pred_E4",
                                 "zibz_ratio_E4")})
    var = e2 - e1**2
    if 0 < e1 < 1 and var > 0 and e1 * (1 - e1) / var - 1 > 0:
        s = e1 * (1 - e1) / var - 1
        a = e1 * s
        out.update(beta_a=a, beta_b=s - a, beta_pred_E3=beta_moments(a, s, 3), beta_pred_E4=beta_moments(a, s, 4))
        out["beta_ratio_E3"] = out["beta_pred_E3"] / e3 if e3 > 0 else nan
        out["beta_ratio_E4"] = out["beta_pred_E4"] / e4 if e4 > 0 else nan
    if e1 > 0 and e2 > 0 and e3 > 0:  # zero-inflated Beta from the first three moments
        u, v = e2 / e1, e3 / e2
        if v > u:
            s = (1 - 2 * v + u) / (v - u)
            a = u * (s + 1) - 1
            if a > 0 and s > a:
                pi0 = 1 - e1 * s / a
                if 0 <= pi0 < 1:
                    out.update(zib3_pi0=pi0, zib3_a=a, zib3_b=s - a, zib3_pred_E4=e3 * (a + 3) / (s + 3))
                    out["zib3_ratio_E4"] = out["zib3_pred_E4"] / e4 if e4 > 0 else nan
    pi0 = 1 - out["frac_items_err"]  # zero share = share of items with no observed error (upper bound)
    if pi0 < 1:
        m1, m2 = e1 / (1 - pi0), e2 / (1 - pi0)
        var = m2 - m1**2
        if 0 < m1 < 1 and var > 0 and m1 * (1 - m1) / var - 1 > 0:
            s = m1 * (1 - m1) / var - 1
            a = m1 * s
            out.update(zibz_pi0=pi0, zibz_a=a, zibz_b=s - a, zibz_pred_E3=(1 - pi0) * beta_moments(a, s, 3),
                       zibz_pred_E4=(1 - pi0) * beta_moments(a, s, 4))
            out["zibz_ratio_E3"] = out["zibz_pred_E3"] / e3 if e3 > 0 else nan
            out["zibz_ratio_E4"] = out["zibz_pred_E4"] / e4 if e4 > 0 else nan
    return out


def therp(c2: float, base: float) -> tuple[str, dict[str, float]]:
    """THERP conditional probabilities for base error rate and the band c2 falls in."""
    lv = {"ZD": base, "LD": (1 + 19 * base) / 20, "MD": (1 + 6 * base) / 7, "HD": (1 + base) / 2, "CD": 1.0}
    names = list(lv)
    if not np.isfinite(c2):
        return "nan", lv
    if c2 < lv["ZD"]:
        return "<ZD", lv
    for lo, hi in zip(names, names[1:]):
        if c2 < lv[hi]:
            return f"{lo}-{hi}", lv
    return "CD", lv


CI_KEYS = ("p", "E1", "c2", "A2", "c3", "w", "c_notcorrect", "P_same_group", "P_cons_aggr")


def main() -> None:
    """Compute every cell of the design and write results_r1.csv and run.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fbi", required=True)
    ap.add_argument("--footwear", required=True)
    ap.add_argument("--blood", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    out = Path(args.out)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "run.log", mode="w"), logging.StreamHandler()])
    t0 = time.time()
    data = {"fbi": load_fbi(args.fbi), "footwear": load_footwear(args.footwear), "blood": load_blood(args.blood)}
    groups = {ds: conservatism(it, ds) for ds, it in data.items()}
    for ds, (cons, _, cuts) in groups.items():
        logger.info("%s: %d examiners, conservatism tercile cuts %.3f / %.3f", ds, len(cons), *cuts)
    rows: list[dict[str, object]] = []
    for m in modes():
        cons, flag, cuts = groups[m.dataset]
        d = build(data[m.dataset], m, cons, flag, cuts)
        n_items = len(d["n"])
        st = {k: float(v) for k, v in stats(d, np.ones(n_items)).items()}
        band, lv = therp(st["c2"], st["E1"])
        seed = zlib.crc32(f"r1|{m.dataset}|{m.name}|{m.denom}|2026-11-10".encode()) % 2**32
        rng = np.random.default_rng(seed)
        n_cl = int(d["cl"].max()) + 1
        counts = rng.multinomial(n_cl, np.full(n_cl, 1 / n_cl), size=args.boot).astype(float)
        bs = stats(d, counts[:, d["cl"]])
        row: dict[str, object] = {"dataset": m.dataset, "mode": m.name, "denom": m.denom,
                                  "error_answers": "+".join(sorted(m.err)), "excluded": "+".join(sorted(m.excl)),
                                  "n_items": n_items, "n_clusters": n_cl, "n_resp": int(d["n"].sum()),
                                  "n_err": int(d["k"].sum()), "n_items_ge4": int(d["ge4"].sum()), **st,
                                  "therp_ZD": lv["ZD"], "therp_LD": lv["LD"], "therp_MD": lv["MD"],
                                  "therp_HD": lv["HD"], "therp_band": band, **fits(d, st),
                                  "cut_lo": cuts[0], "cut_hi": cuts[1],
                                  "items_same_def": int(d["s_def"].sum()), "items_cross_def": int(d["x_def"].sum()),
                                  "ratio_same_E2": st["P_same_group"] / st["E2"] if st["E2"] > 0 else float("nan"),
                                  "ratio_cross_E2": st["P_cons_aggr"] / st["E2"] if st["E2"] > 0 else float("nan")}
        for key in CI_KEYS:
            lo, hi = np.nanpercentile(bs[key], [2.5, 97.5]) if np.isfinite(bs[key]).any() else (np.nan, np.nan)
            row[f"{key}_lo"], row[f"{key}_hi"] = float(lo), float(hi)
            row[f"{key}_nan_reps"] = int((~np.isfinite(bs[key])).sum())
        row["boot"], row["seed"] = args.boot, seed
        grp_p = [d[f"kg{g}"].sum() / d[f"ng{g}"].sum() if d[f"ng{g}"].sum() else float("nan") for g in range(3)]
        logger.info("%s %s %s: items %d resp %d err %d p %.4f E1 %.4f c2 %.4f A2 %.2f band %s | group p "
                    "cons/mid/aggr %.4f/%.4f/%.4f", m.dataset, m.name, m.denom, n_items, row["n_resp"], row["n_err"],
                    st["p"], st["E1"], st["c2"], st["A2"], band, *grp_p)
        rows.append(row)
    with open(out / "results_r1.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    logger.info("wrote %s (%d rows) in %.1f s", out / "results_r1.csv", len(rows), time.time() - t0)


if __name__ == "__main__":
    main()
