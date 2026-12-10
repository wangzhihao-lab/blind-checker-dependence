"""Response structure of the four forensic black box datasets, and whether rho moves when sparse
examiners or sparsely answered items are dropped.

Step 1 (one row per dataset, on the responses the cells are built from): examiners, items, responses; answers per
examiner and examiners per item (min, median, max); a scan of the raw file for "assigned but not answered" records
(blank / missing answer fields); per cell, Spearman correlations of (dataset-level answers per examiner, the
examiner's error rate in the cell) and (dataset-level examiners per item, the item's error rate k/n in the cell).
Step 2 (every cell of twoway_r1.csv): item-weighted moments as in r1_twoway.py, p = mean(k/n),
E2 = mean[k(k-1)/(n(n-1))], c2 = E2/p, rho = (c2 - p)/(1 - p), on three subsets:
  all              - all responses (must equal twoway_r1.csv);
  persons_complete - examiners with answers >= 0.9 x the dataset median of answers per examiner;
  items_full       - items with examiners >= the dataset median of examiners per item;
  items_full_truth - items with examiners >= the median among the dataset's items of the same truth (added because
                     some designs give mated and nonmated items very different examiner counts, so the pooled
                     median can remove a whole truth; then items_full is reported as empty).
The cell's own rules (truth, excluded categories, n_i >= 3, drop-top variant) are applied after the subset.
Interval: 95% percentile, whole-cluster item bootstrap only (r1_twoway.boot_weights 'items'), B = --boot,
seed zlib.crc32("r1_missing|<dataset>|<mode>|<denom>|<subset>") % 2**32. Loaders, cells, matrix building and
estimators are imported from r1_twoway.py / r1_dependence.py / r1_policy.py by file path (left untouched).
No examiner ids are written anywhere; only counts and distributions.

Run (from this directory):
/bin/bash -c 'OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-project --python cpython-3.12-macos-aarch64-none \
  --with numpy==2.5.4 --with scipy==1.18.1 --with openpyxl==3.1.5 python -I r1_missing.py \
  --code-dir . --fbi ../data/external/latent2011/fbi_testresponses.txt \
  --footwear ../data/external/footwear2022/FootBB_PublicData_2021-09-29.xlsx \
  --blood ../data/external/blood2021/data.xlsx \
  --latent2025 ../data/external/latent2025/1-s2.0-S0379073825000957-mmc2.xlsx \
  --ref-twoway twoway_r1.csv --out . --boot 1000'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ next to the imported scripts

import argparse
import csv
import importlib.util
import logging
import os
import time
from collections import Counter
from pathlib import Path
from types import ModuleType

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # single thread

import numpy as np
from openpyxl import load_workbook
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)
DATASETS = ("fbi", "latent2025", "footwear", "blood")
SUBSETS = ("all", "persons_complete", "items_full", "items_full_truth")
STATS = ("p", "c2", "rho")
FIELDS = ("block", "dataset", "cell", "subset", "stat", "est", "lo", "hi", "n_persons", "n_items", "n_resp", "note")
Row = dict[str, object]


def load_module(name: str, path: Path) -> ModuleType:
    """Import a module from its file path (registered in sys.modules so dataclasses resolve).

    Args:
        name: module name to register.
        path: path of the .py file.
    Returns:
        The executed module.
    Raises:
        ImportError: if the file cannot be loaded.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def scan_raw(dataset: str, path: Path) -> tuple[int, int, str]:
    """Count raw records in scope and records with a missing answer.

    Args:
        dataset: dataset key.
        path: raw data file (read only).
    Returns:
        (records in scope, records without an answer, how they were identified).
    Raises:
        ValueError: on an unknown dataset.
    """
    if dataset == "fbi":
        n = blank = nv_bad = 0
        with open(path, encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                n += 1
                cv = (r.get("Compare_Value") or "").strip()
                blank += cv not in ("Individualization", "Exclusion", "Inconclusive", "NA")
                nv_bad += cv == "NA" and r.get("Latent_Value") != "NV"
        return n, blank, (f"Compare_Value empty or outside {{Individualization,Exclusion,Inconclusive,NA}}; 'NA' is "
                          f"the no-value decision (Latent_Value NV; {nv_bad} NA rows without NV), counted as answered")
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        if dataset == "footwear":
            rows = wb["Responses (n=6610)"].iter_rows(values_only=True)
            ix = {h: i for i, h in enumerate(next(rows))}
            rs = [r for r in rows if r[ix["RepeatOrder (AnonID)"]] in (0, 1, "1st")]
            blank = sum(r[ix["Conclusion"]] in (None, "") for r in rs)
            how = ("Conclusion empty, rows with RepeatOrder 0/1st; NotSuitable (no value) counted as answered; "
                   "sheet has no assignment list")
        elif dataset == "blood":
            rows = wb["ClassResponses"].iter_rows(values_only=True)
            ix = {h: i for i, h in enumerate(next(rows))}
            rs = [r for r in rows if isinstance(r[ix["PromptGT"]], bool)]
            blank = sum(r[ix["Response"]] not in ("D", "I", "E") for r in rs)
            how = ("Response empty or outside {D,I,E}, rows with PromptGT True/False (NotCertain prompts are out of "
                   "scope by design); sheet has no assignment list")
        elif dataset == "latent2025":
            rows = wb["ComparisonResponses"].iter_rows(values_only=True)
            ix = {h: i for i, h in enumerate(next(rows))}
            rs = list(rows)
            blank = sum(r[ix["LPIP-04_CONC"]] is None and r[ix["LPIP-01_LATVAL"]] != "C_NOVAL"
                        and r[ix["LPIP-03_EXEMVAL"]] != "C_NOVAL" for r in rs)
            how = ("LPIP-04_CONC empty and neither LPIP-01_LATVAL nor LPIP-03_EXEMVAL = C_NOVAL (no-value answers "
                   "counted as answered); sheet has no assignment list")
        else:
            raise ValueError(dataset)
    finally:
        wb.close()
    return len(rs), blank, how


def subset_items(items: dict, keep_persons: set[str] | None, keep_items: set[str] | None) -> dict:
    """Items restricted to the kept examiners and kept items (None keeps all)."""
    out = {}
    for pid, (cl, t, lst) in items.items():
        if keep_items is not None and pid not in keep_items:
            continue
        kept = [(ex, cat) for ex, cat in lst if keep_persons is None or ex in keep_persons]
        if kept:
            out[pid] = (cl, t, kept)
    return out


def five(x: list[int]) -> tuple[int, float, int]:
    """Min, median, max."""
    return int(min(x)), float(np.median(x)), int(max(x))


def spearman_rows(rt: ModuleType, items: dict, c: object, per_person: Counter, per_item: dict[str, int],
                  n_check: int) -> list[Row]:
    """Spearman of (dataset-level answers, error rate in the cell) for examiners and for items.

    Args:
        rt: the r1_twoway module.
        items: the dataset's Items.
        c: an r1_twoway.Cell (not a drop-top variant).
        per_person: dataset-level answers per examiner.
        per_item: dataset-level examiners per item.
        n_check: responses of the cell matrix, to confirm the same selection as r1_twoway.build_matrix.
    Returns:
        Two CSV rows.
    Raises:
        ValueError: if the selection differs from build_matrix.
    """
    pn: Counter[str] = Counter()
    pk: Counter[str] = Counter()
    xi, yi = [], []
    for pid in sorted(items):
        _, t, lst = items[pid]
        if t != c.truth:
            continue
        k = [(ex, cat) for ex, cat in lst if cat not in c.excl]
        if len(k) < 3:
            continue
        e = sum(cat in c.err for _, cat in k)
        xi.append(per_item[pid])
        yi.append(e / len(k))
        for ex, cat in k:
            pn[ex] += 1
            pk[ex] += cat in c.err
    if sum(pn.values()) != n_check:
        raise ValueError(f"{c.dataset}/{c.mode}: selection differs from build_matrix")
    exs = sorted(pn)
    xp, yp = [per_person[e] for e in exs], [pk[e] / pn[e] for e in exs]
    out = []
    for stat, x, y, np_, ni in (("spearman_person", xp, yp, len(exs), len(xi)),
                                ("spearman_item", xi, yi, len(exs), len(xi))):
        res = spearmanr(x, y)
        r, pv = float(res.statistic), float(res.pvalue)
        unit = "examiners" if stat == "spearman_person" else "items"
        out.append({"block": "spearman", "dataset": c.dataset, "cell": f"{rt.mode_name(c)}/{c.denom}",
                    "subset": "all", "stat": stat, "est": r, "lo": "", "hi": "", "n_persons": np_, "n_items": ni,
                    "n_resp": n_check, "note": f"p-value {pv:.3g}; n = {len(x)} {unit}; x = dataset-level count, "
                                               f"y = error rate in the cell"})
    return out


def fmt(v: object) -> object:
    """CSV formatting: floats with 10 significant digits."""
    return f"{v:.10g}" if isinstance(v, float) else v


def main() -> None:
    """Build the structure table and the three-subset estimates; write missing_r1.csv and missing.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--code-dir", "--fbi", "--footwear", "--blood", "--latent2025", "--ref-twoway", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "missing.log", mode="w"), logging.StreamHandler()])
    t0 = time.time()
    code = args.code_dir.resolve()
    rt = load_module("r1_twoway", code / "r1_twoway.py")  # imports r1_dependence, r1_oos2025, r1_policy itself
    rd, rp = sys.modules["r1_dependence"], sys.modules["r1_policy"]
    logger.info("r1_missing.py; python %s; numpy %s; boot %d; threads %s; %s", sys.version.split()[0],
                np.__version__, args.boot, os.environ.get("OPENBLAS_NUM_THREADS"), time.strftime("%Y-%m-%d %H:%M:%S"))
    paths = {"fbi": args.fbi, "footwear": args.footwear, "blood": args.blood, "latent2025": args.latent2025}
    data = {"fbi": rd.load_fbi(str(args.fbi)), "footwear": rd.load_footwear(str(args.footwear)),
            "blood": rd.load_blood(str(args.blood)), "latent2025": rp.load_2025(args.latent2025)}
    rows: list[Row] = []
    struct: dict[str, dict[str, object]] = {}
    keep: dict[str, dict[str, set[str] | None]] = {}
    for ds in DATASETS:
        items = data[ds]
        per_person: Counter[str] = Counter(ex for _, _, lst in items.values() for ex, _ in lst)
        per_item = {pid: len(lst) for pid, (_, _, lst) in items.items()}
        pp, pi = list(per_person.values()), list(per_item.values())
        thr_p, thr_i = 0.9 * float(np.median(pp)), float(np.median(pi))
        kp = {e for e, n in per_person.items() if n >= thr_p}
        ki = {p for p, n in per_item.items() if n >= thr_i}
        truth = {pid: t for pid, (_, t, _) in items.items()}
        thr_t = {t: float(np.median([n for p, n in per_item.items() if truth[p] == t])) for t in (0, 1)}
        kit = {p for p, n in per_item.items() if n >= thr_t[truth[p]]}
        keep[ds] = {"kp": kp, "ki": ki, "kit": kit}
        n_raw, n_blank, how = scan_raw(ds, paths[ds])
        n_resp = sum(pp)
        s = {"n_persons": len(pp), "n_items": len(pi), "n_resp": n_resp, "pp": five(pp), "pi": five(pi),
             "n_raw": n_raw, "n_blank": n_blank, "how": how, "thr_p": thr_p, "thr_i": thr_i, "kp": len(kp),
             "ki": len(ki), "resp_kp": sum(per_person[e] for e in kp), "resp_ki": sum(per_item[p] for p in ki),
             "per_person": per_person, "per_item": per_item}
        struct[ds] = s
        base = {"block": "structure", "dataset": ds, "cell": "", "subset": "all", "lo": "", "hi": "",
                "n_persons": len(pp), "n_items": len(pi), "n_resp": n_resp}
        for stat, v in (("answers_per_person_min", s["pp"][0]), ("answers_per_person_median", s["pp"][1]),
                        ("answers_per_person_max", s["pp"][2]), ("persons_per_item_min", s["pi"][0]),
                        ("persons_per_item_median", s["pi"][1]), ("persons_per_item_max", s["pi"][2])):
            rows.append({**base, "stat": stat, "est": v, "note": ""})
        note = (f"{n_blank} of {n_raw} raw records in scope without an answer; identified by: {how}" if n_blank else
                f"the data hold only answered records ({n_raw} raw records in scope, 0 without an answer; checked: {how})")
        rows.append({**base, "stat": "unanswered_share", "est": n_blank / n_raw, "note": note})
        rows.append({**base, "stat": "threshold_persons_complete", "est": thr_p, "n_persons": len(kp), "n_items": "",
                     "n_resp": s["resp_kp"], "note": "0.9 x median answers per examiner; counts = kept examiners"})
        rows.append({**base, "stat": "threshold_items_full", "est": thr_i, "n_persons": "", "n_items": len(ki),
                     "n_resp": s["resp_ki"], "note": "median examiners per item; counts = kept items"})
        for t in (0, 1):
            nt = [n for p, n in per_item.items() if truth[p] == t]
            kt = [p for p in kit if truth[p] == t]
            lab = "mated/true" if t else "nonmated/false"
            for stat, v in (("min", min(nt)), ("median", thr_t[t]), ("max", max(nt))):
                rows.append({**base, "stat": f"persons_per_item_{stat}_truth{t}", "est": v,
                             "n_items": len(nt), "n_resp": sum(nt), "note": f"items with truth {t} ({lab})"})
            rows.append({**base, "stat": f"threshold_items_full_truth{t}", "est": thr_t[t], "n_persons": "",
                         "n_items": len(kt), "n_resp": sum(per_item[p] for p in kt),
                         "note": f"median examiners per item among truth-{t} items; counts = kept items"})
        s.update({"thr_t": thr_t, "pi_t": {t: five([n for p, n in per_item.items() if truth[p] == t])
                                           for t in (0, 1)},
                  "kit": {t: sum(truth[p] == t for p in kit) for t in (0, 1)},
                  "nt": {t: sum(truth[p] == t for p in per_item) for t in (0, 1)}})

    with open(args.ref_twoway) as fh:
        ref = {(r["dataset"], r["mode"], r["denom"]): r for r in csv.DictReader(fh)}
    checks: list[str] = []
    rec: dict[tuple[str, str], dict[str, Row]] = {}
    for c in rt.cells():
        cell = f"{rt.mode_name(c)}/{c.denom}"
        for sub in SUBSETS:
            k = keep[c.dataset]
            its = subset_items(data[c.dataset], k["kp"] if sub == "persons_complete" else None,
                               {"items_full": k["ki"], "items_full_truth": k["kit"]}.get(sub))
            rec[(c.dataset, cell)] = rec.get((c.dataset, cell), {})
            empty = ""
            if not any(t == c.truth and sum(cat not in c.excl for _, cat in lst) >= 3 for _, t, lst in its.values()):
                empty = "no item of this truth with >= 3 kept answers survives the subset"
            else:
                try:
                    m = rt.build_matrix(its, c)
                except ValueError as e:  # drop-top variant with no error left in the subset
                    empty = f"matrix not built: {e}"
            if empty:
                for s_ in STATS:
                    r = {"block": "recompute", "dataset": c.dataset, "cell": cell, "subset": sub, "stat": s_,
                         "est": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_persons": 0, "n_items": 0,
                         "n_resp": 0, "note": empty}
                    rows.append(r)
                    rec[(c.dataset, cell)][f"{sub}|{s_}"] = r
                continue
            I, J = m.X.shape
            pt = {s_: float(v[0]) for s_, v in rt.estimates(m, m.Y, np.ones((1, I)), np.ones((1, J))).items()}
            seed = rt.seed_of("r1_missing", c.dataset, rt.mode_name(c), c.denom, sub)
            bs = rt.estimates(m, m.Y, *rt.boot_weights(m, "items", args.boot, np.random.default_rng(seed)))
            n_resp, n_err = int(m.X.sum()), int(m.Y.sum())
            note = (f"errors {n_err}; clusters {m.n_clusters}; seed {seed}; boot {args.boot}"
                    + (f"; dropped top examiner ({m.dropped_err} errors)" if m.dropped else ""))
            for s_ in STATS:
                lo, hi, _, nanf = rt.summarise(bs[s_])
                r = {"block": "recompute", "dataset": c.dataset, "cell": cell, "subset": sub, "stat": s_,
                     "est": pt[s_], "lo": lo, "hi": hi, "n_persons": J, "n_items": I, "n_resp": n_resp,
                     "note": note + (f"; non-finite draws {nanf:.3f}" if nanf else "")}
                rows.append(r)
                rec[(c.dataset, cell)][f"{sub}|{s_}"] = r
            if sub == "all":
                rf = ref[(c.dataset, rt.mode_name(c), c.denom)]
                for s_ in STATS:
                    d = abs(pt[s_] - float(rf[s_]))
                    ok = d <= 1e-9 * max(1.0, abs(pt[s_])) + 1e-12
                    checks.append(f"{'OK ' if ok else 'BAD'} {c.dataset}/{cell} {s_}: mine {pt[s_]:.10g} "
                                  f"twoway {float(rf[s_]):.10g} |d| {d:.1e}")
                for mine, key in ((I, "n_items"), (J, "n_persons"), (n_resp, "n_resp"), (n_err, "n_err")):
                    checks.append(f"{'OK ' if str(mine) == rf[key] else 'BAD'} {c.dataset}/{cell} {key}: mine {mine} "
                                  f"twoway {rf[key]}")
                if not c.drop_top:
                    rows += spearman_rows(rt, data[c.dataset], c, struct[c.dataset]["per_person"],
                                          struct[c.dataset]["per_item"], n_resp)
                lo, hi = rec[(c.dataset, cell)]["all|rho"]["lo"], rec[(c.dataset, cell)]["all|rho"]["hi"]
                checks.append(f"info {c.dataset}/{cell} rho item-bootstrap interval: here B={args.boot} [{lo:.4f},"
                              f"{hi:.4f}], twoway B={rf['boot']} [{float(rf['rho_items_lo']):.4f},"
                              f"{float(rf['rho_items_hi']):.4f}] (different B and seed; not a pass/fail check)")
    with open(args.out / "missing_r1.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({x: fmt(r[x]) for x in FIELDS})
    report(struct, rows, rec, checks)
    n_bad = sum(x.startswith("BAD") for x in checks)
    logger.info("wrote missing_r1.csv (%d rows); %d checks BAD; done in %.1f s", len(rows), n_bad, time.time() - t0)
    if n_bad:
        raise SystemExit(f"{n_bad} checks failed")


def report(struct: dict[str, dict[str, object]], rows: list[Row], rec: dict[tuple[str, str], dict[str, Row]],
           checks: list[str]) -> None:
    """Log the two human-readable tables and the check lines."""
    logger.info("")
    logger.info("== table 1: response structure (responses the cells are built from; footwear = first responses, "
                "blood = prompts with PromptGT True/False)")
    logger.info("%-11s %6s %6s %7s | %-17s | %-17s | %-10s | %-26s | %-26s", "dataset", "pers", "items", "resp",
                "ans/pers min/med/max", "pers/item min/med/max", "unanswered",
                "persons_complete thr: kept", "items_full thr: kept")
    for ds, s in struct.items():
        pp, pi = s["pp"], s["pi"]
        logger.info("%-11s %6d %6d %7d | %4d %6.1f %5d | %4d %6.1f %5d | %4d/%-5d | >=%6.1f: %3d pers %6d resp | "
                    ">=%5.1f: %3d items %6d resp", ds, s["n_persons"], s["n_items"], s["n_resp"], *pp, *pi,
                    s["n_blank"], s["n_raw"], s["thr_p"], s["kp"], s["resp_kp"], s["thr_i"], s["ki"], s["resp_ki"])
    logger.info("-- examiners per item by truth (0 = nonmated / false prompt, 1 = mated / true prompt); "
                "items_full_truth keeps items >= the median of their own truth")
    for ds, s in struct.items():
        logger.info("%-11s %s", ds, " | ".join(
            f"truth{t}: {s['nt'][t]} items, min/med/max {s['pi_t'][t][0]}/{s['pi_t'][t][1]:.1f}/{s['pi_t'][t][2]}, "
            f"kept {s['kit'][t]}" for t in (0, 1)))
    for ds, s in struct.items():
        logger.info("  %s unanswered check: %s", ds, s["how"])
    logger.info("-- Spearman (dataset-level count vs error rate in the cell), all data")
    logger.info("%-34s | %-26s | %-26s", "cell", "examiners: r_s (p) n", "items: r_s (p) n")
    sp = [r for r in rows if r["block"] == "spearman"]
    for i in range(0, len(sp), 2):
        a, b = sp[i], sp[i + 1]
        logger.info("%-34s | %7.3f (%s) %4d | %7.3f (%s) %4d", f"{a['dataset']}/{a['cell']}", a["est"],
                    a["note"].split(";")[0].replace("p-value ", "p="), a["n_persons"], b["est"],
                    b["note"].split(";")[0].replace("p-value ", "p="), b["n_items"])
    logger.info("")
    logger.info("== table 2: rho (item side), 95% item-bootstrap interval, by subset; P/I/R = examiners/items/responses")
    hd = "%-34s" + " | %-36s" * len(SUBSETS)
    logger.info(hd, "cell", *SUBSETS)
    for (ds, cell), d in rec.items():
        parts = []
        for sub in SUBSETS:
            r = d[f"{sub}|rho"]
            parts.append(f"{r['est']:7.3f} [{r['lo']:6.3f},{r['hi']:6.3f}] {r['n_persons']:3d}/{r['n_items']:3d}/"
                         f"{r['n_resp']:5d}")
        logger.info(hd, f"{ds}/{cell}", *parts)
    logger.info("-- p and c2 by subset")
    for (ds, cell), d in rec.items():
        logger.info("%-34s | %s", f"{ds}/{cell}", " | ".join(
            f"{sub}: p {d[f'{sub}|p']['est']:.4f} c2 {d[f'{sub}|c2']['est']:.4f}" for sub in SUBSETS))
    logger.info("")
    logger.info("== checks against twoway_r1.csv (%d, %d BAD)", len(checks), sum(x.startswith("BAD") for x in checks))
    for x in checks:
        logger.info("%s", x)


if __name__ == "__main__":
    main()
