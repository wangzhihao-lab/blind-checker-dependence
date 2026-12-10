"""Two review policies for "the second examiner did not catch the first examiner's error".

Policy A (any disagreement counts as a catch): a miss means the second examiner repeats an answer in the error
set E. Policy B (only a correct definitive conclusion counts as a catch): a miss means the second answer is not in
the correct set C. Per item i (n_i >= 3 kept answers, k_i in E, m_i not in C, n_ig in category g), item-weighted:
  p_A = mean(k/n); c_A = mean(k(k-1)/(n(n-1))) / p_A; rho_A = (c_A - p_A)/(1 - p_A)
  p_B = mean(m/n); c_B = mean(k(m-1)/(n(n-1))) / p_A; rho_B = (c_B - p_B)/(1 - p_B)
  c_BB = mean(m(m-1)/(n(n-1))) / p_B; rho_BB = (c_BB - p_B)/(1 - p_B)
  P(second = g | first in E) = mean((k n_g - k_g)/(n(n-1))) / p_A, k_g = n_g if g in E else 0
plus the same with numerator and denominator summed over items first ("pooled"), the distribution conditional on
no repeat, and the unconditional distribution mean(n_g/n). Intervals: 95% percentile, whole-cluster bootstrap
(clusters as in r1_dependence.build; the 2025 pair is its own cluster, as in r1_oos2025.py), B draws per cell, seed
zlib.crc32("r1_policy|<dataset>|<mode>|<denom>") % 2**32. Loaders are imported from r1_dependence.py and
r1_oos2025.py (left untouched); policy-A values are checked against those scripts and their stored outputs.

Run (from this directory):
/bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 \
  --with openpyxl==3.1.5 python -I r1_policy.py --fbi ../data/external/latent2011/fbi_testresponses.txt \
  --footwear ../data/external/footwear2022/FootBB_PublicData_2021-09-29.xlsx \
  --blood ../data/external/blood2021/data.xlsx \
  --latent2025 ../data/external/latent2025/1-s2.0-S0379073825000957-mmc2.xlsx \
  --ref-r1 results_r1.csv --ref-oos oos2025_results.csv --out . --boot 2000'
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # no __pycache__ next to the imported scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_dependence as rd
import r1_oos2025 as ro

logger = logging.getLogger(__name__)
f = frozenset

# Category names and meanings, per dataset (source in brackets).
CATEGORIES: dict[str, dict[str, str]] = {
    "fbi": {
        "ID": "Individualization [README: Compare_Value]",
        "EXC": "Exclusion [README: Compare_Value]",
        "INC": "Inconclusive [README: Compare_Value]",
        "NV": "Compare_Value 'NA': no comparison; latent of no value (all 3,947 have Latent_Value NV) [README, file]",
    },
    "latent2025": {
        "ID": "source identification [mmc1 glossary]",
        "Excl": "source exclusion [mmc1 glossary]",
        "Inc": "inconclusive (IncDis/IncNo/IncSim) [mmc1 glossary]",
        "NV_lat": "no conclusion, latent of no value (LPIP-01_LATVAL = C_NOVAL) [r1_oos2025.load]",
        "NV_ex": "no conclusion, exemplar of no value (LPIP-03_EXEMVAL = C_NOVAL) [r1_oos2025.load]",
    },
    "footwear": {
        "ID": "Identification (top of 7-level scale) [column Conclusion; label meaning from the scale, not in file]",
        "HighAssn": "High degree of association [as above]",
        "Assn": "Association of class characteristics [as above]",
        "LimitedAssn": "Limited association of class characteristics [as above]",
        "Inc": "Inconclusive (Outcome column 'Inc', no mated/nonmated prefix) [file]",
        "NonAssn": "Indications of non-association [as above]",
        "Excl": "Exclusion [as above]",
        "NotSuitable": "Not suitable / no value (always paired with 1_Value = 1B_NoValue, Outcome NoValue) [file]",
    },
    "blood": {
        "D": "Definitive: the prompted pattern class applies (ResponseType Correct on true prompts) [file]",
        "I": "Inconclusive (ResponseType Neutral; Overview codes leaning answers INCPLUS/INCMINUS) [file, inferred]",
        "E": "Excluded: the prompted class does not apply (ResponseType Correct on false prompts) [file]",
    },
}


@dataclass(frozen=True)
class Cell:
    """One dataset x error mode x denominator; c_sets lists the correct-conclusion scopes to evaluate."""

    dataset: str
    mode: str
    denom: str
    truth: int
    err: frozenset[str]
    excl: frozenset[str]
    c_sets: tuple[tuple[str, frozenset[str]], ...]


def cells() -> list[Cell]:
    """All cells of the policy table."""
    out: list[Cell] = []
    for den, ex in (("PRES", f()), ("COMP", f({"NV"}))):
        out.append(Cell("fbi", "FE", den, 1, f({"EXC"}), ex, (("C_narrow", f({"ID"})),)))
    for den, ex in (("PRES", f()), ("COMP", f({"NV_lat", "NV_ex"}))):
        out.append(Cell("latent2025", "FE", den, 1, f({"Excl"}), ex, (("C_narrow", f({"ID"})),)))
    cw = (("C_narrow", f({"ID"})), ("C_wide", f({"ID", "HighAssn"})))
    for den, ex in (("PRES", f()), ("COMP", f({"NotSuitable"}))):
        out.append(Cell("footwear", "FE_strict", den, 1, f({"Excl"}), ex, cw))
        out.append(Cell("footwear", "FE_wide", den, 1, f({"Excl", "NonAssn"}), ex, cw))
    out.append(Cell("blood", "FalsePrompt_D", "PRES", 0, f({"D"}), f(), (("C_narrow", f({"E"})),)))
    out.append(Cell("blood", "TruePrompt_E", "PRES", 1, f({"E"}), f(), (("C_narrow", f({"D"})),)))
    return out


def load_2025(path: Path) -> rd.Items:
    """2025 latent prints as Items: item = PacketId, cluster = the pair itself, truth 1 = mated ('M').

    No (examiner, pair) de-duplication, as in r1_oos2025.items; duplicates are counted and logged.
    """
    items: rd.Items = {}
    seen: Counter[tuple[str, str]] = Counter()
    for ex, pid, mat, cat in ro.load(path):
        seen[(ex, pid)] += 1
        if pid not in items:
            items[pid] = (pid, 1 if mat == "M" else 0, [])
        items[pid][2].append((ex, cat))
    logger.info("latent2025: %d responses, %d pairs, %d duplicate (examiner, pair) rows (kept)",
                sum(seen.values()), len(items), sum(v - 1 for v in seen.values()))
    return items


def build(items: rd.Items, c: Cell, cats: list[str]) -> dict[str, np.ndarray]:
    """Per-item counts n, k, n_g (columns in cats order) and cluster index, items with n >= 3 after exclusions."""
    rows: list[list[float]] = []
    clus: list[str] = []
    for pid in sorted(items):
        cl, t, lst = items[pid]
        if t != c.truth:
            continue
        kept = [cat for _, cat in lst if cat not in c.excl]
        if len(kept) < 3:
            continue
        unknown = set(kept) - set(cats)
        if unknown:
            raise ValueError(f"{c.dataset}: unexpected categories {unknown}")
        cnt = Counter(kept)
        rows.append([len(kept), sum(cnt[g] for g in c.err), *(cnt[g] for g in cats)])
        clus.append(cl)
    a = np.array(rows, dtype=float)
    _, cl_idx = np.unique(np.array(clus), return_inverse=True)
    return {"n": a[:, 0], "k": a[:, 1], "ng": a[:, 2:], "cl": cl_idx}


def stats(d: dict[str, np.ndarray], c: Cell, cats: list[str], w: np.ndarray) -> dict[str, np.ndarray]:
    """All policy quantities, item-weighted and pooled; w has shape (I,) or (B, I)."""
    n, k, ng = d["n"], d["k"], d["ng"]
    nn1 = n * (n - 1)
    sw = w.sum(axis=-1)
    in_e = np.array([g in c.err for g in cats])
    kg = ng * in_e  # k_ig
    pair_g = k[:, None] * ng - kg  # ordered (first in E, second = g) pairs per item
    out: dict[str, np.ndarray] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        pA = (w @ (k / n)) / sw
        out.update(p_A=pA, c_A=(w @ (k * (k - 1) / nn1)) / sw / pA)
        out["p_A_pool"] = (w @ k) / (w @ n)
        out["c_A_pool"] = (w @ (k * (k - 1))) / (w @ (k * (n - 1)))
        for g_i, g in enumerate(cats):
            out[f"cond_{g}"] = (w @ (pair_g[:, g_i] / nn1)) / sw / pA
            out[f"cond_{g}_pool"] = (w @ pair_g[:, g_i]) / (w @ (k * (n - 1)))
            out[f"uncond_{g}"] = (w @ (ng[:, g_i] / n)) / sw
            out[f"uncond_{g}_pool"] = (w @ ng[:, g_i]) / (w @ n)
        for suf in ("", "_pool"):
            for g in cats:
                out[f"condnr_{g}{suf}"] = (out[f"cond_{g}{suf}"] / (1 - out[f"c_A{suf}"])) * (g not in c.err)
        for tag, cset in c.c_sets:
            m = n - ng[:, [cats.index(g) for g in cset]].sum(axis=1)
            pB = (w @ (m / n)) / sw
            out[f"{tag}:p_B"] = pB
            out[f"{tag}:c_B"] = (w @ (k * (m - 1) / nn1)) / sw / pA
            out[f"{tag}:c_BB"] = (w @ (m * (m - 1) / nn1)) / sw / pB
            out[f"{tag}:p_B_pool"] = (w @ m) / (w @ n)
            out[f"{tag}:c_B_pool"] = (w @ (k * (m - 1))) / (w @ (k * (n - 1)))
            out[f"{tag}:c_BB_pool"] = (w @ (m * (m - 1))) / (w @ (m * (n - 1)))
            out[f"{tag}:n_notC"] = w @ m
        for suf in ("", "_pool"):
            out[f"rho_A{suf}"] = (out[f"c_A{suf}"] - out[f"p_A{suf}"]) / (1 - out[f"p_A{suf}"])
            for tag, _ in c.c_sets:
                pb = out[f"{tag}:p_B{suf}"]
                out[f"{tag}:rho_B{suf}"] = (out[f"{tag}:c_B{suf}"] - pb) / (1 - pb)
                out[f"{tag}:rho_BB{suf}"] = (out[f"{tag}:c_BB{suf}"] - pb) / (1 - pb)
    return out


def ci(x: np.ndarray) -> tuple[float, float, int]:
    """95% percentile interval over finite draws, and the number of non-finite draws."""
    ok = np.isfinite(x)
    if not ok.any():
        return float("nan"), float("nan"), int((~ok).sum())
    lo, hi = np.percentile(x[ok], [2.5, 97.5])
    return float(lo), float(hi), int((~ok).sum())


def identities(st: dict[str, float], c: Cell, cats: list[str]) -> list[tuple[str, float]]:
    """Return (identity, absolute deviation) for the sum and nesting identities of one cell."""
    out = []
    for suf in ("", "_pool"):
        out.append((f"sum cond{suf} = 1", abs(sum(st[f"cond_{g}{suf}"] for g in cats) - 1)))
        out.append((f"sum condnr{suf} = 1", abs(sum(st[f"condnr_{g}{suf}"] for g in cats) - 1)))
        out.append((f"sum uncond{suf} = 1", abs(sum(st[f"uncond_{g}{suf}"] for g in cats) - 1)))
        out.append((f"c_A{suf} = sum cond over E", abs(sum(st[f"cond_{g}{suf}"] for g in c.err) - st[f"c_A{suf}"])))
        for tag, cset in c.c_sets:
            s = sum(st[f"cond_{g}{suf}"] for g in cats if g not in cset)
            out.append((f"{tag}:c_B{suf} = sum cond outside C", abs(s - st[f"{tag}:c_B{suf}"])))
    return out


def ref_checks(c: Cell, st: dict[str, float], data: dict[str, rd.Items], raw2025: list[tuple[str, str, str, str]],
               ref_r1: dict[tuple[str, str, str], dict[str, str]], ref_oos: dict[tuple[str, str], str]) -> list[str]:
    """Compare policy-A values (and c_B where C = the existing correct set) with the existing code and stored CSVs.

    Args:
        c: the cell.
        st: point estimates of this cell.
        data: Items per dataset.
        raw2025: raw 2025 rows (examiner, pair, mating, category) for r1_oos2025.items.
        ref_r1: results_r1.csv rows keyed by (dataset, mode, denom).
        ref_oos: oos2025_results.csv item values keyed by (mode, metric).
    Returns:
        One line per comparison, starting with OK or BAD.
    """
    lines: list[str] = []
    tag = f"{c.dataset}/{c.mode}/{c.denom}"

    def cmp(label: str, mine: float, ref: float) -> None:
        ok = abs(mine - ref) <= 1e-12
        lines.append(f"{'OK ' if ok else 'BAD'} {tag} {label}: mine {mine:.12f} ref {ref:.12f}")

    if c.dataset == "latent2025":
        name = f"FE_{c.denom.lower()}"
        n, k = ro.items(raw2025, next(m for m in ro.MODES if m.name == name))
        old = {x: float(v) for x, v in ro.stats(n, k, np.ones(len(n))).items()}
        for mine_key, ref_key in (("p_A", "E1"), ("c_A", "c2"), ("p_A_pool", "pooled"), ("c_A_pool", "pair_repeat")):
            cmp(f"{mine_key} vs r1_oos2025.stats {ref_key}", st[mine_key], old[ref_key])
            cmp(f"{mine_key} vs oos2025_results.csv {ref_key}", st[mine_key], float(ref_oos[(name, ref_key)]))
        return lines
    mode = rd.Mode(c.dataset, c.mode, c.denom, c.truth, c.err, c.excl, c.c_sets[0][1])
    cons, flag, cuts = rd.conservatism(data[c.dataset], c.dataset)
    d_old = rd.build(data[c.dataset], mode, cons, flag, cuts)
    old = {x: float(v) for x, v in rd.stats(d_old, np.ones(len(d_old["n"]))).items()}
    row = ref_r1[(c.dataset, c.mode, c.denom)]
    for mine_key, ref_key in (("p_A", "E1"), ("c_A", "c2"), ("p_A_pool", "p"), ("c_A_pool", "pool_same"),
                              ("C_narrow:c_B", "c_notcorrect"), ("C_narrow:c_B_pool", "pool_notcorrect")):
        cmp(f"{mine_key} vs r1_dependence.stats {ref_key}", st[mine_key], old[ref_key])
        same = f"{st[mine_key]:.6g}" == row[ref_key]
        lines.append(f"{'OK ' if same else 'BAD'} {tag} {mine_key}: mine %.6g {st[mine_key]:.6g} "
                     f"vs results_r1.csv {ref_key} {row[ref_key]}")
    return lines


POINT_KEYS = ("p_A", "c_A", "rho_A")
POLICY_KEYS = ("p_B", "c_B", "rho_B", "c_BB", "rho_BB")


def main() -> None:
    """Compute every cell, write policy_r1.csv, policy_dist_r1.csv and policy.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--fbi", "--footwear", "--blood", "--latent2025", "--ref-r1", "--ref-oos", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "policy.log", mode="w"), logging.StreamHandler()])
    t0 = time.time()
    logger.info("r1_policy.py; numpy %s; boot %d; %s", np.__version__, args.boot, time.strftime("%Y-%m-%d %H:%M:%S"))
    raw2025 = ro.load(args.latent2025)
    data = {"fbi": rd.load_fbi(str(args.fbi)), "footwear": rd.load_footwear(str(args.footwear)),
            "blood": rd.load_blood(str(args.blood)), "latent2025": load_2025(args.latent2025)}
    with open(args.ref_r1) as fh:
        ref_r1 = {(r["dataset"], r["mode"], r["denom"]): r for r in csv.DictReader(fh)}
    with open(args.ref_oos) as fh:
        ref_oos = {(r["mode"], r["metric"]): r["value"] for r in csv.DictReader(fh) if r["section"] == "item"}
    logger.info("== categories (all answers in the loaded data, by truth: 1 = mated / true prompt)")
    for ds, it in data.items():
        cnt = Counter((t, cat) for _, t, lst in it.values() for _, cat in lst)
        for g, meaning in CATEGORIES[ds].items():
            logger.info("%-10s %-11s truth1 %5d truth0 %5d  %s", ds, g, cnt[(1, g)], cnt[(0, g)], meaning)
        extra = {g for _, g in cnt} - set(CATEGORIES[ds])
        if extra:
            raise ValueError(f"{ds}: categories without a meaning entry {extra}")
    rows: list[dict[str, object]] = []
    dist: list[dict[str, object]] = []
    checks: list[str] = []
    for c in cells():
        cats = list(CATEGORIES[c.dataset])
        cats_kept = [g for g in cats if g not in c.excl]
        d = build(data[c.dataset], c, cats_kept)
        n_items = len(d["n"])
        st = {x: float(v) for x, v in stats(d, c, cats_kept, np.ones(n_items)).items()}
        seed = zlib.crc32(f"r1_policy|{c.dataset}|{c.mode}|{c.denom}".encode()) % 2**32
        rng = np.random.default_rng(seed)
        n_cl = int(d["cl"].max()) + 1
        counts = rng.multinomial(n_cl, np.full(n_cl, 1 / n_cl), size=args.boot).astype(float)
        bs = stats(d, c, cats_kept, counts[:, d["cl"]])
        logger.info("== %s %s %s: E=%s, excluded=%s, items %d, clusters %d, responses %d, errors %d, seed %d",
                    c.dataset, c.mode, c.denom, "+".join(sorted(c.err)), "+".join(sorted(c.excl)) or "-",
                    n_items, n_cl, int(d["n"].sum()), int(d["k"].sum()), seed)
        for name, dev in identities(st, c, cats_kept):
            ok = dev < 1e-12
            checks.append(f"{'OK ' if ok else 'BAD'} {c.dataset}/{c.mode}/{c.denom} {name}: |dev| {dev:.2e}")
        for b in range(args.boot):  # identities also hold in every bootstrap draw
            s = sum(bs[f"cond_{g}"][b] for g in cats_kept)
            if np.isfinite(s) and abs(s - 1) > 1e-9:
                raise AssertionError(f"{c.dataset}/{c.mode}/{c.denom}: bootstrap draw {b} cond sum {s}")
        checks += ref_checks(c, st, data, raw2025, ref_r1, ref_oos)
        for ctag, cset in c.c_sets:
            row: dict[str, object] = {
                "dataset": c.dataset, "mode": c.mode, "denom": c.denom, "C_scope": ctag,
                "E": "+".join(sorted(c.err)), "C": "+".join(sorted(cset)), "excluded": "+".join(sorted(c.excl)),
                "n_items": n_items, "n_clusters": n_cl, "n_resp": int(d["n"].sum()), "n_err": int(d["k"].sum()),
                "n_notC": int(st[f"{ctag}:n_notC"])}
            for x in POINT_KEYS + POLICY_KEYS:
                key = x if x in POINT_KEYS else f"{ctag}:{x}"
                lo, hi, bad = ci(bs[key])
                row[x], row[f"{x}_lo"], row[f"{x}_hi"] = st[key], lo, hi
                if bad:
                    row[f"{x}_nan_draws"] = bad
            for x in POINT_KEYS + POLICY_KEYS:
                key = x if x in POINT_KEYS else f"{ctag}:{x}"
                row[f"{x}_pooled"] = st[f"{key}_pool"]
            for x, pre in (("P_C_given_E", "cond"), ("P_C_given_E_norepeat", "condnr")):
                row[x] = sum(st[f"{pre}_{g2}"] for g2 in cset)
                draws = sum(bs[f"{pre}_{g2}"] for g2 in cset)
                row[f"{x}_lo"], row[f"{x}_hi"], _ = ci(draws)
                row[f"{x}_pooled"] = sum(st[f"{pre}_{g2}_pool"] for g2 in cset)
            row["boot"], row["seed"] = args.boot, seed
            rows.append(row)
        for g in cats_kept:
            role = "E" if g in c.err else ("C:" + ",".join(t for t, s in c.c_sets if g in s) if any(
                g in s for _, s in c.c_sets) else "other")
            for qty, pre in (("P(second=g | first in E)", "cond"),
                             ("P(second=g | first in E, second not in E)", "condnr"),
                             ("P(answer=g) unconditional", "uncond")):
                lo, hi, _ = ci(bs[f"{pre}_{g}"])
                dist.append({"dataset": c.dataset, "mode": c.mode, "denom": c.denom, "category": g, "role": role,
                             "quantity": qty, "item_weighted": st[f"{pre}_{g}"], "lo": lo, "hi": hi,
                             "pooled": st[f"{pre}_{g}_pool"], "boot": args.boot, "seed": seed})
    fields: list[str] = []
    for r in rows:
        fields += [x for x in r if x not in fields]
    with open(args.out / "policy_r1.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for r in rows:
            wr.writerow({x: (f"{v:.6g}" if isinstance(v, float) else v) for x, v in r.items()})
    with open(args.out / "policy_dist_r1.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(dist[0]))
        wr.writeheader()
        for r in dist:
            wr.writerow({x: (f"{v:.6g}" if isinstance(v, float) else v) for x, v in r.items()})
    summary(rows, dist)
    n_bad = sum(x.startswith("BAD") for x in checks)
    logger.info("== checks (%d, %d BAD)", len(checks), n_bad)
    for x in checks:
        logger.info("%s", x)
    logger.info("wrote policy_r1.csv (%d rows), policy_dist_r1.csv (%d rows) in %.1f s", len(rows), len(dist),
                time.time() - t0)
    if n_bad:
        raise SystemExit(f"{n_bad} checks failed")


def summary(rows: list[dict[str, object]], dist: list[dict[str, object]]) -> None:
    """Log a human-readable summary table and the conditional distributions."""
    def iv(r: dict[str, object], x: str) -> str:
        return f"{r[x]:.3f} [{r[x + '_lo']:.3f},{r[x + '_hi']:.3f}]"

    logger.info("== summary (item-weighted, 95% cluster bootstrap; P(C|E,norep) = P(C|E)/(1 - c_A))")
    logger.info("%-28s %5s %5s | %-22s %-22s %-23s | %-22s %-22s %-23s | %-23s | %s", "cell", "items", "err",
                "p_A", "c_A", "rho_A", "p_B", "c_B", "rho_B", "rho_BB", "P(C|E) / P(C|E,norep)")
    for r in rows:
        cell = f"{r['dataset']}/{r['mode']}/{r['denom']}/{str(r['C_scope'])[2:]}"
        logger.info("%-28s %5d %5d | %s %s %s | %s %s %s | %s | %.3f / %.3f", cell, r["n_items"], r["n_err"],
                    iv(r, "p_A"), iv(r, "c_A"), iv(r, "rho_A"), iv(r, "p_B"), iv(r, "c_B"), iv(r, "rho_B"),
                    iv(r, "rho_BB"), r["P_C_given_E"], r["P_C_given_E_norepeat"])
    logger.info("== pooled (ordered pairs summed over items, no intervals)")
    for r in rows:
        cell = f"{r['dataset']}/{r['mode']}/{r['denom']}/{str(r['C_scope'])[2:]}"
        logger.info("%-28s p_A %.4f c_A %.4f rho_A %.4f | p_B %.4f c_B %.4f rho_B %.4f | c_BB %.4f rho_BB %.4f",
                    cell, *(r[f"{x}_pooled"] for x in POINT_KEYS + POLICY_KEYS))
    logger.info("== second answer given first in E: item-weighted cond / cond given no repeat / unconditional")
    key = None
    for r in dist:
        k = (r["dataset"], r["mode"], r["denom"])
        if k != key:
            key = k
            logger.info("-- %s/%s/%s", *k)
        if r["quantity"].startswith("P(second=g | first in E)"):
            cond = r
        elif r["quantity"].startswith("P(second=g | first in E, second"):
            nr = r
        else:
            logger.info("   %-12s %-16s %.4f [%.4f,%.4f]   %.4f   %.4f", r["category"], r["role"],
                        cond["item_weighted"], cond["lo"], cond["hi"], nr["item_weighted"], r["item_weighted"])


if __name__ == "__main__":
    main()
