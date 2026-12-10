"""Item-side and examiner-side dependence in the Hicklin et al. 2022 handwriting black-box study.

Data: sheet "Responses (n=7196)" of pnas.2119944119.sd02.xlsx (Dataset S2 of PNAS 119(32) e2119944119), one row per
(participant, QKset): 86 document examiners, 180 distinct comparison sets (QKRset; a set given to the same examiner
twice has two QKset ids joined into one QKRset), Mating M (one writer) or N, Baseline Dataset Yes (6,576) / No (620
second assignments), Repeat order 0, 1, 2, Conclusion Written, ProbWritten, NoConc, ProbNot, NotWritten.

Between-person estimates use the baseline data only (one answer per examiner and set); item = QKRset. Four error
modes, each on the sets of its truth, every other conclusion (NoConc included) in the denominator (PRES, as for the
other studies):
  FN      - mated sets, NotWritten;           FN_wide - mated sets, NotWritten or ProbNot;
  FP      - nonmated sets, Written;           FP_wide - nonmated sets, Written or ProbWritten.
Estimator (identical to the other forensic pools): item i with n_i answers and k_i errors (n_i >= 3),
p = mean k/n, E2 = mean k(k-1)/(n(n-1)), c2 = E2/p, rho = (c2 - p)/(1 - p); examiner side the same with roles
swapped over examiners with n_j >= 3 (q, d2, rho_person). The point values come from r1_twoway.estimates (imported,
not changed) on an item x examiner matrix and are checked against a direct computation from the counts. Pooled
(check only): c2_pool = sum k(k-1)/sum k(n-1) (pairs_both / pairs_first), rho_pool with p_pool = sum k/sum n.
No intervals: every mode is below the 4% pool rule except FP_wide (7.7%), a wide-coding variant (as footwear FI_wide).

Also per mode: the set with most errors dropped (ties broken by the higher k/n, then by the QKRset name), the THERP ratios
c2_level/c2 with c2_level = p (zero), (1+19p)/20 (low), (1+6p)/7 (moderate), (1+p)/2 (high), and the constant-
dispersion prediction (kappa - 1) p/(1 - p) for kappa = c2/p of the four forensic miss pools (numbers_map.
FORENSIC_MISS, read through numbers_map.Pools as r1_published_lowp.py does; min and max). Same examiner: the pairs of
Repeat order 1 and 2 on one (examiner, QKRset); per mode the first answers in the error set and, of these, the
second answers in it too. Another examiner on the same sets: pooled c2 of the baseline data over the sets S that
occur in the repeat pairs (by mating).

Outputs: handwriting_r1.csv (one row per mode plus a row mode=_global with the counts of the whole file) and
handwriting.log (counts, estimates and every self-check, each line starting with OK or BAD). Participant ids
(AnonID) are read only to group answers; none is written, and no per-examiner value is printed.

Run (from spike/):
/bin/bash -c \
  'uv run --no-project \
  --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with openpyxl==3.1.5 --with scipy==1.18.1 \
  python -I r1_handwriting.py --data ../data/external/hw2022/pnas.2119944119.sd02.xlsx --root .. \
  --lowp-log published_lowp.log --out .'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # no __pycache__ next to the imported scripts

import argparse
import csv
import logging
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one core

import numpy as np
import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import numbers_map as nm
import r1_twoway as rt

logger = logging.getLogger(__name__)

SHEET = "Responses (n=7196)"
COLS = {"person": "Participant (AnonID)", "qkset": "QKset", "rset": "QKRset", "mating": "Mating",
        "base": "Baseline Dataset", "order": "Repeat order for Participant", "outcome": "Outcome",
        "concl": "Conclusion"}
CONCLUSIONS = ("Written", "ProbWritten", "NoConc", "ProbNot", "NotWritten")
THERP = (("zero", lambda p: p), ("low", lambda p: (1 + 19 * p) / 20), ("mod", lambda p: (1 + 6 * p) / 7),
         ("high", lambda p: (1 + p) / 2))
TWIN_SET = "QK472-QK744"  # the nonmated set written by twins (paper Fig. 3)


@dataclass(frozen=True)
class Mode:
    """One error mode: the sets it is defined on and the conclusions counted as errors."""

    name: str
    mated: bool
    err: frozenset[str]


MODES = (Mode("FN", True, frozenset({"NotWritten"})), Mode("FN_wide", True, frozenset({"NotWritten", "ProbNot"})),
         Mode("FP", False, frozenset({"Written"})), Mode("FP_wide", False, frozenset({"Written", "ProbWritten"})))

# values of an independent computation, compared at the printed digits
EXPECTED: dict[str, dict[str, str]] = {
    "FN": {"p": "0.0111", "c2": "0.0226", "rho": "0.0116", "rho_person": "0.0461", "items_with_err": "22",
           "max_err_item": "3", "persons_with_err": "17", "max_err_person": "7", "rho_droptop_item": "0.0075"},
    "FN_wide": {"p": "0.0317", "c2": "0.0905", "rho": "0.0607", "rho_person": "0.0383", "items_with_err": "42",
                "max_err_item": "14", "persons_with_err": "42", "max_err_person": "10", "rho_droptop_item": "0.0260"},
    "FP": {"p": "0.0300", "c2": "0.0677", "rho": "0.0388", "rho_person": "0.0590", "items_with_err": "55",
           "max_err_item": "13", "persons_with_err": "42", "max_err_person": "12", "rho_droptop_item": "0.0224"},
    "FP_wide": {"p": "0.0772", "c2": "0.1576", "rho": "0.0870", "rho_person": "0.1040", "items_with_err": "89",
                "max_err_item": "32", "persons_with_err": "69", "max_err_person": "24", "rho_droptop_item": "0.0428"},
}


@dataclass(frozen=True)
class Resp:
    """One row of the response sheet; ``person`` is an index into the sorted AnonIDs (never written)."""

    person: int
    qkset: str
    rset: str
    mated: bool
    base: bool
    order: int
    outcome: str
    concl: str


def load(path: Path) -> list[Resp]:
    """Read the response sheet (read-only workbook).

    Args:
        path: pnas.2119944119.sd02.xlsx.
    Returns:
        One Resp per data row, in file order.
    Raises:
        ValueError: on a missing column or a value outside the documented codes.
    """
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(wb[SHEET].iter_rows(values_only=True))
    finally:
        wb.close()
    head = [str(h).strip() if h is not None else "" for h in rows[0]]
    idx = {k: head.index(v) for k, v in COLS.items() if v in head}
    if len(idx) != len(COLS):
        raise ValueError(f"missing columns: {sorted(set(COLS.values()) - set(head))}")

    def cell(r: tuple, k: str) -> str:
        v = r[idx[k]]
        return "" if v is None else str(v).strip()

    body = [r for r in rows[1:] if any(v is not None for v in r)]
    pids = {p: i for i, p in enumerate(sorted({cell(r, "person") for r in body}))}
    out = []
    for r in body:
        mating, base, concl, order = cell(r, "mating"), cell(r, "base"), cell(r, "concl"), cell(r, "order")
        if mating not in ("M", "N") or base not in ("Yes", "No") or concl not in CONCLUSIONS \
                or order not in ("0", "1", "2"):
            raise ValueError("unexpected code in Mating, Baseline Dataset, Conclusion or Repeat order")
        out.append(Resp(pids[cell(r, "person")], cell(r, "qkset"), cell(r, "rset"), mating == "M", base == "Yes",
                        int(order), cell(r, "outcome"), concl))
    return out


def check(checks: list[str], ok: bool, text: str) -> None:
    """Append one self-check line, starting with OK or BAD."""
    checks.append(f"{'OK ' if ok else 'BAD'} {text}")


def same(checks: list[str], label: str, mine: object, ref: object) -> None:
    """Self-check that two printed values are equal."""
    check(checks, str(mine) == str(ref), f"{label}: {mine} (expected {ref})")


def global_counts(resp: list[Resp], checks: list[str]) -> dict[str, object]:
    """Counts of the whole file and of the baseline data, with the design checks.

    Args:
        resp: all rows.
        checks: self-check lines (appended).
    Returns:
        The row ``mode=_global`` of handwriting_r1.csv.
    """
    base = [r for r in resp if r.base]
    mating = defaultdict(set)
    for r in resp:
        mating[r.rset].add(r.mated)
    check(checks, all(len(v) == 1 for v in mating.values()), "every QKRset has a single Mating value")
    sets = sorted(mating)
    n_m = sum(1 for s in sets if True in mating[s])
    keys = Counter((r.person, r.rset) for r in base)
    per_set = Counter(r.rset for r in base)
    per_person_all, per_person_base = Counter(r.person for r in resp), Counter(r.person for r in base)
    same(checks, "rows", len(resp), 7196)
    same(checks, "baseline rows", len(base), 6576)
    check(checks, max(keys.values()) == 1, f"baseline (examiner, QKRset) unique: max {max(keys.values())} answer(s)")
    same(checks, "examiners", len(per_person_all), 86)
    same(checks, "QKRsets", len(sets), 180)
    same(checks, "mated QKRsets", n_m, 78)
    same(checks, "nonmated QKRsets", len(sets) - n_m, 102)
    same(checks, "QKRsets in the baseline data", len(per_set), 180)
    same(checks, "baseline answers on mated sets", sum(1 for r in base if r.mated), 2863)
    same(checks, "baseline answers on nonmated sets", sum(1 for r in base if not r.mated), 3713)
    same(checks, "baseline answers per set, min-max", f"{min(per_set.values())}-{max(per_set.values())}", "31-48")
    check(checks, all((not r.base) == (r.order == 2) for r in resp), "Baseline No exactly on Repeat order 2")
    # Outcome codes against Mating x Conclusion (the codes are those of SI Appendix D6)
    oc: dict[tuple[bool, str], set[str]] = defaultdict(set)
    for r in resp:
        oc[(r.mated, r.concl)].add(r.outcome)
    check(checks, all(len(v) == 1 for v in oc.values()), "Outcome is a function of Mating and Conclusion: "
          + ", ".join(f"{'M' if m else 'N'}/{c}={'/'.join(sorted(v))}" for (m, c), v in sorted(oc.items())))
    same(checks, "Outcome of nonmated Written", "/".join(sorted(oc[(False, "Written")])), "FP")
    same(checks, "Outcome of mated NotWritten", "/".join(sorted(oc[(True, "NotWritten")])), "FN")
    for mated, concl, ref in ((True, "NotWritten", 32), (True, "ProbNot", 60), (False, "Written", 114),
                              (False, "ProbWritten", 179)):
        n = sum(1 for r in base if r.mated == mated and r.concl == concl)
        same(checks, f"baseline {concl} on {'mated' if mated else 'nonmated'} sets (SI Table S13 counts)",
             f"{n}/{2863 if mated else 3713}", f"{ref}/{2863 if mated else 3713}")
    logger.info("global: rows %d, baseline %d, examiners %d, sets %d (mated %d, nonmated %d); baseline answers per "
                "set %d-%d; answers per examiner, all rows max %d, baseline max %d", len(resp), len(base),
                len(per_person_all), len(sets), n_m, len(sets) - n_m, min(per_set.values()), max(per_set.values()),
                max(per_person_all.values()), max(per_person_base.values()))
    return {"dataset": "handwriting", "mode": "_global", "denom": "-", "n_rows_all": len(resp),
            "n_rows_base": len(base), "n_persons_all": len(per_person_all), "n_sets": len(sets), "n_sets_mated": n_m,
            "n_sets_nonmated": len(sets) - n_m, "n_resp_mated": sum(1 for r in base if r.mated),
            "n_resp_nonmated": sum(1 for r in base if not r.mated), "perset_min": min(per_set.values()),
            "perset_max": max(per_set.values()), "perperson_max_all": max(per_person_all.values()),
            "perperson_max_base": max(per_person_base.values())}


def repeat_pairs(resp: list[Resp], checks: list[str]) -> list[tuple[Resp, Resp]]:
    """Pairs (Repeat order 1, Repeat order 2) on the same (examiner, QKRset)."""
    first: dict[tuple[int, str], Resp] = {}
    second: dict[tuple[int, str], Resp] = {}
    for r in resp:
        d = first if r.order == 1 else second if r.order == 2 else None
        if d is not None:
            if (r.person, r.rset) in d:
                raise ValueError("two answers with the same repeat order on one (examiner, QKRset)")
            d[(r.person, r.rset)] = r
    pairs = [(first[k], second[k]) for k in sorted(second) if k in first]
    same(checks, "repeat pairs (order 1 and 2, same examiner and QKRset)", len(pairs), 620)
    same(checks, "order-2 answers without an order-1 answer", len(second) - len(pairs), 0)
    logger.info("order-1 answers %d, order-2 answers %d, pairs %d (order-1 answers without a second: %d)",
                len(first), len(second), len(pairs), len(first) - len(pairs))
    check(checks, all(a.base and not b.base and a.qkset != b.qkset for a, b in pairs),
          "in every pair the first answer is baseline, the second not, under a different QKset id")
    same(checks, "examiners in the repeat pairs (paper 3.6: 65)", len({a.person for a, _ in pairs}), 65)
    same(checks, "QKRsets in the repeat pairs (paper 3.6: 20)", len({a.rset for a, _ in pairs}), 20)
    return pairs


def matrix(base: list[Resp], mode: Mode) -> tuple[rt.Mat, list[str]]:
    """Set x examiner matrices X (answered) and Y (error) of one mode, as r1_twoway.Mat (each set its own cluster)."""
    sel = [r for r in base if r.mated == mode.mated]
    sets = sorted({r.rset for r in sel})
    people = sorted({r.person for r in sel})
    ix, jx = {s: i for i, s in enumerate(sets)}, {p: j for j, p in enumerate(people)}
    X = np.zeros((len(sets), len(people)))
    Y = np.zeros_like(X)
    for r in sel:
        i, j = ix[r.rset], jx[r.person]
        if X[i, j]:
            raise ValueError(f"{mode.name}: duplicate (examiner, set) answer")
        X[i, j], Y[i, j] = 1.0, float(r.concl in mode.err)
    keep = X.sum(axis=1) >= 3
    X, Y, sets = X[keep], Y[keep], [s for s, k in zip(sets, keep, strict=True) if k]
    I = X.shape[0]
    return rt.Mat(X, Y, np.arange(I), I, X.sum(axis=0) >= 3, 0, 0), sets


def direct(n: np.ndarray, k: np.ndarray) -> tuple[float, float, float]:
    """p, c2, rho straight from per-unit counts (units weighted equally)."""
    p = float((k / n).mean())
    c2 = float((k * (k - 1) / (n * (n - 1))).mean()) / p
    return p, c2, (c2 - p) / (1 - p)


def fmt4(x: float) -> str:
    """Four decimals (the precision of EXPECTED)."""
    return f"{x:.4f}"


def mode_row(mode: Mode, base: list[Resp], pairs: list[tuple[Resp, Resp]], kappas: list[float],
             checks: list[str]) -> dict[str, object]:
    """Estimates, counts, same-examiner repeats and self-checks of one error mode.

    Args:
        mode: the error mode.
        base: baseline rows.
        pairs: repeat pairs (order 1, order 2).
        kappas: c2/p of the four forensic miss pools.
        checks: self-check lines (appended).
    Returns:
        The mode's row of handwriting_r1.csv.
    """
    m, sets = matrix(base, mode)
    I, J = m.X.shape
    pt = {s: float(v[0]) for s, v in rt.estimates(m, m.Y, np.ones((1, I)), np.ones((1, J))).items()}
    n_i, k_i = m.X.sum(axis=1), m.Y.sum(axis=1)
    n_j, k_j = m.X.sum(axis=0), m.Y.sum(axis=0)
    for lab, mine, ref in zip(("p", "c2", "rho"), (pt["p"], pt["c2"], pt["rho"]), direct(n_i, k_i),
                              strict=True):
        check(checks, abs(mine - ref) < 1e-12, f"{mode.name} {lab}: r1_twoway.estimates {mine:.12g} vs direct "
              f"{ref:.12g}")
    for lab, mine, ref in zip(("q", "d2", "rho_person"), (pt["q"], pt["d2"], pt["rho_person"]),
                              direct(n_j[m.pmask], k_j[m.pmask]), strict=True):
        check(checks, abs(mine - ref) < 1e-12, f"{mode.name} {lab}: r1_twoway.estimates {mine:.12g} vs direct "
              f"(examiners n_j >= 3) {ref:.12g}")
    both, first = float((k_i * (k_i - 1)).sum()), float((k_i * (n_i - 1)).sum())
    c2p, pp = both / first, float(k_i.sum() / n_i.sum())
    # set with most errors dropped; ties broken by the higher error rate k/n (fewer answers), then the QKRset name
    top = min(range(I), key=lambda i: (-k_i[i], -k_i[i] / n_i[i], sets[i]))
    n_top = int((k_i == k_i[top]).sum())
    keep = np.arange(I) != top
    pd, cd, rdp = direct(n_i[keep], k_i[keep])
    if n_top > 1:
        tied = sorted(np.flatnonzero(k_i == k_i[top]), key=lambda i: (-k_i[i] / n_i[i], sets[i]))
        alt = [(int(n_i[i]), direct(n_i[np.arange(I) != i], k_i[np.arange(I) != i])[2]) for i in tied]
        logger.info("%s: %d sets tie at %d errors; dropped the one with the highest rate k/n; answers n and rho "
                    "without each, in that order: %s", mode.name, n_top, int(k_i[top]),
                    "; ".join(f"n {n} rho {fmt4(a)}" for n, a in alt))
    # same examiner, second assignment; another examiner on the same sets (baseline, pooled)
    pm = [(a, b) for a, b in pairs if a.mated == mode.mated]
    s_first = sum(1 for a, _ in pm if a.concl in mode.err)
    s_rep = sum(1 for a, b in pm if a.concl in mode.err and b.concl in mode.err)
    S = {a.rset for a, _ in pm}
    inS = np.array([s in S for s in sets])
    other = float((k_i[inS] * (k_i[inS] - 1)).sum() / (k_i[inS] * (n_i[inS] - 1)).sum())
    # another examiner on the set of each first-assignment error (the counterpart of the same-examiner rate):
    # the first assignment is the examiner's baseline answer, so the other answers on set i are n_i - 1, of which
    # k_i - 1 are errors
    six = {s: i for i, s in enumerate(sets)}
    people = sorted({r.person for r in base if r.mated == mode.mated})
    pjx = {q: j for j, q in enumerate(people)}
    fe = [(six[a.rset], pjx[a.person]) for a, _ in pm if a.concl in mode.err]
    check(checks, all(m.Y[i, j] == 1.0 for i, j in fe),
          f"{mode.name}: every first-assignment error is the examiner's baseline answer and an error ({len(fe)})")
    of_num = int(sum(k_i[i] - 1 for i, _ in fe))
    of_den = int(sum(n_i[i] - 1 for i, _ in fe))
    other_first = of_num / of_den if of_den else float("nan")
    p = pt["p"]
    row: dict[str, object] = {
        "dataset": "handwriting", "mode": mode.name, "denom": "PRES", "E": "+".join(sorted(mode.err)),
        "sets": "mated" if mode.mated else "nonmated", "n_items": I, "n_persons": J,
        "n_persons_ge3": int(m.pmask.sum()), "n_resp": int(m.X.sum()), "n_err": int(m.Y.sum()), **pt,
        "pooled_c2": c2p, "pooled_rho": (c2p - pp) / (1 - pp), "p_pooled": pp, "pairs_both": int(both),
        "pairs_first": int(first), "items_with_err": int((k_i > 0).sum()), "max_err_item": int(k_i.max()),
        "persons_with_err": int((k_j > 0).sum()), "max_err_person": int(k_j.max()),
        "rho_droptop_item": rdp, "p_droptop_item": pd, "c2_droptop_item": cd, "droptop_err": int(k_i[top]),
        "droptop_ties": n_top,
        **{f"ratio_{lv}": f(p) / pt["c2"] for lv, f in THERP},
        "cdisp_rho_min": (min(kappas) - 1) * p / (1 - p), "cdisp_rho_max": (max(kappas) - 1) * p / (1 - p),
        "same_pairs": len(pm), "same_first_err": s_first, "same_repeated": s_rep,
        "other_c2_on_repeat_sets": other, "n_repeat_sets": len(S),
        "other_c2_first_errors": other_first, "other_first_num": of_num, "other_first_den": of_den}
    logger.info("== %s (%s sets, error = %s): sets %d, examiners %d (n_j >= 3: %d), answers %d, errors %d",
                mode.name, row["sets"], row["E"], I, J, row["n_persons_ge3"], row["n_resp"], row["n_err"])
    logger.info("   p %.4f c2 %.4f rho %.4f | q %.4f d2 %.4f rho_person %.4f | pooled c2 %.4f (%d/%d) rho %.4f",
                p, pt["c2"], pt["rho"], pt["q"], pt["d2"], pt["rho_person"], c2p, both, first, row["pooled_rho"])
    logger.info("   sets with an error %d (max %d in one set); examiners with an error %d (max %d for one)",
                row["items_with_err"], row["max_err_item"], row["persons_with_err"], row["max_err_person"])
    logger.info("   set with most errors (%d) dropped: p %.4f c2 %.4f rho %.4f", int(k_i[top]), pd, cd, rdp)
    logger.info("   THERP c2_level/c2: zero %.3f low %.3f moderate %.3f high %.3f", *(row[f"ratio_{lv}"]
                                                                                       for lv, _ in THERP))
    logger.info("   constant dispersion (kappa %.3f-%.3f): rho %.4f-%.4f", min(kappas), max(kappas),
                row["cdisp_rho_min"], row["cdisp_rho_max"])
    logger.info("   same examiner: %d pairs on %d sets; first answer an error %d, repeated %d; another examiner on "
                "those sets (baseline, pooled) c2 %.4f", len(pm), len(S), s_first, s_rep, other)
    logger.info("   another examiner on the set of each first-assignment error (baseline): %d/%d = %.4f",
                of_num, of_den, other_first)
    for col, ref in EXPECTED[mode.name].items():
        v = row[col]
        same(checks, f"{mode.name} {col} vs independent value", fmt4(v) if isinstance(v, float) else v, ref)
    if mode.name == "FP":
        top_set = sets[top]
        same(checks, "FP set with most errors (twin set, paper Fig. 3)", f"{top_set} {int(k_i[top])}", f"{TWIN_SET} 13")
        same(checks, "FP errors of the eight examiners with most (paper 3.4: 61/114)",
             f"{int(np.sort(k_j)[::-1][:8].sum())}/{int(k_j.sum())}", "61/114")
        same(checks, "FP pooled c2 vs SI p. 55 (7.9%)", f"{100 * c2p:.1f}%", "7.9%")
        same(checks, "FP same examiner: first errors, repeated (paper 3.6: 20, 8)", f"{s_first}, {s_rep}", "20, 8")
        same(checks, "FP same examiner: first error changed to ProbWritten (paper 3.6: 3)",
             sum(1 for a, b in pm if a.concl == "Written" and b.concl == "ProbWritten"), 3)
        same(checks, "FP on second assignments (paper 3.6: 17)", sum(1 for _, b in pm if b.concl == "Written"), 17)
        tw = [(a, b) for a, b in pm if a.rset == TWIN_SET]
        same(checks, "twin set: Written on second assignments, repeated (paper Fig. 3: 10, 5)",
             f"{sum(1 for _, b in tw if b.concl == 'Written')}, "
             f"{sum(1 for a, b in tw if a.concl == 'Written' and b.concl == 'Written')}", "10, 5")
    if mode.name == "FN":
        same(checks, "FN pooled c2 vs SI p. 56 (2.2%)", f"{100 * c2p:.1f}%", "2.2%")
        same(checks, "FN same examiner: first errors, repeated (paper 3.6: 4, 0)", f"{s_first}, {s_rep}", "4, 0")
        same(checks, "FN examiners with an error, most for one (paper 3.4: 17, 7)",
             f"{row['persons_with_err']}, {row['max_err_person']}", "17, 7")
    if mode.name in ("FN", "FP"):
        check(checks, p < 0.04, f"{mode.name}: p {p:.4f} below the 4% pool rule (counts and point values only)")
    return row


def kappa_check(kappas: list[float], lowp_log: Path, checks: list[str]) -> None:
    """The four kappas must equal those printed in published_lowp.log (three decimals)."""
    m = re.search(r"kappa = c2/p of ([a-z, ]+): ([0-9., ]+)", lowp_log.read_text(encoding="utf-8"))
    if m is None:
        check(checks, False, f"kappa line not found in {lowp_log.name}")
        return
    names = [x.strip() for x in m.group(1).split(",")]
    same(checks, f"kappa pools vs {lowp_log.name}", ", ".join(nm.FORENSIC_MISS), ", ".join(names))
    same(checks, f"kappa = c2/p vs {lowp_log.name}", ", ".join(f"{k:.3f}" for k in kappas), m.group(2).strip())


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows (union of keys, first-seen order; floats with 10 significant digits)."""
    fields: list[str] = []
    for r in rows:
        fields += [x for x in r if x not in fields]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})


def main() -> None:
    """Load the sheet, estimate every mode, write handwriting_r1.csv and handwriting.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="pnas.2119944119.sd02.xlsx")
    ap.add_argument("--root", type=Path, required=True, help="project root (forensic pools for kappa)")
    ap.add_argument("--lowp-log", type=Path, required=True, help="published_lowp.log (kappa line)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "handwriting.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    logger.info("r1_handwriting.py; python %s; numpy %s; openpyxl %s; %s", sys.version.split()[0], np.__version__,
                openpyxl.__version__, time.strftime("%Y-%m-%d %H:%M:%S"))
    checks: list[str] = []
    resp = load(args.data)
    g = global_counts(resp, checks)
    pairs = repeat_pairs(resp, checks)
    g.update({"rep_pairs": len(pairs), "rep_persons": len({a.person for a, _ in pairs}),
              "rep_sets": len({a.rset for a, _ in pairs})})
    pools = nm.Pools(nm.Sources(args.root.resolve()))
    kappas = [pools._tw(code, "c2") / pools.p(code) for code in nm.FORENSIC_MISS]
    logger.info("kappa = c2/p of %s: %s", ", ".join(nm.FORENSIC_MISS), ", ".join(f"{k:.3f}" for k in kappas))
    kappa_check(kappas, args.lowp_log, checks)
    base = [r for r in resp if r.base]
    rows = [mode_row(md, base, pairs, kappas, checks) for md in MODES]
    write_csv(args.out / "handwriting_r1.csv", rows + [g])
    logger.info("wrote handwriting_r1.csv (%d mode rows + 1 global row)", len(rows))
    n_bad = sum(x.startswith("BAD") for x in checks)
    logger.info("== checks (%d, %d OK, %d BAD)", len(checks), len(checks) - n_bad, n_bad)
    for x in checks:
        logger.info("%s", x)
    if n_bad:
        raise SystemExit(f"{n_bad} checks failed")


if __name__ == "__main__":
    main()
