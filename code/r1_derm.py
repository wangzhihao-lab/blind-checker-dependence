"""Item-side and reader-side dependence in the Kurvers et al. 2016 skin cancer data (Dataset S1).

Data: sheet "skin cancer" of pnas.1601827113.sd01.xlsx, 4,320 rows (diagnostician, case, melanoma, decision,
confidence): 40 dermatologists x 108 lesions, complete matrix; melanoma = histopathology panel truth (27 melanoma,
81 non-melanoma, Argenziano et al. 2003 consensus net meeting), decision 1 = classified as melanoma.
Two error modes, each on the lesions of its truth:
  miss - melanoma (truth 1) classified non-melanoma (decision 0);
  fp   - non-melanoma (truth 0) classified melanoma (decision 1).

Estimator (identical to r1_twoway.py / r1_review_updates.py; items weighted equally): lesion i with n_i readings
and k_i errors, p = mean k/n, E2 = mean k(k-1)/(n(n-1)), E3 = mean k(k-1)(k-2)/(n(n-1)(n-2)), c2 = E2/p,
c3 = E3/E2, rho = (c2 - p)/(1 - p); chain = p c2^2 and ratio = E3/chain (r1_review_updates block B). Reader side:
the same with lesions and readers swapped (q, d2 = reader-side c2 as in r1_twoway, rho_person). Pair-pooled c2_pool = sum k(k-1)/sum k(n-1).
Intervals: 95% percentile bootstrap, B draws, schemes as r1_twoway.boot_weights: items (multinomial weights over
lesions, each lesion its own cluster), persons (over readers) and twoway (independent, cell weight w_i v_j; Owen
2007). Weighted moments over ordered pairs / triples of distinct readers: with n = sum v X, k = sum v Y,
n_r = sum v^r X, k_r = sum v^r Y, t2 = (k^2 - k_2)/(n^2 - n_2), t3 = (k^3 - 3 k k_2 + 2 k_3)/(n^3 - 3 n n_2 + 2 n_3).
Seeds: zlib.crc32("r1_derm|derm|<mode>|PRES|<scheme>") % 2**32. The core of side() is copied from r1_twoway.side
(r1_twoway imports scipy, which this script does not need); if scipy happens to be importable, the point
estimates are also checked against r1_twoway.side itself. No reader-level numbers are written.

Run (from spike/):
/bin/bash -c 'uv run --no-project \
  --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with openpyxl==3.1.5 --with scipy==1.18.1 python -I r1_derm.py \
  --data ../data/external/kurvers2016/pnas.1601827113.sd01.xlsx --out . --boot 2000'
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
    os.environ.setdefault(_v, "4")  # at most 4 cores (local-machine rule)

import numpy as np
import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_dependence as rd

logger = logging.getLogger(__name__)
SHEET = "skin cancer"
HEADER = ("diagnostician", "case", "melanoma", "decision", "confidence")
MODES = (("miss", 1, 0), ("fp", 0, 1))  # (name, truth of the lesions, decision counted as error)
SCHEMES = ("items", "persons", "twoway")
STATS = ("p", "E2", "E3", "c2", "c3", "rho", "chain", "ratio", "q", "d2", "rho_person", "c2_pool", "rho_pool")
EXPECTED = {"miss": {"p": 0.167, "c2": 0.230, "rho": 0.076, "rho_person": 0.084},
            "fp": {"p": 0.165, "c2": 0.451, "rho": 0.343, "rho_person": 0.023}}  # independent recomputation, 3 decimals


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the sheet into a lesion x reader decision matrix and the lesion truth vector.

    Args:
        path: the Dataset S1 workbook (opened read only).
    Returns:
        D (108, 40) with D[i, j] = decision of reader j on lesion i, and truth (108,), both 0/1 floats.
    Raises:
        ValueError: on a wrong header, a non 0/1 value, a duplicate or missing (reader, lesion) cell, or a lesion
            whose truth differs between rows.
    """
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(wb[SHEET].iter_rows(values_only=True))
    finally:
        wb.close()
    if tuple(rows[0][:5]) != HEADER:
        raise ValueError(f"unexpected header {rows[0]}")
    body = [r[:5] for r in rows[1:] if any(v is not None for v in r)]
    docs = sorted({int(r[0]) for r in body})
    cases = sorted({int(r[1]) for r in body})
    jx = {d: j for j, d in enumerate(docs)}
    ix = {c: i for i, c in enumerate(cases)}
    D = np.full((len(cases), len(docs)), np.nan)
    truth = np.full(len(cases), np.nan)
    for doc, case, mel, dec, _conf in body:
        if mel not in (0, 1) or dec not in (0, 1):
            raise ValueError("melanoma/decision outside {0, 1}")
        i, j = ix[int(case)], jx[int(doc)]
        if not np.isnan(D[i, j]):
            raise ValueError("duplicate (reader, lesion) row")
        if not np.isnan(truth[i]) and truth[i] != mel:
            raise ValueError("lesion truth differs between rows")
        D[i, j], truth[i] = float(dec), float(mel)
    if np.isnan(D).any():
        raise ValueError(f"{int(np.isnan(D).sum())} missing (reader, lesion) cells")
    logger.info("loaded %d rows: %d readers x %d lesions, complete; truth 1 (melanoma) %d, truth 0 %d",
                len(body), len(docs), len(cases), int(truth.sum()), int((1 - truth).sum()))
    return D, truth


def side(A: np.ndarray, Bm: np.ndarray, U: np.ndarray, W: np.ndarray) -> dict[str, np.ndarray]:
    """Weighted moments for the units of one side (r1_twoway.side extended by the third moment).

    Args:
        A: (units, others) 0/1 answered matrix; Bm: (units, others) 0/1 error matrix.
        U: (B, others) weights of the other side; W: (B, units) weights of the units.
    Returns:
        p, E2, E3, c2, c3, rho, chain, ratio, each of shape (B,); units need n >= 2 (n >= 3 for E3).
    """
    U2, U3 = U * U, U * U * U
    n, k = U @ A.T, U @ Bm.T
    n2, k2 = U2 @ A.T, U2 @ Bm.T
    n3, k3 = U3 @ A.T, U3 @ Bm.T
    den2 = n * n - n2
    den3 = n ** 3 - 3 * n * n2 + 2 * n3
    ok = den2 > 0.5
    ok3 = den3 > 0.5
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(ok, k / np.where(ok, n, 1.0), 0.0)
        t2 = np.where(ok, (k * k - k2) / np.where(ok, den2, 1.0), 0.0)
        t3 = np.where(ok3, (k ** 3 - 3 * k * k2 + 2 * k3) / np.where(ok3, den3, 1.0), 0.0)
        wm, wm3 = W * ok, W * ok3
        sw = wm.sum(axis=1)
        p = (wm * t1).sum(axis=1) / sw
        e2 = (wm * t2).sum(axis=1) / sw
        e3 = (wm3 * t3).sum(axis=1) / wm3.sum(axis=1)
        c2 = e2 / p
        chain = p * c2 * c2
        return {"p": p, "E2": e2, "E3": e3, "c2": c2, "c3": e3 / e2, "rho": (c2 - p) / (1 - p), "chain": chain,
                "ratio": e3 / chain}


def estimates(X: np.ndarray, Y: np.ndarray, W: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
    """Lesion-side and reader-side estimates plus the pair-pooled c2 for lesion weights W and reader weights V."""
    it = side(X, Y, V, W)
    pe = side(X.T, Y.T, W, V)
    n, k = V @ X.T, V @ Y.T
    n2, k2 = (V * V) @ X.T, (V * V) @ Y.T
    with np.errstate(divide="ignore", invalid="ignore"):
        # weighted Sum k(k-1) / Sum k(n-1) over ordered pairs of distinct readers, lesions weighted by W
        num = (W * (k * k - k2)).sum(axis=1)
        den = (W * (k * n - k2)).sum(axis=1)
        pp = (W * k).sum(axis=1) / (W * n).sum(axis=1)
        c2p = num / den
        pool = {"c2_pool": c2p, "rho_pool": (c2p - pp) / (1 - pp)}
    return {**it, "q": pe["p"], "d2": pe["c2"], "rho_person": pe["rho"], **pool}


def boot_weights(I: int, J: int, scheme: str, B: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Lesion weights (B, I) and reader weights (B, J) for one scheme (as r1_twoway.boot_weights, clusters = lesions)."""
    W = np.ones((B, I))
    V = np.ones((B, J))
    if scheme in ("items", "twoway"):
        W = rng.multinomial(I, np.full(I, 1 / I), size=B).astype(float)
    if scheme in ("persons", "twoway"):
        V = rng.multinomial(J, np.full(J, 1 / J), size=B).astype(float)
    return W, V


def summarise(x: np.ndarray) -> tuple[float, float, float, float]:
    """95% percentile interval, bootstrap SE over finite draws, and the share of non-finite draws."""
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return float("nan"), float("nan"), float("nan"), float(1 - ok.mean())
    lo, hi = np.percentile(x[ok], [2.5, 97.5])
    return float(lo), float(hi), float(np.std(x[ok], ddof=1)), float(1 - ok.mean())


def seed_of(*parts: str) -> int:
    """Seed from zlib.crc32 of the '|'-joined parts."""
    return zlib.crc32("|".join(parts).encode()) % 2**32


def direct(n: np.ndarray, k: np.ndarray) -> dict[str, float]:
    """Unweighted point estimates straight from per-unit counts (r1_dependence.falling), for the self-check."""
    t1, t2, t3 = k / n, rd.falling(k, 2) / rd.falling(n, 2), rd.falling(k, 3) / rd.falling(n, 3)
    p, e2, e3 = float(t1.mean()), float(t2.mean()), float(t3.mean())
    c2 = e2 / p
    c2p = float(rd.falling(k, 2).sum() / (k * (n - 1)).sum())
    pp = float(k.sum() / n.sum())
    return {"p": p, "E2": e2, "E3": e3, "c2": c2, "c3": e3 / e2, "rho": (c2 - p) / (1 - p), "chain": p * c2 * c2,
            "ratio": e3 / (p * c2 * c2), "c2_pool": c2p, "rho_pool": (c2p - pp) / (1 - pp)}


def dist(x: np.ndarray) -> str:
    """Min / quartiles / max of a count vector."""
    q = np.percentile(x, [0, 25, 50, 75, 100])
    return "min %g q1 %g med %g q3 %g max %g" % tuple(q)


def mode_row(name: str, X: np.ndarray, Y: np.ndarray, boot: int, checks: list[str]) -> dict[str, object]:
    """Point estimates, three bootstrap intervals and self-checks of one error mode."""
    I, J = X.shape
    pt = {s: float(v[0]) for s, v in estimates(X, Y, np.ones((1, I)), np.ones((1, J))).items()}
    k_i, k_j = Y.sum(axis=1), Y.sum(axis=0)
    dr = direct(X.sum(axis=1), k_i)
    for s, v in dr.items():
        d = abs(pt[s] - v)
        checks.append(f"{'OK ' if d < 1e-12 else 'BAD'} {name} {s}: weighted-matrix {pt[s]:.12g} vs direct counts "
                      f"{v:.12g} |d| {d:.1e}")
    dp = direct(X.sum(axis=0), k_j)
    for s, ref in (("q", "p"), ("d2", "c2"), ("rho_person", "rho")):
        d = abs(pt[s] - dp[ref])
        checks.append(f"{'OK ' if d < 1e-12 else 'BAD'} {name} {s}: weighted-matrix {pt[s]:.12g} vs direct counts "
                      f"{dp[ref]:.12g} |d| {d:.1e}")
    for s, v in EXPECTED[name].items():
        checks.append(f"{'OK ' if f'{pt[s]:.3f}' == f'{v:.3f}' else 'BAD'} {name} {s}: {pt[s]:.3f} vs independent "
                      f"{v:.3f}")
    try:
        import r1_twoway as rt  # needs scipy; only for the cross-check
    except ImportError:
        checks.append(f"SKIP {name} cross-check against r1_twoway.side (scipy not importable)")
    else:
        mask_i, mask_j = np.ones(I, dtype=bool), X.sum(axis=0) >= 3
        a = rt.side(X, Y, np.ones((1, J)), np.ones((1, I)), mask_i)
        b = rt.side(X.T, Y.T, np.ones((1, I)), np.ones((1, J)), mask_j)
        for s, v in (("p", a[0]), ("c2", a[1]), ("rho", a[2]), ("q", b[0]), ("d2", b[1]), ("rho_person", b[2])):
            d = abs(pt[s] - float(v[0]))
            checks.append(f"{'OK ' if d < 1e-12 else 'BAD'} {name} {s} vs r1_twoway.side {float(v[0]):.12g} "
                          f"|d| {d:.1e}")
    row: dict[str, object] = {"dataset": "derm_kurvers2016", "mode": name, "denom": "PRES", "n_items": I,
                              "n_persons": J, "n_resp": int(X.sum()), "n_err": int(Y.sum()),
                              "items_with_err": int((k_i > 0).sum()), "items_with_ge2_err": int((k_i >= 2).sum()),
                              "persons_with_err": int((k_j > 0).sum()), **pt}
    for sch in SCHEMES:
        seed = seed_of("r1_derm", "derm", name, "PRES", sch)
        bs = estimates(X, Y, *boot_weights(I, J, sch, boot, np.random.default_rng(seed)))
        for s in STATS:
            lo, hi, se, nanf = summarise(bs[s])
            row.update({f"{s}_{sch}_lo": lo, f"{s}_{sch}_hi": hi, f"{s}_{sch}_se": se, f"{s}_{sch}_nanfrac": nanf})
        row[f"seed_{sch}"] = seed
    row["boot"] = boot
    logger.info("== %s: lesions %d readers %d readings %d errors %d; lesions with >=1 / >=2 errors %d / %d; "
                "readers with >=1 error %d", name, I, J, row["n_resp"], row["n_err"], row["items_with_err"],
                row["items_with_ge2_err"], row["persons_with_err"])
    logger.info("   errors per lesion: %s; errors per reader: %s", dist(k_i), dist(k_j))
    return row


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows (union of keys, first-seen order); floats with 10 significant digits."""
    fields: list[str] = []
    for r in rows:
        fields += [x for x in r if x not in fields]
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        for r in rows:
            wr.writerow({x: (f"{v:.10g}" if isinstance(v, float) else v) for x, v in r.items()})


def summary(rows: list[dict[str, object]]) -> None:
    """Log the human-readable table."""
    def iv(r: dict[str, object], s: str, sch: str, d: int = 3) -> str:
        return f"[{r[f'{s}_{sch}_lo']:.{d}f},{r[f'{s}_{sch}_hi']:.{d}f}]"

    logger.info("== table: 95%% percentile intervals; I = lesions only, P = readers only, 2 = two-way (B=%d)",
                rows[0]["boot"])
    for r in rows:
        m = r["mode"]
        logger.info("%s  p %.4f I %s 2 %s", m, r["p"], iv(r, "p", "items", 4), iv(r, "p", "twoway", 4))
        for s in ("c2", "c3", "rho", "rho_person", "c2_pool", "rho_pool", "ratio"):
            logger.info("%s  %-10s %.4f  I %-18s P %-18s 2 %-18s", m, s, r[s], iv(r, s, "items"),
                        iv(r, s, "persons"), iv(r, s, "twoway"))
        logger.info("%s  E3 obs %.5f chain p c2^2 %.5f indep p^3 %.5f; ratio obs/chain %.3f I %s 2 %s", m, r["E3"],
                    r["chain"], r["p"] ** 3, r["ratio"], iv(r, "ratio", "items"), iv(r, "ratio", "twoway"))
        logger.info("%s  nan share of draws (rho, rho_person, two-way) %.3f %.3f", m, r["rho_twoway_nanfrac"],
                    r["rho_person_twoway_nanfrac"])


def main() -> None:
    """Load the sheet, estimate both error modes, write derm_r1.csv and derm.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "derm.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    t0 = time.time()
    logger.info("r1_derm.py; python %s; numpy %s; openpyxl %s; boot %d; %s", sys.version.split()[0], np.__version__,
                openpyxl.__version__, args.boot, time.strftime("%Y-%m-%d %H:%M:%S"))
    D, truth = load(args.data)
    checks: list[str] = []
    rows = []
    for name, t, err_dec in MODES:
        sel = truth == t
        X = np.ones((int(sel.sum()), D.shape[1]))
        Y = (D[sel] == err_dec).astype(float)
        rows.append(mode_row(name, X, Y, args.boot, checks))
    write_csv(args.out / "derm_r1.csv", rows)
    summary(rows)
    n_bad = sum(x.startswith("BAD") for x in checks)
    logger.info("== checks (%d, %d BAD)", len(checks), n_bad)
    for x in checks:
        logger.info("  %s", x)
    logger.info("wrote derm_r1.csv (%d rows); done in %.1f s", len(rows), time.time() - t0)
    if n_bad:
        raise SystemExit(f"{n_bad} checks failed")


if __name__ == "__main__":
    main()
