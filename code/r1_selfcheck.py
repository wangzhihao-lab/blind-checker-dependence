"""Does the same examiner, months later, repeat his own false exclusion more or less often than another examiner?

Data: Ulery et al. 2012 (PLoS ONE 7(3):e32800) test-retest table (osf_rr/Test_Retest.txt) and the 2011 initial
test (fbi_testresponses.txt, loaded with r1_dependence.load_fbi). Steps:
  1. reproduce 68/226 (FalseNeg), 29/105 (FalseNeg_M = Multi42) and 0 of 4 repeated false identifications
     (FalsePos) directly from the Dataset labels; check every retest row's initial answer against the 2011 file;
     model-free analogues of the reproducibility in that paper's Table 7 (19.2%, 94.5%) among the 72 retest participants.
  2. error event e = (examiner j, mated pair i) with an initial exclusion that was reassigned to j.
     s_e = 1 if j excluded again at retest; o_e = (k_i - 1)/(n_i - 1) = share of the other examiners of pair i
     (initial test, all answers incl. inconclusive and no value = PRES) who also excluded; others = all 169 or
     only the 72 retest participants. Policy B: s = retest not an identification, o = others not identifying.
  3. rho = (c - p)/(1 - p) with c = mean(s) or mean(o); p = item-equal initial false-exclusion rate of all 169
     (items with n_i >= 3, = 0.053595 as in twoway_r1.csv fbi/FE/PRES) or the pooled PRES rate of the 72.
  4. control: RandomMates events (pairs j did not exclude initially): retest exclusion rate, the others' rate, and
     a mix-corrected retest false-exclusion rate of the 72 (per examiner f_j s_j + (1 - f_j) r_j) vs the initial one.
  5. FalsePos events: counts only.
Intervals: 95% percentile, B two-way bootstrap draws (latent clusters = digits 1-3 of Pair_ID, as in r1_twoway, and
examiners resampled independently; event weight w_cluster(i) * v_j; the others of an event exclude j's copies).
Seed zlib.crc32("r1_selfcheck|twoway") % 2**32. No examiner ids are written anywhere.

Run (from this directory):
/bin/bash -c 'uv run --no-project \
  --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with openpyxl==3.1.5 python -I r1_selfcheck.py \
  --retest ../data/external/latent2011/osf_rr/Test_Retest.txt \
  --fbi ../data/external/latent2011/fbi_testresponses.txt --out . --boot 2000'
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
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # our own code directory (python -I drops it)
import r1_dependence as rd

logger = logging.getLogger(__name__)
CATS = ("ID", "EXC", "INC", "NV")
RETEST_CAT = {"Individualization": "ID", "Exclusion": "EXC", "Inconclusive": "INC", "Latent No Value": "NV"}
GROUPS = ("FalseNeg", "FalseNeg_M", "RandomMates", "ExtraMates")


def load_retest(path: Path) -> list[dict[str, str]]:
    """Test-retest rows with Comp_Initial / Comp_Retest mapped to ID, EXC, INC, NV.

    Args:
        path: Test_Retest.txt (tab separated).
    Returns:
        One dict per row with keys ds, ex, pid, mating, ini, ret.
    Raises:
        ValueError: on an unknown comparison value.
    """
    out = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            try:
                ini, ret = RETEST_CAT[r["Comp_Initial"]], RETEST_CAT[r["Comp_Retest"]]
            except KeyError as exc:
                raise ValueError(f"unknown comparison value {exc}") from exc
            out.append({"ds": r["Dataset"], "ex": r["Examiner_ID"], "pid": r["Pair_ID"], "mating": r["Mating"],
                        "ini": ini, "ret": ret})
    return out


def pct(x: np.ndarray) -> tuple[float, float]:
    """95% percentile interval over finite draws."""
    ok = np.isfinite(x)
    lo, hi = np.percentile(x[ok], [2.5, 97.5])
    return float(lo), float(hi)


class Design:
    """Mated-pair x examiner matrices of the initial test and the retest events indexed into them."""

    def __init__(self, fbi: rd.Items, rows: list[dict[str, str]], e72: set[str]) -> None:
        """Build matrices (all mated pairs, PRES) and event index arrays per Dataset group."""
        self.pids = sorted(p for p, v in fbi.items() if v[1] == 1)
        exs = sorted({ex for p in self.pids for ex, _ in fbi[p][2]})
        self.ix = {p: i for i, p in enumerate(self.pids)}
        self.jx = {e: j for j, e in enumerate(exs)}
        I, J = len(self.pids), len(exs)
        self.X = np.zeros((I, J))
        self.Y = {g: np.zeros((I, J)) for g in CATS}
        for p in self.pids:
            for ex, cat in fbi[p][2]:
                self.X[self.ix[p], self.jx[ex]] = 1.0
                self.Y[cat][self.ix[p], self.jx[ex]] = 1.0
        self.notid = self.X - self.Y["ID"]
        _, self.cl = np.unique(np.array([p[1:4] for p in self.pids]), return_inverse=True)
        self.ncl = int(self.cl.max()) + 1
        self.m72 = np.array([e in e72 for e in exs])
        self.ev: dict[str, dict[str, np.ndarray]] = {}
        for g in GROUPS:
            sel = [r for r in rows if r["ds"] == g]
            self.ev[g] = {"i": np.array([self.ix[r["pid"]] for r in sel]),
                          "j": np.array([self.jx[r["ex"]] for r in sel]),
                          "ret": np.array([r["ret"] for r in sel]), "ini": np.array([r["ini"] for r in sel])}

    def weights(self, B: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Two-way bootstrap weights: items (B, I) via whole latent clusters, examiners (B, J)."""
        W = rng.multinomial(self.ncl, np.full(self.ncl, 1 / self.ncl), size=B).astype(float)[:, self.cl]
        J = self.X.shape[1]
        V = rng.multinomial(J, np.full(J, 1 / J), size=B).astype(float)
        return W, V

    def others(self, g: str, Ym: np.ndarray, pool: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Share of the other (pool) examiners of each event's pair with Ym = 1; returns (o, valid), shape (B, E)."""
        e = self.ev[g]
        Xp, Yp = self.X * pool, Ym * pool
        n = (V @ Xp.T)[:, e["i"]] - V[:, e["j"]] * Xp[e["i"], e["j"]]
        k = (V @ Yp.T)[:, e["i"]] - V[:, e["j"]] * Yp[e["i"], e["j"]]
        ok = n > 0.5
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(ok, k / np.where(ok, n, 1.0), 0.0), ok

    def base_p(self, W: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
        """p169: item-equal mean k/n over pairs with n_i >= 3 (all 169); p72: pooled PRES rate of the 72."""
        keep = self.X.sum(axis=1) >= 3
        n, k = V @ self.X.T, V @ self.Y["EXC"].T
        ok = (n > 0.5) & keep[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = np.where(ok, k / np.where(ok, n, 1.0), 0.0)
            p169 = (W * ok * t1).sum(axis=1) / (W * ok).sum(axis=1)
            V72 = V * self.m72
            p72 = (W * (V72 @ self.Y["EXC"].T)).sum(axis=1) / (W * (V72 @ self.X.T)).sum(axis=1)
        return {"p169": p169, "p72": p72}

    def mix_corrected(self, W: np.ndarray, V: np.ndarray) -> dict[str, np.ndarray]:
        """Initial vs mix-corrected retest false-exclusion rate (PRES) of the 72 retest participants.

        Per examiner j: f_j initial exclusion share on mated pairs, s_j repeat rate on his FalseNeg events, r_j new
        exclusion rate on his RandomMates events (pooled s or r when j has no such event in the draw).
        """
        nj, kj = W @ self.X, W @ self.Y["EXC"]  # (B, J)
        out = {}
        for g, tag in (("FalseNeg", "s"), ("RandomMates", "r")):
            e = self.ev[g]
            y = (e["ret"] == "EXC") * 1.0
            wi = W[:, e["i"]]
            num, den = np.zeros_like(nj), np.zeros_like(nj)
            for b in range(W.shape[0]):
                num[b] = np.bincount(e["j"], weights=wi[b] * y, minlength=nj.shape[1])
                den[b] = np.bincount(e["j"], weights=wi[b], minlength=nj.shape[1])
            vj = V[:, e["j"]]
            pooled = (vj * wi * y).sum(axis=1) / (vj * wi).sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[tag] = np.where(den > 0, num / np.where(den > 0, den, 1.0), pooled[:, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(nj > 0, kj / np.where(nj > 0, nj, 1.0), 0.0)
        a = V * self.m72 * nj
        p1 = (a * f).sum(axis=1) / a.sum(axis=1)
        p2 = (a * (f * out["s"] + (1 - f) * out["r"])).sum(axis=1) / a.sum(axis=1)
        return {"initial": p1, "retest_mixcorr": p2, "diff": p2 - p1}


def event_stats(d: Design, g: str, W: np.ndarray, V: np.ndarray, p: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Self vs other means, differences and rho for one event group; arrays of shape (B,)."""
    e = d.ev[g]
    w = W[:, e["i"]] * V[:, e["j"]]
    out: dict[str, np.ndarray] = {}
    every = np.ones(d.X.shape[1], dtype=bool)
    for pol, ym, s in (("A", d.Y["EXC"], (e["ret"] == "EXC") * 1.0), ("B", d.notid, (e["ret"] != "ID") * 1.0)):
        for pname, pool in (("169", every), ("72", d.m72)):
            o, ok = d.others(g, ym, pool, V)
            wv = w * ok
            sw = wv.sum(axis=1)
            ms, mo = (wv * s).sum(axis=1) / sw, (wv * o).sum(axis=1) / sw
            out[f"{pol}_self_{pname}set"], out[f"{pol}_other{pname}"] = ms, mo
            out[f"{pol}_diff_self_minus_other{pname}"] = ms - mo
    for pk in ("p169", "p72"):
        pp = p[pk]
        out[f"rho_self_{pk}"] = (out["A_self_169set"] - pp) / (1 - pp)
        for pname in ("169", "72"):
            out[f"rho_other{pname}_{pk}"] = (out[f"A_other{pname}"] - pp) / (1 - pp)
    return out


def reproduce(d: Design, rows: list[dict[str, str]], fbi: rd.Items, e72: set[str], m42: set[str]) -> list[str]:
    """Step 1 checks; returns lines for the summary."""
    lines = []
    for g, ref in (("FalseNeg", (68, 226)), ("FalseNeg_M", (29, 105))):
        sel = [r for r in rows if r["ds"] == g]
        k = sum(r["ret"] == "EXC" for r in sel)
        ok = (k, len(sel)) == ref and all(r["ini"] == "EXC" and r["mating"] == "Mates" for r in sel)
        dist = Counter(r["ret"] for r in sel)
        lines.append(f"{g}: repeated {k}/{len(sel)} = {k / len(sel):.4f} (paper {ref[0]}/{ref[1]}) -> "
                     f"{'MATCH' if ok else 'MISMATCH'}; retest ID {dist['ID']} INC {dist['INC']} NV {dist['NV']}; "
                     f"{len({r['pid'] for r in sel})} pairs, {len({r['ex'] for r in sel})} examiners")
    fp = [r for r in rows if r["ds"] == "FalsePos"]
    lines.append(f"FalsePos: {len(fp)} events ({sum(r['ex'] in e72 for r in fp)} by the 72, "
                 f"{sum(r['ex'] not in e72 for r in fp)} by others = Multi42), repeated {sum(r['ret'] == 'ID' for r in fp)} "
                 f"(paper 0 of 4) -> {'MATCH' if len(fp) == 4 and not any(r['ret'] == 'ID' for r in fp) else 'MISMATCH'}")
    ans = {(ex, p): c for p, (_, _, lst) in fbi.items() for ex, c in lst}
    miss = sum((r["ex"], r["pid"]) not in ans for r in rows)
    diff = Counter(r["ds"] for r in rows if (r["ex"], r["pid"]) in ans and ans[(r["ex"], r["pid"])] != r["ini"])
    lines.append(f"initial answers of all {len(rows)} retest rows vs fbi_testresponses: {miss} not found, "
                 f"{sum(diff.values())} differ {dict(diff) or ''}")
    # analogues of Table 7 of Ulery et al. 2012 among the 72 (PRES, item-equal moments, mated pairs with n_i >= 2 among the 72)
    n = (d.X * d.m72).sum(axis=1)
    k = (d.Y["EXC"] * d.m72).sum(axis=1)
    m = n >= 2
    t1, t2 = k[m] / n[m], k[m] * (k[m] - 1) / (n[m] * (n[m] - 1))
    u2 = (n[m] - k[m]) * (n[m] - k[m] - 1) / (n[m] * (n[m] - 1))
    lines.append(f"Table 7 reproducibility analogue (72 only, item-equal, {int(m.sum())} pairs): "
                 f"P(other excl | first excl) = {t2.mean() / t1.mean():.4f} (paper beta-binomial 0.192, 90% 0.151-0.243); "
                 f"P(other not excl | first not excl) = {u2.mean() / (1 - t1).mean():.4f} (paper 0.945)")
    comp = (d.X * d.m72).sum() - (d.Y["NV"] * d.m72).sum()
    lines.append(f"72 initial pooled false-exclusion rate: PRES {k.sum() / n.sum():.4f} ({int(k.sum())}/{int(n.sum())}); "
                 f"COMP {k.sum() / comp:.4f} (paper FNR_CMP 8.8%)")
    lines.append(f"retest examiners: main retest (RandomMates+RandomNonMates) {len(e72)}, FalseNeg_M {len(m42)}, "
                 f"overlap {len(e72 & m42)}; FalseNeg examiners all in the 72: "
                 f"{all(r['ex'] in e72 for r in rows if r['ds'] == 'FalseNeg')}")
    return lines


def main() -> None:
    """Run all steps, write selfcheck_r1.csv and selfcheck.log."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--retest", "--fbi", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.out / "selfcheck.log", mode="w"), logging.StreamHandler()])
    t0 = time.time()
    logger.info("r1_selfcheck.py; numpy %s; boot %d; %s; load average %s", np.__version__, args.boot,
                time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(f"{x:.2f}" for x in os.getloadavg()))
    rows = load_retest(args.retest)
    logger.info("retest rows %d: %s", len(rows), dict(Counter(r["ds"] for r in rows)))
    fbi = rd.load_fbi(str(args.fbi))
    e72 = {r["ex"] for r in rows if r["ds"] in ("RandomMates", "RandomNonMates")}
    m42 = {r["ex"] for r in rows if r["ds"] == "FalseNeg_M"}
    d = Design(fbi, rows, e72)
    logger.info("mated pairs %d, latent clusters %d, examiners %d (72 set: %d)", len(d.pids), d.ncl, d.X.shape[1],
                int(d.m72.sum()))
    checks = reproduce(d, rows, fbi, e72, m42)
    seed = zlib.crc32(b"r1_selfcheck|twoway") % 2**32
    rng = np.random.default_rng(seed)
    logger.info("seed zlib.crc32('r1_selfcheck|twoway') %% 2**32 = %d", seed)
    W, V = d.weights(args.boot, rng)
    W1, V1 = np.ones((1, W.shape[1])), np.ones((1, V.shape[1]))
    p_pt, p_bs = d.base_p(W1, V1), d.base_p(W, V)
    out_rows: list[dict[str, object]] = []

    def add(name: str, scope: str, n: int, pt: np.ndarray, bs: np.ndarray) -> None:
        lo, hi = pct(bs)
        out_rows.append({"name": name, "scope": scope, "n_events": n, "est": float(pt[0]), "lo": lo, "hi": hi})

    for k in ("p169", "p72"):
        add(f"base_{k}", "initial mated pairs, PRES" + (", item-equal n_i>=3" if k == "p169" else ", pooled, 72 only"),
            0, p_pt[k], p_bs[k])
    for g in ("FalseNeg", "FalseNeg_M", "RandomMates"):
        ne = len(d.ev[g]["i"])
        nv = {pn: int(d.others(g, d.Y["EXC"], pool, V1)[1].sum())
              for pn, pool in (("169", np.ones(d.X.shape[1], dtype=bool)), ("72", d.m72))}
        logger.info("%s: %d events; with >= 1 other examiner: all 169 %d, 72 only %d (the *_72set means use these)",
                    g, ne, nv["169"], nv["72"])
        pt, bs = event_stats(d, g, W1, V1, p_pt), event_stats(d, g, W, V, p_bs)
        for k in pt:
            add(k, g, ne, pt[k], bs[k])
    mc_pt, mc_bs = d.mix_corrected(W1, V1), d.mix_corrected(W, V)
    for k in mc_pt:
        add(f"falseexcl_{k}", "72 retest participants, PRES, examiner-level mix correction", 0, mc_pt[k], mc_bs[k])
    with open(args.out / "selfcheck_r1.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["name", "scope", "n_events", "est", "lo", "hi"])
        wr.writeheader()
        for r in out_rows:
            wr.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    # distributions (point only)
    every = np.ones(d.X.shape[1], dtype=bool)
    dist_lines = []
    for g in GROUPS:
        e = d.ev[g]
        c = Counter(e["ret"])
        dist_lines.append(f"{g} self retest ({len(e['i'])}): " + ", ".join(f"{x} {c[x]}" for x in CATS))
        if g == "ExtraMates":
            continue
        for pname, pool in (("169", every), ("72", d.m72)):
            sh = [float(d.others(g, d.Y[x], pool, V1)[0].mean()) for x in CATS]
            dist_lines.append(f"{g} others{pname} initial (event-averaged shares): "
                              + ", ".join(f"{x} {v:.3f}" for x, v in zip(CATS, sh)))
    fp_lines = []
    for r in [r for r in rows if r["ds"] == "FalsePos"]:
        lst = fbi[r["pid"]][2]
        oth = [c for ex, c in lst if ex != r["ex"]]
        fp_lines.append(f"FalsePos event: self initial {r['ini']} retest {r['ret']}; others initial ID "
                        f"{sum(c == 'ID' for c in oth)} of {len(oth)} (EXC {sum(c == 'EXC' for c in oth)}, "
                        f"INC {sum(c == 'INC' for c in oth)}, NV {sum(c == 'NV' for c in oth)})")
    logger.info("\n== SUMMARY ==")
    logger.info("-- reproduction checks")
    for x in checks:
        logger.info("%s", x)
    logger.info("-- estimates (point [95%% two-way bootstrap, B=%d])", args.boot)
    for r in out_rows:
        logger.info("%-34s %-12s n=%4d  %.4f [%.4f, %.4f]", r["name"], str(r["scope"])[:12], r["n_events"],
                    r["est"], r["lo"], r["hi"])
    logger.info("-- answer distributions")
    for x in dist_lines + fp_lines:
        logger.info("%s", x)
    logger.info("done in %.1f s", time.time() - t0)


if __name__ == "__main__":
    main()
