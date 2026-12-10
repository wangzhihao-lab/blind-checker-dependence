"""Published counts at lower error rates, folded into c2 = P(second person repeats the error | first erred).

Input: ``published_lowp_counts.csv`` (long table: source, item, value, where, note), transcribed from the
originals; plus ``published_r1.csv`` (the two firearms false-elimination rows with a different second
examiner) and, for the constant-dispersion comparison, the four forensic miss pools via ``numbers_map``.
Throughout rho = (c2 - p) / (1 - p).

* Kawado et al. 2003 (full text, Tables 1 and 2): p = errors / fields; x = errors - fields keyed correctly
  at the second entry (checked against round(errors x (1 - detection rate))), c2 = x / errors with a Clopper-Pearson 95% interval, rho and its ends from c2's ends; c2 / p
  (zero dependence underestimates by this factor), (p + (1 - p)/7) / c2 (moderate over measured),
  c2 / (p + 0.05 (1 - p)) (low dependence underestimates by this factor); for the other-person cell also
  the lognormal error factor (A2 = c2/p = 1 + CV^2, sigma^2 = ln A2, EF = exp(1.645 sigma)) and 1/c2.
* Harris & French 1980: lower bound only. Positions where two of the three blind coders gave the same
  wrong code and the expert agreed only with the third: c2 >= n / (3 N p) (three coder pairs per position);
  underlying cause the same with n = round(455 x 16.48%).
* SACADA totals (Groth 2018): every TOE taken as done by nbar = crew-TOEs / TOEs crews. Ordered pairs of
  UNSAT crews on the same TOE >= 2 (UNSAT - TOEs with UNSAT) (the extra UNSATs spread one per TOE);
  independence expects TOEs nbar (nbar - 1) p^2; c2 >= pairs / (UNSAT (nbar - 1)). Upper bound: the extra
  UNSATs packed onto as few TOEs as possible, at most round(nbar) - 1 extra per TOE. Sensitivity: the lower
  bound if the TOEs with errors were done by 14, 16 or 20 crews (p unchanged).
* HRA empirical study (OSTI 1326362, Tables 1a, 1b): moment estimate over 12 events, each weighted equally,
  p = mean k/n, E2 = mean k(k-1)/(n(n-1)), c2 = E2/p; 95% percentile interval from 4000 resamples of the
  events (seed zlib.crc32 of 'r1_published_lowp|hfe'); resamples with p = 0 or p = 1 are skipped and counted.
* Summary rows: min and max over the five values (two firearms rows, Kawado other person, SACADA lower
  bound, Harris & French lower bound) of rho, of c2/p and of p; the four forensic miss pools' kappa = c2/p
  carried to the Kawado and SACADA p, rho = (kappa - 1) p / (1 - p).

Output ``published_lowp.csv``: source, quantity, value, lo, hi, kind (estimate / lower_bound / upper_bound /
count), note. Log: the same numbers with their arithmetic, and the check values.

Run (from ``spike/``):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 --with scipy==1.18.1 python -I r1_published_lowp.py --counts ../data/published/published_lowp_counts.csv --pairs published_r1.csv --root .. --out published_lowp.csv --log published_lowp.log --boot 4000'
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import csv
import logging
import math
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numbers_map as nm

LOG = logging.getLogger(__name__)

KAW, HF, SAC, HFE, SUM = "Kawado 2003", "Harris & French 1980", "Groth 2018", "HRA empirical study (OSTI 1326362)", \
    "summary"
FIREARMS = "Monson 2023"
SENS_CREWS = (14, 16, 20)
Z95 = 1.645
FIELDS = ["source", "quantity", "value", "lo", "hi", "kind", "note"]


def rho_of(c2: float, p: float) -> float:
    """THERP-form coefficient from c2 and p."""
    return (c2 - p) / (1.0 - p)


@dataclass
class Out:
    """Collector of output rows."""

    rows: list[dict[str, object]] = field(default_factory=list)

    def add(self, source: str, quantity: str, value: float, kind: str = "estimate", lo: float = math.nan,
            hi: float = math.nan, note: str = "") -> None:
        """Append one row and log it."""
        self.rows.append({"source": source, "quantity": quantity, "value": value, "lo": lo, "hi": hi, "kind": kind,
                          "note": note})
        ci = f" ({lo:.6g}, {hi:.6g})" if math.isfinite(lo) else ""
        LOG.info("  %-32s %-11s %.6g%s%s", quantity, kind, value, ci, f"  [{note}]" if note else "")

    def get(self, source: str, quantity: str) -> float:
        """Value of a row already added."""
        hits = [r for r in self.rows if r["source"] == source and r["quantity"] == quantity]
        if len(hits) != 1:
            raise LookupError(f"{source}/{quantity}: {len(hits)} rows")
        return float(hits[0]["value"])  # type: ignore[arg-type]


def load_counts(path: Path) -> dict[tuple[str, str], float]:
    """Read the transcribed counts: (source, item) -> value; log those not verified on a local original."""
    out: dict[tuple[str, str], float] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key = (r["source"], r["item"])
            if key in out:
                raise ValueError(f"duplicate {key}")
            out[key] = float(r["value"])
            if "not verified" in r["note"]:
                LOG.info("not verified on a local original: %s / %s = %s", r["source"], r["item"], r["value"])
    return out


def clopper_pearson(x: int, n: int) -> tuple[float, float]:
    """Exact two-sided 95% interval for a binomial proportion."""
    lo = 0.0 if x == 0 else float(stats.beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(stats.beta.ppf(0.975, x + 1, n - x))
    return lo, hi


def kawado(c: dict[tuple[str, str], float], out: Out) -> None:
    """Double data entry by another / the same person (counts of Tables 1 and 2 of the full text)."""
    LOG.info("\n== Kawado et al. 2003 (full text, Tables 1 and 2) ==")
    note = ("counts of Table 2; first-entry errors are those revealed by any of four verification passes, "
            "so c2 and rho are lower bounds")
    nf, ne = int(c[(KAW, "n_fields")]), int(c[(KAW, "n_errors_single")])
    p = ne / nf
    out.add(KAW, "n_fields", nf, "count")
    out.add(KAW, "n_errors", ne, "count")
    out.add(KAW, "p", p, note=f"{ne}/{nf}")
    out.add(KAW, "n_forms", int(c[(KAW, "n_forms")]), "count")
    out.add(KAW, "n_fields_per_form", int(c[(KAW, "n_fields_per_form")]), "count")
    if int(c[(KAW, "n_forms")]) * int(c[(KAW, "n_fields_per_form")]) != nf:
        raise ValueError("Kawado 2003: forms x fields per form differs from the number of fields")
    for cell in ("other", "same"):
        det = c[(KAW, f"detect_{cell}")]
        ncorrect = int(c[(KAW, f"n_correct_{cell}")])
        x = ne - ncorrect
        if x != round(ne * (1.0 - det)):
            raise ValueError(f"Kawado 2003 {cell}: count {x} does not match the printed detection rate {det}")
        out.add(KAW, f"{cell}.ncorrect", ncorrect, "count", note="fields keyed correctly at the second entry")
        c2 = x / ne
        lo, hi = clopper_pearson(x, ne)
        out.add(KAW, f"{cell}.detect", det, note="printed detection rate")
        out.add(KAW, f"{cell}.nmissed", x, "count", note=f"{ne} - {ncorrect}")
        out.add(KAW, f"{cell}.c2", c2, lo=lo, hi=hi, note=f"{x}/{ne}; Clopper-Pearson 95%; {note}")
        out.add(KAW, f"{cell}.rho", rho_of(c2, p), lo=rho_of(lo, p), hi=rho_of(hi, p),
                note="(c2 - p)/(1 - p); ends from c2's ends")
        if cell == "other":
            a2 = c2 / p
            out.add(KAW, "other.zero_under", a2, note="c2 / p")
            out.add(KAW, "other.mod_ratio", (p + (1 - p) / 7) / c2, note="(p + (1 - p)/7) / c2")
            out.add(KAW, "other.low_under", c2 / (p + 0.05 * (1 - p)), note="c2 / (p + 0.05 (1 - p))")
            out.add(KAW, "other.ef", math.exp(Z95 * math.sqrt(math.log(a2))),
                    note="A2 = c2/p = 1 + rho(1-p)/p; EF = exp(1.645 sqrt(ln A2))")
            out.add(KAW, "other.gain", 1.0 / c2, note="1 / c2")


def harris_french(c: dict[tuple[str, str], float], out: Out) -> None:
    """Three blind coders and an independent expert: lower bounds on c2."""
    LOG.info("\n== Harris & French 1980 (lower bounds only) ==")
    npos, p = int(c[(HF, "n_positions")]), c[(HF, "p_production")]
    parts = [int(c[(HF, f"n_same_wrong_good{i}")]) for i in range(3)]
    nsame = sum(parts)
    chk = round(c[(HF, "n_aab")] * c[(HF, "aab_expert_minority_only")])
    LOG.info("  Table K rows %s sum to %d; Table G/H 2556 x 17.57%% = %d", parts, nsame, chk)
    if nsame != chk:
        raise SystemExit("Harris & French: Table K sum differs from 2556 x 17.57%")
    out.add(HF, "n_positions", npos, "count")
    out.add(HF, "p", p, note="production coder, condition codes")
    out.add(HF, "n_same_wrong", nsame, "count", note="Table K: 123 + 172 + 154")
    c2 = nsame / (3 * npos * p)
    out.add(HF, "c2", c2, "lower_bound", note=f"{nsame} / (3 x {npos} x {p})")
    out.add(HF, "rho", rho_of(c2, p), "lower_bound")
    out.add(HF, "zero_under", c2 / p, "lower_bound", note="c2 / p")
    nerr, nmiss = int(c[(HF, "n_errors_production")]), int(c[(HF, "dep_missed")])
    out.add(HF, "n_errors", nerr, "count")
    out.add(HF, "dep.nmissed", nmiss, "count", note="dependent verifier, sees the first coder's codes")
    out.add(HF, "dep.missed", nmiss / nerr, note=f"{nmiss}/{nerr}; printed {c[(HF, 'dep_missed_share')]}")
    nrec, up = int(c[(HF, "uc_n_records")]), c[(HF, "uc_p")]
    nuc = round(c[(HF, "uc_n_aab")] * c[(HF, "uc_aab_expert_minority_only")])
    c2u = nuc / (3 * nrec * up)
    out.add(HF, "uc.n_records", nrec, "count")
    out.add(HF, "uc.p", up, note="underlying cause, each-cause level")
    out.add(HF, "uc.n_same_wrong", nuc, "count", note="round(455 x 16.48%)")
    out.add(HF, "uc.c2", c2u, "lower_bound", note=f"{nuc} / (3 x {nrec} x {up})")
    out.add(HF, "uc.rho", rho_of(c2u, up), "lower_bound")


def pack_pairs(extra: int, n_toe_err: int, cap: int) -> int:
    """Largest sum of k(k-1) when `extra` errors beyond one per TOE are packed, at most `cap` extra per TOE.

    Raises:
        ValueError: if the extra errors cannot be placed.
    """
    if extra > n_toe_err * cap:
        raise ValueError("extra errors do not fit")
    full, rest = divmod(extra, cap)
    total = full * (cap + 1) * cap
    if rest:
        total += (rest + 1) * rest
    return total


def sacada(c: dict[tuple[str, str], float], out: Out) -> None:
    """Bounds on c2 from the SACADA totals."""
    LOG.info("\n== SACADA totals (Groth 2018, Section 2.2) ==")
    ntoe, ncrew = int(c[(SAC, "n_toe")]), int(c[(SAC, "n_crew_toe")])
    nun, ntun = int(c[(SAC, "n_unsat")]), int(c[(SAC, "n_toe_unsat")])
    p = nun / ncrew
    nbar = ncrew / ntoe
    for q in ("n_toe", "n_crew_toe", "n_unsat", "n_toe_unsat", "n_satdelta", "n_toe_satdelta"):
        out.add(SAC, q, c[(SAC, q)], "count")
    out.add(SAC, "p", p, note=f"{nun}/{ncrew}")
    out.add(SAC, "crews", nbar, note=f"{ncrew}/{ntoe} (text: 'on average ... 12 crews')")
    extra = nun - ntun
    pairs_lb = 2 * extra
    indep = ntoe * nbar * (nbar - 1) * p * p
    out.add(SAC, "pairs", pairs_lb, "lower_bound", note=f"2 x ({nun} - {ntun}); extra UNSATs one per TOE")
    out.add(SAC, "pairs_indep", indep, note="TOEs x nbar (nbar - 1) p^2")
    out.add(SAC, "pairs_ratio", pairs_lb / indep, "lower_bound")
    denom = nun * (nbar - 1)
    c2_lb = pairs_lb / denom
    cap = round(nbar) - 1
    pairs_ub = pack_pairs(extra, ntun, cap)
    c2_ub = pairs_ub / denom
    out.add(SAC, "c2", c2_lb, "lower_bound", note=f"{pairs_lb} / ({nun} x (nbar - 1))")
    out.add(SAC, "pairs_packed", pairs_ub, "upper_bound",
            note=f"{extra} extra UNSATs packed, at most {cap} extra per TOE")
    out.add(SAC, "c2", c2_ub, "upper_bound", note=f"{pairs_ub} / ({nun} x (nbar - 1))")
    out.add(SAC, "rho", rho_of(c2_lb, p), "lower_bound")
    out.add(SAC, "rho", rho_of(c2_ub, p), "upper_bound")
    out.add(SAC, "zero_under", c2_lb / p, "lower_bound", note="c2 / p")
    for n in SENS_CREWS:
        c2n = pairs_lb / (nun * (n - 1))
        out.add(SAC, f"c2.n{n}", c2n, "lower_bound", note=f"sensitivity: TOEs with errors done by {n} crews")
        out.add(SAC, f"rho.n{n}", rho_of(c2n, p), "lower_bound", note=f"sensitivity, {n} crews")


def hfe_events(c: dict[tuple[str, str], float]) -> list[tuple[str, int, int]]:
    """(event, failures, observations) for the 12 events, in input order."""
    out = []
    for (src, item), v in c.items():
        m = re.fullmatch(r"(.+) n_obs", item)
        if src == HFE and m:
            out.append((m.group(1), int(c[(src, f"{m.group(1)} failures")]), int(v)))
    return out


def hfe_moments(k: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Event-weighted p and E2 along the last axis."""
    return (k / n).mean(axis=-1), (k * (k - 1) / (n * (n - 1))).mean(axis=-1)


def hfe(c: dict[tuple[str, str], float], out: Out, boot: int) -> None:
    """Moment estimate over the crew-by-HFE failure counts."""
    LOG.info("\n== HRA empirical study, Tables 1a and 1b (12 events) ==")
    ev = hfe_events(c)
    k = np.asarray([e[1] for e in ev], float)
    n = np.asarray([e[2] for e in ev], float)
    LOG.info("  events: %s", ", ".join(f"{e[0]} {e[1]}/{e[2]}" for e in ev))
    p, e2 = (float(v) for v in hfe_moments(k, n))
    c2 = e2 / p
    seed = zlib.crc32(b"r1_published_lowp|hfe") % 2**32
    idx = np.random.default_rng(seed).integers(0, len(k), size=(boot, len(k)))
    bp, be2 = hfe_moments(k[idx], n[idx])
    ok = (bp > 0) & (bp < 1)
    bc2 = be2[ok] / bp[ok]
    brho = (bc2 - bp[ok]) / (1 - bp[ok])
    note = f"event bootstrap {boot}, seed {seed}, skipped {int((~ok).sum())} (p = 0 or 1)"
    out.add(HFE, "n_events", len(k), "count")
    out.add(HFE, "ncrews.min", float(n.min()), "count", note="smallest number of observations")
    out.add(HFE, "ncrews.max", float(n.max()), "count", note="largest number of observations")
    out.add(HFE, "p", p, note="mean k/n")
    out.add(HFE, "c2", c2, lo=float(np.percentile(bc2, 2.5)), hi=float(np.percentile(bc2, 97.5)), note=note)
    out.add(HFE, "rho", rho_of(c2, p), lo=float(np.percentile(brho, 2.5)), hi=float(np.percentile(brho, 97.5)),
            note=note)


def firearms(path: Path) -> list[dict[str, str]]:
    """The two firearms false-elimination rows with a different second examiner."""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["source"] == FIREARMS and r["pairing"] == "different"
                and r["error_mode"].startswith("false elimination")]
    if len(rows) != 2:
        raise SystemExit(f"{path}: {len(rows)} firearms false-elimination rows, expected 2")
    return rows


def summary(out: Out, pairs: Path, root: Path) -> None:
    """Ranges over the five low-p values and the constant-dispersion carry-over."""
    LOG.info("\n== Summary over five values: firearms x2, Kawado other person, SACADA and Harris & French bounds ==")
    five: list[tuple[str, float, float, float]] = []  # (label, p, c2, rho)
    for r in firearms(pairs):
        five.append((r["domain"], float(r["p"]), float(r["c"]), float(r["rho"])))
        out.add(FIREARMS, f"{r['domain']}.p", float(r["p"]), note="published_r1.csv, different, false elimination")
    five.append(("Kawado other", out.get(KAW, "p"), out.get(KAW, "other.c2"), out.get(KAW, "other.rho")))
    for src in (SAC, HF):
        lb = [r for r in out.rows if r["source"] == src and r["quantity"] == "c2" and r["kind"] == "lower_bound"]
        c2 = float(lb[0]["value"])  # type: ignore[arg-type]
        p = out.get(src, "p")
        five.append((f"{src} lower bound", p, c2, rho_of(c2, p)))
    for lab, p, c2, rho in five:
        LOG.info("  %-36s p %.5f  c2 %.4f  rho %.4f  c2/p %.2f", lab, p, c2, rho, c2 / p)
    labels = "; ".join(f[0] for f in five)
    for q, vals in (("rho", [f[3] for f in five]), ("zero_under", [f[2] / f[1] for f in five]),
                    ("p", [f[1] for f in five])):
        out.add(SUM, f"{q}.min", min(vals), note=labels)
        out.add(SUM, f"{q}.max", max(vals), note=labels)
    src = nm.Sources(root)
    pools = nm.Pools(src)
    kappas = [pools._tw(code, "c2") / pools.p(code) for code in nm.FORENSIC_MISS]
    LOG.info("  kappa = c2/p of %s: %s", ", ".join(nm.FORENSIC_MISS), ", ".join(f"{k:.3f}" for k in kappas))
    for name, p in (("cdisp", out.get(KAW, "p")), ("cdisp.sacada", out.get(SAC, "p"))):
        for which, kap in (("min", min(kappas)), ("max", max(kappas))):
            out.add(SUM, f"{name}.rho.{which}", (kap - 1) * p / (1 - p),
                    note=f"(kappa_{which} - 1) p / (1 - p), p = {p:.6f}")


def main() -> None:
    """Compute every quantity, write the csv and the log."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--counts", type=Path, required=True, help="published_lowp_counts.csv")
    ap.add_argument("--pairs", type=Path, required=True, help="published_r1.csv")
    ap.add_argument("--root", type=Path, required=True, help="project root (for the forensic pools)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(args.log, mode="w", encoding="utf-8"), logging.StreamHandler()])
    counts = load_counts(args.counts)
    out = Out()
    kawado(counts, out)
    harris_french(counts, out)
    sacada(counts, out)
    hfe(counts, out, args.boot)
    summary(out, args.pairs, args.root.resolve())
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in out.rows:
            w.writerow({k: (f"{v:.8g}" if isinstance(v, float) and math.isfinite(v) else
                            ("" if isinstance(v, float) else v)) for k, v in r.items()})
    LOG.info("\n== Check values ==")
    checks = [("SACADA ordered pairs >= 120", out.get(SAC, "pairs") == 120),
              ("SACADA independence 18.6", round(out.get(SAC, "pairs_indep"), 1) == 18.6),
              ("HFE rho 0.578", round(out.get(HFE, "rho"), 3) == 0.578)]
    sac_c2 = [float(r["value"]) for r in out.rows if r["source"] == SAC and r["quantity"] == "c2"]  # type: ignore
    sac_rho = [float(r["value"]) for r in out.rows if r["source"] == SAC and r["quantity"] == "rho"]  # type: ignore
    checks += [("SACADA c2 0.052-0.296", [round(v, 3) for v in sac_c2] == [0.052, 0.296]),
               ("SACADA rho 0.044-0.291", [round(v, 3) for v in sac_rho] == [0.044, 0.291])]
    for name, ok in checks:
        LOG.info("  %-28s %s", name, "OK" if ok else "DIFFERS")
    if not all(ok for _, ok in checks):
        raise SystemExit("check values differ")


if __name__ == "__main__":
    main()
