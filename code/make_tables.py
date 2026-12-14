"""Write the tabular bodies of Tables 2-8 and of the supplementary tables from the stored result files (nothing is
re-estimated).

Each output file in ``--out`` holds only ``\\begin{tabular} ... \\end{tabular}``; the table environment, caption and
label belong to the paper. Checks (29 item-side values against ``pools_summary.csv``, the worked example against its
closed forms, agreement between result files, the totals of Tables 2 and S1, and an optional LaTeX compile of every
table that measures its width against the page it is set on) are written to ``--log``; the number of checks passed by
each table is logged before the total.

Output files and the numbers of the tables in the paper (log lines use the letter or digit of the file name: ``T5a``
is tab5_contrasts, ``T5b`` tabJ_sameperson, ``T6`` tab6_example, ``T8`` tab8_levels, ``TA`` tabA_transcription, ...):
  Table 2 tab2_studies; Table 3 tab3_forensic; Table 4 tab4_inspection; Table 5 tab8_levels; Table 6 tab5_contrasts;
  Table 7 tab7_published; Table 8 tab6_example; Table S1 tabA_transcription; Table S2 tabB_coverage; Table S3
  tabG_sens5; Table S4 tabD_levelpools; Table S5 tabH_notinsp; Table S6 tabC_sizes; Table S7 tabE_decomp; Table S8
  tabF_cross; Table S9 tabJ_sameperson; Table S10 tabI_sacada.

The Have Cracks pools (Tables 2, 4, S1, S2, S8) are read from the cell matrix and the results computed on it
(nde_twoway_r1.csv, nde_twoway_cover.csv, nde_twoway_extra.csv, nde_pairs.csv, matrix_check.csv). The handwriting study
(``handwriting_r1.csv``, Hicklin et al. 2022) gives one row of Table 2 (no pool, ``none$^{b}$``) and two rows of the
block *Too rare for an interval* of Table 3 (modes FP and FN), which are checked against ``HW_POINTS`` of
``fig6_rho_vs_p.py`` (read as text). The public SACADA data (``sacada_r1.csv``) give one row of Table 7
(``sacada_t7_row``, different-person block) and Table S10 (``table_i``); the two print the same K, p, c2 and rho
(``check_sacada_t7``). J of every pool with an interval is n_persons_ge3 in Tables 3, 4 and S2.

Files read (all in ``--spike`` unless named): twoway_r1.csv, chain_twoway.csv, derm_r1.csv, review_updates.csv
(blocks B, C, D), results_r1.csv, pools_summary.csv, nde_r1.csv, nde_twoway_r1.csv, nde_twoway_cover.csv,
nde_twoway_extra.csv, nde_pairs.csv, matrix_check.csv, policy_r1.csv, selfcheck_r1.csv,
published_r1.csv, twoway_cover.csv, cover_extra.csv, policy_twoway.csv, policy_diff.csv, pool_sizes.csv
(r1_pool_sizes.py), level_score.csv and level_score.log (r1_level_score.py), published_lowp.csv
(r1_published_lowp.py), decomp.csv (r1_decomp.py), fig4_size.py (its data-set list, as text), missing.log,
derm.log, worked_example.csv and worked_example.log (r1_worked_example.py), level_pooled.csv (r1_level_pooled.py),
sens5.csv (r1_sens5.py), nde_notinsp.csv (r1_nde_notinsp.py), sacada_r1.csv (r1_sacada.py),
handwriting_r1.csv (r1_handwriting.py), fig6_rho_vs_p.py (its HW_POINTS keys, as text);
``--spencer`` (data/nde/spencer1996_table8.csv); and in ``--data`` (default ../data from --spike):
nde/havecracks_matrix.csv (counts only: no inspector code is read into the tables), nde/havecracks_rowtotals_m.csv,
nde/havecracks_coltotals_m.csv, nde/havecracks_datasets.csv, published/published_pairs.csv.

Run (from ``spike/``; add ``--compile`` to measure the widths, which compiles one LaTeX
shell per table):
  /bin/bash -c 'uv run --no-project --python cpython-3.12-macos-aarch64-none --with numpy==2.5.4 python -I make_tables.py --spike . --out ../tables'
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

LOG = logging.getLogger(__name__)
NA = "--"


# ---------------------------------------------------------------- formatting
def coef(x: float, nd: int = 3) -> str:
    """Number with ``nd`` decimals, LaTeX minus sign, no negative zero; ``--`` for NaN."""
    if x is None or math.isnan(x):
        return NA
    s = f"{x:.{nd}f}"
    if s.startswith("-"):
        return s[1:] if float(s) == 0 else "$-$" + s[1:]
    return s


def bound(x: float, nd: int = 3) -> str:
    """Interval end: like ``coef`` but a negative value that rounds to zero keeps its sign (``$-$0.000``).

    Whether an interval includes zero is read off its ends, so the sign must survive rounding
    (the lower end -0.0002 of one inspection pool would print as 0.000).
    """
    if x is None or math.isnan(x):
        return NA
    s = f"{x:.{nd}f}"
    if x < 0 and not s.startswith("-"):
        s = "-" + s
    return "$-$" + s[1:] if s.startswith("-") else s


def ci(x: float, lo: float, hi: float, nd: int = 3) -> str:
    """``0.109 (0.060, 0.169)``; negative bounds as ``$-$0.021``, also when they round to zero."""
    return f"{coef(x, nd)} ({bound(lo, nd)}, {bound(hi, nd)})"


def show(name: str) -> str:
    """Printed pool name: a label that starts with "Skin lesions" is printed as "Dermoscopy"."""
    return name.replace("Skin lesions, ", "Dermoscopy, ")


def seps(cols: list[str], sep: str) -> str:
    """Column spec with ``sep`` between columns (instead of 2 x tabcolsep) and no outer padding."""
    return "@{}" + f"@{{\\hspace{{{sep}}}}}".join(cols) + "@{}"


def pct(x: float, nd: int = 1) -> str:
    """Probability as a percentage with ``nd`` decimals (no % sign; the header carries it)."""
    return coef(100 * x, nd)


def pct_rate(x: float) -> str:
    """Error rate of Table 7 as a percentage: two decimals below 10%, one decimal from 10% up."""
    return pct(x, 2) if 100 * x < 10 else pct(x, 1)


def count(n: float) -> str:
    """Integer with thousands commas."""
    if n is None or math.isnan(n):
        return NA
    if abs(n - round(n)) > 1e-9:
        raise ValueError(f"count {n} is not an integer")
    return f"{round(n):,}"


def span(a: float, b: float) -> str:
    """``a--b`` of two counts, or one count when they are equal."""
    return count(a) if a == b else f"{count(a)}--{count(b)}"


def signed(n: int) -> str:
    """Signed integer difference: ``+50``, ``0``, ``$-$13``."""
    return f"+{n:,}" if n > 0 else ("0" if n == 0 else f"$-${-n:,}")


def rag(cell: str) -> str:
    """Ragged-right text for a ``p{}`` cell that is not in the last column."""
    return r"\raggedright " + cell


FILL = r"@{\extracolsep{\fill}}"  # after the first column of a table set at the full text width


def tabular(spec: str, head: list[str], body: list[str]) -> str:
    """The tabular body with booktabs rules; ``head`` may be empty when the body carries its own headers.

    A spec that contains ``FILL`` gives a ``tabular*`` of the text width (tables of the main text), whose italic
    block headings start flush left.

    When the first column is a ``p{}`` column, its cells are set ragged right (no extra package needed:
    the first column never ends a row).
    """
    def rag(line: str) -> str:
        return line if line.startswith(("\\", " &")) else r"\raggedright " + line

    if spec.lstrip("@{}").startswith("p{"):
        head, body = [rag(x) for x in head], [rag(x) for x in body]
    full = FILL in spec
    if full:
        body = [x.replace(r"}{l}{\textit", r"}{@{}l}{\textit") for x in body]
    env, width = ("tabular*", r"{\textwidth}") if full else ("tabular", "")
    lines = [f"\\begin{{{env}}}{width}{{{spec}}}", r"\toprule"]
    if head:
        lines += head + [r"\midrule"]
    lines += body + [r"\bottomrule", f"\\end{{{env}}}", ""]
    return "\n".join(lines)


# where each table is set: (document class line, float environment, limit in pt or None for \textwidth).
# Main text: the journal layout; supplementary material: the preprint class (11pt, Computer Modern),
# Table S1 on a landscape page (about 21.5 cm), Table S2 upright within 16 cm.
MAIN_CLASS = r"\documentclass[final,5p,times,twocolumn]{elsarticle}"
SUPP_CLASS = r"\documentclass[preprint,11pt]{elsarticle}"
CM_PT = 72.27 / 2.54
TARGET: dict[str, tuple[str, str, float | None]] = {
    "tabA_transcription": (SUPP_CLASS, "landscape", 541.0),
    "tabB_coverage": (SUPP_CLASS, "table", 16.0 * CM_PT),
    "tabC_sizes": (SUPP_CLASS, "table", 360.0),
    "tabD_levelpools": (SUPP_CLASS, "table", 360.0),
    "tabE_decomp": (SUPP_CLASS, "table", 360.0),
    # tabF upright within 16 cm like Table S2 (396.8 pt at \footnotesize, wider than the 360 pt text block);
    # tabG and tabH on a landscape page like Table S1 (535.0 and 512.4 pt at \footnotesize, over 16 cm)
    "tabF_cross": (SUPP_CLASS, "table", 16.0 * CM_PT),
    "tabG_sens5": (SUPP_CLASS, "landscape", 541.0),
    "tabH_notinsp": (SUPP_CLASS, "landscape", 541.0),
    # on a landscape page like tabG and tabH; with the default column padding it would measure 572.4 pt at
    # \footnotesize, too wide even for the landscape page, so its columns are 5 pt apart
    "tabI_sacada": (SUPP_CLASS, "landscape", 541.0),
    # upright within 16 cm like tabF and Table S2 (440.4 pt at \footnotesize, wider than the 360 pt text block)
    "tabJ_sameperson": (SUPP_CLASS, "table", 16.0 * CM_PT),
}
# font size at which each table is set in the paper
SECTION_SIZE = {"tab2_studies": "footnotesize", "tab3_forensic": "footnotesize", "tab4_inspection": "footnotesize",
                "tab5_contrasts": "footnotesize", "tab6_example": "footnotesize", "tab7_published": "footnotesize",
                "tabA_transcription": "footnotesize", "tabB_coverage": "footnotesize", "tabC_sizes": "footnotesize",
                "tab8_levels": "footnotesize", "tabD_levelpools": "footnotesize", "tabE_decomp": "footnotesize",
                "tabF_cross": "footnotesize", "tabG_sens5": "footnotesize", "tabH_notinsp": "footnotesize",
                "tabI_sacada": "footnotesize", "tabJ_sameperson": "footnotesize"}
# landscape page of the supplementary material: usable height (its text width) is 360 pt, about 345 pt with the caption;
# Table S4 upright on one page: about 600 pt for the tabular (the shell class has the preprint default of 541 pt)
HEIGHT_LIMIT = {"tabA_transcription": 345.0, "tabD_levelpools": 600.0, "tabG_sens5": 345.0, "tabH_notinsp": 345.0,
                "tabI_sacada": 345.0}


def write_shell(d: Path, table: Path, name: str) -> tuple[Path, int, float | None]:
    """LaTeX shell in the class of the target document that measures every tabular of the table file.

    Each ``tabular`` of the file is written to its own part file and boxed at ``\\small`` and ``\\footnotesize``;
    the widths are printed as ``TABWIDTH<k>=`` and ``TABWIDTHF<k>=``, the text width as ``TEXTWIDTH=``. The whole
    file is then set at its section-file size inside its float (``table*`` for the main text), so the compile also
    shows overfull boxes in place.

    Returns:
        Shell path, number of tabulars, width limit in pt (None: the text width).
    """
    d.mkdir(parents=True, exist_ok=True)
    cls, env, limit = TARGET.get(name, (MAIN_CLASS, "table*", None))
    # a tabular* is measured at its natural width, with the column padding that main.tex sets
    source = table.read_text(encoding="utf-8").replace(r"\begin{tabular*}{\textwidth}", r"\begin{tabular}")
    source = source.replace(r"\end{tabular*}", r"\end{tabular}").replace(FILL, "")
    parts = re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", source, re.DOTALL)
    lines = [cls, r"\usepackage{amsmath,amssymb,booktabs,microtype,pdflscape}", r"\begin{document}"]
    if cls == MAIN_CLASS:
        lines.insert(2, r"\setlength{\tabcolsep}{3pt}")
    for k, part in enumerate(parts):
        pf = d / f"{name}_part{k}.tex"
        pf.write_text(part + "\n", encoding="utf-8")
        lines += [rf"\newsavebox\tb{chr(97 + k)}", rf"\newsavebox\tbf{chr(97 + k)}",
                  rf"\sbox\tb{chr(97 + k)}{{\small\input{{{pf}}}}}",
                  rf"\sbox\tbf{chr(97 + k)}{{\footnotesize\input{{{pf}}}}}",
                  rf"\newsavebox\tbs{chr(97 + k)}",
                  rf"\sbox\tbs{chr(97 + k)}{{\scriptsize\input{{{pf}}}}}",
                  rf"\typeout{{TABWIDTHS{k}=\the\wd\tbs{chr(97 + k)}}}",
                  rf"\typeout{{TABHEIGHTS{k}=\the\dimexpr\ht\tbs{chr(97 + k)}+\dp\tbs{chr(97 + k)}\relax}}",
                  rf"\typeout{{TABWIDTH{k}=\the\wd\tb{chr(97 + k)}}}",
                  rf"\typeout{{TABWIDTHF{k}=\the\wd\tbf{chr(97 + k)}}}",
                  rf"\typeout{{TABHEIGHTF{k}=\the\dimexpr\ht\tbf{chr(97 + k)}+\dp\tbf{chr(97 + k)}\relax}}"]
    lines.append(r"\typeout{TEXTWIDTH=\the\textwidth}")
    lines.append(r"\typeout{TEXTHEIGHT=\the\textheight}")
    body = ["\\centering\\" + SECTION_SIZE.get(name, "footnotesize"), r"\input{" + str(table) + "}"]
    if env == "landscape":
        lines += [r"\begin{landscape}", r"\begin{table}[p]", *body,
                  r"\end{table}", r"\end{landscape}"]
    else:
        lines += [rf"\begin{{{env}}}[!tb]", *body, rf"\end{{{env}}}"]
    lines += [r"\end{document}", ""]
    shell = d / f"{name}_shell.tex"
    shell.write_text("\n".join(lines), encoding="utf-8")
    return shell, len(parts), limit


# ---------------------------------------------------------------- reading
class Reader:
    """Read-only access to the result files by short name."""

    def __init__(self, spike: Path, files: dict[str, str]) -> None:
        """Load every file.

        Args:
            spike: Directory of the result files.
            files: Short name -> file name.
        """
        self._rows: dict[str, list[dict[str, str]]] = {}
        for k, fn in files.items():
            with (spike / fn).open(encoding="utf-8", newline="") as fh:
                self._rows[k] = list(csv.DictReader(fh))

    @staticmethod
    def f(s: str) -> float:
        """Float of a CSV field; empty and 'nan' are NaN."""
        return math.nan if s in ("", "nan", None) else float(s)

    def rows(self, name: str) -> list[dict[str, str]]:
        """All rows of one file."""
        return self._rows[name]

    def _match(self, name: str, cond: dict[str, str]) -> list[dict[str, str]]:
        return [x for x in self._rows[name] if all(x[k] == v for k, v in cond.items())]

    def one(self, name: str, **cond: str) -> dict[str, str]:
        """The single row matching ``cond``.

        Raises:
            ValueError: if no row or more than one row matches.
        """
        hit = self._match(name, cond)
        if len(hit) != 1:
            raise ValueError(f"{name} {cond}: {len(hit)} rows")
        return hit[0]

    def opt(self, name: str, **cond: str) -> float | None:
        """``est`` of the matching row, or None when there is none."""
        hit = self._match(name, cond)
        return self.f(hit[0]["est"]) if len(hit) == 1 else None

    def val(self, name: str, **cond: str) -> float:
        """``est`` of the single matching row."""
        return self.f(self.one(name, **cond)["est"])


class Checker:
    """Collects check results; every line goes to the log."""

    def __init__(self, r: Reader) -> None:
        """Index pools_summary.csv for the pool check."""
        self.problems: list[str] = []
        self.n_ok = 0
        self.pool_rows = {x["pool"] + "|" + x["error_type"]: x for x in r.rows("pools")}
        self.seen: set[str] = set()

    def _ok(self, a: float, b: float, rel: float, tol: float) -> bool:
        return math.isclose(a, b, rel_tol=rel, abs_tol=tol)

    def eq(self, label: str, a: float, b: float, known: str = "") -> None:
        """Two stored values that should be equal (6 significant digits as written)."""
        ok = self._ok(a, b, 2e-5, 1e-7)
        self.n_ok += ok
        LOG.info("  %s  %s: %.6g vs %.6g%s", "OK" if ok else ("KNOWN" if known else "MISMATCH"), label, a, b,
                 "" if ok or not known else f" ({known})")
        if not ok and not known:
            self.problems.append(label)

    def close(self, label: str, a: float, b: float, tol: float = 0.01, atol: float = 0.0) -> None:
        """A stored value against a closed form, relative tolerance ``tol`` (or absolute ``atol``)."""
        ok = self._ok(a, b, tol, atol)
        self.n_ok += ok
        LOG.info("  %s  %s: stored %.6g, formula %.6g, rel diff %.2e", "OK" if ok else "MISMATCH", label, a, b,
                 abs(a - b) / abs(b) if b else math.nan)
        if not ok:
            self.problems.append(label)

    def pool(self, name: str, x: float, lo: float, hi: float, etype: str = "") -> None:
        """Item-side point and interval against pools_summary.csv (before rounding)."""
        hits = [k for k in self.pool_rows if k.startswith(name + "|") and (not etype or k.endswith("|" + etype))]
        if len(hits) != 1:
            self.problem(f"pool '{name}' ({etype or 'any type'}): {len(hits)} rows in pools_summary.csv")
            return
        p = self.pool_rows[hits[0]]
        self.seen.add(hits[0])
        for lab, a, b in (("rho", x, p["rho_item"]), ("lo", lo, p["lo"]), ("hi", hi, p["hi"])):
            self.eq(f"pools_summary {hits[0]} {lab}", a, float(b))

    def pools_done(self) -> None:
        """All 29 pools of pools_summary.csv must have been checked."""
        missing = sorted(set(self.pool_rows) - self.seen)
        LOG.info("  pools checked against pools_summary.csv: %d of %d%s", len(self.seen), len(self.pool_rows),
                 f"; not in Tables 3-4: {missing}" if missing else "")
        if missing or len(self.seen) != 29:
            self.problems.append("pool coverage")

    def note(self, text: str) -> None:
        """Free-text line."""
        LOG.info("  NOTE  %s", text)

    def problem(self, text: str) -> None:
        """A failed check that is not a value comparison."""
        LOG.info("  PROBLEM  %s", text)
        self.problems.append(text)

    def summary(self) -> None:
        """Totals."""
        LOG.info("checks passed: %d; problems: %d%s", self.n_ok, len(self.problems),
                 "" if not self.problems else " -> " + "; ".join(self.problems))

# forensic and skin-lesion pools: key -> (name prefix, error type) in pools_summary.csv; the full name is
# read from that file, so a relabelled pool keeps its current label
FORENSIC = {("fbi", "FE"): ("Latent prints 2011", "miss"), ("latent2025", "FE"): ("Latent prints 2025", "miss"),
            ("footwear", "FE_strict"): ("Footwear", "miss"), ("blood", "TruePrompt_E"): ("Bloodstain", "miss"),
            ("blood", "FalsePrompt_D"): ("Bloodstain", "false_alarm")}
FORENSIC_MISS = [("fbi", "FE"), ("latent2025", "FE"), ("footwear", "FE_strict"), ("blood", "TruePrompt_E")]
DERM = {"miss": ("Dermoscopy", "miss"), "fp": ("Dermoscopy", "false_alarm")}
# alternative label prefix of the dermoscopy pools accepted in pools_summary.csv
OLD_PREFIX = {"Dermoscopy": "Skin lesions"}
# cells below the 4% rule, reported as counts only (Table 3 footer block); keys of twoway_r1.csv, PRES
COUNTED = {("fbi", "FI"): "Latent prints 2011, erroneous identification",
           ("latent2025", "FI"): "Latent prints 2025, erroneous identification",
           ("footwear", "FI_strict"): "Footwear, erroneous identification",
           ("footwear", "FI_wide"): "Footwear, erroneous identification or high degree of association"}
# handwriting rows of the same block (modes of handwriting_r1.csv; the wide codings are not printed)
HW_COUNTED = {"FP": r"Handwriting, erroneous ``written~by''", "FN": r"Handwriting, erroneous ``not~written~by''"}
HW_SI_ERR = {"FP": 114, "FN": 32}  # Hicklin et al. 2022, SI Table S13: FPR 114/3713, FNR 32/2863 (PRES)
NDE_PREFIX = "Aircraft sample "
NDE = {"AET": "A, eddy current", "AUT": "A, ultrasonic", "AUA": "A, ultrasonic, semi-automatic",
       "BET": "B, eddy current", "BEO": "B, eddy current, overhead", "BRT": "B, radiographic",
       "CUT": "C, ultrasonic", "CPT": "C, penetrant", "EEH": "E, eddy current",
       "EEA": "E, eddy current, automatic", "FEH": "F, eddy current", "FEA": "F, eddy current, automatic",
       "FUT": "F, ultrasonic", "D-UT": "D, ultrasonic", "D-EH": "D, eddy current",
       "D-EX": "D, eddy current, operation not stated"}
MISS_CODES = ["AET", "AUT", "AUA", "BET", "BEO", "BRT", "CUT", "CPT", "EEH", "EEA", "FEH", "FEA", "FUT"]
FC_CODES = ["D-UT", "D-EH", "D-EX", "EEH", "EEA", "FEH", "FEA", "FUT"]
VISUAL_POOL = "Visual inspection, Spencer 1996, flaws 1\u201315"
VISUAL_KEY = "visual/spencer1-15"
VISUAL_MARK = r"$^{a}$"  # Table 4: the only mark (interval with the flaws resampled, 95%)
RHO_I, RHO_P = r"$\rho_{\mathrm{item}}$", r"$\rho_{\mathrm{person}}$"
CITE = {"Erland": r"Erland~\cite{erland1989quantifying}", "Monson": r"Monson et al.~\cite{monson2023repeatability}"}
TASK = {"penetrant inspection (2 inspectors)": "Penetrant inspection", "firearms bullets": "Firearms, bullets",
        "firearms cartridge cases": "Firearms, cartridge cases"}
ERROR = {"missed crack": "missed crack", "false elimination (matching sets)": "false elimination",
         "false identification (nonmatching sets)": "false identification"}


def pool_name(r: Reader, prefix: str, etype: str) -> str:
    """Current label of a forensic or skin-lesion pool in pools_summary.csv.

    Raises:
        ValueError: if the prefix and error type do not pick exactly one pool.
    """
    pre = tuple(p + "," for p in (prefix, OLD_PREFIX.get(prefix, prefix)))
    hits = [x["pool"] for x in r.rows("pools") if x["domain"] in ("forensic", "skin lesions", "dermoscopy")
            and x["pool"].startswith(pre) and x["error_type"] == etype]
    if len(hits) != 1:
        raise ValueError(f"pools_summary.csv: {len(hits)} pools for {prefix!r} {etype}")
    return hits[0]


def tex_label(s: str) -> str:
    """Pool name for LaTeX: the en dash of the visual row becomes ``--``."""
    return s.replace("–", "--")


def table3(r: Reader, ck: Checker, spike: Path, j_seen: dict[str, float] | None = None) -> tuple[str, int, int]:
    """Forensic and skin-lesion pools (Table 3).

    Args:
        r: Result files.
        ck: Checker.
        spike: Directory of the result files (derm.log is read for the complete reader-by-lesion design).
        j_seen: If given, filled with the printed J of each interval pool (pool name -> J) for the check against
            Table S2.
    """
    m_derm = re.search(r"(\d+) readers x (\d+) lesions, complete", (spike / "derm.log").read_text(encoding="utf-8"))
    derm_readers = int(m_derm.group(1)) if m_derm else -1
    head = [r"Pool & $I$ & $J$ & Errors / & $p$ & $c_2$ & " + RHO_I + " & " + RHO_P + " & " + RHO_I
            + r" & Three err: \\",
            r" & & & judgements & (\%) & (\%) & (95\% interval) & (95\% interval) & pooled & observed/$p\,c_2^{\,2}$ \\"]
    body: list[str] = []
    rows = [("m", FORENSIC_MISS[i]) for i in range(4)] + [("m", "miss"), ("f", ("blood", "FalsePrompt_D")),
                                                           ("f", "fp")]
    for n, (etype, key) in enumerate(rows):
        if n == 0:
            body.append(r"\multicolumn{10}{l}{\textit{Misses}} \\")
        if etype == "f" and rows[n - 1][0] == "m":
            body.append(r"\midrule")
            body.append(r"\multicolumn{10}{l}{\textit{False alarms}} \\")
        if isinstance(key, tuple):
            t = r.one("twoway", dataset=key[0], mode=key[1], denom="PRES")
            name, rk = pool_name(r, *FORENSIC[key]), f"{key[0]}/{key[1]}"
            pool_w = r.val("review", block="D", dataset=rk, stat="rho_pool")
            b = r.one("review", block="B", dataset=rk, stat="ratio_obs_chain")
            ct = r.one("chain", dataset=key[0], mode=key[1], denom="PRES")
            chain = (r.f(ct["ratio"]), r.f(ct["ratio_twoway_lo"]), r.f(ct["ratio_twoway_hi"]))
            ck.eq(f"T3 {name}: ratio chain_twoway vs review B ratio_obs_chain", chain[0], r.f(b["est"]))
            ck.eq(f"T3 {name}: E3/chain in chain_twoway = ratio", r.f(ct["E3"]) / r.f(ct["chain"]), chain[0])
            for col in ("n_items", "n_resp", "n_err"):
                ck.eq(f"T3 {name}: {col} chain_twoway vs twoway_r1", r.f(ct[col]), r.f(t[col]))
            if r.f(ct["ratio_twoway_nanfrac"]) != 0:
                ck.problem(f"T3 {name}: chain_twoway ratio_twoway_nanfrac = {ct['ratio_twoway_nanfrac']}")
            res = [x for x in r.rows("results") if (x["dataset"], x["mode"], x["denom"]) == (*key, "PRES")]
            if res:
                for col in ("n_resp", "n_err", "n_items"):
                    ck.eq(f"T3 {name}: {col} twoway vs results_r1", r.f(t[col]), r.f(res[0][col]))
                ck.eq(f"T3 {name}: rho twoway vs results_r1 w", r.f(t["rho"]), r.f(res[0]["w"]))
            else:
                ck.note(f"T3 {name}: no row in results_r1.csv (counts taken from twoway_r1.csv only)")
            ck.eq(f"T3 {name}: rho twoway vs review D rho_eq", r.f(t["rho"]),
                  r.val("review", block="D", dataset=rk, stat="rho_eq"))
            ck.eq(f"T3 {name}: c2 twoway vs review B c2", r.f(t["c2"]),
                  r.val("review", block="B", dataset=rk, stat="c2"))
            # J is the number of persons in the person-side moment (n_j >= 3), as in Tables 4 and S2; n_persons
            # (everyone who answered) differs from it in the two bloodstain pools
            npers = r.f(t["n_persons_ge3"])
            ck.note(f"T3 {name}: J = n_persons_ge3 {npers:g} (n_persons {t['n_persons']})")
        else:
            t = r.one("derm", mode=key, denom="PRES")
            name = pool_name(r, *DERM[key])
            pool_w = r.f(t["rho_pool"])
            chain = (r.f(t["ratio"]), r.f(t["ratio_twoway_lo"]), r.f(t["ratio_twoway_hi"]))
            if r.f(t["ratio_twoway_nanfrac"]) != 0:
                ck.problem(f"T3 {name}: derm_r1 ratio_twoway_nanfrac = {t['ratio_twoway_nanfrac']}")
            ck.eq(f"T3 {name}: ratio = E3/chain", r.f(t["ratio"]), r.f(t["E3"]) / r.f(t["chain"]))
            # derm_r1.csv has no n_persons_ge3: every reader read every lesion (derm.log: "complete"), so each of
            # the n_persons readers has n_items >= 3 judgements in the pool and all enter the person-side moment
            npers = r.f(t["n_persons"])
            ck.eq(f"T3 {name}: n_resp = I x J (every reader read every lesion)", r.f(t["n_resp"]),
                  r.f(t["n_items"]) * npers)
            if r.f(t["n_items"]) >= 3 and derm_readers == npers:
                ck.n_ok += 1
                ck.note(f"T3 {name}: each of the {npers:g} readers has {r.f(t['n_items']):g} >= 3 judgements; J = {npers:g}")
            else:
                ck.problem(f"T3 {name}: cannot confirm that every reader has at least 3 judgements")
        rho = (r.f(t["rho"]), r.f(t["rho_twoway_lo"]), r.f(t["rho_twoway_hi"]))
        ck.pool(name, *rho)
        if j_seen is not None:
            j_seen[show(name)] = npers
        body.append(" & ".join([
            show(name), count(r.f(t["n_items"])), count(npers),
            f"{count(r.f(t['n_err']))} / {count(r.f(t['n_resp']))}", pct(r.f(t["p"])), pct(r.f(t["c2"])),
            ci(*rho), ci(r.f(t["rho_person"]), r.f(t["rho_person_twoway_lo"]), r.f(t["rho_person_twoway_hi"])),
            coef(pool_w), ci(*chain, nd=2)]) + r" \\")
    # the block holds identification errors and the two handwriting rows, so its heading names no error type
    body += [r"\midrule", r"\multicolumn{10}{l}{\textit{Too rare for an interval}} \\"]
    for (ds, mode), name in COUNTED.items():
        t = r.one("twoway", dataset=ds, mode=mode, denom="PRES")
        if r.f(t["p"]) < 0.04:
            ck.note(f"T3 rare {name}: p = {r.f(t['p']):.5f} < 0.04 (below the 4% rule)")
        else:
            ck.problem(f"T3 rare {name}: p = {r.f(t['p']):.5f} is not below 0.04")
        # point values only: the twoway_r1.csv PRES cells whose (p, rho) fig6_rho_vs_p.py plots as hollow circles
        p, c2, rho = r.f(t["p"]), r.f(t["c2"]), r.f(t["rho"])
        ck.close(f"T3 rare {name}: rho = (c2-p)/(1-p)", rho, (c2 - p) / (1 - p), tol=0.0, atol=1e-8)
        # these rows print J = n_persons (everyone who answered); no person side is printed for them
        ck.note(f"T3 rare {name}: J = n_persons {t['n_persons']} (n_persons_ge3 {t['n_persons_ge3']}, "
                f"{'equal' if t['n_persons'] == t['n_persons_ge3'] else 'DIFFERENT'})")
        body.append(" & ".join([
            name, count(r.f(t["n_items"])), count(r.f(t["n_persons"])),
            f"{count(r.f(t['n_err']))} / {count(r.f(t['n_resp']))}", pct(p, 2), pct(c2), coef(rho)]
            + [NA] * 3) + r" \\")
    # the selection rule of fig6_rho_vs_p.forensic_points: PRES, not one of the pools, p < 0.02, not _dropTop1
    fig6 = {(x["dataset"], x["mode"]) for x in r.rows("twoway") if x["denom"] == "PRES"
            and (x["dataset"], x["mode"]) not in FORENSIC and r.f(x["p"]) < 0.02
            and not x["mode"].endswith("_dropTop1")}
    if fig6 == set(COUNTED):
        ck.n_ok += 1
        ck.note(f"T3 rare rows = the {len(fig6)} identification points of fig6_rho_vs_p.py: {sorted(fig6)}")
    else:
        ck.problem(f"T3 rare rows {sorted(COUNTED)} differ from the fig6 selection {sorted(fig6)}")
    # handwriting, both error types below the 4% rule (handwriting_r1.csv, baseline data, PRES)
    for mode, name in HW_COUNTED.items():
        t = r.one("hw", mode=mode, denom="PRES")
        p, c2, rho = r.f(t["p"]), r.f(t["c2"]), r.f(t["rho"])
        if p < 0.04:
            ck.n_ok += 1
            ck.note(f"T3 rare {name}: p = {p:.5f} < 0.04 (below the 4% rule)")
        else:
            ck.problem(f"T3 rare {name}: p = {p:.5f} is not below 0.04")
        ck.close(f"T3 rare {name}: rho = (c2-p)/(1-p)", rho, (c2 - p) / (1 - p), tol=0.0, atol=1e-8)
        ck.eq(f"T3 rare {name}: errors / judgements vs SI Table S13 count", r.f(t["n_err"]), HW_SI_ERR[mode])
        ck.eq(f"T3 rare {name}: judgements vs the _global row", r.f(t["n_resp"]),
              r.f(r.one("hw", mode="_global")["n_resp_mated" if t["sets"] == "mated" else "n_resp_nonmated"]))
        ck.note(f"T3 rare {name}: J = n_persons {t['n_persons']} (n_persons_ge3 {t['n_persons_ge3']}, "
                f"{'equal' if t['n_persons'] == t['n_persons_ge3'] else 'DIFFERENT'})")
        body.append(" & ".join([
            name, count(r.f(t["n_items"])), count(r.f(t["n_persons"])),
            f"{count(r.f(t['n_err']))} / {count(r.f(t['n_resp']))}", pct(p, 2), pct(c2), coef(rho)]
            + [NA] * 3) + r" \\")
    fig6_hw = fig6_hw_modes(spike / "fig6_rho_vs_p.py")
    if fig6_hw == set(HW_COUNTED):
        ck.n_ok += 1
        ck.note(f"T3 rare handwriting rows = the handwriting points of fig6_rho_vs_p.py (HW_POINTS): {sorted(fig6_hw)}")
    else:
        ck.problem(f"T3 rare handwriting rows {sorted(HW_COUNTED)} differ from fig6 HW_POINTS {sorted(fig6_hw)}")
    return tabular("@{}p{143pt}" + FILL + "rrrrrccrc@{}", head, body), len(rows) + len(COUNTED) + len(HW_COUNTED), 10


def fig6_hw_modes(path: Path) -> set[str]:
    """Modes of HW_POINTS in fig6_rho_vs_p.py (the handwriting points of Fig. 8), read as text; empty if absent."""
    if not path.exists():
        return set()
    m = re.search(r"^HW_POINTS[^=]*=\s*\{(.*?)^\}", path.read_text(encoding="utf-8"), re.DOTALL | re.MULTILINE)
    return set(re.findall(r'^\s+"([A-Za-z_]+)":', m.group(1), re.MULTILINE)) if m else set()


def fig4_codes(path: Path) -> list[str]:
    """Keys of NDE_SETS in fig4_size.py (the data sets of its panel a), read as text; [] if the file is absent."""
    if not path.exists():
        return []
    m = re.search(r"^NDE_SETS[^=]*=\s*\{(.*?)^\}", path.read_text(encoding="utf-8"), re.DOTALL | re.MULTILINE)
    return re.findall(r'^\s+"([A-Z]{3})":', m.group(1), re.MULTILINE) if m else []


# Have Cracks pools of Table 4 and Table S2: (code, mode of nde_twoway_r1.csv, error type of pools_summary.csv)
NDE_POOLS = [(c, "miss", "miss") for c in MISS_CODES] + [(c, "false_call", "false_alarm") for c in FC_CODES]
N_SETS, N_BOOT = 300, 2000  # data sets of each coverage simulation; bootstrap draws of the main intervals
NAN_LIMIT = 0.05  # share of undefined bootstrap draws above which an interval is flagged (as r1_nde_twoway.py)
CoverIndex = dict[tuple[str, str, str, str], dict[str, str]]


def cover_index(r: Reader, *names: str) -> CoverIndex:
    """Rows of the coverage-simulation files by (dataset, mode, stat, scheme).

    Raises:
        ValueError: if a key occurs twice.
    """
    out: CoverIndex = {}
    for n in names:
        for x in r.rows(n):
            k = (x["dataset"], x["mode"], x["stat"], x["scheme"])
            if k in out:
                raise ValueError(f"coverage row {k} occurs twice")
            out[k] = x
    return out


def cover(cv: CoverIndex, ck: Checker, label: str, key: tuple[str, str, str, str]) -> float:
    """``coverage_all`` of one simulation row, after its internal checks; NaN (printed ``--``) when there is no row.

    Checks: ``n_sets`` is 300; coverage + share missed below + share missed above + share undefined = 1;
    bias = mean estimate - model value.
    """
    x = cv.get(key)
    if x is None:
        ck.note(f"{label}: no {key[2]}/{key[3]} row in the coverage files -> {NA}")
        return math.nan
    f = Reader.f
    if f(x["n_sets"]) != N_SETS:
        ck.problem(f"{label} {key[2]}/{key[3]}: n_sets {x['n_sets']}, not {N_SETS}")
    ck.close(f"{label} {key[2]}/{key[3]}: coverage + missed below + missed above + undefined = 1",
             f(x["coverage_all"]) + f(x["miss_below"]) + f(x["miss_above"]) + f(x["n_ci_undefined"]) / f(x["n_sets"]),
             1.0, tol=0.0, atol=1e-6)
    ck.close(f"{label} {key[2]}/{key[3]}: bias = mean_est - true", f(x["bias"]), f(x["mean_est"]) - f(x["true"]),
             tol=0.0, atol=1e-8)
    return f(x["coverage_all"])


def truth(ck: Checker, label: str, x: dict[str, str] | None, point: float) -> None:
    """The model value of a coverage simulation must be the pool's estimate; an estimate <= 0 is simulated at 0."""
    if x is None:
        return
    t = Reader.f(x["true"])
    if point > 0:
        ck.eq(f"{label} {x['stat']}: simulation model value vs estimate", t, point)
    elif "rho<=0" in x["sigma_note"] and abs(t) < 1e-6:
        ck.n_ok += 1
        ck.note(f"{label} {x['stat']}: estimate {point:.4f} <= 0 is simulated at {t:.1e} ({x['sigma_note']}); "
                "its mean bias is measured from 0")
    else:
        ck.problem(f"{label} {x['stat']}: simulation model value {t} vs estimate {point}")


def table4(r: Reader, ck: Checker, spencer: Path, spike: Path, flaws: dict[tuple[str, str], list[tuple[int, int]]],
           cv: CoverIndex) -> tuple[str, int, int]:
    """Inspection pools (Table 4).

    Every Have Cracks cell comes from the cell matrix and the results computed on it. I, J
    (inspectors in the person-side moment, n_j >= 3), inspections per flaw, p, rho_item with its two-way 95%
    interval, the simulated coverage of that interval (nde_twoway_cover.csv, rho, twoway) and rho_person with its
    two-way interval are printed for all 21 pools; false-call points are the moment estimates, without the bias
    term. Only the visual-inspection row carries a mark (item-only interval).

    Args:
        r: Result files.
        ck: Checker.
        spencer: spencer1996_table8.csv.
        spike: Directory of fig4_size.py.
        flaws: (code, mode) -> (inspections, errors) of every flaw in the pool, counted in the cell matrix.
        cv: Coverage rows (cover_index).
    """
    head = [r"Sample and method & $I$ & $J$ & Per flaw & $p$ & " + RHO_I + r" & Cover- & " + RHO_P
            + r" & Model, & Model, \\",
            r" & & & (min--max) & (\%) & (95\% interval) & age & (95\% interval) & without & with \\",
            r" & & & & & & & & size & $\ln$ size \\"]
    tw = {(x["dataset"], x["mode"]): x for x in r.rows("ndetw")}
    if sorted(tw) == sorted((c, m) for c, m, _ in NDE_POOLS):
        ck.n_ok += 1
    else:
        ck.problem(f"T4: nde_twoway_r1.csv pools {sorted(tw)} differ from the 13 + 8 pools of Table 4")
    cblock = {(x["dataset"], x["stat"]): x for x in r.rows("review") if x["block"] == "C"}
    c_codes = sorted({d for d, s in cblock if s == "rho_bb0"})
    f4 = fig4_codes(spike / "fig4_size.py")
    if sorted(f4) == c_codes and len(c_codes) == 11:
        ck.n_ok += 1
        ck.note(f"T4 model columns: the 11 data sets of review block C = fig4_size.py panel (a) {f4}")
    else:
        ck.problem(f"T4 model columns: review block C {c_codes} vs fig4_size.py NDE_SETS {f4}")

    def model(code: str) -> list[str]:
        """Beta-binomial rho without and with ln size (review block C, as in fig4_size.py panel a)."""
        if (code, "rho_bb0") not in cblock:
            return [NA, NA]
        out = []
        for s in ("rho_bb0", "rho_cond"):
            v = r.f(cblock[(code, s)]["est"])
            ck.eq(f"T4 {code}: C {s} vs nde_r1 bb_catalogued", v,
                  r.val("nde", analysis="bb_catalogued", dataset=code, stat=s))
            out.append(coef(v))
        return out

    f = Reader.f

    def row(code: str, mode: str, etype: str) -> str:
        """One Have Cracks pool: every printed number read from nde_twoway_r1.csv and checked."""
        t, lab, name = tw[(code, mode)], f"T4 {code} {mode}", NDE_PREFIX + NDE[code]
        cells = flaws[(code, mode)]
        n_i = [n for n, _ in cells]
        ni, nj = f(t["n_items"]), f(t["n_persons_ge3"])
        ck.eq(f"{lab}: I nde_twoway_r1 vs flaws counted in the matrix", ni, len(cells))
        ck.eq(f"{lab}: inspections nde_twoway_r1 n_resp vs cells counted in the matrix", f(t["n_resp"]), sum(n_i))
        ck.eq(f"{lab}: errors nde_twoway_r1 n_err vs cells counted in the matrix", f(t["n_err"]),
              sum(e for _, e in cells))
        # the moment estimator recomputed from the per-flaw cell counts (flaw-equal weights)
        p = sum(e / n for n, e in cells) / len(cells)
        c2 = sum(e * (e - 1) / (n * (n - 1)) for n, e in cells) / len(cells) / p
        for s, v in (("p", p), ("c2", c2), ("rho", (c2 - p) / (1 - p))):
            ck.close(f"{lab}: {s} nde_twoway_r1 vs recomputed from the cell counts", f(t[s]), v, tol=0.0, atol=1e-8)
        # the row-total route of r1_nde.py (nde_r1.csv, rerun on the margins of the matrix): 6 significant digits
        for s in ("p", "c2", "rho"):
            ck.close(f"{lab}: {s} nde_twoway_r1 vs nde_r1 {mode}", f(t[s]),
                     r.val("nde", analysis=mode, dataset=code, stat=s), tol=0.0, atol=1e-6)
        nr = r.one("nde", analysis=mode, dataset=code, stat="rho")
        ck.eq(f"{lab}: I vs nde_r1 n_items", ni, f(nr["n_items"]))
        ck.eq(f"{lab}: inspections vs nde_r1 n_insp", f(t["n_resp"]), f(nr["n_insp"]))
        if f(t["boot"]) != N_BOOT:
            ck.problem(f"{lab}: boot {t['boot']}, not {N_BOOT}")
        for col in ("rho_twoway_nanfrac", "rho_person_twoway_nanfrac"):
            if f(t[col]) > NAN_LIMIT:
                ck.problem(f"{lab}: {col} = {t[col]} above {NAN_LIMIT}")
            elif f(t[col]) > 0:
                ck.note(f"{lab}: {col} = {f(t[col]):.4f} (undefined draws left out of the percentiles)")
        rho = (f(t["rho"]), f(t["rho_twoway_lo"]), f(t["rho_twoway_hi"]))
        rhop = (f(t["rho_person"]), f(t["rho_person_twoway_lo"]), f(t["rho_person_twoway_hi"]))
        ck.pool(name, *rho, etype=etype)
        ps = r.one("pools", pool=name, error_type=etype)
        if ps["rho_person"] == "":
            ck.problem(f"{lab}: pools_summary.csv has no person-side value")
        else:
            for s, a, b in (("rho", rhop[0], "rho_person"), ("lo", rhop[1], "rho_person_lo"),
                            ("hi", rhop[2], "rho_person_hi")):
                ck.eq(f"pools_summary {name}|{etype} person {s}", a, f(ps[b]))
        key = (code, mode, "rho", "twoway")
        cov = cover(cv, ck, lab, key)
        truth(ck, lab, cv.get(key), rho[0])
        ck.note(f"{lab}: rho_item {rho[0]:.4f} ({rho[1]:.4f}, {rho[2]:.4f}) "
                f"{'contains' if rho[1] <= 0 <= rho[2] else 'excludes'} 0; coverage {cov:.3f}")
        return " & ".join([NDE[code], count(ni), count(nj), span(min(n_i), max(n_i)), pct(f(t["p"])), ci(*rho),
                           coef(cov, 2), ci(*rhop), *(model(code) if mode == "miss" else [NA, NA])]) + r" \\"

    body = [r"\multicolumn{10}{l}{\textit{Misses: confirmed flaws not reported}} \\"]
    body += [row(c, m, e) for c, m, e in NDE_POOLS if m == "miss"]
    # visual inspection: counts from Spencer's Table 8, point and interval from pools_summary (the only stored copy)
    n_i, insp_cols = [], set()
    with spencer.open(encoding="utf-8") as fh:
        for x in csv.DictReader(fh):
            if int(x["flaw"]) <= 15:
                v = [c for c in (f"Ins{i}" for i in range(1, 13)) if x[c] != ""]
                n_i.append(len(v))
                insp_cols.update(v)
    ps = r.one("pools", pool=VISUAL_POOL)
    vp, vc = r.val("review", block="B", dataset=VISUAL_KEY, stat="p"), r.val("review", block="B",
                                                                           dataset=VISUAL_KEY, stat="c2")
    ck.eq("T4 visual: pools_summary rho vs (c2-p)/(1-p) from review B", r.f(ps["rho_item"]), (vc - vp) / (1 - vp))
    ck.pool(VISUAL_POOL, r.f(ps["rho_item"]), r.f(ps["lo"]), r.f(ps["hi"]))
    # the only mark in Table 4 (flaws resampled, 95%; no coverage simulation, no person side)
    if ps["interval_kind"] != "uncal":
        ck.note(f"T4 visual: pools_summary.csv interval_kind = {ps['interval_kind']} (was uncal)")
    body.append(" & ".join([
        tex_label(VISUAL_POOL), count(len(n_i)), count(len(insp_cols)),
        span(min(n_i), max(n_i)), pct(vp), ci(r.f(ps["rho_item"]), r.f(ps["lo"]), r.f(ps["hi"])) + VISUAL_MARK,
        NA, NA, NA, NA]) + r" \\")
    body += [r"\midrule", r"\multicolumn{10}{l}{\textit{False alarms: calls at sites not confirmed as cracks}} \\"]
    body += [row(c, m, e) for c, m, e in NDE_POOLS if m == "false_call"]
    marks = sum(line.count("$^{") for line in body)
    if marks == 1:
        ck.n_ok += 1
    else:
        ck.problem(f"T4: {marks} superscript marks in the body (only the visual row should carry one)")
    return tabular("@{}p{143pt}" + FILL + "rrcrccccc@{}", head, body), len(MISS_CODES) + 1 + len(FC_CODES), 10


def table5(r: Reader, ck: Checker) -> tuple[str, int, int]:
    """Two rules for an undetected error (file ``tab5_contrasts``, Table 6 of the paper): one tabular."""
    # (a) rules A and B: points and rule-B two-way interval from policy_twoway.csv, rho_B - rho_A from
    # policy_diff.csv (same draws); footwear with the narrow correct set (only an identification is correct)
    head_a = [r" & \multicolumn{3}{c}{Rule A} & \multicolumn{3}{c}{Rule B} & \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
              (r"Pool & $p$ (\%) & $c$ (\%) & $\rho$ & $p$ (\%) & $c$ (\%) & $\rho$ (95\% interval) "
               r"& $\rho_{\mathrm{B}} - \rho_{\mathrm{A}}$ (95\% interval) \\")]
    body_a = []
    order = FORENSIC_MISS + [("blood", "FalsePrompt_D")]
    for key in order:
        name = pool_name(r, *FORENSIC[key])
        sel = {"dataset": key[0], "mode": key[1], "denom": "PRES", "correct_set": "C_narrow"}
        x = r.one("ptw", **sel)
        d = r.one("pdiff", **sel)
        old = r.one("policy", dataset=key[0], mode=key[1], denom="PRES", C_scope="C_narrow")
        t = r.one("twoway", dataset=key[0], mode=key[1], denom="PRES")
        for a, b in (("pA", "p_A"), ("cA", "c_A"), ("rhoA", "rho_A"), ("pB", "p_B"), ("cB", "c_B"),
                     ("rhoB", "rho_B")):
            ck.eq(f"T5a {name}: {a} policy_twoway vs policy_r1", r.f(x[a]), r.f(old[b]))
        ck.eq(f"T5a {name}: rhoA vs twoway rho", r.f(x["rhoA"]), r.f(t["rho"]))
        ck.eq(f"T5a {name}: pA vs twoway p", r.f(x["pA"]), r.f(t["p"]))
        for col in ("rhoA", "rhoB", "seed_twoway", "boot"):
            ck.eq(f"T5a {name}: {col} policy_diff vs policy_twoway", r.f(d[col]), r.f(x[col]))
        ck.eq(f"T5a {name}: drho = rhoB - rhoA", r.f(d["drho"]), r.f(x["rhoB"]) - r.f(x["rhoA"]))
        dlo, dhi = r.f(d["drho_twoway_lo"]), r.f(d["drho_twoway_hi"])
        ck.note(f"T5a {name}: rho_B - rho_A = {r.f(d['drho']):.4f}, two-way ({dlo:.4f}, {dhi:.4f}); "
                f"interval {'contains' if dlo <= 0 <= dhi else 'excludes'} 0")
        body_a.append(" & ".join([
            name, pct(r.f(x["pA"])), pct(r.f(x["cA"])), coef(r.f(x["rhoA"])), pct(r.f(x["pB"])),
            pct(r.f(x["cB"])), ci(r.f(x["rhoB"]), r.f(x["rhoB_twoway_lo"]), r.f(x["rhoB_twoway_hi"])),
            ci(r.f(d["drho"]), dlo, dhi)]) + r" \\")
    return tabular("@{}p{111pt}" + FILL + "rrrrrcc@{}", head_a, body_a), len(order), 8


def table_j(r: Reader, ck: Checker) -> tuple[str, int, int]:
    """False exclusions in latent prints 2011, same examiner or another (file ``tabJ_sameperson``, Table S9).

    The prefix of its log lines is ``T5b``.
    """
    head_b = [(r"Second examiner & Repeat rate (\%) & $\rho$ (95\% interval) & "
               r"Same minus other (percentage points) \\")]
    body_b = []
    sc = {x["name"]: x for x in r.rows("self") if x["scope"] == "FalseNeg"}
    spec = [("Same examiner, about seven months later", "A_self_169set", "rho_self_p169", None),
            ("Another examiner, all participants", "A_other169", "rho_other169_p169", "A_diff_self_minus_other169"),
            ("Another examiner, retest participants only", "A_other72", "rho_other72_p169",
             "A_diff_self_minus_other72")]
    for label, rate, rho, diff in spec:
        a, b = sc[rate], sc[rho]
        if diff:
            ck.eq(f"T5b {label}: diff = self - other", r.f(sc[diff]["est"]),
                  r.f(sc["A_self_169set"]["est"]) - r.f(a["est"]))
        dcell = NA if diff is None else ci(100 * r.f(sc[diff]["est"]), 100 * r.f(sc[diff]["lo"]),
                                           100 * r.f(sc[diff]["hi"]), nd=1)
        body_b.append(" & ".join([label, ci(100 * r.f(a["est"]), 100 * r.f(a["lo"]), 100 * r.f(a["hi"]), nd=1),
                                  ci(r.f(b["est"]), r.f(b["lo"]), r.f(b["hi"])), dcell]) + r" \\")
    return tabular("@{}p{3.6cm}ccc@{}", head_b, body_b), len(spec), 4


def table_f(r: Reader, ck: Checker) -> tuple[str, int, int]:
    """Two methods on the same flaws (file ``tabF_cross``, Table S8)."""
    # (c) two methods on the same flaws: rho of each method on the common flaws, phi and r with 95% intervals
    head_c = [(r"Sample: method 1 / method 2 & $\rho_1$ & $\rho_2$ & $\varphi_{12}$ (95\% interval) "
               r"& $r_{12}$ (95\% interval) \\")]
    body_c = []
    # nde_pairs.csv, cell matrix, pairs of one inspector code dropped (cross_excl); the
    # row-total route of nde_r1.csv (cross) equals the all-pairs set of nde_pairs.csv (cross_all) and is checked
    cross_old = [x for x in r.rows("nde") if x["analysis"] == "cross"]
    pairs = list(dict.fromkeys(x["dataset"] for x in cross_old))
    prow = r.rows("pairs")
    excl = [x for x in prow if x["analysis"] == "cross_excl"]
    if list(dict.fromkeys(x["dataset"] for x in excl)) == pairs and len(pairs) == 11:
        ck.n_ok += 1
    else:
        ck.problem(f"TF: cross_excl pairs {list(dict.fromkeys(x['dataset'] for x in excl))} vs nde_r1 cross {pairs}")
    selfcheck = [x for x in prow if x["analysis"] == "check" and x["stat"].startswith("B_")]
    bad = [f"{x['dataset']} {x['stat']}" for x in selfcheck if x["note"] != "pass"]
    if len(selfcheck) == 3 * len(pairs) and not bad:
        ck.n_ok += 1
        ck.note(f"TF: the {len(selfcheck)} cross-method self-checks of r1_nde_pairs.py all pass")
    else:
        ck.problem(f"TF: nde_pairs.csv cross-method self-checks: {len(selfcheck)} rows, failing {bad}")
    n_r = 0
    r_names: list[str] = []
    for pr in pairs:
        c1, c2 = pr.split("x")
        g = {x["stat"]: x for x in excl if x["dataset"] == pr}
        old = {x["stat"]: x for x in cross_old if x["dataset"] == pr}
        al = {x["stat"]: x for x in prow if x["analysis"] == "cross_all" and x["dataset"] == pr}
        s1, m1 = NDE[c1].split(", ", 1)
        s2, m2 = NDE[c2].split(", ", 1)
        if s1 != s2:
            raise ValueError(f"cross pair {pr} spans two samples")
        for s in ("phi", "rho1", "rho2", "r"):
            ck.eq(f"TF {pr}: {s} nde_pairs cross_all vs nde_r1 cross (row totals)", r.f(al[s]["est"]),
                  r.f(old[s]["est"]))
        ck.note(f"TF {pr}: excl - all: phi {r.f(g['phi']['est']) - r.f(al['phi']['est']):+.5f}, rho1 "
                f"{r.f(g['rho1']['est']) - r.f(al['rho1']['est']):+.5f}, rho2 "
                f"{r.f(g['rho2']['est']) - r.f(al['rho2']['est']):+.5f}")
        # intervals of phi and r, and the rule for printing r12, from the two-way
        # bootstrap (flaws, method-1 columns, method-2 columns; cross_excl_twoway); points stay those of cross_excl
        tw2 = [x for x in prow if x["analysis"] == "cross_excl_twoway" and x["dataset"] == pr]
        tw = {x["stat"]: x for x in tw2}
        if sorted(x["stat"] for x in tw2) == ["phi", "r", "rho1", "rho2"]:
            ck.n_ok += 1
        else:
            ck.problem(f"TF {pr}: cross_excl_twoway stats {sorted(x['stat'] for x in tw2)} (want phi, r, rho1, rho2)")
            continue
        for s in ("phi", "rho1", "rho2", "r"):
            ck.eq(f"TF {pr}: {s} point cross_excl_twoway vs cross_excl", r.f(tw[s]["est"]), r.f(g[s]["est"]))
        for s in ("phi", "rho1", "rho2"):
            lo2, hi2, x2 = r.f(tw[s]["lo"]), r.f(tw[s]["hi"]), r.f(tw[s]["est"])
            if lo2 <= x2 <= hi2:
                ck.n_ok += 1
            else:
                ck.problem(f"TF {pr}: {s} two-way interval ({lo2:.4f}, {hi2:.4f}) misses the point {x2:.4f}")
            ck.note(f"TF {pr}: {s} two-way ({lo2:.4f}, {hi2:.4f}) {'contains' if lo2 <= 0 <= hi2 else 'excludes'} "
                    f"0; flaws only ({r.f(g[s]['lo']):.4f}, {r.f(g[s]['hi']):.4f})")
        m_und = re.search(r"r undefined \(rho1 or rho2 <= 0\) in ([0-9.]+) of draws", tw["r"]["note"])
        und = float(m_und.group(1)) if m_und else math.nan
        if m_und:
            ck.n_ok += 1
        else:
            ck.problem(f"TF {pr}: no undefined share in the note of cross_excl_twoway r")
        if r.f(g["rho1"]["est"]) > 0 and r.f(g["rho2"]["est"]) > 0:
            ck.close(f"TF {pr}: r = phi / sqrt(rho1 rho2)", r.f(g["r"]["est"]),
                     r.f(g["phi"]["est"]) / math.sqrt(r.f(g["rho1"]["est"]) * r.f(g["rho2"]["est"])), tol=1e-4)
        for c, k in ((c1, "rho1"), (c2, "rho2")):
            full = r.val("nde", analysis="miss", dataset=c, stat="rho")
            ck.eq(f"TF {pr}: {k} vs {c} pool rho", r.f(g[k]["est"]), full,
                  known="expected: the pair uses only the flaws inspected by both methods")
        # r12 only where both coefficients are clear of zero (lower ends of the 95% intervals of rho1 and rho2
        # above 0); otherwise the ratio phi / sqrt(rho1 rho2) is not informative. The lower ends are those of the
        # two-way bootstrap (cross_excl_twoway), as Table 4; so is the interval of r12
        clear = r.f(tw["rho1"]["lo"]) > 0 and r.f(tw["rho2"]["lo"]) > 0
        rcell = ci(r.f(g["r"]["est"]), r.f(tw["r"]["lo"]), r.f(tw["r"]["hi"])) if clear else NA
        n_r += clear
        if clear:
            r_names.append(pr)
            if und < 0.05:
                ck.n_ok += 1
            else:
                ck.problem(f"TF {pr}: r12 printed but r undefined in {und:.3f} of the two-way draws (>= 0.05)")
        ck.note(f"TF {pr}: two-way rho1 lo {r.f(tw['rho1']['lo']):.4f}, rho2 lo {r.f(tw['rho2']['lo']):.4f}; "
                f"r undefined in {und:.3f} of two-way draws -> r12 {'printed' if clear else NA}; "
                f"flaws-only rule would {'print' if r.f(g['rho1']['lo']) > 0 and r.f(g['rho2']['lo']) > 0 else 'not print'}")
        phicell = ci(r.f(g["phi"]["est"]), r.f(tw["phi"]["lo"]), r.f(tw["phi"]["hi"]))
        # read the printed cells back: their ends must be the two-way ends (3 decimals, sign kept)
        for lab, cell, s in (("phi", phicell, "phi"), ("r", rcell, "r")):
            if cell == NA:
                continue
            nums = [float(t) for t in re.findall(r"-?\d+\.\d+", cell.replace("$-$", "-"))]
            want = [r.f(g[s]["est"]), r.f(tw[s]["lo"]), r.f(tw[s]["hi"])]
            signs_ok = all((w < 0) == t.lstrip().startswith("-") for w, t in
                           zip(want[1:], re.findall(r"-?\d+\.\d+", cell.replace("$-$", "-"))[1:]))
            if len(nums) == 3 and all(abs(a - b) <= 5e-4 + 1e-12 for a, b in zip(nums, want)) and signs_ok:
                ck.n_ok += 1
            else:
                ck.problem(f"TF {pr}: printed {lab} cell '{cell}' vs point and two-way ends {want}")
        body_c.append(" & ".join([f"{s1}: {m1} / {m2}", coef(r.f(g["rho1"]["est"])), coef(r.f(g["rho2"]["est"])),
                                  phicell, rcell]) + r" \\")
    ck.note(f"TF: r12 printed for {n_r} of {len(pairs)} pairs (two-way rule): {', '.join(r_names) or 'none'}")
    return tabular("@{}p{4.6cm}cccc@{}", head_c, body_c), len(pairs), 5


# ---------------------------------------------------------------- worked example
# rows of worked_example.csv (r1_worked_example.py) in the printed order: (row, label, printed rho or "" when the
# rho cell is the stored parameter with its range)
WE_ROWS: tuple[tuple[str, str, str], ...] = (
    ("zero", "Zero dependence", "0"),
    ("low", "Low dependence", "1/20"),
    ("moderate", "Moderate dependence", "1/7"),
    ("high", "High dependence", "1/2"),
    ("meas5", r"Mean coefficient, five miss pools of Section~\ref{sec:size}", ""),
    ("cond", "Median coefficient, conditioned on crack size", ""),
    ("shared", "Shared distribution, EF 5 (2--10), no level", NA),
    ("modshared", r"Moderate dependence, $p$ drawn once from EF 5", "1/7"),
)
WE_RANGE = ("meas5", "cond", "shared")  # rows whose Reduction cell carries its range
WE_PS = ((0.01, "1e-02"), (0.001, "1e-03"))  # printed order: p = 10^-2, then 10^-3
WE_EF = (5.0, 2.0, 10.0)  # shared distribution: error factor and its range (r1_worked_example EF_MAIN, EF_LO, EF_HI)
WE_Z95 = 1.645  # sigma = ln EF / 1.645, as r1_worked_example.py and r1_psa_example.py
WE_REL = 1e-9  # relative tolerance of every worked-example check
WE_POOLS = ("latenta", "latentb", "footwear", "bloodmiss", "dermmiss")  # level_pooled.csv sets of the meas5 row
WE_COND = ("AET", "AUT", "AUA", "BET", "BEO", "BRT", "CUT", "CPT", "FEH", "FEA", "FUT")  # review block C, cond row
# Student t 0.975 quantiles used by the worked example (4 df) and the t intervals of sens5.csv (3 and 4 df); each is
# checked against the closed-form t distribution function (t_cdf)
T975: dict[int, float] = {3: 3.182446305284263, 4: 2.7764451051977987}


def t_cdf(t: float, df: int) -> float:
    """Student t distribution function in closed form for 3 and 4 degrees of freedom.

    Raises:
        ValueError: for any other number of degrees of freedom.
    """
    if df == 3:
        th = math.atan(t / math.sqrt(3.0))
        return 0.5 + (th + math.sin(th) * math.cos(th)) / math.pi
    if df == 4:
        u = 1.0 + t * t / 4.0
        return 0.5 + 0.375 * (t / math.sqrt(u)) * (1.0 - t * t / (12.0 * u))
    raise ValueError(f"t_cdf: no closed form for {df} degrees of freedom")


def check_t975(ck: Checker, label: str, dfs: tuple[int, ...]) -> None:
    """The constants of T975 for ``dfs`` are 0.975 quantiles (closed-form distribution function, absolute 1e-12)."""
    for df in dfs:
        q = T975[df]
        ck.close(f"{label}: t_(0.975,{df}) = {q:.12g} gives F(t) = 0.975", t_cdf(q, df), 0.975, tol=0.0, atol=1e-12)


def sci2(x: float) -> str:
    r"""Two significant digits in LaTeX scientific notation, ``$1.4\times10^{-3}$``.

    Rounded half up on the shortest decimal of ``x`` (the 10-digit text of the csv), so 0.000595 prints as
    ``$6.0\times10^{-4}$`` whatever its binary value.
    """
    d = Decimal(repr(x))
    e = d.adjusted()
    m = d.scaleb(-e).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    if m >= 10:
        m, e = (m / 10).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP), e + 1
    return rf"${m}\times10^{{{e}}}$"


def sig2(x: float) -> str:
    """Reduction factor: two significant digits below 100 (6.6, 17, 7.0, 2.0), a whole number with thousands commas
    from 100 up (100, 1,000, 384); rounded half up on the shortest decimal of ``x``."""
    d = Decimal(repr(x))
    if d < 100:
        q = d.quantize(Decimal(1).scaleb(d.adjusted() - 1), rounding=ROUND_HALF_UP)
        if q < 100:
            return f"{q:f}"
        d = q
    return f"{int(d.quantize(Decimal(1), rounding=ROUND_HALF_UP)):,}"


def readback(ck: Checker, label: str, cell: str, want: list[float]) -> None:
    """The numbers printed in ``cell`` are ``want`` rounded: each within half a unit of its last printed digit.

    Understands plain numbers with thousands commas, ``$-$``, ranges ``a--b`` and ``$m\\times10^{e}$``.
    """
    txt = cell.replace("--", " ~ ").replace("$-$", "-").replace(",", "\x00")
    sci = re.findall(r"\$(-?\d+\.\d+)\\times10\^\{(-?\d+)\}\$", txt)
    if sci:
        got = [(Decimal(m) * Decimal(10) ** int(e), Decimal(1).scaleb(Decimal(m).as_tuple().exponent + int(e)))
               for m, e in sci]
    else:
        # "\x00" stands for a comma: a thousands separator when followed by three digits, else a list separator
        txt = re.sub(r"(?<=\d)\x00(?=\d{3}(?!\d))", "", txt).replace("\x00", " ")
        nums = re.findall(r"-?\d+(?:\.\d+)?", txt)
        got = [(Decimal(n), Decimal(1).scaleb(Decimal(n).as_tuple().exponent)) for n in nums]
    ok = len(got) == len(want) and all(abs(g - Decimal(repr(w))) <= u / 2 + Decimal("1e-15")
                                       for (g, u), w in zip(got, want))
    ck.n_ok += ok
    if ok:
        LOG.info("  OK  %s: printed '%s' reads back to %s", label, cell, ", ".join(f"{w:.6g}" for w in want))
    else:
        ck.problem(f"{label}: printed '{cell}' does not read back to {want}")


def we_cv2(ef: float) -> float:
    """Squared coefficient of variation of a log-normal with error factor ``ef`` (r1_worked_example.cv2)."""
    return math.expm1((math.log(ef) / WE_Z95) ** 2)


def table6(r: Reader, ck: Checker, spike: Path) -> tuple[str, int, int]:
    """Worked example of Section 5 (file ``tab6_example``, Table 8 of the paper).

    HFE probability p c2 and reduction factor 1/c2 credited to a blind second review, for eight treatments of the
    review and p = 1e-2 and 1e-3, from ``worked_example.csv`` (``r1_worked_example.py``; its log must report 14
    self-checks, 0 BAD, and end with DONE). Every number used is recomputed (relative 1e-9): the parameter of each
    row from its source (THERP levels; the mean of the five pool coefficients of ``level_pooled.csv`` with the t
    interval on 4 df; median, min and max of ``review_updates.csv`` block C ``rho_cond``; error factors 5, 2, 10);
    c2 = p + rho (1 - p), joint = p c2, reduction = 1/c2 (shared: c2 = p (1 + CV^2); moderate on top of the shared
    distribution: joint = (1 - rho) p^2 (1 + CV^2) + rho p, rho = 1/7); every printed cell is read back.

    Args:
        r: Result files.
        ck: Checker.
        spike: Directory of worked_example.log.
    """
    wlog = (spike / "worked_example.log").read_text(encoding="utf-8").splitlines()
    if "== self-checks (14, 0 BAD)" in wlog and wlog[-1].strip() == "DONE":
        ck.n_ok += 1
        ck.note("T6: worked_example.log reports 14 self-checks, 0 BAD, and ends with DONE")
    else:
        ck.problem("T6: worked_example.log does not report 14 self-checks, 0 BAD, ending with DONE")
    we: dict[tuple[str, str, str], float] = {}
    for x in r.rows("worked"):
        k = (x["row"], x["p"], x["stat"])
        if k in we:
            ck.problem(f"T6: worked_example.csv row {k} occurs twice")
        we[k] = r.f(x["value"])
    check_t975(ck, "T6", (4,))
    # sources of the two measured rows
    five = [r.f(r.one("pooled", set=s, level="-", stat="rho")["est"]) for s in WE_POOLS]
    m5 = statistics.fmean(five)
    half5 = T975[4] * statistics.stdev(five) / math.sqrt(len(five))
    ck.close("T6 meas5: mean of the five pool rho vs level_pooled.csv miss_lowp5 mean_rho", m5,
             r.f(r.one("pooled", set="miss_lowp5", level="-", stat="mean_rho")["est"]), tol=WE_REL)
    cond = [r.val("review", block="C", dataset=d, stat="rho_cond") for d in WE_COND]
    source = {"meas5": (m5, m5 - half5, m5 + half5),
              "cond": (statistics.median(cond), min(cond), max(cond)),
              "shared": WE_EF, "modshared": (WE_EF[0],) * 3}
    rho_mod = 1.0 / 7.0

    def level_c2(p: float, rho: float) -> float:
        return p + rho * (1.0 - p)

    head = [r" & & \multicolumn{2}{c}{$p = 10^{-2}$} & \multicolumn{2}{c}{$p = 10^{-3}$} \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
            r"Treatment of the second review & $\rho$ & HFE probability & Reduction & HFE probability & Reduction \\"]
    body = []
    for row, label, rho_txt in WE_ROWS:
        cells = [label]
        for n_p, (p, pk) in enumerate(WE_PS):
            def g(stat: str, _key: tuple[str, str] = (row, pk)) -> float:
                return we[(*_key, stat)]

            lab = f"T6 {row} p={pk}"
            ck.close(f"{lab}: p of the row", float(pk), p, tol=WE_REL)
            par = (g("param"), g("param_lo"), g("param_hi"))
            if row in ("zero", "low", "moderate", "high"):
                want = (float(Fraction(rho_txt)),) * 3
            else:
                want = source[row]
            for s, a, b in zip(("param", "param_lo", "param_hi"), par, want):
                ck.close(f"{lab}: {s} vs its source", a, b, tol=WE_REL)
            # c2, joint and reduction (and the reduction range) from the parameter
            if row == "shared":
                c2s = [p * (1.0 + we_cv2(e)) for e in par]
                joint = p * c2s[0]
            elif row == "modshared":
                joint = (1.0 - rho_mod) * p * p * (1.0 + we_cv2(par[0])) + rho_mod * p
                c2s = [joint / p] * 3
            else:
                c2s = [level_c2(p, x) for x in par]
                joint = p * c2s[0]
            ck.close(f"{lab}: c2", g("c2"), c2s[0], tol=WE_REL)
            ck.close(f"{lab}: joint = p c2" if row != "modshared" else
                     f"{lab}: joint = (1 - 1/7) p^2 (1 + CV^2) + p/7", g("joint"), joint, tol=WE_REL)
            ck.close(f"{lab}: reduction = 1/c2", g("reduction"), 1.0 / c2s[0], tol=WE_REL)
            red_cell = sig2(g("reduction"))
            red_want = [g("reduction")]
            if row in WE_RANGE:
                lo_w, hi_w = 1.0 / max(c2s[1:]), 1.0 / min(c2s[1:])
                ck.close(f"{lab}: reduction_lo = 1/c2 at the upper end of the parameter", g("reduction_lo"), lo_w,
                         tol=WE_REL)
                ck.close(f"{lab}: reduction_hi = 1/c2 at the lower end of the parameter", g("reduction_hi"), hi_w,
                         tol=WE_REL)
                red_cell += f" ({sig2(g('reduction_lo'))}--{sig2(g('reduction_hi'))})"
                red_want += [g("reduction_lo"), g("reduction_hi")]
            hfe_cell = sci2(g("joint"))
            readback(ck, f"{lab}: HFE probability", hfe_cell, [g("joint")])
            readback(ck, f"{lab}: reduction", red_cell, red_want)
            if n_p == 0:
                if rho_txt == "":
                    rcell = f"{par[0]:.2f} ({par[1]:.2f}--{par[2]:.2f})"
                    readback(ck, f"{lab}: rho cell", rcell, list(par))
                elif rho_txt == NA:
                    rcell = NA
                else:
                    rcell = rho_txt
                    used = rho_mod if row == "modshared" else par[0]
                    ck.close(f"{lab}: printed rho {rho_txt} = value used", float(Fraction(rho_txt)), used, tol=WE_REL)
                cells.append(rcell)
            cells += [hfe_cell, red_cell]
        body.append(" & ".join(cells) + r" \\")
    ck.note(f"T6: {len(WE_ROWS)} rows, p = 1e-2 and 1e-3; meas5 t interval from the five pools "
            f"{', '.join(f'{v:.4f}' for v in five)}; cond from the 11 block C rho_cond values")
    return tabular("@{}l" + FILL + "ccccc@{}", head, body), len(WE_ROWS), 6


def table7(r: Reader, ck: Checker, pairs: list[dict[str, str]]) -> tuple[str, int, int]:
    """Published paired counts converted to coefficients (Table 7), Cooper 2022 left out.

    Rows: published_pairs.csv (Erland, Monson), published_lowp.csv (Kawado, Groth, Harris and French, Liao) and, in
    the different-person block, the public SACADA data (``sacada_t7_row``, ``sacada_r1.csv``). Two blocks under italic
    headings, a different person first, then the same person, each ordered by the error rate p (stable: ties keep
    the order in which the rows are built). The fourth column is ``Count`` and every cell carries its unit
    (``T7_UNIT`` for the published_pairs.csv rows: Monson's n_pairs are paired comparisons, Erland's are cracks seen
    by both inspectors).

    Args:
        r: Result files.
        ck: Checker.
        pairs: Rows of data/published/published_pairs.csv (raw paired counts).
    """
    head = [r"Source & Task and error & Second person & Count & $p$ & $c$ & $\rho$ \\",
            r" & & & & (\%) & (\%) & (95\% interval) \\"]
    rows: list[tuple[float, str, str]] = []
    for x in r.rows("pub"):
        if x["source"].startswith("Cooper"):
            ck.note(f"T7: left out {x['source']} ({x['domain']}, {x['error_mode']}): agreement on positive calls")
            continue
        src = x["source"].split()[0]
        p, c = r.f(x["p"]), r.f(x["c"])
        ck.close(f"T7 {x['source']} {x['domain']} {x['error_mode']} {x['pairing']}: rho = (c-p)/(1-p)",
                 r.f(x["rho"]), (c - p) / (1 - p), tol=0.0, atol=1e-4)
        raw_n = [y for y in pairs if (y["source"], y["domain"], y["error_mode"], y["pairing"])
                 == (x["source"], x["domain"], x["error_mode"], x["pairing"])]
        if len(raw_n) == 1:
            ck.eq(f"T7 {x['source']} {x['domain']} {x['error_mode']} {x['pairing']}: n_pairs published_r1 vs "
                  "published_pairs", r.f(x["n_pairs"]), float(raw_n[0]["n_pairs"]))
        else:
            ck.problem(f"T7 {x['source']} {x['domain']} {x['error_mode']} {x['pairing']}: {len(raw_n)} rows in "
                       "published_pairs.csv")
        role = "inspector" if "inspection" in x["domain"] else "examiner"
        who = {"same": f"Same {role}", "different": f"Another {role}"}[x["pairing"]]
        if c == 0:
            # total erroneous identifications over both examinations, from the raw paired counts
            raw = [y for y in pairs if (y["source"], y["domain"], y["error_mode"], y["pairing"])
                   == (x["source"], x["domain"], x["error_mode"], x["pairing"])]
            if len(raw) != 1 or int(raw[0]["both_err"]) != 0:
                raise ValueError(f"published_pairs.csv: no unique zero-repeat row for {x['source']} {x['domain']}")
            total = int(raw[0]["first_err"]) + int(raw[0]["second_err"])
            ck.eq(f"T7 {x['source']} {x['domain']}: n_pairs published_r1 vs published_pairs",
                  r.f(x["n_pairs"]), float(raw[0]["n_pairs"]))
            m = re.search(r"\b0/(\d+)", x["note"])
            if not m or int(m.group(1)) != total // 2:
                ck.problem(f"T7 {x['source']} {x['domain']}: note 0/N does not equal floor({total}/2)")
            ck.note(f"T7 {x['source']} {x['domain']}, {x['pairing']}: first {raw[0]['first_err']} + second "
                    f"{raw[0]['second_err']} = {total} erroneous identifications, both 0; note's 0/{m.group(1) if m else '?'}"
                    f" is floor({total}/2), used only for the upper bound")
            rho_cell, c_cell = f"none of {total} repeated", "0"
        else:
            rho_cell, c_cell = ci(r.f(x["rho"]), r.f(x["rho_lo"]), r.f(x["rho_hi"])), pct(c)
        rows.append((p, x["pairing"], " & ".join([CITE[src], f"{TASK[x['domain']]}, {ERROR[x['error_mode']]}", who,
                                                  f"{count(r.f(x['n_pairs']))} {T7_UNIT[src]}", pct_rate(p), c_cell,
                                                  rho_cell]) + r" \\"))
    rows += published_lowp_rows(r, ck)
    body: list[str] = []
    n_rows = 0
    for blk, (pairing, heading, word) in enumerate(T7_BLOCKS):
        part = sorted((t for t in rows if t[1] == pairing), key=lambda t: t[0])
        if blk:
            body.append(r"\midrule")
        body.append(r"\multicolumn{7}{l}{\textit{" + heading + r"}} \\")
        ck.note(f"T7 block '{heading}', row order (by p): " + "; ".join(
            f"{line.split(' & ')[0].split('~')[0]} | {line.split(' & ')[1]} | {line.split(' & ')[2]} | "
            f"{line.split(' & ')[3]} | p {p:.6f}" for p, _, line in part))
        for p, _, line in part:
            cells = line.split(" & ")
            # the Second person cell names the block; the Count cell is a number followed by its unit
            ck.n_ok += cells[2].startswith(word)
            if not cells[2].startswith(word):
                ck.problem(f"T7 block '{heading}': second person {cells[2]!r} does not start with {word!r}")
            m = re.fullmatch(r"[\d,]+ (errors|pairs|cracks|positions|events|ratings)", cells[3])
            ck.n_ok += bool(m)
            if not m:
                ck.problem(f"T7: count cell {cells[3]!r} has no unit")
            body.append(rag_second(line))
        if [t[0] for t in part] != sorted(t[0] for t in part) or not part:
            ck.problem(f"T7 block '{heading}': not ordered by p or empty")
        else:
            ck.n_ok += 1
        n_rows += len(part)
    if n_rows != len(rows) or {t[1] for t in rows} != {b[0] for b in T7_BLOCKS}:
        ck.problem(f"T7: {len(rows)} rows built, {n_rows} printed; pairings {sorted({t[1] for t in rows})}")
    else:
        ck.n_ok += 1
    spec = "@{}l" + FILL + f"p{{{T7_TASK_WIDTH}}}" + "lrrrc@{}"
    return tabular(spec, head, body), n_rows, 7


# width of the "Task and error" column of Table 7: every row on one line at \footnotesize
T7_TASK_WIDTH = "143.5pt"
# unit of the n_pairs count of published_pairs.csv by source (r1_published.py: n_pairs pairs of judgements
# on the same item; Monson: paired comparisons of one set, Erland: cracks inspected by both inspectors)
T7_UNIT = {"Monson": "pairs", "Erland": "cracks"}
# blocks of Table 7 (pairing, italic heading, first word of the Second person cell)
T7_BLOCKS = (("different", "A different person", "Another "), ("same", "The same person", "Same "))
LOWP_CITE = {"Kawado 2003": r"Kawado et al.~\cite{kawado2003comparison}",
             "Groth 2018": r"Groth~\cite{groth2018framework}",
             "Harris & French 1980": r"Harris and French~\cite{harris1980methodological}",
             "HRA empirical study (OSTI 1326362)": r"Liao et al.~\cite{liao2019assessment2}"}


SACADA_CITE = r"NRC~\cite{nrc2019sacadarelease}"


def sacada_t7_row(r: Reader, ck: Checker) -> tuple[float, str, str]:
    """Table 7 row of the public SACADA data: set all, weights trial of ``sacada_r1.csv``.

    Count = K; p = K/N (two decimals in %); c and rho printed with ``$\\geq$`` (lower bounds), rho with its
    95% interval. Every printed cell is read back to the csv.

    Returns:
        (p, pairing, row) as the other rows of ``published_lowp_rows``.
    """
    k, n = r.val("sacada", set="all", weights="-", stat="K"), r.val("sacada", set="all", weights="-", stat="N")
    p = r.val("sacada", set="all", weights="trial", stat="p")
    c2 = r.one("sacada", set="all", weights="trial", stat="c2")
    rho = r.one("sacada", set="all", weights="trial", stat="rho")
    ck.close("T7 SACADA: p = K / N", p, k / n, tol=1e-9)
    ck.close("T7 SACADA: rho = (c2 - p)/(1 - p)", r.f(rho["est"]), (r.f(c2["est"]) - p) / (1 - p), tol=1e-8)
    cells = ["Simulator training, unsatisfactory rating", "Another crew", f"{count(k)} ratings",
             pct_rate(p), r"$\geq$ " + pct(r.f(c2["est"])),
             r"$\geq$ " + ci(r.f(rho["est"]), r.f(rho["lo"]), r.f(rho["hi"]))]
    readback(ck, "T7 SACADA count", cells[2], [k])
    readback(ck, "T7 SACADA p (%)", cells[3], [100 * p])
    readback(ck, "T7 SACADA c (%)", cells[4], [100 * r.f(c2["est"])])
    readback(ck, "T7 SACADA rho", cells[5], [r.f(rho["est"]), r.f(rho["lo"]), r.f(rho["hi"])])
    return p, "different", " & ".join([SACADA_CITE] + cells) + r" \\"


def rag_second(line: str) -> str:
    """Ragged right for the second (``p{}``) column of a Table 7 row."""
    parts = line.split(" & ")
    parts[1] = r"\raggedright " + parts[1]
    return " & ".join(parts)


def published_lowp_rows(r: Reader, ck: Checker) -> list[tuple[float, str, str]]:
    """Rows of Table 7 from published_lowp.csv (r1_published_lowp.py), each with its p and pairing (block).

    Every printed number is read from the file and recomputed from the counts stored next to it.
    """
    def q(src: str, qty: str, kind: str = "") -> dict[str, str]:
        cond = {"source": src, "quantity": qty}
        if kind:
            cond["kind"] = kind
        return r.one("lowp", **cond)

    def v(src: str, qty: str, kind: str = "") -> float:
        return r.f(q(src, qty, kind)["value"])

    def rho_of(c: float, p: float) -> float:
        return (c - p) / (1 - p)

    out: list[tuple[float, str, str]] = []
    # Kawado 2003: another operator, then the same operator
    k = "Kawado 2003"
    n, p = v(k, "n_errors"), v(k, "p")
    ck.close("T7 Kawado: p = n_errors / n_fields", p, n / v(k, "n_fields"), tol=1e-6)
    for arm, who, pairing in (("other", "Another operator", "different"), ("same", "Same operator", "same")):
        c2, rho = q(k, f"{arm}.c2"), q(k, f"{arm}.rho")
        nm = v(k, f"{arm}.nmissed")
        ck.close(f"T7 Kawado {arm}: nmissed = round(n x (1 - detect))", nm,
                 round(n * (1 - v(k, f"{arm}.detect"))), tol=0.0, atol=0.0)
        # the counts of Table 2 of Kawado et al. are in the file; the miss count is their difference
        ck.close(f"T7 Kawado {arm}: nmissed = n_errors - ncorrect", nm, n - v(k, f"{arm}.ncorrect"), tol=0.0,
                 atol=0.0)
        ck.close(f"T7 Kawado {arm}: c2 = nmissed / n", r.f(c2["value"]), nm / n, tol=1e-6)
        for col in ("value", "lo", "hi"):
            ck.close(f"T7 Kawado {arm}: rho {col} = (c2 {col} - p)/(1 - p)", r.f(rho[col]),
                     rho_of(r.f(c2[col]), p), tol=1e-6)
        # lower bounds, as the Harris and French row (the first-entry errors are only those
        # found by one of four verification passes); the file's note must say so
        if "lower bound" in c2["note"]:
            ck.n_ok += 1
        else:
            ck.problem(f"T7 Kawado {arm}: c2 note does not call c2 and rho lower bounds: {c2['note']!r}")
        out.append((p, pairing, " & ".join([LOWP_CITE[k], "Data entry, wrong field value", who, f"{count(n)} errors",
                                   pct_rate(p), r"$\geq$ " + pct(r.f(c2["value"])),
                                   r"$\geq$ " + ci(r.f(rho["value"]), r.f(rho["lo"]), r.f(rho["hi"]))]) + r" \\"))
    # Groth 2018 (SACADA): bounds only
    g = "Groth 2018"
    n, p = v(g, "n_unsat"), v(g, "p")
    ck.close("T7 Groth: p = n_unsat / n_crew_toe", p, n / v(g, "n_crew_toe"), tol=1e-6)
    crews = v(g, "crews")
    ck.close("T7 Groth: crews = n_crew_toe / n_toe", crews, v(g, "n_crew_toe") / v(g, "n_toe"), tol=1e-6)
    c_lo, c_hi = v(g, "c2", "lower_bound"), v(g, "c2", "upper_bound")
    ck.close("T7 Groth: c2 lower = pairs / (n (crews - 1))", c_lo, v(g, "pairs", "lower_bound") / (n * (crews - 1)),
             tol=1e-6)
    ck.close("T7 Groth: c2 upper = pairs_packed / (n (crews - 1))", c_hi,
             v(g, "pairs_packed", "upper_bound") / (n * (crews - 1)), tol=1e-6)
    r_lo, r_hi = v(g, "rho", "lower_bound"), v(g, "rho", "upper_bound")
    ck.close("T7 Groth: rho lower = (c2 lower - p)/(1 - p)", r_lo, rho_of(c_lo, p), tol=1e-6)
    ck.close("T7 Groth: rho upper = (c2 upper - p)/(1 - p)", r_hi, rho_of(c_hi, p), tol=1e-6)
    out.append((p, "different", " & ".join([LOWP_CITE[g], "Simulator training, unsatisfactory rating", "Another crew",
                               f"{count(n)} ratings", pct_rate(p), f"{pct(c_lo)}--{pct(c_hi)}",
                               f"{coef(r_lo)}--{coef(r_hi)} (bounds)"]) + r" \\"))
    # the public SACADA data (sacada_r1.csv of r1_sacada.py), all five functions, weighted by
    # performance; c2 and rho at the level of contexts are lower bounds of those of training elements
    out.append(sacada_t7_row(r, ck))
    # Harris and French 1980: lower bounds
    h = "Harris & French 1980"
    n, p = v(h, "n_same_wrong"), v(h, "p")
    c_lo, r_lo = v(h, "c2", "lower_bound"), v(h, "rho", "lower_bound")
    ck.close("T7 Harris: c2 lower = n_same_wrong / (3 n_positions p)", c_lo, n / (3 * v(h, "n_positions") * p),
             tol=1e-6)
    ck.close("T7 Harris: rho lower = (c2 - p)/(1 - p)", r_lo, rho_of(c_lo, p), tol=1e-6)
    out.append((p, "different", " & ".join([LOWP_CITE[h], "Medical coding, same wrong code", "Another coder",
                               f"{count(n)} positions", pct_rate(p), r"$\geq$ " + pct(c_lo),
                               r"$\geq$ " + coef(r_lo)]) + r" \\"))
    # Liao et al. 2019 (HRA empirical study): events
    e = "HRA empirical study (OSTI 1326362)"
    n, p = v(e, "n_events"), v(e, "p")
    c2, rho = q(e, "c2"), q(e, "rho")
    ck.close("T7 Liao: rho = (c2 - p)/(1 - p) (point; the interval is the event bootstrap)", r.f(rho["value"]),
             rho_of(r.f(c2["value"]), p), tol=1e-6)
    out.append((p, "different", " & ".join([LOWP_CITE[e], "Control-room events, crew failure", "Another crew",
                               f"{count(n)} events", pct_rate(p), pct(r.f(c2["value"])),
                               ci(r.f(rho["value"]), r.f(rho["lo"]), r.f(rho["hi"]))]) + r" \\"))
    return out


def table_b(r: Reader, ck: Checker, cv: CoverIndex, j_seen: dict[str, float] | None = None) -> tuple[str, int, int]:
    """Coverage and bias of every item pool (Table S2), one layout for all rows.

    Columns: I; J (persons in the person-side moment, n_j >= 3); coverage of the 95% interval for rho_item with
    the items resampled and two-way; mean bias of the moment estimator in the simulation (mean estimate minus
    model value); -b, where b = rho/I + rho_person/J is the approximate bias term (order of the bias); coverage of the two-way 95%
    interval for rho_person. One simulation of 300 data sets per pool: twoway_cover.csv (four forensic miss pools),
    cover_extra.csv (bloodstain false prompt, both dermoscopy pools), nde_twoway_cover.csv (21 inspection pools).

    Args:
        r: Result files.
        ck: Checker.
        cv: Coverage rows of the three files (cover_index).
        j_seen: If given, filled with the printed J of each forensic and dermoscopy pool (pool name -> J).
    """
    head = [r" & & & \multicolumn{2}{c}{Coverage, " + RHO_I + r"} & & & Coverage, \\",
            r"\cmidrule(lr){4-5}",
            r"Item pool & $I$ & $J$ & Items & Two- & Mean & $-b$ & " + RHO_P + r", \\",
            r" & & & only & way & bias & & two-way \\"]
    f = Reader.f
    missing: list[str] = []
    cov2: dict[str, float] = {}
    bias_b: dict[str, list[float]] = {"miss": [], "false_call": []}

    def cells(lab: str, ds: str, mode: str, rho: float, rhop: float, b: float) -> list[str]:
        """The five simulation and bias cells of one pool, each checked."""
        out = []
        for sch in ("items", "twoway"):
            c = cover(cv, ck, lab, (ds, mode, "rho", sch))
            out.append(coef(c, 3))
            if math.isnan(c):
                missing.append(f"{lab}: rho / {sch}")
        truth(ck, lab, cv.get((ds, mode, "rho", "twoway")), rho)
        truth(ck, lab, cv.get((ds, mode, "rho_person", "twoway")), rhop)
        xs = {s: cv.get((ds, mode, "rho", s)) for s in ("items", "persons", "twoway")}
        bias = f(xs["twoway"]["bias"]) if xs["twoway"] else math.nan
        for s in ("items", "persons"):
            if xs[s] is not None and xs["twoway"] is not None:
                ck.eq(f"{lab}: mean bias of rho the same in scheme {s} and twoway", f(xs[s]["bias"]), bias)
        if math.isnan(bias):
            missing.append(f"{lab}: mean bias")
        cp = cover(cv, ck, lab, (ds, mode, "rho_person", "twoway"))
        if math.isnan(cp):
            missing.append(f"{lab}: rho_person / twoway")
        cov2[lab] = f(xs["twoway"]["coverage_all"]) if xs["twoway"] else math.nan
        return [*out, coef(bias, 4), coef(-b, 4), coef(cp, 3)]

    body = [r"\multicolumn{8}{l}{\textit{Forensic examination and dermoscopy}} \\"]
    rng1: dict[str, list[float]] = {"items": [], "twoway": []}
    for key in FORENSIC_MISS + [("blood", "FalsePrompt_D")]:
        name = pool_name(r, *FORENSIC[key])
        t = r.one("twoway", dataset=key[0], mode=key[1], denom="PRES")
        ni, nj = f(t["n_items"]), f(t["n_persons_ge3"])
        b = f(t["rho"]) / ni + f(t["rho_person"]) / nj
        for sch in ("items", "twoway"):
            x = cv.get((key[0], key[1], "rho", sch))
            if x is not None:
                rng1[sch].append(f(x["coverage_all"]))
        if j_seen is not None:
            j_seen[show(name)] = nj
        ck.note(f"TB {name}: J = n_persons_ge3 {nj:g} (n_persons {t['n_persons']}); "
                f"b = rho/I + rho_person/J = {b:.5f}")
        body.append(" & ".join([name, count(ni), count(nj), *cells(f"TB {name}", key[0], key[1], f(t["rho"]),
                                                                    f(t["rho_person"]), b)]) + r" \\")
    ck.note(f"TB forensic pools, first simulation: items only {min(rng1['items']):.3f} to {max(rng1['items']):.3f}, "
            f"two-way {min(rng1['twoway']):.3f} to {max(rng1['twoway']):.3f} (text: 0.79-0.92 and 0.95-0.99)")
    if (f"{min(rng1['items']):.2f}", f"{max(rng1['items']):.2f}", f"{min(rng1['twoway']):.2f}",
            f"{max(rng1['twoway']):.2f}") == ("0.79", "0.92", "0.95", "0.99"):
        ck.n_ok += 1
    else:
        ck.problem("TB forensic first-simulation ranges differ from the text (0.79-0.92, 0.95-0.99)")
    for mode in ("miss", "fp"):
        d = r.one("derm", mode=mode, denom="PRES")
        name = show(pool_name(r, *DERM[mode]))
        ni, nj = f(d["n_items"]), f(d["n_persons"])
        # every dermatologist read every lesion, so all 40 enter the person-side moment
        ck.eq(f"TB {name}: n_resp = I x J (every reader read every lesion)", f(d["n_resp"]), ni * nj)
        if j_seen is not None:
            j_seen[name] = nj
        b = f(d["rho"]) / ni + f(d["rho_person"]) / nj
        body.append(" & ".join([name, count(ni), count(nj), *cells(f"TB {name}", "derm_kurvers2016", mode,
                                                                    f(d["rho"]), f(d["rho_person"]), b)]) + r" \\")
    tw = {(x["dataset"], x["mode"]): x for x in r.rows("ndetw")}
    ex = {(x["dataset"], x["mode"], x["stat"]): x for x in r.rows("ndeextra") if x["analysis"] == "bias"}
    nde: dict[str, float] = {}
    for mode, heading in (("miss", "Aircraft inspection, misses"), ("false_call", "Aircraft inspection, false alarms")):
        body += [r"\midrule", r"\multicolumn{8}{l}{\textit{" + heading + r"}} \\"]
        for code in (c for c, m, _ in NDE_POOLS if m == mode):
            t, lab = tw[(code, mode)], f"TB {code} {mode}"
            ni, nj = f(t["n_items"]), f(t["n_persons_ge3"])
            rho, rhop = f(t["rho"]), f(t["rho_person"])
            b = f(ex[(code, mode, "b")]["est"])
            ck.close(f"{lab}: b nde_twoway_extra = rho/I + rho_person/J", b, rho / ni + rhop / nj, tol=1e-8)
            ck.close(f"{lab}: b_item = rho/I", f(ex[(code, mode, "b_item")]["est"]), rho / ni, tol=1e-8, atol=1e-12)
            ck.close(f"{lab}: b_person = rho_person/J", f(ex[(code, mode, "b_person")]["est"]), rhop / nj, tol=1e-8)
            mi = re.search(r"\bI=(\d+)", ex[(code, mode, "b_item")]["note"])
            mj = re.search(r"\bJ=(\d+)", ex[(code, mode, "b_person")]["note"])
            if mi and mj and (int(mi.group(1)), int(mj.group(1))) == (ni, nj):
                ck.n_ok += 1
            else:
                ck.problem(f"{lab}: I, J in the notes of nde_twoway_extra.csv differ from {ni:g}, {nj:g}")
            bias_b[mode].append(b)
            body.append(" & ".join([NDE[code], count(ni), count(nj), *cells(lab, code, mode, rho, rhop, b)]) + r" \\")
            nde[lab] = cov2[lab]
    # values given in the paper: 19 of the 21 inspection pools at 0.93-1.00; E eddy current misses 0.76 and
    # F ultrasonic misses 0.89
    low = sorted(k for k, v in nde.items() if v < 0.90)
    rest = [v for k, v in nde.items() if v >= 0.90]
    got = (len(nde), low, f"{min(rest):.2f}", f"{max(rest):.2f}", f"{nde.get('TB EEH miss', math.nan):.2f}",
           f"{nde.get('TB FUT miss', math.nan):.2f}")
    ck.note(f"TB inspection pools, two-way coverage of rho_item: {got}")
    if got == (21, ["TB EEH miss", "TB FUT miss"], "0.93", "1.00", "0.76", "0.89"):
        ck.n_ok += 1
    else:
        ck.problem(f"TB inspection two-way coverage differs from the text (21 pools, EEH and FUT misses below 0.90 "
                   f"at 0.76 and 0.89, the others 0.93-1.00): {got}")
    for mode, v in bias_b.items():
        ck.note(f"TB {mode}: approximate bias term b over {len(v)} inspection pools {min(v):.5f} to {max(v):.5f}")
    if missing:
        ck.note(f"TB cells without a value ({NA}): {missing}")
    else:
        ck.note("TB: every cell has a value")
    # p{4.0cm}: most inspection names on one line; estimated about 350 pt in all (upright text width 360 pt)
    spec = seps([r"p{4.0cm}"] + ["r"] * 2 + ["c"] * 5, "5pt")
    return tabular(spec, head, body), len(FORENSIC_MISS) + 3 + len(NDE_POOLS), 8


def table_c(r: Reader, ck: Checker) -> tuple[str, int, int]:
    """Crack sizes of the 13 miss pools (Table S6), from pool_sizes.csv written by r1_pool_sizes.py."""
    sizes = {x["dataset"]: x for x in r.rows("sizes")}
    if list(sizes) != MISS_CODES:
        ck.problem(f"TC: pool_sizes.csv data sets {list(sizes)} differ from the miss pools of Table 4")
    head = [r" & & \multicolumn{3}{c}{Size, mm} & \\", r"\cmidrule(lr){3-5}",
            r"Pool & Cracks & min & median & max & Geometric SD \\"]
    body = []
    for code in MISS_CODES:
        x = sizes[code]
        n = r.f(x["n_cracks"])
        # the count must be the one of the size conditioning (r1_nde.py); E pools: the miss pool (no conditioning)
        cond = [y for y in r.rows("nde") if y["dataset"] == code and y["stat"] == "rho"
                and y["analysis"] in ("cond_catalogued_all", "bb_catalogued")]
        cond = cond or [y for y in r.rows("nde") if y["dataset"] == code and y["stat"] == "rho"
                        and y["analysis"] == "miss"]
        for y in cond:
            ck.eq(f"TC {code}: cracks pool_sizes vs nde_r1 {y['analysis']} n_items", n, r.f(y["n_items"]))
        for u in ("min", "median", "max"):
            ck.close(f"TC {code}: {u} mm = 25.4 x in", r.f(x[f"{u}_mm"]), 25.4 * r.f(x[f"{u}_in"]), tol=1e-5)
        ck.close(f"TC {code}: geo_sd = exp(sd_ln)", r.f(x["geo_sd"]), math.exp(r.f(x["sd_ln"])), tol=1e-5)
        body.append(" & ".join([NDE[code], count(n), coef(r.f(x["min_mm"]), 1), coef(r.f(x["median_mm"]), 1),
                                coef(r.f(x["max_mm"]), 1), coef(r.f(x["geo_sd"]), 2)]) + r" \\")
    return tabular("@{}p{4.2cm}rcccc@{}", head, body), len(body), 6


def table_e(r: Reader, ck: Checker) -> tuple[str, int, int]:
    """Two parts of the coefficient for the 13 miss pools (Table S7), from decomp.csv written by r1_decomp.py."""
    by: dict[str, dict[str, float]] = {}
    for x in r.rows("decomp"):
        if x["block"] == "pool":
            by.setdefault(x["pool"], {})[x["stat"]] = r.f(x["value"])
    if list(by) != MISS_CODES:
        ck.problem(f"TE: decomp.csv pools {list(by)} differ from the miss pools of Table 4")
    head = [r"Pool & Flaws & $\rho$ & $\rho_{\mathrm{size}}$ & $\rho_{\mathrm{cond}}$ & Predicted \\"]
    body = []
    for code in MISS_CODES:
        d = by[code]
        ck.close(f"TE {code}: pred = rho_s + (1 - rho_s) c", d["pred"],
                 d["rho_size"] + (1 - d["rho_size"]) * d["c_other"], tol=1e-6)
        miss = [y for y in r.rows("nde") if y["dataset"] == code and y["analysis"] == "miss" and y["stat"] == "rho"]
        for y in miss:
            ck.close(f"TE {code}: rho decomp vs nde_r1 miss", d["rho"], r.f(y["est"]), tol=1e-5)  # nde_r1.csv prints 6 significant digits
        rc = NA if math.isnan(d["rho_cond"]) else coef(d["rho_cond"], 3)
        body.append(" & ".join([NDE[code], count(d["I"]), coef(d["rho"], 3), coef(d["rho_size"], 3), rc,
                                coef(d["pred"], 3)]) + r" \\")
    return tabular("@{}p{4.2cm}rcccc@{}", head, body), len(body), 6


# ---------------------------------------------------------------- sensitivity of the five-pool mean
# rows of tabG_sens5 in the printed order: (variant, set of sens5.csv, label); a \midrule precedes rule B
SENS_ROWS: tuple[tuple[str, str, str], ...] = (
    ("V0", "V0", "Main analysis"),
    ("V1", "V1", "No-value answers left out"),
    ("V3", "V3", "Complete examiners only"),
    ("V4", "V4", "All ordered pairs pooled"),
    ("V5", "V5", "Latent-print studies counted as one task"),
    ("V6", "V6_minus_latenta", "Without latent prints 2011"),
    ("V6", "V6_minus_latentb", "Without latent prints 2025"),
    ("V6", "V6_minus_footwear", "Without footwear"),
    ("V6", "V6_minus_bloodmiss", "Without bloodstain"),
    ("V6", "V6_minus_dermmiss", "Without dermoscopy"),
    ("V2", "V2", "Rule B"),
)
SENS_RULE_BEFORE = "V2"  # \midrule before this variant
SENS_POOLS = ("latenta", "latentb", "footwear", "bloodmiss", "dermmiss")
SENS_LEVELS = (("zero", 0.0), ("low", 0.05), ("mod", 1.0 / 7.0))  # gm_ratio columns Zero, Low, Moderate


def table_g(r: Reader, ck: Checker) -> tuple[str, int, int]:
    """Sensitivity of the mean item-side coefficient of the five decisive miss pools (supplementary ``tabG_sens5``).

    From ``sens5.csv`` (``r1_sens5.py``), rows ``row == pooled``: ``mean_rho`` (point and percentile interval of the
    replicate means, i.e. within pools), ``t_rho`` (mean +- t_(0.975, k-1) sd / sqrt(k) over the per-task points:
    a sample of tasks) and ``gm_ratio`` at the levels zero, low, moderate. Checks: every printed cell reads back to
    the csv; ``t_rho`` equals ``mean_rho`` at the point and is recomputed from the per-task points of the row (V0-V4
    their five pools; V5 the mean of the two latent-print pools, which must equal ``rho_task``, and the other three;
    V6 the V0 points without the dropped pool), with sd against the note; each geometric-mean ratio point recomputed
    from the per-pool p and c2 in the same way; k against the note; V0 against ``level_pooled.csv`` ``miss_lowp5``
    (mean_rho and the three gm_ratio, est, lo, hi) and V6 against its ``miss_lowp5_minus_*`` mean_rho rows.
    """
    rows: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for x in r.rows("sens5"):
        k = (x["set"], x["row"], x["level"], x["stat"])
        if k in rows:
            ck.problem(f"TG: sens5.csv row {k} occurs twice")
        rows[k] = x
    f = Reader.f
    check_t975(ck, "TG", (3, 4))
    head = [r" & & & & & \multicolumn{3}{c}{Geometric mean of level $c_2$ / measured $c_2$} \\",
            r"\cmidrule(lr){6-8}",
            r"Analysis & Pools & Mean $\rho$ & Within pools & Sample of tasks & Zero & Low & Moderate \\"]
    body: list[str] = []
    lp = {(x["set"], x["level"], x["stat"]): x for x in r.rows("pooled")}

    def pools_of(variant: str, set_name: str) -> list[list[tuple[float, float, float]]]:
        """Per task, the (p, c2, rho) points of its pools."""
        def pt(s: str, code: str) -> tuple[float, float, float]:
            return tuple(f(rows[(s, code, "-", st)]["est"]) for st in ("p", "c2", "rho"))  # type: ignore[return-value]

        if variant == "V6":
            drop = set_name.removeprefix("V6_minus_")
            return [[pt("V0", c)] for c in SENS_POOLS if c != drop]
        if variant == "V5":
            return [[pt("V5", "latenta"), pt("V5", "latentb")]] + [[pt("V5", c)] for c in SENS_POOLS[2:]]
        return [[pt(set_name, c)] for c in SENS_POOLS]

    for variant, set_name, label in SENS_ROWS:
        lab = f"TG {set_name}"
        mean = rows[(set_name, "pooled", "-", "mean_rho")]
        tr = rows[(set_name, "pooled", "-", "t_rho")]
        if variant != set_name.split("_")[0]:
            ck.problem(f"{lab}: variant {variant} does not match the set")
        tasks = pools_of(variant, set_name)
        k = len(tasks)
        m_k = re.search(r"mean over (\d+) tasks", mean["note"])
        if m_k and int(m_k.group(1)) == k:
            ck.n_ok += 1
        else:
            ck.problem(f"{lab}: k = {k} tasks, note says {mean['note']!r}")
        if variant == "V5":
            rt = rows[(set_name, "latenta+latentb", "-", "rho_task")]
            ck.close(f"{lab}: rho_task = mean of the two latent-print rho", f(rt["est"]),
                     statistics.fmean(t[2] for t in tasks[0]), tol=1e-9)
        pts = [statistics.fmean(t[2] for t in task) for task in tasks]
        est, sd = statistics.fmean(pts), statistics.stdev(pts)
        half = T975[k - 1] * sd / math.sqrt(k)
        ck.close(f"{lab}: mean_rho = mean of the {k} per-task points", f(mean["est"]), est, tol=1e-9)
        ck.close(f"{lab}: t_rho point = mean_rho point", f(tr["est"]), f(mean["est"]), tol=1e-12)
        m_sd = re.search(r"sd ([0-9.]+); t ([0-9.]+)", tr["note"])
        if m_sd:
            ck.close(f"{lab}: sd of the per-task points vs note", float(m_sd.group(1)), sd, tol=0.0, atol=5e-9)
            ck.close(f"{lab}: t quantile vs note", float(m_sd.group(2)), T975[k - 1], tol=0.0, atol=5e-7)
        else:
            ck.problem(f"{lab}: no sd and t in the t_rho note {tr['note']!r}")
        ck.close(f"{lab}: t interval lo = mean - t sd / sqrt(k)", f(tr["lo"]), est - half, tol=1e-8)
        ck.close(f"{lab}: t interval hi = mean + t sd / sqrt(k)", f(tr["hi"]), est + half, tol=1e-8)
        if f(mean["lo"]) <= f(mean["est"]) <= f(mean["hi"]):
            ck.n_ok += 1
        else:
            ck.problem(f"{lab}: mean_rho interval does not contain its point")
        cells = [label, count(k), coef(f(mean["est"])), f"({bound(f(mean['lo']))}, {bound(f(mean['hi']))})",
                 f"({bound(f(tr['lo']))}, {bound(f(tr['hi']))})"]
        readback(ck, f"{lab}: Mean rho", cells[2], [f(mean["est"])])
        readback(ck, f"{lab}: Within pools", cells[3], [f(mean["lo"]), f(mean["hi"])])
        readback(ck, f"{lab}: Sample of tasks", cells[4], [f(tr["lo"]), f(tr["hi"])])
        for lv, rho_l in SENS_LEVELS:
            gr = rows[(set_name, "pooled", lv, "gm_ratio")]
            m_l = re.search(r"rho_level=([0-9.]+)", gr["note"])
            if m_l and abs(float(m_l.group(1)) - rho_l) < 5e-7:
                ck.n_ok += 1
            else:
                ck.problem(f"{lab} {lv}: rho_level in the note {gr['note']!r} is not {rho_l:.6f}")
            g0 = math.exp(statistics.fmean(statistics.fmean(math.log((p + rho_l * (1 - p)) / c2) for p, c2, _ in task)
                                           for task in tasks))
            ck.close(f"{lab} {lv}: gm_ratio point recomputed from the per-pool p and c2", f(gr["est"]), g0, tol=1e-8)
            cell = ci(f(gr["est"]), f(gr["lo"]), f(gr["hi"]), nd=2)
            readback(ck, f"{lab} {lv}: gm_ratio cell", cell, [f(gr["est"]), f(gr["lo"]), f(gr["hi"])])
            cells.append(cell)
        # against level_pooled.csv (written by r1_level_pooled.py)
        lset = {"V0": "miss_lowp5"}.get(set_name) or (
            "miss_lowp5_minus_" + set_name.removeprefix("V6_minus_") if variant == "V6" else "")
        if lset:
            ref = lp[(lset, "-", "mean_rho")]
            for s in ("est", "lo", "hi"):
                ck.close(f"{lab}: mean_rho {s} vs level_pooled.csv {lset}", f(mean[s]), f(ref[s]), tol=1e-9)
            if set_name == "V0":
                for lv, _ in SENS_LEVELS:
                    ref = lp[(lset, lv, "gm_ratio")]
                    for s in ("est", "lo", "hi"):
                        ck.close(f"{lab}: gm_ratio {lv} {s} vs level_pooled.csv {lset}",
                                 f(rows[(set_name, "pooled", lv, "gm_ratio")][s]), f(ref[s]), tol=1e-9)
        if variant == SENS_RULE_BEFORE:
            body.append(r"\midrule")
        body.append(" & ".join(cells) + r" \\")
        ck.note(f"{lab} ({label}): k {k}, mean {f(mean['est']):.4f}, within pools ({f(mean['lo']):.4f}, "
                f"{f(mean['hi']):.4f}), t ({f(tr['lo']):.4f}, {f(tr['hi']):.4f})")
    sets = {x["set"] for x in r.rows("sens5")}
    if sets == {s for _, s, _ in SENS_ROWS}:
        ck.n_ok += 1
    else:
        ck.problem(f"TG: sets of sens5.csv {sorted(sets)} differ from the rows of the table")
    # landscape page (541 pt): 5 pt between columns; the label column as wide as the page allows
    spec = seps([r"p{4.6cm}", "r", "c", "c", "c", "c", "c", "c"], "5pt")
    return tabular(spec, head, body), len(SENS_ROWS), 8


# ---------------------------------------------------------------- not-inspected cells
NOTINSP_FEW = 10  # r1_nde_notinsp.FEW_KEPT: fewer inspectors kept are marked
NOTINSP_MARK = r"$^{a}$"
NOTINSP_BLANKS = 2616  # r1_nde_notinsp.TOTAL_BLANKS


def table_h(r: Reader, ck: Checker) -> tuple[str, int, int]:
    """Not-inspected cells of the 13 Air Force miss pools (file ``tabH_notinsp``, Table S5).

    From ``nde_notinsp.csv`` (``r1_nde_notinsp.py``), rows and names as Table 4. Columns: blank share over all
    inspector columns of the figure (``blank_share``, ``all_columns``, in %); Spearman correlation of the flaw blank
    share with the flaw error rate (``flaw``, ``r_flaw``, 95% interval over flaw resamples) and of the inspector
    blank share with the inspector error rate (``insp``, ``r_insp``, 95% interval over inspector resamples), 2
    decimals; rho_item on all inspectors (``sens``, ``rho_main``, the point of ``nde_twoway_r1.csv``); rho_item on
    the inspectors with at most 10% blank (``sens``, ``rho_full90``, two-way 95% interval); the number of those
    inspectors (its ``n``; fewer than 10 marked ``a``). Checks: counts against ``nde_twoway_r1.csv``; blank share =
    blanks / (flaws x columns); intervals contain their points; ``rho_main`` and its interval equal
    ``nde_twoway_r1.csv``; the kept count against ``n_t_le_0.1`` and the note, and the FLAG of the note; every
    printed cell read back to the csv.
    """
    rows: dict[tuple[str, str, str], dict[str, str]] = {}
    for x in r.rows("notinsp"):
        k = (x["pool"], x["analysis"], x["stat"])
        if k in rows:
            ck.problem(f"TH: nde_notinsp.csv row {k} occurs twice")
        rows[k] = x
    f = Reader.f
    tw = {(x["dataset"], x["mode"]): x for x in r.rows("ndetw")}
    allb = rows.get(("ALL", "count", "n_blank_16_figures"))
    if allb is not None and f(allb["est"]) == NOTINSP_BLANKS:
        ck.n_ok += 1
    else:
        ck.problem(f"TH: blanks over the 16 figures {allb and allb['est']} (want {NOTINSP_BLANKS})")
    miss = sorted({p for p, _, _ in rows if p.endswith("/miss")})
    if miss == sorted(f"{c}/miss" for c in MISS_CODES):
        ck.n_ok += 1
    else:
        ck.problem(f"TH: miss pools of nde_notinsp.csv {miss} differ from Table 4")
    head = [r"Pool & Blank & Spearman, & Spearman, & " + RHO_I + r", & " + RHO_I + r", inspectors & Inspectors \\",
            r" & share & flaws & inspectors & all & with $\leq$10\% blank & kept \\",
            r" & (\%) & (95\% interval) & (95\% interval) & inspectors & (95\% interval) & \\"]
    body: list[str] = []
    n_marked = 0
    for code in MISS_CODES:
        pool, lab = f"{code}/miss", f"TH {code} miss"
        t = tw[(code, "miss")]

        def g(analysis: str, stat: str, _pool: str = pool) -> dict[str, str]:
            return rows[(_pool, analysis, stat)]

        nf, nc = f(g("count", "n_flaws")["est"]), f(g("count", "n_columns_all")["est"])
        for s, col in (("n_flaws", "n_items"), ("n_inspections", "n_resp"), ("n_errors", "n_err")):
            ck.eq(f"{lab}: {s} vs nde_twoway_r1 {col}", f(g("count", s)["est"]), f(t[col]))
        bs = g("blank_share", "all_columns")
        ck.eq(f"{lab}: blank share n = flaws x columns", f(bs["n"]), nf * nc)
        ck.close(f"{lab}: blank share = blanks / (flaws x columns)", f(bs["est"]),
                 f(g("count", "n_blank")["est"]) / (nf * nc), tol=1e-9)
        rf, ri = g("flaw", "r_flaw"), g("insp", "r_insp")
        main, kept = g("sens", "rho_main"), g("sens", "rho_full90")
        for nm, x in (("r_flaw", rf), ("r_insp", ri), ("rho_full90", kept)):
            if f(x["lo"]) <= f(x["est"]) <= f(x["hi"]):
                ck.n_ok += 1
            else:
                ck.problem(f"{lab}: {nm} interval ({x['lo']}, {x['hi']}) misses the point {x['est']}")
            m_nan = re.search(r"nan ([0-9.]+)", x["note"])
            if m_nan and float(m_nan.group(1)) > 0:
                ck.note(f"{lab}: {nm} undefined in {m_nan.group(1)} of the bootstrap draws (left out of the percentiles)")
        ck.eq(f"{lab}: r_flaw n = flaws", f(rf["n"]), nf)
        for s, col in (("est", "rho"), ("lo", "rho_twoway_lo"), ("hi", "rho_twoway_hi")):
            ck.close(f"{lab}: rho_main {s} vs nde_twoway_r1 {col}", f(main[s]), f(t[col]), tol=1e-9)
        nk = f(kept["n"])
        ck.eq(f"{lab}: inspectors kept (rho_full90 n) vs n_t_le_0.1", nk, f(g("insp", "n_t_le_0.1")["est"]))
        m_kept = re.search(r"inspectors with t_j<=0.1: (\d+)", kept["note"])
        few = nk < NOTINSP_FEW
        if m_kept and int(m_kept.group(1)) == nk and (("FLAG fewer than 10" in kept["note"]) == few):
            ck.n_ok += 1
        else:
            ck.problem(f"{lab}: kept count {nk:g} and flag do not match the note {kept['note']!r}")
        cells = [NDE[code], pct(f(bs["est"])), ci(f(rf["est"]), f(rf["lo"]), f(rf["hi"]), nd=2),
                 ci(f(ri["est"]), f(ri["lo"]), f(ri["hi"]), nd=2), coef(f(main["est"])),
                 ci(f(kept["est"]), f(kept["lo"]), f(kept["hi"])), count(nk) + (NOTINSP_MARK if few else "")]
        n_marked += few
        readback(ck, f"{lab}: blank share (%)", cells[1], [100 * f(bs["est"])])
        readback(ck, f"{lab}: Spearman, flaws", cells[2], [f(rf["est"]), f(rf["lo"]), f(rf["hi"])])
        readback(ck, f"{lab}: Spearman, inspectors", cells[3], [f(ri["est"]), f(ri["lo"]), f(ri["hi"])])
        readback(ck, f"{lab}: rho_item, all inspectors", cells[4], [f(main["est"])])
        readback(ck, f"{lab}: rho_item, at most 10% blank", cells[5], [f(kept["est"]), f(kept["lo"]), f(kept["hi"])])
        ck.note(f"{lab}: blank {100 * f(bs['est']):.1f}%, r_flaw {f(rf['est']):.3f}, r_insp {f(ri['est']):.3f}, "
                f"rho {f(main['est']):.4f} -> {f(kept['est']):.4f} with {nk:g} inspectors kept"
                f"{' (fewer than 10: marked)' if few else ''}")
        body.append(" & ".join(cells) + r" \\")
    marks = sum(line.count("$^{") for line in body)
    if marks == n_marked:
        ck.n_ok += 1
        ck.note(f"TH: {n_marked} pools with fewer than {NOTINSP_FEW} inspectors kept, each marked once")
    else:
        ck.problem(f"TH: {marks} marks in the body, {n_marked} pools with fewer than {NOTINSP_FEW} inspectors kept")
    # landscape page (541 pt): 5 pt between columns; names on one line where the page allows
    spec = seps([r"p{4.0cm}", "r", "c", "c", "c", "c", "r"], "5pt")
    return tabular(spec, head, body), len(MISS_CODES), 7


# ---------------------------------------------------------------- public SACADA data
# rows of tabI_sacada in the printed order: (set of sacada_r1.csv, label); a \midrule precedes "all"
SACADA_ROWS: tuple[tuple[str, str], ...] = (
    ("alarms", "Detecting alarms"),
    ("indications", "Reading indications"),
    ("diagnosing", "Diagnosing"),
    ("deciding", "Deciding"),
    ("actions", "Implementing actions"),
    ("all", "All five functions"),
)


def table_i(r: Reader, ck: Checker) -> tuple[str, int, int]:
    """Public SACADA data by macro-cognitive function (file ``tabI_sacada``, Table S10).

    Source ``sacada_r1.csv`` (``r1_sacada.py``). Columns: contexts (``n_rows``), performances (``N``),
    unsatisfactory ratings (``K``), p (weights trial, %, 2 decimals), c2 lower bound (weights trial, %, 1 decimal,
    95% interval), rho lower bound (weights trial, 3 decimals, interval), rho with contexts weighted equally
    (weights equal, 3 decimals, interval). Checks: the sets of the csv are the six rows; p = K/N; rho = (c2 - p)/(1 - p);
    the counts in each note equal n_rows, N, K; each interval contains its point; the five functions add up to the
    ``all`` row (contexts, N, K); every printed cell is read back to the csv. That the ``all`` row prints the same
    K, p, c2 and rho as the Table 7 row is checked in ``main`` on the two printed tables (``check_sacada_t7``).
    """
    sets = {x["set"] for x in r.rows("sacada")}
    if sets == {s for s, _ in SACADA_ROWS}:
        ck.n_ok += 1
    else:
        ck.problem(f"TI: sets of sacada_r1.csv {sorted(sets)} differ from the table rows")
    head = [(r"Function & Contexts & Performances & Unsatisfactory & $p$ & $c_2$, lower & $\rho$, lower & "
             r"$\rho$, contexts \\"),
            r" & & & & (\%) & bound (\%) & bound & weighted equally \\",
            r" & & & & & (95\% interval) & (95\% interval) & (95\% interval) \\"]
    body: list[str] = []
    tot = {"n_rows": 0.0, "N": 0.0, "K": 0.0}
    for s, label in SACADA_ROWS:
        lab = f"TI {s}"
        cnt = {q: r.val("sacada", set=s, weights="-", stat=q) for q in ("n_rows", "N", "K")}
        p = r.one("sacada", set=s, weights="trial", stat="p")
        c2 = r.one("sacada", set=s, weights="trial", stat="c2")
        rho = r.one("sacada", set=s, weights="trial", stat="rho")
        req = r.one("sacada", set=s, weights="equal", stat="rho")
        f = r.f
        ck.close(f"{lab}: p = K / N", f(p["est"]), cnt["K"] / cnt["N"], tol=1e-9)
        ck.close(f"{lab}: rho = (c2 - p)/(1 - p)", f(rho["est"]), (f(c2["est"]) - f(p["est"])) / (1 - f(p["est"])),
                 tol=1e-8)
        for x in (p, c2, rho, req):
            m = re.match(r"rows (\d+); N (\d+); K (\d+);", x["note"])
            ok = bool(m) and [float(g) for g in m.groups()] == [cnt["n_rows"], cnt["N"], cnt["K"]]
            ck.n_ok += ok
            if not ok:
                ck.problem(f"{lab} {x['weights']} {x['stat']}: note {x['note']!r} does not match the counts {cnt}")
            inside = f(x["lo"]) <= f(x["est"]) <= f(x["hi"])
            ck.n_ok += inside
            if not inside:
                ck.problem(f"{lab} {x['weights']} {x['stat']}: interval does not contain the point")
        if s != "all":
            for q in tot:
                tot[q] += cnt[q]
        cells = [label, count(cnt["n_rows"]), count(cnt["N"]), count(cnt["K"]), pct(f(p["est"]), 2),
                 f"{pct(f(c2['est']))} ({bound(100 * f(c2['lo']), 1)}, {bound(100 * f(c2['hi']), 1)})",
                 ci(f(rho["est"]), f(rho["lo"]), f(rho["hi"])), ci(f(req["est"]), f(req["lo"]), f(req["hi"]))]
        readback(ck, f"{lab}: contexts", cells[1], [cnt["n_rows"]])
        readback(ck, f"{lab}: performances", cells[2], [cnt["N"]])
        readback(ck, f"{lab}: unsatisfactory", cells[3], [cnt["K"]])
        readback(ck, f"{lab}: p (%)", cells[4], [100 * f(p["est"])])
        readback(ck, f"{lab}: c2 (%)", cells[5], [100 * f(c2["est"]), 100 * f(c2["lo"]), 100 * f(c2["hi"])])
        readback(ck, f"{lab}: rho", cells[6], [f(rho["est"]), f(rho["lo"]), f(rho["hi"])])
        readback(ck, f"{lab}: rho, contexts weighted equally", cells[7], [f(req["est"]), f(req["lo"]), f(req["hi"])])
        if s == "all":
            body.append(r"\midrule")
        body.append(" & ".join(cells) + r" \\")
    for q, v in tot.items():
        ck.eq(f"TI: sum over the five functions = all, {q}", v, r.val("sacada", set="all", weights="-", stat=q))
    # landscape page (541 pt), 5 pt between columns as tabG and tabH
    spec = seps(["l", "r", "r", "r", "r", "c", "c", "c"], "5pt")
    return tabular(spec, head, body), len(SACADA_ROWS), 8


def check_sacada_t7(ck: Checker, t7: str, ti: str) -> None:
    """The SACADA row of Table 7 and the ``All five functions`` row of ``tabI_sacada`` print the same K, p, c2, rho.

    Args:
        ck: Checker.
        t7: Text of ``tab7_published.tex``.
        ti: Text of ``tabI_sacada.tex``.
    """
    a = [x for x in t7.splitlines() if x.startswith(SACADA_CITE)]
    b = [x for x in ti.splitlines() if x.startswith("All five functions")]
    if len(a) != 1 or len(b) != 1:
        ck.problem(f"T7/TI SACADA: {len(a)} rows in Table 7, {len(b)} in tabI_sacada")
        return
    ca = [c.strip() for c in a[0].removesuffix(r" \\").split(" & ")]
    cb = [c.strip() for c in b[0].removesuffix(r" \\").split(" & ")]
    pairs = (("K", ca[3].split()[0], cb[3]), ("p", ca[4], cb[4]),
             ("c2", ca[5].removeprefix(r"$\geq$ "), cb[5].split(" (")[0]),
             ("rho", ca[6].removeprefix(r"$\geq$ "), cb[6]))
    for q, x, y in pairs:
        ok = x == y
        ck.n_ok += ok
        LOG.info("  %s  T7/TI SACADA %s: Table 7 '%s', tabI_sacada '%s'", "OK" if ok else "MISMATCH", q, x, y)
        if not ok:
            ck.problem(f"T7/TI SACADA {q}: '{x}' vs '{y}'")


# ---------------------------------------------------------------- THERP levels
# levels of level_score.csv printed in Tables 5 and S4: key, name, printed coefficient, value
LEVELS = (("zero", "Zero", "0", 0.0), ("low", "Low", "0.05", 0.05), ("mod", "Moderate", "1/7", 1 / 7),
          ("high", "High", "0.5", 0.5))
LOWP = 0.2  # Table 5: miss pools with an error rate below 20% (r1_level_score.py LOWP)
WITHIN = 1.25  # Table 5: ratio in [1/1.25, 1.25]


def level_pools(r: Reader, ck: Checker) -> list[dict[str, object]]:
    """Pools of level_score.csv in file order, each value recomputed and checked.

    For every pool: the point rho against pools_summary.csv, c2 = p + rho (1 - p), and for every level
    c2_level = p + rho_L (1 - p), ratio = c2_level / c2 and ``inside`` = lo <= rho_L <= hi (lo, hi from
    pools_summary.csv). The pools must be those of pools_summary.csv, each once; p is checked against the file the
    pool's table row reads it from (Tables 3 and 4).

    Returns:
        One dict per pool, in the order of pools_summary.csv: code, pool, etype, p, rho, c2 and per level the stored
        ratio and inside flag.
    """
    pools: dict[str, dict[str, object]] = {}
    for x in r.rows("levels"):
        d = pools.setdefault(x["code"], {"code": x["code"], "pool": x["pool"], "etype": x["error_type"],
                                         "p": r.f(x["p"]), "rho": r.f(x["rho"]), "c2": r.f(x["c2"]),
                                         "kind": x["interval_kind"], "ratio": {}, "inside": {}})
        for col in ("pool", "error_type"):
            if x[col] != (d["pool"] if col == "pool" else d["etype"]):
                ck.problem(f"levels {x['code']}: {col} differs between its rows")
        for col in ("p", "rho", "c2"):
            if r.f(x[col]) != d[col]:
                ck.problem(f"levels {x['code']}: {col} differs between its rows")
        d["ratio"][x["level"]] = r.f(x["ratio"])
        d["inside"][x["level"]] = int(x["inside"])
        lv = {k: val for k, _, _, val in LEVELS}
        if x["level"] in lv:
            ck.close(f"levels {x['code']} {x['level']}: rho_level", r.f(x["rho_level"]), lv[x["level"]], tol=0.0,
                     atol=5e-7)
    order = [(show(x["pool"]), x["error_type"]) for x in r.rows("pools")]
    got = [(show(str(d["pool"])), str(d["etype"])) for d in pools.values()]
    # level_score.csv keeps the order of numbers_map.SUMMARY_LABEL, pools_summary.csv the order
    # of Figure 3 (by rho within each block), and the two orders differ among the false alarms; the check is on
    # the set of pools (each once), and the pools are returned in the order of pools_summary.csv (Table S4 order)
    if sorted(got) == sorted(order) and len(set(got)) == len(got) == len(order):
        ck.n_ok += 1
        ck.note(f"levels: {len(got)} pools, the same labels as pools_summary.csv; level_score.csv order "
                f"{'the same' if got == order else 'differs'}, Table S4 follows pools_summary.csv")
    else:
        ck.problem(f"levels: pools {got} differ from pools_summary.csv {order}")
    by_label = {(show(str(d["pool"])), str(d["etype"])): d for d in pools.values()}
    out = [by_label[k] for k in order if k in by_label]
    psum = {(show(x["pool"]), x["error_type"]): x for x in r.rows("pools")}
    inv = {v: k for k, v in NDE.items()}
    for d in out:
        code, name, et = str(d["code"]), str(d["pool"]), str(d["etype"])
        p, rho = float(d["p"]), float(d["rho"])
        ps = psum.get((show(name), et))
        if ps is None:
            ck.problem(f"levels {code}: {name} ({et}) not in pools_summary.csv")
            continue
        # level_score.csv writes 6 decimals, pools_summary.csv 6 significant digits: half a unit of the 6th decimal
        ck.close(f"levels {code}: rho vs pools_summary rho_item", rho, r.f(ps["rho_item"]), tol=0.0, atol=5.01e-7)
        ck.close(f"levels {code}: c2 = p + rho (1 - p)", float(d["c2"]), p + rho * (1 - p), tol=0.0, atol=2e-6)
        lo, hi = r.f(ps["lo"]), r.f(ps["hi"])
        for key, _, _, rl in LEVELS:
            ratio = (p + rl * (1 - p)) / (p + rho * (1 - p))
            ck.close(f"levels {code} {key}: ratio = c2_level / c2", d["ratio"][key], ratio, tol=2e-5)
            if int(lo <= rl <= hi) != d["inside"][key]:
                ck.problem(f"levels {code} {key}: inside {d['inside'][key]} but [{lo}, {hi}] vs {rl}")
            else:
                ck.n_ok += 1
            for edge in (1 / WITHIN, WITHIN):
                if abs(ratio - edge) < 5e-4:
                    ck.note(f"levels {code} {key}: ratio {ratio:.5f} is within 5e-4 of {edge:g}")
        # p against the source of the pool's row in Table 3 or 4
        if name.startswith(NDE_PREFIX):
            nde = inv[name[len(NDE_PREFIX):]]
            src = r.f(r.one("nde", analysis="miss" if et == "miss" else "false_call", dataset=nde, stat="p")["est"])
        elif name == VISUAL_POOL:
            src = r.val("review", block="B", dataset=VISUAL_KEY, stat="p")
        elif name.startswith(("Dermoscopy", "Skin lesions")):
            src = r.f(r.one("derm", mode="miss" if et == "miss" else "fp", denom="PRES")["p"])
        else:
            key = [k for k, (pre, e) in FORENSIC.items() if e == et and name.startswith(pre + ",")]
            src = r.f(r.one("twoway", dataset=key[0][0], mode=key[0][1], denom="PRES")["p"]) if len(key) == 1 \
                else math.nan
        ck.close(f"levels {code}: p vs the Table 3/4 source", p, src, tol=0.0, atol=2e-6)
    return out


def level_log(spike: Path) -> dict[tuple[str, str], tuple[str, int, int]]:
    """Summary lines of level_score.log: (group, level) -> (ratio range, within x1.25, interval contains level)."""
    out: dict[tuple[str, str], tuple[str, int, int]] = {}
    group = ""
    for line in (spike / "level_score.log").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*-- (.+?) \(n = \d+\)", line)
        if m:
            group = m.group(1)
            continue
        m = re.match(r"\s+(\w+)\s+ratio (\S+) .*within x1\.25: (\d+), .*interval contains level: (\d+)", line)
        if m and group:
            out[(group, m.group(1))] = (m.group(2), int(m.group(3)), int(m.group(4)))
    return out


def table8(pools: list[dict[str, object]], ck: Checker, spike: Path, r: Reader) -> tuple[str, int, int]:
    """THERP levels against the 29 pools (file ``tab8_levels``, Table 5), from level_score.csv (output of level_pools).

    Both groups have an Intervals column (header "Covers $\rho$"); the counts of the false-alarm group (all 10 false-alarm pools carry a
    two-way 95% interval in pools_summary.csv) are recounted from the lo, hi of pools_summary.csv.
    """
    miss = [d for d in pools if d["etype"] == "miss"]
    lowp = [d for d in miss if float(d["p"]) < LOWP]
    fa = [d for d in pools if d["etype"] == "false_alarm"]
    ck.note(f"T8: {len(miss)} miss pools, {len(lowp)} with p < {LOWP} "
            f"({', '.join(str(d['code']) for d in lowp)}), {len(fa)} false-alarm pools")
    head = [(rf" & & \multicolumn{{3}}{{c}}{{Misses ({len(miss)} pools)}} & "
             rf"\multicolumn{{3}}{{c}}{{Misses, error rate below 20\% ({len(lowp)} pools)}} & "
             rf"\multicolumn{{3}}{{c}}{{False alarms ({len(fa)} pools)}} \\"),
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
            # "In 0.8--1.25": ratio within [1/1.25, 1.25]; "Covers $\rho$": intervals that cover the level
            (r"Level & $\rho$ & Ratio & In 0.8--1.25 & Covers $\rho$ & Ratio & In 0.8--1.25 & Covers $\rho$ & "
             r"Ratio & In 0.8--1.25 & Covers $\rho$ \\")]
    fa_ps = [x for x in r.rows("pools") if x["error_type"] == "false_alarm"]
    if len(fa_ps) != len(fa) or {show(x["pool"]) for x in fa_ps} != {show(str(d["pool"])) for d in fa}:
        ck.problem(f"T8: false-alarm pools of pools_summary.csv ({len(fa_ps)}) differ from level_score.csv ({len(fa)})")
    else:
        ck.n_ok += 1
    logged = level_log(spike)
    body = []

    def rng(ds: list[dict[str, object]], key: str) -> str:
        v = [d["ratio"][key] for d in ds]
        return f"{coef(min(v), 2)}--{coef(max(v), 2)}"

    def nwin(ds: list[dict[str, object]], key: str) -> int:
        return sum(1 / WITHIN <= d["ratio"][key] <= WITHIN for d in ds)

    for key, name, rho_txt, _ in LEVELS:
        cells = [rng(miss, key), str(nwin(miss, key)), str(sum(d["inside"][key] for d in miss)),
                 rng(lowp, key), str(nwin(lowp, key)), str(sum(d["inside"][key] for d in lowp)),
                 rng(fa, key), str(nwin(fa, key)), str(sum(d["inside"][key] for d in fa))]
        # the false-alarm interval count recounted from the lo, hi of pools_summary.csv
        rl = {k: val for k, _, _, val in LEVELS}[key]
        recount = sum(r.f(x["lo"]) <= rl <= r.f(x["hi"]) for x in fa_ps)
        ck.eq(f"T8 {key} false-alarm pools: Intervals {cells[8]} vs recount from pools_summary lo, hi",
              float(cells[8]), float(recount))
        for grp, ds, rcell, wcell, icell in (("miss pools", miss, cells[0], cells[1], cells[2]),
                                             ("miss pools with p < 0.2", lowp, cells[3], cells[4], cells[5]),
                                             ("false-alarm pools", fa, cells[6], cells[7], cells[8])):
            lg = logged.get((grp, key))
            if lg is None:
                ck.problem(f"T8 {key} {grp}: no summary line in level_score.log")
                continue
            ok = lg[0] == rcell.replace("--", "-") and (wcell is None or int(wcell) == lg[1]) \
                and (icell is None or int(icell) == lg[2])
            ck.n_ok += ok
            ck.note(f"T8 {key} {grp}: table {rcell} within {wcell} intervals {icell}; level_score.log "
                    f"{lg[0]} within {lg[1]} intervals {lg[2]}: {'OK' if ok else 'MISMATCH'}")
            if not ok:
                ck.problem(f"T8 {key} {grp}: table differs from level_score.log")
        body.append(" & ".join([name, rho_txt, *cells]) + r" \\")
    return tabular(T8_SPEC, head, body), len(body), 11


T8_SPEC = "@{}l" + FILL + "l" + "c" * 9 + "@{}"


def table_d(pools: list[dict[str, object]]) -> tuple[str, int, int]:
    """Every pool scored at the four THERP levels (Table S4), from level_score.csv (pools: level_pools)."""
    head = [r" & & & \multicolumn{4}{c}{Level $c_2$ / measured $c_2$} \\", r"\cmidrule(lr){4-7}",
            r"Pool & $p$ (\%) & $c_2$ (\%) & " + " & ".join(n for _, n, _, _ in LEVELS) + r" \\"]
    body: list[str] = []
    for n, d in enumerate(pools):
        if n == 0 or d["etype"] != pools[n - 1]["etype"]:
            if n:
                body.append(r"\midrule")
            body.append(r"\multicolumn{7}{l}{\textit{" + ("Misses" if d["etype"] == "miss" else "False alarms")
                        + r"}} \\")
        name = str(d["pool"])
        label = name[len(NDE_PREFIX):] if name.startswith(NDE_PREFIX) else tex_label(show(name))
        body.append(" & ".join([label, pct(float(d["p"])), pct(float(d["c2"]))]
                               + [coef(d["ratio"][k], 2) for k, _, _, _ in LEVELS]) + r" \\")
    # 5.2 cm keeps all but the two longest pool names on one line; 6 pt between columns (360 pt limit)
    return tabular(seps(["p{5.2cm}", "r", "r", "c", "c", "c", "c"], "6pt"), head, body), len(pools), 7


# ---------------------------------------------------------------- build logs and the Have Cracks cell matrix
def parse_missing(path: Path) -> dict[str, tuple[int, int, int]]:
    """Table 1 of missing.log: dataset -> (persons, items, responses).

    Raises:
        ValueError: if the four forensic data sets are not all found.
    """
    out: dict[str, tuple[int, int, int]] = {}
    in_t1 = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("== table 1"):
            in_t1 = True
            continue
        if in_t1 and line.startswith("--"):
            break
        m = re.match(r"^(fbi|latent2025|footwear|blood)\s+(\d+)\s+(\d+)\s+(\d+)\s+\|", line)
        if in_t1 and m:
            out[m.group(1)] = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
    if set(out) != {"fbi", "latent2025", "footwear", "blood"}:
        raise ValueError(f"missing.log table 1: found {sorted(out)}")
    return out


MIN_N = 3  # inspections a flaw needs to enter a pool (r1_nde.MIN_N, used by r1_nde_twoway.py)
CellCounts = dict[str, dict[str, object]]
RowCounts = dict[tuple[str, str], tuple[int, int, int]]


def load_cells(data: Path) -> tuple[CellCounts, RowCounts]:
    """Counts of the Have Cracks cell matrix; no inspector code is read.

    Returns:
        figure -> {code, cells, inspected, found, adjudicated, corrected, cols, rows};
        (figure, row) -> (inspections, cells 1, cells 0).

    Raises:
        ValueError: on a cell value outside {'', '0', '1'}, an unknown status or two codes in one figure.
    """
    figs: CellCounts = {}
    per_row: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])
    cols: dict[str, set[tuple[str, str]]] = defaultdict(set)
    with (data / "nde/havecracks_matrix.csv").open(encoding="utf-8", newline="") as fh:
        for x in csv.DictReader(fh):
            fig, v, st = x["figure"], x["value"], x["status"]
            d = figs.setdefault(fig, {"code": x["dataset"], "cells": 0, "inspected": 0, "found": 0,
                                      "adjudicated": 0, "corrected": 0})
            if d["code"] != x["dataset"]:
                raise ValueError(f"figure {fig}: codes {d['code']} and {x['dataset']}")
            if v not in ("", "0", "1") or st not in ("agreed", "adjudicated", "corrected"):
                raise ValueError(f"figure {fig} row {x['row']}: value {v!r}, status {st!r}")
            d["cells"] = int(d["cells"]) + 1
            d["inspected"] = int(d["inspected"]) + (v != "")
            d["found"] = int(d["found"]) + (v == "1")
            if st != "agreed":
                d[st] = int(d[st]) + 1
            cols[fig].add((x["pdf_page"], x["col"]))
            c = per_row[(fig, x["row"])]
            c[0] += v != ""
            c[1] += v == "1"
            c[2] += v == "0"
    for fig, d in figs.items():
        d["cols"] = len(cols[fig])
        d["rows"] = sum(1 for f, _ in per_row if f == fig)
    return figs, {k: (v[0], v[1], v[2]) for k, v in per_row.items()}


def pool_flaws(cells: CellCounts, per_row: RowCounts, rowm: list[dict[str, str]],
               ck: Checker) -> dict[tuple[str, str], list[tuple[int, int]]]:
    """Inspections and errors of every flaw in each Have Cracks pool, from the cell counts.

    The selection of r1_nde_twoway.py: rows of the pool's asterisk (0 misses, 1 false calls) that have a printed
    row total and at least MIN_N inspections in the matrix; the error is a cell 0 for misses and 1 for false calls.
    Also checks that every row total of havecracks_rowtotals_m.csv equals the cells of its row.

    Returns:
        (code, mode) -> [(inspections, errors)] in file order.
    """
    code_of = {fig: str(d["code"]) for fig, d in cells.items()}
    out: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    n_tot, same = 0, 0
    for x in rowm:
        n, k1, k0 = per_row[(x["figure"], x["row"])]
        if x["dataset"] != code_of[x["figure"]]:
            ck.problem(f"havecracks_rowtotals_m.csv {x['figure']} row {x['row']}: code {x['dataset']}")
        if x["k"] != "":
            n_tot += 1
            same += int(x["k"]) == k1 and int(x["n"]) == n
        if x["k_printed"] == "" or x["n_printed"] == "" or n < MIN_N:
            continue
        mode = {"0": "miss", "1": "false_call"}[x["asterisk"]]
        out[(code_of[x["figure"]], mode)].append((n, k0 if mode == "miss" else k1))
    ck.eq(f"rows of havecracks_rowtotals_m.csv whose k and n equal the cells of the row (of {n_tot})", same, n_tot)
    return dict(out)


def read_csv(path: Path) -> list[dict[str, str]]:
    """All rows of a CSV file."""
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------- Table 2
# study -> (cite, task, ground truth, what each person judged); fixed phrases
STUDY_TEXT = {
    "fbi": (r"Latent prints 2011~\cite{ulery2011accuracy}", "comparison of a latent print with an exemplar",
            "known source of the impressions", "same images"),
    "latent2025": (r"Latent prints 2025~\cite{hicklin2025accuracy}", "comparison of a latent print with an exemplar",
                   "known source of the impressions", "same images"),
    "footwear": (r"Footwear 2022~\cite{hicklin2022footwear}", "comparison of footwear impressions",
                 "known source of the impressions", "same images"),
    "blood": (r"Bloodstain patterns 2021~\cite{hicklin2021accuracy}", "classification of bloodstain patterns",
              "controlled creation of the stains", "same images"),
    # no pool (both error rates below 4%); its Pools cell is HW_POOLS, note b in the caption
    "hw": (r"Handwriting 2022~\cite{hicklin2022handwriting}", "comparison of handwriting samples",
           "known writer of the samples", "same images"),
    "hc":(r"Aircraft inspection 1978~\cite{lewis1978reliability}",
           "inspection of structural samples for fatigue cracks", "teardown of the samples",
           "the structure"),
    "visual": (r"Visual inspection 1996~\cite{spencer1996visual}", "visual inspection of an aircraft",
               "catalogued flaws of the test aircraft", "the structure"),
    "derm": (r"Dermoscopy~\cite{kurvers2016boosting}", "diagnosis of melanoma from dermoscopic images",
             "histopathology", "same images"),
}
ITEM_NOUN = {"fbi": "image pairs", "latent2025": "image pairs", "footwear": "comparisons",
             "blood": "prompts of known cause", "derm": "lesions", "visual": "flaws", "hw": "comparison sets"}
HW_POOLS = r"none$^{b}$"  # Pools cell of the handwriting row (note b is in the caption)
NO_POOL = "none"  # log text for a study without pools
HW_TOTAL = 7196  # rows of the response sheet (Hicklin et al. 2022, Dataset S2 "Responses (n=7196)")
# Have Cracks people: printed in the report (Lewis 1978, summary p. vii), not counted by us
HC_PEOPLE, HC_BASES = 300, 21


def pool_counts(r: Reader) -> dict[str, dict[str, int]]:
    """Pools per study from pools_summary.csv: study -> {miss: n, false_alarm: n}.

    Raises:
        ValueError: if a pool cannot be assigned to exactly one study.
    """
    prefix = {"Latent prints 2011,": "fbi", "Latent prints 2025,": "latent2025", "Footwear,": "footwear",
              "Bloodstain,": "blood", "Dermoscopy,": "derm", "Skin lesions,": "derm"}
    out: dict[str, dict[str, int]] = {k: {"miss": 0, "false_alarm": 0} for k in STUDY_TEXT}
    for x in r.rows("pools"):
        if x["domain"] == "aircraft inspection":
            st = "hc"
        elif x["domain"] == "visual inspection":
            st = "visual"
        else:
            hit = [v for k, v in prefix.items() if x["pool"].startswith(k)]
            if len(hit) != 1:
                raise ValueError(f"pool {x['pool']!r} matches {hit}")
            st = hit[0]
        out[st][x["error_type"]] += 1
    return out


def pools_cell(n: dict[str, int]) -> str:
    """``1 miss``, ``1 miss, 1 false alarm``, ``13 miss, 8 false alarm``."""
    parts = [f"{n['miss']} miss"] if n["miss"] else []
    if n["false_alarm"]:
        parts.append(f"{n['false_alarm']} false alarm")
    return ", ".join(parts)


def table2(r: Reader, ck: Checker, spike: Path, spencer: Path, figs: CellCounts) -> tuple[str, int, int]:
    """The studies (Table 2): task, people, items, judgements, ground truth and pools.

    The Have Cracks rows and inspections are counted in the cell matrix (``figs``, from load_cells) and checked
    against matrix_check.csv; the people are those printed in the report.
    """
    miss = parse_missing(spike / "missing.log")
    tw = {(x["dataset"], x["mode"]): x for x in r.rows("twoway") if x["denom"] == "PRES"}
    derm = {x["mode"]: x for x in r.rows("derm") if x["denom"] == "PRES"}
    pools = pool_counts(r)
    known = {"fbi": "known: the miss pool keeps 519 of 520 mated pairs (n_i >= 3) and 11,576 of 11,578 "
                    "mated presentations"}
    cells: dict[str, tuple[str, str, str]] = {}
    for ds, (np_, ni, nr) in miss.items():
        modes = [m for (d, m) in tw if d == ds and m in ("FE", "FI", "FE_strict", "FI_strict", "TruePrompt_E",
                                                           "FalsePrompt_D")]
        ck.eq(f"T2 {ds}: people missing.log vs max twoway n_persons", np_,
              max(r.f(tw[(ds, m)]["n_persons"]) for m in modes))
        ck.eq(f"T2 {ds}: items missing.log vs sum twoway n_items {modes}", ni,
              sum(r.f(tw[(ds, m)]["n_items"]) for m in modes), known=known.get(ds, ""))
        ck.eq(f"T2 {ds}: judgements missing.log vs sum twoway n_resp {modes}", nr,
              sum(r.f(tw[(ds, m)]["n_resp"]) for m in modes), known=known.get(ds, ""))
        cells[ds] = (count(np_), f"{count(ni)} {ITEM_NOUN[ds]}", count(nr))
    ck.note(f"T2 blood items: {tw[('blood', 'FalsePrompt_D')]['n_items']} false + "
            f"{tw[('blood', 'TruePrompt_E')]['n_items']} true prompts")
    dp = {r.f(x["n_persons"]) for x in derm.values()}
    if len(dp) != 1:
        ck.problem(f"T2 derm: n_persons differ between modes {dp}")
    di, dr = sum(r.f(x["n_items"]) for x in derm.values()), sum(r.f(x["n_resp"]) for x in derm.values())
    cells["derm"] = (count(dp.pop()), f"{count(di)} {ITEM_NOUN['derm']}", count(dr))
    nrows = sum(int(f["rows"]) for f in figs.values())
    ninsp = sum(int(f["inspected"]) for f in figs.values())
    mc = {(x["scope"], x["stat"]): float(x["value"]) for x in r.rows("mcheck")}
    ck.eq("T2 HC: rows counted in the matrix vs matrix_check.csv rows / total", nrows, mc[("rows", "total")])
    ck.eq("T2 HC: figures counted in the matrix vs matrix_check.csv all / figures", len(figs), mc[("all", "figures")])
    ck.eq("T2 HC: inspections counted in the matrix vs matrix_check.csv all / cells.inspected", ninsp,
          mc[("all", "cells.inspected")])
    # inspections are the cells 0 or 1 of the matrix (25,708); the sum of the printed row totals (25,609) is
    # matrix_check.csv totals / inspected.printed_by_row
    ck.eq("T2 HC: inspections vs 25,708", ninsp, 25708)
    cells["hc"] = (rf"about {count(HC_PEOPLE)} at {HC_BASES} bases$^{{a}}$",
                   f"{count(nrows)} rows in {len(figs)} matrices", count(ninsp))
    n_i, insp_cols = [], set()
    with spencer.open(encoding="utf-8") as fh:
        for x in csv.DictReader(fh):
            if int(x["flaw"]) <= 15:
                v = [c for c in (f"Ins{i}" for i in range(1, 13)) if x[c] != ""]
                n_i.append(len(v))
                insp_cols.update(v)
    ck.eq("T2 visual: judgements = 179", sum(n_i), 179)
    cells["visual"] = (count(len(insp_cols)), f"{count(len(n_i))} {ITEM_NOUN['visual']}", count(sum(n_i)))
    # handwriting (r1_handwriting.py): people, sets and all rows of the response sheet (baseline answers
    # and second assignments), from the _global row of handwriting_r1.csv, checked against its mode rows
    hg = r.one("hw", mode="_global")
    hm = {x["mode"]: x for x in r.rows("hw") if x["mode"] != "_global"}
    hp, hs, hr = r.f(hg["n_persons_all"]), r.f(hg["n_sets"]), r.f(hg["n_rows_all"])
    ck.eq("T2 hw: people vs max n_persons of the four modes", hp, max(r.f(x["n_persons"]) for x in hm.values()))
    ck.eq("T2 hw: sets = mated + nonmated", hs, r.f(hg["n_sets_mated"]) + r.f(hg["n_sets_nonmated"]))
    ck.eq("T2 hw: sets = n_items FN + FP", hs, r.f(hm["FN"]["n_items"]) + r.f(hm["FP"]["n_items"]))
    ck.eq("T2 hw: baseline answers = n_resp FN + FP", r.f(hg["n_rows_base"]),
          r.f(hm["FN"]["n_resp"]) + r.f(hm["FP"]["n_resp"]))
    ck.eq("T2 hw: judgements = baseline answers + second assignments (repeat pairs)", hr,
          r.f(hg["n_rows_base"]) + r.f(hg["rep_pairs"]))
    ck.eq(f"T2 hw: judgements = {HW_TOTAL:,} (sheet name of Dataset S2)", hr, HW_TOTAL)
    cells["hw"] = (count(hp), f"{count(hs)} {ITEM_NOUN['hw']}", count(hr))
    if pools["hw"] != {"miss": 0, "false_alarm": 0}:
        ck.problem(f"T2 hw: pools_summary.csv has handwriting pools {pools['hw']}")
    body = []
    for st, (cite, task, truth, judged) in STUDY_TEXT.items():
        people, items, judg = cells[st]
        pcell = HW_POOLS if st == "hw" else pools_cell(pools[st]).replace(" ", "~").replace(",~", ", ")
        # the last column is p{} too, so the row ends with \tabularnewline (\raggedright redefines \\);
        # ties keep "1 miss" and "1 false alarm" on one line each
        body.append(" & ".join([cite, rag(task), rag(people), rag(items), judg, rag(truth), rag(judged),
                                rag(pcell)]) + r" \tabularnewline")
    nm = sum(v["miss"] for v in pools.values())
    nf = sum(v["false_alarm"] for v in pools.values())
    if (nm, nf) != (19, 10):
        raise ValueError(f"Table 2 pools: {nm} miss, {nf} false alarm (expected 19 and 10)")
    ck.note(f"T2 pools: {nm} miss, {nf} false alarm "
            f"({'; '.join(f'{k} {pools_cell(v) or NO_POOL}' for k, v in pools.items())})")
    allj = sum(int(c[2].replace(",", "")) for c in cells.values())
    # 79,218 judgements in the seven studies with item pools plus the 7,196 handwriting rows: 86,414, rounded 86,000
    # (numbers_map.py data.total.judgements.rounded)
    ck.note(f"T2 judgements over the {len(cells)} studies: {allj:,} (rounded {round(allj, -3):,})")
    if allj == 79218 + HW_TOTAL:
        ck.n_ok += 1
    else:
        ck.problem(f"T2 total judgements {allj} != 79,218 + {HW_TOTAL:,}")
    head = [r"Study & Task & People & Items & Judge- & Ground truth & Judged & Pools \\",
            r" & & & & ments & & & \\"]
    # widths chosen so that every row takes at most two lines at \footnotesize
    spec = "@{}p{66pt}" + FILL + "p{100pt}p{43pt}p{58pt}rp{68pt}p{42pt}p{44pt}@{}"
    return tabular(spec, head, body), len(body), 8


# ---------------------------------------------------------------- Table S1
def table_a(r: Reader, ck: Checker, cells: CellCounts, data: Path) -> tuple[str, int, int]:
    """Transcription of the Have Cracks cell matrices, by figure (Table S1).

    Every number is read from matrix_check.csv and recounted here from the cell matrix and the
    margins computed from it (havecracks_rowtotals_m.csv, havecracks_coltotals_m.csv). Columns: figure, code,
    sample and method, rows, rows not confirmed as cracks, inspector columns, cells, inspections (cells 0 or 1),
    finds (cells 1), cells decided by adjudication, cells changed (corrected), inspector columns whose cells reproduce
    the printed total (both counts, or only the printed percentage where the printed fraction is blotted) out of the
    columns with a printed total, and rows whose cells reproduce the printed total out of the rows with one.

    Args:
        r: Result files (matrix_check.csv as ``mcheck``).
        ck: Checker.
        cells: Counts of the cell matrix (load_cells).
        data: Project data directory.
    """
    mc = {(x["scope"], x["stat"]): float(x["value"]) for x in r.rows("mcheck")}
    meta = {x["figure"]: x for x in read_csv(data / "nde/havecracks_datasets.csv")}
    rowm = read_csv(data / "nde/havecracks_rowtotals_m.csv")
    colm = read_csv(data / "nde/havecracks_coltotals_m.csv")
    # the group header "Printed total reproduced" in two lines, so that it does not widen the last two columns
    head = [(r"Figure & Code & Sample and method & Rows & Not con- & Inspector & Cells & Inspec- & Finds & & "
             r"& \multicolumn{2}{c}{Printed total} \\"),
            (r" & & & & firmed & columns & & tions & & \multicolumn{2}{c}{Cells} "
             r"& \multicolumn{2}{c}{reproduced} \\"),
            r"\cmidrule(lr){10-11}\cmidrule(lr){12-13}",
            r" & & & & & & & & & decided & changed & Columns & Rows \\"]
    keys = ("rows", "unconf", "cols", "cells", "inspected", "found", "adjudicated", "corrected", "cfit", "cprinted",
            "rmatch", "rprinted")
    sums = dict.fromkeys(keys, 0)
    figs = sorted(cells, key=lambda s: int(s.split("-")[1]))
    ck.eq("TA figures in the matrix vs matrix_check.csv", len(figs), mc[("all", "figures")])
    body = []
    for fig in figs:
        c, m = cells[fig], meta[fig]
        code = str(c["code"])

        def g(stat: str, fig: str = fig) -> int:
            return int(mc[(fig, stat)])

        if m["berens_code"] and m["berens_code"] != code:
            ck.problem(f"TA {fig}: code {code} vs havecracks_datasets.csv {m['berens_code']}")
        # the short pool names of Table 4, by code; the sample letter must match the data-set list
        short = NDE[code]
        if not short.startswith(m["sample"] + ","):
            ck.problem(f"TA {fig}: name {short!r} vs sample {m['sample']} in havecracks_datasets.csv")
        ck.note(f"TA {fig} {code}: {short!r} (havecracks_datasets.csv: {m['sample']}, {m['method']}, "
                f"{m['operation']})")
        rr = [x for x in rowm if x["figure"] == fig]
        cc = [x for x in colm if x["figure"] == fig]
        if any(x["dataset"] != code for x in rr + cc):
            ck.problem(f"TA {fig}: a row or column of the _m margins carries another code than {code}")
        pr = [x for x in rr if x["k_printed"] != "" and x["n_printed"] != ""]
        pc = [x for x in cc if x["k_printed"] != "" and x["N_printed"] != ""]
        recount = {"cells": c["cells"], "inspected": c["inspected"], "found": c["found"],
                   "adjudicated": c["adjudicated"], "corrected": c["corrected"], "cols": c["cols"], "rows": c["rows"],
                   "rows.unconfirmed": sum(x["asterisk"] == "1" for x in rr), "rows.printed": len(pr),
                   "rows.match": sum(int(x["k"]) == int(x["k_printed"]) and int(x["n"]) == int(x["n_printed"])
                                     for x in pr),
                   "cols.printed": len(pc),
                   "cols.match": sum(int(x["k"]) == int(x["k_printed"]) and int(x["N"]) == int(x["N_printed"])
                                     for x in pc)}
        for stat, v in recount.items():
            ck.eq(f"TA {fig}: {stat} matrix_check.csv vs recounted", g(stat), float(v))
        ck.eq(f"TA {fig}: rows of the matrix vs havecracks_rowtotals_m.csv", g("rows"), len(rr))
        ck.eq(f"TA {fig}: columns of the matrix vs havecracks_coltotals_m.csv", g("cols"), len(cc))
        ck.eq(f"TA {fig}: rows.printed + rows.left_out = rows", g("rows.printed") + g("rows.left_out"), g("rows"))
        ck.eq(f"TA {fig}: cols.match + cols.pct_fit + cols.inconsistent = cols.printed",
              g("cols.match") + g("cols.pct_fit") + g("cols.inconsistent"), g("cols.printed"))
        v = {"rows": g("rows"), "unconf": g("rows.unconfirmed"), "cols": g("cols"), "cells": g("cells"),
             "inspected": g("inspected"), "found": g("found"), "adjudicated": g("adjudicated"),
             "corrected": g("corrected"), "cfit": g("cols.match") + g("cols.pct_fit"), "cprinted": g("cols.printed"),
             "rmatch": g("rows.match"), "rprinted": g("rows.printed")}
        for k in keys:
            sums[k] += v[k]
        body.append(" & ".join([
            fig, code, rag(short), count(v["rows"]), count(v["unconf"]), count(v["cols"]), count(v["cells"]),
            count(v["inspected"]), count(v["found"]), count(v["adjudicated"]), count(v["corrected"]),
            f"{v['cfit']}/{v['cprinted']}", f"{v['rmatch']}/{v['rprinted']}"]) + r" \\")
    # totals against the all-figure lines of matrix_check.csv
    whole = {"rows": ("rows", "total"), "unconf": ("rows", "unconfirmed"), "cols": ("columns", "total"),
             "cells": ("all", "cells"), "inspected": ("all", "cells.inspected"), "found": ("all", "cells.found"),
             "adjudicated": ("all", "status.adjudicated"), "corrected": ("all", "status.corrected"),
             "cprinted": ("columns", "with_printed_total"), "rmatch": ("rows", "match"),
             "rprinted": ("rows", "with_printed_total")}
    for k, sk in whole.items():
        ck.eq(f"TA total {k} vs matrix_check.csv {sk[0]} / {sk[1]}", sums[k], mc[sk])
    ck.eq("TA total cfit vs matrix_check.csv columns match + pct_fit", sums["cfit"],
          mc[("columns", "match")] + mc[("columns", "pct_fit")])
    ck.eq("TA found + not found = inspected", mc[("all", "cells.found")] + mc[("all", "cells.notfound")],
          mc[("all", "cells.inspected")])
    ck.eq("TA inspected + not inspected = cells", mc[("all", "cells.inspected")] + mc[("all", "cells.notinspected")],
          mc[("all", "cells")])
    ck.eq("TA agreed + adjudicated + corrected = cells", mc[("all", "status.agreed")]
          + mc[("all", "status.adjudicated")] + mc[("all", "status.corrected")], mc[("all", "cells")])
    # totals expected for the transcribed matrix
    expect = {"rows": 580, "unconf": 97, "cols": 777, "cells": 28324, "inspected": 25708, "found": 11381,
              "adjudicated": 165, "corrected": 17, "cfit": 754, "cprinted": 776, "rmatch": 440, "rprinted": 577}
    for k, val in expect.items():
        ck.eq(f"TA total {k} vs expected", sums[k], val)
    body += [r"\midrule", " & ".join([
        "Total", "", "", count(sums["rows"]), count(sums["unconf"]), count(sums["cols"]), count(sums["cells"]),
        count(sums["inspected"]), count(sums["found"]), count(sums["adjudicated"]), count(sums["corrected"]),
        f"{sums['cfit']}/{sums['cprinted']}", f"{sums['rmatch']}/{sums['rprinted']}"]) + r" \\"]
    # 5 pt between columns instead of 2 x 6 pt (tabcolsep)
    spec = seps(["l", "l", "p{2.9cm}"] + ["r"] * 10, "5pt")
    return tabular(spec, head, body), len(figs) + 1, 13


def main() -> None:
    """Build all tables, run the checks and optionally compile each table in a minimal LaTeX shell."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spike", type=Path, required=True, help="directory with the result files")
    ap.add_argument("--out", type=Path, required=True, help="directory of the table files")
    ap.add_argument("--spencer", type=Path, help="spencer1996_table8.csv (default ../data/nde/ from --spike)")
    ap.add_argument("--data", type=Path, help="project data directory (default ../data from --spike)")
    ap.add_argument("--log", type=Path, help="check log (default <spike>/make_tables.log)")
    ap.add_argument("--check-dir", type=Path, help="LaTeX shells (default ../tables_check from --spike)")
    ap.add_argument("--compile", action="store_true", help="compile each shell with pdflatex")
    a = ap.parse_args()
    spike = a.spike.resolve()
    log_path = a.log or spike / "make_tables.log"
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(log_path, mode="w", encoding="utf-8"),
                                  logging.StreamHandler(sys.stderr)])
    spencer = a.spencer or spike.parent / "data/nde/spencer1996_table8.csv"
    data = (a.data or spike.parent / "data").resolve()
    files = {"twoway": "twoway_r1.csv", "derm": "derm_r1.csv", "review": "review_updates.csv",
             "results": "results_r1.csv", "pools": "pools_summary.csv", "nde": "nde_r1.csv",
             "ndetw": "nde_twoway_r1.csv", "ndecov": "nde_twoway_cover.csv", "ndeextra": "nde_twoway_extra.csv",
             "pairs": "nde_pairs.csv", "mcheck": "matrix_check.csv", "policy": "policy_r1.csv",
             "self": "selfcheck_r1.csv", "pub": "published_r1.csv",
             "tcover": "twoway_cover.csv", "extra": "cover_extra.csv", "chain": "chain_twoway.csv",
             "ptw": "policy_twoway.csv", "pdiff": "policy_diff.csv", "sizes": "pool_sizes.csv",
             "levels": "level_score.csv", "lowp": "published_lowp.csv", "decomp": "decomp.csv",
             # sources of Tables 8, S3 and S5
             "worked": "worked_example.csv", "pooled": "level_pooled.csv", "sens5": "sens5.csv",
             "notinsp": "nde_notinsp.csv",
             # public SACADA data (r1_sacada.py), Table 7 row and tabI_sacada
             "sacada": "sacada_r1.csv",
             # handwriting black-box study (r1_handwriting.py), a row of Table 2 and two of Table 3
             "hw": "handwriting_r1.csv"}
    r = Reader(spike, files)
    ck = Checker(r)
    LOG.info("make_tables.py; python %s", sys.version.split()[0])
    a.out.mkdir(parents=True, exist_ok=True)
    cells, per_row = load_cells(data)
    flaws = pool_flaws(cells, per_row, read_csv(data / "nde/havecracks_rowtotals_m.csv"), ck)
    cv = cover_index(r, "tcover", "extra", "ndecov")
    j3: dict[str, float] = {}
    jb: dict[str, float] = {}
    built: dict[str, tuple[str, int, int]] = {}
    n_checks: dict[str, int] = {}

    def build(name: str, fn: object, *args: object) -> None:
        """Run one table builder and record how many checks it passed (logged per table at the end)."""
        before = ck.n_ok
        built[name] = fn(*args)  # type: ignore[operator]
        n_checks[name] = ck.n_ok - before

    build("tab2_studies", table2, r, ck, spike, spencer, cells)
    build("tab3_forensic", table3, r, ck, spike, j3)
    build("tab4_inspection", table4, r, ck, spencer, spike, flaws, cv)
    build("tab5_contrasts", table5, r, ck)
    build("tabJ_sameperson", table_j, r, ck)
    build("tabF_cross", table_f, r, ck)
    build("tab6_example", table6, r, ck, spike)
    build("tab7_published", table7, r, ck, read_csv(data / "published/published_pairs.csv"))
    build("tabA_transcription", table_a, r, ck, cells, data)
    build("tabB_coverage", table_b, r, ck, cv, jb)
    build("tabC_sizes", table_c, r, ck)
    # J of every interval pool of Table 3 equals J of the same pool in Table S2
    before = ck.n_ok
    if sorted(j3) == sorted(jb) and len(j3) == 7:
        ck.n_ok += 1
    else:
        ck.problem(f"T3/S2 J: pools differ, Table 3 {sorted(j3)}, Table S2 {sorted(jb)}")
    for name in sorted(set(j3) & set(jb)):
        ck.eq(f"T3/S2 J {name}", j3[name], jb[name])
    n_checks["T3/S2 J"] = ck.n_ok - before
    before = ck.n_ok
    levels = level_pools(r, ck)
    n_checks["level_pools (Tables 5, S4)"] = ck.n_ok - before
    build("tab8_levels", table8, levels, ck, spike, r)
    build("tabD_levelpools", table_d, levels)
    build("tabE_decomp", table_e, r, ck)
    build("tabG_sens5", table_g, r, ck)
    build("tabH_notinsp", table_h, r, ck)
    build("tabI_sacada", table_i, r, ck)
    before = ck.n_ok
    check_sacada_t7(ck, built["tab7_published"][0], built["tabI_sacada"][0])
    n_checks["T7/TI SACADA"] = ck.n_ok - before
    for name, (text, nrow, ncol) in built.items():
        (a.out / f"{name}.tex").write_text(text, encoding="utf-8")
        LOG.info("wrote %s.tex: %d data rows, %d columns", name, nrow, ncol)
    ck.pools_done()
    check_dir = a.check_dir or spike.parent / "tables_check"
    if a.compile:
        for name in built:
            shell, nparts, limit = write_shell(check_dir, a.out.resolve() / f"{name}.tex", name)
            cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                   f"-output-directory={check_dir}", str(shell)]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            texlog = (check_dir / f"{name}_shell.log").read_text(encoding="latin-1", errors="replace")
            if res.returncode != 0:
                ck.problem(f"compile {name} failed: {res.stdout[-400:]} {res.stderr[-400:]}")
                continue
            tw = float(re.search(r"TEXTWIDTH=([\d.]+)pt", texlog).group(1))
            lim = limit if limit is not None else tw
            size = SECTION_SIZE.get(name, "footnotesize")
            ws = [float(re.search(rf"TABWIDTH{k}=([\d.]+)pt", texlog).group(1)) for k in range(nparts)]
            wf = [float(re.search(rf"TABWIDTHF{k}=([\d.]+)pt", texlog).group(1)) for k in range(nparts)]
            used = ws if size == "small" else wf
            overfull = len(re.findall(r"Overfull \\hbox", texlog))
            hts = [float(re.search(rf"TABHEIGHTF{k}=([\d.]+)pt", texlog).group(1)) for k in range(nparts)]
            wss = [float(re.search(rf"TABWIDTHS{k}=([\d.]+)pt", texlog).group(1)) for k in range(nparts)]
            hss = [float(re.search(rf"TABHEIGHTS{k}=([\d.]+)pt", texlog).group(1)) for k in range(nparts)]
            th = float(re.search(r"TEXTHEIGHT=([\d.]+)pt", texlog).group(1))
            fits = max(used) <= lim
            ck.note(f"compile {name}: {nparts} tabular(s); width at \\small {', '.join(f'{w:.1f}' for w in ws)} pt, "
                    f"at \\footnotesize {', '.join(f'{w:.1f}' for w in wf)} pt; set at \\{size} in the section; "
                    f"limit {lim:.1f} pt ({'text width, journal layout' if limit is None else f'{lim / CM_PT:.1f} cm'}); "
                    f"{'fits' if fits else 'TOO WIDE'} with {lim - max(used):.1f} pt to spare; overfull boxes {overfull}; height at \\footnotesize "
                    f"{', '.join(f'{h:.1f}' for h in hts)} pt; at \\scriptsize width "
                    f"{', '.join(f'{w:.1f}' for w in wss)} pt, height {', '.join(f'{h:.1f}' for h in hss)} pt "
                    f"(shell text width {tw:.1f} pt, text height {th:.1f} pt)")
            ck.n_ok += fits
            if not fits:
                ck.problem(f"{name}: {max(used):.1f} pt at \\{size} exceeds {lim:.1f} pt")
            if name in HEIGHT_LIMIT:
                ht = sum(hts) if size == "footnotesize" else sum(hss)
                ok = ht <= HEIGHT_LIMIT[name]
                ck.n_ok += ok
                ck.note(f"compile {name}: height {ht:.1f} pt at \\{size} (tabular only, without the caption); "
                        f"limit {HEIGHT_LIMIT[name]:.0f} pt with the caption: {'fits' if ok else 'TOO TALL'}")
                if not ok:
                    ck.problem(f"{name}: height {ht:.1f} pt exceeds {HEIGHT_LIMIT[name]:.0f} pt")
    LOG.info("checks passed by table: %s; elsewhere (matrix cells, pool coverage, compile) %d",
             "; ".join(f"{k} {v}" for k, v in n_checks.items()), ck.n_ok - sum(n_checks.values()))
    ck.summary()
    if ck.problems:
        LOG.info("PROBLEMS: %d (see above)", len(ck.problems))


if __name__ == "__main__":
    main()
