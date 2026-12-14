"""Map every ``\\V{key}{value}`` key of the paper to the result file it comes from.

Each key has one :class:`Entry`: where the number comes from (``source``), how it is
obtained (``how``), and a getter that reads it from the stored result files. Getters
only read: ``spike/*.csv`` and ``spike/*.log`` (numbers printed there), the tables we
transcribed in ``data/nde/`` and ``data/published/published_pairs.csv``. No analysis is
re-run. The only numbers written here are design facts printed in the original papers
or reports (kind ``literal``); each names its source and, where our data can count the
same thing, a ``check`` getter that counts it.

Values are returned on their natural scale (proportions, not percentages); an entry
with ``percent=True`` is printed in the text as a percentage and is multiplied by 100
by the program that compares this map with the text of the paper (not part of this package).

Inspection data (Air Force report, 21 pools): every number comes from the
cell matrix. Point values, person-side values and two-way 95% intervals are read from
``nde_twoway_r1.csv``; coverage and simulated bias from ``nde_twoway_cover.csv``; the
first-order bias term and the three-person chain from ``nde_twoway_extra.csv``; base and
cross-method pairs from ``nde_pairs.csv``; transcription counts from ``matrix_check.csv``.
Point values are the uncorrected moment estimates for every pool, false calls included.
Only the forensic rows of ``nde_margins_r1.csv`` (bias term, parametric-bootstrap widths)
are read.

Entries with ``alternatives`` are keys with more than one possible reading (status
``UNCLEAR``); entries with ``no_source`` have no result file behind them.

In this package the module is imported by ``r1_level_score.py``, ``r1_published_lowp.py`` and ``r1_handwriting.py``
(pool codes and labels, the result-file readers ``Sources`` and ``Pools``) and by ``fig1_overview.py`` (the numbers
of Figure 1); it has no command line of its own. Some entries of the map read files that are not part of this package;
no script of the package uses them.
"""

from __future__ import annotations

import ast
import csv
import logging
import math
import re
import statistics
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Entry", "Sources", "build_registry", "pool_crosscheck"]

logger = logging.getLogger(__name__)

Getter = Callable[[], float]

# THERP dependence levels used to band the point values (pools_summary.log).
THERP_LOW = 0.05
THERP_MOD = 1.0 / 7.0
THERP_HIGH = 0.5
# Inspection pools whose two-way 95% interval reached this coverage in simulation are
# the "most" pools of Section 3.4; the others are named one by one.
COVER_GOOD = 0.90
# Same-base ordered pairs from which a base difference counts as "large" (nde_pairs.csv A).
BASE_LARGE_PAIRS = 5000


@dataclass(frozen=True)
class Entry:
    """One key of the paper.

    Attributes:
        key: The key as written in ``\\V{key}{...}``.
        source: Files the number is read from.
        how: How the number is obtained from those files.
        get: Getter returning the value on its natural scale.
        percent: The text prints the value as a percentage (value x 100).
        round_to: Round to this multiple before printing (e.g. 1000 for "79,000").
        literal: Design number printed in an original paper or report.
        literal_source: Bibliographic source (paper, page) of the literal.
        check: Getter counting the literal from our data, if possible.
        check_source: Where ``check`` counts it.
        alternatives: (label, getter) pairs when the key's meaning is unclear.
        no_source: Reason why no result file supports the number.
        note: Remark (rounding, how the number is worded).
    """

    key: str
    source: str
    how: str
    get: Getter | None = None
    percent: bool = False
    round_to: int | None = None
    literal: float | None = None
    literal_source: str = ""
    check: Getter | None = None
    check_source: str = ""
    alternatives: tuple[tuple[str, Getter], ...] = ()
    no_source: str = ""
    note: str = ""

    @property
    def kind(self) -> str:
        """Return 'literal', 'unclear', 'no source' or 'computed'."""
        if self.no_source:
            return "no source"
        if self.alternatives:
            return "unclear"
        if self.literal is not None:
            return "literal"
        return "computed"


class Sources:
    """Read-only, cached access to the result files under a project root."""

    def __init__(self, root: Path) -> None:
        """Set the project root.

        Args:
            root: Project root (the folder that holds ``spike/`` and ``data/``).
        """
        self.root = root
        self._csv: dict[str, list[dict[str, str]]] = {}
        self._text: dict[str, str] = {}

    def rows(self, rel: str) -> list[dict[str, str]]:
        """Return the rows of a CSV file given relative to the root."""
        if rel not in self._csv:
            with (self.root / rel).open(newline="", encoding="utf-8") as fh:
                self._csv[rel] = list(csv.DictReader(fh))
        return self._csv[rel]

    def text(self, rel: str) -> str:
        """Return the text of a log file given relative to the root."""
        if rel not in self._text:
            self._text[rel] = (self.root / rel).read_text(encoding="utf-8")
        return self._text[rel]

    def select(self, rel: str, flt: dict[str, str]) -> list[dict[str, str]]:
        """Return the rows whose columns equal every value in ``flt``."""
        return [r for r in self.rows(rel) if all(r.get(k) == v for k, v in flt.items())]

    def pick(self, rel: str, col: str, flt: dict[str, str]) -> float:
        """Return ``col`` of the single row matching ``flt``.

        Raises:
            LookupError: If no row or more than one row matches.
        """
        hits = self.select(rel, flt)
        if len(hits) != 1:
            raise LookupError(f"{rel}: {len(hits)} rows match {flt}")
        return float(hits[0][col])

    def regex(self, rel: str, pattern: str, group: int = 1) -> str:
        """Return a group of the first match of ``pattern`` in a log file.

        Raises:
            LookupError: If the pattern does not match.
        """
        m = re.search(pattern, self.text(rel), flags=re.MULTILINE)
        if m is None:
            raise LookupError(f"{rel}: pattern not found: {pattern}")
        return m.group(group)


# ---------------------------------------------------------------------------
# Pools: text key code -> how the result files name it.
# ---------------------------------------------------------------------------
TWOWAY = "spike/twoway_r1.csv"
RESULTS = "spike/results_r1.csv"
DERM = "spike/derm_r1.csv"
NDE = "spike/nde_r1.csv"
NDETW = "spike/nde_twoway_r1.csv"
NDECOVER = "spike/nde_twoway_cover.csv"
NDEEXTRA = "spike/nde_twoway_extra.csv"
NDEPAIRS = "spike/nde_pairs.csv"
MATRIX_CHECK = "spike/matrix_check.csv"
LEVEL_POOLED = "spike/level_pooled.csv"
NDECOLS = "spike/nde_cols_r1.csv"
MARGINS = "spike/nde_margins_r1.csv"
REVIEW = "spike/review_updates.csv"
SUMMARY = "spike/pools_summary.csv"
FIG2 = "spike/fig2_rho_pools.py"
ROWTOT = "data/nde/havecracks_rowtotals_m.csv"
COLTOT = "data/nde/havecracks_coltotals_m.csv"
SPENCER = "data/nde/spencer1996_table8.csv"

FORENSIC: dict[str, tuple[str, str]] = {
    "latenta": ("fbi", "FE"),
    "latentb": ("latent2025", "FE"),
    "footwear": ("footwear", "FE_strict"),
    "bloodmiss": ("blood", "TruePrompt_E"),
    "bloodfa": ("blood", "FalsePrompt_D"),
}
FORENSIC_MISS = ("latenta", "latentb", "footwear", "bloodmiss")
DERM_MODE: dict[str, str] = {"dermmiss": "miss", "dermfa": "fp"}
NDE_MISS = ("aet", "aut", "aua", "bet", "beo", "brt", "cut", "cpt", "eeh", "eea", "feh", "fea", "fut")
FALSE_CALL: dict[str, str] = {
    "fcdut": "D-UT", "fcdeh": "D-EH", "fcdunk": "D-EX", "fceeh": "EEH",
    "fceea": "EEA", "fcfeh": "FEH", "fcfea": "FEA", "fcfut": "FUT",
}
# Pools without a person-side estimate: only the visual benchmark (no inspector-level
# data). Every other inspection pool has one (nde_twoway_r1.csv).
NO_PERSON_SIDE = ("visual",)
FC_MANUAL = ("fcdut", "fcdeh", "fceeh", "fcfeh", "fcfut")
EDDY_AB = ("aet", "bet", "beo")
# (label, error_type) of each pool in spike/pools_summary.csv.
SUMMARY_LABEL: dict[str, tuple[str, str]] = {
    "bloodmiss": ("Bloodstain, erroneous excluded", "miss"),
    "footwear": ("Footwear, false exclusion", "miss"),
    "latenta": ("Latent prints 2011, false exclusion", "miss"),
    "latentb": ("Latent prints 2025, false exclusion", "miss"),
    "dermmiss": ("Dermoscopy, missed melanoma", "miss"),
    "brt": ("Aircraft sample B, radiographic", "miss"),
    "cpt": ("Aircraft sample C, penetrant", "miss"),
    "fea": ("Aircraft sample F, eddy current, automatic", "miss"),
    "fut": ("Aircraft sample F, ultrasonic", "miss"),
    "beo": ("Aircraft sample B, eddy current, overhead", "miss"),
    "aut": ("Aircraft sample A, ultrasonic", "miss"),
    "aet": ("Aircraft sample A, eddy current", "miss"),
    "bet": ("Aircraft sample B, eddy current", "miss"),
    "eeh": ("Aircraft sample E, eddy current", "miss"),
    "aua": ("Aircraft sample A, ultrasonic, semi-automatic", "miss"),
    "eea": ("Aircraft sample E, eddy current, automatic", "miss"),
    "feh": ("Aircraft sample F, eddy current", "miss"),
    "cut": ("Aircraft sample C, ultrasonic", "miss"),
    "visual": ("Visual inspection, Spencer 1996, flaws 1–15", "miss"),
    "bloodfa": ("Bloodstain, erroneous definitive", "false_alarm"),
    "dermfa": ("Dermoscopy, false positive", "false_alarm"),
    "fceea": ("Aircraft sample E, eddy current, automatic", "false_alarm"),
    "fceeh": ("Aircraft sample E, eddy current", "false_alarm"),
    "fcdeh": ("Aircraft sample D, eddy current", "false_alarm"),
    "fcfea": ("Aircraft sample F, eddy current, automatic", "false_alarm"),
    "fcfeh": ("Aircraft sample F, eddy current", "false_alarm"),
    "fcfut": ("Aircraft sample F, ultrasonic", "false_alarm"),
    "fcdut": ("Aircraft sample D, ultrasonic", "false_alarm"),
    "fcdunk": ("Aircraft sample D, eddy current, operation not stated", "false_alarm"),
}


def _review_name(code: str) -> str:
    """Return the dataset name a pool has in review_updates.csv."""
    if code in FORENSIC:
        return "/".join(FORENSIC[code])
    if code == "visual":
        return "visual/spencer1-15"
    return code.upper()


def nde_cell(code: str) -> tuple[str, str]:
    """Return (dataset, mode) of an inspection pool in the nde_twoway_* files.

    Raises:
        KeyError: if ``code`` is not one of the 21 inspection pools.
    """
    if code in NDE_MISS:
        return code.upper(), "miss"
    return FALSE_CALL[code], "false_call"


def is_nde(code: str) -> bool:
    """True for the 21 inspection pools of the Air Force data (13 misses, 8 false calls)."""
    return code in NDE_MISS or code in FALSE_CALL


def zero_ub(n: float) -> float:
    """One-sided 95% upper bound for a probability when 0 of n trials succeeded: 1 - 0.05^(1/n)."""
    return 1 - 0.05 ** (1 / n)


class Pools:
    """Per-pool quantities, each read from the analysis file that produced it."""

    def __init__(self, src: Sources) -> None:
        """Keep the sources."""
        self.src = src

    def _tw(self, code: str, col: str) -> float:
        ds, mode = FORENSIC[code]
        return self.src.pick(TWOWAY, col, {"dataset": ds, "mode": mode, "denom": "PRES"})

    def _derm(self, code: str, col: str) -> float:
        return self.src.pick(DERM, col, {"mode": DERM_MODE[code]})

    def _nde(self, analysis: str, ds: str, stat: str, col: str = "est") -> float:
        return self.src.pick(NDE, col, {"analysis": analysis, "dataset": ds, "stat": stat})

    def ndetw(self, code: str, col: str) -> float:
        """``col`` of an inspection pool's row in nde_twoway_r1.csv."""
        ds, mode = nde_cell(code)
        return self.src.pick(NDETW, col, {"dataset": ds, "mode": mode})

    def ndeextra(self, code: str, analysis: str, stat: str, col: str = "est") -> float:
        """``col`` of an inspection pool's row in nde_twoway_extra.csv."""
        ds, mode = nde_cell(code)
        return self.src.pick(NDEEXTRA, col, {"analysis": analysis, "dataset": ds, "mode": mode, "stat": stat})

    def ndecover(self, code: str, stat: str, scheme: str, col: str = "coverage_all") -> float:
        """``col`` of an inspection pool's row in nde_twoway_cover.csv."""
        ds, mode = nde_cell(code)
        return self.src.pick(NDECOVER, col, {"dataset": ds, "mode": mode, "stat": stat, "scheme": scheme})

    def _summary(self, code: str, col: str) -> float:
        """``col`` of the pool's row in pools_summary.csv, under its label or an alias of it."""
        label, etype = SUMMARY_LABEL[code]
        names = [label] + [old for old, new in pool_name_aliases(self.src).items() if new == label]
        for name in names:
            if self.src.select(SUMMARY, {"pool": name, "error_type": etype}):
                return self.src.pick(SUMMARY, col, {"pool": name, "error_type": etype})
        raise LookupError(f"{SUMMARY}: no row for {names} ({etype})")

    def rho(self, code: str) -> float:
        """Item-side coefficient: the uncorrected moment estimate for every pool."""
        if code in FORENSIC:
            return self._tw(code, "rho")
        if code in DERM_MODE:
            return self._derm(code, "rho")
        if is_nde(code):
            return self.ndetw(code, "rho")
        return self._summary(code, "rho_item")

    def bound(self, code: str, side: str) -> float:
        """Lower (``side='lo'``) or upper end of the item-side interval (two-way 95%; visual: flaw bootstrap)."""
        if code in FORENSIC:
            return self._tw(code, f"rho_twoway_{side}")
        if code in DERM_MODE:
            return self._derm(code, f"rho_twoway_{side}")
        if is_nde(code):
            return self.ndetw(code, f"rho_twoway_{side}")
        return self._summary(code, side)

    def rhop(self, code: str) -> float:
        """Person-side coefficient."""
        if code in FORENSIC:
            return self._tw(code, "rho_person")
        if code in DERM_MODE:
            return self._derm(code, "rho_person")
        return self.ndetw(code, "rho_person")

    def rhop_bound(self, code: str, side: str) -> float:
        """Lower or upper end of the person-side two-way 95% interval."""
        col = f"rho_person_twoway_{side}"
        if code in FORENSIC:
            return self._tw(code, col)
        if code in DERM_MODE:
            return self._derm(code, col)
        return self.ndetw(code, col)

    def ctwo(self, code: str) -> float:
        """Repeat probability c2 (forensic PRES cells and inspection pools)."""
        if code in FORENSIC:
            return self._tw(code, "c2")
        return self.ndetw(code, "c2")

    def p(self, code: str) -> float:
        """Error rate p (item-weighted)."""
        if code in FORENSIC:
            return self._tw(code, "p")
        if code in DERM_MODE:
            return self._derm(code, "p")
        if is_nde(code):
            return self.ndetw(code, "p")
        return self.src.pick(REVIEW, "est", {"block": "B", "dataset": _review_name(code), "stat": "p"})

    def results(self, code: str, col: str) -> float:
        """Column of results_r1.csv (forensic pools, PRES denominator)."""
        ds, mode = FORENSIC[code]
        return self.src.pick(RESULTS, col, {"dataset": ds, "mode": mode, "denom": "PRES"})

    def chain(self, code: str, side: str = "") -> float:
        """Observed three-person rate over the chain p c2^2 (and its interval end)."""
        if code in DERM_MODE:
            return self._derm(code, f"ratio_twoway_{side}" if side else "ratio")
        col = side if side else "est"
        if is_nde(code):
            return self.ndeextra(code, "chain", "ratio", col)
        return self.src.pick(REVIEW, col, {"block": "B", "dataset": _review_name(code),
                                           "stat": "ratio_obs_chain"})

    def nitems(self, code: str) -> float:
        """Number of items (flaws, pairs, lesions, sites) in the pool."""
        if code in FORENSIC:
            return self._tw(code, "n_items")
        if code in DERM_MODE:
            return self._derm(code, "n_items")
        if is_nde(code):
            return self.ndetw(code, "n_items")
        return float(len(spencer_pool_rows(self.src)))

    def npersons(self, code: str) -> float:
        """Number of people in the pool (inspection: inspectors with a cell on a kept flaw or site)."""
        if code == "visual":
            return float(len([c for c in self.src.rows(SPENCER)[0] if re.fullmatch(r"Ins\d+", c)]))
        if is_nde(code):
            return self.ndetw(code, "n_persons")
        if code in FORENSIC:
            return self._tw(code, "n_persons")
        return self._derm(code, "n_persons")

    def njudge(self, code: str) -> float:
        """Number of judgements (inspections, responses, diagnoses) in the pool."""
        if is_nde(code):
            return self.ndetw(code, "n_resp")
        if code in FORENSIC:
            return self._tw(code, "n_resp")
        return self._derm(code, "n_resp")

    def nerr(self, code: str) -> float:
        """Number of errors (misses or false calls) in an inspection pool."""
        return self.ndetw(code, "n_err")


def spencer_pool_rows(src: Sources) -> list[dict[str, str]]:
    """Rows of the visual inspection pool: flaws 1-15 (directed and apparent)."""
    return [r for r in src.rows(SPENCER) if not r["section"].startswith("found")
            and "5.2.5.3" not in r["section"]]


def minmax(values: Iterable[float], which: str) -> float:
    """Return the minimum (``which='min'``) or maximum of finite values."""
    vals = [v for v in values if math.isfinite(v)]
    if not vals:
        raise LookupError("no finite values")
    return min(vals) if which == "min" else max(vals)


def pool_name_aliases(src: Sources) -> dict[str, str]:
    """Alias -> label of a pool: ``POOL_NAME_ALIASES`` of fig2_rho_pools.py.

    Read from the source text (that module imports matplotlib, which this one does not need): the
    two dict assignments ``DERM_CELLS`` and ``POOL_NAME_ALIASES`` are evaluated from their literals, with
    ``DERM_CELLS["..."]`` references resolved.

    Raises:
        LookupError: if ``POOL_NAME_ALIASES`` is not found.
        TypeError: if it holds something other than strings.
    """
    consts: dict[str, dict[str, str]] = {}

    def value(node: ast.expr) -> str:
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            return consts[node.value.id][ast.literal_eval(node.slice)]
        out = ast.literal_eval(node)
        if not isinstance(out, str):
            raise TypeError(f"{FIG2}: non-string value in a pool-name table")
        return out

    for node in ast.parse(src.text(FIG2)).body:
        target = node.target if isinstance(node, ast.AnnAssign) else (
            node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None)
        if isinstance(target, ast.Name) and target.id in ("DERM_CELLS", "POOL_NAME_ALIASES") \
                and isinstance(node.value, ast.Dict):
            consts[target.id] = {ast.literal_eval(k): value(v) for k, v in zip(node.value.keys, node.value.values,
                                                                                strict=True)}
    if "POOL_NAME_ALIASES" not in consts:
        raise LookupError(f"{FIG2}: POOL_NAME_ALIASES not found")
    return consts["POOL_NAME_ALIASES"]


def pool_crosscheck(src: Sources) -> list[tuple[str, float, float]]:
    """Compare each pool's item-side value with spike/pools_summary.csv.

    Returns:
        (code, value from the analysis file, value in pools_summary.csv) for every
        pool where the two differ by more than 1e-6.
    """
    pools = Pools(src)
    out = []
    for code in SUMMARY_LABEL:
        a = pools.rho(code)
        b = pools._summary(code, "rho_item")
        if abs(a - b) > 1e-6:
            out.append((code, a, b))
    return out


def _missing_table1(src: Sources) -> dict[str, tuple[int, int, int, float]]:
    """Table 1 of spike/missing.log: dataset -> (persons, items, responses, median ans/person)."""
    out = {}
    pat = re.compile(r"^(fbi|latent2025|footwear|blood)\s+(\d+)\s+(\d+)\s+(\d+)\s+\|\s+\d+\s+([\d.]+)",
                     re.MULTILINE)
    for m in pat.finditer(src.text("spike/missing.log")):
        out.setdefault(m.group(1), (int(m.group(2)), int(m.group(3)), int(m.group(4)),
                                    float(m.group(5))))
    if len(out) != 4:
        raise LookupError("spike/missing.log: table 1 not found")
    return out


def matrix_stat(src: Sources, scope: str, stat: str) -> float:
    """``value`` of one (scope, stat) row of spike/matrix_check.csv.

    Raises:
        LookupError: If no row or more than one row matches.
    """
    return src.pick(MATRIX_CHECK, "value", {"scope": scope, "stat": stat})


def build_registry(root: Path) -> dict[str, Entry]:
    """Build the key -> Entry map for a project root.

    Args:
        root: Project root.

    Returns:
        Dict from key to its Entry.
    """
    src = Sources(root)
    pools = Pools(src)
    reg: dict[str, Entry] = {}

    def add(key: str, source: str, how: str, get: Getter | None = None, **kw: object) -> None:
        if key in reg:
            raise ValueError(f"duplicate key {key}")
        reg[key] = Entry(key=key, source=source, how=how, get=get, **kw)  # type: ignore[arg-type]

    def rev(block: str, ds: str, stat: str, col: str = "est") -> float:
        return src.pick(REVIEW, col, {"block": block, "dataset": ds, "stat": stat})

    # ---- pools: generated per code -------------------------------------------------
    all_codes = list(SUMMARY_LABEL)
    for code in all_codes:
        base = f"pool.{code}"
        if code in FORENSIC:
            s_rho = s_int = TWOWAY
        elif code in DERM_MODE:
            s_rho = s_int = DERM
        elif is_nde(code):
            s_rho, s_int = NDETW + " rho", NDETW + " rho_twoway_lo/hi"
        else:
            s_rho = s_int = SUMMARY
        add(f"{base}.rho", s_rho, "item-side rho of the pool (uncorrected moment estimate)",
            lambda c=code: pools.rho(c))
        add(f"{base}.rho.lo", s_int, "lower end of the item-side interval (two-way 95%; visual: flaw bootstrap)",
            lambda c=code: pools.bound(c, "lo"))
        add(f"{base}.rho.hi", s_int, "upper end of the item-side interval (two-way 95%; visual: flaw bootstrap)",
            lambda c=code: pools.bound(c, "hi"))
        add(f"{base}.nitems", "twoway_r1 / derm_r1 / nde_twoway_r1 n_items; spencer1996_table8.csv",
            "items in the pool", lambda c=code: pools.nitems(c))
        if code not in NO_PERSON_SIDE:
            add(f"{base}.rhop", "twoway_r1 / derm_r1 / nde_twoway_r1 rho_person",
                "person-side rho", lambda c=code: pools.rhop(c))
            for side in ("lo", "hi"):
                add(f"{base}.rhop.{side}", "twoway_r1 / derm_r1 / nde_twoway_r1 rho_person_twoway_" + side,
                    f"{side} end of the person-side two-way 95% interval",
                    lambda c=code, s=side: pools.rhop_bound(c, s))
        add(f"{base}.p", "twoway_r1 / derm_r1 / nde_twoway_r1 p; review_updates B (visual)",
            "error rate p, printed as a percentage", lambda c=code: pools.p(c), percent=True)
        if code in FORENSIC or is_nde(code):
            add(f"{base}.ctwo", "twoway_r1 (PRES) / nde_twoway_r1 c2", "c2, printed as a percentage",
                lambda c=code: pools.ctwo(c), percent=True)
        if code in FORENSIC and code != "latentb":  # results_r1.csv has no latent2025 rows
            add(f"{base}.cthree", RESULTS, "c3 (PRES), printed as a percentage",
                lambda c=code: pools.results(c, "c3"), percent=True)
        if code in FORENSIC or code in NDE_MISS or code in DERM_MODE or code == "visual":
            add(f"{base}.chain", "review_updates B ratio_obs_chain; derm_r1 ratio; nde_twoway_extra chain ratio",
                "observed E3 / (p c2^2)", lambda c=code: pools.chain(c))
        if code in DERM_MODE:
            add(f"{base}.chain.lo", DERM, "ratio_twoway_lo", lambda c=code: pools.chain(c, "lo"))
            add(f"{base}.chain.hi", DERM, "ratio_twoway_hi", lambda c=code: pools.chain(c, "hi"))
        if is_nde(code) or code == "visual":
            add(f"{base}.npersons", "nde_twoway_r1 n_persons; spencer1996_table8.csv Ins columns",
                "people in the pool", lambda c=code: pools.npersons(c))
        if code in FALSE_CALL:
            add(f"{base}.njudge", NDETW, "n_resp (inspections) of the false-call pool",
                lambda c=code: pools.njudge(c), note="Same number as pool.<code>.ninsp.")
        if is_nde(code):
            add(f"{base}.ninsp", NDETW, "n_resp: inspections (cells 0 or 1) on the kept flaws or sites",
                lambda c=code: pools.njudge(c))
            add(f"{base}.nerr", NDETW, "n_err: misses (miss pools) or false calls (false-call pools)",
                lambda c=code: pools.nerr(c))

    def ee_nflaws() -> float:
        a, b = pools.nitems("eeh"), pools.nitems("eea")
        if a != b:
            raise LookupError(f"EEH {a} and EEA {b} flaws differ")
        return a

    add("pool.ee.nflaws", NDE, "n_items of EEH and EEA (must be equal)", ee_nflaws)

    # ---- the 29 pools of Fig. 3 ----------------------------------------------------
    def summ(etype: str | None = None) -> list[dict[str, str]]:
        rows = src.rows(SUMMARY)
        return [r for r in rows if etype is None or r["error_type"] == etype]

    def band(lo: float, hi: float) -> float:
        return float(sum(1 for r in summ("miss") if lo <= float(r["rho_item"]) < hi))

    add("summary.all.npools", SUMMARY, "rows", lambda: float(len(summ())))
    add("summary.miss.npools", SUMMARY, "rows with error_type miss", lambda: float(len(summ("miss"))))
    add("summary.fa.npools", SUMMARY, "rows with error_type false_alarm",
        lambda: float(len(summ("false_alarm"))))
    add("summary.miss.nbelowlow", SUMMARY, "miss rows with rho_item < 0.05",
        lambda: band(-math.inf, THERP_LOW))
    add("summary.miss.nlowtomod", SUMMARY, "miss rows with 0.05 <= rho_item < 1/7",
        lambda: band(THERP_LOW, THERP_MOD))
    add("summary.miss.nmodtohigh", SUMMARY, "miss rows with 1/7 <= rho_item < 0.5",
        lambda: band(THERP_MOD, THERP_HIGH))
    add("summary.fa.nbelowlow", SUMMARY, "false-alarm rows with rho_item < 0.05",
        lambda: float(sum(1 for r in summ("false_alarm") if float(r["rho_item"]) < THERP_LOW)))
    add("summary.fa.nabovelow", SUMMARY, "false-alarm rows with rho_item >= 0.05",
        lambda: float(sum(1 for r in summ("false_alarm") if float(r["rho_item"]) >= THERP_LOW)))
    def twoway_miss_bounds() -> list[float]:
        return [pools.bound(c, "lo") for c in (*FORENSIC_MISS, "dermmiss")]

    add("summary.miss.twoway.npools", "twoway_r1.csv, derm_r1.csv", "forensic and dermoscopy miss pools (two-way intervals)",
        lambda: float(len(twoway_miss_bounds())))
    add("summary.miss.twoway.nciexclzero", "twoway_r1.csv, derm_r1.csv", "of these, two-way interval above zero",
        lambda: float(sum(1 for v in twoway_miss_bounds() if v > 0)))
    add("summary.sides.npools", SUMMARY, "rows with person_side == fig3 (both coefficients plotted in the sides figure)",
        lambda: float(sum(1 for r in summ() if r["person_side"] == "fig3")))

    def nde_sets(mode: str) -> list[str]:
        return sorted({r["dataset"] for r in src.rows(NDETW) if r["mode"] == mode})

    add("summary.ndemiss.npools", NDETW, "pools with mode=miss", lambda: float(len(nde_sets("miss"))))
    add("summary.ndefa.npools", NDETW, "pools with mode=false_call",
        lambda: float(len(nde_sets("false_call"))))

    def nde_miss_checked() -> list[str]:
        cells = {(r["dataset"], r["mode"]) for r in src.rows(NDECOVER)
                 if r["stat"] == "rho" and r["scheme"] == "twoway" and math.isfinite(float(r["coverage_all"]))}
        return [c for c in NDE_MISS if nde_cell(c) in cells]

    def forensic_checked() -> list[str]:
        cells = {(r["dataset"], r["mode"]) for f in ("spike/twoway_cover.csv", "spike/cover_extra.csv")
                 for r in src.rows(f) if r["stat"] == "rho" and r["scheme"] == "twoway"}
        out = [c for c in FORENSIC_MISS if FORENSIC[c] in cells]
        if ("derm_kurvers2016", "miss") in cells:
            out.append("dermmiss")
        return out

    def checked() -> list[str]:
        return forensic_checked() + nde_miss_checked()

    add("summary.miss.checked.npools", "twoway_cover.csv, cover_extra.csv, nde_twoway_cover.csv",
        "miss pools whose two-way interval was checked by simulation: forensic misses, dermoscopy misses, "
        "inspection misses", lambda: float(len(checked())),
        note="4 forensic, 1 dermoscopy miss, 13 inspection miss pools.")
    add("summary.miss.checked.nciexclzero", "as summary.miss.checked.npools; lower ends from twoway_r1, derm_r1, nde_twoway_r1",
        "of those pools, two-way interval lower end > 0", lambda: float(sum(pools.bound(c, "lo") > 0 for c in checked())))
    add("summary.ndemiss.nciexclzero", NDETW, "inspection miss pools whose two-way interval has lower end > 0",
        lambda: float(sum(pools.bound(c, "lo") > 0 for c in NDE_MISS)))
    def exclzero_threshold(which: str, value: float) -> float:
        """The stated threshold, after checking the sentence it stands in (Section 4.1): the inspection miss
        pools whose two-way interval excludes zero are exactly those with more than 40 flaws and more than
        50 inspectors."""
        big = {c for c in NDE_MISS if pools.nitems(c) > 40 and pools.npersons(c) > 50}
        excl = {c for c in NDE_MISS if pools.bound(c, "lo") > 0}
        if big != excl:
            raise ValueError(f"pools with interval above zero {sorted(excl)} != pools with >40 flaws and "
                             f">50 inspectors {sorted(big)} ({which})")
        return value

    add("summary.ndemiss.exclzero.minflaws", NDETW,
        "threshold in the sentence 'the five pools with more than 40 flaws and more than 50 inspectors'; the "
        "value is returned only if that set equals the set of inspection miss pools with lower end > 0",
        lambda: exclzero_threshold("flaws", 40.0))
    add("summary.ndemiss.exclzero.minpersons", NDETW,
        "as summary.ndemiss.exclzero.minflaws, the number of inspectors", lambda: exclzero_threshold("inspectors", 50.0))
    add("summary.ndefc.npersonhigher", NDETW, "false-call pools with rho_person > rho",
        lambda: float(sum(pools.rhop(c) > pools.rho(c) for c in FALSE_CALL)))
    add("summary.ndemiss.nitemhigher", NDETW, "inspection miss pools with rho > rho_person",
        lambda: float(sum(pools.rho(c) > pools.rhop(c) for c in NDE_MISS)))

    # ---- ranges over groups of pools -----------------------------------------------
    def rng(key: str, codes: tuple[str, ...], fn: Callable[[str], float], how: str, **kw: object) -> None:
        for which in ("min", "max"):
            add(f"{key}.{which}", "per-pool getters (see pool.*)", f"{which} of {how} over {', '.join(codes)}",
                lambda w=which: minmax((fn(c) for c in codes), w), **kw)

    rng("range.forensicmiss.rho", FORENSIC_MISS, pools.rho, "item-side rho")
    rng("range.forensicmiss.rhop", FORENSIC_MISS, pools.rhop, "person-side rho")
    rng("range.forensicmiss.p", FORENSIC_MISS, pools.p, "p", percent=True)
    rng("range.forensicmiss.ctwo", FORENSIC_MISS, lambda c: pools._tw(c, "c2"), "c2", percent=True)
    rng("range.forensicmiss.ratio", FORENSIC_MISS, lambda c: pools.rho(c) / pools.rhop(c), "rho / rho_person")
    rng("range.ec.rho", EDDY_AB, pools.rho, "item-side rho")
    rng("range.ec.rhop", EDDY_AB, pools.rhop, "person-side rho")
    rng("range.fcmanual.rho", FC_MANUAL, pools.rho, "item-side rho (uncorrected)")
    fc_codes = tuple(FALSE_CALL)
    rng("range.ndefc.rho", fc_codes, pools.rho, "item-side rho (uncorrected)")
    rng("range.ndefc.rhop", fc_codes, pools.rhop, "person-side rho")
    rng("range.ndemiss.rhop", NDE_MISS, pools.rhop, "person-side rho")

    def data_p(code: str) -> float:
        return pools.p(code)

    add("data.minerrorrate", "per-pool p (twoway_r1, derm_r1, nde_r1, review_updates B)",
        "smallest p over the 29 pools", lambda: minmax((data_p(c) for c in all_codes), "min"), percent=True,
        note="The same number is written in Section 3.1 as the inclusion threshold ('at least 4%'); the threshold itself is a design rule, here the smallest p of the 29 pools is checked.")

    def rare_cells() -> list[dict[str, str]]:
        return [r for r in src.rows(TWOWAY) if r["denom"] == "PRES" and r["mode"].startswith("FI")
                and "drop" not in r["mode"]]

    add("data.rare.maxerrorrate", TWOWAY, "largest p of the four count-only cells (FI, FI_strict, FI_wide; PRES)",
        lambda: max(float(r["p"]) for r in rare_cells()), percent=True)

    # ---- totals of judgements ------------------------------------------------------
    def visual_insp() -> float:
        return float(sum(int(r["n_inspected_reported"]) for r in spencer_pool_rows(src)))

    def hc_insp() -> float:
        return matrix_stat(src, "all", "cells.inspected")

    def derm_resp() -> float:
        return float(sum(float(r["n_resp"]) for r in src.rows(DERM)))

    def total_judgements() -> float:
        forensic = sum(v[2] for v in _missing_table1(src).values())
        return forensic + hc_insp() + visual_insp() + derm_resp() + hw_total(src)

    def est_resp() -> float:
        forensic = sum(pools.njudge(c) for c in FORENSIC)
        miss = sum(pools.njudge(c) for c in NDE_MISS)
        fc = sum(pools.njudge(c) for c in FALSE_CALL)
        return forensic + miss + fc + visual_insp()

    add("data.total.judgements.rounded", "missing.log table 1; matrix_check.csv cells.inspected; spencer1996_table8.csv; derm_r1.csv; "
        "handwriting_r1.csv _global n_rows_all",
        "forensic responses + Air Force inspections (cells of the matrix) + 179 visual + dermoscopy diagnoses + "
        "7,196 handwriting rows (baseline and second assignments)",
        total_judgements, round_to=1000, note="Includes all 7,196 rows of the handwriting study.")
    add("data.est.nresp.rounded", "twoway_r1 n_resp (5 pools); nde_twoway_r1 n_resp (13 miss, 8 false_call); spencer1996_table8.csv",
        "judgements inside the forensic and inspection estimates", est_resp, round_to=1000)
    add("data.est.nresp", "as data.est.nresp.rounded", "judgements inside the forensic and inspection estimates (exact)",
        est_resp)
    add("derm.nresp", DERM, "n_resp, misses + false positives", derm_resp)
    add("data.est.total.rounded", "as data.est.nresp.rounded, plus derm_r1.csv n_resp",
        "judgements inside the estimates of all 29 item pools", lambda: est_resp() + derm_resp(), round_to=1000)
    add("data.hc.ninsp", MATRIX_CHECK, "all / cells.inspected: inspections in the 16 matrices (cells 0 or 1)", hc_insp,
        note="Inspections counted in the cells; the sum of the printed row totals is transcribe.insp.byrow.")

    # ---- transcription (matrix_check.csv, the _m margins) ------------------------------
    def mc(scope: str, stat: str) -> Getter:
        return lambda: matrix_stat(src, scope, stat)

    def teardown_rows() -> float:
        n1 = len(src.rows("data/nde/transcribe/pass1/hc_teardown_fig7.csv"))
        n2 = len(src.rows("data/nde/transcribe/pass2/hc_teardown_fig7.csv"))
        if n1 != n2:
            raise LookupError(f"teardown passes differ: {n1} vs {n2}")
        return float(n1)

    def aua_dropped() -> float:
        rows = [r for r in src.rows(ROWTOT) if r["figure"] == "5-3" and r["asterisk"] == "0" and r["n"] != ""]
        dropped = sum(1 for r in rows if int(r["n"]) < 3)
        kept = pools.nitems("aua")
        if len(rows) - dropped != kept:
            raise LookupError(f"figure 5-3: {len(rows)} rows - {dropped} dropped != {kept:g} flaws in nde_twoway_r1")
        return float(dropped)

    def figures_m() -> float:
        n = len({r["figure"] for r in src.rows(ROWTOT)})
        if n != len({r["figure"] for r in src.rows(COLTOT)}):
            raise LookupError("row and column margins have different figures")
        return float(n)

    add("transcribe.nfigures", ROWTOT + ", " + COLTOT, "distinct figures (must agree)", figures_m)
    add("transcribe.nrows", ROWTOT, "rows (catalogued sites)", lambda: float(len(src.rows(ROWTOT))))
    add("transcribe.ncols", COLTOT, "rows (inspector columns)", lambda: float(len(src.rows(COLTOT))))
    add("transcribe.npages", MATRIX_CHECK, "all / pages", mc("all", "pages"))
    add("transcribe.teardown.nrows", "data/nde/transcribe/pass1|pass2/hc_teardown_fig7.csv",
        "rows of the teardown transcription (both passes, must be equal)", teardown_rows,
        note="The teardown table is not in the matrix; the row count of its two separate entries is used.")
    add("transcribe.aua.ndropped", ROWTOT, "figure 5-3 flaw rows with n < 3 (n from the cells); kept = n_items of AUA",
        aua_dropped)
    add("transcribe.adjud.maxrhochange", "no result file", "",
        no_source="No log or result file prints 'adjudication changes rho by at most 0.003'; checking it needs rho rerun before and after the adjudication.")
    mc_keys: tuple[tuple[str, str, str, str], ...] = (
        ("transcribe.ncells", "all", "cells", "cells of the 16 matrices"),
        ("transcribe.ninsp", "all", "cells.inspected", "cells with 0 or 1 (inspected)"),
        ("transcribe.nfound", "all", "cells.found", "cells with 1 (found)"),
        ("transcribe.nruled", "all", "status.adjudicated", "cells ruled on against the scan"),
        ("transcribe.nruled.disagree", "adjudicated", "disagree", "ruled cells: two different valid entries"),
        ("transcribe.nruled.review", "adjudicated", "review", "ruled cells: at least one entry marked illegible"),
        ("transcribe.nruled.samplef", "adjudicated", "sample_f", "ruled cells on Figures 5-14 to 5-16"),
        ("transcribe.nruled.read", "adjudicated", "conf.read", "ruled cells: glyph legible on the scan"),
        ("transcribe.nruled.total", "adjudicated", "conf.total", "ruled cells: decided by the printed totals"),
        ("transcribe.nruled.conflict", "adjudicated", "conf.conflict", "ruled cells: printed totals disagree"),
        ("transcribe.ncorrected", "all", "status.corrected", "cells where both entries were corrected"),
        ("transcribe.ncorrected.blank", "corrected", "blank_to_notfound",
         "corrections: both entries 'not inspected', faded mark read as 0"),
        ("transcribe.cols.printed", "columns", "with_printed_total", "columns with a printed total"),
        ("transcribe.cols.match", "columns", "match", "columns whose cells reproduce the printed total"),
        ("transcribe.cols.pctfit", "columns", "pct_fit", "columns that fit the printed percentage only"),
        ("transcribe.cols.differ", "columns", "inconsistent", "columns whose cells differ from the printed total"),
        ("transcribe.cols.clean.printed", "columns", "clean.with_printed_total",
         "columns with a printed total in which no cell was decided or changed"),
        ("transcribe.cols.clean.match", "columns", "clean.match", "of those, cells reproduce the printed total"),
        ("transcribe.cols.clean.pctfit", "columns", "clean.pct_fit", "of those, cells fit the printed percentage only"),
        ("transcribe.insp.rowsleftout", "totals", "inspected.rows_left_out",
         "inspections in the rows that have no printed row total"),
        ("transcribe.rows.printed", "rows", "with_printed_total", "rows with a printed total"),
        ("transcribe.rows.match", "rows", "match", "rows whose cells reproduce the printed total"),
        ("transcribe.rows.differ", "rows", "differ", "rows whose cells differ from the printed total"),
        ("transcribe.rows.differbyone", "rows", "differ_by_one", "of those, differing by one"),
        ("transcribe.rows.leftout", "rows", "no_printed_total", "rows without a printed total"),
        ("transcribe.finds.cells", "totals", "found.cells", "finds counted in the cells"),
        ("transcribe.insp.cells", "totals", "inspected.cells", "inspections counted in the cells"),
        ("transcribe.finds.bycol", "totals", "found.printed_by_column", "printed column totals of finds, summed"),
        ("transcribe.finds.byrow", "totals", "found.printed_by_row", "printed row totals of finds, summed"),
        ("transcribe.insp.bycol", "totals", "inspected.printed_by_column", "printed column totals of inspections, summed"),
        ("transcribe.insp.byrow", "totals", "inspected.printed_by_row", "printed row totals of inspections, summed"),
    )
    for key, scope, stat, how in mc_keys:
        add(key, MATRIX_CHECK, f"{scope} / {stat}: {how}", mc(scope, stat))
    coppe = "spike/coppe_check.csv"
    for key, stat, how in (
        ("transcribe.coppe.nrows", "reprinted.rows", "flaws in the part of Figure 5-1 reprinted by Coppe et al. 2008, Table 1"),
        ("transcribe.coppe.ncols", "reprinted.cols", "inspectors in that part"),
        ("transcribe.coppe.ncells", "reprinted.cells", "cells in that part"),
        ("transcribe.coppe.nagree", "best_page.agree", "of those, identical in our matrix (matched by flaw and column position)"),
        ("transcribe.fig51.ninsp", "figure.inspected", "inspections in Figure 5-1 in our matrix (Coppe et al. print 2,603)"),
    ):
        add(key, coppe, f"{stat}: {how}", lambda s=stat: float(src.pick(coppe, "value", {"stat": s})))
    add("transcribe.agree.pct", MATRIX_CHECK,
        "all / agree_rate: identical entries among cells both entries gave 1, 0 or not inspected (percent)",
        mc("all", "agree_rate"), percent=True)

    def d_sites() -> float:
        return float(sum(1 for r in src.rows(ROWTOT) if r["figure"] == "5-9" and r["asterisk"] == "1"))

    add("nde.d.nsites", ROWTOT, "figure 5-9 rows with asterisk (unconfirmed sites of sample D)", d_sites)
    add("falsecall.d.nsites", ROWTOT, "same as nde.d.nsites", d_sites,
        note="Same number as nde.d.nsites (two keys for one number).")
    add("falsecall.nsites.lo", NDETW, "min of n_items over the 8 false-call pools",
        lambda: minmax((pools.nitems(c) for c in FALSE_CALL), "min"))
    add("falsecall.nsites.hi", NDETW, "max of n_items over the 8 false-call pools",
        lambda: minmax((pools.nitems(c) for c in FALSE_CALL), "max"))

    # registry continues in _register_rest
    _register_rest(src, pools, add, rev)
    _register_strengthen(src, pools, add)
    return reg


LEVEL_SCORE = "spike/level_score.csv"
LOWP = "spike/published_lowp.csv"
DECOMP = "spike/decomp.csv"


def _register_strengthen(src: Sources, pools: Pools, add: Callable[..., None]) -> None:
    """Register the keys of the level scores, the published low-p counts and the size decomposition.

    Args:
        src: Sources.
        pools: Pool getters (interval ends of pools_summary.csv).
        add: The registry's ``add`` function.
    """
    # ---- THERP level scores (r1_level_score.py) ------------------------------------------
    def lsrows(group: str, level: str) -> list[dict[str, str]]:
        rows = [r for r in src.rows(LEVEL_SCORE) if r["level"] == level]
        if group == "miss":
            return [r for r in rows if r["error_type"] == "miss"]
        if group == "misslowp":
            return [r for r in rows if r["error_type"] == "miss" and float(r["p"]) < 0.2]
        if group == "fa":
            return [r for r in rows if r["error_type"] == "false_alarm"]
        if group == "fcmanual":
            return [r for r in rows if r["code"] in FC_MANUAL]
        if group == "dermfa":
            return [r for r in rows if r["code"] == "dermfa"]
        raise KeyError(group)

    def ratios(group: str, level: str) -> list[float]:
        vals = [float(r["ratio"]) for r in lsrows(group, level)]
        if not vals:
            raise LookupError(f"{LEVEL_SCORE}: no rows for {group}/{level}")
        return vals

    def within(group: str, level: str, factor: float = 1.25) -> float:
        return float(sum(1 / factor <= v <= factor for v in ratios(group, level)))

    def side_count(group: str, level: str, side: str) -> float:
        n = 0
        for r in lsrows(group, level):
            lo, hi = pools._summary(r["code"], "lo"), pools._summary(r["code"], "hi")
            n += (lo > float(r["rho_level"])) if side == "above" else (hi < float(r["rho_level"]))
        return float(n)

    lsh = "level_score.csv: ratio = (p + rho_L (1 - p)) / (p + rho (1 - p))"
    add("score.miss.mod.maxfactor", LEVEL_SCORE, f"{lsh}; miss, moderate: max of max(ratio, 1/ratio)",
        lambda: max(max(v, 1 / v) for v in ratios("miss", "mod")))
    for which in ("min", "max"):
        add(f"score.miss.mod.ratio.{which}", LEVEL_SCORE, f"{lsh}; miss, moderate: {which} ratio",
            lambda w=which: minmax(ratios("miss", "mod"), w))
    for which in ("min", "max"):
        add(f"score.miss.zero.ratio.{which}", LEVEL_SCORE, f"{lsh}; miss, zero: {which} ratio",
            lambda w=which: minmax(ratios("miss", "zero"), w))
    for lv in ("mod", "zero"):  # the same as percentages
        for which in ("min", "max"):
            add(f"score.miss.{lv}.ratio.{which}.pct", LEVEL_SCORE, f"{lsh}; miss, {lv}: {which} ratio, as a percentage",
                get=lambda w=which, v=lv: minmax(ratios("miss", v), w), percent=True)
    add("score.miss.zero.maxunder", LEVEL_SCORE, f"{lsh}; miss, zero: 1 / min ratio",
        lambda: 1 / min(ratios("miss", "zero")))
    add("score.miss.low.maxunder", LEVEL_SCORE, f"{lsh}; miss, low: 1 / min ratio",
        lambda: 1 / min(ratios("miss", "low")))
    add("score.miss.high.maxover", LEVEL_SCORE, f"{lsh}; miss, high: max ratio", lambda: max(ratios("miss", "high")))
    for lv in ("zero", "low", "mod", "high"):
        add(f"score.miss.{lv}.ninside", LEVEL_SCORE, f"miss pools whose interval contains the {lv} level (inside = 1)",
            lambda v=lv: float(sum(int(r["inside"]) for r in lsrows("miss", v))))
        add(f"score.miss.{lv}.nwithin", LEVEL_SCORE, f"miss pools with ratio in [1/1.25, 1.25] at the {lv} level",
            lambda v=lv: within("miss", v))
    add("score.miss.mod.nabove", "level_score.csv; pools_summary.csv lo",
        "miss pools whose interval lies wholly above 1/7 (lo > 1/7)", lambda: side_count("miss", "mod", "above"))
    add("score.miss.mod.nbelow", "level_score.csv; pools_summary.csv hi",
        "miss pools whose interval lies wholly below 1/7 (hi < 1/7)", lambda: side_count("miss", "mod", "below"))
    add("summary.miss.nciexclzero", "level_score.csv; pools_summary.csv lo",
        "miss pools (all 19, the visual benchmark with its flaw-resampling interval) whose interval has lower end > 0",
        lambda: float(sum(pools._summary(r["code"], "lo") > 0 for r in lsrows("miss", "zero"))))
    add("score.misslowp.npools", LEVEL_SCORE, "miss pools with p < 0.2",
        lambda: float(len(lsrows("misslowp", "zero"))))
    def mod_over_zero(p: float) -> float:
        """c2 under moderate dependence divided by c2 under zero dependence at error rate p."""
        return (p + (1 - p) / 7) / p

    add("levels.modoverzero.insp.max", "nde_twoway_r1.csv p (13 miss pools); spencer1996_table8.csv",
        "largest (p + (1 - p)/7)/p over the inspection miss pools and the visual benchmark",
        lambda: max(mod_over_zero(pools.p(c)) for c in (*NDE_MISS, "visual")))
    for which, side in (("min", "lo"), ("max", "hi")):
        add(f"levels.modoverzero.lowp.{side}", LEVEL_SCORE, f"{which} of (p + (1 - p)/7)/p over the miss pools with p < 0.2",
            lambda w=which: minmax((mod_over_zero(float(r["p"])) for r in lsrows("misslowp", "zero")), w))
    add("score.misslowp.low.nabove", "level_score.csv; pools_summary.csv lo",
        "miss pools with p < 0.2 whose interval lies wholly above 0.05 (lo > 0.05)",
        lambda: side_count("misslowp", "low", "above"))
    add("score.misslowp.zero.nabove", "level_score.csv; pools_summary.csv lo",
        "miss pools with p < 0.2 whose interval lies wholly above 0 (lo > 0)",
        lambda: side_count("misslowp", "zero", "above"))
    for which in ("min", "max"):
        other = "max" if which == "min" else "min"
        for lv in ("zero", "low"):
            add(f"score.misslowp.{lv}.ratio.{which}", LEVEL_SCORE,
                f"miss pools with p < 0.2, {lv}: {which} ratio",
                lambda v=lv, w=which: minmax(ratios("misslowp", v), w))
        for lv in ("low", "mod"):
            add(f"score.misslowp.{lv}.limit.{which}", LEVEL_SCORE,
                f"miss pools with p < 0.2, {lv}: {which} of rho_level / rho (the ratio as p tends to 0)",
                lambda v=lv, o=other: float(lsrows("misslowp", v)[0]["rho_level"])
                / minmax((float(r["rho"]) for r in lsrows("misslowp", v)), o))
    for which in ("min", "max"):
        other = "max" if which == "min" else "min"
        add(f"score.misslowp.p.{which}", LEVEL_SCORE, f"miss pools with p < 0.2: {which} p",
            lambda w=which: minmax((float(r["p"]) for r in lsrows("misslowp", "zero")), w), percent=True)
        for lv in ("zero", "low"):
            add(f"score.misslowp.{lv}.under.{which}", LEVEL_SCORE,
                f"miss pools with p < 0.2, {lv}: 1 / ({other} ratio)",
                lambda v=lv, o=other: 1 / minmax(ratios("misslowp", v), o))
        add(f"score.misslowp.mod.ratio.{which}", LEVEL_SCORE, f"miss pools with p < 0.2, moderate: {which} ratio",
            lambda w=which: minmax(ratios("misslowp", "mod"), w))
        add(f"score.misslowp.high.over.{which}", LEVEL_SCORE, f"miss pools with p < 0.2, high: {which} ratio",
            lambda w=which: minmax(ratios("misslowp", "high"), w))
        add(f"score.fcmanual.zero.ratio.{which}", LEVEL_SCORE, f"FC_MANUAL pools, zero: {which} ratio",
            lambda w=which: minmax(ratios("fcmanual", "zero"), w))
        add(f"score.fcmanual.mod.over.{which}", LEVEL_SCORE, f"FC_MANUAL pools, moderate: {which} ratio",
            lambda w=which: minmax(ratios("fcmanual", "mod"), w))
    add("score.fa.zero.nwithin", LEVEL_SCORE, "false-alarm pools with ratio in [1/1.25, 1.25] at zero dependence",
        lambda: within("fa", "zero"))
    add("score.dermfa.mod.ratio", LEVEL_SCORE, "dermfa, moderate: ratio", lambda: ratios("dermfa", "mod")[0])
    add("score.dermfa.high.ratio", LEVEL_SCORE, "dermfa, high: ratio", lambda: ratios("dermfa", "high")[0])

    # ---- published counts at lower error rates (r1_published_lowp.py) ---------------------
    def pl(source: str, quantity: str, kind: str | None = None, col: str = "value") -> float:
        flt = {"source": source, "quantity": quantity}
        if kind:
            flt["kind"] = kind
        return src.pick(LOWP, col, flt)

    kaw, hf, sac, hfe, summ = ("Kawado 2003", "Harris & French 1980", "Groth 2018",
                               "HRA empirical study (OSTI 1326362)", "summary")
    lb, ub = "lower_bound", "upper_bound"
    kn = "Kawado 2003, Tables 1 and 2 of the full text; errors revealed by any of four verification passes"
    lowp_keys: tuple[tuple[str, str, str, str | None, str, bool], ...] = (
        ("lowp.kawado.nfields", kaw, "n_fields", None, "value", False),
        ("lowp.kawado.nerr", kaw, "n_errors", None, "value", False),
        ("lowp.kawado.p", kaw, "p", None, "value", True),
        ("lowp.kawado.nforms", kaw, "n_forms", None, "value", False),
        ("lowp.kawado.nfieldsperform", kaw, "n_fields_per_form", None, "value", False),
        ("lowp.kawado.other.ncorrect", kaw, "other.ncorrect", None, "value", False),
        ("lowp.kawado.other.nwrong", kaw, "other.nmissed", None, "value", False),
        ("lowp.kawado.same.ncorrect", kaw, "same.ncorrect", None, "value", False),
        ("lowp.kawado.same.nwrong", kaw, "same.nmissed", None, "value", False),
        ("lowp.kawado.other.detect", kaw, "other.detect", None, "value", True),
        ("lowp.kawado.other.ctwo", kaw, "other.c2", None, "value", True),
        ("lowp.kawado.other.rho", kaw, "other.rho", None, "value", False),
        ("lowp.kawado.other.rho.lo", kaw, "other.rho", None, "lo", False),
        ("lowp.kawado.other.rho.hi", kaw, "other.rho", None, "hi", False),
        ("lowp.kawado.same.detect", kaw, "same.detect", None, "value", True),
        ("lowp.kawado.same.ctwo", kaw, "same.c2", None, "value", True),
        ("lowp.kawado.same.rho", kaw, "same.rho", None, "value", False),
        ("lowp.kawado.zero.under", kaw, "other.zero_under", None, "value", False),
        ("lowp.kawado.low.under", kaw, "other.low_under", None, "value", False),
        ("lowp.kawado.mod.ratio", kaw, "other.mod_ratio", None, "value", False),
        ("lowp.kawado.ef", kaw, "other.ef", None, "value", False),
        ("lowp.kawado.gain", kaw, "other.gain", None, "value", False),
        ("lowp.hf.npos", hf, "n_positions", None, "value", False),
        ("lowp.hf.p", hf, "p", None, "value", True),
        ("lowp.hf.nsame", hf, "n_same_wrong", None, "value", False),
        ("lowp.hf.ctwo.lb", hf, "c2", lb, "value", True),
        ("lowp.hf.rho.lb", hf, "rho", lb, "value", False),
        ("lowp.hf.nerr", hf, "n_errors", None, "value", False),
        ("lowp.hf.dep.nmiss", hf, "dep.nmissed", None, "value", False),
        ("lowp.hf.dep.miss", hf, "dep.missed", None, "value", True),
        ("lowp.hfuc.p", hf, "uc.p", None, "value", True),
        ("lowp.hfuc.rho.lb", hf, "uc.rho", lb, "value", False),
        ("lowp.sacada.ntoe", sac, "n_toe", None, "value", False),
        ("lowp.sacada.ncrewtoe", sac, "n_crew_toe", None, "value", False),
        ("lowp.sacada.nunsat", sac, "n_unsat", None, "value", False),
        ("lowp.sacada.ntoeunsat", sac, "n_toe_unsat", None, "value", False),
        ("lowp.sacada.p", sac, "p", None, "value", True),
        ("lowp.sacada.crews", sac, "crews", None, "value", False),
        ("lowp.sacada.pairs.lb", sac, "pairs", lb, "value", False),
        ("lowp.sacada.pairs.indep", sac, "pairs_indep", None, "value", False),
        ("lowp.sacada.ctwo.lb", sac, "c2", lb, "value", True),
        ("lowp.sacada.ctwo.ub", sac, "c2", ub, "value", True),
        ("lowp.sacada.rho.lb", sac, "rho", lb, "value", False),
        ("lowp.sacada.rho.ub", sac, "rho", ub, "value", False),
        ("lowp.sacada.rho.lb.n16", sac, "rho.n16", lb, "value", False),
        ("lowp.hfe.nhfe", hfe, "n_events", None, "value", False),
        ("lowp.hfe.p", hfe, "p", None, "value", True),
        ("lowp.hfe.rho", hfe, "rho", None, "value", False),
        ("lowp.hfe.rho.lo", hfe, "rho", None, "lo", False),
        ("lowp.hfe.rho.hi", hfe, "rho", None, "hi", False),
        ("lowp.hfe.ncrews.min", hfe, "ncrews.min", None, "value", False),
        ("lowp.hfe.ncrews.max", hfe, "ncrews.max", None, "value", False),
        ("lowp.rho.min", summ, "rho.min", None, "value", False),
        ("lowp.rho.max", summ, "rho.max", None, "value", False),
        ("lowp.zero.under.min", summ, "zero_under.min", None, "value", False),
        ("lowp.zero.under.max", summ, "zero_under.max", None, "value", False),
        ("lowp.p.min", summ, "p.min", None, "value", True),
        ("lowp.p.max", summ, "p.max", None, "value", True),
        ("lowp.cdisp.rho.min", summ, "cdisp.rho.min", None, "value", False),
        ("lowp.cdisp.rho.max", summ, "cdisp.rho.max", None, "value", False),
        ("lowp.cdisp.sacada.rho.min", summ, "cdisp.sacada.rho.min", None, "value", False),
        ("lowp.cdisp.sacada.rho.max", summ, "cdisp.sacada.rho.max", None, "value", False),
    )
    for key, source, quantity, kind, col, pct in lowp_keys:
        add(key, LOWP, f"{source} / {quantity}{' / ' + kind if kind else ''}, column {col}",
            lambda s=source, q=quantity, k=kind, c=col: pl(s, q, k, c), percent=pct,
            note=kn if source == kaw else "")
    add("lowp.sacada.pairs.ratio", LOWP, "Groth 2018 / pairs_ratio / lower_bound, rounded down to an integer",
        lambda: float(math.floor(pl(sac, "pairs_ratio", lb))), note="Rounded down: the ratio is a lower bound.")
    pub = "spike/published_r1.csv"

    def monson_other_p() -> list[float]:
        return [float(r["p"]) for r in src.rows(pub) if r["source"] == "Monson 2023" and r["pairing"] == "different"
                and r["error_mode"].startswith("false elimination")]

    for which in ("min", "max"):
        add(f"pub.monson.other.p.{which}", pub, f"{which} p, Monson false elimination, different examiner",
            lambda w=which: minmax(monson_other_p(), w), percent=True)

    # ---- size decomposition of the inspection miss pools (r1_decomp.py) ------------------
    def dc(stat: str) -> float:
        return src.pick(DECOMP, "value", {"block": "summary", "stat": stat})

    for key, stat, how in (("decomp.npools", "npools", "inspection miss pools"),
                           ("decomp.rmse.model", "rmse_model", "RMSE of rho_size + (1 - rho_size) c against rho"),
                           ("decomp.rmse.mod", "rmse_mod", "RMSE of 1/7 against rho"),
                           ("decomp.corr", "corr_model", "correlation of prediction and rho"),
                           ("decomp.rhosize.min", "rhosize_min", "smallest rho_size"),
                           ("decomp.rhosize.max", "rhosize_max", "largest rho_size")):
        add(key, DECOMP, f"summary / {stat}: {how}", lambda s=stat: dc(s))


def _register_rest(src: Sources, pools: Pools, add: Callable[..., None],
                   rev: Callable[..., float]) -> None:
    """Register the non-pool keys (coverage, checks, side results, literals).

    Args:
        src: Sources.
        pools: Pool getters.
        add: The registry's ``add`` function.
        rev: Getter for review_updates.csv (block, dataset, stat[, col]).
    """
    cover_files = ("spike/twoway_cover.csv", "spike/cover_extra.csv")

    def cov(ds: str, mode: str, stat: str, scheme: str) -> float:
        hits = [r for f in cover_files for r in src.rows(f)
                if (r["dataset"], r["mode"], r["stat"], r["scheme"]) == (ds, mode, stat, scheme)]
        if len(hits) != 1:
            raise LookupError(f"coverage {ds}/{mode}/{stat}/{scheme}: {len(hits)} rows")
        return float(hits[0]["coverage_all"])

    five = list(FORENSIC.values())
    for scheme, key in (("twoway", "cover.twoway"), ("items", "cover.itemonly")):
        for which, side in (("min", "lo"), ("max", "hi")):
            add(f"{key}.{side}", "twoway_cover.csv (4 cells) + cover_extra.csv (blood FalsePrompt_D)",
                f"{which} of coverage_all, stat rho, scheme {scheme}, five forensic pools",
                lambda s=scheme, w=which: minmax((cov(d, m, "rho", s) for d, m in five), w))
    add("cover.dermfa.twoway", "spike/cover_extra.csv", "derm fp, rho, twoway",
        lambda: cov("derm_kurvers2016", "fp", "rho", "twoway"))
    add("cover.dermmiss.twoway", "spike/cover_extra.csv", "derm miss, rho, twoway",
        lambda: cov("derm_kurvers2016", "miss", "rho", "twoway"))
    add("cover.dermfa.person.twoway", "spike/cover_extra.csv", "derm fp, rho_person, twoway",
        lambda: cov("derm_kurvers2016", "fp", "rho_person", "twoway"))
    add("cover.person.twoway.min", "twoway_cover.csv, cover_extra.csv",
        "min coverage of the person-side two-way interval over the five forensic pools and dermoscopy misses",
        lambda: min([cov(d, m, "rho_person", "twoway") for d, m in five]
                    + [cov("derm_kurvers2016", "miss", "rho_person", "twoway")]),
        note="Includes the dermoscopy miss pool (0.963); the five forensic pools alone give 0.967, rounded to 0.97.")

    def rare_cov(which: str) -> float:
        vals = [float(r["coverage_all"]) for r in src.rows("spike/twoway_cover.csv")
                if r["dataset"] == "latent2025" and r["mode"] == "FI" and r["stat"] in ("rho", "rho_person")]
        return minmax(vals, which)

    add("cover.rare.lo", "spike/twoway_cover.csv", "min coverage, latent2025 FI, rho and rho_person, all schemes",
        lambda: rare_cov("min"))
    add("cover.rare.hi", "spike/twoway_cover.csv", "max of the same", lambda: rare_cov("max"))

    # ---- inspection pools: coverage of the two-way interval (nde_twoway_cover.csv) ------------
    nde_codes = (*NDE_MISS, *FALSE_CALL)

    def nde_cov(codes: Iterable[str], stat: str, scheme: str) -> dict[str, float]:
        return {c: pools.ndecover(c, stat, scheme) for c in codes}

    def good_cov() -> list[float]:
        return [v for v in nde_cov(nde_codes, "rho", "twoway").values() if v >= COVER_GOOD]

    def low_cov(code: str) -> float:
        """Coverage of one of the pools below COVER_GOOD; stops if the set of such pools is not EEH, FUT misses."""
        low = sorted(c for c, v in nde_cov(nde_codes, "rho", "twoway").items() if v < COVER_GOOD)
        if low != ["eeh", "fut"]:
            raise LookupError(f"{NDECOVER}: pools with two-way coverage < {COVER_GOOD} are {low}, expected eeh, fut")
        return pools.ndecover(code, "rho", "twoway")

    cv = f"{NDECOVER}: coverage_all of the nominal 95% interval, stat rho"
    add("cover.nde.npools", NDECOVER, "inspection pools with a stat rho, scheme twoway row",
        lambda: float(len(nde_cov(nde_codes, "rho", "twoway"))))
    add("cover.nde.twoway.ngood", NDECOVER, f"{cv}, scheme twoway: pools with coverage >= {COVER_GOOD}",
        lambda: float(len(good_cov())))
    add("cover.nde.twoway.lo", NDECOVER, f"{cv}, scheme twoway: min over the pools with coverage >= {COVER_GOOD}",
        lambda: min(good_cov()))
    add("cover.nde.twoway.hi", NDECOVER, f"{cv}, scheme twoway: max over the pools with coverage >= {COVER_GOOD}",
        lambda: max(good_cov()))
    add("cover.eeh.twoway", NDECOVER, f"{cv}, scheme twoway, EEH miss (below {COVER_GOOD})", lambda: low_cov("eeh"))
    add("cover.fut.twoway", NDECOVER, f"{cv}, scheme twoway, FUT miss (below {COVER_GOOD})", lambda: low_cov("fut"))
    add("cover.nde.person.twoway.min", NDECOVER, f"{NDECOVER}: min coverage_all, stat rho_person, scheme twoway, 21 pools",
        lambda: min(nde_cov(nde_codes, "rho_person", "twoway").values()))
    for which, side in (("min", "lo"), ("max", "hi")):
        add(f"cover.nde.itemonly.{side}", NDECOVER, f"{cv}, scheme items: {which} over the 13 miss pools",
            lambda w=which: minmax(nde_cov(NDE_MISS, "rho", "items").values(), w))
        add(f"cover.falsecall.items.{side}", NDECOVER, f"{cv}, scheme items: {which} over the 8 false-call pools",
            lambda w=which: minmax(nde_cov(FALSE_CALL, "rho", "items").values(), w),
            note="8 false-call pools.")
        add(f"sim.bias.raw.{side}", NDECOVER, f"{which} of |bias| (stat rho, mean estimate - model value) over the 21 pools",
            lambda w=which: minmax((abs(pools.ndecover(c, "rho", "twoway", "bias")) for c in nde_codes), w),
            note="21 inspection pools, all negative.")

    for which, side in (("min", "lo"), ("max", "hi")):
        add(f"bias.nde.{side}", NDEEXTRA, f"{which} of b = rho/I + rho_person/J (analysis bias), 13 miss pools",
            lambda w=which: minmax((pools.ndeextra(c, "bias", "b") for c in NDE_MISS), w))
        add(f"bias.ndefc.{side}", NDEEXTRA, f"{which} of b = rho/I + rho_person/J (analysis bias), 8 false-call pools",
            lambda w=which: minmax((pools.ndeextra(c, "bias", "b") for c in FALSE_CALL), w),
            note="rho of D-EX is negative; b is computed by the original formula (without max(rho, 0)).")
        add(f"bias.forensic.{side}", TWOWAY,
            f"{which} of b = rho/I + rho_person/J (J: people with at least three answers), five forensic pools",
            lambda w=which: minmax((pools.rho(c) / pools.nitems(c) + pools.rhop(c) / pools._tw(c, "n_persons_ge3")
                                    for c in FORENSIC), w),
            note="Computed from twoway_r1.csv.")
        add(f"pb.width.{side}", MARGINS, f"{which} of pb_*_pct_width_ratio, forensic block",
            lambda w=which: minmax((float(r["est"]) for r in src.rows(MARGINS)
                                    if r["block"] == "forensic" and r["stat"].endswith("_pct_width_ratio")), w))

    def nde_sim_sets(modes: tuple[str, ...]) -> float:
        return float(len({(r["dataset"], r["mode"]) for r in src.rows(NDECOVER)
                          if r["stat"] == "rho" and r["scheme"] == "twoway" and r["mode"] in modes}))

    add("sim.nde.nsets", NDECOVER, "inspection pools in the coverage simulation", lambda: nde_sim_sets(("miss", "false_call")))
    add("sim.nde.falsecall.nsets", NDECOVER, "false-call pools in the coverage simulation",
        lambda: nde_sim_sets(("false_call",)))

    # ---- three people ------------------------------------------------------------------
    for which, side in (("min", "min"), ("max", "max")):
        add(f"chain.forensic.{side}", REVIEW, f"{which} of B ratio_obs_chain, five forensic cells",
            lambda w=which: minmax((pools.chain(c) for c in FORENSIC), w))

    def chain_nde(which: str, drop_aua: bool) -> float:
        codes = [c for c in NDE_MISS if not (drop_aua and c == "aua")]
        return minmax((pools.chain(c) for c in codes), which)

    add("chain.nde.min", NDEEXTRA, "min of chain ratio (E3 / p c2^2) over the 12 inspection miss pools other than AUA",
        lambda: chain_nde("min", True),
        note="Wording: '12 of the 13 pools are within 1.0-1.3; the pool with only 3-4 inspections per site (AUA) is 0.8'; AUA uses pool.aua.chain on its own.")
    add("chain.nde.max", NDEEXTRA, "max of chain ratio over the 13 inspection miss pools (CPT)",
        lambda: chain_nde("max", False))

    # ---- conditioning on size ---------------------------------------------------------
    def c_rows(stat: str, drop: tuple[str, ...] = ()) -> list[float]:
        return [float(r["est"]) for r in src.rows(REVIEW) if r["block"] == "C" and r["stat"] == stat
                and r["dataset"] != "all_11" and r["dataset"] not in drop]

    add("cond.npools", REVIEW, "C block datasets with rho_cond", lambda: float(len(c_rows("rho_cond"))))
    add("cond.median.without", REVIEW, "median of rho_bb0 (C block)", lambda: statistics.median(c_rows("rho_bb0")))
    add("cond.median.with", REVIEW, "median of rho_cond (C block)", lambda: statistics.median(c_rows("rho_cond")))
    add("cond.median.moment", NDETW, "median of the moment estimates rho of the pools in the C block",
        lambda: statistics.median(pools.rho(r["dataset"].lower()) for r in src.rows(REVIEW)
                                  if r["block"] == "C" and r["stat"] == "rho_cond" and r["dataset"] != "all_11"))
    add("cond.fut.with", REVIEW, "rho_cond of FUT", lambda: rev("C", "FUT", "rho_cond"))
    add("cond.aet.with", REVIEW, "rho_cond of AET (sample A, eddy current)", lambda: rev("C", "AET", "rho_cond"))
    add("cond.brt.with", REVIEW, "rho_cond of BRT", lambda: rev("C", "BRT", "rho_cond"))
    add("cond.fut.without", REVIEW, "rho_bb0 of FUT (beta-binomial model without size)", lambda: rev("C", "FUT", "rho_bb0"))
    add("cond.range.min", REVIEW, "min rho_cond without BRT", lambda: min(c_rows("rho_cond", ("BRT",))))
    add("cond.range.max", REVIEW, "max rho_cond without BRT", lambda: max(c_rows("rho_cond", ("BRT",))))

    def tertile_within() -> dict[str, float]:
        return {r["dataset"]: float(r["est"]) for r in src.rows(NDE)
                if r["analysis"] == "tertile_catalogued_within" and r["stat"] == "rho_within"}

    add("cond.tertile.npools", NDE, "pools with tertile_catalogued_within rho_within", lambda: float(len(tertile_within())))
    add("cond.tertile.median", NDE, "median of tertile_catalogued_within rho_within over those pools",
        lambda: statistics.median(tertile_within().values()))
    add("cond.tertile.brt", NDE, "tertile_catalogued_within rho_within of BRT", lambda: tertile_within()["BRT"])
    add("ex.cond.rho.min", REVIEW, "min rho_cond over the 11 pools", lambda: min(c_rows("rho_cond")))
    add("ex.cond.rho.max", REVIEW, "max rho_cond over the 11 pools", lambda: max(c_rows("rho_cond")))

    def ratio_i(label: str, p: str = "p=0.001") -> float:
        return rev("I", p, f"ratio_to_indep|{label}")

    def ratio_formula(rho: float, p: float = 1e-3) -> float:
        return (1.0 - rho) + rho / p

    add("ex.pthousandth.cond.min", REVIEW, "I block, p = 0.001, coefficient held at 0.02 (an input of the worked example)",
        lambda: ratio_i("measured_rho0.02"),
        note="The inputs of the example are the four illustrative values 0.02, 0.07, 0.12, 0.25 (the text states that they cover the measured range after conditioning), not the measured minimum 0.0155.")
    add("ex.pthousandth.cond.max", REVIEW, "I block, p = 0.001, measured_rho0.25",
        lambda: ratio_i("measured_rho0.25"),
        note="rho of block I is fixed at 0.25; with the measured 0.2498 it is 250.6, also 251 after rounding.")
    add("ex.pthousandth.low", REVIEW, "I block, p = 0.001, THERP_low", lambda: ratio_i("THERP_low"))
    add("ex.pthousandth.mod", REVIEW, "I block, p = 0.001, THERP_moderate", lambda: ratio_i("THERP_moderate"))
    add("ex.shared.eftwo", REVIEW, "I block, p = 0.001, shared_lognormal_EF2", lambda: ratio_i("shared_lognormal_EF2"))
    add("ex.shared.eften", REVIEW, "I block, p = 0.001, shared_lognormal_EF10", lambda: ratio_i("shared_lognormal_EF10"))

    # ---- error factors --------------------------------------------------------------
    for which in ("min", "max"):
        add(f"ef.forensic.{which}", REVIEW, f"{which} of H EF_lognormal, five forensic cells",
            lambda w=which: minmax((rev("H", _review_name(c), "EF_lognormal") for c in FORENSIC), w))
        add(f"logitsd.forensic.{which}", REVIEW, f"{which} of H logitnormal_sigma, five forensic cells",
            lambda w=which: minmax((rev("H", _review_name(c), "logitnormal_sigma") for c in FORENSIC), w))
        add(f"ef.ndemiss.{which}", REVIEW, f"{which} of H EF_lognormal, 13 inspection miss pools",
            lambda w=which: minmax((rev("H", c.upper(), "EF_lognormal") for c in NDE_MISS), w))

    def a2(level: str, p: str) -> float:
        return src.pick("spike/psa_example.csv", "value", {"table": "A2", "row": level, "col": f"{p}|EF"})

    add("ef.level.low.pten", "spike/psa_example.csv", "table A2, low, p=0.1|EF", lambda: a2("low", "p=0.1"))
    add("ef.level.mod.pten", "spike/psa_example.csv", "table A2, moderate, p=0.1|EF", lambda: a2("moderate", "p=0.1"))
    add("ef.level.low.pthousandth", "spike/psa_example.csv", "table A2, low, p=0.001|EF",
        lambda: a2("low", "p=0.001"))
    add("ef.level.mod.pthousandth", "spike/psa_example.csv", "table A2, moderate, p=0.001|EF",
        lambda: a2("moderate", "p=0.001"))

    # ---- out of sample ----------------------------------------------------------------
    oos = (("oos.pred", "pred_c2_from_rho2011", "est"), ("oos.pred.lo", "pred_c2_from_rho2011", "lo"),
           ("oos.pred.hi", "pred_c2_from_rho2011", "hi"), ("oos.obs", "obs_c2", "est"),
           ("oos.obs.lo", "obs_c2", "lo"), ("oos.obs.hi", "obs_c2", "hi"), ("oos.zd", "pred_c2_zero", "est"),
           ("oos.ld", "pred_c2_low", "est"), ("oos.md", "pred_c2_moderate", "est"), ("oos.hd", "pred_c2_high", "est"))
    for key, stat, col in oos:
        add(key, REVIEW, f"A block latent2025/FE {stat} ({col})",
            lambda s=stat, c=col: rev("A", "latent2025/FE", s, c), percent=True)

    # ---- same examiner vs another ------------------------------------------------------
    def sc(name: str, col: str = "est") -> float:
        return src.pick("spike/selfcheck_r1.csv", col, {"name": name, "scope": "FalseNeg"})

    selfmap = (("self.same.ctwo", "A_self_169set", "est", True), ("self.same.ctwo.lo", "A_self_169set", "lo", True),
               ("self.same.ctwo.hi", "A_self_169set", "hi", True), ("self.other.ctwo", "A_other169", "est", True),
               ("self.other.ctwo.lo", "A_other169", "lo", True), ("self.other.ctwo.hi", "A_other169", "hi", True),
               ("self.same.rho", "rho_self_p169", "est", False), ("self.other.rho", "rho_other169_p169", "est", False),
               ("self.diff", "A_diff_self_minus_other169", "est", True),
               ("self.diff.lo", "A_diff_self_minus_other169", "lo", True),
               ("self.diff.hi", "A_diff_self_minus_other169", "hi", True),
               ("self.otherretest.ctwo", "A_other72", "est", True),
               ("self.diffretest.lo", "A_diff_self_minus_other72", "lo", True),
               ("self.diffretest.hi", "A_diff_self_minus_other72", "hi", True))
    for key, name, col, pct in selfmap:
        add(key, "spike/selfcheck_r1.csv", f"{name}, FalseNeg, {col}", lambda n=name, c=col: sc(n, c), percent=pct)

    # ---- published pairs ---------------------------------------------------------------
    pub = "spike/published_r1.csv"

    def pubv(src_name: str, mode: str, pairing: str, col: str, domain: str | None = None) -> list[float]:
        return [float(r[col]) for r in src.rows(pub) if r["source"] == src_name and r["error_mode"].startswith(mode)
                and r["pairing"] == pairing and (domain is None or r["domain"] == domain)]

    add("pub.erland.rho", pub, "Erland 1989 rho", lambda: pubv("Erland 1989", "missed", "different", "rho")[0])
    add("pub.erland.rho.lo", pub, "rho_lo", lambda: pubv("Erland 1989", "missed", "different", "rho_lo")[0])
    add("pub.erland.rho.hi", pub, "rho_hi", lambda: pubv("Erland 1989", "missed", "different", "rho_hi")[0])
    add("pub.erland.npairs", pub, "n_pairs", lambda: pubv("Erland 1989", "missed", "different", "n_pairs")[0])
    for which in ("min", "max"):
        add(f"pub.monson.same.{which}", pub, f"{which} rho, Monson false elimination, same examiner",
            lambda w=which: minmax(pubv("Monson 2023", "false elimination", "same", "rho"), w))
        add(f"pub.monson.other.{which}", pub, f"{which} rho, Monson false elimination, different examiner",
            lambda w=which: minmax(pubv("Monson 2023", "false elimination", "different", "rho"), w))

    def monson_fi(domain: str) -> float:
        rows = [r for r in src.rows("data/published/published_pairs.csv") if r["source"] == "Monson 2023"
                and r["pairing"] == "different" and r["error_mode"].startswith("false identification")
                and r["domain"] == domain]
        if len(rows) != 1 or int(rows[0]["both_err"]) != 0:
            raise LookupError(f"Monson FI {domain}: unexpected rows")
        return float(int(rows[0]["first_err"]) + int(rows[0]["second_err"]))

    add("pub.monson.fi.bullets", "data/published/published_pairs.csv", "Table 4: first_err + second_err, bullets, FI",
        lambda: monson_fi("firearms bullets"))
    add("pub.monson.fi.cases", "data/published/published_pairs.csv", "Table 4: first_err + second_err, cartridge cases, FI",
        lambda: monson_fi("firearms cartridge cases"))
    add("pub.monson.fi.ub.bullets", "data/published/published_pairs.csv",
        "1 - 0.05^(1/n), n = false identifications re-examined by a different examiner, bullets (none repeated)",
        lambda: zero_ub(monson_fi("firearms bullets")), percent=True)
    add("pub.monson.fi.ub.cases", "data/published/published_pairs.csv",
        "1 - 0.05^(1/n), n = false identifications re-examined by a different examiner, cartridge cases (none repeated)",
        lambda: zero_ub(monson_fi("firearms cartridge cases")), percent=True)

    _register_checks(src, pools, add, rev)


def _register_checks(src: Sources, pools: Pools, add: Callable[..., None],
                     rev: Callable[..., float]) -> None:
    """Register checks against published figures, side results and literal design numbers.

    Args:
        src: Sources.
        pools: Pool getters.
        add: The registry's ``add`` function.
        rev: Getter for review_updates.csv.
    """
    oos_log = "spike/oos2025.log"

    def oos_int(name: str, section: str = "FE_pres") -> float:
        return float(src.regex(oos_log, rf"^{section} {name} = (\d+)"))

    add("check.ulery.both", RESULTS, "E2 of fbi FE PRES", lambda: pools.results("latenta", "E2"), percent=True)
    add("check.latent.repro.num", oos_log, "FE_pres repeated_ordered_pairs", lambda: oos_int("repeated_ordered_pairs"))
    add("check.latent.repro.den", oos_log, "FE_pres ordered_pairs_after_error",
        lambda: oos_int("ordered_pairs_after_error"))
    add("check.latent.repro", oos_log, "repeated / ordered pairs",
        lambda: oos_int("repeated_ordered_pairs") / oos_int("ordered_pairs_after_error"), percent=True)
    add("check.footwear.repro", RESULTS, "pool_same of footwear FE_strict PRES (pair-pooled c2)",
        lambda: pools.results("footwear", "pool_same"), percent=True)
    add("check.blood.definitive.repro", RESULTS, "pool_same of blood FalsePrompt_D PRES",
        lambda: pools.results("bloodfa", "pool_same"), percent=True)
    add("check.blood.excluded.repro", RESULTS, "pool_same of blood TruePrompt_E PRES",
        lambda: pools.results("bloodmiss", "pool_same"), percent=True)

    # ---- rare erroneous identifications ---------------------------------------------
    def fi_cell(ds: str, mode: str, col: str) -> float:
        return src.pick(TWOWAY, col, {"dataset": ds, "mode": mode, "denom": "PRES"})

    def latentb_fi_pairs() -> float:
        if oos_int("repeated_ordered_pairs", "FI_pres") != 0:
            raise LookupError("errors repeated on some pair: distinct pairs not derivable from the log")
        return oos_int("errors", "FI_pres")

    add("rare.latentb.nerr", TWOWAY, "n_err of latent2025 FI PRES", lambda: fi_cell("latent2025", "FI", "n_err"))
    add("rare.latentb.npairs", oos_log, "FI_pres errors, valid because repeated_ordered_pairs = 0 (every pair has at most one error)",
        latentb_fi_pairs)
    add("rare.latentb.nrepeatopp", oos_log, "FI_pres ordered_pairs_after_error",
        lambda: oos_int("ordered_pairs_after_error", "FI_pres"))
    add("rare.latentb.ctwo.ub", oos_log, "1 - 0.05^(1/n), n = FI_pres ordered_pairs_after_error (no repeat seen)",
        lambda: zero_ub(oos_int("ordered_pairs_after_error", "FI_pres")), percent=True)
    add("rare.latentb.nsameexaminer", "spike/twoway.log", "latent2025/FI_dropTop1: 'dropped 1 examiner with N errors'",
        lambda: float(src.regex("spike/twoway.log",
                                r"latent2025/FI_dropTop1/PRES:.*dropped 1 examiner with (\d+) errors")))
    add("rare.footwearwide.nerr", TWOWAY, "n_err of footwear FI_wide PRES", lambda: fi_cell("footwear", "FI_wide", "n_err"))
    add("rare.footwearwide.rho", TWOWAY, "rho of footwear FI_wide PRES", lambda: fi_cell("footwear", "FI_wide", "rho"))

    # ---- difficulty mixes ------------------------------------------------------------
    mix = "spike/mix_r1.csv"

    def mix_aet(g: str) -> float:
        hits = [r for r in src.rows(mix) if r["part"] == "B" and r["dataset"] == "AET"
                and r["mix"] == f"lognormal median 1x (0.210 in), g={g}"]
        if len(hits) != 1:
            raise LookupError(f"mix AET g={g}: {len(hits)} rows")
        return float(hits[0]["rho"])

    add("mix.aet.gone", mix, "part B, AET, lognormal median 1x, g=1", lambda: mix_aet("1"))
    add("mix.aet.gtwo", mix, "part B, AET, lognormal median 1x, g=2", lambda: mix_aet("2"))
    add("mix.aet.gthree", mix, "part B, AET, lognormal median 1x, g=3", lambda: mix_aet("3"))
    for which in ("min", "max"):
        add(f"mix.latenta.quality.{which}", mix, f"{which} rho over part A rows with stratification quality",
            lambda w=which: minmax((float(r["rho"]) for r in src.rows(mix)
                                    if r["part"] == "A" and r["stratification"] == "quality"), w))

    # ---- response structure ---------------------------------------------------------
    def missing_change() -> float:
        cells = {f"{d}/{m}": (d, f"{m}/PRES") for d, m in FORENSIC.values()}
        rows = [r for r in src.rows("spike/missing_r1.csv") if r["block"] == "recompute" and r["stat"] == "rho"]
        diffs = []
        for d, cell in cells.values():
            base = [float(r["est"]) for r in rows if r["dataset"] == d and r["cell"] == cell and r["subset"] == "all"]
            for subset in ("persons_complete", "items_full"):
                for r in rows:
                    if r["dataset"] == d and r["cell"] == cell and r["subset"] == subset and math.isfinite(float(r["est"])):
                        diffs.append(abs(float(r["est"]) - base[0]))
        return max(diffs)

    add("missing.maxchange", "spike/missing_r1.csv", "max |rho(subset) - rho(all)|, five forensic PRES cells, subsets persons_complete and items_full",
        missing_change, note="The COMP definition of latent fingerprints 2011 (0.174 to 0.137) is not among the five pools and is not counted.")

    def n_incomplete(ds: str) -> float:
        pat = re.compile(rf"^{ds}\s+(\d+)\s+\d+\s+\d+\s+\|.*?>=\s*[\d.]+:\s*(\d+) pers", re.MULTILINE)
        m = pat.search(src.text("spike/missing.log"))
        if m is None:
            raise LookupError(f"spike/missing.log: table 1 row for {ds} not found")
        return float(int(m.group(1)) - int(m.group(2)))

    def answers_range(ds: str, which: str) -> float:
        pat = re.compile(rf"^{ds}\s+\d+\s+\d+\s+\d+\s+\|\s+(\d+)\s+[\d.]+\s+(\d+)\s+\|", re.MULTILINE)
        m = pat.search(src.text("spike/missing.log"))
        if m is None:
            raise LookupError(f"spike/missing.log: table 1 row for {ds} not found")
        return float(m.group(1) if which == "min" else m.group(2))

    add("missing.latenta.minanswers", "spike/missing.log", "table 1: fewest answers per person, fbi",
        lambda: answers_range("fbi", "min"))
    add("missing.latenta.maxanswers", "spike/missing.log", "table 1: most answers per person, fbi",
        lambda: answers_range("fbi", "max"))

    for code, ds in (("latentb", "latent2025"), ("footwear", "footwear"), ("blood", "blood")):
        add(f"missing.{code}.nincomplete", "spike/missing.log",
            f"table 1: persons minus persons kept at >= 90% of the median number of answers, {ds}",
            lambda d=ds: n_incomplete(d))

    def comp(code: str) -> float:
        ds, mode = FORENSIC[code]
        return src.pick(TWOWAY, "rho", {"dataset": ds, "mode": mode, "denom": "COMP"})

    add("denom.latenta.comp.rho", TWOWAY, "rho of fbi FE COMP", lambda: comp("latenta"))
    add("denom.latentb.comp.rho", TWOWAY, "rho of latent2025 FE COMP", lambda: comp("latentb"))

    def nv_share(col: str) -> float:
        return src.pick("spike/policy_dist_r1.csv", col, {"dataset": "fbi", "mode": "FE", "denom": "PRES",
                                                           "category": "NV", "quantity": "P(answer=g) unconditional"})

    add("denom.latenta.novalue.share", "spike/policy_dist_r1.csv", "share of 'no value' answers on mated pairs",
        get=lambda: nv_share("item_weighted"), percent=True,
        note="Items weighted equally (as everywhere in the text); wording 'about 30% of the responses to the average mated pair'. Pooled over responses it is 29.3%.")

    groups = (("latentb", "latent2025/FE"), ("footwear", "footwear/FE_strict"),
              ("bloodfa", "blood/FalsePrompt_D"), ("bloodmiss", "blood/TruePrompt_E"))
    for code, ds in groups:
        for grp in ("complete", "incomplete"):
            add(f"{grp}.{code}.rho", REVIEW, f"F block {ds} {grp}|rho", lambda d=ds, g=grp: rev("F", d, f"{g}|rho"))

    # ---- bases: same base vs different bases (nde_pairs.csv A, flaws weighted equally) --------
    def base_diff() -> dict[str, dict[str, float]]:
        out = {r["dataset"]: {"est": float(r["est"]), "lo": float(r["lo"]), "hi": float(r["hi"])}
               for r in src.rows(NDEPAIRS) if r["analysis"] == "base_pairs" and r["stat"] == "diff"}
        if not out:
            raise LookupError(f"{NDEPAIRS}: no base_pairs diff rows")
        return out

    def base_pairs_s() -> dict[str, float]:
        return {r["dataset"]: float(r["est"]) for r in src.rows(NDEPAIRS)
                if r["analysis"] == "base_counts" and r["stat"] == "pairs_s"}

    def base_large() -> list[float]:
        ps = base_pairs_s()
        return [d["est"] for ds, d in base_diff().items() if ps[ds] >= BASE_LARGE_PAIRS]

    bh = f"{NDEPAIRS} base_pairs diff = rho_s - rho_d (two-way 95% interval)"
    add("base.npools", NDEPAIRS, f"{bh}: pools", lambda: float(len(base_diff())))
    add("base.diff.npositive", NDEPAIRS, f"{bh}: pools with diff > 0",
        lambda: float(sum(d["est"] > 0 for d in base_diff().values())))
    add("base.diff.nexclzero", NDEPAIRS, f"{bh}: pools whose interval excludes zero",
        lambda: float(sum(d["lo"] > 0 or d["hi"] < 0 for d in base_diff().values())))
    add("base.diff.median", NDEPAIRS, f"{bh}: median over the pools",
        lambda: statistics.median(d["est"] for d in base_diff().values()))
    add("base.large.npools", NDEPAIRS, f"pools with base_counts pairs_s >= {BASE_LARGE_PAIRS} same-base ordered pairs",
        lambda: float(len(base_large())))
    for which in ("min", "max"):
        add(f"base.large.diff.{which}", NDEPAIRS, f"{bh}: {which} over the pools with pairs_s >= {BASE_LARGE_PAIRS}",
            lambda w=which: minmax(base_large(), w))

    # ---- pooled weighting ----------------------------------------------------------
    def d_rows(names: Iterable[str]) -> list[float]:
        names = set(names)
        return [float(r["est"]) for r in src.rows(REVIEW) if r["block"] == "D" and r["stat"] == "diff_rho"
                and r["dataset"] in names]

    def fc_pooled_diffs() -> list[float]:
        out = []
        for name in FALSE_CALL.values():
            a = src.pick(NDE, "est", {"analysis": "false_call", "dataset": name, "stat": "rho"})
            b = src.pick(NDE, "est", {"analysis": "false_call_pooled", "dataset": name, "stat": "rho_pair"})
            out.append(b - a)
        return out

    forensic_names = [_review_name(c) for c in FORENSIC]
    nde_names = [c.upper() for c in NDE_MISS]
    add("pooled.diff.max", REVIEW, "max |diff_rho| of D block over all 18 rows (forensic and inspection misses)",
        lambda: max(abs(v) for v in d_rows(forensic_names + nde_names)))
    add("pooled.forensic.diff.min", REVIEW, "min diff_rho, five forensic rows", lambda: min(d_rows(forensic_names)))
    add("pooled.forensic.diff.max", REVIEW, "max diff_rho, five forensic rows", lambda: max(d_rows(forensic_names)))
    add("pooled.nde.diff.max", "review_updates D; nde_r1 false_call vs false_call_pooled",
        "max |pooled - item-weighted| over inspection misses (BRT left out) and the 8 uncorrected false-call pools",
        lambda: max(abs(v) for v in d_rows(n for n in nde_names if n != "BRT") + fc_pooled_diffs()),
        note="Over the 12 inspection miss pools it is 0.0138 (BEO, rounded 0.01); with the false-call pools 0.0182 (EEA false calls), rounded 0.02.")
    add("pooled.brt.rho", REVIEW, "D block BRT rho_pool", lambda: rev("D", "BRT", "rho_pool"))

    # ---- cross-method (nde_pairs.csv B, pairs of one inspector with himself dropped) ----------
    def phi(pair: str) -> float:
        return src.pick(NDEPAIRS, "est", {"analysis": "cross_excl", "dataset": pair, "stat": "phi"})

    xh = "cross_excl (same tech_id dropped), flaw bootstrap"
    add("cross.a", NDEPAIRS, f"phi AETxAUT, {xh}", lambda: phi("AETxAUT"))
    add("cross.c", NDEPAIRS, f"phi CUTxCPT, {xh}", lambda: phi("CUTxCPT"))
    add("cross.b.min", NDEPAIRS, f"min phi of BETxBRT, BEOxBRT, {xh}", lambda: min(phi("BETxBRT"), phi("BEOxBRT")))
    add("cross.b.max", NDEPAIRS, f"max phi of BETxBRT, BEOxBRT, {xh}", lambda: max(phi("BETxBRT"), phi("BEOxBRT")))
    add("cross.f", NDEPAIRS, f"phi FEAxFUT, {xh}", lambda: phi("FEAxFUT"))

    def cross_r(pair: str) -> float:
        """r12 of a pair, only where Table S8 prints it: the two-way intervals of both within-method
        coefficients on the common flaws exclude zero (make_tables.py uses the same rule)."""
        for s in ("rho1", "rho2"):
            lo = float(src.pick(NDEPAIRS, "lo", {"analysis": "cross_excl_twoway", "dataset": pair, "stat": s}))
            if lo <= 0:
                raise ValueError(f"r12 of {pair} is not printed in Table S8: the two-way interval of {s} "
                                 f"includes zero (lower end {lo:.4f})")
        return src.pick(NDEPAIRS, "est", {"analysis": "cross_excl", "dataset": pair, "stat": "r"})

    add("cross.a.r", NDEPAIRS, f"r AETxAUT (phi over the geometric mean of the two rho), {xh}", lambda: cross_r("AETxAUT"))
    add("cross.b.r.et", NDEPAIRS, f"r BETxBRT, {xh}", lambda: cross_r("BETxBRT"))
    # a different inspector using eddy current misses a crack that a radiographic inspector missed (Section 5);
    # compared in the text with pool.brt.ctwo (a second radiographic inspector)
    add("cross.b.rtet.cond", NDEPAIRS, f"P(eddy current misses | radiography missed) = P1|2 of BETxBRT, {xh}, "
        "printed as a percentage",
        lambda: src.pick(NDEPAIRS, "est", {"analysis": "cross_excl", "dataset": "BETxBRT", "stat": "P1|2"}),
        percent=True)
    add("cross.b.rteo.cond", NDEPAIRS, f"P(the other eddy current scan misses | radiography missed) = P1|2 of BEOxBRT, "
        f"{xh}, printed as a percentage",
        lambda: src.pick(NDEPAIRS, "est", {"analysis": "cross_excl", "dataset": "BEOxBRT", "stat": "P1|2"}),
        percent=True)

    def cross_stat(analysis: str, stat: str) -> dict[str, float]:
        out = {r["dataset"]: float(r["est"]) for r in src.rows(NDEPAIRS)
               if r["analysis"] == analysis and r["stat"] == stat}
        if not out:
            raise LookupError(f"{NDEPAIRS}: no {analysis} {stat} rows")
        return out

    add("cross.ncombos", NDEPAIRS, "sample-and-method combinations with a cross_excl phi",
        lambda: float(len(cross_stat("cross_excl", "phi"))))
    add("cross.shared.ncombos", NDEPAIRS, "combinations with cross_overlap n_shared_ids > 0 (counts only)",
        lambda: float(sum(v > 0 for v in cross_stat("cross_overlap", "n_shared_ids").values())))
    add("cross.same.maxdiff", NDEPAIRS, "max |cross_diff phi| = |phi(excl) - phi(all)| over the combinations",
        lambda: max(abs(v) for v in cross_stat("cross_diff", "phi").values()))

    # ---- five low-error miss pools pooled (level_pooled.csv, set miss_lowp5) --------------------
    def lp(stat: str, col: str = "est", level: str = "-") -> float:
        return src.pick(LEVEL_POOLED, col, {"set": "miss_lowp5", "level": level, "stat": stat})

    add("pooled.lowp.npools", LEVEL_POOLED, "per-pool rows (level '-', stat rho, set not miss_lowp5*)",
        lambda: float(sum(1 for r in src.rows(LEVEL_POOLED) if r["level"] == "-" and r["stat"] == "rho"
                          and not r["set"].startswith("miss_lowp5"))))
    for key, stat in (("mean", "mean_rho"), ("ivw", "ivw_rho")):
        add(f"pooled.lowp.{key}", LEVEL_POOLED, f"miss_lowp5 / {stat} est", lambda s=stat: lp(s))
        for side in ("lo", "hi"):
            add(f"pooled.lowp.{key}.{side}", LEVEL_POOLED, f"miss_lowp5 / {stat} {side}",
                lambda s=stat, c=side: lp(s, c))
    add("pooled.lowp.re", LEVEL_POOLED, "miss_lowp5 / re_rho_normal est (DerSimonian-Laird)", lambda: lp("re_rho_normal"))
    for side in ("lo", "hi"):
        add(f"pooled.lowp.re.t.{side}", LEVEL_POOLED, f"miss_lowp5 / re_rho_t4 {side} (t with 4 df)",
            lambda c=side: lp("re_rho_t4", c))
    add("pooled.lowp.tau", LEVEL_POOLED, "miss_lowp5 / re_tau est", lambda: lp("re_tau"))

    def five_rho() -> list[float]:
        vals = [float(r["est"]) for r in src.rows(LEVEL_POOLED)
                if r["level"] == "-" and r["stat"] == "rho" and not r["set"].startswith("miss_lowp5")]
        if len(vals) != 5:
            raise LookupError(f"{LEVEL_POOLED}: {len(vals)} per-pool rho rows, expected 5")
        return vals

    T975_DF4 = 2.7764451052  # 97.5th percentile of Student's t with 4 degrees of freedom

    def five_t(side: str) -> float:
        v = five_rho()
        half = T975_DF4 * statistics.stdev(v) / math.sqrt(len(v))
        return statistics.fmean(v) - half if side == "lo" else statistics.fmean(v) + half

    add("pooled.lowp.sd", LEVEL_POOLED, "sample standard deviation (n - 1) of the five per-pool rho",
        lambda: statistics.stdev(five_rho()))
    for side in ("lo", "hi"):
        add(f"pooled.lowp.t.{side}", LEVEL_POOLED,
            f"{side} end of mean +- t(0.975, 4) sd / sqrt(5) over the five per-pool rho (pools taken as a sample of tasks)",
            lambda c=side: five_t(c),
            note="The interval 'tasks treated as a sample' in the text is this simple t interval (a reader can "
                 "recompute it from the five numbers of Table 3); the DerSimonian-Laird random-effects interval "
                 "(pooled.lowp.re.t.*) is the same after rounding and is kept as a check.")
    for lv in ("zero", "low", "mod", "high"):
        add(f"pooled.lowp.gm.{lv}", LEVEL_POOLED, f"miss_lowp5 / {lv} / gm_ratio est (geometric mean of c2_L / c2)",
            lambda v=lv: lp("gm_ratio", "est", v))
        for side in ("lo", "hi"):
            add(f"pooled.lowp.gm.{lv}.{side}", LEVEL_POOLED, f"miss_lowp5 / {lv} / gm_ratio {side}",
                lambda v=lv, c=side: lp("gm_ratio", c, v))
    for lv in ("zero", "low", "mod"):
        add(f"pooled.lowp.gm.{lv}.pct", LEVEL_POOLED, f"miss_lowp5 / {lv} / gm_ratio est, printed as a percentage",
            lambda v=lv: lp("gm_ratio", "est", v), percent=True)
    # the same result stated as an understatement factor,
    # 1 / geometric mean of c2_zero / c2 (= geometric mean of c2 / c2_zero)
    add("pooled.lowp.gm.zero.factor", LEVEL_POOLED,
        "miss_lowp5 / zero / 1 / gm_ratio est: factor by which zero dependence understates c2 (geometric mean)",
        lambda: 1.0 / lp("gm_ratio", "est", "zero"))
    add("pooled.lowp.loo.minlo", LEVEL_POOLED, "min lower end of mean_rho over the leave-one-out sets miss_lowp5_minus_*",
        lambda: min(float(r["lo"]) for r in src.rows(LEVEL_POOLED)
                    if r["set"].startswith("miss_lowp5_minus_") and r["stat"] == "mean_rho"))
    # prediction interval for a new task, and the
    # threshold sensitivity (miss pools with p < 0.3 instead of p < 0.2, set miss_lowp30 of level_pooled.csv)
    for side in ("lo", "hi"):
        add(f"pooled.lowp.pi.{side}", LEVEL_POOLED,
            f"miss_lowp5 / pred_t {side}: mean +- t(0.975, 4) sd sqrt(1 + 1/5) over the five per-pool rho (a new task)",
            lambda c=side: lp("pred_t", c))

    def thr(stat: str, col: str = "est", level: str = "-") -> float:
        return src.pick(LEVEL_POOLED, col, {"set": "miss_lowp30", "level": level, "stat": stat})

    add("sens.threshold.npools", LEVEL_POOLED, "miss_lowp30 / npools: miss pools with p < 0.3 (codes in the note)",
        lambda: thr("npools"))
    add("sens.threshold.mean", LEVEL_POOLED, "miss_lowp30 / t_rho est: mean rho of the miss pools with p < 0.3",
        lambda: thr("t_rho"))
    for side in ("lo", "hi"):
        add(f"sens.threshold.{side}", LEVEL_POOLED,
            f"miss_lowp30 / t_rho {side}: mean +- t(0.975, k-1) sd / sqrt(k) (pools taken as a sample of tasks)",
            lambda c=side: thr("t_rho", c))
    for lv in ("zero", "low", "mod"):
        add(f"sens.threshold.{lv}.ratio", LEVEL_POOLED,
            f"miss_lowp30 / {lv} / gm_ratio est (geometric mean over the pools with p < 0.3; point only)",
            lambda v=lv: thr("gm_ratio", "est", v))

    def policy_b(which: str) -> float:
        cells = set(FORENSIC.values())
        return minmax((float(r["rho_B"]) for r in src.rows("spike/policy_r1.csv")
                       if r["denom"] == "PRES" and (r["dataset"], r["mode"]) in cells), which)

    add("policy.b.min", "spike/policy_r1.csv", "min rho_B, five forensic PRES cells (both C scopes)",
        lambda: policy_b("min"), note="0.215 in the source file, 0.22 in the text.")
    add("policy.b.max", "spike/policy_r1.csv", "max rho_B, same cells", lambda: policy_b("max"))

    PTW = "spike/policy_twoway.csv"
    PDIFF = "spike/policy_diff.csv"

    def policy_rows(rel: str) -> list[dict[str, str]]:
        """The five forensic pools under the two rules: PRES rows, footwear FE_strict with the narrow correct set."""
        cells = set(FORENSIC.values())
        return [r for r in src.rows(rel) if r["denom"] == "PRES" and (r["dataset"], r["mode"]) in cells
                and r["correct_set"] == "C_narrow"]

    for which in ("min", "max"):
        add(f"policy.a.{which}", PTW, f"{which} rhoA, five forensic PRES cells",
            lambda w=which: minmax((float(r["rhoA"]) for r in policy_rows(PTW)), w))
        add(f"policy.pb.{which}", PTW, f"{which} pB, five forensic PRES cells", percent=True,
            get=lambda w=which: minmax((float(r["pB"]) for r in policy_rows(PTW)), w))
        add(f"policy.diff.{which}", PDIFF, f"{which} of rhoB - rhoA, five forensic PRES cells",
            lambda w=which: minmax((float(r["drho"]) for r in policy_rows(PDIFF)), w))
    add("policy.npools", PTW, "forensic PRES cells with the narrow correct set", lambda: float(len(policy_rows(PTW))))
    add("policy.diff.nexclzero", PDIFF, "cells whose two-way interval of rhoB - rhoA excludes zero",
        lambda: float(sum(1 for r in policy_rows(PDIFF)
                          if float(r["drho_twoway_lo"]) > 0 or float(r["drho_twoway_hi"]) < 0)))

    def diff_latenta(col: str) -> float:
        rows = [r for r in policy_rows(PDIFF) if r["dataset"] == "fbi"]
        if len(rows) != 1:
            raise LookupError("policy_diff.csv: expected one fbi FE PRES row")
        return float(rows[0][col])

    add("policy.diff.latenta.lo", PDIFF, "two-way lower end of rhoB - rhoA, fbi FE", lambda: diff_latenta("drho_twoway_lo"))
    add("policy.diff.latenta.hi", PDIFF, "two-way upper end of rhoB - rhoA, fbi FE", lambda: diff_latenta("drho_twoway_hi"))

    # ---- concentration of false calls ---------------------------------------------
    def top10(stat: str, which: str) -> float:
        return minmax((float(r["est"]) for r in src.rows(NDECOLS)
                       if r["analysis"] == "C2_offlist_exposure" and r["stat"] == stat), which)

    add("nde.fc.topdecile.nsets", NDECOLS, "data sets in C2_offlist_exposure",
        lambda: float(len({r["dataset"] for r in src.rows(NDECOLS) if r["analysis"] == "C2_offlist_exposure"})))
    tn = "Sorted by number of false calls (top10_share_by_F); wording 'the tenth of inspectors with the most false calls'."
    for which in ("min", "max"):
        add(f"nde.fc.topdecile.{which}", NDECOLS, f"{which} top-10% share of false calls",
            get=lambda w=which: top10("top10_share_by_F", w), percent=True, note=tn)
        add(f"nde.fc.topdecile.equal.{which}", NDECOLS, f"{which} top-10% share under equal Poisson rates",
            get=lambda w=which: top10("top10_share_by_F_poisson", w), percent=True, note=tn)

    _register_round27(src, add)
    _register_sacada(src, pools, add)
    _register_handwriting(src, add)
    _register_literals(src, pools, add)


def _register_sacada(src: Sources, pools: Pools, add: Callable[..., None]) -> None:
    """Keys of the public SACADA release (r1_sacada.py): context-level lower bounds."""
    SAC = "spike/sacada_r1.csv"

    def sv(set_: str, stat: str, col: str = "est", weights: str = "trial") -> float:
        return src.pick(SAC, col, {"set": set_, "weights": weights, "stat": stat})

    def sn(set_: str, stat: str) -> float:
        return src.pick(SAC, "est", {"set": set_, "weights": "-", "stat": stat})

    add("sacada.all.nrows", SAC, "all five functions: context rows", lambda: sn("all", "n_rows"))
    add("sacada.all.N", SAC, "all five functions: crew performances (Opportunity#)", lambda: sn("all", "N"))
    add("sacada.all.K", SAC, "all five functions: unsatisfactory ratings (UNSAT#)", lambda: sn("all", "K"))
    add("sacada.all.p", SAC, "all five functions: trial-weighted p, as a percentage", get=lambda: sv("all", "p"),
        percent=True)
    add("sacada.all.ctwo", SAC, "all five functions: lower bound on c2, as a percentage", get=lambda: sv("all", "c2"),
        percent=True)
    for side, col in (("", "est"), (".lo", "lo"), (".hi", "hi")):
        add(f"sacada.all.rho{side}", SAC, f"all five functions: lower bound on rho, {col} (resampling contexts)",
            lambda c=col: sv("all", "rho", c))
    add("sacada.all.zero.under", SAC, "all five functions: c2 / p, the factor by which zero dependence understates c2 "
        "at least", lambda: sv("all", "c2") / sv("all", "p"))
    add("sacada.all.rows.n12to16", SAC, "context rows with 12 to 16 performances", lambda: sn("all", "rows_n12to16"))
    # contexts with 12-16 performances (one element each), r1_sacada_single.py; not affected by pairs of one crew on
    # two elements, so their coefficient is the element-level one (Supplementary Section S8)
    SAC1 = "spike/sacada_single.csv"
    for stat in ("n_rows", "N", "K"):
        add(f"sacada.single.{stat.replace('_', '')}", SAC1, f"contexts with 12-16 performances: {stat}",
            lambda s=stat: src.pick(SAC1, "est", {"set": "single", "weights": "-", "stat": s}))
    add("sacada.single.p", SAC1, "contexts with 12-16 performances: trial-weighted p, as a percentage",
        lambda: src.pick(SAC1, "est", {"set": "single", "weights": "trial", "stat": "p"}), percent=True)
    for side, col in (("", "est"), (".lo", "lo"), (".hi", "hi")):
        add(f"sacada.single.rho{side}", SAC1, f"contexts with 12-16 performances: rho, {col} (resampling contexts)",
            lambda c=col: src.pick(SAC1, c, {"set": "single", "weights": "trial", "stat": "rho"}))
    for fn in ("deciding", "diagnosing", "alarms", "indications", "actions"):
        add(f"sacada.{fn}.rho", SAC, f"{fn}: lower bound on rho", lambda f=fn: sv(f, "rho"))
    kappas = [pools._tw(code, "c2") / pools.p(code) for code in FORENSIC_MISS]
    for which, kap in (("min", min(kappas)), ("max", max(kappas))):
        add(f"sacada.cdisp.rho.{which}", f"{SAC}; twoway_r1 (forensic miss pools)",
            f"(kappa_{which} - 1) p / (1 - p) at the release p, kappa = c2/p of the four forensic miss pools "
            "(as r1_published_lowp.py does for the Groth p)",
            lambda k=kap: (k - 1) * sv("all", "p") / (1 - sv("all", "p")))


HANDWRITING = "spike/handwriting_r1.csv"
# key part -> mode of handwriting_r1.csv (r1_handwriting.py, Hicklin et al. 2022)
HW_MODES: dict[str, str] = {"fn": "FN", "fnwide": "FN_wide", "fp": "FP", "fpwide": "FP_wide"}


def hw_total(src: Sources) -> float:
    """All 7,196 rows of the handwriting response sheet (baseline answers and second assignments)."""
    return src.pick(HANDWRITING, "n_rows_all", {"mode": "_global"})


def _register_handwriting(src: Sources, add: Callable[..., None]) -> None:
    """Keys of the handwriting black-box study (r1_handwriting.py).

    Every value is read from ``handwriting_r1.csv``: one row per error mode (FN, FN_wide, FP, FP_wide; baseline
    data, PRES denominator, point values only) and one row ``mode=_global`` with the counts of the whole sheet.
    """
    def g(col: str) -> Getter:
        return lambda: src.pick(HANDWRITING, col, {"mode": "_global"})

    def mv(mode: str, col: str) -> float:
        return src.pick(HANDWRITING, col, {"mode": mode, "denom": "PRES"})

    for key, col, how in (
            ("hw.npersons", "n_persons_all", "examiners in the response sheet"),
            ("hw.nsets", "n_sets", "distinct comparison sets (QKRset)"),
            ("hw.nmated", "n_sets_mated", "sets from a single writer (Mating M)"),
            ("hw.nnonmated", "n_sets_nonmated", "sets from two writers (Mating N)"),
            ("hw.nresp.all", "n_rows_all", "all rows: baseline answers and second assignments"),
            ("hw.nresp.base", "n_rows_base", "baseline answers (Baseline Dataset = Yes)"),
            ("hw.nresp.mated", "n_resp_mated", "baseline answers on mated sets"),
            ("hw.nresp.nonmated", "n_resp_nonmated", "baseline answers on nonmated sets"),
            ("hw.perset.min", "perset_min", "fewest baseline answers on one set"),
            ("hw.perset.max", "perset_max", "most baseline answers on one set"),
            ("hw.perperson.max", "perperson_max_all", "most answers by one examiner, all rows (sets assigned, "
                                                      "second assignments included)"),
            ("hw.nrep.pairs", "rep_pairs", "pairs of a first and second assignment (Repeat order 1 and 2) on one "
                                           "examiner and set"),
            ("hw.same.nsets", "rep_sets", "sets in the repeat pairs"),
            ("hw.same.npersons", "rep_persons", "examiners in the repeat pairs")):
        add(key, HANDWRITING, f"_global / {col}: {how}", g(col))
    for part, mode in HW_MODES.items():
        b = f"hw.{part}"
        for suffix, col, how, pc in (
                ("nerr", "n_err", "errors", False),
                ("p", "p", "item-side p", True),
                ("ctwo", "c2", "item-side c2", True),
                ("pooled.ctwo", "pooled_c2", "pooled c2 = sum k(k-1) / sum k(n-1)", True),
                ("rho", "rho", "item-side rho", False),
                ("rhop", "rho_person", "person-side rho (examiners with n_j >= 3)", False),
                ("nsetserr", "items_with_err", "sets with at least one error", False),
                ("maxset", "max_err_item", "most errors on one set", False),
                ("npersonserr", "persons_with_err", "examiners with at least one error", False),
                ("maxperson", "max_err_person", "most errors by one examiner", False),
                ("rho.droptop", "rho_droptop_item", "item-side rho without the set with most errors (ties: "
                                                    "highest k/n)", False),
                ("zero.ratio", "ratio_zero", "c2 of zero dependence (p) / measured c2", False),
                ("low.ratio", "ratio_low", "c2 of low dependence ((1+19p)/20) / measured c2", False),
                ("mod.ratio", "ratio_mod", "c2 of moderate dependence ((1+6p)/7) / measured c2", False),
                ("high.ratio", "ratio_high", "c2 of high dependence ((1+p)/2) / measured c2", False),
                ("cdisp.rho.min", "cdisp_rho_min", "(kappa_min - 1) p / (1 - p), kappa = c2/p of the four forensic "
                                                   "miss pools", False),
                ("cdisp.rho.max", "cdisp_rho_max", "(kappa_max - 1) p / (1 - p)", False)):
            add(f"{b}.{suffix}", HANDWRITING, f"{mode} / {col}: {how}", lambda m=mode, c=col: mv(m, c), percent=pc)
    for part, mode in (("fp", "FP"), ("fn", "FN")):
        b = f"hw.same.{part}"
        add(f"{b}.nfirst", HANDWRITING, f"{mode} / same_first_err: first answers of the repeat pairs that are errors",
            lambda m=mode: mv(m, "same_first_err"))
        add(f"{b}.nrep", HANDWRITING, f"{mode} / same_repeated: of these, second answer an error too",
            lambda m=mode: mv(m, "same_repeated"))
        add(f"{b}.other.ctwo", HANDWRITING, f"{mode} / other_c2_first_errors: share of the other examiners' baseline "
            "answers that are errors, on the set of each first-assignment error (sum k_i - 1 over sum n_i - 1), as a "
            "percentage", lambda m=mode: mv(m, "other_c2_first_errors"), percent=True)
    add("hw.same.fp.pct", HANDWRITING, "FP / same_repeated over same_first_err, as a percentage",
        lambda: mv("FP", "same_repeated") / mv("FP", "same_first_err"), percent=True)


def _register_round27(src: Sources, add: Callable[..., None]) -> None:
    """Keys of the coding sensitivity, coverage of the pooled quantities,
    sites not inspected in the Air Force matrices, and the worked example."""
    SENS = "spike/sens5.csv"
    CPOOL = "spike/cover_pooled.csv"
    NOTI = "spike/nde_notinsp.csv"
    WEX = "spike/worked_example.csv"
    MATRIX = "data/nde/havecracks_matrix.csv"
    codings = ("V1", "V3", "V4", "V5")

    def sens(variant: str, set_: str, level: str, stat: str, col: str = "est") -> float:
        return src.pick(SENS, col, {"variant": variant, "set": set_, "row": "pooled", "level": level, "stat": stat})

    def loo_sets() -> list[str]:
        out = sorted({r["set"] for r in src.rows(SENS) if r["variant"] == "V6"})
        if len(out) != 5:
            raise LookupError(f"{SENS}: {len(out)} V6 sets, expected 5")
        return out

    add("sens.coding.mean.min", SENS, "min mean_rho over V1, V3, V4, V5 (other codings, not rule B)",
        lambda: min(sens(v, v, "-", "mean_rho") for v in codings))
    add("sens.coding.mean.max", SENS, "max mean_rho over V1, V3, V4, V5",
        lambda: max(sens(v, v, "-", "mean_rho") for v in codings))
    for lv in ("zero", "low", "mod"):
        for which in ("min", "max"):
            add(f"sens.coding.{lv}.{which}", SENS, f"{which} gm_ratio ({lv}) over V1, V3, V4, V5",
                lambda w=which, v_=lv: minmax((sens(v, v, v_, "gm_ratio") for v in codings), w))
            add(f"sens.loo.{lv}.{which}", SENS, f"{which} gm_ratio ({lv}) over the five leave-one-out sets (V6)",
                lambda w=which, v_=lv: minmax((sens("V6", s, v_, "gm_ratio") for s in loo_sets()), w))
    for which in ("min", "max"):
        add(f"sens.loo.mean.{which}", SENS, f"{which} mean_rho over the five leave-one-out sets (V6)",
            lambda w=which: minmax((sens("V6", s, "-", "mean_rho") for s in loo_sets()), w))
    add("sens.ruleb.mean", SENS, "V2 (rule B, narrow correct set) mean_rho", lambda: sens("V2", "V2", "-", "mean_rho"))
    for lv in ("zero", "mod"):
        add(f"sens.ruleb.{lv}", SENS, f"V2 gm_ratio ({lv})", lambda v_=lv: sens("V2", "V2", v_, "gm_ratio"))
    for side, col in (("lo", "lo"), ("hi", "hi")):
        add(f"sens.onetask.t.{side}", SENS, f"V5 (latent-print studies as one task) t interval {side}, 3 df",
            lambda c=col: sens("V5", "V5", "-", "t_rho", c))
    add("sens.onetask.mean", SENS, "V5 mean_rho", lambda: sens("V5", "V5", "-", "mean_rho"))

    def cp(quantity: str, stat: str) -> float:
        return src.pick(CPOOL, "value", {"quantity": quantity, "stat": stat})

    def cp_nsets() -> float:
        vals = {r["n_sets"] for r in src.rows(CPOOL)}
        if len(vals) != 1:
            raise LookupError(f"{CPOOL}: n_sets not unique: {sorted(vals)}")
        return float(vals.pop())

    add("cover.pooled.nsets", CPOOL, "n_sets of the pooled coverage simulation", cp_nsets)
    add("cover.pooled.mean", CPOOL, "coverage of the within-pool interval of mean_rho", lambda: cp("mean_rho", "coverage"))
    for lv in ("zero", "low", "mod"):
        add(f"cover.pooled.gm.{lv}", CPOOL, f"coverage of the interval of gm_{lv}", lambda v_=lv: cp(f"gm_{v_}", "coverage"))
    add("cover.pooled.mean.below", CPOOL, "share of sets whose mean_rho interval lies below the model value",
        lambda: cp("mean_rho", "miss_below"))
    for lv in ("low", "mod"):
        add(f"cover.pooled.gm.{lv}.above", CPOOL, f"share of sets whose gm_{lv} interval lies above the model value",
            lambda v_=lv: cp(f"gm_{v_}", "miss_above"))
    pool_q = ("rho_latenta", "rho_latentb", "rho_footwear", "rho_bloodmiss", "rho_dermmiss")
    for which in ("min", "max"):
        add(f"cover.pooled.pool.{which}", CPOOL, f"{which} coverage of the per-pool rho intervals (1,000 sets)",
            lambda w=which: minmax((cp(q, "coverage") for q in pool_q), w))

    miss = [p for p in sorted({r["pool"] for r in src.rows(NOTI)}) if p.endswith("/miss")]

    def noti(pool: str, analysis: str, stat: str, col: str = "est") -> float:
        return src.pick(NOTI, col, {"pool": pool, "analysis": analysis, "stat": stat})

    def check_miss() -> list[str]:
        if len(miss) != 13:
            raise LookupError(f"{NOTI}: {len(miss)} miss pools, expected 13")
        return miss

    add("notinsp.nblank", MATRIX, "cells with an empty value (not inspected) in the 16 matrices",
        lambda: float(sum(1 for r in src.rows(MATRIX) if r["value"].strip() == "")))
    for which in ("min", "max"):
        add(f"notinsp.blank.{which}", NOTI, f"{which} blank share (all columns) over the 13 miss pools", percent=True,
            get=lambda w=which: minmax((noti(p, "blank_share", "all_columns") for p in check_miss()), w))

    def rflaw(sign: str) -> list[float]:
        out = []
        for p in check_miss():
            lo, hi = noti(p, "flaw", "r_flaw", "lo"), noti(p, "flaw", "r_flaw", "hi")
            if (sign == "pos" and lo > 0) or (sign == "neg" and hi < 0):
                out.append(noti(p, "flaw", "r_flaw"))
        return out

    for sign in ("pos", "neg"):
        add(f"notinsp.rflaw.n{sign}", NOTI, f"miss pools whose flaw-level Spearman interval lies wholly {'above' if sign == 'pos' else 'below'} zero",
            lambda s=sign: float(len(rflaw(s))))
        for which in ("min", "max"):
            add(f"notinsp.rflaw.{sign}.{which}", NOTI, f"{which} flaw-level Spearman among those pools",
                lambda s=sign, w=which: minmax(rflaw(s), w))

    def full90(kind: str) -> list[float]:
        out = []
        for p in check_miss():
            n = float(src.select(NOTI, {"pool": p, "analysis": "sens", "stat": "rho_full90"})[0]["n"])
            if (kind == "large") == (n >= 10):
                out.append(noti(p, "sens", "rho_full90") - noti(p, "sens", "rho_main"))
        return out

    add("notinsp.full90.maxdiff", NOTI, "max |rho_full90 - rho_main| over miss pools with at least 10 inspectors kept",
        lambda: max(abs(d) for d in full90("large")))
    add("notinsp.full90.nsmall", NOTI, "miss pools with fewer than 10 inspectors at t_j <= 0.1",
        lambda: float(len(full90("small"))))

    def wex(row: str, p: str, stat: str) -> float:
        return src.pick(WEX, "value", {"row": row, "p": p, "stat": stat})

    for name, row in (("zero", "zero"), ("low", "low"), ("mod", "moderate"), ("high", "high"), ("meas", "meas5"),
                      ("cond", "cond"), ("shared", "shared"), ("modshared", "modshared")):
        for ptag, p in (("ptwo", "1e-02"), ("pthree", "1e-03")):
            add(f"wex.{name}.red.{ptag}", WEX, f"{row}, p = {p}: reduction factor 1/c2", lambda r=row, q=p: wex(r, q, "reduction"))
            if name in ("meas", "cond", "shared"):
                for side in ("lo", "hi"):
                    add(f"wex.{name}.red.{ptag}.{side}", WEX, f"{row}, p = {p}: reduction_{side}",
                        lambda r=row, q=p, s=side: wex(r, q, f"reduction_{s}"))
    for ptag, p in (("ptwo", "1e-02"), ("pthree", "1e-03")):
        add(f"wex.modshared.inc.{ptag}", WEX, f"modshared joint over moderate joint - 1, p = {p}", percent=True,
            get=lambda q=p: src.pick(WEX, "value", {"row": "modshared_vs_moderate", "p": q, "stat": "rel_increase"}))
    for name, row, ce, je in (("zero", "zero", 9, 6), ("mod", "moderate", 7, 4), ("meas", "meas5", 7, 4)):
        add(f"wex.{name}.cutset.pthree.e{ce}", WEX, f"{row}, p = 1e-3: cut-set frequency per year, in units of 1e-{ce}",
            lambda r=row, e=ce: wex(r, "1e-03", "cutset") * 10.0 ** e)
        add(f"wex.{name}.joint.pthree.e{je}", WEX, f"{row}, p = 1e-3: HFE probability, in units of 1e-{je}",
            lambda r=row, e=je: wex(r, "1e-03", "joint") * 10.0 ** e)


def _register_literals(src: Sources, pools: Pools, add: Callable[..., None]) -> None:
    """Register the design numbers printed in the original papers and reports.

    Args:
        src: Sources.
        pools: Pool getters.
        add: The registry's ``add`` function.
    """
    def t1(ds: str, i: int) -> Getter:
        return lambda: float(_missing_table1(src)[ds][i])

    ml = "spike/missing.log table 1"
    lits: tuple[tuple[str, float, str, Getter | None, str], ...] = (
        ("data.latenta.npersons", 169, "Ulery et al. 2011, PNAS 108:7733-7738, p. 7734", t1("fbi", 0), f"{ml} (pers)"),
        ("data.latenta.perperson", 100, "Ulery et al. 2011, p. 7734 ('approximately 100 image pairs')", t1("fbi", 3),
         f"{ml} (median answers per examiner)"),
        ("data.latenta.npairs", 744, "Ulery et al. 2011, p. 7734", t1("fbi", 1), f"{ml} (items)"),
        ("data.latentb.perperson", 100, "Hicklin et al. 2025, SI Appendix B1, p. S8", t1("latent2025", 3),
         f"{ml} (median answers per examiner)"),
        ("data.latentb.npairs", 300, "Hicklin et al. 2025, SI Appendix B3, p. S10", t1("latent2025", 1), f"{ml} (items)"),
        ("data.latentb.npersons", 156, "Hicklin et al. 2025, SI Appendix B2, p. S9", t1("latent2025", 0), f"{ml} (pers)"),
        ("data.footwear.perperson", 100, "Hicklin et al. 2022, accepted manuscript p. 3 (100 assigned, 90 distinct)",
         None, ""),
        ("data.footwear.nitems", 269, "Hicklin et al. 2022, accepted manuscript p. 7", t1("footwear", 1), f"{ml} (items)"),
        ("data.footwear.npersons", 84, "Hicklin et al. 2022, accepted manuscript pp. 3, 7", t1("footwear", 0),
         f"{ml} (pers)"),
        ("data.blood.perperson", 150, "Hicklin et al. 2021, NIJ report, p. 2", None, ""),
        ("data.blood.nsamples", 192, "Hicklin et al. 2021, NIJ report, p. 2", None, ""),
        ("data.blood.npersons", 75, "Hicklin et al. 2021, NIJ report, p. 2", t1("blood", 0), f"{ml} (pers)"),
        ("data.hc.nbases", 21, "Lewis et al. 1978, report summary p. vii (PDF p. 5)", None, ""),
        ("data.hc.ntechs", 300, "Lewis et al. 1978, p. vii ('approximately 300 Air Force technicians')", None, ""),
        ("transcribe.nreadcheck", 800, "adjudication record: agreed cells re-read against "
         "the scan (about 500 around the cells in dispute, about 310 in six whole columns)",
         None, ""),
        ("berens.a.ncracks", 41, "Berens & Hovey 1981, Table A.1, p. 82 (PDF p. 91)", None, ""),
        ("berens.e.ncracks", 6, "Berens & Hovey 1981, Table A.1, p. 82 (PDF p. 91)", None, ""),
        ("derm.npersons", 40, "Kurvers et al. 2016, PNAS, Methods pp. 4-5 (Early Edition)",
         lambda: pools.npersons("dermmiss"), "derm_r1.csv n_persons"),
        ("derm.nitems", 108, "Kurvers et al. 2016, pp. 4-5",
         lambda: pools.nitems("dermmiss") + pools.nitems("dermfa"), "derm_r1.csv n_items miss + fp"),
        ("derm.nmelanoma", 27, "Kurvers et al. 2016, p. 5 (histopathology)", lambda: pools.nitems("dermmiss"),
         "derm_r1.csv n_items (miss)"),
        ("derm.nnonmelanoma", 81, "Kurvers et al. 2016, p. 5 (histopathology)", lambda: pools.nitems("dermfa"),
         "derm_r1.csv n_items (fp)"),
        ("derm.minyears", 5, "Kurvers et al. 2016, p. 5 ('at least 5 y of experience')", None, ""),
        ("derm.ntraining", 20, "Kurvers et al. 2016, p. 5 ('web-based tutorials with 20 sample skin lesions')", None, ""),
        ("derm.ncentres", 5, "Kurvers et al. 2016, p. 5 (Naples, L'Aquila, Graz, Sydney, Plantation FL)", None, ""),
    )
    for key, value, cite, check, where in lits:
        add(key, "original publication", "design number printed in the source", literal=float(value),
            literal_source=cite, check=check, check_source=where)
