"""External check of the transcription: the part of the Figure 5-1 matrix reprinted by Coppe et al.
(2008, Table 1: 13 inspectors, 32 flaws) against our cell matrix.

Rows are matched by flaw identifier and the 13 columns by their position on each page of Figure 5-1,
so no inspector code is read, written or logged. The page with the best agreement is reported; the
agreement on the other pages shows what chance gives.

Inputs: a PDF copy of the paper (Coppe et al. 2008, Table 1 reprints part of Figure 5-1; read
with pdftotext -raw, pages 2-3) and data/nde/havecracks_matrix.csv. Output: a small CSV of counts.

Run (from spike/):
    python3 -I r1_coppe_check.py --pdf <PDF of Coppe et al. 2008> \
        --matrix ../data/nde/havecracks_matrix.csv --out coppe_check.csv --log coppe_check.log
"""
from __future__ import annotations

import argparse
import csv
import logging
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

LOG = logging.getLogger(__name__)
FIGURE = "5-1"
ROW_RE = re.compile(r"(?<![\w.])(\d+[a-z]?)\s+(0?\.\d+)\s+((?:[01-]\s+){12}[01-])(?![\w.])")


def reprinted_rows(pdf: Path) -> list[tuple[str, list[str]]]:
    """Flaw identifier and the 13 entries of each row of the reprinted table.

    Args:
        pdf: the paper.

    Returns:
        One (flaw id, entries) pair per table row; entries are '1', '0' or '-'.

    Raises:
        subprocess.CalledProcessError: if pdftotext fails.
    """
    text = subprocess.run(["pdftotext", "-raw", "-f", "2", "-l", "3", str(pdf), "-"], check=True,
                          capture_output=True, text=True).stdout
    return [(m.group(1).lower(), m.group(3).split()) for m in ROW_RE.finditer(text)]


def main(argv: list[str] | None = None) -> int:
    """Compare and write the counts; see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for a in ("pdf", "matrix", "out", "log"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(a.log, mode="w", encoding="utf-8"), logging.StreamHandler()])
    rows = reprinted_rows(a.pdf)
    by_page: dict[str, dict[str, dict[int, str]]] = defaultdict(lambda: defaultdict(dict))
    n_cells = n_insp = 0
    with open(a.matrix, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["figure"] != FIGURE:
                continue
            n_cells += 1
            n_insp += r["value"] in ("0", "1")
            by_page[r["pdf_page"]][r["flaw_id"].strip().lower()][int(r["col"])] = r["value"]
    result: dict[str, tuple[int, int, int]] = {}
    for page, flaws in sorted(by_page.items()):
        agree = differ = unmatched = 0
        for flaw, vals in rows:
            if flaw not in flaws:
                unmatched += 1
                continue
            for c, v in enumerate(vals, start=1):
                mine = flaws[flaw].get(c, "?")
                mine = mine if mine in ("0", "1") else "-"
                agree += mine == v
                differ += mine != v
        result[page] = (agree, differ, unmatched)
        LOG.info("page %s: rows not matched %d; cells agree %d, differ %d", page, unmatched, agree, differ)
    best = max(result, key=lambda p: result[p][0])
    agree, differ, unmatched = result[best]
    others = [v[0] / max(v[0] + v[1], 1) for p, v in result.items() if p != best]
    out = [("reprinted.rows", len(rows)), ("reprinted.cols", 13), ("reprinted.cells", len(rows) * 13),
           ("best_page.agree", agree), ("best_page.differ", differ), ("best_page.rows_unmatched", unmatched),
           ("other_pages.max_agree_share", round(max(others), 4) if others else float("nan")),
           ("figure.cells", n_cells), ("figure.inspected", n_insp)]
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["stat", "value"])
        w.writerows(out)
    for k, v in out:
        LOG.info("%s = %s", k, v)
    LOG.info("DONE")
    return 0 if differ == 0 and unmatched == 0 and len(rows) == 32 else 1


if __name__ == "__main__":
    sys.exit(main())
