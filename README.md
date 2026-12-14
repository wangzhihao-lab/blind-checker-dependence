# Data and code for "Dependence between blind checkers as shared task difficulty"

This package holds the data we transcribed or compiled and the analysis code for the paper

> Xiaoyan Tian, Min Yu, Naihan Han, Zhihao Wang. *Dependence between blind checkers as shared task difficulty: an empirical basis for human reliability analysis.*

The paper estimates, for many pools of items judged independently by several people, the probability that a second blind checker repeats the error of the first, and compares it with the dependence levels used in human reliability analysis (THERP). Third-party data sets used in the paper are not redistributed here; Section 4 says where to obtain them.

## 1. Contents

```
README.md                 this file
LICENSE-data.txt          licence for the files under data/ (CC BY 4.0)
LICENSE-code.txt          licence for the files under code/ (MIT)
MANIFEST.md               every file with its size in bytes and SHA-256
data/nde/                 tables transcribed from two public aircraft-inspection reports
data/published/           counts copied from published papers
data/derived/             two result files of earlier steps, read by scripts of this package
code/                     analysis, table and figure scripts (Python 3.12)
```

### 1.1 data/nde/ (transcribed by us)

Source of the Have Cracks tables: W. H. Lewis, B. D. Dodd, W. H. Sproat, J. M. Hamilton, *Reliability of Nondestructive Inspections*, Final Report SA-ALC/MME 76-6-38-1, Lockheed-Georgia Company, December 1978 (DTIC accession number ADA072097; a scan is in the DTIC collection of the Internet Archive). The report prints, for each of 16 combinations of a test sample and an inspection method (its Figures 5-1 to 5-16), a matrix of flaw sites (rows) by inspectors (columns).

| File | What it is |
|---|---|
| `havecracks_matrix.csv` | The 16 cell matrices, one line per cell (28,324 cells). Columns: `figure` (5-1 ... 5-16), `dataset` (short code of sample and method), `pdf_page` and `col` (position in the scan), `tech_id` (inspector number as printed in the report), `base` (first two characters of `tech_id`, the base number used in the report), `row`, `flaw_id` (as printed), `value` (1 = detected, 0 = inspected and not detected, empty = not inspected), `status` (`agreed`: both transcriptions gave the same entry; `adjudicated`: the two transcriptions differed and the cell was read again on the scan; `corrected`: both transcriptions agreed but the entry was changed after reading the scan again). |
| `havecracks_rowtotals_m.csv` | One line per flaw site (580 rows). Row attributes printed in the report (`flaw_id`, `asterisk`: 0 = crack confirmed at teardown, 1 = site not confirmed as a crack; catalogued flaw size `flaw_size_raw`, `flaw_size_in`, `size_censored`); `k` and `n` (detections and inspections) recomputed from the cells; `k_printed`, `n_printed`, `pct_printed`: the totals printed in the report, kept for checking. |
| `havecracks_coltotals_m.csv` | One line per inspector column (777 columns). `k` and `N` recomputed from the cells; `F` = number of false calls the report prints below each column for sites outside the catalogued list; `k_printed`, `N_printed`, `pct_printed`: totals printed in the report; `*_p1`, `*_p2`: the two separate readings of the printed totals; `st_*`: whether the two readings agreed; `note`: emptied (see below). |
| `havecracks_teardown_fig7.csv` | Teardown measurements from the report's Figures 7-5 to 7-13 (445 rows): crack identifier, asterisk as printed in Figure 7 (there it marks lengths estimated because the crack was damaged at teardown), crack type, axial and radial length (inches), area (1e-4 square inches), angles where printed, legibility, note. |
| `havecracks_teardown_join.csv` | The teardown rows joined to the confirmed cracks of each Figure 5 data set (written by `code/r1_nde.py`). |
| `havecracks_datasets.csv` | The 16 figures: sample, method, operation (manual, semi-automatic, automatic), code used in the paper, caption, PDF pages, matching teardown figure. |
| `spencer1996_table8.csv` | Table 8 of F. W. Spencer, *Visual Inspection Research Project Report on Benchmark Inspections*, DOT/FAA/AR-96/65, U.S. Department of Transportation, Federal Aviation Administration, October 1996: detections of 64 flaws by 12 inspectors (`Ins1` ... `Ins12` as numbered in the report). Flaws 16-64 were listed in the report only if at least one inspector found them; the paper uses flaws 1-15. |

Transcription. The 16 cell matrices were transcribed independently by two people from the scanned report; cells where the two transcriptions differed were read again on the scan and ruled on (`status = adjudicated`), and the transcribed columns and rows were checked against the totals printed in the report. The off-list false-call counts (`F` in `havecracks_coltotals_m.csv`), the printed totals and the teardown table (`havecracks_teardown_fig7.csv`) were entered twice in separate passes and compared. Spencer's Table 8 was transcribed from the report. Where the printed totals disagree with the cells of the same table, the analysis uses the cells; the printed totals are kept in the `*_printed` columns. The transcription notes column (`note`) of `havecracks_coltotals_m.csv` has been emptied; the notes did not affect any data value.

Identifiers. The report identifies inspectors only by the numbers printed in the matrices (`tech_id`); the report gives no names. We add no information that links these numbers to persons, and the package contains no participant-level identifiers from any other source.

### 1.2 data/published/ (counts copied from published papers)

| File | Source |
|---|---|
| `published_pairs.csv` | Paired-inspection counts: K. Erland, Quantifying the benefit of redundant fluorescent penetrant inspection, *Review of Progress in Quantitative Nondestructive Evaluation* (1989) 2221-2228, Appendix Table 1; K. L. Monson, E. D. Smith, E. M. Peters, Repeatability and reproducibility of comparison decisions by firearms examiners, *Journal of Forensic Sciences* 68 (2023) 1721-1740, Tables 2 and 4. |
| `published_probs.csv` | Probabilities (no counts) from J. A. Cooper et al., Optimising breast cancer screening reading: blinding the second reader to the first reader's decisions, *European Radiology* 32 (2022) 602-612. |
| `published_lowp_counts.csv` | Counts at low error rates: M. Kawado et al., *Controlled Clinical Trials* 24 (2003) 560-569 (double data entry); K. W. Harris, D. K. French, *A Methodological Study of Quality Control Procedures for Mortality Medical Coding*, National Center for Health Statistics, Series 2, No. 81 (1980); K. M. Groth, PSAM 14 (2018); H. Liao et al., *Reliability Engineering & System Safety* 191 (2019) 106510, Table 1a. The `where` column gives table and page for each number. |

### 1.3 data/derived/ (results of earlier steps)

| File | What it is |
|---|---|
| `nde_margins_r1.csv` | Estimates of the inspection pools from the totals printed in the report (item-side moment estimates, parametric-bootstrap and shifted intervals, simulated coverage), together with forensic reference rows. The paper does not use this interval method; `r1_review_updates.py` reads the file through `--margins`, and `numbers_map.py` reads its forensic rows. The script that wrote it is not included, because its input, a separate transcription of the printed totals, is not part of the package. |
| `matrix_check.csv` | Counts that describe the cell matrix and its transcription, by figure and overall: cells, cells inspected, detections, cells on which the two transcriptions agreed, were adjudicated or were corrected, and rows and columns that match the totals printed in the report. It was computed from the two raw transcriptions, which are not part of the package. `make_tables.py` checks Tables 2 and S1 against it, and `numbers_map.py` reads it. |

## 2. Code

All scripts are in `code/`. Each script's docstring states its inputs, estimators, random seeds, self-checks and outputs, and ends with the command used. Scripts import their sibling modules from `code/`; data paths are passed as arguments. Random seeds are fixed in the code (`zlib.crc32` of a label), so a rerun gives the same numbers.

| Group | Scripts |
|---|---|
| Loaders and forensic estimates | `r1_dependence.py`, `r1_oos2025.py`, `r1_strata.py`, `r1_policy.py`, `r1_twoway.py`, `r1_selfcheck.py`, `r1_missing.py`, `r1_cover_extra.py`, `r1_policy_twoway.py`, `r1_policy_diff.py`, `r1_handwriting.py` |
| Dermoscopy | `r1_derm.py` |
| Aircraft inspection | `r1_nde.py`, `r1_nde_twoway.py`, `r1_nde_pairs.py`, `r1_nde_notinsp.py`, `r1_nde_cols.py`, `r1_pool_sizes.py`, `r1_decomp.py`, `r1_mix.py`, `r1_psa_example.py`, `r1_coppe_check.py` |
| Across pools | `r1_review_updates.py`, `r1_pools_summary.py`, `r1_chain_twoway.py`, `r1_level_score.py`, `r1_level_pooled.py`, `r1_cover_pooled.py`, `r1_sens5.py`, `r1_worked_example.py` |
| Published counts and SACADA | `r1_published.py`, `r1_published_lowp.py`, `r1_sacada.py`, `r1_sacada_single.py` |
| Figures | `fig1_overview.py`, `fig_item_rates.py`, `fig2_rho_pools.py`, `fig3_item_person.py`, `fig4_size.py`, `fig5_checks.py`, `fig6_rho_vs_p.py`, `fig7_contrasts.py` |
| Tables | `make_tables.py` (LaTeX tables from the result files, with cell-by-cell checks; `--compile` also compiles each table with `pdflatex` to measure its width) |
| Shared module | `numbers_map.py` (pool codes and labels and readers of the result files, imported by `r1_level_score.py`, `r1_published_lowp.py`, `r1_handwriting.py` and `fig1_overview.py`; it also maps the numbers of the paper's text to the result files) |

File names of figures and tables differ from their numbers in the paper. Figures:

| Figure | File | Script |
|---|---|---|
| 1 | `fig1_overview` | `fig1_overview.py` |
| 2 | `fig_item_rates` | `fig_item_rates.py` |
| 3 | `fig2_rho_pools` | `fig2_rho_pools.py` |
| 4 | `fig3_item_person` | `fig3_item_person.py` |
| 5 | `fig4_size` | `fig4_size.py` |
| 6 | `fig7_contrasts` | `fig7_contrasts.py --panel a` |
| 7 | `fig5_checks` | `fig5_checks.py --panel a` |
| 8 | `fig6_rho_vs_p` | `fig6_rho_vs_p.py` |
| S1 | `figS1_sizemix` | `fig4_size.py --panel b` |
| S2 | `figS2_cross` | `fig7_contrasts.py --panel c` |
| S3 | `figS3_sameperson` | `fig7_contrasts.py --panel b` |
| S4 | `figS4_chain` | `fig5_checks.py --panel b` |

Tables (all written by `make_tables.py`, except Table 1, which is text only and has no script):

| Table | File | Table | File |
|---|---|---|---|
| 2 | `tab2_studies` | S1 | `tabA_transcription` |
| 3 | `tab3_forensic` | S2 | `tabB_coverage` |
| 4 | `tab4_inspection` | S3 | `tabG_sens5` |
| 5 | `tab8_levels` | S4 | `tabD_levelpools` |
| 6 | `tab5_contrasts` | S5 | `tabH_notinsp` |
| 7 | `tab7_published` | S6 | `tabC_sizes` |
| 8 | `tab6_example` | S7 | `tabE_decomp` |
| | | S8 | `tabF_cross` |
| | | S9 | `tabJ_sameperson` |
| | | S10 | `tabI_sacada` |

## 3. Licences

| Material | Licence |
|---|---|
| Files under `data/` | CC BY 4.0 (`LICENSE-data.txt`). Please cite the paper and the original reports or papers named above. |
| Files under `code/` | MIT (`LICENSE-code.txt`). |
| Lewis et al. 1978 (source of the Have Cracks tables) | The report is marked "Approved for public release; distribution unlimited." |
| Spencer 1996 (source of Table 8) | The report states that it is available to the U.S. public through the National Technical Information Service; no other licence is stated. |
| Papers behind `data/published/` | We copy counts and probabilities only; the papers keep their own terms. |
| Third-party data sets (Section 4) | Not included; their terms are listed in Section 4. |

## 4. Third-party data (not included)

Put each file at the path shown (relative to the run folder of Section 5) or pass another path on the command line.

| Data | Source and how to obtain | Expected path | Licence |
|---|---|---|---|
| Latent fingerprints 2011: test responses (17,121 responses) | B. T. Ulery, R. A. Hicklin, J. Buscaglia, M. A. Roberts, Accuracy and reliability of forensic latent fingerprint decisions, *PNAS* 108 (2011) 7733-7738. Data table "Responses to Test Questions" on the FBI page "Black Box Study Results": https://www.fbi.gov/services/laboratory/scientific-analysis/counterterrorism-forensic-science-research/black-box-study-results | `data/external/latent2011/fbi_testresponses.txt` | not stated |
| Latent fingerprints 2011: latent quality metric values | Noblis data release supporting Ulery et al. 2011, folder "Latent Quality Metric data" of OSF project osf.io/e6nuj (opened through the view-only link given on the Noblis Latent Print Examination resources page), table `BlackBox_LQMetricValues`; as obtained from the public release of 2019-03-21 (Revision 0) | `data/external/latent2011/osf_bb/BlackBox_LQMetricValues.txt` | not stated |
| Latent fingerprints 2011: test-retest | Noblis data release supporting B. T. Ulery et al., Repeatability and reproducibility of decisions by latent fingerprint examiners, *PLoS ONE* 7 (2012) e32800, OSF project osf.io/xvft3 (opened through the view-only link given on the same Noblis page), table `Test_Retest`; as obtained from the public release of 2019-03-21 (Revision 0) | `data/external/latent2011/osf_rr/Test_Retest.txt` | not stated |
| Footwear 2022 | Data S1 (file `FootBB_PublicData_2021-09-29.xlsx`), supplementary material of R. A. Hicklin et al., Accuracy, reproducibility, and repeatability of forensic footwear examiner decisions, *Forensic Science International* 339 (2022) 111418, https://doi.org/10.1016/j.forsciint.2022.111418 | `data/external/footwear2022/FootBB_PublicData_2021-09-29.xlsx` | not stated |
| Bloodstain pattern analysis 2021 | Noblis, Bloodstain Pattern Analysis Black Box Study Dataset (V3, Sept 2022), https://doi.org/10.17605/osf.io/2ckhw; the participant response spreadsheet `BloodBB_PublicDataRelease-v3_2022-09-15_RELEASE.xlsx` added in V3, saved under the name `data.xlsx`. Study: R. A. Hicklin et al., *Forensic Science International* 325 (2021) 110856 | `data/external/blood2021/data.xlsx` | Dataset licence: may be used without restrictions; any use must cite the dataset (Noblis 2022, DOI above) |
| Latent fingerprints 2025 | Supplementary spreadsheet (Appendix A, file `1-s2.0-S0379073825000957-mmc2.xlsx`) of R. A. Hicklin, N. Richetelli, A. Taylor, J. Buscaglia, *Forensic Science International* 370 (2025) 112457, https://doi.org/10.1016/j.forsciint.2025.112457 | `data/external/latent2025/1-s2.0-S0379073825000957-mmc2.xlsx` | not stated for the data file; the article is distributed under CC BY-NC-ND |
| Handwriting 2022 | Dataset S2 (file `pnas.2119944119.sd02.xlsx`, sheet "Responses (n=7196)") of R. A. Hicklin et al., Accuracy and reliability of forensic handwriting comparisons, *PNAS* 119 (32) (2022) e2119944119, https://doi.org/10.1073/pnas.2119944119 | `data/external/hw2022/pnas.2119944119.sd02.xlsx` | not stated for the data file; the article is distributed under CC BY 4.0 |
| Dermoscopy | Dataset S1 (file `pnas.1601827113.sd01.xlsx`, sheet "skin cancer") of R. H. J. M. Kurvers et al., Boosting medical diagnostics by pooling independent judgments, *PNAS* 113 (2016) 8777-8782, https://doi.org/10.1073/pnas.1601827113 | `data/external/kurvers2016/pnas.1601827113.sd01.xlsx` | not stated (the article is open access) |
| SACADA, released portion | U.S. Nuclear Regulatory Commission, data page, Legacy Datasets, Human Reliability Analysis: five spreadsheets `sacada-alarmspsfs-201904.xls`, `sacada-indicatorpsfs-201904.xls`, `sacada-understandingpsfs-201904.xls`, `sacada-decidingpsfs-201904.xls`, `sacada-actionpsfs-201904.xls` (readme: https://www.nrc.gov/data/hra-readme.pdf) | `data/external/sacada/` | not stated |
| Coppe et al. 2008 (only for `r1_coppe_check.py`) | A. Coppe, R. T. Haftka, N.-H. Kim, C. Bes, A statistical model for estimating probability of crack detection, 2008 International Conference on Prognostics and Health Management, https://doi.org/10.1109/phm.2008.4711418 (its Table 1 reprints part of Figure 5-1) | any path, passed with `--pdf` | publisher's terms |

## 5. Reproducing the results

### 5.1 Environment

The results in the paper were computed on macOS (Apple silicon) with CPython 3.12.12 run through uv 0.10.7, and numpy 2.5.4, scipy 1.18.1, openpyxl 3.1.5, xlrd 2.0.1 (`r1_sacada.py` and `r1_sacada_single.py` only) and matplotlib (figures and `r1_pools_summary.py`; tested with matplotlib 3.11.2). `r1_coppe_check.py` also needs `pdftotext` (poppler). Every script runs in seconds to a few minutes on one core.

### 5.2 Folder layout

The scripts read and write result files in one folder (called `spike/` below), and some read the data folder next to it. Set up a run folder once:

```bash
mkdir -p run/spike run/data
cp -R data/nde data/published data/derived run/data/
cp data/derived/matrix_check.csv data/derived/nde_margins_r1.csv run/spike/   # make_tables.py and numbers_map.py read them from spike/
cp code/fig2_rho_pools.py code/fig4_size.py code/fig6_rho_vs_p.py run/spike/   # numbers_map.py and make_tables.py read lists of pools from the text of these three scripts in spike/
# then place the third-party files under run/data/external/ as listed in Section 4
cd run/spike
C=../../code
D=../data/external
N=../data/nde
UV="uv run --no-project --python 3.12 --with numpy==2.5.4 --with scipy==1.18.1 --with openpyxl==3.1.5"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
F="--fbi $D/latent2011/fbi_testresponses.txt --footwear $D/footwear2022/FootBB_PublicData_2021-09-29.xlsx --blood $D/blood2021/data.xlsx"
L="--latent2025 $D/latent2025/1-s2.0-S0379073825000957-mmc2.xlsx"
K="--derm $D/kurvers2016/pnas.1601827113.sd01.xlsx"
```

The commands below use bash. Run them in this order from `run/spike/`; later scripts read the outputs of earlier ones.

### 5.3 Commands

Forensic examination and dermoscopy:

```bash
$UV python -I $C/r1_dependence.py $F --out . --boot 1000
$UV python -I $C/r1_oos2025.py --data $D/latent2025/1-s2.0-S0379073825000957-mmc2.xlsx --out . --boot 1000
$UV python -I $C/r1_strata.py --fbi $D/latent2011/fbi_testresponses.txt --lqm $D/latent2011/osf_bb/BlackBox_LQMetricValues.txt --out . --boot 1000
$UV python -I $C/r1_policy.py $F $L --ref-r1 results_r1.csv --ref-oos oos2025_results.csv --out . --boot 2000
$UV python -I $C/r1_twoway.py $F $L --ref-r1 results_r1.csv --ref-oos oos2025_results.csv --ref-policy policy_r1.csv --out . --boot 2000 --sets 300 --sim-boot 500
$UV python -I $C/r1_derm.py --data $D/kurvers2016/pnas.1601827113.sd01.xlsx --out . --boot 2000
$UV python -I $C/r1_selfcheck.py --retest $D/latent2011/osf_rr/Test_Retest.txt --fbi $D/latent2011/fbi_testresponses.txt --out . --boot 2000
$UV python -I $C/r1_missing.py --code-dir $C $F $L --ref-twoway twoway_r1.csv --out . --boot 1000
$UV python -I $C/r1_cover_extra.py --blood $D/blood2021/data.xlsx $K --ref-twoway twoway_r1.csv --ref-derm derm_r1.csv --ref-cover twoway_cover.csv --out . --sets 300 --sim-boot 500
$UV python -I $C/r1_policy_twoway.py $F $L --ref-policy policy_r1.csv --ref-twoway twoway_r1.csv --out . --boot 2000
$UV python -I $C/r1_policy_diff.py $F $L --ref policy_twoway.csv --out . --boot 2000
```

Aircraft inspection:

```bash
$UV python -I $C/r1_nde.py --rows $N/havecracks_rowtotals_m.csv --teardown $N/havecracks_teardown_fig7.csv --datasets $N/havecracks_datasets.csv --join-out havecracks_teardown_join.csv --out nde_r1.csv --log nde.log
$UV python -I $C/r1_nde_twoway.py --matrix $N/havecracks_matrix.csv --rows $N/havecracks_rowtotals_m.csv --datasets $N/havecracks_datasets.csv --out . --boot 2000 --sets 300 --sim-boot 500
$UV python -I $C/r1_nde_pairs.py --matrix $N/havecracks_matrix.csv --rows $N/havecracks_rowtotals_m.csv --datasets $N/havecracks_datasets.csv --out nde_pairs.csv --log nde_pairs.log --boot 2000
$UV python -I $C/r1_nde_notinsp.py --matrix $N/havecracks_matrix.csv --rows $N/havecracks_rowtotals_m.csv --datasets $N/havecracks_datasets.csv --twoway nde_twoway_r1.csv --out . --boot 2000 --perm 10000
$UV python -I $C/r1_nde_cols.py --cols $N/havecracks_coltotals_m.csv --datasets $N/havecracks_datasets.csv --rows $N/havecracks_rowtotals_m.csv --defect nde_r1.csv --out nde_cols_r1.csv --log nde_cols.log
$UV python -I $C/r1_pool_sizes.py --rows $N/havecracks_rowtotals_m.csv --nde nde_r1.csv --out pool_sizes.csv --log pool_sizes.log
$UV python -I $C/r1_decomp.py --rows $N/havecracks_rowtotals_m.csv --out decomp.csv --log decomp.log
$UV python -I $C/r1_mix.py --fbi $D/latent2011/fbi_testresponses.txt --lqm $D/latent2011/osf_bb/BlackBox_LQMetricValues.txt --strata-csv strata_r1.csv --rows $N/havecracks_rowtotals_m.csv --teardown $N/havecracks_teardown_fig7.csv --datasets $N/havecracks_datasets.csv --nde-csv nde_r1.csv --out mix_r1.csv --log mix.log --boot 1000
$UV python -I $C/r1_psa_example.py --twoway twoway_r1.csv --nde nde_r1.csv --spencer $N/spencer1996_table8.csv --out psa_example.csv --log psa_example.log
python3 -I $C/r1_coppe_check.py --pdf <PDF of Coppe et al. 2008> --matrix $N/havecracks_matrix.csv --out coppe_check.csv --log coppe_check.log
```

Across pools (`r1_review_updates.py` also reads `data/derived/nde_margins_r1.csv`, see Section 1.3):

```bash
$UV python -I $C/r1_review_updates.py --code-dir $C $F $L --twoway twoway_r1.csv --nde nde_r1.csv --margins ../data/derived/nde_margins_r1.csv --nde-cols nde_cols_r1.csv --rows $N/havecracks_rowtotals_m.csv --cols $N/havecracks_coltotals_m.csv --spencer $N/spencer1996_table8.csv --out review_updates.csv --log review_updates.log --boot 2000
$UV --with matplotlib==3.11.2 python -I $C/r1_pools_summary.py --twoway twoway_r1.csv --ndetwoway nde_twoway_r1.csv --review review_updates.csv --nde nde_r1.csv --spencer $N/spencer1996_table8.csv --derm derm_r1.csv --out .
$UV python -I $C/r1_chain_twoway.py $F $L $K --ref-twoway twoway_r1.csv --ref-review review_updates.csv --ref-derm derm_r1.csv --out . --boot 2000
$UV python -I $C/r1_level_score.py --root .. --out level_score.csv --log level_score.log
$UV python -I $C/r1_level_pooled.py $F $L $K --ref-twoway twoway_r1.csv --ref-derm derm_r1.csv --ref-level level_score.csv --out . --boot 4000
$UV python -I $C/r1_cover_pooled.py $F $L $K --ref-twoway twoway_r1.csv --ref-derm derm_r1.csv --ref-level level_pooled.csv --out . --sets 1000 --boot 1000
$UV python -I $C/r1_sens5.py $F $L $K --ref-level level_pooled.csv --ref-twoway twoway_r1.csv --ref-policy policy_twoway.csv --ref-review review_updates.csv --ref-review-log review_updates.log --ref-derm derm_r1.csv --out . --boot 4000
$UV python -I $C/r1_worked_example.py --pooled level_pooled.csv --review review_updates.csv --out .
```

Published counts, handwriting and SACADA (`r1_handwriting.py` reads the four forensic miss pools and `published_lowp.log`, so it runs after the scripts above and after `r1_published_lowp.py`):

```bash
$UV python -I $C/r1_published.py --pairs ../data/published/published_pairs.csv --probs ../data/published/published_probs.csv --out published_r1.csv --log published.log --boot 4000
$UV python -I $C/r1_published_lowp.py --counts ../data/published/published_lowp_counts.csv --pairs published_r1.csv --root .. --out published_lowp.csv --log published_lowp.log --boot 4000
$UV python -I $C/r1_handwriting.py --data $D/hw2022/pnas.2119944119.sd02.xlsx --root .. --lowp-log published_lowp.log --out .
uv run --no-project --python 3.12 --with numpy==2.5.4 --with xlrd==2.0.1 python -I $C/r1_sacada.py --dir $D/sacada --out . --boot 4000
uv run --no-project --python 3.12 --with numpy==2.5.4 --with xlrd==2.0.1 python -I $C/r1_sacada_single.py --dir $D/sacada --sacada sacada_r1.csv --out . --boot 4000
```

Figures (written to `run/figs/`, PDF and SVG) and tables (written to `run/tables/`):

```bash
mkdir -p ../figs ../tables
P="$UV --with matplotlib==3.11.2 python -I"
$P $C/fig1_overview.py --root .. --out ../figs/fig1_overview   # add --icons <folder> to embed the two pictures (see below)
$P $C/fig_item_rates.py --rows $N/havecracks_rowtotals_m.csv --fbi $D/latent2011/fbi_testresponses.txt --derm-data $D/kurvers2016/pnas.1601827113.sd01.xlsx --pools pools_summary.csv --twoway twoway_r1.csv --derm derm_r1.csv --nde nde_r1.csv --out ../figs/fig_item_rates --log fig_item_rates.log
$P $C/fig2_rho_pools.py --twoway twoway_r1.csv --ndetwoway nde_twoway_r1.csv --review review_updates.csv --spencer $N/spencer1996_table8.csv --derm derm_r1.csv --pools pools_summary.csv --nde nde_r1.csv --pooled level_pooled.csv --out ../figs/fig2_rho_pools
$P $C/fig3_item_person.py --twoway twoway_r1.csv --ndetwoway nde_twoway_r1.csv --derm derm_r1.csv --out ../figs/fig3_item_person
$P $C/fig4_size.py --review review_updates.csv --out ../figs/fig4_size
$P $C/fig4_size.py --panel b --mix mix_r1.csv --out ../figs/figS1_sizemix
$P $C/fig7_contrasts.py --panel a --policy policy_r1.csv --policy-twoway policy_twoway.csv --out ../figs/fig7_contrasts
$P $C/fig7_contrasts.py --panel b --selfcheck selfcheck_r1.csv --published published_r1.csv --out ../figs/figS3_sameperson
$P $C/fig7_contrasts.py --panel c --pairs nde_pairs.csv --out ../figs/figS2_cross
$P $C/fig5_checks.py --panel a --review review_updates.csv --chain-twoway chain_twoway.csv --nde-extra nde_twoway_extra.csv --derm derm_r1.csv --out ../figs/fig5_checks
$P $C/fig5_checks.py --panel b --review review_updates.csv --chain-twoway chain_twoway.csv --nde-extra nde_twoway_extra.csv --derm derm_r1.csv --out ../figs/figS4_chain
$P $C/fig6_rho_vs_p.py --twoway twoway_r1.csv --nde nde_r1.csv --review review_updates.csv --derm derm_r1.csv --pools pools_summary.csv --lowp published_lowp.csv --published published_r1.csv --sacada sacada_r1.csv --handwriting handwriting_r1.csv --out ../figs/fig6_rho_vs_p
$UV python -I $C/make_tables.py --spike . --out ../tables
```

The fingerprint and the skin lesion in Figure 1 are third-party icon pictures (`fingerprint.png`, `irritation.png`) and are not part of this package. Without `--icons`, `fig1_overview.py` leaves the two pictures out and draws the rest of the figure unchanged.

### 5.4 Checks

Most scripts compare their output with independent computations or with stored reference files passed as `--ref-*` and print OK or BAD lines in their log; most of them exit with a non-zero status when a check fails. With the environment of Section 5.1 and single-threaded BLAS, `r1_nde.py`, `r1_decomp.py`, `r1_psa_example.py`, `r1_pools_summary.py`, `r1_level_score.py`, `r1_level_pooled.py`, `r1_published_lowp.py` and `r1_handwriting.py` of this package, run on the result files of the other scripts, reproduced the result files used for the paper byte for byte. `r1_nde.py` also reproduced `data/nde/havecracks_teardown_join.csv`, and `make_tables.py` reproduced the 17 table files. `r1_review_updates.py` reproduced every number; two of its free-text `note` fields are worded differently. All figure commands were run with matplotlib 3.11.2.

### 5.5 Inputs from earlier steps

- `data/derived/nde_margins_r1.csv` and `data/derived/matrix_check.csv` are results of steps whose inputs are not part of this package (Section 1.3); they are included as files.
- `numbers_map.py` also holds entries for numbers of the paper's text that read files not included here (for example the two separate entries of the teardown table); these entries are not used by any script of this package.
