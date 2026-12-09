# Deliverable 3: reports

| File | What it is |
|---|---|
| `visual_report.pdf` | The visual report (6 pages, about 1,950 words of text and captions; 2,441 including the text inside the figures) |
| `technical_report.pdf` | The technical report: data preparation, methods, parameter choices, sensitivity analysis, qubit profiles (PCA and k-means), implementation (9 pages) |
| `analysis.py` | All computations behind both reports (stability, clustering test, glitch detection, PCA and k-means of qubit profiles) |
| `make_figures.py` | Draws every figure (`figures/`, 8 figures), writes the tables of the technical report (`tables/`) and every number quoted in the text (`key_numbers.txt`) |
| `visual_report.tex`, `technical_report.tex`, `style.tex` | LaTeX sources; `style.tex` is the shared layout |
| `build.sh` | Rebuilds the figures, the tables and both PDFs |

## Rebuilding

The reports start from the cleaned data written by `summarize_ibm.py`, so run the analysis
once first (from the repository root):

```bash
./run.sh setup
./run.sh analyze
```

Then build the reports (needs a LaTeX installation with `latexmk`, e.g. TeX Live):

```bash
report/build.sh
```

`make_figures.py` alone takes about 25 seconds. The permutation tests use fixed random seeds,
so every number is reproduced exactly.

## Glitch definition

The reports use the glitch definition of the main branch (`summarize_ibm.py` and
`prepare_dashboard_data.py`): value divided by the chip median of the same snapshot, compared
with the rolling median of the previous 14 snapshots; robust z > 5 and a change of more than
30 % (T1, T2) or a factor of 2 (readout error, on the log scale). `analysis.py` re-implements it
in vectorised form so that the sensitivity analysis runs quickly; it gives the same events for
every qubit and metric.
