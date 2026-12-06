#!/usr/bin/env bash
# Rebuild the figures, tables and both PDF reports.
# Needs: the outputs of summarize_ibm.py (./run.sh analyze) and a LaTeX installation (latexmk).
set -euo pipefail
cd "$(dirname "$0")"
PY=../.venv/bin/python3
[ -x "$PY" ] || PY=python3
"$PY" make_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error visual_report.tex technical_report.tex
latexmk -c visual_report.tex technical_report.tex      # remove auxiliary files, keep the PDFs
echo "Done: report/visual_report.pdf, report/technical_report.pdf"
