#!/usr/bin/env bash
# Build the paper and the arXiv upload package.
#   ./build_arxiv.sh            -> main.pdf and arxiv_submission.tar.gz
# Needs pdflatex + bibtex (TeX Live) or tectonic. Figures must exist (python make_figures.py).
set -euo pipefail
cd "$(dirname "$0")"

if command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
elif command -v pdflatex >/dev/null 2>&1; then
  pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
elif command -v tectonic >/dev/null 2>&1; then
  tectonic --keep-intermediates main.tex
else
  echo "No LaTeX found: install TeX Live (pdflatex, bibtex) or tectonic." >&2; exit 1
fi
test -f main.bbl || { echo "main.bbl missing (BibTeX did not run)" >&2; exit 1; }

# arXiv package: tex (comments stripped, arXiv publishes the source) + bbl + used figures only
rm -rf build/arxiv && mkdir -p build/arxiv/figures
python3 - <<'PY'
import re
src = open("main.tex").read()
out = []
for line in src.splitlines():
    if line.lstrip().startswith("%"):
        continue                                   # drop full-line comments
    out.append(re.sub(r"(?<!\\)%.*$", "%", line))  # drop trailing comments, keep line joins
# arXiv compiles with pdfLaTeX; \pdfoutput=1 in the first lines makes it produce PDF directly
open("build/arxiv/main.tex", "w").write("\\pdfoutput=1\n" + "\n".join(out) + "\n")
figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", src)
open("build/figures.txt", "w").write("\n".join(figs) + "\n")
PY
while read -r f; do cp "$f" "build/arxiv/$f"; done < build/figures.txt
cp main.bbl references.bib build/arxiv/
tar -czf arxiv_submission.tar.gz -C build/arxiv .
echo "Package contents:"; tar -tzf arxiv_submission.tar.gz
du -h arxiv_submission.tar.gz
