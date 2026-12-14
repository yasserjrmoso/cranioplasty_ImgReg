# Paper: arXiv preprint

*Registration-Based Detection of Craniectomy Defects and Patient-Specific Cranioplasty Implant
Design from Pre- and Post-operative CT*

| File | Purpose |
|---|---|
| `main.tex` | Paper source (LaTeX, `article` class, pdfLaTeX-compatible) |
| `references.bib` | Bibliography (natbib, `unsrtnat` style) |
| `figures/` | All figures (synthetic phantom only, no patient images) |
| `make_figures.py` | Regenerates `figures/` from the code (`python paper/make_figures.py`) |
| `build_arxiv.sh` | Compiles `main.pdf` and builds `arxiv_submission.tar.gz` |
| `abstract_arxiv.txt` | Plain-text abstract for the arXiv form (1755 / 1920 characters) |
| `main.pdf` | Compiled paper |

## Rebuild

```bash
python paper/make_figures.py      # optional: regenerate all figures (~1 min)
cd paper && ./build_arxiv.sh      # needs TeX Live (pdflatex + bibtex) or tectonic
```

`arxiv_submission.tar.gz` contains `main.tex` (comments stripped, `\pdfoutput=1` added),
`main.bbl`, `references.bib` and only the figures the paper uses. It is tested to compile from
a clean folder. arXiv uses the `.bbl` file and does not run BibTeX, so rebuild the package after
any change to the references.

## Before submitting: required edits in `main.tex`

1. **Authors and affiliations.** Done (Soliman, Kürtül, Naser, Maier-Hein, Fischer). Confirm affiliations and the
   author order with the co-authors.
2. **Ethics statement.** A general statement is included (no patient data published, aggregate
   measurements only, all figures synthetic). Add an approval reference if your institution
   requires one.
3. **Acknowledgements.** Removed.
4. **Code link.** The paper points to `https://github.com/yasserjrmoso/cranioplasty_ImgReg`.
   Make sure the repository is public, and consider tagging the version used (e.g. `v1.0`).
5. **Check the facts once more:** the clinical-case description (§3.2) and the bone-flap
   caveat (it is used only as a volume reference because its pairing could not be confirmed from
   metadata).

Then run `./build_arxiv.sh` again.

## arXiv submission form

| Field | Suggested value |
|---|---|
| Authors | Mouhammed Soliman, Oguzhan Kürtül, Paul Naser, Klaus Maier-Hein, Maximilian Fischer |
| Title | Registration-Based Detection of Craniectomy Defects and Patient-Specific Cranioplasty Implant Design from Pre- and Post-operative CT |
| Abstract | contents of `abstract_arxiv.txt` |
| Primary category | `eess.IV` (Image and Video Processing) |
| Cross-lists | `cs.CV` (Computer Vision), optionally `physics.med-ph` |
| Comments | `14 pages, 8 figures, 4 tables. Code: https://github.com/yasserjrmoso/cranioplasty_ImgReg` |
| License | your choice, e.g. CC BY 4.0 (most permissive) or the arXiv non-exclusive licence |
| Upload | `arxiv_submission.tar.gz` |

First-time submitters to a category may need an **endorsement** from an established arXiv
author in that category.
