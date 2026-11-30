# Paper

Manuscript for "What Helps Language Models Predict Human Beliefs:
Demographics or Prior Stances?" (Journal of Computational Social Science,
JCSO-D-26-00070).

## Layout

```
paper/
├── current/          working manuscript (the JCSO revision in progress)
└── 01292026_jcso/    manuscript as submitted to JCSO; do not edit
```

`current/` is where edits happen. Each submitted version is archived as a
dated copy of `current/` (`<date>_<venue>`) and left unchanged, so the
revision can be compared against it. The submitted version is also tagged
`jcso-submitted` in git.

## Inside a manuscript folder

| File or folder | Contents |
| --- | --- |
| `main.tex` | Main text. Includes `supp.tex` at the end. |
| `supp.tex` | Supplementary material (Figure S1, Tables S1-S4, system message). |
| `main.bib` | Bibliography (biblatex with biber). |
| `Figures/` | Figure PDFs used by `main.tex` and `supp.tex`. |
| `tables/` | Generated table bodies, read with `\input` (`current/` only). |
| `Cover Letter/` | Cover letter for the initial submission. |
| `Makefile`, `latexmkrc` | Build files. |

Build with `make` (or `latexmk -pdf main.tex`) inside the folder. Build
outputs are git-ignored.

## Where figures and tables come from

Figures and tables are generated from the per-row results by scripts in
`models/`, written to `results/figures/` or `results/tables/`, and then
copied into `current/Figures/` or `current/tables/`.

| Manuscript item | Source |
| --- | --- |
| Figure 1 (beliefs per user) | `models/generate_figs/belief_cdf_figs.py` |
| Figures 2-3 (macro F1 by category) | `models/generate_figs/category_dotplot_fig.py`, combined with figquilt using `models/generate_figs/layouts/fig2_*.yaml` and `fig3_*.yaml` |
| Figure 4 (gains between conditions) | `models/generate_figs/ablation_significance_fig.py`, combined with `models/generate_figs/layouts/fig4_condition_gains.yaml` |
| Figure S1 (F1 by number of context beliefs) | `models/generate_figs/f1_vs_context_bels_models_fig.py` |
| Tables S3-S4 (accuracy) | `models/generate_tables/accuracy_tables.py` |

Tables 2 and 4 and Tables S1-S2 are written by hand in the `.tex` files.
Each layout file gives its figquilt build command in a header comment.
