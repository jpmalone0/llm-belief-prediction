# What Helps Language Models Predict Human Beliefs: Demographics or Prior Stances?

Code and manuscript for the paper ([arXiv:2511.18616](https://arxiv.org/abs/2511.18616)).

```
data/       train/test split of Debate.org beliefs
libs/       shared code: metrics, baseline, bootstrap, result loading, figure style
models/     prediction, result aggregation, and figure and table scripts
workflow/   Snakemake pipeline that runs the LLM predictions
results/    figures and tables
paper/      manuscript
```

Set up the environment with `uv sync`.
