# Evaluation

Evaluate an Olmicro model (any branch: `main` or `stage<k>-step<7 digits>`). Details, settings and
tested results: [`docs/evaluation.md`](../../docs/evaluation.md).

[`olmo_eval/`](olmo_eval) runs [olmo-eval](https://github.com/allenai/olmo-eval) on vLLM with this repo's plugins,
pinned per bundle to the commits of the released evals, from olmo-eval's own uv environment (set up by `run.py`).

## olmo-eval

```bash
# default bundles (qa_likelihood, qa_generation, math) of olmo_eval/suite.yaml on the final 1.4B
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-1.4b-base
# long-context bundles on the long-context stage's final checkpoint
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-1.4b-base --revision stage3-step0023842 --bundles ruler helmet
# single tasks, first 50 instances each; --dry-run prints the olmo-eval commands
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-275m-base -t arc_easy:mc:olmo3base -t hellaswag:rc:olmo3base --limit 50
```

`run.py` clones olmo-eval at each bundle's commit in `suite.yaml` into `~/.cache/olmicro/olmo-eval/<commit[:12]>`
(`--olmo-eval-dir` sets the parent), creates its environment, installs this repo's plugins into it, and runs one
`olmo-eval run` per bundle. Results land in `results/olmo-eval/<model>/<revision>/<bundle>/`.

