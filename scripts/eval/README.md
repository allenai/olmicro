# Evaluation

Evaluate an Olmicro model (any branch: `main` or `stage<k>-step<7 digits>`). Details, settings and
tested results: [`docs/evaluation.md`](../../docs/evaluation.md).

| | Harness | Backends | Environment |
|---|---|---|---|
| [`olmo_eval/`](olmo_eval) | [olmo-eval](https://github.com/allenai/olmo-eval), pinned commit: the harness of the released evals | vLLM + plugin | olmo-eval's own uv environment, set up by `run.py` |

## olmo-eval

```bash
# default bundles (gen_mc, math) of olmo_eval/suite.yaml on the final 1.4B
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-1.4b-base
# one bundle on an intermediate checkpoint
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-1.4b-base --revision stage1-step0100000 --bundles easy
# single tasks, first 50 instances each; --dry-run prints the olmo-eval commands
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-275m-base -t arc_easy:mc:olmo3base -t hellaswag:rc:olmo3base --limit 50
```

`run.py` clones olmo-eval at the commit in `suite.yaml` into `~/.cache/olmicro/olmo-eval` (`--olmo-eval-dir`),
creates its environment, installs this repo's plugins into it, and runs one `olmo-eval run` per bundle. Results
land in `results/olmo-eval/<model>/<revision>/<bundle>/`.

