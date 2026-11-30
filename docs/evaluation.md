# Evaluation

The released Olmicro evaluations were run with [olmo-eval](https://github.com/allenai/olmo-eval) on vLLM.
[`scripts/eval/olmo_eval/`](../scripts/eval/olmo_eval) reproduces that setup: the same olmo-eval commits, task
bundles and vLLM settings, as the released runs launched them. It evaluates any branch of a model repo (`main` or `stage<k>-step<7 digits>`) or a local directory converted with
[`convert_olmo_core_to_hf.py`](inference.md#converting-olmo-core-checkpoints).

## Settings that change the numbers

| Setting | Value | |
|---|---|---|
| vLLM `mamba_ssm_cache_dtype` | `float32` | Gated DeltaNet recurrent state in fp32, as in training and transformers. vLLM's default (bf16) changes scores silently. The template sets it. |
| dtype | `bfloat16` | the weights' dtype |
| vLLM `attention_backend` | `FLASH_ATTN` | as in the released evals |
| tokenizer | the model repo's | Olmo 3 tokenizer, no BOS token (see [inference](inference.md#tokenizer)) |
| vLLM `max_model_len` (long-context bundles) | `262144` | twice the longest task (128k), with `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`: a prompt that tokenizes past its nominal length runs instead of being cut or rejected. `suite.yaml` sets it on `ruler`, `helmet`, `helmet_cite` and `state_bench_v2`; `run.py` sets the variable. |

vLLM and transformers agree on the next token at 98.6% (275M) to 98.9% (2.7B) of positions and on the loss to
2e-4 (`scripts/verify/check_conversion_parity.py` on the [`testing`](https://github.com/allenai/olmicro/tree/testing)
branch), so the two backends give the same scores up to noise, not always bit for bit.

## olmo-eval

```bash
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-1.4b-base      # default bundles: qa_likelihood, qa_generation, math
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-1.4b-base --revision stage3-step0023842 --bundles ruler helmet
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-275m-base -t arc_easy:mc:olmo3base --limit 50
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-275m-base --bundles code --dry-run   # print the commands
```

**Environment.** olmo-eval runs from its own uv environment, never this repo's (its lock pins vLLM 0.19.1 on
torch 2.10, this repo pins vLLM 0.25 on torch 2.11). Each bundle runs at the olmo-eval commit its released evals
ran ([`suite.yaml`](../scripts/eval/olmo_eval/suite.yaml): the bundle's `commit`, else `olmo_eval.commit`):

| Bundles | olmo-eval commit |
|---|---|
| `qa_likelihood`, `qa_generation`, `math`, `ruler`, `helmet`, `helmet_cite` | `d6d82fa9` |
| `state_bench_v2` | `e21cc26c` |
| `code` | `43ce7181` |
| `code_fim` | `0fcb168f` |

All four lock the same stack (vLLM 0.19.1, torch 2.10, transformers 5.12.1). On first use of a commit `run.py`:

1. clones olmo-eval at that commit into `~/.cache/olmicro/olmo-eval/<commit[:12]>` (`--olmo-eval-dir` sets the
   parent directory);
2. creates its environment with `uv sync --frozen --python 3.12` (uv may otherwise pick Python 3.14, on which
   numba, a vLLM 0.19.1 dependency, does not install);
3. installs this checkout's `transformers_plugin` and `vllm_plugin` into it, the vLLM plugin with `--no-deps` so
   olmo-eval's vLLM 0.19.1 stays (the plugin declares this repo's 0.25). The eval commands use
   `uv run --no-sync`: a plain `uv run` would re-sync the environment back to the lock and drop the plugins.

The plugins are reinstalled from this checkout on every run. olmo-eval's own `provider.dependencies` setting
installs packages only for its cluster launcher, not for local `olmo-eval run`.

**Bundles** (`suite.yaml`; the task lists of each suite: `uv run --no-sync --project
~/.cache/olmicro/olmo-eval/<commit[:12]> olmo-eval suite inspect <suite>`):

| Bundle | olmo-eval tasks / suites | Notes |
|---|---|---|
| `qa_likelihood` (default) | `olmobase:mcqa_stem:v3`, `olmobase:mcqa_non_stem:v3`, `hellaswag:rc:olmo3base`, `lambada:olmo3base`, `winogrande:rc:olmo3base`, `basic_skills:rc:olmo3base` | multiple choice (ARC, MMLU, MedMCQA, SciQ, ...) and likelihood-scored QA |
| `qa_generation` (default) | `{drop,jeopardy,naturalqs,squad,coqa}:gen:olmo3base` | generative QA |
| `math` (default) | `olmobase:math:v3` | GSM8K, GSM-Symbolic, Minerva MATH |
| `code` | `olmobase:code:v4` | HumanEval, MBPP, MultiPL-E, BigCodeBench, DS-1000, LeetCode; runs generated code in [Modal](https://modal.com) sandboxes: needs a Modal account (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`) |
| `code_fim` | `olmobase:code_fim` | fill-in-the-middle; Modal sandboxes as for `code` |
| `ruler` | `ruler_all_v2__{4096,...,131072}` | RULER, 4k to 128k tokens |
| `helmet` | `helmet_{recall,rag,rerank,longqa,summ,icl}__{4096,...,131072}:base_v2` | HELMET, 4k to 128k tokens |
| `helmet_cite` | `helmet_cite__{4096,...,131072}:base_v2` | HELMET's citation tasks, on the `helmet` harness: it serves ALCE's AutoAIS NLI scorer on one more GPU, so it needs two |
| `state_bench_v2` | `state_bench_v2:tokens_{under_2k,4k,...,128k}` | StateBench v2, under 2k to 128k tokens |

`num_gpus` in `suite.yaml` is the number of vLLM instances (one per GPU, data parallel) the released evals used;
`run.py` caps it at the number of visible GPUs (`--num-gpus` overrides). It changes speed, not scores.

Each bundle writes metrics, per-instance predictions and requests under
`results/olmo-eval/<model>/<revision>/<bundle>/` (`--output-dir`). `-o key=value` adds a harness override, e.g.
`-o provider.max_model_len=8192`; `--limit N` evaluates the first N instances of each task (for testing only).

## What was tested

Smoke tests of the template on one B300 GPU (CUDA 13.1 driver), 2026-11-24, `allenai/olmicro-275m-base@main`, at
the template's earlier single olmo-eval pin (`c7f14f79`, the same vLLM, torch and plugins); not yet re-run at the
per-bundle commits above.
They evaluate only the first 20 instances of each task, so the scores have error bars of about +-0.11 and are not
results; they show that the template loads the model and scores sensibly.

| Template | Stack | Task (instances) | Score |
|---|---|---|---|
| `olmo_eval/run.py -t ... --limit 20` | olmo-eval `c7f14f79`, vLLM 0.19.1, torch 2.10, transformers 5.12.1 + plugins | `hellaswag:rc:olmo3base` (20) | accuracy 0.60 |
| | | `arc_easy:mc:olmo3base` (20) | accuracy 0.45 |

Not tested here: full bundles, the `code` bundle (needs Modal), and multi-GPU runs.

Notes from these runs:

- The first run of each stack spends a few minutes compiling and autotuning Triton kernels; later runs reuse the
  caches.
- On a GPU shared with other jobs, vLLM's start-up memory profiling can fail when another process frees memory
  meanwhile (`Error in memory profiling`); starting again works.
