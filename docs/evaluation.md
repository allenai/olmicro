# Evaluation

The released Olmicro evaluations were run with [olmo-eval](https://github.com/allenai/olmo-eval) on vLLM.
[`scripts/eval/olmo_eval/`](../scripts/eval/olmo_eval) reproduces that setup: the same olmo-eval commit, task
bundles and vLLM settings. It evaluates any branch of a model repo (`main` or `stage<k>-step<7 digits>`) or a local directory converted with
[`convert_olmo_core_to_hf.py`](inference.md#converting-olmo-core-checkpoints).

## Settings that change the numbers

| Setting | Value | |
|---|---|---|
| vLLM `mamba_ssm_cache_dtype` | `float32` | Gated DeltaNet recurrent state in fp32, as in training and transformers. vLLM's default (bf16) changes scores silently. The template sets it. |
| dtype | `bfloat16` | the weights' dtype |
| vLLM `attention_backend` | `FLASH_ATTN` | as in the released evals |
| tokenizer | the model repo's | OLMo 3 tokenizer, no BOS token (see [inference](inference.md#tokenizer)) |

vLLM and transformers agree on the next token at 98.6% (275M) to 98.9% (2.7B) of positions and on the loss to
2e-4 ([V7](verification.md), [parity](inference.md#vllm)), so the two backends give the same scores up to noise,
not always bit for bit.

## olmo-eval

```bash
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-1.4b-base                    # default bundles: gen_mc, math
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-1.4b-base --revision stage1-step0100000 --bundles easy
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-275m-base -t arc_easy:mc:olmo3base --limit 50
uv run scripts/eval/olmo_eval/run.py allenai/olmicro-275m-base --bundles code --dry-run   # print the commands
```

**Environment.** olmo-eval runs from its own uv environment, never this repo's (its lock pins vLLM 0.19.1 on
torch 2.10, this repo pins vLLM 0.25 on torch 2.11). On the first run `run.py`:

1. clones olmo-eval at the commit in [`suite.yaml`](../scripts/eval/olmo_eval/suite.yaml)
   (`c7f14f79`) into `~/.cache/olmicro/olmo-eval` (`--olmo-eval-dir`);
2. creates its environment with `uv sync --frozen --python 3.12` (uv may otherwise pick Python 3.14, on which
   numba, a vLLM 0.19.1 dependency, does not install);
3. installs this checkout's `transformers_plugin` and `vllm_plugin` into it. The plugins need transformers >= 5.12
   and olmo-eval's lock has 5.7.0, so this step also installs transformers 5.12.1 (the version the HF checkpoints
   were converted with); nothing else changes. Because of that, the eval commands use `uv run --no-sync`: a plain
   `uv run` would re-sync the environment back to the lock and drop the plugins.

The plugins are reinstalled from this checkout on every run. olmo-eval's own `provider.dependencies` setting
installs packages only for its cluster launcher, not for local `olmo-eval run`.

**Bundles** (`suite.yaml`; the task lists of each suite: `uv run --no-sync --project ~/.cache/olmicro/olmo-eval
olmo-eval suite inspect <suite>`):

| Bundle | olmo-eval tasks / suites | Notes |
|---|---|---|
| `gen_mc` (default) | `olmobase:gen`, `olmobase:mcqa_non_stem`, `olmobase:mcqa_stem` | generation (HellaSwag, LAMBADA, DROP, SQuAD, CoQA, ...) and multiple choice (ARC, MMLU, MedMCQA, SciQ, ...) |
| `mcqa` | `olmobase:mcqa_non_stem`, `olmobase:mcqa_stem` | the multiple-choice part of `gen_mc` |
| `math` (default) | `olmobase:math` | GSM8K, GSM-Symbolic, Minerva MATH |
| `easy` | `c4_10k:ppl`, `olmobase:easy:{qa:rc,qa:bpb,math:bpb,code:bpb}`, `code_fresh:bpb` | perplexity and bits-per-byte suites, informative early in training |
| `math_bpb`, `c4_100k` | `olmobase:easy:math:bpb`; `c4_100k:ppl` | |
| `lc` | `ruler_all__{4096,...,131072}` | RULER, 4k to 128k tokens; `run.py` sets `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` for the lengths past 64k |
| `code` | `olmobase:code:v2`, `olmobase:code_fim` | runs generated code in [Modal](https://modal.com) sandboxes: needs a Modal account (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`) |

`num_gpus` in `suite.yaml` is the number of vLLM instances (one per GPU, data parallel) the released evals used;
`run.py` caps it at the number of visible GPUs (`--num-gpus` overrides). It changes speed, not scores.

Each bundle writes metrics, per-instance predictions and requests under
`results/olmo-eval/<model>/<revision>/<bundle>/` (`--output-dir`). `-o key=value` adds a harness override, e.g.
`-o provider.max_model_len=8192`; `--limit N` evaluates the first N instances of each task (for testing only).

## What was tested

Smoke tests of the template on one B300 GPU (CUDA 13.1 driver), 2026-11-24, `allenai/olmicro-275m-base@main`.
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
