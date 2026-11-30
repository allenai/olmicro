<img src="docs/assets/olmicro-banner.png" alt="Olmicro" width="600">

# Olmicro

Olmicro is a fully open, controlled suite of five base language models from Ai2, from 275M to 2.7B parameters,
built as a modern, accessible testbed for language modeling research. All five share one architecture, one data
mix and one recipe. The architecture is a hybrid that interleaves Gated DeltaNet and full-attention layers at a
4:1 ratio, with no positional encoding. Each model is pretrained on 2,000 tokens per non-embedding parameter,
about 100 times the Chinchilla-optimal count, and then trained on a further 100B tokens of mid-training and 100B
tokens of long-context extension to 64k tokens. Across sizes, Olmicro performs competitively with similarly sized
open models while using less training compute than most of them.

This repository has the code to train, resume, evaluate, convert and run the Olmicro models. For the architecture,
hyperparameters and evaluations, see the [tech report](https://allenai.org/papers/olmicro).

**[Paper](https://allenai.org/papers/olmicro) · [Models](https://huggingface.co/collections/allenai/olmicro-6afa148b120d5e7cae0286e1) ·
[Evaluations](https://huggingface.co/buckets/allenai/olmicro-evaluations)**

## Models

Five base models, three training stages each, 1,707 checkpoints in all
([collection](https://huggingface.co/collections/allenai/olmicro-6afa148b120d5e7cae0286e1),
[details](docs/main-suite.md)).

| Model | Hugging Face weights (every checkpoint a branch) | Olmo-core training checkpoints (with optimizer state) |
|---|---|---|
| Olmicro 275M | [allenai/olmicro-275m-base](https://huggingface.co/allenai/olmicro-275m-base) | [allenai/olmicro-275m-base](https://huggingface.co/buckets/allenai/olmicro-275m-base) (bucket) |
| Olmicro 450M | [allenai/olmicro-450m-base](https://huggingface.co/allenai/olmicro-450m-base) | [allenai/olmicro-450m-base](https://huggingface.co/buckets/allenai/olmicro-450m-base) (bucket) |
| Olmicro 810M | [allenai/olmicro-810m-base](https://huggingface.co/allenai/olmicro-810m-base) | [allenai/olmicro-810m-base](https://huggingface.co/buckets/allenai/olmicro-810m-base) (bucket) |
| Olmicro 1.4B | [allenai/olmicro-1.4b-base](https://huggingface.co/allenai/olmicro-1.4b-base) | [allenai/olmicro-1.4b-base](https://huggingface.co/buckets/allenai/olmicro-1.4b-base) (bucket) |
| Olmicro 2.7B | [allenai/olmicro-2.7b-base](https://huggingface.co/allenai/olmicro-2.7b-base) | [allenai/olmicro-2.7b-base](https://huggingface.co/buckets/allenai/olmicro-2.7b-base) (bucket) |

Every checkpoint is a branch of the model repo, `stage<k>-step<7-digit step>` (1 = pretraining, 2 = mid-training,
3 = long-context extension), and a folder of the bucket, `stage<k>/checkpoints/step<7-digit step>/`. `main` is the final
long-context extension checkpoint.

## Quickstart

**Inference with transformers** (no install from this repo needed):

```bash
pip install torch "transformers>=5.12,<5.16" "flash-linear-attention==0.5.2"
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "allenai/olmicro-1.4b-base"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
inputs = tok("The capital of France is", return_tensors="pt").to("cuda")
print(tok.decode(model.generate(**inputs, max_new_tokens=20)[0]))
```

Pass `revision="stage1-step0100000"` (any branch name) to `from_pretrained` to load an intermediate checkpoint.
`flash-linear-attention` provides the fast Gated DeltaNet kernels; without it, the model falls back to a much slower
PyTorch path.

**Everything else** uses this repo's environment ([uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/allenai/olmicro && cd olmicro
uv sync     # training, resume, transformers inference, conversion, verification
```

`uv sync` installs only what those need. Everything else is optional; install it into the same environment when
you need it, with `uv pip install --python .venv/bin/python ...` as below. `--python` makes sure the package lands in
this repo's `.venv` (with `UV_PROJECT_ENVIRONMENT` set, point it at that environment instead); without it,
`uv pip install` can fall back to the first Python on `PATH`. A later plain `uv sync` removes these packages again;
`uv sync --inexact` keeps them.

| Optional piece | For | Install |
|---|---|---|
| vLLM 0.25 + [`plugins/vllm_plugin`](plugins/vllm_plugin) | vLLM inference, V7's `vllm` backend | `uv pip install --python .venv/bin/python ./plugins/vllm_plugin` |
| FlashAttention 4 | the attention kernel of the B200/B300 runs (otherwise torch SDPA; numerics only) | `uv pip install --python .venv/bin/python "flash-attn-4[cu13]==4.0.0b19" "quack-kernels==0.5.3"` (the quack pin is needed: newer quack-kernels crash the FA4 backward pass) |
| ai2-olmo-eval | in-loop downstream evals during training (`--downstream-evals`) | `uv pip install --python .venv/bin/python ai2-olmo-eval==0.9.0` |
| wandb | W&B logging during training (`--wandb-project`) | `uv pip install --python .venv/bin/python "wandb<0.29"` (0.29+ fails at the end of every run with olmo-core 2.6.0) |
| pyarrow | V7 parity check on its default input (WikiText-103) | `uv pip install --python .venv/bin/python pyarrow` |

olmo-eval (the released evals' harness) runs from its own environment, which `scripts/eval/olmo_eval/run.py` sets
up; it needs nothing from this list.

| Task | Command | Docs |
|---|---|---|
| vLLM inference (after installing the vLLM plugin) | `uv run scripts/inference/vllm_generate.py allenai/olmicro-1.4b-base "The capital of France is"` | [inference](docs/inference.md) |
| Download an olmo-core checkpoint | `uv run scripts/download_checkpoint.py --size 1.4b --stage 1 --step final --out ckpts/1.4b-s1` | [main suite](docs/main-suite.md) |
| Train from scratch (public data) | `uv run torchrun --nproc-per-node=8 scripts/train/pretrain.py --size 275m --save-folder runs/275m` | [training](docs/training.md) |
| Next stage / resume | `... scripts/train/midtrain.py --size 275m --load-path ckpts/275m-s1-final ...` | [training](docs/training.md) |
| Evaluate with olmo-eval, the released evals' harness | `uv run scripts/eval/olmo_eval/run.py allenai/olmicro-1.4b-base` | [evaluation](docs/evaluation.md) |
| Convert olmo-core -> HF | `uv run scripts/convert/convert_olmo_core_to_hf.py ...` | [inference](docs/inference.md) |
| Check the recipe reproduces the release | `uv run scripts/verify/check_config.py` and friends | [verification](docs/verification.md) |
| How each run was produced (commits, hardware, restarts) | – | [provenance](docs/provenance.md) |

## Training data and reproducibility

All training data is read from the public mirror `https://olmo-data.org` (no credentials needed). The training
data is licensed under ODC-BY 1.0. It is intended for research and educational use in accordance with
[Ai2's Responsible Use Guidelines](https://allenai.org/responsible-use).

- **Pretraining is reproducible from public data:** the same data in the same order, and the same hyperparameters
  and seeds. Resuming from a released checkpoint matches the logged loss to about 1e-4 over the first steps.
  Results are not bitwise identical across GPU types, attention kernels or GPU counts. From scratch, the initial
  weights depend on the GPU type and sharding, so they match in distribution rather than bit for bit.
- **Midtraining and long-context extension are work in progress.**
  - **Midtraining** runs on Olmo Hybrid's public midtraining data, which for 275m, 450m and 2.7b is exactly the
    data our runs used (fingerprints match). For 810m and 1.4b, 0.18% of the tokens differ.
  - **Long-context extension** runs on Olmo Hybrid's public long-context mix (a different sample from our runs);
    the exact data is being uploaded.
  - Released checkpoints for every stage can be downloaded now.

Details: [training](docs/training.md#setup) and [verification](docs/verification.md).

## Repository layout

```
src/olmicro/        recipes (per size x stage hyperparameters), model and data configs, checkpoint helpers
scripts/train/      pretrain.py, midtrain.py, long_context.py (torchrun; --dry-run prints the full config)
scripts/eval/       olmo-eval template (the released evals' setup)
scripts/inference/  transformers and vLLM generation
scripts/convert/    olmo-core -> transformers checkpoint conversion
scripts/verify/     reproduction checks against the released checkpoints and training logs
plugins/            transformers and vLLM plugins (see below)
checkpoints/        CSV index of every released checkpoint
docs/               main suite, training, provenance, evaluation, inference, verification
```

## Plugins

The models use the `olmicro` architecture, which is not in transformers or vLLM yet. Until it is:

- **transformers**: each model repo ships its modeling code, so `trust_remote_code=True` is enough.
  [`plugins/transformers_plugin`](plugins/transformers_plugin) registers the same code with the `Auto*` classes
  and holds the olmo-core -> HF weight converter.
- **vLLM**: [`plugins/vllm_plugin`](plugins/vllm_plugin) registers the architecture with stock vLLM. It is a
  standalone package, not part of `uv sync`: `uv pip install --python .venv/bin/python ./plugins/vllm_plugin` adds it and vLLM 0.25 (the
  vLLM line built on torch 2.11, so it shares this environment with training). It also needs
  `transformers_plugin`, which `uv sync` already installs; elsewhere, install both at the same git ref (see its
  README).

Both are bridges: once upstream support lands, the plugins (and their class names) will change.

## Training stack

olmo-core 2.6.0, PyTorch 2.11, flash-linear-attention 0.5.2 (pinned in `uv.lock`). The released runs used
FlashAttention 3 or 4 depending on the GPU; the recipes pick the installed attention kernel for your GPU and fall
back to PyTorch SDPA (numerics differ slightly, the model does not). The released runs also ran in-loop downstream
evals and logged to W&B; both are opt-in here (`--downstream-evals`, `--wandb-project`).

## License

The code is licensed under Apache 2.0 (see [LICENSE](LICENSE)); third-party components are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The Olmicro models are licensed under Apache 2.0. They are
intended for research and educational use in accordance with
[Ai2's Responsible Use Guidelines](https://allenai.org/responsible-use).

## Citation

```bibtex
@techreport{samaga2026olmicro,
  title       = {{Olmicro}: Scaling Down to Accelerate the Science of Language Models},
  author      = {Yashas Samaga and Saumya Malik and Malia Morgan and Jacob Morrison and Tyler Murray and Michael Noukhovitch and Jackson Petty and Noah A. Smith and William Merrill},
  institution = {Allen Institute for AI},
  year        = {2026},
  month       = nov,
  url         = {https://allenai.org/papers/olmicro}
}
```
