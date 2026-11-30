# Training Olmicro

`scripts/train/` has one script per stage. With their default flags they rebuild the configuration each
released run was launched with: same architecture, seeds and hyperparameters, and for pretraining the same data
in the same order (midtraining and long-context extension: see [Data](#setup)). [`scripts/verify/check_config.py`](../scripts/verify/check_config.py) checks that claim for
all 15 runs (see [Verifying the recipes](#verifying-the-recipes)).

| Stage | Script | Starts from | Data | Length |
|---|---|---|---|---|
| 1 pretrain | `pretrain.py` | random init | OLMo-mix-0925, 950 files | 100x Chinchilla (2,000 tokens per non-embedding parameter) |
| 2 midtrain | `midtrain.py` | stage 1 final, weights only | 61-source mixture | 100B tokens |
| 3 long-context extension | `long_context.py` | stage 2 final, weights only | 1,000 long-document files, 65,536-token sequences | 100B tokens |

The hyperparameters are one table, `RECIPES` in [`src/olmicro/recipes.py`](../src/olmicro/recipes.py); the
model is in [`src/olmicro/model.py`](../src/olmicro/model.py) and the data in
[`src/olmicro/data.py`](../src/olmicro/data.py).

## Setup

- `uv sync` installs the training stack: olmo-core 2.6.0, torch 2.11, flash-linear-attention 0.5.2,
  liger-kernel 0.6.4. FlashAttention 4, ai2-olmo-eval and wandb are optional (below); install them after
  `uv sync` with `uv pip install --python .venv/bin/python ...`, so they land in this repo's `.venv` (with
  `UV_PROJECT_ENVIRONMENT` set, point `--python` at that environment; without `--python`, `uv pip install` can
  fall back to the first Python on `PATH`). A later plain `uv sync` removes them again; `uv sync --inexact`
  keeps them.
- **Attention kernel.** `--attn-backend auto` (the default) uses FlashAttention 2 on sm80 GPUs (A100),
  3 on sm90 (H100) and 4 on sm100 (B200, B300) if that kernel is installed, and PyTorch SDPA (`torch`)
  otherwise. `uv pip install --python .venv/bin/python "flash-attn-4[cu13]==4.0.0b19" "quack-kernels==0.5.3"` installs FlashAttention 4;
  the quack-kernels pin is needed, because FlashAttention 4 b19 allows newer versions whose backward pass crashes
  at the first step (`quack.activation` has no `sub_packed_f32x2`). FlashAttention 3 has no
  wheel (build it from the `hopper/` directory of [flash-attention](https://github.com/Dao-AILab/flash-attention)).
  The kernel changes numerics, not the model or the data. An explicit `--attn-backend flash_*` needs that kernel
  installed; only `auto` falls back.
- **Data.** The token files are read from the public mirror `https://olmo-data.org` (the default `--data-root`;
  a copy with the same layout anywhere else works too). The training data is licensed under ODC-BY 1.0. It is
  intended for research and educational use in accordance with
  [Ai2's Responsible Use Guidelines](https://allenai.org/responsible-use). What each stage reads:

  | Stage | Public data | Same as the released runs? |
  |---|---|---|
  | 1 pretraining | OLMo-mix-0925-official, 950 files, 24 TB ([`pretrain.txt`](../src/olmicro/data_lists/pretrain.txt)) | **Yes**, every size: the same files in the same order, so the same data order (checked by fingerprint and by reproducing the loss step by step, see [verification](verification.md)) |
  | 2 midtraining | OLMo-midtraining-mix-0925-ingredient2-100B, Olmo Hybrid's midtraining data: 12,252 files, 100B tokens ([`midtrain.yaml`](../src/olmicro/data_lists/midtrain.yaml)) | **Yes** for 275m, 450m and 2.7b (fingerprints match). **No** for 810m and 1.4b: 0.18% of the tokens differ |
  | 3 long-context extension | OLMo-longmino-mix-0925, Olmo Hybrid's long-context mix: 1,000 files, 100B tokens | **No**: a different sample from our runs; the exact data is being uploaded |

  - **Pretraining is reproducible from public data:** the same data in the same order, and the same
    hyperparameters and seeds. Resuming from a released checkpoint matches the logged loss to about 1e-4 over the
    first steps. Results are not bitwise identical across GPU types, attention kernels or GPU counts. From
    scratch, the initial weights depend on the GPU type and sharding, so they match in distribution rather than
    bit for bit.
  - **Midtraining and long-context extension are work in progress.** They train with the runs' hyperparameters,
    seeds and token budget on the data above, but are not yet shown to reproduce the runs step for step.
    Released checkpoints for every stage can be downloaded now.

  Long-context extension packs documents into 65,536-token instances; if that yields fewer than the 100B tokens
  of the stage, the trainer starts a second (reshuffled) epoch. The first start of a stage writes caches to
  `--work-dir`; midtraining and long-context extension read every file once to find document boundaries.
- **In-loop evals.** As in the original runs, every 10,000 steps the trainer computes validation perplexity
  (`eval-data/perplexity/v3_small_dolma2-tokenizer` under `--data-root`); without the validation data, pass
  `--no-evals`. The original runs also scored the olmo-core "fast" downstream tasks; here that is opt-in,
  `--downstream-evals`, because it needs the `ai2-olmo-eval` package (`uv pip install --python .venv/bin/python ai2-olmo-eval==0.9.0`, the
  version olmo-core 2.6.0's `eval` extra pins). The scripts stop with that install command if the flag is given
  without the package. In-loop evals do not affect training.
- **W&B** logging is off unless you pass `--wandb-project`; it needs `uv pip install --python .venv/bin/python "wandb<0.29"` (the scripts
  stop with that hint if wandb is missing) and `WANDB_API_KEY`. Keep wandb below 0.29: 0.29 removed the `quiet`
  argument of `wandb.finish()`, which olmo-core 2.6.0 passes, so the run fails at shutdown after its final
  checkpoint. For offline logging set `WANDB_MODE=offline`; `WANDB_API_KEY` must still be set (any dummy value
  works), and the offline run is written under the work dir's `wandb/`.

## Running the stages

Each script prints the full config as JSON with `--dry-run` (no GPU, no data access) and otherwise trains under
`torchrun`. All three take `--size {275m,450m,810m,1.4b,2.7b}` and `--save-folder` (a local directory shared
by all nodes, or a `gs://` / `s3://` URL), plus any config field as a dotted override
(`--train_module.rank_microbatch_size=16384`).

```bash
# Stage 1, on 4 nodes of 8 GPUs like the original 275m run
torchrun --nnodes 4 --nproc-per-node 8 --rdzv-backend c10d --rdzv-endpoint $HEAD_NODE:29500 \
    scripts/train/pretrain.py --size 275m --save-folder gs://my-bucket/275m/stage1

# Stage 2 from the released stage-1 final checkpoint (or --load-path your own stage-1 final)
python scripts/download_checkpoint.py --size 275m --stage 1 --step final --out ckpts/275m-stage1-final
torchrun --nproc-per-node 8 scripts/train/midtrain.py --size 275m \
    --save-folder gs://my-bucket/275m/stage2 --load-path ckpts/275m-stage1-final

# Stage 3 from the stage-2 final checkpoint
python scripts/download_checkpoint.py --size 275m --stage 2 --step final --out ckpts/275m-stage2-final
torchrun --nproc-per-node 8 scripts/train/long_context.py --size 275m \
    --save-folder gs://my-bucket/275m/stage3 --load-path ckpts/275m-stage2-final

# A ten-step smoke test
torchrun --nproc-per-node 8 scripts/train/pretrain.py --size 275m --save-folder /tmp/smoke --no-evals \
    --trainer.max_duration.value=10 --trainer.max_duration.unit=steps
```

`--load-path` loads only the weights: stages 2 and 3 start at step 0 with a fresh optimizer, as the original
runs did.

**GPUs.** Any number of GPUs works if it divides the instances per batch (global batch / sequence length:
320, 512, 640 or 1,024 in stages 1-2 and 32 or 64 in stage 3), and the per-GPU share divides into
microbatches of `rank_microbatch_size` tokens. Lower the microbatch to fit memory; it changes how each batch is
accumulated, not which data it holds. The 1.4b long-context extension recipe splits every sequence over 4 GPUs (Ulysses
context parallelism), so it needs a multiple of 4 GPUs.

## Resuming

- **Your own run.** Re-run the same command. If `--save-folder` holds checkpoints, the trainer continues from
  the latest one (weights, optimizer, step, data position), whatever `--load-path` or `--resume` say.
- **A released checkpoint.** Every released olmo-core checkpoint carries its optimizer and trainer state, so
  a run can continue from any of them:

  ```bash
  python scripts/download_checkpoint.py --size 810m --stage 1 --step 100000 --out ckpts/810m-s1-100000
  torchrun ... scripts/train/pretrain.py --size 810m --save-folder gs://my-bucket/810m/stage1 \
      --resume ckpts/810m-s1-100000
  ```

  `--resume` restores the weights, the optimizer, the step (and with it the learning-rate schedule) and the
  data position. The data loader shuffles all instances once with the data seed and cuts the permutation into
  global batches; each GPU takes a strided slice of every batch. On resume it skips
  `tokens_processed // global_batch_size` batches, so it continues with exactly the batch the original run
  would have trained on next, on any number of GPUs. It refuses to start if the dataset fingerprint (every
  file's name and size, in order) differs from the checkpoint's. Per-rank RNG states are restored only on the
  same world size; nothing in training draws from them (no dropout).

  This holds wherever the public data is the run's exact data (pretraining; midtraining of 275m, 450m and 2.7b).
  To resume a released 810m or 1.4b midtraining checkpoint, or any long-context extension checkpoint, on the public
  Olmo Hybrid data, add `--data_loader.ignore_fingerprint_mismatch=true`: training continues from the same
  weights, optimizer and step on a different data order.

## Seeds

The same for every size, and set in `src/olmicro/recipes.py` and `src/olmicro/data.py`:

| Seed | Value | Used for |
|---|---|---|
| `init_seed` | 12536 | global RNGs (`seed_all` before building anything) |
| `model.init_seed` | 0 | weight initialization (its own generator) |
| `data_loader.seed` | 34521 (stages 1, 3), 1337 (stage 2) | the order of the instances |
| `source_mixture_config.seed` | 1337 | which instances the midtraining mixture takes from each file |
| `source_permutation_seed` | 123 | the order of the long-context files before packing (groups of 8 files) |

## The original runs

`nodes x 8` is the hardware each run started on; `RECIPES` records it as `nodes`, and the microbatch is the
run's own. Two runs changed hardware partway (see below).

| Size | Stage | Steps | Tokens | Peak LR | Batch (tokens) | Microbatch (tokens) | GPUs |
|---|---|---:|---:|---:|---:|---:|---|
| 275m | pretrain | 161,186 | 422.5B | 8e-3 | 2,621,440 | 40,960 | 4 x 8 H100 |
| 450m | pretrain | 179,814 | 754.2B | 8e-3 | 4,194,304 | 32,768 | 4 x 8 H100 |
| 810m | pretrain | 269,926 | 1.415T | 2e-3 | 5,242,880 | 16,384 | 8 x 8 H100 |
| 1.4b | pretrain | 308,433 | 2.587T | 2e-3 | 8,388,608 | 16,384 | 32 x 8 H100 |
| 2.7b | pretrain | 604,266 | 5.069T | 1e-3 | 8,388,608 | 32,768 | 16 x 8 B300 |
| 275m | midtrain | 38,147 | 100B | 1.6e-3 | 2,621,440 | 40,960 | 1 x 8 H100 |
| 450m | midtrain | 38,147 | 100B | 1.6e-3 | 2,621,440 | 32,768 | 2 x 8 H100 |
| 810m | midtrain | 23,842 | 100B | 4e-4 | 4,194,304 | 65,536 | 1 x 8 B200 |
| 1.4b | midtrain | 11,921 | 100B | 4e-4 | 8,388,608 | 32,768 | 1 x 8 B200, then 4 x 8 H100 |
| 2.7b | midtrain | 11,921 | 100B | 2e-4 | 8,388,608 | 32,768 | 4 x 8 B300 |
| 275m | long-context extension | 47,684 | 100B | 8e-4 | 2,097,152 | 131,072 | 1 x 8 B200 |
| 450m | long-context extension | 47,684 | 100B | 8e-4 | 2,097,152 | 65,536 | 1 x 8 B200 |
| 810m | long-context extension | 23,842 | 100B | 2e-4 | 4,194,304 | 65,536 | 1 x 8 B200 |
| 1.4b | long-context extension | 23,842 | 100B | 2e-4 | 4,194,304 | 65,536 | 4 x 8 H100, context parallel 4 |
| 2.7b | long-context extension | 23,842 | 100B | 1e-4 | 4,194,304 | 65,536 | 4 x 8 B300, then 8 x 8 B300 |

Shared by all runs: AdamW with skipped outlier steps (betas 0.9/0.95, weight decay 0.1 except on the
embeddings, gradient clipping at 1.0), z-loss 1e-5, bf16 parameters with fp32 gradient reduction (HSDP),
`torch.compile`, and a repeated n-gram instance filter. Pretraining warms up linearly for 2,000 steps and then
follows a cosine toward 10% of the peak, cut short by a final 2,000-step linear decay to 0; stages 2 and 3
warm up for 1,000 steps and then decay linearly to 0. The long-context extension runs of 1.4b and 2.7b used the fused linear + cross-entropy loss;
2.7b long-context extension checkpointed activations (memory budget 0.9).

## Differences from the original runs

What the recipes reproduce exactly, `check_config.py` checks. What they cannot:

- **Software.** The runs used a fork of olmo-core 2.4 with torch 2.9.1 (2.7b: 2.11),
  flash-linear-attention 0.4.2 (0.5.0 for 810m midtraining, the first part of 1.4b midtraining and 275m and
  810m long-context extension), FlashAttention 3 on H100s and FlashAttention 4 on B200/B300s. This repository pins
  olmo-core 2.6.0, torch 2.11 and flash-linear-attention 0.5.2 and picks the attention kernel for your GPU.
  The data, initialization, checkpoint and optimizer code paths match the fork; the rest changes numerics
  only. Compiled kernels are not bitwise deterministic anyway, so no rerun reproduces a loss curve to the
  last digit.
- **Hardware changes partway through two runs.** 1.4b midtraining moved from 1 node (microbatch 32,768
  tokens, FlashAttention 4) to 4 nodes (microbatch 16,384, FlashAttention 3); 2.7b long-context extension moved from 4
  to 8 nodes, and in its last part saved permanent checkpoints every 1,000 steps (instead of 5,000, plus
  temporary ones every 500 instead of 1,000) and stopped its in-loop evals. The recipes follow each run's
  launch configuration. None of this changes the data stream or the schedule.
- **810m and 1.4b midtraining data.** These two runs built their mixture from a copy of the data that was
  missing 55 of the 128 files of one source directory, so they trained on 12,197 files instead of 12,252 (their
  `data_paths.txt` lists them). The released `config.json` files describe the mixture by glob, which matches all
  12,252 files. The public data has the 12,252-file selection, so these two recipes read that (see Data above).
- **Not carried over:** the W&B identity of the runs (logging is opt-in here), the in-loop downstream evals by
  default (`--downstream-evals` turns them back on), the original cluster launcher's settings, and the
  callbacks the runs had switched off (profiler, Slack notifier, GAP monitor).

## Verifying the recipes

`python scripts/verify/check_config.py` builds every size and stage the way `--dry-run --downstream-evals` does
(the released runs had the downstream evals on) and compares it,
key by key, with the `config.json` of the run's first released checkpoint. It ignores run-specific or redacted
fields (names, paths, W&B identity), allows the numerics-only differences (attention kernel, microbatch, world
size) and three fields that only exist in olmo-core 2.6.0 at values that do not change training, and fails on
anything else. It also checks the pinned file lists, file by file, against the files each run read
(`data_paths.txt`, under their public names) and against the run's data mix, globs and mixture ratios; where the
recipe reads Olmo Hybrid's data instead (810m and 1.4b midtraining, long-context extension), it reports the data as
a substitute. All 15 runs pass. `check_data.py` confirms from `https://olmo-data.org` that the pinned lists
reproduce the dataset fingerprint each run stored in its trainer state, for pretraining and the 275m, 450m and 2.7b
midtraining. The other checks (initialization, data, loss) are described in
[`docs/verification.md`](verification.md).
