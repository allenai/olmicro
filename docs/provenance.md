# Provenance of the released runs

How each of the 15 released runs (5 sizes x 3 stages) was produced: the code, software and hardware it ran on,
how the stages connect, everything that changed while it ran, and how the released checkpoints relate to what the
runs wrote. Audited on 2026-11-23 against the runs' training logs, their original (unsanitized) checkpoint
configs, and every released checkpoint.

The full experiment config of every checkpoint is its `config.json` (in the bucket, next to the weights). The
release removed internal details from it (see [What the release changed](#what-the-release-changed)), including
the code commit and hardware; this page records them instead.

## Code, software and hardware

All runs used a fork of Olmo-core,
[github.com/YashasSamaga/OLMo-core](https://github.com/YashasSamaga/OLMo-core). Its training code (optimizer
and step skipping, data pipeline, initialization, checkpointing, loss, and the model) is identical to
olmo-core 2.6.0, which this repository pins. Every run also had liger-kernel 0.6.4.

| Run | Olmo-core commit | torch | flash-linear-attention | Attention kernel | GPUs |
|---|---|---|---|---|---|
| 275M pretrain | `d3361d8e40` | 2.9.1 | 0.4.2 | FlashAttention 3 | 32 x H100 |
| 450M pretrain | `224b027a81` | 2.9.1 | 0.4.2 | FlashAttention 3 | 32 x H100 |
| 810M pretrain | `d3361d8e40` | 2.9.1 | 0.4.2 | FlashAttention 3 | 64 x H100 |
| 1.4B pretrain | `862bd39814` | 2.9.1 | 0.4.2 | FlashAttention 3 | 256 x H100 |
| 2.7B pretrain | `29cc331881` | 2.11.0 | 0.4.2 | FlashAttention 4 (4.0.0b20) | 128 x B300 |
| 275M midtrain | `866f2316bf` | 2.9.1 | 0.4.2 | FlashAttention 3 | 8 x H100 |
| 450M midtrain | `92e223555c` | 2.9.1 | 0.4.2 | FlashAttention 3 | 16 x H100 |
| 810M midtrain | `53828c2af2` | 2.9.1 | 0.5.0 | FlashAttention 4 (b10) | 8 x B200 |
| 1.4B midtrain | `53828c2af2`, from step 7,500 `1c55ff5391` | 2.9.1 | 0.5.0, from step 7,500 0.4.2 | FlashAttention 4 (b10), from step 7,500 FlashAttention 3 | 8 x B200, from step 7,500 32 x H100 |
| 2.7B midtrain | `c9937537cf` | 2.11.0 | 0.4.2 | FlashAttention 4 (b20) | 32 x B300 |
| 275M long-context extension | `c27331a093` | 2.9.1 | 0.5.0 | FlashAttention 4 (b10, b11 from step 27,000) | 8 x B200 |
| 450M long-context extension | `efea5c666e` | 2.9.1 | 0.4.2 | FlashAttention 4 (b16) | 8 x B200 |
| 810M long-context extension | `2e1b9474a6` | 2.9.1 | 0.5.0 | FlashAttention 4 (b10, b11 from step 19,000) | 8 x B200 |
| 1.4B long-context extension | `20b693b993` | 2.9.1 | 0.4.2 | FlashAttention 3 | 32 x H100 (context parallel 4) |
| 2.7B long-context extension | `02a4595f70`, from step 7,000 `d9210aee89` | 2.11.0 | 0.4.2 | FlashAttention 4 (b20) | 32 x B300, from step 7,000 64 x B300 |

FlashAttention 4 versions are `4.0.0b<N>`; FlashAttention 3 was 3.0.0b1. The flash-linear-attention and
FlashAttention 4 versions were resolved when each job started, which is why they differ between runs and, in
three runs, between restarts.

## Seeds and stages

Every run used the same seeds: global `init_seed` 12536, model `init_seed` 0, data-loader seed 34521
(pretrain, long-context extension) or 1337 (midtrain), midtraining mixture seed 1337, and long-context source
permutation seed 123. No seed changed at any restart.

Each stage started from the previous stage's final released checkpoint (midtrain from `stage1-step<final>`,
long-context extension from `stage2-step<final>`), loading the model weights only: the optimizer state and the step counter
restart at every stage. The checkpoints each stage loaded were not modified between stages.

## Changes during the runs

Runs were restarted after hardware or job failures (2.7B pretraining 8 times; some runs not at all). Every
restart resumed from the latest complete checkpoint, and the logs confirm that no restart changed the data
order, the hyperparameters or the learning-rate schedule:

- the logged learning rate equals the configured schedule at every step of all 15 runs;
- every step from 1 to the final step was trained exactly once in the surviving trajectory;
- steps re-run after a restart reproduce the original losses (mean difference 1e-5 to 5e-4), so they saw the
  same batches, also across changes of GPU count.

Changes that did happen, all of which affect numerics only (same batches and hyperparameters):

| Run | Change |
|---|---|
| 810M midtrain | Restarted from step 1 after 199 steps, with the per-GPU micro-batch raised from 16,384 to 65,536 tokens. The first attempt saved no checkpoint. |
| 1.4B midtrain | From step 7,500: moved from 8 B200s to 32 H100s, FlashAttention 4 to 3, micro-batch 32,768 to 16,384 tokens, flash-linear-attention 0.5.0 to 0.4.2. The new commit only pins that flash-linear-attention version. |
| 2.7B long-context extension | From step 7,000: 32 to 64 GPUs; checkpoints every 1,000 steps (and temporary ones every 500) instead of 5,000 / 1,000. The new commit changes only those intervals. From step 10,000: in-loop evaluations turned off. |
| 275M, 810M long-context extension | FlashAttention 4 4.0.0b10 to b11 at a restart (steps 27,000 and 19,000). |

## Skipped optimizer steps

All runs used olmo-core's `SkipStepAdamW`: a step whose loss or gradient norm is more than 6 standard deviations
above the mean of the previous 128 steps is skipped. Its batch is consumed and the learning-rate schedule
advances, but the weights are not updated. Steps are never skipped in the first 64 steps after a restart.

| Run | Pretrain | Midtrain | Long-context extension |
|---|---|---|---|
| 275M | 15 (0.009%) | 8 (0.021%) | 72 (0.151%) |
| 450M | 25 (0.014%) | 35 (0.092%) | 84 (0.176%) |
| 810M | 57 (0.021%) | 39 (0.164%) | 34 (0.143%) |
| 1.4B | 258 (0.084%) | 12 (0.101%) | 39 (0.164%) |
| 2.7B | 1,151 (0.190%) | 19 (0.159%) | 46 (0.193%) |

In 2.7B pretraining, 387 of the skips are three runs of 129 consecutive steps (from steps 497,785, 527,815 and
556,175). Each started at a step with an infinite gradient norm: the infinite value enters the 128-step window,
the window's statistics become non-finite, and every step is skipped until the value leaves the window. These
three events dropped the updates of 3.25B tokens. olmo-core 2.6.0 has the same behavior.

## What the release changed

The olmo-core checkpoints in the buckets contain the runs' files byte for byte (checked for all 1,707
checkpoints against the originals), except three files per checkpoint that were rewritten to remove internal
details:

- `config.json`:
  - the launch block was deleted: the code commit, container image, number of nodes and GPUs, and the launch
    command;
  - the run name, W&B identifiers, and the save, work and load paths were set to `"REDACTED"` (so the configs
    do not record which checkpoint each stage loaded; see [Seeds and stages](#seeds-and-stages));
  - data paths were rewritten from the runs' local storage to the cloud bucket holding the same files (the
    relative paths are unchanged; the public copies on `https://olmo-data.org` use other directory names, see
    [training](training.md#setup)).
  Model, optimizer, schedule, data and seed settings are unchanged.
- `data_paths.txt`: the same path rewrite; order and file names are unchanged.
- `model_and_optim/.metadata`: the original save location was removed.

Model weights, optimizer state and trainer state (`model_and_optim/*.distcp`, `train/rank*.pt`) and
`.metadata.json` are the runs' own files.

### Using the released configs

- Pretraining configs load in olmo-core 2.6.0 only after adding `"decay_fraction": null` to the learning-rate
  scheduler. This repository's recipes do not need it.
- For 810M and 1.4B midtraining, the mixture's file globs in `config.json` match 12,252 files today, but those runs
  trained on 12,197 files (the copy they read from was missing 55 files of one source at the time).
  Their `data_paths.txt` lists the files they used.
- `.metadata.json` reports version `2.4.0`, the version string of the fork.

### Released checkpoint coverage

- 2.7B long-context extension has checkpoints at steps 4,000 and 7,000 (temporary saves, kept because the run's permanent
  interval was 5,000 until step 7,000) and none at 1,000-3,000, 6,000, 8,000 or 9,000.
- 1.4B midtraining checkpoints up to step 7,000 were saved by 8 GPUs and later ones by 32. olmo-core reshards on
  load, so either can be loaded on any number of GPUs.
