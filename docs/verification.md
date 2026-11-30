# Verifying the recipes against the released runs

These checks test the training recipes in this repository against what the released Olmicro runs left behind:
the experiment config, trainer state and weights stored with every released olmo-core checkpoint, and the
training loss they logged (exported to `scripts/verify/reference/`).

What they support:

- **Pretraining is reproducible from public data:** the same data in the same order, and the same hyperparameters
  and seeds. Resuming from a released checkpoint matches the logged loss to about 1e-4 over the first steps.
  Results are not bitwise identical across GPU types, attention kernels or GPU counts. From scratch, the initial
  weights depend on the GPU type and sharding, so they match in distribution rather than bit for bit.
- **Midtraining and long-context extension are work in progress.** Midtraining runs on Olmo Hybrid's public
  midtraining data, which for 275m, 450m and 2.7b is exactly the data our runs used (fingerprints match); for
  810m and 1.4b, 0.18% of the tokens differ. Long-context extension runs on Olmo Hybrid's public long-context mix
  (a different sample from our runs); the exact data is being uploaded. Released checkpoints for every stage can
  be downloaded now.

V1 compares the full config of all 15 runs. The checks that read training data (V3-V6) run where the public data
is the run's exact data (pretraining of every size, midtraining of 275m, 450m and 2.7b) and stop with an
explanation elsewhere (see [training](training.md#setup)). The results below cover pretraining, plus the
midtraining data fingerprints (V3).

| Check | Script | What it compares | Proves | Needs |
|---|---|---|---|---|
| V1 config | `check_config.py` | `--dry-run --downstream-evals` config of each size x stage vs the released `config.json` | seeds, data spec, hyperparameters, architecture | CPU, seconds |
| V2 init | `check_init.py` | a fresh init vs the released stage-1 step-0 weights | model seed, architecture, init code | 1 GPU |
| V3 data | `check_data.py` | dataset fingerprint (every file's name and size, in order) vs the one in the released trainer state | the data, and with V1's seed and batch size, its order | CPU; reads file sizes from `https://olmo-data.org` |
| V4 loss | `check_loss.py` | forward pass of released weights on the rebuilt batch vs the loss the run logged for that step | weights + data order + loss, end to end | 1 GPU + the data |
| V5/V6 training | `check_training.py` | a few training steps with this repo's recipe, started from a released checkpoint (step 0 = the run's own initialization, or any later step with its optimizer and data position), vs the loss, learning rate and gradient norm the run logged at each step | the full training step, data order, schedule and resume path | 1 GPU + the data |
| V7 conversion | `check_conversion_parity.py` | olmo-core vs transformers vs vLLM next-token predictions | the HF conversion and the plugins | 1 GPU; the vLLM plugin (`uv pip install --python .venv/bin/python ./plugins/vllm_plugin`) for the vLLM backend, pyarrow (`uv pip install --python .venv/bin/python pyarrow`) for the default WikiText input |

Run them from the repo root with `uv run python scripts/verify/<script> --help`. `uv sync` installs everything they
need except V7's optional pieces (the vLLM backend and the WikiText input, see the table).

## What is and isn't expected to match exactly

- **Data order does not depend on the number of GPUs.** The loader shuffles all instances once with the seed
  and slices the permutation into global batches; ranks take strided slices of each batch, and a resumed run
  continues at `tokens_processed // global_batch_size`. The released runs changed world size mid-stage
  (e.g. 1.4B midtraining went from 8 to 32 GPUs) without changing the data stream.
- **Initialization** draws almost every tensor from the model's own generator, seeded with its `init_seed` (0).
  Two things make it depend on the hardware:
  - CUDA random kernels size their launch grid by the GPU's SM count, so large tensors are bit-exact only on the
    GPU model the run was initialized on (H100 for 275M-1.4B, B300 for 2.7B). Elsewhere V2 checks them
    statistically.
  - GDN `A_log` and `dt_bias` (16 values per layer) are drawn by PyTorch's sharded-tensor random ops, which
    depend on the global seed (12536) and on how the run sharded them over its GPUs (128 for 2.7B), so a run
    on a different number of GPUs starts from slightly different values for these.
  On a B300, 2.7B reproduces 520 of its 568 initial tensors bit for bit; the other 48 are these.
- **Training numerics** are not bitwise reproducible: the released runs used FlashAttention 3 (H100) or 4
  (B200, B300) with compiled kernels whose backward passes are nondeterministic, torch 2.9.1 for the 275M-1.4B runs
  and 2.11 for 2.7B. Even the original setup only reproduces itself to about 5e-4 in loss after a change of
  micro-batch size (two launches of 810M midtraining differed by 4.8e-4 on average over 200 steps).

## Results

From 2026-11-30 on one B300 GPU with FlashAttention 4 and public data from `https://olmo-data.org`, unless dated
otherwise. All scripts were run via `torchrun --standalone --nproc_per_node=1` (`check_training.py` starts torchrun
itself; wrapping it in torchrun also works). The original runs used 8 to 256 GPUs.

| Check | Sizes x stages | Result |
|---|---|---|
| V1 config | all 15 | pass (A100 and B300): only the attention kernel, micro-batch, world size and three olmo-core 2.6.0-only fields at neutral values differ |
| V2 init | 275M (originally H100) | 54 deterministic tensors exact, 122 random tensors same distribution (different GPU model), 16 sharding-dependent, 0 mismatches |
| V2 init | 2.7B (B300, its original GPU; 2026-11-23) | 520 of 568 tensors bit-exact; the 48 GDN `A_log`/`dt_bias` tensors are sharding-dependent and within their init range; 0 mismatches |
| V3 data | stage 1 (all sizes); stage 2 of 275M, 450M, 2.7B | fingerprints match the released runs: stage 1 `37e1ae62dcce` (724,008,258 instances); 275M/450M stage 2 `667c6e21ae01` (12,207,040); 2.7B stage 2 `fc1245859abb` (12,207,104); all 12,252 midtraining files present and long enough |
| V4 loss | 275M stage 1, step 1000 | 3.25514 vs logged 3.25512 (diff 1.2e-5); the neighbouring batches 999 and 1001 differ from the logged loss by 0.14 and 0.06 |
| V4 loss | 2.7B stage 1, step 1000 (128 original ranks; 2026-11-23) | 3.14137 vs logged 3.14158 (diff 2.0e-4) |
| V5/V6 training | stage 1, all sizes (table below) | loss within 5e-4 of the logged loss at every step; learning rate exact at every step |
| V7 conversion | all 5 sizes, `main` (2026-11-23) | transformers vs olmo-core top-1 agreement 99.93-99.98% (bit-identical on an A100), same loss to 4 decimals; vLLM (FlashAttention backend) top-1 98.65-99.19%, top-4 100%, loss difference at most 3e-4 |
| HF branches | first and final checkpoint of all 15 runs (2026-11-23) | re-converting the released olmo-core checkpoint with `scripts/convert/convert_olmo_core_to_hf.py` gives a byte-identical `model.safetensors`, tokenizer and model code; every branch's `SHA256SUMS` checks out |

V5 trains from the released step-0 checkpoint (the run's own initialization); V6 resumes the released step-1000
checkpoint with its optimizer and data position. Loss difference vs the logged loss, mean / max:

| Size | V5: steps | V5: mean / max | V6: steps | V6: mean / max |
|---|---|---|---|---|
| 275M | 1-20 (2026-11-23) | 1.6e-5 / 3.8e-5 | 1001-1020 | 5.3e-5 / 1.1e-4 |
| 450M | 1-20 | 1.6e-5 / 4.3e-5 | 1001-1020 | 1.6e-4 / 4.6e-4 |
| 810M | 1-10 | 2.1e-5 / 3.4e-5 | 1001-1010 | 3.9e-5 / 8.0e-5 |
| 1.4B | 1-10 | 1.4e-5 / 3.4e-5 | 1001-1010 | pending |
| 2.7B | 1-10 (2026-11-23) | 1.0e-4 / 2.1e-4 | – | – |

With PyTorch SDPA instead of FlashAttention 4, 275M V6 (10 steps) gives 3.4e-5 / 9.1e-5. A batch from the wrong
position moves the loss by 1e-2 or more.

## Known deviations from the original runs

- **Midtraining and long-context extension data.** 810M and 1.4B midtraining read a 12,197-file selection that
  is not public yet (0.18% of the tokens differ from the public 12,252 files), and the long-context extension runs
  packed documents from a pool that is not public yet. See [training](training.md#differences-from-the-original-runs).
- **Software and hardware.** The released runs used FlashAttention 3 (H100) or 4 (B200, B300), torch 2.9.1
  (2.7B: 2.11) and flash-linear-attention 0.4.2 (0.5.0 in some 275M-1.4B runs); per-run details in
  [`provenance.md`](provenance.md). This repository pins torch 2.11 and flash-linear-attention 0.5.2 and picks
  the attention kernel for your GPU. These change numerics only.
- **Parallelism.** World sizes, micro-batch sizes and (1.4B long-context extension) context parallelism are recorded in
  the recipes as the original values; they change numerics only.
