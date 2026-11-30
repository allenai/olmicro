# Olmicro base models (main suite)

Collection: [allenai/olmicro](https://huggingface.co/collections/allenai/olmicro-6afa148b120d5e7cae0286e1)

Five hybrid base models, 275M to 2.7B parameters, each trained in three stages: pretraining, midtraining and
long-context extension. Every intermediate checkpoint is released in two formats:

| Size | Model repo (transformers) | Bucket (olmo-core, with optimizer state) | Checkpoints |
|---|---|---|---|
| 275M | [allenai/olmicro-275m-base](https://huggingface.co/allenai/olmicro-275m-base) | `hf://buckets/allenai/olmicro-275m-base` | 212 |
| 450M | [allenai/olmicro-450m-base](https://huggingface.co/allenai/olmicro-450m-base) | `hf://buckets/allenai/olmicro-450m-base` | 230 |
| 810M | [allenai/olmicro-810m-base](https://huggingface.co/allenai/olmicro-810m-base) | `hf://buckets/allenai/olmicro-810m-base` | 300 |
| 1.4B | [allenai/olmicro-1.4b-base](https://huggingface.co/allenai/olmicro-1.4b-base) | `hf://buckets/allenai/olmicro-1.4b-base` | 327 |
| 2.7B | [allenai/olmicro-2.7b-base](https://huggingface.co/allenai/olmicro-2.7b-base) | `hf://buckets/allenai/olmicro-2.7b-base` | 638 |

## Finding a checkpoint

- **Model repo branches** are named `stage<k>-step<7-digit step>`: `stage1` = pretrain, `stage2` = midtrain,
  `stage3` = long-context extension. Steps restart from 0 at each stage. `main` is the final long-context extension checkpoint.
- **Bucket paths** mirror the branches: `stage<k>/checkpoints/step<7-digit step>/`, an olmo-core checkpoint
  directory (`config.json`, `model_and_optim/`, `train/rank*.pt`, `data_paths.txt`). Each stage folder has a
  `SHA256SUMS` covering every checkpoint in it.

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "allenai/olmicro-810m-base", revision="stage1-step0100000", trust_remote_code=True
)
```

```bash
# olmo-core checkpoint, e.g. to resume training or start the next stage from it
python scripts/download_checkpoint.py --size 810m --stage 1 --step final --out ckpts/810m-stage1-final
```

## Stage finals

| Size | Pretrain (stage 1) | Midtrain (stage 2) | Long-context extension (stage 3) = `main` |
|---|---|---|---|
| 275M | `stage1-step0161186` | `stage2-step0038147` | `stage3-step0047684` |
| 450M | `stage1-step0179814` | `stage2-step0038147` | `stage3-step0047684` |
| 810M | `stage1-step0269926` | `stage2-step0023842` | `stage3-step0023842` |
| 1.4B | `stage1-step0308433` | `stage2-step0011921` | `stage3-step0023842` |
| 2.7B | `stage1-step0604266` | `stage2-step0011921` | `stage3-step0023842` |

Checkpoint cadence: every 1,000 steps in stages 1 and 2; every 5,000 steps in stage 3 (2.7B: every 1,000 from
step 4,000); plus each stage's final step. Stage 1 includes the step-0 initialization.

## Architecture

All sizes are hybrids of Gated DeltaNet (GDN) linear attention and gated full attention, 4:1: every 5th layer is
full attention, the others are GDN. Attention uses no positional encoding (NoPE), QK-norm and an elementwise
output gate. Blocks are peri-norm (RMSNorm), with a normalized, scaled embedding.

| Size | Layers | d_model | Attention layers | Heads (q / kv) | GDN heads | MLP hidden | Vocab |
|---|---|---|---|---|---|---|---|
| 275M | 10 | 640 | 2 | 8 / 8 | 8 | 5,120 | 100,352 |
| 450M | 15 | 768 | 3 | 8 / 8 | 8 | 6,144 | 100,352 |
| 810M | 15 | 1,024 | 3 | 16 / 8 | 16 | 8,192 | 100,352 |
| 1.4B | 20 | 1,280 | 4 | 16 / 8 | 16 | 10,240 | 100,352 |
| 2.7B | 30 | 1,536 | 6 | 16 / 8 | 16 | 12,288 | 100,352 |

Tokenizer: the OLMo 3 tokenizer (`allenai/Olmo-3-1025-7B`), shipped in every branch of the model repos. The
training configs name `allenai/dolma2-tokenizer` (same vocabulary and special tokens), but the training data was
tokenized with the OLMo 3 pre-tokenizer, which splits numbers, tabs and some punctuation differently. Always use
the tokenizer from the model repo.

## Training

| Stage | Data | Tokens | Sequence length | LR schedule |
|---|---|---|---|---|
| 1 pretrain | OLMo-mix-0925 (Dolma 3), 950 files | 100x Chinchilla ("Cx100": 2,000 tokens per non-embedding parameter) | 8,192 | 2,000-step warmup, cosine to 10% then a 2,000-step linear decay |
| 2 midtrain | 61-source midtraining mixture | 100B | 8,192 | 1,000-step warmup, linear to 0 |
| 3 long-context extension | long-context mixture, 1,000 files | 100B | 65,536 | 1,000-step warmup, linear to 0 |

Each stage starts from the previous stage's final weights with a fresh optimizer. The training data is licensed
under ODC-BY 1.0. It is intended for research and educational use in accordance with
[Ai2's Responsible Use Guidelines](https://allenai.org/responsible-use).

| Size | Stage 1: LR / batch (tokens) / tokens | Stage 2: LR / batch | Stage 3: LR / batch |
|---|---|---|---|
| 275M | 8e-3 / 2.6M / 422.5B | 1.6e-3 / 2.6M | 8e-4 / 2.1M |
| 450M | 8e-3 / 4.2M / 754.2B | 1.6e-3 / 2.6M | 8e-4 / 2.1M |
| 810M | 2e-3 / 5.2M / 1.415T | 4e-4 / 4.2M | 2e-4 / 4.2M |
| 1.4B | 2e-3 / 8.4M / 2.587T | 4e-4 / 8.4M | 2e-4 / 4.2M |
| 2.7B | 1e-3 / 8.4M / 5.069T | 2e-4 / 8.4M | 1e-4 / 4.2M |

Seeds (identical for every size): global `init_seed` 12536, model `init_seed` 0, data-loader seed 34521 in
stages 1 and 3 and 1337 in stage 2. Exact configurations: [`docs/training.md`](training.md) and the
`config.json` stored with every olmo-core checkpoint. Code commits, software, hardware, restarts and skipped
steps of every run: [`docs/provenance.md`](provenance.md). What the released recipes reproduce (pretraining, from
public data; midtraining and long-context extension are work in progress) and how we checked:
[`docs/verification.md`](verification.md).

## Using the models

- Inference with transformers or vLLM: [`docs/inference.md`](inference.md)
- Evaluation: [`docs/evaluation.md`](evaluation.md)
- Converting your own olmo-core checkpoints: [`docs/inference.md`](inference.md#converting-olmo-core-checkpoints)
