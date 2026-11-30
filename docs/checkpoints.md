# Checkpoints

Every checkpoint of the five Olmicro base models is released in two formats: as a branch of the model repo
(transformers) and as a folder of the bucket (Olmo-core, with optimizer state); the repos and buckets are listed in
the [README](../README.md#models). For the models themselves (architecture, data, hyperparameters, evaluations), see the
[tech report](https://allenai.org/papers/olmicro).

## Finding a checkpoint

- **Model repo branches** are named `stage<k>-step<7-digit step>`: `stage1` = pretrain, `stage2` = midtrain,
  `stage3` = long-context extension. Steps restart from 0 at each stage. `main` is the final long-context extension checkpoint.
- **Bucket paths** mirror the branches: `stage<k>/checkpoints/step<7-digit step>/`, an olmo-core checkpoint
  directory (`config.json`, `model_and_optim/`, `train/rank*.pt`, `data_paths.txt`). Each checkpoint directory has
  its own `SHA256SUMS` (check a download with `sha256sum -c SHA256SUMS` inside it), and
  `stage<k>/checkpoints/SHA256SUMS` lists the hash of each checkpoint's `SHA256SUMS`.

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "allenai/olmicro-810m-base", revision="stage1-step0100000", trust_remote_code=True
)
```

```bash
# olmo-core checkpoint, e.g. to resume training or start the next stage from it
uv run scripts/download_checkpoint.py --size 810m --stage 1 --step final --out ckpts/810m-stage1-final
```

## Stage finals

| Size | Pretrain (stage 1) | Midtrain (stage 2) | Long-context extension (stage 3) = `main` |
|---|---|---|---|
| 275M | `stage1-step0161186` | `stage2-step0038147` | `stage3-step0047684` |
| 450M | `stage1-step0179814` | `stage2-step0038147` | `stage3-step0047684` |
| 810M | `stage1-step0269926` | `stage2-step0023842` | `stage3-step0023842` |
| 1.4B | `stage1-step0308433` | `stage2-step0011921` | `stage3-step0023842` |
| 2.7B | `stage1-step0604266` | `stage2-step0011921` | `stage3-step0023842` |

Checkpoint cadence: every 1,000 steps in stages 1 and 2; every 5,000 steps in stage 3 (2.7B: 20 checkpoints from
step 4,000); plus each stage's final step. Stage 1 includes the step-0 initialization.

## Using the models

- Inference with transformers or vLLM: [`docs/inference.md`](inference.md)
- Evaluation: [`docs/evaluation.md`](evaluation.md)
- Converting your own Olmo-core checkpoints: [`docs/inference.md`](inference.md#converting-olmo-core-checkpoints)
