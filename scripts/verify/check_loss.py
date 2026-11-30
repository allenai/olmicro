#!/usr/bin/env python
"""V4: do the released weights + our data pipeline reproduce the training loss the original run logged?

    python scripts/verify/check_loss.py --size 275m --stage 1 --step 1000
    python scripts/verify/check_loss.py --size 275m --stage 2 --step 0    # midtraining's first batch

The original run logged, at step s + 1, the CE loss of the weights after s steps on batch s. This script loads
those weights (the released checkpoint at step s; for s = 0 in stage 2 or 3, the previous stage's final
checkpoint), rebuilds batch s with this repo's recipe (pinned data lists), split across data-parallel ranks exactly as
the original world size split it, runs a forward pass, and averages the per-rank losses the way the trainer does.

A match to ~1e-3 checks the weights, the data order and the loss together: a different batch typically moves the
loss by 1e-2 or more. Precision differs slightly from the original run (eager bf16, and the FlashAttention
generation of this GPU instead of the original's compiled kernels), so expect agreement to a few 1e-4. Supported
where the public data is the run's exact data: stage 1 of every size and stage 2 of 275m, 450m and 2.7b.

Needs one GPU and the training data (by default read from https://olmo-data.org, `--data-root`).
"""

import argparse
import json
from pathlib import Path

import torch

from olmicro.checkpoints import SIZES, checkpoint, download
from olmicro.data import DEFAULT_DATA_ROOT
from olmicro.verify import (
    build_dataset, early_loss, hero_reference, rank_batch, require_exact_data, with_attention_backend,
)

TOLERANCE = 2e-3


def weights_for(size: str, stage: int, step: int) -> tuple:
    """Released checkpoint holding the weights the trainer used for batch `step` of `stage`."""
    if step > 0:
        return checkpoint(size, stage, step)
    if stage == 1:
        return checkpoint(size, 1, 0)
    return checkpoint(size, stage - 1, "final")


def build_model(cfg: dict, ckpt_dir: Path, device: torch.device, attn_backend: str = "auto"):
    from olmo_core.distributed.checkpoint import load_model_and_optim_state
    from olmo_core.nn.transformer import TransformerConfig

    model_cfg = TransformerConfig.from_dict(with_attention_backend(cfg["model"], attn_backend))
    model = model_cfg.build(init_device="meta")
    model.to_empty(device=device)
    load_model_and_optim_state(str(ckpt_dir / "model_and_optim"), model)
    # The original runs computed in bf16 (FSDP param_dtype) with fp32 master weights.
    return model.to(torch.bfloat16).eval()


@torch.no_grad()
def rank_loss(model, batch: dict, microbatch_instances: int, device: torch.device) -> float:
    """One rank's logged CE: summed token CE over its micro-batches / its token count (trainer semantics)."""
    from olmo_core.data.utils import get_labels

    labels = get_labels(batch, label_ignore_index=-100)
    n_tokens = (labels != -100).sum().item()
    if (instance_mask := batch.get("instance_mask")) is not None:
        # masked (filtered) instances still count toward the denominator, as in training
        n_tokens += (~instance_mask).sum().item() * labels.shape[1]
    total = 0.0
    for i in range(0, labels.shape[0], microbatch_instances):
        ids = batch["input_ids"][i:i + microbatch_instances].to(device)
        lab = labels[i:i + microbatch_instances].to(device)
        logits = model(ids).float()
        total += torch.nn.functional.cross_entropy(
            logits.view(-1, logits.shape[-1]), lab.view(-1), ignore_index=-100, reduction="sum").item()
    return total / n_tokens


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=SIZES, required=True)
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--step", type=int, required=True,
                    help="0, or a released step of this stage at most 4999 (the logged reference covers 5,000 steps)")
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="where the training data is read from (default: %(default)s)")
    ap.add_argument("--work-dir", default="/tmp/olmicro-verify")
    ap.add_argument("--microbatch", type=int, default=1, help="instances per forward pass (memory only)")
    ap.add_argument("--attn-backend", default="auto",
                    help="auto (FlashAttention 2/3/4 for this GPU, else torch SDPA), flash_2, flash_3, flash_4 or torch")
    args = ap.parse_args()

    require_exact_data(args.size, args.stage)
    device = torch.device("cuda")
    ref = early_loss(args.size, args.stage)
    if args.step + 1 not in ref:
        raise SystemExit(f"no logged loss for step {args.step + 1}; pick a step whose next step is logged")

    wckpt = weights_for(args.size, args.stage, args.step)
    ckpt_dir = download(wckpt, Path(args.work_dir) / args.size / wckpt.bucket_prefix)
    model = build_model(json.loads((ckpt_dir / "config.json").read_text()), ckpt_dir, device, args.attn_backend)

    # World size the original run had when it trained this batch (recorded in the checkpoint's trainer state).
    world_size = hero_reference()[args.size][f"stage{args.stage}"]["world_size_at_first_checkpoint"]
    dataset, cfg = build_dataset(args.size, args.stage, args.data_root, args.work_dir)
    losses = []
    for rank in range(world_size):
        batch = rank_batch(dataset, cfg, batch_index=args.step, world_size=world_size, rank=rank,
                           work_dir=args.work_dir)
        losses.append(rank_loss(model, batch, args.microbatch, device))
    ours = sum(losses) / len(losses)
    logged = ref[args.step + 1]
    diff = abs(ours - logged)
    print(f"{args.size} stage {args.stage}: weights {wckpt.repo}@{wckpt.revision}, batch {args.step} "
          f"({world_size} ranks): loss {ours:.5f}, logged at step {args.step + 1}: {logged:.5f}, |diff| {diff:.2e} "
          f"-> {'OK' if diff <= TOLERANCE else 'MISMATCH'}")
    raise SystemExit(0 if diff <= TOLERANCE else 1)


if __name__ == "__main__":
    main()
