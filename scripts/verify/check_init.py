#!/usr/bin/env python
"""V2: does a from-scratch init reproduce the released step-0 weights?

    python scripts/verify/check_init.py --size 2.7b [--work-dir /tmp/olmicro-verify]

Builds the model from the released stage-1 step-0 `config.json` and initializes it the way the trainer does:
`seed_all(init_seed)`, FSDP applied (here on a one-GPU mesh), then `model.init_weights()`, which draws from its own
generator seeded with `model.init_seed`. Every tensor is then compared with the released step-0 weights.

Results (checked 2026-11-23): on the GPU model the run was initialized on, every tensor is bit-exact except GDN
`A_log` and `dt_bias` (2.7B on a B300: 520 of 568 tensors exact). Two effects limit exactness:
- `A_log` and `dt_bias` are drawn by PyTorch's sharded-tensor (DTensor) random ops, which depend on how the run
  sharded them across its GPUs; these are reported as `sharding-dependent` and checked against their init range.
- CUDA random kernels size their launch grid by the GPU's SM count, so on a different GPU model than the run's
  (H100 for 275M-1.4B, B300 for 2.7B) large tensors draw different values; they are then checked statistically.
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

from olmicro.checkpoints import SIZES, checkpoint, download
from olmicro.verify import with_attention_backend

STATUSES = ("exact", "same-distribution", "sharding-dependent", "MISMATCH")
# Init ranges of the DTensor-initialized GDN parameters (olmo_core.nn.attention.recurrent.GatedDeltaNet):
# A_log = log(U(0, 16)); dt_bias = inverse-softplus of dt = exp(U(log 1e-3, log 0.1)).
SHARDING_DEPENDENT = {
    "A_log": (-math.inf, math.log(16)),
    "dt_bias": (math.log(math.expm1(1e-3)), math.log(math.expm1(0.1))),
}


def load_released(model_cfg, ckpt_dir: Path) -> dict[str, torch.Tensor]:
    from olmo_core.distributed.checkpoint import load_model_and_optim_state

    model = model_cfg.build(init_device="meta")
    model.to_empty(device="cuda")
    load_model_and_optim_state(str(ckpt_dir / "model_and_optim"), model)
    return {k: v.detach().float().cpu() for k, v in model.state_dict().items()}


def init_fresh(model_cfg, init_seed: int, max_seq_len: int) -> dict[str, torch.Tensor]:
    from torch.distributed.device_mesh import init_device_mesh
    from olmo_core.utils import seed_all

    seed_all(init_seed)
    model = model_cfg.build(init_device="meta")
    model.apply_fsdp(dp_mesh=init_device_mesh("cuda", (1,)), param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    model.init_weights(max_seq_len=max_seq_len, device=torch.device("cuda"))
    return {k: (v.full_tensor() if hasattr(v, "full_tensor") else v).detach().float().cpu()
            for k, v in model.state_dict().items()}


def compare(name: str, a: torch.Tensor, b: torch.Tensor) -> str:
    if a.shape == b.shape and torch.equal(a, b):
        return "exact"
    if a.shape != b.shape or a.std() == 0:  # deterministic tensors (norm weights) must match exactly
        return "MISMATCH"
    for suffix, (lo, hi) in SHARDING_DEPENDENT.items():
        if name.endswith(suffix):
            return "sharding-dependent" if bool(((b >= lo - 1e-6) & (b <= hi + 1e-6)).all()) else "MISMATCH"
    n, sd = a.numel(), a.std().item()
    mean_ok = abs(a.mean().item() - b.mean().item()) <= 6 * sd / n**0.5
    std_ok = abs(b.std().item() / sd - 1) <= 6 / (2 * n) ** 0.5 + 1e-3
    return "same-distribution" if mean_ok and std_ok else "MISMATCH"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=SIZES, required=True)
    ap.add_argument("--work-dir", default="/tmp/olmicro-verify")
    ap.add_argument("--report", help="write the per-tensor results here (JSON)")
    args = ap.parse_args()

    from olmo_core.nn.transformer import TransformerConfig

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29512")
    dist.init_process_group("nccl", rank=0, world_size=1)
    torch.cuda.set_device(0)

    ckpt = checkpoint(args.size, stage=1, step=0)
    ckpt_dir = download(ckpt, Path(args.work_dir) / args.size / ckpt.bucket_prefix)
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    # The attention kernel does not touch initialization; use whatever FlashAttention this GPU has.
    model_cfg = TransformerConfig.from_dict(with_attention_backend(cfg["model"], "auto"))

    fresh = init_fresh(model_cfg, cfg["init_seed"], cfg["dataset"]["sequence_length"])
    torch.cuda.empty_cache()
    released = load_released(model_cfg, ckpt_dir)
    assert released.keys() == fresh.keys(), "parameter names differ"

    counts = {s: 0 for s in STATUSES}
    rows = []
    for name, a in released.items():
        b = fresh[name]
        status = compare(name, a, b)
        counts[status] += 1
        rows.append({"name": name, "shape": list(a.shape), "status": status,
                     "max_abs_diff": (a - b).abs().max().item(),
                     "released_mean": a.mean().item(), "fresh_mean": b.mean().item(),
                     "released_std": a.std().item() if a.numel() > 1 else 0.0,
                     "fresh_std": b.std().item() if b.numel() > 1 else 0.0})

    gpu = torch.cuda.get_device_name()
    print(f"{args.size} on {gpu}: {len(rows)} tensors: " + ", ".join(f"{counts[s]} {s}" for s in STATUSES))
    for r in rows:
        if r["status"] == "MISMATCH":
            print(f"  MISMATCH {r['name']} {r['shape']} mean {r['released_mean']:.4g}/{r['fresh_mean']:.4g} "
                  f"std {r['released_std']:.4g}/{r['fresh_std']:.4g}")
    if counts["same-distribution"]:
        print("Some random tensors match only in distribution: expected on a different GPU model than the one the "
              "run was initialized on (CUDA random kernels size their grid by SM count).")
    if args.report:
        Path(args.report).write_text(json.dumps({"size": args.size, "gpu": gpu, "tensors": rows}, indent=1))
    dist.destroy_process_group()
    raise SystemExit(1 if counts["MISMATCH"] else 0)


if __name__ == "__main__":
    main()
