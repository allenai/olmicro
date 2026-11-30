#!/usr/bin/env python
"""Download a released Olmicro checkpoint.

    # olmo-core format (with optimizer + data-loader state; use it to resume or to start the next stage)
    python scripts/download_checkpoint.py --size 275m --stage 1 --step final --out ckpts/275m-stage1-final

    # transformers format (the same checkpoint as an HF model directory)
    python scripts/download_checkpoint.py --size 275m --stage 1 --step 5000 --out hf/275m-s1-5000 --format hf

The same downloads with the `hf` CLI:

    hf buckets sync hf://buckets/allenai/olmicro-275m-base/stage1/checkpoints/step0161186 ckpts/275m-stage1-final
    hf download allenai/olmicro-275m-base --revision stage1-step0161186 --local-dir hf/275m-stage1-final
"""

import argparse

from olmicro.checkpoints import SIZES, STAGES, checkpoint, download


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=SIZES, required=True, help="model size")
    ap.add_argument("--stage", type=int, choices=sorted(STAGES), required=True,
                    help="1 = pretrain, 2 = midtrain, 3 = long-context extension")
    ap.add_argument("--step", default="final", help="a released step, 'first' or 'final' (default)")
    ap.add_argument("--format", choices=["olmo-core", "hf"], default="olmo-core")
    ap.add_argument("--out", required=True, help="local directory")
    args = ap.parse_args()

    ckpt = checkpoint(args.size, args.stage, args.step)
    if args.format == "hf":
        from huggingface_hub import snapshot_download

        path = snapshot_download(ckpt.repo, revision=ckpt.revision, local_dir=args.out)
        print(f"{ckpt.repo}@{ckpt.revision} -> {path}")
    else:
        path = download(ckpt, args.out)
        print(f"{ckpt.bucket_url} -> {path}")


if __name__ == "__main__":
    main()
