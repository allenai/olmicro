"""
Stage 3 of Olmicro: long-context extension to 65,536-token sequences on 100B tokens.

Work in progress: this recipe reads Olmo Hybrid's public long-context mix, a different sample from the released
runs' data (which is not public yet), so it does not reproduce them exactly. See README.md.

Starts from the final midtrain checkpoint with a fresh optimizer and step counter, as the released
runs did (see src/olmicro/recipes.py and docs/training.md):

    python scripts/download_checkpoint.py --size 275m --stage 2 --step final --out ckpts/275m-s2-final

    # print the full config (JSON) and exit; needs no GPU and no data access
    python scripts/train/long_context.py --size 275m --save-folder runs/275m-lc \\
        --load-path ckpts/275m-s2-final --dry-run

    # train (the original 275m run used 1 node)
    torchrun --nproc-per-node 8 scripts/train/long_context.py --size 275m \\
        --save-folder runs/275m-lc --load-path ckpts/275m-s2-final

The 1.4b recipe splits each sequence over 4 GPUs (Ulysses context parallelism), so it needs a world
size divisible by 4. Re-running the same command continues from the latest checkpoint in
--save-folder; --resume continues from a released long-context extension checkpoint instead.
"""

import os
import sys

from olmicro.recipes import Stage, main

WIP = ("Olmicro long-context extension is work in progress: it reads Olmo Hybrid's public long-context mix, a different sample from the released runs' data, so it does not reproduce them exactly. See README.md.")

if __name__ == "__main__":
    if os.environ.get("RANK", "0") == "0":
        print(f"NOTE: {WIP}", file=sys.stderr)
    main(Stage.long_context, __doc__)
