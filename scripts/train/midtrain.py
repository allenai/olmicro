"""
Stage 2 of Olmicro: midtraining on 100B tokens of a 61-source mixture.

Starts from the final pretrain checkpoint with a fresh optimizer and step counter, as the released
runs did (see src/olmicro/recipes.py and docs/training.md):

    python scripts/download_checkpoint.py --size 275m --stage 1 --step final --out ckpts/275m-s1-final

    # print the full config (JSON) and exit; needs no GPU and no data access
    python scripts/train/midtrain.py --size 275m --save-folder runs/275m-midtrain \\
        --load-path ckpts/275m-s1-final --dry-run

    # train (the original 275m run used 1 node)
    torchrun --nproc-per-node 8 scripts/train/midtrain.py --size 275m \\
        --save-folder runs/275m-midtrain --load-path ckpts/275m-s1-final

    # or continue from a released midtrain checkpoint (weights, optimizer, step and data position)
    torchrun --nproc-per-node 8 scripts/train/midtrain.py --size 275m \\
        --save-folder runs/275m-midtrain --resume ckpts/275m-s2-20000

Re-running the same command continues from the latest checkpoint in --save-folder. Any config field
can be overridden with a dotted flag, e.g. --train_module.rank_microbatch_size=8192.
"""

from olmicro.recipes import Stage, main

if __name__ == "__main__":
    main(Stage.midtrain, __doc__)
