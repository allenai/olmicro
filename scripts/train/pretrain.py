"""
Stage 1 of Olmicro: pretraining from scratch on OLMo-mix-0925.

Same model, data, data order, seeds and hyperparameters as the released runs (see
src/olmicro/recipes.py and docs/training.md). Run it with torchrun on any number of 8-GPU nodes:

    # print the full config (JSON) and exit; needs no GPU and no data access
    python scripts/train/pretrain.py --size 275m --save-folder runs/275m-pretrain --dry-run

    # train (the original 275m run used 4 nodes)
    torchrun --nnodes 4 --nproc-per-node 8 --rdzv-backend c10d --rdzv-endpoint $HEAD:29500 \\
        scripts/train/pretrain.py --size 275m --save-folder gs://my-bucket/275m-pretrain

    # continue from a released checkpoint (weights, optimizer, step and data position)
    python scripts/download_checkpoint.py --size 275m --stage 1 --step 50000 --out ckpts/275m-s1-50000
    torchrun ... scripts/train/pretrain.py --size 275m --save-folder ... --resume ckpts/275m-s1-50000

Re-running the same command continues from the latest checkpoint in --save-folder. Any config field
can be overridden with a dotted flag, e.g. --trainer.max_duration.value=1000
--trainer.max_duration.unit=steps or --train_module.rank_microbatch_size=8192.
"""

from olmicro.recipes import Stage, main

if __name__ == "__main__":
    main(Stage.pretrain, __doc__)
