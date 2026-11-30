#!/usr/bin/env python
"""V5/V6: does training with this repo continue exactly where a released run was, step by step?

    # V5: train pretraining's first 20 steps from the released step-0 checkpoint (the run's own initialization)
    python scripts/verify/check_training.py --size 275m --stage 1 --from-step 0 --steps 20 --data-root https://olmo-data.org
    # V6: resume the released step-1000 checkpoint (weights, optimizer, data position) for 20 steps
    python scripts/verify/check_training.py --size 275m --stage 1 --from-step 1000 --steps 20 --data-root https://olmo-data.org

Downloads the released olmo-core checkpoint, runs this stage's training script on it with `torchrun` (`--resume`, or
for step 0 of stages 2 and 3 `--load-path` with the previous stage's final checkpoint, as the original runs did),
stops after `--steps` steps, and compares every step's training loss, learning rate and gradient norm with what the
original run logged (scripts/verify/reference/early_loss/, steps 1 to about 5,000). Supported where the public
data is the run's exact data: stage 1 of every size and stage 2 of 275m, 450m and 2.7b.

Starting from the released step-0 weights instead of a fresh initialization keeps the GPU model out of the comparison
(random initialization differs between GPU models; see check_init.py). The learning rate must match exactly. The loss
cannot match bitwise (different GPU count, kernels and library versions than the original run), but drifts slowly;
for reference, two launches of the same original run with different micro-batch sizes differed by 4.8e-4 on average
over 200 steps.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from olmicro.checkpoints import SIZES, checkpoint, download
from olmicro.data import DEFAULT_DATA_ROOT
from olmicro.verify import REFERENCE_DIR, STAGE_NAMES, require_exact_data

SCRIPTS = {1: "pretrain.py", 2: "midtrain.py", 3: "long_context.py"}


def reference(size: str, stage: int) -> dict[int, dict[str, float]]:
    import csv

    with open(REFERENCE_DIR / "early_loss" / f"{size}_stage{stage}.csv") as f:
        return {int(r["step"]): {k: float(r[k]) for k in ("train_ce", "lr", "grad_norm")} for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=SIZES, required=True)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--from-step", type=int, default=0, help="a released step of this stage, or 0")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="where the training data is read from (default: %(default)s)")
    ap.add_argument("--nproc", type=int, default=1, help="GPUs to train on (the data order does not depend on it)")
    ap.add_argument("--work-dir", default="/tmp/olmicro-verify")
    ap.add_argument("--mean-tol", type=float, default=2e-3, help="max mean |loss difference|")
    ap.add_argument("--max-tol", type=float, default=1e-2, help="max |loss difference| at any step")
    args = ap.parse_args()

    require_exact_data(args.size, args.stage)
    ref = reference(args.size, args.stage)
    steps = range(args.from_step + 1, args.from_step + args.steps + 1)
    if missing := [s for s in steps if s not in ref]:
        raise SystemExit(f"the reference has no logged loss for steps {missing[0]}..; pick an earlier --from-step")

    work = Path(args.work_dir)
    if args.from_step == 0 and args.stage > 1:
        ckpt = checkpoint(args.size, args.stage - 1, "final")
        start = ["--load-path"]
    else:
        ckpt = checkpoint(args.size, args.stage, args.from_step)
        start = ["--resume"]
    ckpt_dir = download(ckpt, work / args.size / ckpt.bucket_prefix)
    run_dir = work / "runs" / f"{args.size}-stage{args.stage}-from{args.from_step}"
    shutil.rmtree(run_dir, ignore_errors=True)  # a save folder with checkpoints would be resumed instead
    run_dir.parent.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc-per-node={args.nproc}",
           str(Path(__file__).resolve().parents[1] / "train" / SCRIPTS[args.stage]),
           "--size", args.size, "--save-folder", str(run_dir), *start, str(ckpt_dir),
           "--data-root", args.data_root, "--work-dir", str(work / "dataset-cache-train"),
           "--no-evals", "--step-metrics",
           f"--trainer.hard_stop={{value: {steps[-1]}, unit: steps}}"]
    print(f"training {args.size} {STAGE_NAMES[args.stage]} from {ckpt.repo}@{ckpt.revision} for {args.steps} steps; "
          f"log: {run_dir}.log", flush=True)
    with open(f"{run_dir}.log", "w") as log:
        if subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ).returncode:
            raise SystemExit(f"training failed; see {run_dir}.log")

    print(f"{'step':>6} {'loss':>9} {'logged':>9} {'|diff|':>9} {'lr rel.diff':>11} {'grad norm':>9} {'logged':>9}")
    diffs, lr_bad = [], 0
    for s in steps:
        m = json.loads((run_dir / f"metrics_step{s}.json").read_text())
        ce, lr, gn = m["train/CE loss"], m["optim/LR (group 0)"], m["optim/total grad norm"]
        r = ref[s]
        diffs.append(abs(ce - r["train_ce"]))
        lr_rel = abs(lr - r["lr"]) / max(abs(r["lr"]), 1e-12)
        lr_bad += lr_rel > 1e-4  # the reference stores 6 significant digits
        print(f"{s:>6} {ce:>9.5f} {r['train_ce']:>9.5f} {diffs[-1]:>9.2e} {lr_rel:>11.1e} {gn:>9.4f} {r['grad_norm']:>9.4f}")
    mean = sum(diffs) / len(diffs)
    ok = not lr_bad and mean <= args.mean_tol and max(diffs) <= args.max_tol
    print(f"loss |diff|: mean {mean:.2e}, max {max(diffs):.2e}; learning rate matches at "
          f"{len(diffs) - lr_bad}/{len(diffs)} steps -> {'OK' if ok else 'MISMATCH'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
