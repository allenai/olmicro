#!/usr/bin/env python
"""V3: is the data at `--data-root` exactly the data the released runs trained on?

    python scripts/verify/check_data.py --size 275m --stage 1        # from https://olmo-data.org
    python scripts/verify/check_data.py --stage 1 2                  # every size whose data is public

Builds the stage's training dataset exactly as `scripts/train/*.py` would (this repo's recipe and pinned file
lists, olmo-core's own dataset builder) and compares its fingerprint with the one the original run recorded in its
trainer state. The fingerprint hashes the dataset type, tokenizer fields, and every file's name and size (for
midtraining, the tokens taken from it), in order, so a missing, extra, reordered or different-length file changes it.
For midtraining it also checks that every file under `--data-root` holds at least the tokens the mixture takes from
it. It reads file sizes only, no data.

Covered: stage 1 of every size and stage 2 of 275m, 450m and 2.7b, whose public data is the runs' exact data. The
other runs (810m/1.4b midtraining, every long-context extension) train on Olmo Hybrid 7B's public data for that
stage; their exact data is being uploaded, and they are skipped.

Data order follows from the fingerprint plus the data-loader seed and global batch size, which
`check_config.py` compares, and does not depend on the number of GPUs.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

from olmo_core.io import get_file_size

from olmicro.checkpoints import SIZES, STAGES
from olmicro.data import DEFAULT_DATA_ROOT
from olmicro.verify import EXACT_DATA, NOT_EXACT_MESSAGE, build_dataset, hero_reference


def size_or_missing(path: str) -> int:
    try:
        return get_file_size(path)
    except Exception:  # missing or unreadable
        return -1


def short_files(dataset) -> list[str]:
    """Midtraining files under the data root that hold fewer tokens than the mixture takes from them."""
    paths = list(dataset.paths)
    with ThreadPoolExecutor(64) as pool:
        sizes = list(pool.map(size_or_missing, paths))
    return [p for p, have, need in zip(paths, sizes, dataset.file_sizes) if have < need]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=SIZES, nargs="+", default=list(SIZES))
    ap.add_argument("--stage", type=int, choices=sorted(STAGES), nargs="+", default=[1, 2])
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                    help="where the training data is read from (default: %(default)s)")
    ap.add_argument("--work-dir", default="/tmp/olmicro-verify")
    args = ap.parse_args()

    failed = checked = 0
    for size in args.size:
        for stage in args.stage:
            if (size, stage) not in EXACT_DATA:
                print("skipped: " + NOT_EXACT_MESSAGE.format(size=size, stage=stage, name=STAGES[stage]))
                continue
            # Midtraining: preparing the dataset would read every file in full; the fingerprint needs only sizes.
            dataset, _ = build_dataset(size, stage, args.data_root, args.work_dir, prepare=stage == 1)
            want = hero_reference()[size][f"stage{stage}"]["dataset_fingerprint"]
            ok = dataset.fingerprint == want
            extra = ""
            if stage == 2:
                short = short_files(dataset)
                ok = ok and not short
                extra = f", all {len(dataset.paths):,} files present and long enough" if not short else (
                    f", {len(short)} files missing or too short under {args.data_root} (first: {short[0]})")
            checked += 1
            failed += not ok
            print(f"{size} stage {stage} ({STAGES[stage]}): {len(dataset.paths)} files, {len(dataset):,} instances, "
                  f"fingerprint {dataset.fingerprint[:12]} {'== released' if dataset.fingerprint == want else '!= released ' + want[:12]}"
                  f"{extra}")
    print(f"{checked - failed}/{checked} OK")
    raise SystemExit(1 if failed or not checked else 0)


if __name__ == "__main__":
    main()
