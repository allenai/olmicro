"""Helpers for the reproduction checks in `scripts/verify/`: released configs, datasets and batches, built with
olmo-core's own config classes so the checks exercise the same code path as training."""

from __future__ import annotations

import csv
import json
import re
from functools import cache
from pathlib import Path
from typing import Any

from olmicro.checkpoints import Checkpoint, checkpoint, download

REFERENCE_DIR = Path(__file__).resolve().parents[2] / "scripts" / "verify" / "reference"


def relative_data_path(path: str) -> str:
    """A data path without its root, when the root is a URL (`scheme://host/`). The released configs and
    `data_paths.txt` files name the storage bucket the original runs read from; this repo's lists use the public
    mirror. Comparisons between the two go through this."""
    return re.sub(r"^[a-z0-9]+://[^/]+/", "", path)


@cache
def hero_reference() -> dict:
    """Seeds, batch sizes, dataset fingerprints and step-1 losses of the original runs, per size and stage."""
    return json.loads((REFERENCE_DIR / "hero_runs.json").read_text())


def early_loss(size: str, stage: int) -> dict[int, float]:
    """Training CE loss logged by the original run, per step (steps 1 to about 5,000)."""
    with open(REFERENCE_DIR / "early_loss" / f"{size}_stage{stage}.csv") as f:
        return {int(r["step"]): float(r["train_ce"]) for r in csv.DictReader(f)}


def released_config(ckpt: Checkpoint, work_dir: str | Path) -> dict[str, Any]:
    """The `config.json` stored with a released olmo-core checkpoint (the run's full experiment config)."""
    d = download(ckpt, Path(work_dir) / "configs" / ckpt.repo.split("/")[-1] / ckpt.bucket_prefix,
                 only=["config.json"])
    return json.loads((d / "config.json").read_text())


def stage_config(size: str, stage: int, work_dir: str | Path) -> dict[str, Any]:
    """Experiment config of a main-suite stage, from its first released checkpoint."""
    return released_config(checkpoint(size, stage, "first"), work_dir)


def remap(obj: Any, old: str, new: str) -> Any:
    """Replace the `old` prefix of every string in a nested config (e.g. a data root)."""
    if isinstance(obj, str):
        return new + obj[len(old):] if obj.startswith(old) else obj
    if isinstance(obj, list):
        return [remap(x, old, new) for x in obj]
    if isinstance(obj, dict):
        return {k: remap(v, old, new) for k, v in obj.items()}
    return obj


def with_attention_backend(model_cfg: dict[str, Any], backend: str = "auto") -> dict[str, Any]:
    """Model config with every attention backend replaced. "auto" picks the FlashAttention generation for this
    GPU (the released runs used FlashAttention 3 on H100 and 4 on B200), or PyTorch SDPA if it is not installed;
    all compute the same function here (no intra-document masking)."""
    if backend == "auto":
        from olmicro.model import resolve_attn_backend

        backend = str(resolve_attn_backend("auto"))
    if isinstance(model_cfg, dict):
        return {k: (backend if k == "backend" and isinstance(v, str) else with_attention_backend(v, backend))
                for k, v in model_cfg.items()}
    if isinstance(model_cfg, list):
        return [with_attention_backend(x, backend) for x in model_cfg]
    return model_cfg


STAGE_NAMES = {1: "pretrain", 2: "midtrain", 3: "long-context"}

# (size, stage) whose public training data is exactly what the released run trained on (see olmicro.data). The
# others (810m/1.4b midtraining, every long-context extension) read Olmo Hybrid 7B's public data for that stage, so
# their data order cannot match the released run; the exact data is being uploaded.
EXACT_DATA = {(size, 1) for size in ("275m", "450m", "810m", "1.4b", "2.7b")} | {
    (size, 2) for size in ("275m", "450m", "2.7b")
}
NOT_EXACT_MESSAGE = (
    "{size} stage {stage} ({name}) trains on Olmo Hybrid 7B's public data for this stage, not on the exact data of "
    "the released run (that data is being uploaded to https://olmo-data.org), so it cannot be compared with the "
    "run step for step. The released checkpoints of every stage can be downloaded with scripts/download_checkpoint.py."
)


def require_exact_data(size: str, stage: int) -> None:
    """Exit with an explanation if this stage's public data is not the released run's exact data."""
    if (size, stage) not in EXACT_DATA:
        raise SystemExit(NOT_EXACT_MESSAGE.format(size=size, stage=stage, name=STAGE_NAMES[stage]))


def recipe_config(size: str, stage: int, data_root: str, work_dir: str | Path):
    """This repo's experiment config for a size and stage: exactly what `scripts/train/*.py` would run, including
    the pinned data file lists (which, unlike the globs in the released configs, also reproduce the 12,197-file
    midtraining data of 810M and 1.4B)."""
    from olmicro.recipes import Stage, build_config

    return build_config(size, Stage(STAGE_NAMES[stage]), save_folder=str(Path(work_dir) / "unused-save-folder"),
                        data_root=data_root, work_dir=str(Path(work_dir) / "dataset-cache"), in_loop_evals=False)


def build_dataset(size: str, stage: int, data_root: str, work_dir: str | Path, *, prepare: bool = True):
    """Build (and, by default, `prepare()`) the recipe's training dataset, reading data from `data_root`.
    Returns the dataset and the experiment config it came from. Preparing a midtraining dataset reads every file
    in full (olmo-core indexes the documents of each one), so checks that need only sizes skip it."""
    cfg = recipe_config(size, stage, data_root, work_dir)
    dataset = cfg.dataset.build()
    if prepare:
        dataset.prepare()
    return dataset, cfg


def rank_batch(dataset, cfg, *, batch_index: int, world_size: int, rank: int,
               work_dir: str | Path) -> dict[str, Any]:
    """Batch `batch_index` (0-based; it is trained at step batch_index + 1) as data-parallel rank `rank` of
    `world_size` saw it, with the data-loader settings of experiment config `cfg`."""
    from olmo_core.data import DataCollator
    from olmo_core.data.data_loader import NumpyDataLoaderBase

    loader = NumpyDataLoaderBase.wrap_numpy_dataset(
        dataset,
        global_batch_size=cfg.data_loader.global_batch_size,
        collator=DataCollator(pad_token_id=dataset.pad_token_id, vocab_size=dataset.vocab_size),
        work_dir=str(Path(work_dir) / "dataset-cache"),
        dp_world_size=world_size,
        dp_rank=rank,
        fs_local_rank=0,
        seed=cfg.data_loader.seed,
        num_threads=8,
        num_workers=0,
        target_device_type="cpu",
    )
    loader.reshuffle(epoch=1)
    loader.batches_processed = batch_index
    batch = next(iter(loader))
    loader.reset()
    return batch
