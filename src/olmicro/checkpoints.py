"""Find and download released Olmicro checkpoints.

Every checkpoint is published twice under the same name, `allenai/olmicro-<size>-base`:

- HF model repo, branch `stage<k>-step<7-digit step>`: transformers format (`from_pretrained(revision=...)`).
  `main` is the final long-context extension (stage 3) checkpoint.
- HF bucket, `stage<k>/checkpoints/step<7-digit step>/`: the olmo-core checkpoint with optimizer, trainer and
  data-loader state, for resuming training. Same layout as an olmo-core save folder.

Stages: 1 = pretrain, 2 = midtrain, 3 = long-context extension. The list of released checkpoints is read from the
model repo's branches (one Hub call per model size, cached).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

SIZES = ("275m", "450m", "810m", "1.4b", "2.7b")
STAGES = {1: "pretrain", 2: "midtrain", 3: "long-context extension"}
BRANCH = re.compile(r"stage([123])-step(\d{7})")


@dataclass(frozen=True)
class Checkpoint:
    repo: str
    stage: int
    step: int

    @property
    def revision(self) -> str:
        """Branch of the HF model repo holding this checkpoint in transformers format."""
        return f"stage{self.stage}-step{self.step:07d}"

    @property
    def bucket_prefix(self) -> str:
        return f"stage{self.stage}/checkpoints/step{self.step:07d}"

    @property
    def bucket_url(self) -> str:
        """`hf://buckets/...` path of the olmo-core checkpoint (with optimizer and data-loader state)."""
        return f"hf://buckets/{self.repo}/{self.bucket_prefix}"


def main_suite_repo(size: str) -> str:
    if size not in SIZES:
        raise ValueError(f"unknown size {size!r}; expected one of {SIZES}")
    return f"allenai/olmicro-{size}-base"


@cache
def _branches(repo: str) -> tuple[str, ...]:
    """Branch names of a model repo; every released checkpoint is one `stage<k>-step<7 digits>` branch."""
    from huggingface_hub import HfApi

    return tuple(b.name for b in HfApi().list_repo_refs(repo).branches)


def released_steps(size: str, stage: int) -> list[int]:
    """Released steps of one stage of one model size, ascending."""
    repo = main_suite_repo(size)
    steps = sorted(int(m[2]) for b in _branches(repo) if (m := BRANCH.fullmatch(b)) and int(m[1]) == stage)
    if not steps:
        raise ValueError(f"no released checkpoints for {repo} stage {stage}")
    return steps


def checkpoint(size: str, stage: int, step: int | str = "final") -> Checkpoint:
    """A released checkpoint of model `size` (e.g. `275m`); `step` is an int, `"first"` or `"final"`."""
    repo = main_suite_repo(size)
    steps = released_steps(size, stage)
    if step == "final":
        step = steps[-1]
    elif step == "first":
        step = steps[0]
    step = int(step)
    if step not in steps:
        raise ValueError(f"{repo} stage {stage} has no released step {step}; nearest: "
                         f"{min(steps, key=lambda s: abs(s - step))}")
    return Checkpoint(repo, stage, step)


def download(ckpt: Checkpoint, out_dir: str | Path, *, only: list[str] | None = None) -> Path:
    """Download the olmo-core checkpoint to `out_dir` (an olmo-core checkpoint dir you can pass as a load
    path). `only` limits it to some files, e.g. ["config.json"]. Re-running skips files already present."""
    from huggingface_hub import HfApi

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    if only:
        api.download_bucket_files(ckpt.repo, [(f"{ckpt.bucket_prefix}/{f}", out / f) for f in only],
                                  raise_on_missing_files=True)
    else:
        api.sync_bucket(ckpt.bucket_url, str(out), quiet=True)
    return out
