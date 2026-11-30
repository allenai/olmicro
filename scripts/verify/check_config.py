#!/usr/bin/env python
"""V1: does `--dry-run` build the config each released run was launched with?

    python scripts/verify/check_config.py                      # all sizes and stages
    python scripts/verify/check_config.py --size 275m --stage 2 3
    python scripts/verify/check_config.py --reference-dir DIR  # local DIR/<size>/stage<k>/{config.json,data_paths.txt}

For every size and stage, builds the config the way `scripts/train/<stage>.py --dry-run --downstream-evals` does
(default flags plus the in-loop downstream evals, which the released runs had on and olmicro makes opt-in because
they need ai2-olmo-eval; building the config does not) and diffs it, key by key, against the `config.json` of the run's first released checkpoint
(hf://buckets/allenai/olmicro-<size>-base/stage<k>/checkpoints/step<first>/, cached in --work-dir). Every
difference is one of:

    IGNORED  run-specific, or redacted in the released configs (the IGNORED table below)
    ALLOWED  changes numerics only (attention kernel, microbatch, world size), or a field that only exists in
             olmo-core 2.6.0 at a value that does not change training (the ALLOWED table below)
    FAIL     anything else

The training files are compared one by one with the files the run read (the checkpoint's data_paths.txt, in
order), which are first checked against the run's own data spec (named data mix, globs, mixture sources and ratios).
This repo reads the public copies of those files, which live under other directory names: a public file matches
the run's file at the same position if it has the same file name, and the directory renaming is one-to-one (the
file sizes are compared by check_data.py). Where the public data is not yet the run's exact data (midtraining of
810m and 1.4b, every long-context extension), the recipe reads Olmo Hybrid 7B's public data for that stage
instead; the data comparison is then reported as SUBSTITUTE, not failed, and every other key is still compared.
Exits non-zero if anything fails. Needs no GPU and no training data.
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from olmo_core.data import DataMix

from olmicro.checkpoints import STAGES as STAGE_NAMES
from olmicro.checkpoints import checkpoint, download
from olmicro.model import SIZES, resolve_attn_backend
from olmicro.recipes import RECIPES, Stage, build_config
from olmicro.verify import EXACT_DATA, hero_reference, relative_data_path

STAGE_OF = {1: Stage.pretrain, 2: Stage.midtrain, 3: Stage.long_context}
GPUS_PER_NODE = 8

# Never compared (each key covers everything below it).
IGNORED = {
    "_CLASS_": "top-level class: the original launcher's experiment class vs. olmicro's (same fields)",
    "launch": "launcher settings of the original runs, removed from the released configs",
    "run_name": "run name, redacted",
    "dataset.work_dir": "local cache directory, redacted",
    "trainer.save_folder": "checkpoint directory, redacted",
    "trainer.work_dir": "local cache directory, redacted",
    "trainer.load_path": "location of the previous stage's checkpoint (--load-path), redacted",
    "trainer.cancel_check_interval": "how often ranks poll for a cancel request; no effect on training",
    "trainer.callbacks.wandb": "W&B logging: identity redacted in the release, opt-in here",
    "trainer.callbacks.lm_evaluator.eval_dataset.work_dir": "local cache directory, redacted",
    "trainer.callbacks.beaker": "job-tracking callback of the original runs' cluster launcher; no effect on training",
}
# Callbacks the original runs carried but had switched off; olmicro omits them. Checked to be disabled.
OMITTED_IF_DISABLED = ("profiler", "slack_notifier", "gap_monitor")

# (key pattern, required value of ours or ANY, reason)
ANY = object()
ALLOWED = [
    (r"model\.block_overrides\.\d+\.sequence_mixer\.backend", ANY,
     "attention kernel (--attn-backend): same computation, numerics only"),
    (r"train_module\.rank_microbatch_size", ANY,
     "tokens per GPU per forward pass: changes only the gradient-accumulation split, numerics only"),
    (r"trainer\.callbacks\.lm_evaluator\.eval_dataset\.mix_base_dir", ANY,
     "where the validation files are read from (--data-root): the same files, from the public mirror"),
    (r"model\.tie_word_embeddings", False,
     "new in olmo-core 2.6.0; False (separate input and output embeddings) is the released model"),
    (r"train_module\.ac_config\.determinism_check", "default",
     "new in olmo-core 2.6.0; read only by the wrapper-based activation-checkpointing modes, "
     "these runs use 'budget'"),
    (r"trainer\.callbacks\.lm_evaluator\.deterministic", True,
     "new in olmo-core 2.6.0; pins the eval batch order, which matters only for truncated evals "
     "(these evaluate the whole set); evals do not touch training"),
]

# The data spec, compared file by file in `compare_data`.
DATA_KEYS = (
    "dataset._CLASS_",
    "dataset.pinned_tokens",
    "dataset.paths",
    "dataset.metadata",
    "dataset.mix",
    "dataset.mix_base_dir",
    "dataset.expand_glob",
    "dataset.source_mixture_config.source_list",
)


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def readable(pattern: str) -> str:
    return pattern.replace(r"\d+", "N").replace("\\", "")


def under(key: str, prefixes) -> str | None:
    return next((p for p in prefixes if key == p or key.startswith(p + ".")), None)


rel = relative_data_path


def glob_regex(pattern: str) -> re.Pattern:
    """The translation olmo_core.io.glob_directory uses."""
    escaped = re.escape(pattern).replace(r"\*\*/", ".*").replace(r"\*\*", ".*").replace(r"\*", "[^/]*")
    return re.compile(f"^{escaped}$")


def in_glob_order(files: list[str], globs: list[str]) -> bool:
    """Whether `files` is how olmo-core resolves `globs`: each glob's matches, sorted, glob after glob."""
    i = 0
    for rx in map(glob_regex, globs):
        j = i
        while j < len(files) and rx.match(files[j]):
            j += 1
        if files[i:j] != sorted(files[i:j]):
            return False
        i = j
    return i == len(files)


def permuted(files: list[str], seed: int | None) -> list[str]:
    """olmo-core's `source_permutation_seed` shuffle."""
    if seed is None:
        return files
    order = list(range(len(files)))
    random.Random(seed).shuffle(order)
    return [files[i] for i in order]


def same_files(ours: list[str], seen: list[str]) -> str | None:
    """None if `ours` are `seen` under one-to-one renamed directories (same file names, same order), else why not."""
    if len(ours) != len(seen):
        return f"{len(ours):,} files vs. {len(seen):,} in the run's data_paths.txt"
    fwd: dict[str, str] = {}
    back: dict[str, str] = {}
    for i, (a, b) in enumerate(zip(ours, seen)):
        (da, _, na), (db, _, nb) = a.rpartition("/"), b.rpartition("/")
        if na != nb or fwd.setdefault(da, db) != db or back.setdefault(db, da) != da:
            return f"file {i}: {a} does not correspond to the run's {b}"
    return None


def compare_data(ours: dict, ref: dict, seen: list[str], exact: bool) -> tuple[list[str], str]:
    """Failures, and a one-line summary. `seen` is the run's data_paths.txt (relative paths)."""
    fails = []
    if "source_mixture_config" in ref:
        ref_src = ref["source_mixture_config"]["source_list"]["sources"]
        our_src = ours["source_mixture_config"]["source_list"]["sources"]
        fields = ("source_name", "target_ratio", "max_repetition_ratio", "max_source_fraction")
        if [[s[f] for f in fields] for s in ref_src] != [[s[f] for f in fields] for s in our_src]:
            fails.append("mixture sources (names, ratios or limits) differ")
        # The run's files, source by source, must be its globs' matches in olmo-core order.
        i = 0
        for r in ref_src:
            rx = [glob_regex(rel(g)) for g in r["paths"]]
            j = i
            while j < len(seen) and any(x.match(seen[j]) for x in rx):
                j += 1
            if j == i or not in_glob_order(seen[i:j], [rel(g) for g in r["paths"]]):
                fails.append(f"run's data_paths.txt, source {r['source_name']}: not its globs' matches in order")
            i = j
        if i != len(seen):
            fails.append("run's data_paths.txt has files outside the mixture's globs")
        files = [rel(p) for s in our_src for p in s["paths"]]
        spec = f"{len(our_src)} sources (names and ratios as in the run)"
        if pinned := ours.get("pinned_tokens"):
            mix = ours["source_mixture_config"]
            gbs = mix["global_batch_size"]
            want = -(-mix["requested_tokens"] // gbs) * gbs
            if sum(pinned) != want:
                fails.append(f"pinned selection holds {sum(pinned):,} tokens, the mixture {want:,}")
            spec += f", selection pinned ({sum(pinned):,} tokens)"
    else:
        files = [rel(p) for p in ours["paths"]] if ours.get("paths") else []
        if ref.get("mix"):
            mix_paths, labels = DataMix(ref["mix"]).build(ref["mix_base_dir"], ref["tokenizer"]["identifier"])
            if seen != [rel(p) for p in mix_paths]:
                fails.append(f"run's data_paths.txt differs from its data mix {ref['mix']}")
            if [m.get("label") for m in ours.get("metadata") or []] != labels:
                fails.append(f"file labels differ from data mix {ref['mix']}")
            spec = f"labels = data mix {ref['mix']}"
        elif ref.get("expand_glob"):
            if not in_glob_order(permuted_back(seen, ours.get("source_permutation_seed")), [rel(g) for g in ref["paths"]]):
                fails.append("run's data_paths.txt is not its globs' matches in olmo-core order")
            spec = "run's files = its globs' matches in olmo-core order"
        else:
            if seen != permuted([rel(p) for p in ref["paths"]], ours.get("source_permutation_seed")):
                fails.append("run's data_paths.txt differs from its paths")
            spec = "run's files = its paths"
    seed = ours.get("source_permutation_seed")
    shuffle = f", shuffled with seed {seed}" if seed is not None else ""
    if not exact:
        what = f"data mix {ours['mix']}" if ours.get("mix") else f"{len(files):,} files, {spec}"
        return fails, (f"SUBSTITUTE: reads Olmo Hybrid 7B's public data ({what}{shuffle}) instead of the run's "
                       f"{len(seen):,} files, which are not public yet")
    why = same_files(permuted(files, seed), seen)
    if why:
        fails.append(f"files differ from the run's data_paths.txt: {why}")
    return fails, f"{len(files):,} files: {spec}{shuffle}; = the run's data_paths.txt (public names)"


def permuted_back(files: list[str], seed: int | None) -> list[str]:
    """Inverse of `permuted`."""
    if seed is None:
        return files
    order = list(range(len(files)))
    random.Random(seed).shuffle(order)
    out = [""] * len(files)
    for k, i in enumerate(order):
        out[i] = files[k]
    return out


def check(size: str, k: int, ref: dict, seen: list[str], attn_backend: str) -> dict:
    stage = STAGE_OF[k]
    ours = build_config(
        size,
        stage,
        save_folder="runs/check",
        load_path=None if stage == Stage.pretrain else "ckpts/previous-stage-final",
        attn_backend=attn_backend,
        downstream_evals=True,  # on in the released runs; opt-in here (--downstream-evals)
    ).as_config_dict()
    a, b = flatten(ref), flatten(ours)
    allowed, fails = defaultdict(int), []
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key, "<absent>"), b.get(key, "<absent>")
        if under(key, DATA_KEYS):
            continue
        if under(key, IGNORED):
            continue
        cb = key.split(".")[2] if key.startswith("trainer.callbacks.") else None
        if (
            cb in OMITTED_IF_DISABLED
            and cb not in ours["trainer"]["callbacks"]
            and ref["trainer"]["callbacks"].get(cb, {}).get("enabled") is False
        ):
            continue
        if va == vb:
            continue
        rule = next((r for r in ALLOWED if re.fullmatch(r[0], key)), None)
        if rule and (rule[1] is ANY or vb == rule[1]):
            allowed[(readable(rule[0]), json.dumps(va), json.dumps(vb), rule[2])] += 1
        else:
            fails.append(f"{key}: {json.dumps(va)[:80]} -> {json.dumps(vb)[:80]}")

    data_fails, data_summary = compare_data(ours["dataset"], ref["dataset"], seen, exact=(size, k) in EXACT_DATA)
    fails += [f"data: {f}" for f in data_fails]

    recipe = RECIPES[size, stage]
    launch = ref.get("launch")
    ref_world = (launch["num_nodes"] * launch["num_gpus"] if launch
                 else hero_reference()[size][f"stage{k}"]["world_size_at_first_checkpoint"])  # fmt: skip
    our_world = recipe.nodes * GPUS_PER_NODE
    if ref_world != our_world:
        allowed[("world size", str(ref_world), str(our_world),
                 "numerics only: every data-parallel rank takes a fixed slice of the same global batch")] += 1  # fmt: skip
    world = f"original run {ref_world} GPUs, recipe {recipe.nodes} x {GPUS_PER_NODE} = {our_world}"
    return dict(fails=fails, allowed=allowed, data=data_summary, world=world)


def load_reference(size: str, k: int, args) -> tuple[str, dict, list[str]]:
    if args.reference_dir:
        d, label = args.reference_dir / size / f"stage{k}", str(args.reference_dir / size / f"stage{k}")
    else:
        ckpt = checkpoint(size, k, "first")
        d, label = args.work_dir / "configs" / ckpt.repo.split("/")[-1] / ckpt.bucket_prefix, ckpt.bucket_url
        files = ["config.json", "data_paths.txt"]
        if not all((d / f).exists() for f in files):
            download(ckpt, d, only=files)
    seen = [rel(p) for p in (d / "data_paths.txt").read_text().splitlines() if p]
    return label, json.loads((d / "config.json").read_text()), seen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=SIZES, nargs="+", default=list(SIZES))
    ap.add_argument("--stage", type=int, choices=sorted(STAGE_NAMES), nargs="+", default=sorted(STAGE_NAMES))
    ap.add_argument("--attn-backend", default="auto", help="as in the training scripts (default: %(default)s)")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/olmicro-verify"), help="download cache")
    ap.add_argument("--reference-dir", type=Path, help="compare to local configs instead of the released ones")
    args = ap.parse_args()

    print("V1: olmicro --dry-run --downstream-evals configs vs. the launch configs of the released runs")
    print(f"attention backend: {args.attn_backend} -> {resolve_attn_backend(args.attn_backend)} on this machine\n")
    rows = []
    for k in args.stage:
        for size in args.size:
            name = f"{size} stage {k} ({STAGE_NAMES[k]})"
            try:
                label, ref, seen = load_reference(size, k, args)
                r = check(size, k, ref, seen, args.attn_backend)
            except Exception as e:  # report and go on with the other runs
                rows.append((name, "FAIL", 0, 1))
                print(f"{name}: FAIL  {type(e).__name__}: {e}\n")
                continue
            result = "FAIL" if r["fails"] else "PASS"
            rows.append((name, result, len(r["allowed"]), len(r["fails"])))
            print(f"{name}: {result}  reference {label}")
            for f in r["fails"]:
                print(f"    FAIL     {f}")
            for (key, va, vb, why), n in sorted(r["allowed"].items()):
                print(f"    ALLOWED  {key}{f' ({n} keys)' if n > 1 else ''}: {va} -> {vb}  [{why}]")
            print(f"    data     {r['data']}")
            print(f"    world    {r['world']}\n")

    print(f"{'run':34} {'result':6} {'allowed':>7} {'failures':>8}")
    for name, result, n_allowed, n_fail in rows:
        print(f"{name:34} {result:6} {n_allowed:>7} {n_fail:>8}")
    print("\nIGNORED (never compared):")
    for key, why in IGNORED.items():
        print(f"    {key}: {why}")
    for cb in OMITTED_IF_DISABLED:
        print(f"    trainer.callbacks.{cb}: disabled in the original run (checked), omitted by olmicro")
    print("ALLOWED (reported, not failed):")
    for pattern, value, why in ALLOWED:
        print(f"    {readable(pattern)}{'' if value is ANY else f' = {json.dumps(value)}'}: {why}")
    print("    world size (recipe nodes x 8 vs. the original run): numerics only")
    failed = sum(r[1] == "FAIL" for r in rows)
    print(f"\n{len(rows) - failed}/{len(rows)} PASS")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
