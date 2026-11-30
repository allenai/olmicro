"""
Training data for each stage, read from the public mirror ``https://olmo-data.org`` (or a copy of it with the same
layout, via ``--data-root``).

- Stage 1 (pretrain): ``data_lists/pretrain.txt``, olmo-core's OLMo-mix-0925-official. These are the exact files
  the released runs trained on, in the same order, so the data order and the dataset fingerprint are theirs.
- Stage 2 (midtrain): ``data_lists/midtrain.yaml``, olmo-core's OLMo-midtraining-mix-0925-ingredient2-100B (Olmo
  Hybrid 7B's midtraining data) with the per-file selection pinned. For 275m, 450m and 2.7b this is exactly the
  data the released runs trained on; 810m and 1.4b drew a slightly different selection (0.18% of tokens differ),
  which is not public yet.
- Stage 3 (long-context extension): olmo-core's OLMo-longmino-mix-0925 (Olmo Hybrid 7B's long-context data). The
  released runs packed a larger pool of long documents that is not public yet, so this stage continues training
  correctly but does not reproduce the runs step for step.

Only the file *names* and *sizes* (for midtraining, the selected sizes) enter olmo-core's dataset fingerprint, so a
copy of the files under any root gives the same data order.
"""

from dataclasses import dataclass, field
from importlib.resources import files
from typing import List

import yaml
from olmo_core.data import (
    DataMix,
    InstanceFilterConfig,
    NumpyFSLDatasetConfig,
    NumpyPackedFSLDatasetConfig,
    TokenizerConfig,
)
from olmo_core.data.numpy_dataset import NumpyDatasetBase, NumpyFSLDatasetMixture
from olmo_core.data.source_mixture import (
    SourceMixtureConfig,
    SourceMixtureDatasetConfig,
    SourceMixtureList,
)
from olmo_core.exceptions import OLMoConfigurationError

PUBLIC_DATA_ROOT = "https://olmo-data.org"
DEFAULT_DATA_ROOT = PUBLIC_DATA_ROOT
DATA_LISTS = files("olmicro") / "data_lists"

MIDTRAIN_TOKENS = 100_000_000_000  # the mixture's requested size
MIDTRAIN_MIX_SEED = 1337  # the mixture's seed, as in the runs (it does not change which tokens are read)
LONG_CONTEXT_MIX = DataMix.OLMo_longmino_mix_0925
LONG_CONTEXT_PERMUTATION_SEED = 123  # shuffles the file order before packing
LONG_CONTEXT_GROUP_SIZE = 8  # files packed together


def _join(data_root: str, path: str) -> str:
    return f"{data_root.rstrip('/')}/{path}"


def _read_lines(name: str) -> list[str]:
    text = (DATA_LISTS / name).read_text()
    return [line for line in text.splitlines() if line and not line.startswith("#")]


def _load_yaml(name: str) -> dict:
    with (DATA_LISTS / name).open() as f:
        return yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def _requested_tokens(global_batch_size: int) -> int:
    """The mixture's size after olmo-core rounds the requested tokens up to whole batches."""
    return -(-MIDTRAIN_TOKENS // global_batch_size) * global_batch_size


@dataclass
class PinnedMixtureDatasetConfig(NumpyFSLDatasetConfig):
    """
    A midtraining mixture whose per-file selection is pinned instead of recomputed.

    ``source_mixture_config`` describes the mixture as the original runs configured it (sources, ratios, requested
    tokens, global batch size, seed), with the public files as paths. olmo-core would recompute the selection from
    the full source files, which are not public; each public file holds just the selected tokens (a prefix of the
    original file), so the selection is given as ``pinned_tokens``, one count per file in source order. The dataset
    is the ``NumpyFSLDatasetMixture`` olmo-core builds, reading the first ``pinned_tokens[i]`` tokens of file ``i``.
    """

    pinned_tokens: List[int] = field(default_factory=list)

    def validate(self):
        if self.sequence_length <= 0:
            raise OLMoConfigurationError("'sequence_length' must be positive")
        if self.source_mixture_config is None or self.paths is not None or self.mix is not None:
            raise OLMoConfigurationError("set only 'source_mixture_config' (and 'pinned_tokens')")
        n = sum(len(s.paths) for s in self.source_mixture_config.source_list.sources)
        if len(self.pinned_tokens) != n:
            raise OLMoConfigurationError(f"{len(self.pinned_tokens)} pinned token counts for {n} files")

    def build(self) -> NumpyDatasetBase:
        self.validate()
        src_mix = self.source_mixture_config
        assert src_mix is not None
        src_mix.source_list.validate()
        paths = [p for s in src_mix.source_list.sources for p in s.paths]
        dataset = NumpyFSLDatasetMixture(
            *paths,
            seed=src_mix.seed,
            path_offset_index={(p, i): t for i, (p, t) in enumerate(zip(paths, self.pinned_tokens))},
            sequence_length=self.sequence_length,
            max_target_sequence_length=self.max_target_sequence_length,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            vocab_size=self.tokenizer.vocab_size,
            dtype=self.get_dtype(),
            metadata=self.metadata,
            include_instance_metadata=self.include_instance_metadata,
            generate_doc_lengths=self.generate_doc_lengths,
            bos_token_id=self.tokenizer.bos_token_id,
            instance_filter_config=self.instance_filter_config,
        )
        return self._finalize(dataset)


def pretrain_dataset(
    *, data_root: str, tokenizer: TokenizerConfig, sequence_length: int, work_dir: str
) -> NumpyFSLDatasetConfig:
    """Stage 1: OLMo-mix-0925 (950 files, public as OLMo-mix-0925-official), chunked into fixed-length instances."""
    rows = [line.split(",") for line in _read_lines("pretrain.txt")]
    return NumpyFSLDatasetConfig(
        tokenizer=tokenizer,
        paths=[_join(data_root, path) for _, path in rows],
        # The labels olmo-core attaches when it builds the same files from the named data mix the runs used.
        metadata=[{"label": label} for label, _ in rows],
        sequence_length=sequence_length,
        max_target_sequence_length=sequence_length,
        instance_filter_config=InstanceFilterConfig(),
        work_dir=work_dir,
    )


def midtrain_dataset(
    *,
    data_root: str,
    tokenizer: TokenizerConfig,
    sequence_length: int,
    global_batch_size: int,
    work_dir: str,
) -> PinnedMixtureDatasetConfig:
    """
    Stage 2: the 61-source midtraining mixture, 100B tokens. olmo-core's mixture builder takes from each source a
    share of every file to reach the source's ``target_ratio``, rounded to whole batches, so the selection depends
    on ``global_batch_size``; ``midtrain.yaml`` pins it for the batch sizes the runs used.
    """
    spec = _load_yaml("midtrain.yaml")
    columns = {_requested_tokens(b): i for i, b in enumerate(spec["tokens_by_global_batch_size"], start=1)}
    col = columns.get(_requested_tokens(global_batch_size))
    if col is None:
        raise OLMoConfigurationError(
            f"midtrain.yaml pins the selection for global batch sizes {spec['tokens_by_global_batch_size']} "
            f"(and any size that rounds 100B tokens the same way), not {global_batch_size}"
        )
    source_list = SourceMixtureList(
        sources=[
            SourceMixtureConfig(
                source_name=s["source_name"],
                target_ratio=s["target_ratio"],
                paths=[_join(data_root, f[0]) for f in s["files"]],
            )
            for s in spec["sources"]
        ]
    )
    return PinnedMixtureDatasetConfig(
        source_mixture_config=SourceMixtureDatasetConfig(
            source_list=source_list,
            requested_tokens=MIDTRAIN_TOKENS,
            global_batch_size=global_batch_size,
            processes=16,
            seed=MIDTRAIN_MIX_SEED,
        ),
        pinned_tokens=[int(f[col]) for s in spec["sources"] for f in s["files"]],
        paths=None,
        mix=None,
        mix_base_dir=None,
        tokenizer=tokenizer,
        sequence_length=sequence_length,
        instance_filter_config=InstanceFilterConfig(),
        work_dir=work_dir,
    )


def long_context_dataset(
    *, data_root: str, tokenizer: TokenizerConfig, sequence_length: int, work_dir: str
) -> NumpyPackedFSLDatasetConfig:
    """
    Stage 3: long documents packed (best-fit) into full-length instances, from groups of 8 files after a seeded
    shuffle, as in the runs. Reads OLMo-longmino-mix-0925 (1,000 files, about 100B tokens). If packing yields fewer
    instances than the stage's 100B-token budget needs, olmo-core's trainer starts a second epoch (reshuffled).
    """
    return NumpyPackedFSLDatasetConfig.from_data_mix(
        LONG_CONTEXT_MIX,
        tokenizer=tokenizer,
        mix_base_dir=data_root,
        source_permutation_seed=LONG_CONTEXT_PERMUTATION_SEED,
        source_group_size=LONG_CONTEXT_GROUP_SIZE,
        sequence_length=sequence_length,
        instance_filter_config=InstanceFilterConfig(),
        work_dir=work_dir,
    )
