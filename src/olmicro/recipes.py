"""
Training recipes of the released Olmicro models: one row per model size and training stage.

Every value below is the one the original run used, taken from the ``config.json`` saved in its first
released checkpoint.
The three stages run back to back:

1. ``pretrain``: OLMo-mix-0925, 100x the Chinchilla token budget (2,000 tokens per non-embedding
   parameter), 8,192-token sequences, cosine schedule with warmup and a final linear decay.
2. ``midtrain``: 100B tokens of a 61-source mixture, 8,192-token sequences. Starts from the pretrain
   final checkpoint with a fresh optimizer; linear warmup, then linear decay to zero.
3. ``long-context`` (long-context extension): 100B tokens of long documents, 65,536-token sequences. Starts from the midtrain
   final checkpoint with a fresh optimizer; same schedule shape as midtraining.

Seeds (identical for every size): ``init_seed`` 12536 (global RNGs), ``model.init_seed`` 0 (weight
init), data-loader seed 34521 (pretrain, long-context extension) or 1337 (midtrain, which also samples the
mixture with seed 1337); long-context extension shuffles its files with seed 123 before packing.

``main()`` is the command line shared by ``scripts/train/{pretrain,midtrain,long_context}.py``.
"""

import argparse
import importlib.util
import json
from dataclasses import dataclass
from typing import cast

from olmo_core.config import Config, DType, StrEnum
from olmo_core.data import (
    DataMix,
    NumpyDataLoaderConfig,
    NumpyDatasetConfig,
    NumpyPaddedFSLDatasetConfig,
    TokenizerConfig,
)
from olmo_core.distributed.parallel import DataParallelType
from olmo_core.eval.task_groups import TASK_GROUPS
from olmo_core.float8 import Float8Config
from olmo_core.io import is_url
from olmo_core.nn.lm_head import LMLossImplementation
from olmo_core.nn.transformer import TransformerActivationCheckpointingMode, TransformerConfig
from olmo_core.optim import (
    CosWithWarmupAndLinearDecay,
    LinearWithWarmup,
    OptimGroupOverride,
    Scheduler,
    SchedulerUnits,
    SkipStepAdamWConfig,
)
from olmo_core.train import (
    Duration,
    LoadStrategy,
    TrainerConfig,
    prepare_training_environment,
    teardown_training_environment,
)
from olmo_core.train.callbacks import (
    MetricSaverCallback,
    CheckpointerCallback,
    ConfigSaverCallback,
    DownstreamEvaluatorCallbackConfig,
    GarbageCollectorCallback,
    GPUMemoryMonitorCallback,
    LMEvaluatorCallbackConfig,
    SpeedMonitorCallback,
    WandBCallback,
)
from olmo_core.train.train_module import (
    TransformerActivationCheckpointingConfig,
    TransformerContextParallelConfig,
    TransformerDataParallelConfig,
    TransformerDataParallelWrappingStrategy,
    TransformerTrainModuleConfig,
)
from olmo_core.utils import seed_all

from olmicro.data import (
    DEFAULT_DATA_ROOT,
    long_context_dataset,
    midtrain_dataset,
    pretrain_dataset,
)
from olmicro.model import ATTN_BACKEND_CHOICES, SIZES, build_model_config, resolve_attn_backend


class Stage(StrEnum):
    pretrain = "pretrain"
    midtrain = "midtrain"
    long_context = "long-context"


@dataclass(frozen=True)
class Recipe:
    lr: float
    """Peak learning rate."""
    global_batch_size: int
    """Tokens per optimizer step. With the data seed it fixes which instances form each batch."""
    rank_microbatch_size: int
    """
    Tokens per GPU per forward/backward pass in the original run. Lower it if you run out of memory:
    it only changes how the batch is split into gradient-accumulation steps (numerics, not data).
    """
    nodes: int
    """
    Nodes of 8 GPUs the original run started on. Documentation only: the world size comes from
    ``torchrun``, and any data-parallel size that divides the batch trains on the same batches.
    """
    loss: LMLossImplementation = LMLossImplementation.default
    cp_degree: int = 1
    """Ulysses context-parallel degree (1 = off). Splits each sequence across this many GPUs."""
    ac_budget: float | None = 1.0
    """torch.compile activation-memory budget (``None`` = no activation checkpointing)."""


P, M, L = Stage.pretrain, Stage.midtrain, Stage.long_context
FUSED = LMLossImplementation.fused_linear

# fmt: off
RECIPES: dict[tuple[str, Stage], Recipe] = {
    # (size, stage)   peak lr  global batch  rank microbatch  nodes (tokens; 8 GPUs per node)
    ("275m", P): Recipe(8e-3,  2_621_440,  40_960,  4),
    ("450m", P): Recipe(8e-3,  4_194_304,  32_768,  4),
    ("810m", P): Recipe(2e-3,  5_242_880,  16_384,  8),
    ("1.4b", P): Recipe(2e-3,  8_388_608,  16_384, 32),
    ("2.7b", P): Recipe(1e-3,  8_388_608,  32_768, 16),
    ("275m", M): Recipe(1.6e-3, 2_621_440, 40_960,  1),
    ("450m", M): Recipe(1.6e-3, 2_621_440, 32_768,  2),
    # The 810m and 1.4b runs built their mixture from 12,197 of the 12,252 source files (see olmicro.data).
    ("810m", M): Recipe(4e-4,  4_194_304,  65_536,  1),
    # Moved to 4 nodes with a 16,384-token microbatch partway through (numerics only).
    ("1.4b", M): Recipe(4e-4,  8_388_608,  32_768,  1),
    ("2.7b", M): Recipe(2e-4,  8_388_608,  32_768,  4),
    ("275m", L): Recipe(8e-4,  2_097_152, 131_072,  1, ac_budget=None),
    ("450m", L): Recipe(8e-4,  2_097_152,  65_536,  1, ac_budget=None),
    ("810m", L): Recipe(2e-4,  4_194_304,  65_536,  1, ac_budget=None),
    ("1.4b", L): Recipe(2e-4,  4_194_304,  65_536,  4, ac_budget=None, loss=FUSED, cp_degree=4),
    # Moved to 8 nodes partway through (numerics only).
    ("2.7b", L): Recipe(1e-4,  4_194_304,  65_536,  4, ac_budget=0.9, loss=FUSED),
}
# fmt: on


@dataclass(frozen=True)
class StageSpec:
    sequence_length: int
    data_seed: int
    warmup_steps: int
    save_interval: int
    """Steps between permanent checkpoints (the released ones are a subset)."""
    ephemeral_save_interval: int | None
    """Steps between temporary checkpoints, each deleted when the next one is saved."""
    metrics_collect_interval: int
    num_workers: int
    prefetch_factor: int | None = None


STAGES: dict[Stage, StageSpec] = {
    P: StageSpec(8192, 34521, 2000, 1000, None, 10, num_workers=8),
    M: StageSpec(8192, 1337, 1000, 1000, 500, 50, num_workers=8),
    L: StageSpec(65536, 34521, 1000, 5000, 1000, 50, num_workers=16, prefetch_factor=8),
}

PRETRAIN_CHINCHILLA_MULTIPLE = 100
STAGE_TOKENS = 100_000_000_000  # midtrain and long-context extension
IN_LOOP_EVAL_INTERVAL = 10_000
# What ai2-olmo-core[eval]==2.6.0 installs; needed only for --downstream-evals.
OLMO_EVAL_REQUIREMENT = "ai2-olmo-eval==0.9.0"
CANCEL_CHECK_INTERVAL = 1000


@dataclass
class ExperimentConfig(Config):
    """Everything a run needs; saved as ``config.json`` in every checkpoint."""

    run_name: str
    model: TransformerConfig
    dataset: NumpyDatasetConfig
    data_loader: NumpyDataLoaderConfig
    train_module: TransformerTrainModuleConfig
    trainer: TrainerConfig
    init_seed: int = 12536
    backend: str = "cpu:gloo,cuda:nccl"


def build_config(
    size: str,
    stage: Stage,
    *,
    save_folder: str,
    data_root: str = DEFAULT_DATA_ROOT,
    work_dir: str | None = None,
    load_path: str | None = None,
    resume: str | None = None,
    attn_backend: str = "auto",
    run_name: str | None = None,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    in_loop_evals: bool = True,
    downstream_evals: bool = False,
    step_metrics: bool = False,
) -> ExperimentConfig:
    """
    The experiment config of one size and stage, as the original run had it.

    :param load_path: Midtrain and long-context extension: the previous stage's final checkpoint. Only the
        model weights are loaded (fresh optimizer, step 0), as in the original runs.
    :param resume: A checkpoint of this same stage (a released one or your own) to continue from,
        with its optimizer, step and data position. Takes precedence over ``load_path``.
    :param in_loop_evals: Validation perplexity every ``IN_LOOP_EVAL_INTERVAL`` steps, as in the original runs.
    :param downstream_evals: Also the olmo-core "fast" downstream tasks, as in the original runs. Needs the
        ai2-olmo-eval package (``OLMO_EVAL_REQUIREMENT``), so it is off by default. Ignored without ``in_loop_evals``.
    :param work_dir: Local directory for olmo-core's dataset caches. Defaults to ``save_folder`` if
        that is local, otherwise ``/tmp/olmo-core/dataset-cache``.
    """
    recipe, spec = RECIPES[size, stage], STAGES[stage]
    run_name = run_name or f"olmicro-{size}-{stage}"
    if work_dir is None:
        work_dir = "/tmp/olmo-core/dataset-cache" if is_url(save_folder) else save_folder
    tokenizer = TokenizerConfig.dolma2()
    seq_len = spec.sequence_length

    model = build_model_config(
        size,
        tokenizer=tokenizer,
        attn_backend=resolve_attn_backend(attn_backend),
        loss_implementation=recipe.loss,
    )

    dataset: NumpyDatasetConfig
    scheduler: Scheduler
    if stage == Stage.pretrain:
        dataset = pretrain_dataset(
            data_root=data_root, tokenizer=tokenizer, sequence_length=seq_len, work_dir=work_dir
        )
        scheduler = CosWithWarmupAndLinearDecay(
            units=SchedulerUnits.steps, warmup=spec.warmup_steps, decay=2000, decay_fraction=None
        )
        max_duration = Duration.chinchilla_tokens(
            PRETRAIN_CHINCHILLA_MULTIPLE, model_params=model.num_non_embedding_params
        )
    else:
        if stage == Stage.midtrain:
            dataset = midtrain_dataset(
                data_root=data_root,
                tokenizer=tokenizer,
                sequence_length=seq_len,
                global_batch_size=recipe.global_batch_size,
                work_dir=work_dir,
            )
        else:
            dataset = long_context_dataset(
                data_root=data_root, tokenizer=tokenizer, sequence_length=seq_len, work_dir=work_dir
            )
        scheduler = LinearWithWarmup(units=SchedulerUnits.steps, warmup=spec.warmup_steps, alpha_f=0.0)
        max_duration = Duration.tokens(STAGE_TOKENS)

    train_module = TransformerTrainModuleConfig(
        rank_microbatch_size=recipe.rank_microbatch_size,
        max_sequence_length=seq_len,
        optim=SkipStepAdamWConfig(
            lr=recipe.lr,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            group_overrides=[
                OptimGroupOverride(params=["embeddings.weight"], opts=dict(weight_decay=0.0))
            ],
        ),
        scheduler=scheduler,
        compile_model=True,
        dp_config=TransformerDataParallelConfig(
            name=DataParallelType.hsdp,
            param_dtype=DType.bfloat16,
            reduce_dtype=DType.float32,
            wrapping_strategy=TransformerDataParallelWrappingStrategy.full,
        ),
        cp_config=(
            TransformerContextParallelConfig.ulysses(degree=recipe.cp_degree)
            if recipe.cp_degree > 1
            else None
        ),
        ac_config=(
            TransformerActivationCheckpointingConfig(
                mode=TransformerActivationCheckpointingMode.budget,
                activation_memory_budget=recipe.ac_budget,
            )
            if recipe.ac_budget is not None
            else None
        ),
        float8_config=Float8Config(enabled=False),
        z_loss_multiplier=1e-5,
        max_grad_norm=1.0,
    )

    # Where the run starts. A checkpoint in `save_folder` always wins (that is how a run continues
    # after a restart); otherwise the trainer loads `load_path`.
    if resume is not None:
        load = dict(load_path=resume, load_strategy=LoadStrategy.always,
                    load_trainer_state=True, load_optim_state=True)  # fmt: skip
    elif stage != Stage.pretrain:
        load = dict(load_path=load_path, load_strategy=LoadStrategy.always,
                    load_trainer_state=False, load_optim_state=False)  # fmt: skip
    else:
        load = {}

    trainer = TrainerConfig(
        save_folder=save_folder,
        work_dir=work_dir,
        save_overwrite=True,
        metrics_collect_interval=1 if step_metrics else spec.metrics_collect_interval,
        cancel_check_interval=CANCEL_CHECK_INTERVAL,
        max_duration=max_duration,
        **load,
    )
    trainer.callbacks = {
        "checkpointer": CheckpointerCallback(
            save_interval=spec.save_interval,
            ephemeral_save_interval=spec.ephemeral_save_interval,
            save_async=True,
            max_checkpoints=None,  # keep every permanent checkpoint
        ),
        "speed_monitor": SpeedMonitorCallback(),
        "wandb": WandBCallback(
            name=run_name,
            group=run_name,
            project=wandb_project,
            entity=wandb_entity,
            cancel_check_interval=CANCEL_CHECK_INTERVAL,
            enabled=wandb_project is not None,
        ),
        "config_saver": ConfigSaverCallback(),
        "garbage_collector": GarbageCollectorCallback(),
        "gpu_monitor": GPUMemoryMonitorCallback(),
    }
    if step_metrics:
        # Every step's training metrics as JSON in the save folder.
        # Logging only: training is unchanged.
        trainer.callbacks["metric_saver"] = MetricSaverCallback(
            save_interval=1, metrics_to_capture=["train/*", "optim/*"]
        )
    # In-loop evals need the full logits on every rank, which context parallelism doesn't provide.
    if in_loop_evals and recipe.cp_degree == 1:
        if downstream_evals:
            trainer.callbacks["downstream_evaluator"] = DownstreamEvaluatorCallbackConfig(
                tasks=sorted(TASK_GROUPS["fast"]),
                tokenizer=tokenizer,
                eval_interval=IN_LOOP_EVAL_INTERVAL,
                eval_on_finish=True,
            )
        trainer.callbacks["lm_evaluator"] = LMEvaluatorCallbackConfig(
            eval_dataset=NumpyPaddedFSLDatasetConfig.from_data_mix(
                DataMix.v3_small_ppl_validation,
                mix_base_dir=data_root,
                sequence_length=seq_len,
                tokenizer=tokenizer,
                work_dir=work_dir,
            ),
            eval_interval=IN_LOOP_EVAL_INTERVAL,
            eval_on_finish=True,
        )

    return ExperimentConfig(
        run_name=run_name,
        model=model,
        dataset=dataset,
        data_loader=NumpyDataLoaderConfig(
            global_batch_size=recipe.global_batch_size,
            seed=spec.data_seed,
            num_workers=spec.num_workers,
            prefetch_factor=spec.prefetch_factor,
        ),
        train_module=train_module,
        trainer=trainer,
    )


def check_optional_packages(config: ExperimentConfig) -> None:
    """Fail early, with the install command, if the config needs a package that is not a dependency of olmicro."""
    callbacks = config.trainer.callbacks
    if "downstream_evaluator" in callbacks and importlib.util.find_spec("olmo_eval") is None:
        raise SystemExit(
            "--downstream-evals needs the ai2-olmo-eval package, which olmicro does not install: "
            f"`uv pip install --python .venv/bin/python {OLMO_EVAL_REQUIREMENT}` (the version olmo-core 2.6.0's eval extra pins), "
            "or drop --downstream-evals."
        )
    wandb = callbacks.get("wandb")
    if wandb is not None and getattr(wandb, "enabled", False) and importlib.util.find_spec("wandb") is None:
        raise SystemExit(
            "--wandb-project needs the wandb package, which olmicro does not install: "
            '`uv pip install --python .venv/bin/python "wandb<0.29"` (0.29+ breaks olmo-core 2.6.0 at shutdown), '
            "or drop --wandb-project."
        )


def train(config: ExperimentConfig) -> None:
    """Train under ``torchrun``. Same build order as the original runs."""
    check_optional_packages(config)
    prepare_training_environment(
        backend=config.backend, shared_filesystem=not is_url(config.trainer.save_folder)
    )
    seed_all(config.init_seed)
    model = config.model.build(init_device="meta")
    train_module = config.train_module.build(model)
    dataset = config.dataset.build()
    data_loader = config.data_loader.build(dataset, dp_process_group=train_module.dp_process_group)
    trainer = config.trainer.build(train_module, data_loader)
    cast(ConfigSaverCallback, trainer.callbacks["config_saver"]).config = config.as_config_dict()
    trainer.fit()
    teardown_training_environment()


def cli_parser(stage: Stage, description: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description,
        usage="torchrun [TORCHRUN OPTIONS] %(prog)s --size SIZE --save-folder DIR [OPTIONS] "
        "[--dotted.config.key=VALUE ...]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--size", choices=SIZES, required=True)
    parser.add_argument(
        "--save-folder",
        required=True,
        help="Local directory or URL (gs://, s3://) for checkpoints, readable by all ranks. "
        "If it already holds checkpoints, training continues from the latest one.",
    )
    parser.add_argument(
        "--data-root",
        default=DEFAULT_DATA_ROOT,
        help="Root of the training token files: the public mirror (default: %(default)s) or a copy of it "
        "with the same layout. See olmicro.data for what each stage reads.",
    )
    parser.add_argument(
        "--work-dir",
        help="Local directory for dataset caches, shared by all ranks if --save-folder is local "
        "(default: the save folder, or /tmp/olmo-core/dataset-cache if that is a URL).",
    )
    if stage != Stage.pretrain:
        previous = "pretrain" if stage == Stage.midtrain else "midtrain"
        parser.add_argument(
            "--load-path",
            help=f"The final {previous} checkpoint (an olmo-core checkpoint directory, e.g. from "
            "scripts/download_checkpoint.py). Loads the weights only, as the original runs did.",
        )
    parser.add_argument(
        "--resume",
        metavar="CHECKPOINT",
        help="Continue this stage from a checkpoint of the same stage (released or your own), "
        "restoring its optimizer, step and data position.",
    )
    parser.add_argument(
        "--attn-backend",
        choices=ATTN_BACKEND_CHOICES,
        default="auto",
        help="Attention kernel. 'auto' picks FlashAttention 2/3/4 for sm80/sm90/sm100 GPUs if "
        "installed, else torch (SDPA). Changes numerics only.",
    )
    parser.add_argument("--name", help=f"Run name (default: olmicro-SIZE-{stage}).")
    parser.add_argument("--wandb-project", help="Log to this W&B project (off by default).")
    parser.add_argument("--wandb-entity", help="W&B entity (team or user) for --wandb-project.")
    evals = parser.add_mutually_exclusive_group()
    evals.add_argument(
        "--no-evals",
        action="store_true",
        help="Skip the in-loop evals (validation perplexity every 10,000 steps). They do not affect "
        "training, but need the validation data.",
    )
    evals.add_argument(
        "--downstream-evals",
        action="store_true",
        help="Also run the olmo-core 'fast' downstream tasks with the in-loop evals, as the original runs "
        f"did. Off by default: needs the ai2-olmo-eval package (`uv pip install {OLMO_EVAL_REQUIREMENT}`).",
    )
    parser.add_argument(
        "--step-metrics",
        action="store_true",
        help="Save every step's training metrics as JSON in the save folder (metrics_step<N>.json). "
        "Logging only.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the full config as JSON and exit."
    )
    return parser


def main(stage: Stage, description: str | None = None) -> None:
    parser = cli_parser(stage, description)
    opts, overrides = parser.parse_known_args()
    load_path = getattr(opts, "load_path", None)
    if stage != Stage.pretrain and not (load_path or opts.resume or opts.dry_run):
        parser.error("--load-path (the previous stage's final checkpoint) or --resume is required")
    config = build_config(
        opts.size,
        stage,
        save_folder=opts.save_folder,
        data_root=opts.data_root,
        work_dir=opts.work_dir,
        load_path=load_path,
        resume=opts.resume,
        attn_backend=opts.attn_backend,
        run_name=opts.name,
        wandb_project=opts.wandb_project,
        wandb_entity=opts.wandb_entity,
        in_loop_evals=not opts.no_evals,
        downstream_evals=opts.downstream_evals,
        step_metrics=opts.step_metrics,
    ).merge(overrides)
    if opts.downstream_evals and not opts.no_evals and "downstream_evaluator" not in config.trainer.callbacks:
        parser.error(
            f"--downstream-evals is not available for {opts.size} {stage.name}: its recipe uses context "
            "parallelism, which the in-loop evals do not support"
        )
    if opts.dry_run:  # train() checks the optional packages; a dry run needs none

        print(json.dumps(config.as_config_dict(), indent=2))
    else:
        train(config)
