#!/usr/bin/env python
"""Evaluate an Olmicro model with olmo-eval, the harness behind the released evals.

    python scripts/eval/olmo_eval/run.py allenai/olmicro-275m-base                     # default bundles
    python scripts/eval/olmo_eval/run.py allenai/olmicro-1.4b-base --revision stage3-step0023842 --bundles ruler
    python scripts/eval/olmo_eval/run.py allenai/olmicro-275m-base -t arc_easy:mc:olmo3base --limit 50
    python scripts/eval/olmo_eval/run.py allenai/olmicro-275m-base --dry-run           # print the commands only

Bundles (groups of olmo-eval tasks and suites) and the vLLM settings are in suite.yaml next to this script.

olmo-eval runs from its own uv environment, not from this repo's, at the commit the released evals of each bundle
ran (suite.yaml: a bundle's `commit`, else olmo_eval.commit). On first use of a commit this script clones olmo-eval
into --olmo-eval-dir/<commit[:12]>, creates its environment (`uv sync --frozen`) and installs this repo's
transformers and vLLM plugins into it. The plugins need transformers >= 5.12; the install pins 5.12.1 (the version
the HF checkpoints were converted with, and the one the pinned commits lock). The eval commands run with
`uv run --no-sync`, which keeps the plugins.
"""

import argparse
import os
import shlex
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
TRANSFORMERS = "transformers==5.12.1"


def sh(cmd: list[str], **kw) -> None:
    print("+", shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def olmo_eval_path(base: Path, commit: str) -> Path:
    """One olmo-eval checkout and environment per pinned commit."""
    return base / commit[:12]


def setup_olmo_eval(repo: str, commit: str, path: Path) -> None:
    """Clone olmo-eval at the pinned commit, create its environment, install the plugins into it."""
    if not (path / ".git").exists():
        sh(["git", "clone", "--quiet", repo, str(path)])
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    if head.strip() != commit or not (path / ".venv").exists():
        # Fetch the commit itself: it need not be on a branch head (GitHub serves any reachable commit).
        sh(["git", "-C", str(path), "fetch", "--quiet", "origin", commit])
        sh(["git", "-C", str(path), "checkout", "--quiet", commit])
        sh(["uv", "sync", "--frozen", "--python", "3.12", "--project", str(path)])
    # Reinstalled on every run, so olmo-eval always uses the plugins of this checkout.
    python = str(path / ".venv/bin/python")
    sh(["uv", "pip", "install", "--python", python, TRANSFORMERS,
        str(REPO / "plugins/transformers_plugin"), "--reinstall-package", "olmicro-transformers-plugin"])
    # --no-deps: the plugin declares the vLLM of this repo's environment (0.25); keep olmo-eval's (0.19.1).
    sh(["uv", "pip", "install", "--python", python, "--no-deps",
        str(REPO / "plugins/vllm_plugin"), "--reinstall-package", "olmicro-vllm-plugin"])


def visible_gpus() -> int:
    if (devices := os.environ.get("CUDA_VISIBLE_DEVICES")) is not None:
        return max(1, len([d for d in devices.split(",") if d.strip()]))
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    except FileNotFoundError:  # no NVIDIA driver here, e.g. a --dry-run on a laptop
        return 1
    return max(1, len(out.splitlines()))


def olmo_eval_command(olmo_eval_dir: Path, suite: dict, bundle: dict, args, out: Path) -> list[str]:
    """One `olmo-eval run`. Order matters: an -o binds to the flag before it (provider settings to --harness,
    task settings such as limit to that -t)."""
    provider = {"kind": suite["provider"]["kind"], "revision": args.revision,
                "num_instances": args.num_gpus or min(bundle.get("num_gpus", 1), visible_gpus())}
    provider |= {f"kwargs.{k}": v for k, v in suite["provider"].get("kwargs", {}).items()}
    if args.gpu_memory_utilization:
        provider["kwargs.gpu_memory_utilization"] = args.gpu_memory_utilization
    if bundle.get("max_model_len"):
        provider["max_model_len"] = bundle["max_model_len"]

    cmd = ["uv", "run", "--no-sync", "--project", str(olmo_eval_dir), "olmo-eval", "run", "-m", args.model,
           "-O", str(out), "-H", bundle.get("harness", "default")]
    for k, v in provider.items():
        cmd += ["-o", f"provider.{k}={str(v).lower() if isinstance(v, bool) else v}"]
    for o in bundle.get("overrides", []) + args.override:
        cmd += ["-o", o]
    for task in bundle["tasks"]:
        cmd += ["-t", task] + (["-o", f"limit={args.limit}"] if args.limit else [])
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="HF repo id or local model directory")
    ap.add_argument("--revision", default="main", help="branch of the HF repo (default: main)")
    ap.add_argument("--bundles", nargs="+", help="bundles of suite.yaml (default: its default_bundles)")
    ap.add_argument("-t", "--task", action="append", default=[],
                    help="olmo-eval task or suite to run instead of bundles (repeatable)")
    ap.add_argument("--limit", type=int, help="evaluate only the first N instances of every task")
    ap.add_argument("--num-gpus", type=int, help="vLLM instances, one per GPU (default: the bundle's, capped)")
    ap.add_argument("--gpu-memory-utilization", type=float, help="vLLM's share of each GPU's memory")
    ap.add_argument("-o", "--override", action="append", default=[],
                    help="extra harness override, e.g. provider.max_model_len=8192 (repeatable)")
    ap.add_argument("--output-dir", type=Path, default=Path("results/olmo-eval"))
    ap.add_argument("--suite", type=Path, default=Path(__file__).with_name("suite.yaml"))
    ap.add_argument("--olmo-eval-dir", type=Path,
                    default=Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "olmicro/olmo-eval")
    ap.add_argument("--skip-setup", action="store_true", help="olmo-eval is already set up in --olmo-eval-dir")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running anything")
    args = ap.parse_args()

    if args.task and args.bundles:
        ap.error("give either --bundles or -t/--task, not both")
    suite = yaml.safe_load(args.suite.read_text())
    if args.task:
        runs = {"tasks": {"tasks": args.task}}
    else:
        names = args.bundles or suite["default_bundles"]
        if unknown := set(names) - set(suite["bundles"]):
            ap.error(f"unknown bundles {sorted(unknown)}; suite.yaml has {sorted(suite['bundles'])}")
        runs = {name: suite["bundles"][name] for name in names}

    base = args.olmo_eval_dir.resolve()
    default_commit = suite["olmo_eval"]["commit"]
    # The long-context bundles run past the models' configured 64k, with max_model_len at twice their longest task
    # (as the released evals did; set for every bundle, as there).
    os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    if not (args.dry_run or args.skip_setup):
        for commit in dict.fromkeys(b.get("commit", default_commit) for b in runs.values()):
            setup_olmo_eval(suite["olmo_eval"]["repo"], commit, olmo_eval_path(base, commit))
    # A HF repo id keeps its org/name; a local model directory is named by its last component, so the output stays
    # under --output-dir.
    model_dir = Path(args.model).resolve().name if Path(args.model).exists() else args.model.strip("/")
    for name, bundle in runs.items():
        out = args.output_dir / model_dir / args.revision / name
        olmo_eval_dir = olmo_eval_path(base, bundle.get("commit", default_commit))
        cmd = olmo_eval_command(olmo_eval_dir, suite, bundle, args, out)
        if args.dry_run:
            print(shlex.join(cmd))
        else:
            sh(cmd)


if __name__ == "__main__":
    main()
