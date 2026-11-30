#!/usr/bin/env python3
"""Regenerate the generated HuggingFace model files from the modular source.

``transformers_plugin/configuration_olmicro.py`` and ``modeling_olmicro.py``
are **generated** by the transformers "modular" converter from
``modular_olmicro.py``.

The modular file inherits from the upstream ``olmo_hybrid`` model, so it can only be
expanded by the transformers modular converter, which operates inside a transformers
*source tree*.

This script shallow-clones **stock upstream**
transformers pinned to the installed transformers version into a git-ignored
``.transformers-src/`` beside the package, and runs the converter there. That checkout's
only jobs are to supply the converter tool and the ``olmo_hybrid`` base class — both
upstream as of transformers 5.12.

The checkout is resolved, in order, from:

  1. ``--transformers-src`` (an existing checkout you point at)
  2. ``$TRANSFORMERS_SRC``
  3. the installed ``transformers`` itself, *if* it is an editable/source install
  4. the managed git-ignored clone (created on demand)

This script automates the round-trip:

  1. Copy the vendored modular source into the checkout's models tree.
  2. Run the converter there to (re)generate the ``configuration_*`` / ``modeling_*`` files.
  3. Copy those files back into the package source dir (``src/transformers_plugin/``).
  4. Rewrite the in-tree relative imports (``from ...x`` / ``from ... import x``, which
     assume the file lives inside the ``transformers`` package) to absolute
     ``from transformers.x`` imports so the files work out-of-tree.

A safety check fails the run if any unexpected relative import survives the rewrite
(e.g. the model gained a new cross-model dependency that needs handling).

Usage:
    python scripts/regenerate_hf_from_modular.py                 # managed clone, zero setup
    python scripts/regenerate_hf_from_modular.py --transformers-src /path/to/transformers
    python scripts/regenerate_hf_from_modular.py --check          # CI: fail on drift

The transformers version used is recorded in ``src/transformers_plugin/_generated.json``.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


MODEL = "olmicro"
# Files produced by the converter that we vendor (the convert_*_weights script is
# hand-written, not generated, so it is intentionally excluded).
GENERATED_FILES = [
    f"configuration_{MODEL}.py",
    f"modeling_{MODEL}.py",
]

# The single relative import we keep as-is: the local config import resolves within
# the package. Anything else relative after the rewrite is a problem.
ALLOWED_RELATIVE_PREFIX = f"from .configuration_{MODEL} import"

# The package source dir holds the modular source of truth, the generated
# config/modeling files, and the provenance stamp.
PKG_DIR = Path(__file__).resolve().parent.parent / "src" / "transformers_plugin"
STAMP_FILE = PKG_DIR / "_generated.json"
# Source of truth for the model definition. Lives in-package, not in any fork.
VENDORED_MODULAR = PKG_DIR / f"modular_{MODEL}.py"
# Path recorded in the stamp (relative to this repo's transformers_plugin package).
VENDORED_MODULAR_REL = f"src/transformers_plugin/modular_{MODEL}.py"

# Managed dev checkout: a git-ignored shallow clone of stock upstream transformers,
# created on demand and reused across runs. Lives beside the package, never committed.
PACKAGE_ROOT = PKG_DIR.parent.parent  # .../transformers_plugin
MANAGED_SRC = PACKAGE_ROOT / ".transformers-src"
TRANSFORMERS_REPO = "https://github.com/huggingface/transformers.git"


def transformers_version() -> str:
    try:
        return importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def stamped_transformers_version() -> str | None:
    """The transformers version the vendored generated files were made with (``_generated.json``)."""
    if not STAMP_FILE.is_file():
        return None
    return json.loads(STAMP_FILE.read_text()).get("transformers_version")


def checkout_version(src: Path) -> str:
    """The version of a transformers source checkout (its ``__version__``), not of the installed package."""
    init = src / "src" / "transformers" / "__init__.py"
    m = re.search(r'^__version__ = "([^"]+)"', init.read_text(), re.M) if init.is_file() else None
    return m.group(1) if m else "unknown"


def is_transformers_checkout(path: Path) -> bool:
    """A usable checkout has the converter and the olmo_hybrid base model."""
    return (path / "utils" / "modular_model_converter.py").is_file() and (
        path / "src" / "transformers" / "models" / "olmo_hybrid"
    ).is_dir()


def installed_transformers_src() -> Path | None:
    """Return the repo root of the installed transformers iff it's a source checkout.

    A source/editable install lives at ``<root>/src/transformers``; a wheel install has
    no top-level ``utils`` tree, so this returns ``None`` for wheels.
    """
    import importlib.util

    spec = importlib.util.find_spec("transformers")
    if spec is None or not spec.origin:
        return None
    repo_root = Path(spec.origin).resolve().parent.parent.parent
    return repo_root if is_transformers_checkout(repo_root) else None


def ensure_managed_clone(ref: str) -> Path:
    """Clone stock upstream transformers (pinned to ``ref``) into the git-ignored dir.

    Reused if already present. ``ref`` is a tag/branch like ``v5.12.1``.
    """
    if MANAGED_SRC.exists():
        if is_transformers_checkout(MANAGED_SRC):
            have = checkout_version(MANAGED_SRC)
            if f"v{have}" != ref:
                sys.exit(
                    f"error: {MANAGED_SRC} is transformers {have}, not {ref}.\n"
                    "Remove it and re-run, or pass --transformers-src / --transformers-ref."
                )
            print(f"==> using managed transformers checkout at {MANAGED_SRC} ({have})")
            return MANAGED_SRC
        sys.exit(
            f"error: {MANAGED_SRC} exists but is not a usable transformers checkout.\n"
            "Remove it and re-run, or pass --transformers-src."
        )
    print(
        f"==> cloning stock transformers@{ref} into {MANAGED_SRC} (one-time, git-ignored)"
    )
    try:
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--single-branch",
                "--branch",
                ref,
                TRANSFORMERS_REPO,
                str(MANAGED_SRC),
            ],
            check=True,
        )
    except subprocess.CalledProcessError:
        sys.exit(
            f"error: failed to clone transformers@{ref}.\n"
            f"Check the ref exists (https://github.com/huggingface/transformers/tags) "
            "or pass --transformers-src / --transformers-ref."
        )
    if not is_transformers_checkout(MANAGED_SRC):
        sys.exit(
            f"error: cloned transformers@{ref} is missing the converter or olmo_hybrid base."
        )
    return MANAGED_SRC


def resolve_transformers_src(cli_value: str | None, ref: str) -> Path:
    """Resolve a transformers source checkout to run the converter in.

    Order: explicit --transformers-src, $TRANSFORMERS_SRC, installed source checkout,
    then the managed git-ignored clone (created on demand).
    """
    candidate = cli_value or os.environ.get("TRANSFORMERS_SRC")
    if candidate:
        src = Path(candidate).expanduser().resolve()
        if not src.is_dir():
            sys.exit(f"error: --transformers-src not a directory: {src}")
        if not is_transformers_checkout(src):
            sys.exit(
                f"error: {src} is not a transformers checkout (no converter / olmo_hybrid base)."
            )
        return src
    installed = installed_transformers_src()
    if installed is not None:
        print(f"==> using installed transformers source checkout at {installed}")
        return installed
    return ensure_managed_clone(ref)


def build_stamp(version: str) -> dict:
    """Provenance for the vendored generated files: the transformers version they target
    and a content hash of the in-package modular source they were generated from."""
    sha = (
        hashlib.sha256(VENDORED_MODULAR.read_bytes()).hexdigest()
        if VENDORED_MODULAR.is_file()
        else None
    )
    return {
        "transformers_version": version,
        "modular_source": VENDORED_MODULAR_REL,
        "modular_source_sha256": sha,
        "generated_files": GENERATED_FILES,
    }


def rewrite_imports(source: str) -> str:
    """Turn in-tree relative transformers imports into absolute ones.

    ``from ...activations import X`` -> ``from transformers.activations import X``
    ``from ... import initialization``  -> ``from transformers import initialization``
    Local ``from .configuration_olmicro import ...`` is left untouched.
    """
    # `from ... import x`  (three dots, then a space) -> `from transformers import x`
    source = re.sub(
        r"^(\s*)from \.\.\. import ", r"\1from transformers import ", source, flags=re.M
    )
    # `from ...pkg import x` (three dots, then an identifier) -> `from transformers.pkg import x`
    source = re.sub(
        r"^(\s*)from \.\.\.([A-Za-z_])", r"\1from transformers.\2", source, flags=re.M
    )
    return source


def find_unexpected_relative_imports(source: str) -> list[str]:
    """Return relative-import lines that are not the allowed local config import."""
    bad = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("from .") and not stripped.startswith(
            ALLOWED_RELATIVE_PREFIX
        ):
            bad.append(stripped)
    return bad


def stage_modular(model_dir: Path) -> None:
    """Place the vendored modular source into the checkout's models tree.

    The converter reads ``models/<MODEL>/modular_<MODEL>.py`` and writes the generated
    files alongside it. ``MODEL`` is our model (not upstream), so the dir won't exist in
    a stock checkout — create it and copy the source of truth in.
    """
    if not VENDORED_MODULAR.is_file():
        sys.exit(f"error: vendored modular source missing: {VENDORED_MODULAR}")
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(VENDORED_MODULAR, model_dir / f"modular_{MODEL}.py")


def run_converter(transformers_src: Path, model_dir: Path) -> None:
    converter = transformers_src / "utils" / "modular_model_converter.py"
    if not converter.is_file():
        sys.exit(f"error: converter not found at {converter}")
    stage_modular(model_dir)
    print(f"==> running modular converter on {MODEL} in {transformers_src}")
    # Run from the repo root so the converter's utils/ siblings import correctly.
    subprocess.run(
        [sys.executable, "utils/modular_model_converter.py", MODEL],
        cwd=transformers_src,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--transformers-src",
        default=None,
        help="Path to an existing transformers source checkout (provides the converter + "
        "olmo_hybrid base). Default: $TRANSFORMERS_SRC, else the installed transformers if "
        "it's a source install, else a managed git-ignored clone.",
    )
    parser.add_argument(
        "--transformers-ref",
        default=None,
        help="Git ref to clone for the managed checkout (default: v<the version recorded in _generated.json>, "
        "else v<installed transformers version>).",
    )
    parser.add_argument(
        "--skip-convert",
        action="store_true",
        help="Skip running the converter; just re-copy + rewrite the existing in-tree generated files.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write; fail if the regenerated output differs from the vendored files.",
    )
    args = parser.parse_args()

    ref = args.transformers_ref or f"v{stamped_transformers_version() or transformers_version()}"
    transformers_src = resolve_transformers_src(args.transformers_src, ref)
    model_dir = transformers_src / "src" / "transformers" / "models" / MODEL

    if not args.skip_convert:
        run_converter(transformers_src, model_dir)

    drift = False
    for fname in GENERATED_FILES:
        src_file = model_dir / fname
        if not src_file.is_file():
            sys.exit(f"error: expected generated file missing: {src_file}")
        rewritten = rewrite_imports(src_file.read_text())

        bad = find_unexpected_relative_imports(rewritten)
        if bad:
            print(
                f"error: unexpected relative imports survived in {fname}:",
                file=sys.stderr,
            )
            for b in bad:
                print(f"    {b}", file=sys.stderr)
            sys.exit(
                "These reference the in-tree transformers package layout and won't "
                "resolve out-of-tree. Extend rewrite_imports() to handle them."
            )

        dst_file = PKG_DIR / fname
        current = dst_file.read_text() if dst_file.is_file() else ""
        if rewritten == current:
            print(f"==> {fname}: up to date")
            continue

        drift = True
        if args.check:
            print(f"==> {fname}: DIFFERS from vendored copy")
            diff = difflib.unified_diff(
                current.splitlines(keepends=True),
                rewritten.splitlines(keepends=True),
                fromfile=f"vendored/{fname}",
                tofile=f"regenerated/{fname}",
            )
            sys.stdout.writelines(diff)
        else:
            dst_file.write_text(rewritten)
            print(f"==> {fname}: written ({len(rewritten.splitlines())} lines)")

    # Provenance stamp: which transformers version + modular source these files target.
    stamp = build_stamp(checkout_version(transformers_src))
    stamp_text = json.dumps(stamp, indent=2) + "\n"
    current_stamp = STAMP_FILE.read_text() if STAMP_FILE.is_file() else ""
    if stamp_text != current_stamp:
        drift = True
        if args.check:
            print(
                f"==> _generated.json: DIFFERS (transformers_version={stamp['transformers_version']})"
            )
        else:
            STAMP_FILE.write_text(stamp_text)
            print(
                f"==> _generated.json: written (transformers_version={stamp['transformers_version']})"
            )
    else:
        print("==> _generated.json: up to date")

    if args.check and drift:
        sys.exit(
            "regenerated output differs from vendored files (run without --check to update)"
        )
    print("done.")


if __name__ == "__main__":
    main()
