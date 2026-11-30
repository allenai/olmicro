#!/usr/bin/env python
"""Convert an Olmicro olmo-core checkpoint to a Hugging Face model directory, the way the release did.

    # a released checkpoint: the weights are in model_and_optim/ (train/ holds data-loader state, not needed here)
    hf buckets sync hf://buckets/allenai/olmicro-275m-base/stage3/checkpoints/step0047684 ckpt --exclude "train/*"
    python scripts/convert/convert_olmo_core_to_hf.py ckpt hf-model

    # load it like a published branch
    AutoModelForCausalLM.from_pretrained("hf-model", trust_remote_code=True)

The steps and settings are the ones every `allenai/olmicro-<size>-base` branch was made with:

1. the transformers_plugin converter (`transformers_plugin.convert_olmicro_weights_to_hf`), bf16 weights;
2. the tokenizer of allenai/Olmo-3-1025-7B at a pinned revision. The checkpoint configs name
   allenai/dolma2-tokenizer, but the training data was tokenized with OLMo 3's pre-tokenizer (same vocabulary and
   special tokens; numbers, tabs and some punctuation are split differently);
3. the plugin's configuration_/modeling_olmicro.py copied next to the weights, plus `auto_map` in
   config.json, so the directory loads with `trust_remote_code=True` and no plugin installed.

Converting a released checkpoint reproduces the published model.safetensors, tokenizer.json and model code byte for
byte (checked on the first and final checkpoint of all 15 runs). Two metadata fields can differ: config.json records
the installed transformers version (the release ran 5.12.1), and tokenizer_config.json's `is_local`, which records
how the tokenizer was loaded during conversion and is ignored when loading.

The converter unpickles the checkpoint index (model_and_optim/.metadata), so only convert checkpoints you trust.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import torch

TOKENIZER = "allenai/Olmo-3-1025-7B"
TOKENIZER_REVISION = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
REMOTE_CODE = ("configuration_olmicro.py", "modeling_olmicro.py")
AUTO_MAP = {
    "AutoConfig": "configuration_olmicro.OlmicroConfig",
    "AutoModel": "modeling_olmicro.OlmicroModel",
    "AutoModelForCausalLM": "modeling_olmicro.OlmicroForCausalLM",
}


def write_tokenizer(output_dir: Path, config: dict) -> None:
    """What the plugin converter's tokenizer step wrote under transformers 5.12.1, for any transformers version.

    Newer transformers (5.15 at least) load this tokenizer as GPT2Tokenizer, which swaps OLMo 3's pre-tokenizer for
    GPT-2's: "2024" becomes "20" + "24" instead of "202" + "4", and tabs split differently. TokenizersBackend keeps
    tokenizer.json as it is.
    """
    from transformers import TokenizersBackend

    tokenizer = TokenizersBackend.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    tokenizer.model_max_length = config["max_position_embeddings"]
    tokenizer.pad_token_id = config["pad_token_id"]
    tokenizer.bos_token_id = config["bos_token_id"]
    tokenizer.eos_token_id = config["eos_token_id"]
    tokenizer.save_pretrained(output_dir)


def convert(input_dir: Path, output_dir: Path, dtype: torch.dtype = torch.bfloat16) -> None:
    import transformers_plugin
    from transformers_plugin.convert_olmicro_weights_to_hf import write_model

    os.environ["TRUST_REMOTE_CODE"] = "True"  # lets the converter unpickle model_and_optim/.metadata
    write_model(str(output_dir), str(input_dir), include_tokenizer=False, dtype=dtype)

    config_path = output_dir / "config.json"
    config = json.loads(config_path.read_text())
    write_tokenizer(output_dir, config)
    plugin_dir = Path(transformers_plugin.__file__).parent
    for name in REMOTE_CODE:
        shutil.copyfile(plugin_dir / name, output_dir / name)
    config["auto_map"] = AUTO_MAP
    config_path.write_text(json.dumps(config, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_dir", type=Path, help="olmo-core checkpoint directory (config.json + model_and_optim/)")
    ap.add_argument("output_dir", type=Path, help="new HF model directory")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16",
                    help="weight dtype (the release is bfloat16; the olmo-core weights are float32)")
    args = ap.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        ap.error(f"{args.output_dir} is not empty")
    convert(args.input_dir, args.output_dir, getattr(torch, args.dtype))
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
