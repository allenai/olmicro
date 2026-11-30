# transformers-plugin

HuggingFace `transformers` implementation of the Olmicro architecture (`olmicro`,
**Olmicro** classes) — config, modeling, and the Olmo-core → HF weight converter. Registers the
architecture with the transformers `Auto*` classes, so no transformers fork is needed.

This is a bridge until the architecture is supported in transformers itself; the class names will change then.
The released model repos also ship this code, so `trust_remote_code=True` works without installing the plugin.

## Install as a dependency

From this repository's subdirectory, into the active environment (add `--python <env>/bin/python` to target another):

```bash
uv pip install "transformers-plugin @ git+https://github.com/allenai/olmicro.git@main#subdirectory=plugins/transformers_plugin"
```

For local work in this repo it's already wired as an editable workspace package
(`uv sync`), so `import transformers_plugin` just works.

## Usage

```python
from transformers_plugin import register, OlmicroConfig

register()  # config + AutoModel + AutoModelForCausalLM (idempotent)

from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("<checkpoint>")
tokenizer = AutoTokenizer.from_pretrained("<checkpoint>")
```

- `register_config()` — registers only the HF *config* with `AutoConfig` (all the
  vLLM path needs; no torch modeling imported).
- `register()` — full registration (config + `AutoModel` + `AutoModelForCausalLM`).

### Weight converter

Convert an Olmo-core checkpoint to HF format:

```bash
python -m transformers_plugin.convert_olmicro_weights_to_hf \
    --input_dir /path/to/olmo-core/checkpoint --output_dir /path/to/out
```

## Regenerating the model files

The model's source of truth is `src/transformers_plugin/modular_olmicro.py`, vendored
in this package (not in any transformers fork). The
`configuration_olmicro.py` / `modeling_olmicro.py` files are
**generated** from it by the transformers modular converter — do not edit them by hand;
edit the modular file and regenerate:

```bash
python scripts/regenerate_hf_from_modular.py
```

The converter ships only in a transformers *source tree*, not the pip wheel, so the
script needs a checkout. By default it shallow-clones **stock upstream** transformers
(pinned to the installed version, which already contains the `olmo_hybrid` base class
the modular inherits from) into a git-ignored `.transformers-src/` and runs the
converter there.
