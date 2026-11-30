# vllm-plugin

A [vLLM general plugin](https://docs.vllm.ai/en/latest/design/plugin_system.html)
that registers the Olmicro architecture (`olmicro`, **Olmicro**) on top of
**stock vLLM**, until vLLM supports it natively. The HuggingFace config/modeling code lives in the separate [`transformers-plugin`](../transformers_plugin)
 package; this plugin does not vendor it.

## Install alongside olmicro

The plugin is a standalone package, not part of olmicro's `uv sync`. From the root of an olmicro checkout:

```bash
uv sync                                  # olmicro, including transformers-plugin
uv pip install --python .venv/bin/python ./plugins/vllm_plugin  # adds vLLM 0.25 (built on torch 2.11, like olmicro) and this plugin
```

The plugin declares `vllm>=0.25,<0.26`. It also runs on older vLLM (tested: 0.19.1, olmo-eval's); to install it
into an environment that already has a vLLM you want to keep, add `--no-deps`. A later plain `uv sync` removes
the plugin and vLLM from olmicro's environment again (`uv sync --inexact` keeps them).

## Install as a dependency

This plugin declares **no dependency** on `transformers-plugin`. Install **both at the same
git ref** so they stay in lockstep (into the active environment; add `--python <env>/bin/python` to target another):

```bash
REF=main
uv pip install \
  "vllm-plugin @ git+https://github.com/allenai/olmicro.git@${REF}#subdirectory=plugins/vllm_plugin" \
  "transformers-plugin  @ git+https://github.com/allenai/olmicro.git@${REF}#subdirectory=plugins/transformers_plugin"
```

In olmo-eval, add **both** to `provider.dependencies` at the same ref (this resolves vLLM 0.25; olmicro's
`scripts/eval/olmo_eval/run.py` instead installs the plugin with `--no-deps`, keeping olmo-eval's vLLM 0.19.1):

```yaml
provider:
  kind: vllm
  model: <checkpoint>
  dependencies:
    - "vllm-plugin @ git+https://github.com/allenai/olmicro.git@main#subdirectory=plugins/vllm_plugin"
    - "transformers-plugin  @ git+https://github.com/allenai/olmicro.git@main#subdirectory=plugins/transformers_plugin"
```

## Usage

Nothing to call manually. vLLM discovers the plugin at engine startup via the
`vllm.general_plugins` entry point and runs `register()`, which:

1. registers the HF **config** with `transformers.AutoConfig` (via
   `transformers_plugin.register_config`) so vLLM recognizes
   `model_type="olmicro"`, and
2. maps the `OlmicroForCausalLM` architecture to this package's vLLM model
   executor.

Just point vLLM at an Olmicro checkpoint and serve as usual:

```bash
vllm serve <checkpoint>
```
