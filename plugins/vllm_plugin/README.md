# olmicro-vllm-plugin

A [vLLM general plugin](https://docs.vllm.ai/en/latest/design/plugin_system.html)
that registers the Olmicro architecture (`olmicro`, **Olmicro**) on top of
**stock vLLM**, until vLLM supports it natively. The Hugging Face config/modeling code lives in the separate
[`olmicro-transformers-plugin`](../transformers_plugin) package; this plugin does not vendor it.

## Install alongside Olmicro

The plugin is a standalone package, not part of this repository's `uv sync`. From the root of a checkout of this
repository:

```bash
uv sync                                  # this repository's environment, including olmicro-transformers-plugin
uv pip install --python .venv/bin/python ./plugins/vllm_plugin  # adds vLLM 0.25 (built on torch 2.11, like this environment) and this plugin
```

The plugin declares `vllm>=0.25,<0.26`. It also runs on older vLLM (tested: 0.19.1, olmo-eval's); to install it
into an environment that already has a vLLM you want to keep, add `--no-deps`. A later plain `uv sync` removes
the plugin and vLLM from this repository's environment again (`uv sync --inexact` keeps them).

## Install as a dependency

This plugin declares **no dependency** on `olmicro-transformers-plugin`. Install **both at the same
git ref** so they stay in lockstep (into the active environment; add `--python <env>/bin/python` to target another):

```bash
REF=main
uv pip install \
  "olmicro-vllm-plugin @ git+https://github.com/allenai/olmicro.git@${REF}#subdirectory=plugins/vllm_plugin" \
  "olmicro-transformers-plugin @ git+https://github.com/allenai/olmicro.git@${REF}#subdirectory=plugins/transformers_plugin"
```

To reproduce the released evals, use this repository's `scripts/eval/olmo_eval/run.py`: it installs both plugins into
olmo-eval's environment, the vLLM plugin with `--no-deps`, keeping olmo-eval's vLLM 0.19.1 (see
[docs/evaluation.md](../../docs/evaluation.md)). For olmo-eval's cluster launcher, `provider.dependencies` installs
both at the same ref; this resolves vLLM 0.25, not the vLLM of the released evals:

```yaml
provider:
  kind: vllm
  model: <checkpoint>
  dependencies:
    - "olmicro-vllm-plugin @ git+https://github.com/allenai/olmicro.git@main#subdirectory=plugins/vllm_plugin"
    - "olmicro-transformers-plugin @ git+https://github.com/allenai/olmicro.git@main#subdirectory=plugins/transformers_plugin"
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
