#!/usr/bin/env python
"""Generate text with an Olmicro model in vLLM.

    python scripts/inference/vllm_generate.py allenai/olmicro-275m-base "The capital of France is"
    python scripts/inference/vllm_generate.py allenai/olmicro-2.7b-base "def fib(n):" --revision stage2-step0010000

vLLM finds the architecture through vllm_plugin, a vLLM general plugin that registers itself when installed (it
needs transformers_plugin installed too: `uv sync` installs that, `uv pip install ./plugins/vllm_plugin` adds vLLM and
the vLLM plugin). `--revision` takes any branch:
`main` is the final model, `stage<k>-step<7 digits>` an intermediate checkpoint.

The engine settings are the ones the Olmicro evals used. `mamba_ssm_cache_dtype="float32"` matters: it keeps the
Gated DeltaNet recurrent state in fp32, as in training and in transformers; vLLM's default (the model dtype, bf16)
changes the outputs without any error.
"""

import argparse
import os

# vLLM's FlashInfer top-k/top-p sampler compiles a kernel at startup and fails without a CUDA compiler on PATH;
# the default PyTorch sampler gives the same results.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from vllm import LLM, SamplingParams  # noqa: E402

ENGINE_ARGS = dict(dtype="bfloat16", mamba_ssm_cache_dtype="float32")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="HF repo id or local model directory")
    ap.add_argument("prompts", nargs="+")
    ap.add_argument("--revision", default="main", help="branch of the HF repo (default: main)")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default)")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, help="longest prompt + output (default: the model's maximum)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9,
                    help="fraction of GPU memory vLLM may take (weights + KV cache)")
    ap.add_argument("--attention-backend", default="FLASH_ATTN",
                    help="vLLM attention backend (the evals used FLASH_ATTN; TRITON_ATTN needs no compiled kernels)")
    args = ap.parse_args()

    llm = LLM(model=args.model, revision=args.revision, tokenizer_revision=args.revision, seed=args.seed,
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
              attention_backend=args.attention_backend, **ENGINE_ARGS)
    params = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_new_tokens)
    for prompt, out in zip(args.prompts, llm.generate(args.prompts, params)):
        print(prompt + out.outputs[0].text)
        print("-" * 80)


if __name__ == "__main__":
    main()
