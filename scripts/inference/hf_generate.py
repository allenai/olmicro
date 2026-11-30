#!/usr/bin/env python
"""Generate text with an Olmicro model in Hugging Face transformers.

    python scripts/inference/hf_generate.py allenai/olmicro-275m-base "The capital of France is"
    python scripts/inference/hf_generate.py allenai/olmicro-1.4b-base "def fib(n):" --revision stage1-step0100000
    python scripts/inference/hf_generate.py path/to/converted-model "Once upon a time" --use-plugin --sample

`--revision` takes any branch of the repo: `main` is the final model, `stage<k>-step<7 digits>` an intermediate
checkpoint (one branch per released checkpoint). Every branch ships its model code, so by
default the model loads with `trust_remote_code=True`; `--use-plugin` loads the same code from the installed
transformers_plugin package instead. These are base models: prompts are plain text, decoding is greedy unless
`--sample`.
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="HF repo id or local model directory")
    ap.add_argument("prompts", nargs="+")
    ap.add_argument("--revision", default="main", help="branch of the HF repo (default: main)")
    ap.add_argument("--use-plugin", action="store_true", help="use transformers_plugin instead of the remote code")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--sample", action="store_true", help="sample instead of greedy decoding")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = ap.parse_args()

    if args.use_plugin:
        from transformers_plugin import register

        register()
    remote = not args.use_plugin
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=remote)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, trust_remote_code=remote,
                                                 dtype=getattr(torch, args.dtype)).to(device).eval()
    sampling = dict(do_sample=True, temperature=args.temperature, top_p=args.top_p) if args.sample else \
        dict(do_sample=False)

    torch.manual_seed(args.seed)
    for prompt in args.prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, **sampling)
        print(prompt + tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
        print("-" * 80)


if __name__ == "__main__":
    main()
