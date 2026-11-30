#!/usr/bin/env python
"""V7: do the published HF model and the vLLM plugin compute what the training code computes?

    hf buckets sync hf://buckets/allenai/olmicro-275m-base/stage3/checkpoints/step0047684 ckpt --exclude "train/*"
    python scripts/verify/check_conversion_parity.py --olmo-core ckpt --hf allenai/olmicro-275m-base --revision main

Feeds the same token sequences to three implementations of the model:

    olmo-core  the training code, on the olmo-core checkpoint (torch SDPA attention)
    hf         transformers, with the model code shipped in the HF repo (trust_remote_code)
    vllm       vLLM with vllm_plugin and the engine settings of the evals (needs the vLLM plugin installed:
               `uv pip install ./plugins/vllm_plugin`; or leave it out with --backends olmo-core hf)

and compares every pair position by position: do they predict the same next token (top-1 agreement), is A's
prediction among B's top 2 / top 4, how often do they disagree with confidence (one of them prefers its own token
by >= 1% probability), and how far apart are their log-probabilities of the actual next token. Each backend's
loss is reported too. Exits 1 if any pair misses a threshold (see THRESHOLDS).

Top-1 agreement is also checked per position range ([0,16), [16,32), [32,64), ...), to catch bugs that only hit
some positions (the first tokens, a chunk boundary, long range). A range holds few tokens (64 x 16 = 1,024 in the
first one by default), so its agreement is noisy: one or two disagreements more move it by 0.1-0.2 points. A range
fails only if its agreement is significantly below the top-1 floor: the one-sided 99.9% upper confidence bound
(Wilson score interval) of the agreement is below min_top1. With 1,024 tokens that flags an agreement of 0.966 or
less, with 4,096 tokens 0.973 or less. The overall thresholds apply to the plain averages over all positions.

Input: the start of the WikiText-103 test set (pinned revision), cut into --num-seqs sequences of --seq-len
tokens (read with pyarrow, which olmicro does not install: `uv pip install pyarrow`), or your own text with
--text-file. Everything runs in bf16, like the evals. vLLM returns only the top 20
log-probabilities per position (plus the actual next token's), so the comparisons use the top 20 of every backend.
"""

import argparse
import itertools
from importlib.util import find_spec
import json
from dataclasses import dataclass
from pathlib import Path

import torch

WIKITEXT = ("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet",
            "b08601e04326c79dfdd32d625aee71d232d685c3")
K = 20  # the most log-probs vLLM returns per position
HIGH_CONF_MARGIN = 0.01  # a disagreement is high-confidence if a backend prefers its token by this much probability
THRESHOLDS = {
    "min_top1": 0.98,  # same next-token prediction; per position range: on the upper confidence bound
    "min_top2": 0.99,  # A's prediction is in B's top 2
    "min_top4": 0.999,  # ... in B's top 4
    "max_high_conf_disagreement": 0.01,
    "max_loss_delta": 0.01,  # |loss A - loss B|, nats per token
}
RANGE_Z = 3.09  # one-sided 99.9% normal quantile for the per-position-range upper bound
# vLLM engine settings of the evals (scripts/eval/olmo_eval/suite.yaml); fp32 Gated DeltaNet state is load-bearing.
VLLM_ENGINE_ARGS = dict(dtype="bfloat16", mamba_ssm_cache_dtype="float32")


@dataclass
class Predictions:
    """Next-token predictions at every position that has a next token (num_seqs * (seq_len - 1) rows)."""

    top_ids: torch.Tensor  # (N, K) most likely first
    top_logp: torch.Tensor  # (N, K)
    target_logp: torch.Tensor  # (N,) log-prob of the actual next token


def load_sequences(tokenizer, text_file: str | None, num_seqs: int, seq_len: int) -> tuple[torch.Tensor, str]:
    if text_file:
        text, source = Path(text_file).read_text(), text_file
    else:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        repo, filename, revision = WIKITEXT
        path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
        text, source = "".join(pq.read_table(path, columns=["text"]).column("text").to_pylist()), "WikiText-103 test"
    ids = tokenizer.backend_tokenizer.encode(text).ids
    if len(ids) < num_seqs * seq_len:
        raise SystemExit(f"{source} has {len(ids):,} tokens, fewer than {num_seqs} x {seq_len}")
    return torch.tensor(ids[:num_seqs * seq_len]).view(num_seqs, seq_len), source


@torch.no_grad()
def predict_from_logits(forward, seqs: torch.Tensor, batch_size: int) -> Predictions:
    parts = []
    for batch in seqs.split(batch_size):
        batch = batch.cuda()
        logp = torch.log_softmax(forward(batch)[:, :-1].float(), dim=-1)
        top = logp.topk(K, dim=-1)
        target = logp.gather(-1, batch[:, 1:, None])
        parts.append([t.flatten(0, 1).cpu() for t in (top.indices, top.values, target)])
    top_ids, top_logp, target = (torch.cat(p) for p in zip(*parts))
    return Predictions(top_ids, top_logp, target.squeeze(-1))


def torch_attention(cfg) -> None:
    """Switch every attention block to torch SDPA (the configs name the FlashAttention kernels of the training GPUs)."""
    if isinstance(cfg, dict):
        if "backend" in cfg and "n_heads" in cfg:
            cfg["backend"] = "torch"
        for v in cfg.values():
            torch_attention(v)


def olmo_core_predictions(ckpt_dir: Path, seqs: torch.Tensor, args) -> Predictions:
    from olmo_core.distributed.checkpoint import load_model_and_optim_state
    from olmo_core.nn.transformer import TransformerConfig

    model_cfg = json.loads((ckpt_dir / "config.json").read_text())["model"]
    torch_attention(model_cfg)
    model = TransformerConfig.from_dict(model_cfg).build(init_device="meta")
    model.to_empty(device="cuda")
    load_model_and_optim_state(str(ckpt_dir / "model_and_optim"), model)
    model = model.to(torch.bfloat16).eval()
    return predict_from_logits(model, seqs, args.batch_size)


def hf_predictions(seqs: torch.Tensor, args) -> Predictions:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.hf, revision=args.revision, trust_remote_code=True,
                                                 dtype=torch.bfloat16).cuda().eval()
    return predict_from_logits(lambda x: model(x, use_cache=False).logits, seqs, args.batch_size)


def vllm_predictions(seqs: torch.Tensor, args) -> Predictions:
    import os

    # Only prompt log-probs are compared, so the sampler does not matter; FlashInfer's needs nvcc to JIT-compile.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.hf, revision=args.revision, tokenizer_revision=args.revision,
              max_model_len=seqs.shape[1] + 1, gpu_memory_utilization=args.gpu_memory_utilization,
              attention_backend=args.vllm_attention_backend, **VLLM_ENGINE_ARGS)
    params = SamplingParams(max_tokens=1, prompt_logprobs=K, detokenize=False)
    outputs = llm.generate([{"prompt_token_ids": s} for s in seqs.tolist()], params)
    top_ids, top_logp, target = [], [], []
    for seq, out in zip(seqs.tolist(), outputs):
        for t in range(1, len(seq)):  # prompt_logprobs[t]: distribution of token t given the tokens before it
            logprobs = out.prompt_logprobs[t]
            ranked = sorted(logprobs.items(), key=lambda kv: -kv[1].logprob)[:K]
            top_ids.append([tok for tok, _ in ranked])
            top_logp.append([lp.logprob for _, lp in ranked])
            target.append(logprobs[seq[t]].logprob)
    return Predictions(torch.tensor(top_ids), torch.tensor(top_logp), torch.tensor(target))


def prob_of(p: Predictions, ids: torch.Tensor) -> torch.Tensor:
    """Probability p gives to ids (0 when outside its top K, where it is below the K-th probability anyway)."""
    return (p.top_logp.exp() * (p.top_ids == ids[:, None])).sum(1)


def position_ranges(seq_len: int) -> list[tuple[int, int]]:
    edges = [0, 16]
    while edges[-1] < seq_len - 1:
        edges.append(min(edges[-1] * 2, seq_len - 1))
    return list(itertools.pairwise(edges))


def wilson_upper(p: float, n: int, z: float = RANGE_Z) -> float:
    """One-sided upper confidence bound of a binomial proportion p observed in n trials (Wilson score)."""
    center, spread = p + z * z / (2 * n), z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return min(1.0, (center + spread) / (1 + z * z / n))


def compare(a: Predictions, b: Predictions, positions: torch.Tensor, seq_len: int) -> dict:
    pick_a, pick_b = a.top_ids[:, 0], b.top_ids[:, 0]
    in_b = {k: (b.top_ids[:, :k] == pick_a[:, None]).any(1).float() for k in (1, 2, 4)}
    margin = torch.maximum(a.top_logp[:, 0].exp() - prob_of(a, pick_b), b.top_logp[:, 0].exp() - prob_of(b, pick_a))
    high_conf = (pick_a != pick_b) & (margin >= HIGH_CONF_MARGIN)
    dlogp = (a.target_logp - b.target_logp).abs()
    by_position = {}
    for lo, hi in position_ranges(seq_len):
        agree = in_b[1][(positions >= lo) & (positions < hi)]
        top1 = agree.mean().item()
        by_position[f"[{lo},{hi})"] = dict(tokens=len(agree), top1=top1, top1_upper=wilson_upper(top1, len(agree)))
    return {
        **{f"top{k}": v.mean().item() for k, v in in_b.items()},
        "high_conf_disagreement": high_conf.float().mean().item(),
        "loss_delta": (b.target_logp.mean() - a.target_logp.mean()).abs().item(),
        "mean_abs_dlogp": dlogp.mean().item(),
        "p99_abs_dlogp": dlogp.quantile(0.99).item(),
        "max_abs_dlogp": dlogp.max().item(),
        "top1_by_position": by_position,
    }


def failures(r: dict) -> list[str]:
    t = THRESHOLDS
    out = [f"top{k} agreement {r[f'top{k}']:.4f} < {t[f'min_top{k}']}" for k in (1, 2, 4)
           if r[f"top{k}"] < t[f"min_top{k}"]]
    out += [f"top1 agreement {v['top1']:.4f} (upper bound {v['top1_upper']:.4f}, {v['tokens']:,} tokens) "
            f"< {t['min_top1']} at positions {rng}"
            for rng, v in r["top1_by_position"].items() if v["top1_upper"] < t["min_top1"]]
    if r["high_conf_disagreement"] > t["max_high_conf_disagreement"]:
        out.append(f"high-confidence disagreements {r['high_conf_disagreement']:.4f} > "
                   f"{t['max_high_conf_disagreement']}")
    if r["loss_delta"] > t["max_loss_delta"]:
        out.append(f"loss delta {r['loss_delta']:.4f} > {t['max_loss_delta']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--olmo-core", type=Path, help="olmo-core checkpoint directory (config.json + model_and_optim/)")
    ap.add_argument("--hf", required=True, help="HF repo id or local model directory (hf and vllm backends)")
    ap.add_argument("--revision", default="main", help="branch of the HF repo (default: main)")
    ap.add_argument("--backends", nargs="+", choices=["olmo-core", "hf", "vllm"], default=["olmo-core", "hf", "vllm"])
    ap.add_argument("--text-file", help="text to use instead of the WikiText-103 test set")
    ap.add_argument("--num-seqs", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4, help="sequences per forward pass (olmo-core, hf)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5, help="vLLM's share of GPU memory")
    ap.add_argument("--vllm-attention-backend", default="FLASH_ATTN",
                    help="the evals used FLASH_ATTN; TRITON_ATTN needs no compiled kernels")
    ap.add_argument("--json-out", type=Path, help="write the full report here")
    args = ap.parse_args()
    if "olmo-core" in args.backends and args.olmo_core is None:
        ap.error("the olmo-core backend needs --olmo-core")
    if len(args.backends) < 2:
        ap.error("need at least two backends")
    # Packages olmicro does not install; check before spending GPU time on the other backends.
    if "vllm" in args.backends and not all(find_spec(m) for m in ("vllm", "vllm_plugin")):
        ap.error("the vllm backend needs vLLM and the vLLM plugin: `uv pip install ./plugins/vllm_plugin` "
                 "(see plugins/vllm_plugin/README.md), or pass --backends olmo-core hf")
    if args.text_file is None and find_spec("pyarrow") is None:
        ap.error("reading the WikiText-103 test set needs pyarrow: `uv pip install pyarrow`, or pass --text-file")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.hf, revision=args.revision, trust_remote_code=True)
    seqs, source = load_sequences(tokenizer, args.text_file, args.num_seqs, args.seq_len)
    positions = torch.arange(args.seq_len - 1).repeat(args.num_seqs)

    preds = {}
    for name in args.backends:  # one at a time, so each one gets the GPU memory the previous one freed
        if name == "olmo-core":
            preds[name] = olmo_core_predictions(args.olmo_core, seqs, args)
        elif name == "hf":
            preds[name] = hf_predictions(seqs, args)
        else:
            preds[name] = vllm_predictions(seqs, args)
        torch.cuda.empty_cache()

    losses = {n: -p.target_logp.mean().item() for n, p in preds.items()}
    pairs = {f"{a} vs {b}": compare(preds[a], preds[b], positions, args.seq_len)
             for a, b in itertools.combinations(args.backends, 2)}

    print(f"{args.hf}@{args.revision}: {args.num_seqs} x {args.seq_len} tokens of {source} "
          f"({len(positions):,} next-token predictions per backend)")
    for n, loss in losses.items():
        print(f"  {n:<10} loss {loss:.4f}")
    print(f"  {'pair':<20} {'top1':>7} {'top2':>7} {'top4':>7} {'hi-conf':>8} {'dloss':>7} "
          f"{'|dlogp| mean':>12} {'p99':>7} {'max':>7}  worst top1 by position")
    failed = []
    for pair, r in pairs.items():
        worst = min(r["top1_by_position"].items(), key=lambda kv: kv[1]["top1"])
        print(f"  {pair:<20} {r['top1']:>7.4f} {r['top2']:>7.4f} {r['top4']:>7.4f} "
              f"{r['high_conf_disagreement']:>8.4f} {r['loss_delta']:>7.4f} {r['mean_abs_dlogp']:>12.4f} "
              f"{r['p99_abs_dlogp']:>7.4f} {r['max_abs_dlogp']:>7.3f}  {worst[1]['top1']:.4f} "
              f"(upper {worst[1]['top1_upper']:.4f}) at {worst[0]}")
        failed += [f"{pair}: {f}" for f in failures(r)]
    print("FAIL\n  " + "\n  ".join(failed) if failed else "PASS")
    if args.json_out:
        args.json_out.write_text(json.dumps({"model": args.hf, "revision": args.revision, "source": source,
                                             "num_seqs": args.num_seqs, "seq_len": args.seq_len,
                                             "thresholds": THRESHOLDS, "range_z": RANGE_Z, "loss": losses,
                                             "pairs": pairs, "failures": failed}, indent=2))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
