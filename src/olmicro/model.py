"""The Olmicro architecture.

A hybrid of Gated DeltaNet (GDN) and softmax attention: every 5th layer (layers 4, 9, 14, ...) is
gated attention without positional encoding (NoPE); the others are GDN. All blocks are peri-norm
(RMSNorm before and after each sub-layer) with a SwiGLU feed-forward, and the embeddings are scaled
by sqrt(d_model) and RMS-normalized. Every size uses the same block design; only the width, the
depth and the number of heads change.
"""

import importlib.util
import logging
import math
from dataclasses import dataclass

import torch
from olmo_core.config import DType
from olmo_core.data import TokenizerConfig
from olmo_core.nn.attention import (
    AttentionBackendName,
    AttentionConfig,
    AttentionType,
    GateConfig,
    GatedDeltaNetConfig,
    GateGranularity,
)
from olmo_core.nn.feed_forward import ActivationFunction, FeedForwardConfig
from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType
from olmo_core.nn.lm_head import LMHeadConfig, LMLossImplementation
from olmo_core.nn.transformer import (
    TransformerBlockConfig,
    TransformerBlockType,
    TransformerConfig,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSize:
    d_model: int
    n_layers: int
    n_heads: int


# Parameter counts (total / non-embedding) are those of the released checkpoints.
MODEL_SIZES: dict[str, ModelSize] = {
    "275m": ModelSize(d_model=640, n_layers=10, n_heads=8),  # 275,493,760 / 211,268,480
    "450m": ModelSize(d_model=768, n_layers=15, n_heads=8),  # 454,166,976 / 377,096,640
    "810m": ModelSize(d_model=1024, n_layers=15, n_heads=16),  # 810,354,816 / 707,594,368
    "1.4b": ModelSize(d_model=1280, n_layers=20, n_heads=16),  # 1,422,110,720 / 1,293,660,160
    "2.7b": ModelSize(d_model=1536, n_layers=30, n_heads=16),  # 2,688,613,632 / 2,534,472,960
}
SIZES = tuple(MODEL_SIZES)

ATTENTION_EVERY = 5  # layer i is attention iff i % 5 == 4
HEAD_DIM = 128  # attention and GDN
N_KV_HEADS = 8  # attention (grouped-query for the sizes with 16 heads)
GDN_EXPAND_V = 2.0
FFN_MULTIPLIER = 8  # SwiGLU hidden size = 8 * d_model
NORM_EPS = 1e-6

# FlashAttention generation per GPU architecture (compute capability major version), and the
# modules that provide it. The kernel changes numerics only, never the model or the data.
_FLASH_BY_SM = {
    8: AttentionBackendName.flash_2,  # Ampere / Ada (A100, ...)
    9: AttentionBackendName.flash_3,  # Hopper (H100, ...)
    10: AttentionBackendName.flash_4,  # Blackwell (B200, B300, ...)
}
_FLASH_MODULES = {
    AttentionBackendName.flash_2: ("flash_attn_2_cuda",),
    AttentionBackendName.flash_3: ("flash_attn_3", "flash_attn_interface"),
    AttentionBackendName.flash_4: ("flash_attn.cute",),
}
ATTN_BACKEND_CHOICES = ("auto", *(b.value for b in (AttentionBackendName.torch, *_FLASH_MODULES)))


def _module_installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:  # the parent package is missing
        return False


def resolve_attn_backend(name: str = "auto") -> AttentionBackendName:
    """
    Resolve ``--attn-backend``. ``auto`` picks the FlashAttention generation for the local GPU
    (sm80: flash_2, sm90: flash_3, sm100: flash_4) if that kernel is installed, and PyTorch SDPA
    (``torch``) otherwise. The original runs used flash_3 on H100s and flash_4 on B200/B300s.
    """
    if name != "auto":
        return AttentionBackendName(name)
    if not torch.cuda.is_available():
        return AttentionBackendName.torch
    major = torch.cuda.get_device_capability()[0]
    backend = _FLASH_BY_SM.get(major, AttentionBackendName.torch)
    if backend != AttentionBackendName.torch and not any(
        _module_installed(m) for m in _FLASH_MODULES[backend]
    ):
        log.warning(f"{backend} is the kernel for sm{major}x GPUs but is not installed; using torch")
        backend = AttentionBackendName.torch
    return backend


def build_model_config(
    size: str,
    *,
    tokenizer: TokenizerConfig,
    attn_backend: AttentionBackendName,
    loss_implementation: LMLossImplementation = LMLossImplementation.default,
) -> TransformerConfig:
    s = MODEL_SIZES[size]
    norm = LayerNormConfig(name=LayerNormType.rms, eps=NORM_EPS, bias=False, dtype=DType.float32)
    feed_forward = FeedForwardConfig(
        hidden_size=FFN_MULTIPLIER * s.d_model,
        bias=False,
        activation=ActivationFunction.silu,
        dtype=DType.float32,
    )
    gdn_block = TransformerBlockConfig(
        name=TransformerBlockType.peri_norm,
        sequence_mixer=GatedDeltaNetConfig(
            n_heads=s.n_heads,
            n_v_heads=s.n_heads,
            head_dim=HEAD_DIM,
            expand_v=GDN_EXPAND_V,
            dtype=DType.float32,
        ),
        feed_forward=feed_forward,
        layer_norm=norm,
    )

    def attention_block() -> TransformerBlockConfig:
        return TransformerBlockConfig(
            name=TransformerBlockType.peri_norm,
            sequence_mixer=AttentionConfig(
                name=AttentionType.default,
                n_heads=s.n_heads,
                n_kv_heads=N_KV_HEADS,
                head_dim=HEAD_DIM,
                bias=False,
                rope=None,  # NoPE
                gate=GateConfig(granularity=GateGranularity.elementwise, full_precision=True),
                qk_norm=norm,
                use_head_qk_norm=True,
                backend=attn_backend,
                dtype=DType.float32,
            ),
            feed_forward=feed_forward,
            layer_norm=norm,
        )

    return TransformerConfig(
        d_model=s.d_model,
        vocab_size=tokenizer.padded_vocab_size(),
        n_layers=s.n_layers,
        block=gdn_block,
        block_overrides={
            i: attention_block()
            for i in range(ATTENTION_EVERY - 1, s.n_layers, ATTENTION_EVERY)
        },
        lm_head=LMHeadConfig(
            loss_implementation=loss_implementation,
            layer_norm=norm,
            bias=False,
            dtype=DType.float32,
        ),
        dtype=DType.float32,
        embed_scale=math.sqrt(s.d_model),
        embedding_norm=LayerNormConfig(name=LayerNormType.rms, eps=NORM_EPS, bias=False),
    )
