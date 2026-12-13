"""Plain-dataclass Gemma architecture variants, ported from openpi's
``src/openpi/models/gemma.py`` (stripped of the flax/JAX module code — only the
``Config``/``get_config`` values are needed to build the HF ``GemmaConfig``s in
``gemma_pytorch.py``).
"""

import dataclasses
from typing import Literal

Variant = Literal["dummy", "gemma_300m", "gemma_2b"]


@dataclasses.dataclass
class Config:
    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int


def get_config(variant: Variant) -> Config:
    """Returns config for specified gemma variant."""
    if variant == "dummy":
        return Config(width=64, depth=4, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=16)
    if variant == "gemma_300m":
        # 311M params
        return Config(width=1024, depth=18, mlp_dim=4096, num_heads=8, num_kv_heads=1, head_dim=256)
    if variant == "gemma_2b":
        return Config(width=2048, depth=18, mlp_dim=16_384, num_heads=8, num_kv_heads=1, head_dim=256)
    raise ValueError(f"Unknown variant: {variant}")
