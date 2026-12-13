"""Trimmed port of openpi's ``src/openpi/models/pi0_config.py`` — the JAX/flax
``BaseModelConfig`` machinery (``create``, ``inputs_spec``, ``get_freeze_filter``,
LoRA) is dropped since this branch only needs the plain hyperparameter dataclass
to build ``PI0Pytorch``.
"""

import dataclasses

from starVLA.model.modules.vlm.pi05.gemma_config import Variant


@dataclasses.dataclass(frozen=True)
class Pi0Config:
    dtype: str = "bfloat16"
    paligemma_variant: Variant = "gemma_2b"
    action_expert_variant: Variant = "gemma_300m"

    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore

    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a
    #   continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # Not used directly by the model; read by the data adapter to decide whether
    # state is tokenized into the prompt (pi05) or left for the model's state_proj (pi0).
    discrete_state_input: bool = None  # type: ignore

    def __post_init__(self):
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
