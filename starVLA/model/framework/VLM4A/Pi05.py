"""Pi05 framework: self-contained wrapper around openpi's ported ``PI0Pytorch``.

Registered as ``framework.name: Pi05``. Unlike the QwenPI/Gemma4PI family, this
framework does NOT use the VLM-interface + separate-action-head split — pi05's
PaliGemma+Gemma-expert architecture with flow matching is a single, tightly
coupled backbone (see starvla_train_pi_qwen3vl_robocasa.yaml's own note that
starVLA's DiT head isn't architecturally compatible with pi0.5's action expert).

Checkpoint loading note: pi05's pretrained weights are loaded from
``config.framework.pi05.pretrained_checkpoint`` (NOT the generic
``config.trainer.pretrained_checkpoint``). The generic trainer path
(`TrainerUtils.load_pretrained_backbones`) calls
``self.model.load_state_dict(checkpoint, strict=False)`` where ``self.model``
is this whole `Pi05` framework instance — so its state_dict keys are prefixed
with ``model.`` (e.g. ``model.action_in_proj.weight``), which would silently
fail to match the checkpoint's bare ``PI0Pytorch`` key names
(``action_in_proj.weight``, ...) under ``strict=False``. Loading directly into
``self.model`` (the inner `PI0Pytorch`) here avoids that prefix mismatch.
"""

from typing import List

import safetensors.torch
import torch

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.vlm.pi05.adapter import Pi05RobocasaAdapter
from starVLA.model.modules.vlm.pi05.pi0_config import Pi0Config
from starVLA.model.modules.vlm.pi05.pi0_pytorch import PI0Pytorch
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)


def _pi0_config_from(cfg) -> Pi0Config:
    pi05_cfg = cfg.framework.pi05
    return Pi0Config(
        dtype=pi05_cfg.get("dtype", "bfloat16"),
        paligemma_variant=pi05_cfg.get("paligemma_variant", "gemma_2b"),
        action_expert_variant=pi05_cfg.get("action_expert_variant", "gemma_300m"),
        action_dim=pi05_cfg.get("action_dim", 32),
        action_horizon=pi05_cfg.get("action_horizon", 50),
        max_token_len=pi05_cfg.get("max_token_len", 200),
        pi05=pi05_cfg.get("pi05", True),
    )


@FRAMEWORK_REGISTRY.register("Pi05")
class Pi05(baseframework):
    def __init__(self, config=None, **kwargs) -> None:
        super().__init__()
        self.pi0_config = _pi0_config_from(config)
        self.model = PI0Pytorch(self.pi0_config)

        pi05_cfg = config.framework.pi05
        # Dataset's real (un-padded) action dim, so predict_action can slice the
        # model's padded action_dim (32) back down — e.g. RoboCasa uses 12.
        self.dataset_action_dim = pi05_cfg.get("dataset_action_dim", None)

        self.adapter = Pi05RobocasaAdapter(
            action_dim=self.pi0_config.action_dim,
            max_state_dim=self.pi0_config.action_dim,
            max_token_len=self.pi0_config.max_token_len,
        )

        pretrained_checkpoint = pi05_cfg.get("pretrained_checkpoint", None)
        if pretrained_checkpoint:
            self._load_pi05_checkpoint(pretrained_checkpoint)

    def _load_pi05_checkpoint(self, checkpoint_path: str) -> None:
        logger.info(f"[Pi05] loading pretrained checkpoint from {checkpoint_path}")
        missing, unexpected = safetensors.torch.load_model(self.model, checkpoint_path, strict=False)
        embed_weight = self.model.paligemma_with_expert.paligemma.language_model.embed_tokens.weight
        lm_head_weight = self.model.paligemma_with_expert.paligemma.lm_head.weight
        if embed_weight.data_ptr() != lm_head_weight.data_ptr():
            raise RuntimeError("Pi0.5 PaliGemma input embedding is not tied to lm_head after pretrained load")
        tied_alias_key = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
        # safetensors stores one representative for shared tensors. A missing
        # alias is harmless only after the pointer identity check above passes.
        missing = set(missing) - {tied_alias_key}
        if missing:
            logger.warning(f"[Pi05] missing keys when loading checkpoint: {missing}")
        if unexpected:
            logger.warning(f"[Pi05] unexpected keys when loading checkpoint: {unexpected}")
        logger.info("[Pi05] verified pretrained PaliGemma input embedding/lm_head weight tie")

    def forward(self, examples: List[dict], **kwargs) -> dict:
        device = next(self.model.parameters()).device
        observation, actions = self.adapter(examples, device)
        if actions is None:
            raise ValueError("Pi05.forward requires 'action' in every example")
        per_element_loss = self.model(observation, actions)
        real_dim = self.dataset_action_dim or per_element_loss.shape[-1]
        if not 0 < real_dim <= per_element_loss.shape[-1]:
            raise ValueError(
                f"Invalid dataset_action_dim={real_dim} for loss shape {tuple(per_element_loss.shape)}"
            )
        output = {
            # Only real robot dimensions contribute gradients. The padded 20
            # dimensions are logged separately and never dilute the objective.
            "action_loss": per_element_loss[..., :real_dim].mean(),
            "padding_loss": per_element_loss[..., real_dim:].mean().detach()
            if real_dim < per_element_loss.shape[-1]
            else per_element_loss.new_zeros(()),
        }
        if real_dim == 12:
            groups = {
                "base_motion_loss": (0, 4),
                "control_mode_loss": (4, 5),
                "ee_position_loss": (5, 8),
                "ee_rotation_loss": (8, 11),
                "gripper_loss": (11, 12),
            }
            output.update(
                {
                    name: per_element_loss[..., start:end].mean().detach()
                    for name, (start, end) in groups.items()
                }
            )
        return output

    def predict_action(self, examples: List[dict], num_steps: int = 10, num_ddim_steps: int = None, **kwargs) -> dict:
        # num_ddim_steps: train_starvla.py's eval_action_model calls
        # predict_action(..., use_ddim=True, num_ddim_steps=20) — PI0Pytorch has
        # no DDIM sampler (only Euler flow-matching integration), but honor the
        # step count it asked for rather than silently ignoring it via **kwargs.
        if num_ddim_steps is not None:
            num_steps = num_ddim_steps
        device = next(self.model.parameters()).device
        observation, _ = self.adapter(examples, device)
        was_training = self.model.training
        self.model.eval()
        # Match _train_step's autocast: DeepSpeed casts this model's weights to
        # bf16, but sample_actions builds its flow-matching noise/state tensors
        # in float32 (matching upstream openpi). Training's forward() is safe
        # because train_starvla.py wraps it in this same autocast; predict_action
        # has no such wrapper of its own, so without this it crashes with
        # "mat1 and mat2 must have the same dtype" the first time eval runs.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actions = self.model.sample_actions(device, observation, num_steps=num_steps)
        if was_training:
            self.model.train()
        if self.dataset_action_dim is not None:
            actions = actions[..., : self.dataset_action_dim]
        return {"normalized_actions": actions.detach().cpu().numpy()}
