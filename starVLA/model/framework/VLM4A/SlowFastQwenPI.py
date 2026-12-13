"""Event-driven slow Qwen3-VL + fast visual DiT framework.

This is an additive branch: existing QwenPI classes and checkpoints keep their
original code path. Slow Qwen consumes task/history/visual-memory and produces
latent tokens; DINOv2 always encodes the current observation for the fast DiT.
"""
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.VLM4A.QwenPI_v3 import Qwen_PI_v3
from starVLA.model.modules.dino_model.dino import get_dino_model
from starVLA.model.tools import FRAMEWORK_REGISTRY


@FRAMEWORK_REGISTRY.register("SlowFastQwenPI")
class SlowFastQwenPI(Qwen_PI_v3):
    """Qwen planner latents plus an independent current-vision control path."""

    def __init__(self, config=None, **kwargs):
        super().__init__(config=config, **kwargs)
        sf = self.config.framework.get("slow_fast", {})
        self.slow_latent_tokens = int(sf.get("slow_latent_tokens", 16))
        self.fast_vision_tokens = int(sf.get("fast_vision_tokens", 32))
        self.num_slow_skills = int(sf.get("num_slow_skills", 512))
        self.action_loss_weight = float(sf.get("action_loss_weight", 1.0))
        self.switch_loss_weight = float(sf.get("switch_loss_weight", 1.0))
        self.switch_positive_weight = float(sf.get("switch_positive_weight", 8.0))
        self.slow_skill_loss_weight = float(sf.get("slow_skill_loss_weight", 0.2))

        backbone_name = self.config.framework.dino.get("dino_backbone", "dinov2_vits14")
        dino_cfg = self.config.framework.dino
        self.fast_vision_encoder = get_dino_model(
            backbone_name,
            local_repo=dino_cfg.get("local_repo", None),
            checkpoint=dino_cfg.get("checkpoint", None),
            local_files_only=bool(dino_cfg.get("local_files_only", False)),
        )
        if bool(sf.get("freeze_fast_vision", False)):
            self.fast_vision_encoder.requires_grad_(False)
        dino_dim = int(self.fast_vision_encoder.num_channels)
        self.fast_vision_projector = nn.Sequential(
            nn.LayerNorm(dino_dim), nn.Linear(dino_dim, self.action_dit_hidden_dim)
        )
        self.fast_camera_embedding = nn.Embedding(int(sf.get("max_cameras", 8)), self.action_dit_hidden_dim)
        self.slow_query = nn.Parameter(
            torch.randn(self.slow_latent_tokens, self.action_dit_hidden_dim) * 0.02
        )
        self.slow_resampler = nn.MultiheadAttention(
            self.action_dit_hidden_dim,
            num_heads=int(sf.get("slow_resampler_heads", 8)),
            batch_first=True,
        )
        self.slow_skill_head = nn.Sequential(
            nn.LayerNorm(self.action_dit_hidden_dim),
            nn.Linear(self.action_dit_hidden_dim, self.num_slow_skills),
        )
        self.switch_head = nn.Sequential(
            nn.LayerNorm(self.action_dit_hidden_dim),
            nn.Linear(self.action_dit_hidden_dim, self.action_dit_hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(self.action_dit_hidden_dim // 2, 2),
        )

    def _encode_fast_vision(self, batch_images: List) -> torch.Tensor:
        pil_images = [to_pil_preserve(images) for images in batch_images]
        pixels = self.fast_vision_encoder.prepare_dino_input(pil_images)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            patch_tokens = self.fast_vision_encoder(pixels)
            batch_size, num_views = len(pil_images), len(pil_images[0])
            patch_tokens = patch_tokens.reshape(batch_size, num_views, patch_tokens.shape[1], -1)
            tokens = self.fast_vision_projector(patch_tokens)
            camera_ids = torch.arange(num_views, device=tokens.device).view(1, num_views, 1)
            tokens = tokens + self.fast_camera_embedding(camera_ids)
            tokens = tokens.flatten(1, 2)
            tokens = F.adaptive_avg_pool1d(
                tokens.transpose(1, 2), self.fast_vision_tokens
            ).transpose(1, 2)
        return tokens

    def _encode_slow(self, examples: List[dict]):
        cached = ["slow_latent" in example for example in examples]
        if any(cached):
            if not all(cached):
                raise ValueError("slow_latent must be present for every example in a cached batch")
            slow_latent = torch.as_tensor(
                np.asarray([example["slow_latent"] for example in examples]),
                device=self.slow_query.device,
                dtype=self.slow_query.dtype,
            )
            expected = (self.slow_latent_tokens, self.action_dit_hidden_dim)
            if tuple(slow_latent.shape[1:]) != expected:
                raise ValueError(
                    f"cached slow_latent shape must be [batch, {expected[0]}, {expected[1]}], "
                    f"got {tuple(slow_latent.shape)}"
                )
            # Downstream only uses the list length to construct one context per
            # Action-DiT layer; cached Stage-A training bypasses Qwen entirely.
            return slow_latent, [slow_latent] * self.num_action_dit_layers, None

        prompts = [
            example["slow_prompt"] if "slow_prompt" in example else example["lang"]
            for example in examples
        ]
        memories = [
            to_pil_preserve(
                example["memory_images"] if "memory_images" in example else example["image"]
            )
            for example in examples
        ]
        slow_layers, slow_mask = self._encode_vl_hidden_states(memories, prompts)
        source = slow_layers[-1]
        queries = self.slow_query.unsqueeze(0).expand(source.shape[0], -1, -1)
        key_padding_mask = None if slow_mask is None else ~slow_mask.to(dtype=torch.bool)
        slow_latent, _ = self.slow_resampler(
            queries, source, source, key_padding_mask=key_padding_mask, need_weights=False
        )
        return slow_latent, slow_layers, slow_mask

    def _conditioning(self, examples: List[dict]):
        slow_latent, slow_layers, slow_mask = self._encode_slow(examples)
        fast_tokens = self._encode_fast_vision([example["image"] for example in examples])
        context = torch.cat((slow_latent, fast_tokens), dim=1)
        contexts = [context for _ in slow_layers]
        mask = torch.ones(context.shape[:2], device=context.device, dtype=torch.bool)
        return contexts, mask, slow_latent, fast_tokens

    @torch.inference_mode()
    def plan_slow(self, examples: List[dict]):
        """Run Qwen once at a MODEL_SWITCH boundary and return cacheable state."""
        slow_latent, _, _ = self._encode_slow(examples)
        skill_logits = self.slow_skill_head(slow_latent.mean(dim=1))
        return {
            "slow_latent": slow_latent,
            "slow_skill_id": skill_logits.argmax(dim=-1),
            "slow_skill_logits": skill_logits,
        }

    def _fast_context(self, batch_images: List, slow_latent: torch.Tensor):
        fast_tokens = self._encode_fast_vision(batch_images)
        context = torch.cat((slow_latent, fast_tokens), dim=1)
        contexts = [context for _ in range(self.num_action_dit_layers)]
        mask = torch.ones(context.shape[:2], device=context.device, dtype=torch.bool)
        return contexts, mask, fast_tokens

    @torch.inference_mode()
    def predict_fast(self, examples: List[dict], slow_latent: torch.Tensor):
        """High-frequency path; never invokes Qwen or reads the 39-image memory."""
        contexts, context_mask, fast_tokens = self._fast_context(
            [example["image"] for example in examples], slow_latent
        )
        state = None
        if "state" in examples[0]:
            state = torch.as_tensor(
                np.asarray([example["state"] for example in examples]),
                device=contexts[0].device,
                dtype=contexts[0].dtype,
            )
        actions = self.action_model.predict_action(contexts, state, encoder_attention_mask=context_mask)
        switch_logits = self.switch_head(slow_latent.mean(dim=1) + fast_tokens.mean(dim=1))
        return {
            # NumPy has no bfloat16 dtype.  Training/eval runs under BF16, so
            # all floating-point values crossing the public API boundary must
            # be materialized as FP32 first.
            "normalized_actions": actions.detach().float().cpu().numpy(),
            "switch": switch_logits.argmax(dim=-1).detach().cpu().numpy(),
            "switch_logits": switch_logits.detach().float().cpu().numpy(),
        }

    def forward(self, examples: List[dict] = None, **kwargs):
        if not examples:
            raise ValueError("SlowFastQwenPI.forward requires a non-empty examples batch")
        required_labels = []
        if self.switch_loss_weight > 0.0:
            required_labels.append("switch_label")
        if self.slow_skill_loss_weight > 0.0:
            required_labels.append("slow_skill_id")
        for label in required_labels:
            missing = [index for index, example in enumerate(examples) if label not in example]
            if missing:
                raise KeyError(
                    f"{label!r} is required because its loss weight is enabled; "
                    f"missing from {len(missing)}/{len(examples)} examples"
                )

        # Stage-B slow training avoids running DINO and DiT entirely.
        slow_only = self.action_loss_weight == 0.0 and self.switch_loss_weight == 0.0
        if slow_only:
            slow_latent, _, _ = self._encode_slow(examples)
            pooled = slow_latent.mean(dim=1)
            slow_skill_loss = F.cross_entropy(
                self.slow_skill_head(pooled),
                torch.as_tensor([example["slow_skill_id"] for example in examples], device=pooled.device, dtype=torch.long),
            )
            zero = torch.zeros((), device=pooled.device, dtype=pooled.dtype)
            return {
                "action_loss": self.slow_skill_loss_weight * slow_skill_loss,
                "flow_loss": zero,
                "switch_loss": zero,
                "slow_skill_loss": slow_skill_loss.detach(),
            }

        contexts, context_mask, slow_latent, fast_tokens = self._conditioning(examples)
        actions = torch.as_tensor(
            np.asarray([example["action"] for example in examples]),
            device=contexts[0].device,
            dtype=contexts[0].dtype,
        )[:, -self.action_horizon:]
        state = None
        if "state" in examples[0]:
            state = torch.as_tensor(
                np.asarray([example["state"] for example in examples]),
                device=contexts[0].device,
                dtype=contexts[0].dtype,
            )
        repeats = int(self.config.trainer.get("repeated_diffusion_steps", 2))
        action_loss = self.action_model(
            [value.repeat(repeats, 1, 1) for value in contexts],
            actions.repeat(repeats, 1, 1),
            None if state is None else state.repeat(repeats, 1, 1),
            encoder_attention_mask=context_mask.repeat(repeats, 1),
        )
        # Switching is deliberately owned by the fast system: its classifier
        # sees the current visual observation as well as the cached slow goal.
        slow_pooled = slow_latent.mean(dim=1)
        fast_pooled = fast_tokens.mean(dim=1)
        # Fast owns MODEL_SWITCH and therefore sees both the cached slow goal
        # and the current observation.  Slow skill supervision must only see
        # the slow latent, matching plan_slow() at deployment.
        switch_logits = self.switch_head(slow_pooled + fast_pooled)
        switch_labels = torch.as_tensor(
            [example["switch_label"] for example in examples],
            device=slow_pooled.device,
            dtype=torch.long,
        )
        switch_loss = F.cross_entropy(
            switch_logits,
            switch_labels,
            weight=torch.tensor([1.0, self.switch_positive_weight], device=slow_pooled.device, dtype=slow_pooled.dtype),
        )
        slow_skill_loss = torch.zeros((), device=slow_pooled.device, dtype=slow_pooled.dtype)
        if self.slow_skill_loss_weight > 0.0:
            skill_labels = torch.as_tensor(
                [example["slow_skill_id"] for example in examples],
                device=slow_pooled.device,
                dtype=torch.long,
            )
            slow_skill_loss = F.cross_entropy(self.slow_skill_head(slow_pooled), skill_labels)
        total = self.action_loss_weight * action_loss + self.switch_loss_weight * switch_loss + self.slow_skill_loss_weight * slow_skill_loss
        return {
            "action_loss": total,
            "flow_loss": action_loss.detach(),
            "switch_loss": switch_loss.detach(),
            "slow_skill_loss": slow_skill_loss.detach(),
        }

    @torch.inference_mode()
    def predict_action(self, examples: List[dict] = None, **kwargs):
        # Compatibility one-shot API. Deployment should call plan_slow once,
        # cache its tensor, then call predict_fast until SWITCH is emitted.
        slow = self.plan_slow(examples)
        fast = self.predict_fast(examples, slow["slow_latent"])
        fast.update({
            "slow_skill_id": slow["slow_skill_id"].detach().cpu().numpy(),
            "slow_latent": slow["slow_latent"].detach().float().cpu().numpy(),
        })
        return fast
