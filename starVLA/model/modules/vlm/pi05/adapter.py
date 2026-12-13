"""Adapts starVLA RoboCasa sample dicts to openpi PI0Pytorch's Observation format.

See openpi's ``src/openpi/policies/robocasa_policy.py::RobocasaInputs`` for the
reference transform this mirrors, and ``src/openpi/transforms.py`` for
``pad_to_dim``/``PadStatesAndActions``/``TokenizePrompt`` (the ordering of
tokenize-before-pad below matches ``ModelTransformFactory``'s transform order).
"""

import numpy as np
import torch

from starVLA.model.modules.vlm.pi05.tokenizer import PaligemmaTokenizer

# Camera slot mapping. Verified (2026-07-13) against openpi's own
# groot_openpi_dataset.py, which maps RoboCasa's
# video.robot0_agentview_left -> observation/image (base_0_rgb),
# video.robot0_eye_in_hand   -> observation/wrist_image (left_wrist_0_rgb),
# video.robot0_agentview_right -> observation/right_image (right_wrist_0_rgb).
# This is the exact order of starVLA's RobocasaPandaDataConfig.video_keys, so
# this is a straight positional mapping, not an assumption — these "left/right
# wrist" names are placeholder slots for the vision encoder in both openpi and
# starVLA's RoboCasa setup, not literal wrist cameras.
_IMAGE_SLOT_ORDER = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


class SimpleObservation:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def pad_to_dim(x: np.ndarray, target_dim: int, axis: int = -1) -> np.ndarray:
    current = x.shape[axis]
    if current >= target_dim:
        return x
    pad_width = [(0, 0)] * x.ndim
    pad_width[axis] = (0, target_dim - current)
    return np.pad(x, pad_width, constant_values=0.0)


def _image_to_tensor(img) -> torch.Tensor:
    """PIL.Image (H, W, C) uint8 -> torch [C, H, W] float32 in [-1, 1]."""
    arr = np.asarray(img).astype(np.float32)
    arr = arr / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


class Pi05RobocasaAdapter:
    """Builds PI0Pytorch's `observation`/`actions` inputs from starVLA sample dicts.

    Expected input per example (see starVLA.dataloader.gr00t_lerobot.data_config.
    RobocasaPandaDataConfig + LeRobotSingleDataset._pack_sample):
        - "image": list[PIL.Image] of length 3, order
          [robot0_agentview_left, robot0_eye_in_hand, robot0_agentview_right],
          already resized to 224x224.
        - "lang": str
        - "state": np.ndarray [1, 16] float16, already q99-normalized to ~[-1, 1]
        - "action": np.ndarray [50, 12] float16, already q99-normalized to ~[-1, 1]
          (only present for training batches)
    """

    def __init__(self, action_dim: int = 32, max_state_dim: int = 32, max_token_len: int = 200):
        self.action_dim = action_dim
        self.max_state_dim = max_state_dim
        self.tokenizer = PaligemmaTokenizer(max_len=max_token_len)

    def __call__(self, examples: list, device) -> tuple:
        images = {k: [] for k in _IMAGE_SLOT_ORDER}
        states = []
        tokens_list = []
        masks_list = []
        actions_list = []
        has_actions = all("action" in ex for ex in examples)

        for ex in examples:
            pil_images = ex["image"]
            if len(pil_images) != len(_IMAGE_SLOT_ORDER):
                raise ValueError(
                    f"Pi05 expects exactly {len(_IMAGE_SLOT_ORDER)} camera views, got {len(pil_images)}"
                )
            for slot, img in zip(_IMAGE_SLOT_ORDER, pil_images):
                images[slot].append(_image_to_tensor(img))

            state = np.asarray(ex["state"], dtype=np.float32).reshape(-1)  # [16]
            states.append(state)

            # Tokenize BEFORE padding: state discretization bins assume the raw
            # (un-padded) normalized state, matching openpi's transform order
            # (TokenizePrompt runs before PadStatesAndActions in ModelTransformFactory) —
            # padding with zeros first would inject spurious mid-range state tokens.
            tokens, mask = self.tokenizer.tokenize(ex["lang"], state)
            tokens_list.append(tokens)
            masks_list.append(mask)

            if has_actions:
                action = np.asarray(ex["action"], dtype=np.float32)  # [50, 12]
                actions_list.append(pad_to_dim(action, self.action_dim, axis=-1))

        batch_size = len(examples)
        image_tensors = {k: torch.stack(v).to(device) for k, v in images.items()}
        image_masks = {k: torch.ones(batch_size, dtype=torch.bool, device=device) for k in _IMAGE_SLOT_ORDER}

        state_padded = np.stack([pad_to_dim(s, self.max_state_dim, axis=-1) for s in states])
        observation = SimpleObservation(
            images=image_tensors,
            image_masks=image_masks,
            state=torch.from_numpy(state_padded).float().to(device),
            tokenized_prompt=torch.from_numpy(np.stack(tokens_list)).long().to(device),
            tokenized_prompt_mask=torch.from_numpy(np.stack(masks_list)).bool().to(device),
        )

        actions = None
        if has_actions:
            actions = torch.from_numpy(np.stack(actions_list)).float().to(device)

        return observation, actions
