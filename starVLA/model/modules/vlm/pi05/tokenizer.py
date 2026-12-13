"""Port of openpi's ``PaligemmaTokenizer`` (``src/openpi/models/tokenizer.py``).

Only the pi05 code path is kept (FAST/binning/FSQ tokenizers are pi0-FAST-only
and not needed here). The SentencePiece model is openpi's own GCS asset
(``gs://big_vision/paligemma_tokenizer.model``, a plain unauthenticated HTTPS
download — do NOT switch this to the HF ``google/paligemma-3b-pt-224``
tokenizer repo, which is gated and returns 403 without an accepted-license HF
token, even through a mirror).

The tokenizer model is loaded from a local directory or HuggingFace cache.
A bundled asset is preferred when available; otherwise a cached copy is used,
with a public HTTPS download as the final fallback. Set
``PALIGEMMA_TOKENIZER_CACHE`` to select the cache file.

"""

import logging
import os

import numpy as np
import sentencepiece

logger = logging.getLogger(__name__)

_TOKENIZER_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
_BUNDLED_PATH = os.path.join(os.path.dirname(__file__), "assets", "paligemma_tokenizer.model")
_CACHE_PATH = os.environ.get(
    "PALIGEMMA_TOKENIZER_CACHE",
    os.path.expanduser("~/.cache/starvla_pi05/paligemma_tokenizer.model"),
)


def _download_tokenizer_model(cache_path: str = _CACHE_PATH) -> str:
    if os.path.exists(_BUNDLED_PATH) and os.path.getsize(_BUNDLED_PATH) > 0:
        return _BUNDLED_PATH
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
        return cache_path
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    logger.info(f"Downloading PaliGemma tokenizer from {_TOKENIZER_URL} -> {cache_path}")
    import urllib.request

    tmp_path = cache_path + ".tmp"
    urllib.request.urlretrieve(_TOKENIZER_URL, tmp_path)  # noqa: S310
    os.replace(tmp_path, cache_path)
    return cache_path


class PaligemmaTokenizer:
    def __init__(self, max_len: int = 200):
        self._max_len = max_len
        path = _download_tokenizer_model()
        with open(path, "rb") as f:
            self._tokenizer = sentencepiece.SentencePieceProcessor(model_proto=f.read())

    def tokenize(self, prompt: str, state: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        cleaned_text = prompt.strip().replace("_", " ").replace("\n", " ")
        if state is not None:
            # Pi05 format: state is part of the discrete language input.
            discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
            state_str = " ".join(map(str, discretized_state))
            full_prompt = f"Task: {cleaned_text}, State: {state_str};\nAction: "
            tokens = self._tokenizer.encode(full_prompt, add_bos=True)
        else:
            # Pi0 format: state is part of the continuous action-expert input.
            tokens = self._tokenizer.encode(cleaned_text, add_bos=True) + self._tokenizer.encode("\n")

        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            padding = [False] * (self._max_len - tokens_len)
            mask = [True] * tokens_len + padding
            tokens = tokens + [0] * len(padding)
        else:
            if tokens_len > self._max_len:
                logger.warning(
                    f"Token length ({tokens_len}) exceeds max length ({self._max_len}), truncating. "
                    "Consider increasing `max_token_len` in the Pi0Config if this happens frequently."
                )
            tokens = tokens[: self._max_len]
            mask = [True] * self._max_len

        return np.asarray(tokens), np.asarray(mask)
