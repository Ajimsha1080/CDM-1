"""An optional text encoder, so CDM can match text by meaning and not only by shared words.

Off unless CDM_TEXT_ENCODER names a Hugging Face encoder (a model id such as answerdotai/ModernBERT-base, or a local
folder). It is loaded once, from local files only unless CDM_TEXT_ENCODER_DOWNLOAD=1, so a server never downloads a
model it was not told to. When it loads, it serves:
- memory search in the cognitive engine,
- meaning-based matching of past workflow cases (CDM_SEMANTIC_PRECEDENTS=1),
- meaning-based document search (CDM_SEMANTIC_DOC_SEARCH=1),
- the per-workflow networks, which can then be trained on its embeddings.

If it is asked for and cannot load, status() says why and everything keeps using hashed words.
"""

import logging
import os
import threading
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

ENV_MODEL = "CDM_TEXT_ENCODER"
ENV_DOWNLOAD = "CDM_TEXT_ENCODER_DOWNLOAD"

_lock = threading.Lock()
_loaded: Dict[str, Tuple[Any, Any]] = {}
_errors: Dict[str, str] = {}


def configured_model() -> Optional[str]:
    model = os.environ.get(ENV_MODEL, "").strip()
    return model or None


def encoder_name(model: Optional[str] = None) -> Optional[str]:
    """The name a network records, so it is never scored with a different encoder than the one it learned from."""
    model = model or configured_model()
    return f"text-encoder:{model}" if model else None


def load_text_encoder() -> Optional[Tuple[Any, Any]]:
    """(encoder, tokenizer) for the configured model, or None when none is configured or it cannot load."""
    model = configured_model()
    if model is None:
        return None
    with _lock:
        if model in _loaded:
            return _loaded[model]
        if model in _errors:
            return None
        local_only = os.environ.get(ENV_DOWNLOAD, "").strip().lower() not in ("1", "true", "yes")
        try:
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=local_only)
            encoder = AutoModel.from_pretrained(model, local_files_only=local_only)
            encoder.eval()
        except Exception as e:  # a missing model must not stop the server: it keeps using hashed words
            _errors[model] = f"{type(e).__name__}: {str(e)[:300]}"
            logger.warning("Text encoder %s could not load (%s); using hashed words.", model, _errors[model])
            return None
        _loaded[model] = (encoder, tokenizer)
        return _loaded[model]


def status() -> Dict[str, Any]:
    model = configured_model()
    if model is None:
        return {"text_encoder": None, "mode": "hashed_words"}
    if model in _loaded:
        encoder = _loaded[model][0]
        params = sum(p.numel() for p in encoder.parameters()) if hasattr(encoder, "parameters") else None
        return {"text_encoder": model, "mode": "meaning", "parameters": params, "name": encoder_name(model)}
    return {"text_encoder": model, "mode": "hashed_words", "error": _errors.get(model, "not loaded yet")}
