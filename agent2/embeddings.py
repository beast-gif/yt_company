"""Local text embeddings for N (niche match). Free, runs on your laptop.

Model downloads once (~90 MB for all-MiniLM-L6-v2) into the Hugging Face cache.
"""
from __future__ import annotations

from typing import List

_model = None
_model_name = None


def _load(model_name: str):
    global _model, _model_name
    if _model is None or _model_name != model_name:
        from sentence_transformers import SentenceTransformer

        print(f"  loading embedding model '{model_name}' (first time downloads it)...")
        _model = SentenceTransformer(model_name)
        _model_name = model_name
    return _model


def embed(texts: List[str], model_name: str):
    """Returns L2-normalized vectors, so cosine similarity = dot product."""
    return _load(model_name).encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def cosine_to_one(target_text: str, texts: List[str], model_name: str) -> List[float]:
    """Cosine similarity of each text in `texts` to `target_text`."""
    vecs = embed([target_text] + texts, model_name)
    target, rest = vecs[0], vecs[1:]
    return [float(round(v @ target, 4)) for v in rest]