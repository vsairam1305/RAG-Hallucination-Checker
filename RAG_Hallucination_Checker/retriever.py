"""Step 2 of the pipeline: chunk sources, embed them, retrieve evidence per claim."""
import re
from dataclasses import dataclass

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


@dataclass
class Passage:
    text: str
    source: str      # file name or label
    index: int       # position within the source


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    return [p.strip() for p in parts if len(p.strip()) > 2]


def chunk_text(text: str, source: str = "source", window: int = 3, stride: int = 1) -> list[Passage]:
    """Sliding window of `window` sentences. Overlap keeps context across boundaries."""
    sents = split_sentences(text)
    if len(sents) <= window:
        return [Passage(" ".join(sents), source, 0)] if sents else []
    passages = []
    for i in range(0, len(sents) - window + 1, stride):
        passages.append(Passage(" ".join(sents[i:i + window]), source, i))
    return passages


class EvidenceRetriever:
    def __init__(self, passages: list[Passage]):
        if not passages:
            raise ValueError("No passages to index. Is the source text empty?")
        self.passages = passages
        emb = _get_model().encode(
            [p.text for p in passages], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        self.index = faiss.IndexFlatIP(emb.shape[1])  # cosine similarity via inner product
        self.index.add(emb)

    def retrieve(self, claim: str, k: int = 3) -> list[tuple[Passage, float]]:
        q = _get_model().encode([claim], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        scores, ids = self.index.search(q, min(k, len(self.passages)))
        return [(self.passages[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]