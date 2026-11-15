"""Step 3 of the pipeline: judge each claim against its evidence with an NLI model.

NLI = Natural Language Inference. For a (premise, hypothesis) pair the model gives
probabilities for: entailment (premise supports it), contradiction, neutral (unrelated).
Here premise = a source sentence, hypothesis = the claim.

Changes vs the first version:
  * only the TOP_SENTENCES source sentences most similar to the claim are tested, so a
    sentence about something else cannot trigger a false "contradiction";
  * the NLI model is selectable: set env NLI_MODEL to "small" or "base" (or any HF model id).
"""
import os
from dataclasses import dataclass

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NLI_ALIASES = {
    "small": "cross-encoder/nli-deberta-v3-small",
    "base": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
}
DEFAULT_NLI = "base"

HIGH = 0.70            # confidence needed to accept an NLI verdict
LOW = 0.30
RELEVANCE_MIN = 0.50   # NLI may only say 'Unsupported' if retrieval similarity is below this
TOP_SENTENCES = 3      # how many claim-relevant sentences are shown to the NLI model

_tok = None
_model = None
_loaded_name = None


def _model_name() -> str:
    v = os.getenv("NLI_MODEL", DEFAULT_NLI)
    return NLI_ALIASES.get(v, v)


def _load():
    global _tok, _model, _loaded_name
    name = _model_name()
    if _model is None or _loaded_name != name:
        _tok = AutoTokenizer.from_pretrained(name)
        _model = AutoModelForSequenceClassification.from_pretrained(name)
        _model.eval()
        _loaded_name = name
    return _tok, _model


@dataclass
class Verdict:
    claim: str
    label: str            # Supported | Contradicted | Unsupported | Uncertain
    confidence: float
    evidence: str         # sentence that drove the verdict
    scores: dict          # entailment / contradiction / neutral for that sentence


def nli_scores(premise: str, hypothesis: str) -> dict:
    tok, model = _load()
    inputs = tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    id2label = model.config.id2label  # read label order from the model, don't hardcode
    return {id2label[i].lower(): float(probs[i]) for i in range(len(probs))}


def _top_sentences(claim: str, passages: list, n: int) -> list[str]:
    """The n source sentences (from the retrieved passages) most similar to the claim."""
    from retriever import _get_model, split_sentences

    sents, seen = [], set()
    for p in passages:
        for s in split_sentences(p.text):
            if s not in seen:
                seen.add(s)
                sents.append(s)
    if not sents:
        return [p.text for p in passages]
    emb = _get_model().encode([claim] + sents, convert_to_numpy=True, normalize_embeddings=True)
    sims = emb[1:] @ emb[0]
    order = sims.argsort()[::-1][:n]
    return [sents[i] for i in order]


def _pick(results, key):
    """Strongest score for `key`, but prefer the shortest text that is almost as strong."""
    best = max(r[1][key] for r in results)
    near = [r for r in results if r[1][key] >= best - 0.05]
    return min(near, key=lambda r: len(r[0]))


def verify_claim(claim: str, passages: list, top_score: float | None = None) -> Verdict:
    """`passages`: Passage objects from retriever.py. `top_score`: best retrieval similarity."""
    candidates = _top_sentences(claim, passages, TOP_SENTENCES)
    results = [(c, nli_scores(c, claim)) for c in candidates]

    best_ent = _pick(results, "entailment")
    best_con = _pick(results, "contradiction")
    best_neu = max(results, key=lambda r: r[1]["neutral"])

    if best_ent[1]["entailment"] >= HIGH:
        return Verdict(claim, "Supported", best_ent[1]["entailment"], best_ent[0], best_ent[1])
    if best_con[1]["contradiction"] >= HIGH:
        return Verdict(claim, "Contradicted", best_con[1]["contradiction"], best_con[0], best_con[1])

    looks_unrelated = top_score is None or top_score < RELEVANCE_MIN
    if (best_neu[1]["neutral"] >= HIGH and best_ent[1]["entailment"] < LOW
            and best_con[1]["contradiction"] < LOW and looks_unrelated):
        return Verdict(claim, "Unsupported", best_neu[1]["neutral"], passages[0].text, best_neu[1])

    # Not confident, or evidence looks relevant but NLI says neutral -> LLM judge in hybrid modes
    return Verdict(claim, "Uncertain", best_ent[1]["entailment"], best_ent[0], best_ent[1])