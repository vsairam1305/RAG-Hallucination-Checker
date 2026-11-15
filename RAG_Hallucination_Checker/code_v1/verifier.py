"""Step 3 of the pipeline: judge each claim against its evidence with an NLI model.

NLI = Natural Language Inference. For a (premise, hypothesis) pair the model gives
probabilities for: entailment (premise supports it), contradiction, neutral (unrelated).
Here premise = retrieved source passage, hypothesis = the claim.
"""
from dataclasses import dataclass

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
HIGH = 0.70   # confidence needed to accept an NLI verdict (tune on evaluation day)
LOW = 0.30
RELEVANCE_MIN = 0.50  # NLI may only say 'Unsupported' if retrieval similarity is below this (tune later)

_tok = None
_model = None


def _load():
    global _tok, _model
    if _model is None:
        _tok = AutoTokenizer.from_pretrained(NLI_MODEL)
        _model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
        _model.eval()
    return _tok, _model


@dataclass
class Verdict:
    claim: str
    label: str            # Supported | Contradicted | Unsupported | Uncertain
    confidence: float
    evidence: str         # passage that drove the verdict
    scores: dict          # entailment / contradiction / neutral for that passage


def nli_scores(premise: str, hypothesis: str) -> dict:
    tok, model = _load()
    inputs = tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    id2label = model.config.id2label  # read label order from the model, don't hardcode
    return {id2label[i].lower(): float(probs[i]) for i in range(len(probs))}


def _pick(results, key):
    """Strongest score for `key`, but prefer the shortest text that is almost as strong."""
    best = max(r[1][key] for r in results)
    near = [r for r in results if r[1][key] >= best - 0.05]
    return min(near, key=lambda r: len(r[0]))


def verify_claim(claim: str, passages: list, top_score: float | None = None) -> Verdict:
    """`passages`: Passage objects from retriever.py. `top_score`: best retrieval similarity.

    NLI works best on short premises, so every sentence inside each retrieved passage
    (plus the whole passage) is tested and the strongest signal is kept.
    """
    from retriever import split_sentences

    candidates, seen = [], set()
    for p in passages:
        for text in [p.text] + split_sentences(p.text):
            if text not in seen:
                seen.add(text)
                candidates.append(text)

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

    # Not confident, or evidence looks relevant but NLI says neutral -> LLM judge in hybrid mode
    return Verdict(claim, "Uncertain", best_ent[1]["entailment"], best_ent[0], best_ent[1])