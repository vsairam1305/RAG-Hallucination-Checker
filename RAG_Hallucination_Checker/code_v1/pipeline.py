"""End-to-end pipeline: answer + sources -> verdict per claim.

mode="nli"    : NLI model only (fast, free). Unsure claims are labelled Unsupported.
mode="llm"    : LLM judge for every claim.
mode="hybrid" : NLI first, LLM judge only when NLI is unsure.
mode="hybrid_safe": NLI only trusted for high-confidence Supported; everything else goes to the LLM judge.
"""
from dataclasses import dataclass

from claim_extractor import extract_claims
from llm_judge import judge_claim
from retriever import EvidenceRetriever, chunk_text
from verifier import verify_claim

SAFE_SUPPORT = 0.90  # hybrid_safe: minimum NLI confidence to accept a Supported verdict without the LLM
 

@dataclass
class ClaimResult:
    claim: str
    label: str              # Supported | Contradicted | Unsupported
    confidence: float       # NLI confidence (0 when the LLM decided)
    evidence: str
    method: str             # "nli" or "llm"
    reason: str = ""
    retrieval_score: float = 0.0   # best similarity between claim and any passage


def build_retriever(sources) -> EvidenceRetriever:
    """`sources` is a plain string, or a dict of {file_name: text}."""
    if isinstance(sources, str):
        sources = {"source": sources}
    passages = []
    for name, text in sources.items():
        passages.extend(chunk_text(text, source=name))
    return EvidenceRetriever(passages)


def check_claims(claims: list[str], retriever: EvidenceRetriever, mode: str = "hybrid", k: int = 3):
    results = []
    for claim in claims:
        hits = retriever.retrieve(claim, k=k)
        passages = [p for p, _ in hits]
        top = hits[0][1] if hits else 0.0

        if mode == "llm":
            label, reason = judge_claim(claim, passages)
            results.append(ClaimResult(claim, label, 0.0, passages[0].text, "llm", reason, top))
            continue

        v = verify_claim(claim, passages, top_score=top)
        if mode == "hybrid_safe":
            trusted = v.label == "Supported" and v.confidence >= SAFE_SUPPORT
        else:
            trusted = v.label != "Uncertain"

        if trusted:
            results.append(ClaimResult(claim, v.label, v.confidence, v.evidence, "nli", "", top))
        elif mode in ("hybrid", "hybrid_safe"):
            label, reason = judge_claim(claim, passages)
            results.append(ClaimResult(claim, label, v.confidence, v.evidence, "llm", reason, top))
        else:  # nli-only: treat "unsure" as not supported
            results.append(ClaimResult(claim, "Unsupported", v.confidence, v.evidence, "nli", "", top))
    return results


def check_answer(answer: str, sources, mode: str = "hybrid", k: int = 3):
    claims = extract_claims(answer)
    retriever = build_retriever(sources)
    return check_claims(claims, retriever, mode=mode, k=k)