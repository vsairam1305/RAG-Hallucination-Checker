"""End-to-end pipeline: answer + sources -> verdict per claim.

Modes (add "_v2" to use the detail-checking judge prompt, e.g. "hybrid_safe_v2"):
  nli          : NLI model only. Unsure claims are labelled Unsupported.
  llm          : LLM judge for every claim.
  hybrid       : NLI first, LLM judge only when NLI is unsure.
  hybrid_safe  : NLI only trusted for high-confidence Supported; everything else goes to the LLM.
                 With _v2, claims containing numbers or absolute words always go to the LLM too.
"""
import re
from dataclasses import dataclass

from claim_extractor import extract_claims
from llm_judge import judge_claim
from retriever import EvidenceRetriever, chunk_text
from verifier import verify_claim

ROUTE_NUMBERS_TO_LLM = True   # hybrid_safe: claims containing numbers are never accepted from NLI alone
_NUM = re.compile(
    r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty"
    r"|hundred|thousand|million|billion|lakh|crore)\b", re.I)


def has_number(text: str) -> bool:
    return bool(_NUM.search(text))


SAFE_SUPPORT = 0.90  # minimum NLI confidence to accept a Supported verdict without the LLM

# Claims with numbers or absolute words are high-risk for swapped details.
RISKY = re.compile(
    r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion|"
    r"only|always|never|all|none|every)\b", re.I)


@dataclass
class ClaimResult:
    claim: str
    label: str              # Supported | Contradicted | Unsupported
    confidence: float       # NLI confidence (0 when the LLM decided)
    evidence: str
    method: str             # "nli" or "llm"
    reason: str = ""
    retrieval_score: float = 0.0


def build_retriever(sources) -> EvidenceRetriever:
    """`sources` is a plain string, or a dict of {file_name: text}."""
    if isinstance(sources, str):
        sources = {"source": sources}
    passages = []
    for name, text in sources.items():
        passages.extend(chunk_text(text, source=name))
    return EvidenceRetriever(passages)


def check_claims(claims: list[str], retriever: EvidenceRetriever, mode: str = "hybrid", k: int = 3):
    version = 2 if mode.endswith("_v2") else 1
    base = mode[:-3] if version == 2 else mode

    results = []
    for claim in claims:
        hits = retriever.retrieve(claim, k=k)
        passages = [p for p, _ in hits]
        top = hits[0][1] if hits else 0.0

        if base == "llm":
            label, reason = judge_claim(claim, passages, version)
            results.append(ClaimResult(claim, label, 0.0, passages[0].text, "llm", reason, top))
            continue

        v = verify_claim(claim, passages, top_score=top)
        if base == "hybrid_safe":
            trusted = (v.label == "Supported" and v.confidence >= SAFE_SUPPORT
                       and not (ROUTE_NUMBERS_TO_LLM and has_number(claim)))
            if version == 2 and RISKY.search(claim):
                trusted = False
        else:
            trusted = v.label != "Uncertain"

        if trusted:
            results.append(ClaimResult(claim, v.label, v.confidence, v.evidence, "nli", "", top))
        elif base in ("hybrid", "hybrid_safe"):
            label, reason = judge_claim(claim, passages, version)
            results.append(ClaimResult(claim, label, v.confidence, v.evidence, "llm", reason, top))
        else:  # nli-only: treat "unsure" as not supported
            results.append(ClaimResult(claim, "Unsupported", v.confidence, v.evidence, "nli", "", top))
    return results


def check_answer(answer: str, sources, mode: str = "hybrid_safe", k: int = 3):
    claims = extract_claims(answer)
    retriever = build_retriever(sources)
    return check_claims(claims, retriever, mode=mode, k=k)