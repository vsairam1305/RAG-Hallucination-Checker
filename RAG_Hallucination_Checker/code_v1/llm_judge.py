"""LLM judge: final decision for claims the NLI model is unsure about."""
import json
import re

from llm import ask_llm

SYSTEM = "You are a strict fact-checking judge. Reply with ONLY a JSON object."

PROMPT = """Decide whether the CLAIM is supported by the EVIDENCE. Use only the evidence, not your own knowledge.

Labels:
- "Supported": the evidence states or clearly implies the claim.
- "Contradicted": the evidence states something that conflicts with the claim.
- "Unsupported": the evidence does not address the claim.

EVIDENCE:
{evidence}

CLAIM:
{claim}

Reply as JSON: {{"label": "Supported|Contradicted|Unsupported", "reason": "one short sentence"}}"""

VALID = {"supported": "Supported", "contradicted": "Contradicted", "unsupported": "Unsupported"}


def judge_claim(claim: str, passages: list) -> tuple[str, str]:
    evidence = "\n".join(f"- {p.text}" for p in passages)
    raw = ask_llm(PROMPT.format(evidence=evidence, claim=claim), system=SYSTEM)
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(m.group(0)) if m else {}
    label = VALID.get(str(data.get("label", "")).strip().lower(), "Unsupported")
    return label, str(data.get("reason", "")).strip()