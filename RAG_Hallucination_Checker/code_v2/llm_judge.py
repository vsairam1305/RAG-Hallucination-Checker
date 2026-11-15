"""LLM judge: final decision for claims the NLI model cannot settle.

version 1 : simple prompt (original)
version 2 : checks every detail (entity, role, place, number) against the evidence
"""
import json
import re

from llm import ask_llm

SYSTEM = "You are a strict fact-checking judge. Reply with ONLY a JSON object."

PROMPT_V1 = """Decide whether the CLAIM is supported by the EVIDENCE. Use only the evidence, not your own knowledge.

Labels:
- "Supported": the evidence states or clearly implies the claim.
- "Contradicted": the evidence states something that conflicts with the claim.
- "Unsupported": the evidence does not address the claim.

EVIDENCE:
{evidence}

CLAIM:
{claim}

Reply as JSON: {{"label": "Supported|Contradicted|Unsupported", "reason": "one short sentence"}}"""

PROMPT_V2 = """You verify a CLAIM against EVIDENCE. Use only the evidence, never your own knowledge.

Work in two steps.
1. List every checkable detail in the claim: who or what (entities, roles, groups), where, when, how many (numbers, units), and words such as "only", "always", "never", "all".
2. For each detail, find what the evidence says about THAT SAME entity, role, place or group. A detail can use words that appear in the evidence but be attached to the wrong entity, place, group or time. If the evidence gives a different value for the same slot, that detail conflicts.

Decide:
- "Contradicted": at least one detail conflicts with the evidence, even if the other details match.
- "Supported": every detail is stated or clearly implied by the evidence, for the correct entity.
- "Unsupported": no detail conflicts, but at least one detail is not covered by the evidence.

EVIDENCE:
{evidence}

CLAIM:
{claim}

Reply as JSON: {{"details": [{{"detail": "...", "evidence_says": "...", "match": "yes|no|not_stated"}}], "label": "Supported|Contradicted|Unsupported", "reason": "one short sentence"}}"""

VALID = {"supported": "Supported", "contradicted": "Contradicted", "unsupported": "Unsupported"}


def judge_claim(claim: str, passages: list, version: int = 1) -> tuple[str, str]:
    evidence = "\n".join(f"- {p.text}" for p in passages)
    prompt = (PROMPT_V2 if version == 2 else PROMPT_V1).format(evidence=evidence, claim=claim)
    raw = ask_llm(prompt, system=SYSTEM)
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(m.group(0)) if m else {}
    label = VALID.get(str(data.get("label", "")).strip().lower(), "Unsupported")
    return label, str(data.get("reason", "")).strip()