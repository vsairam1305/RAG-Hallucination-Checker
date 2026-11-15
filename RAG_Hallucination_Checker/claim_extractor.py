"""Step 1 of the pipeline: split an AI answer into atomic, standalone claims."""
import json
import re

from llm import ask_llm

SYSTEM = (
    "You extract atomic factual claims from text. "
    "Return ONLY a JSON array of strings. No markdown, no commentary."
)

PROMPT_TEMPLATE = """Break the ANSWER below into short, atomic factual claims.

Rules:
- Each claim must be ONE verifiable fact.
- Each claim must be standalone: replace pronouns (he, it, they) with the actual entity.
- Do not add information that is not in the answer.
- Skip opinions, greetings and filler.

ANSWER:
{answer}

JSON array of claims:"""


def _parse_json_list(text: str) -> list[str]:
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, re.DOTALL)  # grab the first [...] block
        if not match:
            return []
        data = json.loads(match.group(0))
    return [str(c).strip() for c in data if str(c).strip()]


def extract_claims(answer: str) -> list[str]:
    raw = ask_llm(PROMPT_TEMPLATE.format(answer=answer), system=SYSTEM)
    return _parse_json_list(raw)