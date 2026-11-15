"""test 1 check: run `python day1_test.py` and confirm claims print correctly."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from claim_extractor import extract_claims

SAMPLE_ANSWER = (
    "The Eiffel Tower, which was completed in 1889, is located in Paris and stands "
    "about 330 metres tall. It was designed by Gustave Eiffel and is made of steel."
)

if __name__ == "__main__":
    claims = extract_claims(SAMPLE_ANSWER)
    print(f"Extracted {len(claims)} claims:\n")
    for i, c in enumerate(claims, 1):
        print(f"{i}. {c}")