"""test 3 check: run `python day3_test.py` (no API key needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from retriever import EvidenceRetriever, chunk_text
from verifier import verify_claim

SOURCE = (
    "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. "
    "It was designed by the engineering firm of Gustave Eiffel. "
    "Construction finished on 31 March 1889. "
    "The tower is 330 metres tall including antennas. "
    "It was the tallest man-made structure in the world until 1930. "
    "The Statue of Liberty was dedicated in New York in 1886."
)

CLAIMS = [
    "The Eiffel Tower is located in Paris.",                 # expect Supported
    "The Eiffel Tower was completed in 1889.",               # expect Supported
    "The Eiffel Tower was completed in 1925.",               # expect Contradicted
    "The Eiffel Tower is made of stone.",                    # expect Contradicted or Unsupported
    "The Eiffel Tower receives 7 million visitors a year.",  # expect Unsupported
]

if __name__ == "__main__":
    retriever = EvidenceRetriever(chunk_text(SOURCE, source="eiffel.txt"))
    for claim in CLAIMS:
        hits = [p for p, _ in retriever.retrieve(claim, k=3)]
        v = verify_claim(claim, hits)
        print(f"\nCLAIM:    {claim}")
        print(f"VERDICT:  {v.label} ({v.confidence:.2f})")
        print(f"EVIDENCE: {v.evidence}")