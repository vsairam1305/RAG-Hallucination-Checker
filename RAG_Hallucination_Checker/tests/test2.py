"""test 2 check: run `python day2_test.py` (no API key needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from retriever import EvidenceRetriever, chunk_text

SOURCE = (
    "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. "
    "It was designed by the engineering firm of Gustave Eiffel. "
    "Construction finished on 31 March 1889. "
    "The tower is 330 metres tall including antennas. "
    "It was the tallest man-made structure in the world until 1930. "
    "The Statue of Liberty was dedicated in New York in 1886."
)

CLAIMS = [
    "The Eiffel Tower is located in Paris.",
    "The Eiffel Tower was completed in 1889.",
    "The Eiffel Tower is made of stone.",
]

if __name__ == "__main__":
    retriever = EvidenceRetriever(chunk_text(SOURCE, source="eiffel.txt"))
    for claim in CLAIMS:
        print(f"\nCLAIM: {claim}")
        for passage, score in retriever.retrieve(claim, k=2):
            print(f"  [{score:.2f}] {passage.text}")