"""test 4 check: run `python day4_test.py` (uses your LLM keys)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import check_answer

SOURCE = (
    "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. "
    "It was designed by the engineering firm of Gustave Eiffel. "
    "Construction finished on 31 March 1889. "
    "The tower is 330 metres tall including antennas. "
    "It was the tallest man-made structure in the world until 1930. "
    "The Statue of Liberty was dedicated in New York in 1886."
)

# Deliberately includes 2 wrong statements (1925, stone) and 1 not in the source (visitors)
ANSWER = (
    "The Eiffel Tower is in Paris and was completed in 1925. "
    "It is made of stone and stands about 330 metres tall. "
    "It receives around 7 million visitors every year."
)

if __name__ == "__main__":
    for mode in ["hybrid"]:
        print(f"\n===== MODE: {mode} =====")
        results = check_answer(ANSWER, SOURCE, mode=mode)
        for r in results:
            print(f"\n[{r.label}] via {r.method} (retrieval {r.retrieval_score:.2f}) | {r.claim}")

            if r.label == "Unsupported":
                print("   No supporting evidence found in the sources.")
                print(f"   Closest passage (does not support the claim): {r.evidence}")
            else:
                print(f"   evidence: {r.evidence}")
                
            if r.reason:
                print(f"   reason:   {r.reason}")
        llm_calls = sum(r.method == "llm" for r in results)
        print(f"\nLLM was needed for {llm_calls} of {len(results)} claims.")