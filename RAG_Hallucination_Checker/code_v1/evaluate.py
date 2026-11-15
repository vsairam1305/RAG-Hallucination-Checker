"""Compare NLI-only, LLM-only and hybrid on the labelled test set.

Run:  python evaluate.py                    (all three modes)
      python evaluate.py --modes nli hybrid (skip the LLM-only run)
      python evaluate.py --sleep 2          (pause after each LLM call; helps with free-tier rate limits)
"""
import argparse
import csv
import json
import os
import time
 
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from pipeline import build_retriever, check_claims

LABELS = ["Supported", "Unsupported", "Contradicted"]
BASE = os.path.dirname(os.path.abspath(__file__))  # so it works from any folder


def run_mode(mode, data, retrievers, sleep):
    preds, results, llm_calls, errors = [], [], 0, 0
    start = time.time()
    for i, item in enumerate(data["claims"], 1):
        try:
            r = check_claims([item["claim"]], retrievers[item["source"]], mode=mode)[0]
            preds.append(r.label)
            results.append(r)
            if r.method == "llm":
                llm_calls += 1
                time.sleep(sleep)
        except Exception as e:
            errors += 1
            preds.append("Unsupported")  # counted as a miss-prone default; reported below
            results.append(None)
            print(f"  [{mode}] claim {i} failed: {e}")
        if i % 10 == 0:
            print(f"  [{mode}] {i}/{len(data['claims'])} done")
    return preds, results, llm_calls, errors, time.time() - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["nli", "llm", "hybrid", "hybrid_safe"])
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument("--data", default=os.path.join(BASE, "eval_data.json"))
    args = ap.parse_args()

    data = json.load(open(args.data, encoding="utf-8"))
    truth = [c["label"] for c in data["claims"]]
    retrievers = {name: build_retriever(text) for name, text in data["sources"].items()}
    print(f"Loaded {len(truth)} labelled claims from {len(data['sources'])} sources.\n")

    all_preds, rows = {}, []
    for mode in args.modes:
        print(f"Running {mode}...")
        preds, results, llm_calls, errors, secs = run_mode(mode, data, retrievers, args.sleep)
        all_preds[mode] = preds

        acc = accuracy_score(truth, preds)
        macro = f1_score(truth, preds, labels=LABELS, average="macro", zero_division=0)
        # Hallucination detection: positive = Unsupported or Contradicted
        t_bad = [t != "Supported" for t in truth]
        p_bad = [p != "Supported" for p in preds]
        prec, rec, f1, _ = precision_recall_fscore_support(t_bad, p_bad, average="binary", zero_division=0)
        rows.append({
            "mode": mode, "accuracy": acc, "macro_f1": macro,
            "halluc_precision": prec, "halluc_recall": rec, "halluc_f1": f1,
            "llm_calls": llm_calls, "seconds": secs, "errors": errors,
        })

        print(f"\nConfusion matrix for {mode} (rows = truth, columns = prediction)")
        print("            " + "  ".join(f"{l[:6]:>6}" for l in LABELS))
        cm = confusion_matrix(truth, preds, labels=LABELS)
        for lab, row in zip(LABELS, cm):
            print(f"{lab:<12}" + "  ".join(f"{v:>6}" for v in row))
        print()

        wrong = [(c, p, r) for c, p, r in zip(data["claims"], preds, results) if p != c["label"]]
        if wrong:
            print(f"Mistakes for {mode} ({len(wrong)}):")
            for c, p, r in wrong:
                conf = f"{r.confidence:.2f}" if r else "n/a"
                how = r.method if r else "error"
                print(f"  truth={c['label']:<12} pred={p:<12} conf={conf} via {how} | {c['claim']}")
            print()

    results_dir = os.path.join(BASE, "results")
    os.makedirs(results_dir, exist_ok=True)

    header = "| Mode | Accuracy | Macro-F1 | Halluc. precision | Halluc. recall | Halluc. F1 | LLM calls | Time (s) | Errors |\n|---|---|---|---|---|---|---|---|---|\n"
    body = "".join(
        f"| {r['mode']} | {r['accuracy']:.2f} | {r['macro_f1']:.2f} | {r['halluc_precision']:.2f} | "
        f"{r['halluc_recall']:.2f} | {r['halluc_f1']:.2f} | {r['llm_calls']} | {r['seconds']:.0f} | {r['errors']} |\n"
        for r in rows
    )
    table = header + body
    print(table)
    open(os.path.join(results_dir, "summary.md"), "w", encoding="utf-8").write(
        f"Test set: {len(truth)} claims\n\n" + table)

    with open(os.path.join(results_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim", "truth"] + list(all_preds))
        for i, c in enumerate(data["claims"]):
            w.writerow([c["claim"], c["label"]] + [all_preds[m][i] for m in all_preds])
    print("Saved summary.md and predictions.csv in the results folder (open the CSV to study the mistakes).")


if __name__ == "__main__":
    main()