"""Compare verification modes on a labelled test set.

Run:  python evaluate.py --data eval_holdout.json --nli-model base --tag holdout_base
      python evaluate.py --nli-model small --modes nli hybrid hybrid_safe --tag dev_small
      python evaluate.py --modes nli hybrid          (skip LLM-heavy modes)
      python evaluate.py --sleep 2                   (pause after each LLM call; helps with free-tier limits)
Modes: nli, llm, hybrid, hybrid_safe (add _v2 for the detail-checking prompt, e.g. llm_v2, hybrid_safe_v2).
Results are saved as results/summary_<tag>.md and results/predictions_<tag>.csv.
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
    ap.add_argument("--modes", nargs="+", default=["nli", "hybrid", "hybrid_safe", "llm"])
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument("--batches", nargs="+", type=int, default=None,
                    help="only evaluate these batch numbers (1,2 = dev set, 3 = held-out)")
    ap.add_argument("--data", default=os.path.join(BASE, "eval_data_2.json"))
    ap.add_argument("--nli-model", default="base", help="small | base | any Hugging Face model id")
    ap.add_argument("--tag", default=None, help="name for the result files, e.g. dev_base")
    args = ap.parse_args()

    data_path = args.data if os.path.exists(args.data) else os.path.join(BASE, args.data)
    os.environ["NLI_MODEL"] = args.nli_model
    tag = args.tag or f"{os.path.splitext(os.path.basename(data_path))[0]}_{args.nli_model}"
    data = json.load(open(data_path, encoding="utf-8"))
    if args.batches:
        data["claims"] = [c for c in data["claims"] if c.get("batch") in args.batches]
        used = {c["source"] for c in data["claims"]}
        data["sources"] = {k: v for k, v in data["sources"].items() if k in used}
        tag += "_batch" + "".join(str(b) for b in args.batches)
    truth = [c["label"] for c in data["claims"]]
    retrievers = {name: build_retriever(text) for name, text in data["sources"].items()}
    print(f"[NLI model: {args.nli_model}] Loaded {len(truth)} labelled claims from {len(data['sources'])} sources.\n")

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
    try:
        from llm import usage_summary
        usage = usage_summary()
    except Exception:
        usage = {}
    print("LLM models that answered (all modes in this run):", usage or "none")
    open(os.path.join(results_dir, f"summary_{tag}.md"), "w", encoding="utf-8").write(
        f"Test set: {len(truth)} claims | NLI model: {args.nli_model}\n\n" + table + f"\nLLM models that answered (all modes in this run): {usage}\n")

    with open(os.path.join(results_dir, f"predictions_{tag}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim", "truth"] + list(all_preds))
        for i, c in enumerate(data["claims"]):
            w.writerow([c["claim"], c["label"]] + [all_preds[m][i] for m in all_preds])
    print(f"Saved summary_{tag}.md and predictions_{tag}.csv in the results folder (open the CSV to study the mistakes).")


if __name__ == "__main__":
    main()