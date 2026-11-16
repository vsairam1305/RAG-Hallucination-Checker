Test set: 100 claims | NLI model: base

| Mode | Accuracy | Macro-F1 | Halluc. precision | Halluc. recall | Halluc. F1 | LLM calls | Time (s) | Errors |
|---|---|---|---|---|---|---|---|---|
| nli | 0.90 | 0.90 | 0.90 | 0.98 | 0.94 | 0 | 240 | 0 |
| hybrid | 0.98 | 0.98 | 1.00 | 0.98 | 0.99 | 24 | 773 | 0 |
| hybrid_safe | 0.99 | 0.99 | 1.00 | 0.98 | 0.99 | 81 | 1863 | 0 |
| llm | 0.99 | 0.99 | 1.00 | 0.98 | 0.99 | 100 | 141 | 0 |

LLM models that answered (all modes in this run): {'groq/openai/gpt-oss-120b': 162, 'groq/openai/gpt-oss-20b': 43}
