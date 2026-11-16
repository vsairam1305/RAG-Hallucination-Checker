Test set: 100 claims | NLI model: base

| Mode | Accuracy | Macro-F1 | Halluc. precision | Halluc. recall | Halluc. F1 | LLM calls | Time (s) | Errors |
|---|---|---|---|---|---|---|---|---|
| nli | 0.92 | 0.92 | 0.91 | 0.98 | 0.95 | 0 | 249 | 0 |
| hybrid | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 15 | 231 | 0 |
| hybrid_safe | 0.97 | 0.97 | 0.98 | 0.98 | 0.98 | 81 | 316 | 0 |
| llm | 0.98 | 0.98 | 0.98 | 1.00 | 0.99 | 100 | 146 | 0 |

LLM models that answered (all modes in this run): {'groq/openai/gpt-oss-120b': 11, 'groq/openai/gpt-oss-20b': 135, 'groq/qwen/qwen3.8-27b': 50}
