Test set: 40 claims | NLI model: base

| Mode | Accuracy | Macro-F1 | Halluc. precision | Halluc. recall | Halluc. F1 | LLM calls | Time (s) | Errors |
|---|---|---|---|---|---|---|---|---|
| nli | 0.82 | 0.82 | 0.90 | 0.93 | 0.91 | 0 | 99 | 0 |
| hybrid | 0.88 | 0.87 | 0.93 | 0.93 | 0.93 | 6 | 106 | 0 |
| hybrid_safe | 0.95 | 0.95 | 1.00 | 0.96 | 0.98 | 34 | 137 | 0 |
| llm | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 40 | 79 | 0 |

LLM models that answered (all modes in this run): {'groq/openai/gpt-oss-120b': 5, 'groq/openai/gpt-oss-20b': 71, 'groq/qwen/qwen3.8-27b': 3, 'gemini/gemma-4-31b-it': 1}
