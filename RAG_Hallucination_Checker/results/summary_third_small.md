Test set: 100 claims | NLI model: small

| Mode | Accuracy | Macro-F1 | Halluc. precision | Halluc. recall | Halluc. F1 | LLM calls | Time (s) | Errors |
|---|---|---|---|---|---|---|---|---|
| nli | 0.82 | 0.82 | 0.91 | 0.97 | 0.94 | 0 | 20 | 0 |
| hybrid | 0.92 | 0.92 | 0.97 | 0.97 | 0.97 | 17 | 41 | 0 |
| hybrid_safe | 0.98 | 0.98 | 0.98 | 1.00 | 0.99 | 81 | 130 | 0 |
| llm | 0.99 | 0.99 | 0.98 | 1.00 | 0.99 | 100 | 145 | 0 |

LLM models that answered (all modes in this run): {'groq/openai/gpt-oss-120b': 4, 'groq/openai/gpt-oss-20b': 96, 'groq/qwen/qwen3.8-27b': 97, 'gemini/gemma-4-31b-it': 1}
