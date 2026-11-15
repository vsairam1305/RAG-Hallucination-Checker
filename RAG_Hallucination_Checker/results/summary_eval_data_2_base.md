Test set: 100 claims | NLI model: base

| Mode | Accuracy | Macro-F1 | Halluc. precision | Halluc. recall | Halluc. F1 | LLM calls | Time (s) | Errors |
|---|---|---|---|---|---|---|---|---|
| nli | 0.90 | 0.90 | 0.93 | 0.98 | 0.96 | 0 | 315 | 0 |
| hybrid | 0.95 | 0.95 | 0.98 | 0.98 | 0.98 | 13 | 384 | 0 |
| hybrid_safe | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 84 | 651 | 0 |
| llm | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 100 | 265 | 0 |

LLM models that answered (all modes in this run): {'groq/openai/gpt-oss-120b': 27, 'groq/openai/gpt-oss-20b': 157, 'groq/qwen/qwen3.8-27b': 11, 'gemini/gemma-4-31b-it': 2}
