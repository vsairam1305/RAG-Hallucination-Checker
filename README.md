# RAG Hallucination Checker

A claim-level verification framework for checking whether an
AI-generated answer is supported by user-provided source documents. The
application combines semantic evidence retrieval, Natural Language
Inference (NLI), and strict evidence-only LLM judging to identify
supported, unsupported, and contradicted claims.

## Overview

Retrieval-Augmented Generation (RAG) systems provide language models
with external information, but generated answers can still contain
claims that are unsupported by the retrieved material or directly
contradict it.

**RAG Hallucination Checker** analyzes an AI-generated answer one claim
at a time. It extracts atomic factual claims, retrieves relevant
passages from the supplied source material, and evaluates each claim
using configurable verification modes.

The project provides:

-   A Streamlit interface for submitting an AI-generated answer and its
    source material.
-   PDF and TXT source ingestion, as well as pasted source text.
-   Atomic factual claim extraction using an LLM.
-   Semantic passage retrieval using Sentence Transformers and FAISS.
-   NLI verification using DeBERTa-v3-MNLI.
-   Strict evidence-only LLM judging.
-   Four live verification modes: `nli`, `llm`, `hybrid`, and
    `hybrid_safe`.
-   LLM provider routing with model failover, cooldown handling, and
    Gemini fallback.
-   Per-claim results with labels, confidence, evidence, decision
    method, reason, and retrieval score.
-   An offline evaluation workflow for comparing verification modes on
    labelled JSON test sets.

## Architecture

The application is organized into six stages, followed by a separate
offline evaluation lane.

``` mermaid
flowchart LR
    A["1. Streamlit UI<br/>app.py<br/>Answer + source documents + mode"] -->
    B["2. Input Processing<br/>claim_extractor.py<br/>Atomic claims + PDF/TXT chunks"]
    B --> C["3. Retrieval<br/>retriever.py<br/>Sentence Transformers + FAISS<br/>Top-k evidence per claim"]
    C --> D["4. Verification<br/>pipeline.py"]
    D --> E["5. LLM Provider Router<br/>llm.py<br/>Groq + Gemini fallback"]
    E --> F["6. Result Aggregation<br/>Per-claim verdicts<br/>Supported / Unsupported / Contradicted"]

    D --- G["NLI verifier<br/>verifier.py<br/>DeBERTa-v3-MNLI"]
    D --- H["LLM judge<br/>llm_judge.py<br/>Strict evidence-only assessment"]
    D --- I["Risk detection<br/>risk.py<br/>Numbers, entities, quantifiers, absolutes"]

    J["Offline evaluation<br/>evaluate.py + labelled JSON test sets"] -.-> D
    J --> K["Precision, Recall, F1<br/>CSV predictions + Markdown summaries"]
```

### Runtime workflow

1.  **User input (`app.py`)**\
    The user pastes an AI-generated answer, supplies reference material
    by uploading PDF/TXT files or pasting text, selects a verification
    mode, and chooses the retrieval `top-k` value (default: 3).

2.  **Claim and source processing (`claim_extractor.py`)**\
    The answer is processed into atomic, standalone factual claims.
    Pronouns are resolved where possible. Uploaded PDF/TXT material is
    text-extracted, split into passage chunks, and retained with source
    metadata.

3.  **Evidence retrieval (`retriever.py`)**\
    Sentence Transformers generates embeddings for the source passages.
    FAISS indexes the embeddings and retrieves the top-k most relevant
    passages for each claim, along with similarity scores and source
    metadata.

4.  **Claim verification (`pipeline.py`)**\
    The verification pipeline coordinates the NLI verifier, LLM judge,
    and risk detection logic:

    -   `verifier.py` uses the Hugging Face/PyTorch DeBERTa-v3-MNLI
        model to assess entailment, contradiction, or neutral
        relationships between a source passage and a claim.
    -   `llm_judge.py` applies a strict evidence-only assessment,
        checking details such as entities, roles, places, dates,
        numbers, units, and quantifiers.
    -   `risk.py` detects claims containing potentially sensitive
        factual details, including numbers, named entities, quantifiers,
        and absolute statements.

5.  **LLM provider routing (`llm.py`)**\
    The unified provider wrapper manages model calls, failover,
    rate-limit cooldowns, and Gemini fallback. The configured Groq model
    failover order shown in the architecture is:

    1.  `openai/gpt-oss-120b`
    2.  `openai/gpt-oss-20b`
    3.  `qwen/qwen3.8-27b`

    Gemini is used as a fallback when the Groq models are exhausted. API
    keys are loaded from the `.env` file.

6.  **Result aggregation and display (`app.py`)**\
    The application collects a result for each claim and displays the
    final verdict, confidence, retrieved evidence passage, decision
    method, explanation, and retrieval score. The overall results view
    includes total claims, supported/unsupported/contradicted counts,
    hallucination rate, LLM-escalated count, and expandable claim cards.

## Verification Modes

The framework provides four modes for evaluating factual claims.

| Mode          | Decision Strategy                                                                                                                                       |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `nli`         | Uses NLI verification. Uncertain NLI outcomes are conservatively classified as Unsupported.                                                             |
| `llm`         | Sends every extracted claim to the evidence-only LLM judge.                                                                                             |
| `hybrid`      | Runs NLI first and invokes the LLM judge when the NLI result is uncertain.                                                                              |
| `hybrid_safe` | Accepts an NLI-supported result only when its confidence is at least 0.90; otherwise, it escalates to LLM verification. Risk detection is also applied. |

### Final Verdicts

| Verdict          | Description                                                       |
| ---------------- | ----------------------------------------------------------------- |
| **Supported**    | The available reference evidence supports the claim.              |
| **Unsupported**  | The available evidence does not sufficiently establish the claim. |
| **Contradicted** | The available evidence directly conflicts with the claim.         |

**Important:** Unsupported and Contradicted are different outcomes. A claim can lack sufficient evidence without being directly disproved.

---
## Offline evaluation

The project includes `evaluate.py`, `test_data/`, `tests/`, and
`results/` for development and offline evaluation.

The evaluation workflow compares the verification approaches on labelled
JSON test sets, including:

-   `nli`
-   `llm`
-   `hybrid`
-   `hybrid_safe`

The evaluation process calculates **Precision, Recall, and F1**, saves
per-claim predictions to CSV, and generates Markdown summaries.

Run the evaluation with the options supported by the checked-out
version:

``` bash
python evaluate.py --help
```

Use the test-data format and command-line arguments defined in
`evaluate.py`; do not assume that arbitrary JSON files will be accepted.

---

### Evaluation Metrics

| Metric    | Description                                                       |
| --------- | ----------------------------------------------------------------- |
| Precision | Measures how many predicted positive classifications are correct. |
| Recall    | Measures how many actual positive classifications are identified. |
| F1-Score  | Harmonic mean of precision and recall.                            |

For a meaningful comparison, use the same labelled test set and
evaluation configuration across all verification modes. Report the
dataset size, label distribution, and per-class metrics alongside
aggregate scores.

### Evaluation Workflow

1. Load labelled JSON test datasets.
2. Run the selected verification strategies.
3. Compare predicted labels with ground-truth labels.
4. Calculate Precision, Recall, and F1-Score.
5. Save per-claim predictions to CSV files.
6. Generate Markdown evaluation summaries.

The evaluation outputs are organized in the `results/` directory.

---

## Repository structure

The following structure reflects the repository listing:

``` text
RAG_Hallucination_Checker/
│
├── results/                  # Evaluation outputs and results
├── test_data/                # Labelled evaluation data
├── tests/                    # Project tests
│
├── app.py                    # Streamlit user interface
├── claim_extractor.py        # Atomic factual claim extraction
├── retriever.py              # Embeddings, FAISS indexing and retrieval
├── verifier.py               # DeBERTa-v3-MNLI verification
├── llm_judge.py               # Strict evidence-only LLM judge
├── pipeline.py               # Verification modes and decision orchestration
├── risk.py                   # Risk detection for sensitive factual claims
├── llm.py                    # LLM provider wrapper, failover and fallback
├── evaluate.py               # Offline evaluation and metric calculation
├── utils.py                  # Shared utility functions for frontend
├── check_connection.py       # Provider/API connection checks
│
├── requirements.txt          # Python dependencies
├── .env                      # Local API credentials (do not commit)
└─ .gitignore
```

## Technology Stack

| Component                | Technology                              |
| ------------------------ | --------------------------------------- |
| Programming Language     | Python                                  |
| User Interface           | Streamlit                               |
| LLM Providers            | Groq API, Google Gemini API             |
| LLM Models               | GPT-OSS 120B, GPT-OSS 20B, Qwen 3.8 27B |
| NLI Model                | DeBERTa-v3-base-MNLI-FEVER-ANLI         |
| Deep Learning Framework  | PyTorch                                 |
| NLP Framework            | Hugging Face Transformers               |
| Text Embeddings          | Sentence Transformers                   |
| Vector Similarity Search | FAISS                                   |
| PDF Text Extraction      | PyPDF                                   |
| Configuration Management | Python dotenv / `.env`                  |
| Evaluation               | Precision, Recall, F1-Score             |
| Output Formats           | CSV, Markdown, JSON                     |

---
## Installation ans Setup

### Prerequisites

-   Python installed (Python 3.10 or later is a reasonable starting
    point; use a version compatible with the packages in
    `requirements.txt`).
-   API credentials for the configured LLM providers.
-   Internet access for API calls and, where needed, downloading model
    files.

### 1. Clone the repository

``` bash
git clone https://github.com/vsairam1305/RAG-Hallucination-Checker.git
cd RAG-Hallucination-Checker/RAG_Hallucination_Checker
```

### 2. Create and activate a virtual environment

**Windows**

``` bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS**

``` bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local `.env` file in the `RAG_Hallucination_Checker` directory
and add the API keys expected by `llm.py`.

For example, if the code reads these variable names:

``` env
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
```

Check `llm.py` for the exact environment-variable names used by your
current version. Never publish real API keys. Keep `.env` out of version
control.

### 5. Check provider connectivity

``` bash
python check_connection.py
```

### 6. Launch the Streamlit application

``` bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

## Using the application

1.  Paste the AI-generated answer you want to check.
2.  Upload one or more PDF/TXT source files, or paste the reference
    text.
3.  Select a verification mode: `nli`, `llm`, `hybrid`, or
    `hybrid_safe`.
4.  Set the number of evidence passages to retrieve for each claim. The
    default is 3.
5.  Select **Check Answer**.
6.  Review the overall summary and expand individual claim cards to
    inspect their verdict, evidence, confidence, decision method,
    reason, and retrieval score.

The tool evaluates claims against the supplied reference material. It is
a verification layer; it does not guarantee that the source documents
themselves are correct or complete.

## Offline evaluation

The project includes `evaluate.py`, `test_data/`, `tests/`, and
`results/` for development and offline evaluation.

The evaluation workflow compares the verification approaches on labelled
JSON test sets, including:

-   `nli`
-   `llm`
-   `hybrid`
-   `hybrid_safe`

The evaluation process calculates **Precision, Recall, and F1**, saves
per-claim predictions to CSV, and generates Markdown summaries.

Run the evaluation with the options supported by the checked-out
version:

``` bash
python evaluate.py --help
```

Use the test-data format and command-line arguments defined in
`evaluate.py`; do not assume that arbitrary JSON files will be accepted.



## Limitations

-   Verification quality depends on the relevance, accuracy, and
    completeness of the supplied source documents.
-   Semantic similarity does not necessarily mean that a passage
    supports a claim.
-   NLI and LLM judgments can be uncertain or incorrect.
-   LLM API availability, rate limits, and model responses can affect
    execution.
-   Confidence scores are model outputs and should not automatically be
    interpreted as calibrated probabilities.
-   The framework checks claims against supplied evidence; it does not
    independently establish external truth.

## Future improvements

-   Evaluate on larger and more diverse labelled datasets.
-   Add calibration and threshold analysis for confidence-based
    decisions.
-   Improve retrieval quality for multi-document and long-context
    inputs.
-   Expand automated tests for extraction, retrieval, verification, and
    provider failures.
-   Add more detailed per-class and per-mode evaluation visualizations.
-   Improve traceability between each verdict and its supporting source
    location.

## Security

-   Store API credentials only in a local `.env` file or a secure
    secrets manager.
-   Do not commit API keys, private documents, or sensitive test data.
-   Review `.gitignore` before pushing changes.
-   Avoid uploading confidential source material to third-party LLM
    providers unless permitted.

## Author

**Sairam V**

GitHub: [@vsairam1305](https://github.com/vsairam1305)

## License

No license information was included in the repository structure
provided. Add a `LICENSE` file and specify the license here if you
intend to distribute or reuse the project.
