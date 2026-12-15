# RAG Hallucination Checker

### A Claim-Level Verification Framework for Detecting Hallucinations in Retrieval-Augmented Generation (RAG) Systems

\<p align="center">
&#x20; \<b>Verify AI-generated answers against reference evidence using NLI, LLM-based judging, and hybrid verification.\</b>
\</p>

---

## Overview

Retrieval-Augmented Generation (RAG) improves the factual reliability of Large Language Models (LLMs) by providing external knowledge during response generation. However, even RAG-based systems can produce hallucinations, including unsupported statements, fabricated information, and claims that contradict the supplied source documents.

**RAG Hallucination Checker** is a claim-level verification framework designed to identify and analyze such hallucinations in AI-generated responses.

Instead of evaluating an entire response as a single unit, the system extracts individual factual claims, retrieves relevant evidence from reference documents, and evaluates each claim using Natural Language Inference (NLI), LLM-based judgment, or hybrid verification strategies.

The framework provides multiple verification modes, risk-aware decision logic, model fallback handling, and an offline evaluation pipeline for comparing different verification strategies.

## Key Features

- **Atomic Claim Extraction:** Breaks AI-generated answers into standalone factual claims and resolves pronouns where possible.
- **PDF and TXT Support:** Accepts reference documents through file uploads or pasted text.
- **Semantic Evidence Retrieval:** Uses Sentence Transformers and FAISS to retrieve relevant passages for each claim.
- **NLI-Based Verification:** Uses DeBERTa-v3-MNLI to identify entailment, contradiction, and neutral relationships.
- **LLM-Based Verification:** Uses a strict evidence-only LLM judge to evaluate claims against retrieved passages.
- **Hybrid Verification:** Combines NLI and LLM-based verification.
- **Risk Detection:** Identifies potentially sensitive factual details, including numbers, named entities, quantifiers, and absolute statements.
- **Multiple Verification Modes:** Supports NLI, LLM, Hybrid, and Hybrid-Safe modes.
- **LLM Provider Failover:** Supports Groq model failover and Gemini fallback.
- **Claim-Level Results:** Displays individual verdicts, confidence, evidence, reasoning, and retrieval scores.
- **Offline Evaluation:** Compares verification strategies using labelled JSON test datasets and evaluation metrics.

---

## System Architecture

The system consists of six major stages in the live verification workflow, along with a separate offline evaluation pipeline.



### 1. User Interface and Input (app.py)

The application provides a Streamlit-based interface through which users can:

- Paste an AI-generated answer.
- Upload PDF or TXT reference documents.
- Paste reference text directly.
- Select a verification mode.
- Configure the number of evidence passages to retrieve (default: 3).
- Start verification using the **Check Answer** option.

The results dashboard displays:

- Total number of claims.
- Supported, unsupported, and contradicted claims.
- Hallucination rate.
- Number of claims escalated to LLM verification.
- Expandable claim cards containing evidence, decision method, and reasoning.

The interface displays extracted claim cards rather than highlighting claims directly inside the original answer.

### 2. Input Processing

**Claim Extraction (claim_extractor.py)**

The generated answer is processed using an LLM to extract atomic, standalone factual claims.

The extraction process includes:

- Breaking complex sentences into individual factual claims.
- Resolving pronouns where possible.
- Producing a structured JSON list of claims.

**Source Document Processing**

Reference documents are processed through the following steps:

1. Extract text from PDF and TXT documents.
2. Divide extracted text into smaller passages using `chunk_text()`.
3. Preserve source metadata associated with the passage chunks.

PDF text extraction uses PyPDF.

### 3. Semantic Evidence Retrieval (retriever.py)

The retrieval component identifies relevant source passages for every extracted claim.

**Processing workflow:**

1. Load the source passage chunks.
2. Generate semantic embeddings using Sentence Transformers.
3. Store the embeddings in a FAISS similarity index.
4. Retrieve the Top-K most relevant passages for each claim.
5. Return evidence passages along with similarity scores and source metadata.

The default retrieval value is:

`Top-K = 3`

This allows each factual claim to be evaluated against its most relevant available reference passages.

### 4. Verification Pipeline (pipeline.py)

The verification pipeline coordinates the different verification components.

**A. NLI Verifier (verifier.py)**

The NLI verifier uses the following model:

`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`

It is implemented using Hugging Face Transformers and PyTorch.

The verifier evaluates the relationship between a source passage (premise) and a generated claim (hypothesis).

It produces three possible classifications:

| NLI Classification | Meaning                                                            |
| ------------------ | ------------------------------------------------------------------ |
| Entailment         | The evidence supports the claim.                                   |
| Contradiction      | The evidence conflicts with the claim.                             |
| Neutral            | The evidence does not provide sufficient support or contradiction. |

The NLI output also includes a confidence score used by the verification decision logic.

**B. LLM Judge (llm_judge.py)**

The LLM Judge performs strict evidence-only verification.

It evaluates the generated claim against the retrieved reference passages and checks important factual details, including:

- Entity names.
- Roles and relationships.
- Locations and places.
- Dates and numbers.
- Units and measurements.
- Quantifiers and absolute statements.

The judge returns a structured JSON result containing a classification and explanation.

Its purpose is to prevent the model from accepting claims based on external knowledge or assumptions that are not supported by the supplied evidence.

**C. Risk Detection (risk.py)**

The risk detection component identifies claims containing potentially sensitive factual details.

The detection logic focuses on:

- Numbers.
- Named entities.
- Quantifiers.
- Absolute statements.

These details are particularly important because small factual changes can significantly affect the correctness of a claim.

### 5. LLM Provider Router (llm.py)

The framework uses a unified LLM provider wrapper to manage model requests.

It supports:

- Groq API.
- Google Gemini API.

**Groq Model Failover Order**

The configured model failover order is:

| Priority | Model                 |
| -------- | --------------------- |
| 1        | `openai/gpt-oss-120b` |
| 2        | `openai/gpt-oss-20b`  |
| 3        | `qwen/qwen3.8-27b`    |

The provider wrapper includes:

- Model failover handling.
- Rate-limit cooldown mechanisms.
- Skipping unavailable models.
- Gemini fallback when Groq models are exhausted.

API credentials are loaded from environment variables configured through the `.env` file.

### 6. Result Aggregation

The verification pipeline collects the result for every extracted claim.

Each claim result includes:

| Field            | Description                                           |
| ---------------- | ----------------------------------------------------- |
| Claim Text       | Extracted factual statement.                          |
| Final Label      | Supported, Unsupported, or Contradicted.              |
| Confidence       | Confidence associated with the verification decision. |
| Evidence Passage | Retrieved source passage used for verification.       |
| Decision Method  | NLI or LLM verification method.                       |
| Reason           | Explanation for the assigned verdict.                 |
| Retrieval Score  | Similarity score associated with retrieved evidence.  |

The final results are returned to the Streamlit interface.

### Final Verdicts

| Verdict          | Description                                                       |
| ---------------- | ----------------------------------------------------------------- |
| **Supported**    | The available reference evidence supports the claim.              |
| **Unsupported**  | The available evidence does not sufficiently establish the claim. |
| **Contradicted** | The available evidence directly conflicts with the claim.         |

**Important:** Unsupported and Contradicted are different outcomes. A claim can lack sufficient evidence without being directly disproved.

---

## Verification Modes

The framework provides four modes for evaluating factual claims.

| Mode          | Decision Strategy                                                                                                                                       |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `nli`         | Uses NLI verification. Uncertain NLI outcomes are conservatively classified as Unsupported.                                                             |
| `llm`         | Sends every extracted claim to the evidence-only LLM judge.                                                                                             |
| `hybrid`      | Runs NLI first and invokes the LLM judge when the NLI result is uncertain.                                                                              |
| `hybrid_safe` | Accepts an NLI-supported result only when its confidence is at least 0.90; otherwise, it escalates to LLM verification. Risk detection is also applied. |

### Why Hybrid Verification?

NLI models and LLM judges have different strengths and limitations.

- NLI provides a dedicated entailment and contradiction classification mechanism.
- LLM judges can analyze detailed factual relationships using retrieved evidence.
- Hybrid verification combines both approaches to reduce dependence on a single verification method.
- Hybrid-Safe introduces a stricter confidence threshold before accepting NLI-supported claims.

The objective is to improve the reliability of claim-level verification while reducing unnecessary LLM calls where possible.

---

## Offline Evaluation Framework

The project includes a separate offline evaluation pipeline implemented in `evaluate.py`.

This pipeline is independent of the normal live user request workflow.

It compares different verification strategies using labelled JSON test datasets.

### Evaluation Modes

| Verification Mode | Description                                        |
| ----------------- | -------------------------------------------------- |
| NLI               | NLI-only verification.                             |
| LLM               | LLM-only verification.                             |
| Hybrid            | Combined NLI and LLM verification.                 |
| Hybrid-Safe       | Confidence-based hybrid verification.              |
| Hybrid-Safe V2    | An additional version of the Hybrid-Safe strategy. |

### Evaluation Metrics

| Metric    | Description                                                       |
| --------- | ----------------------------------------------------------------- |
| Precision | Measures how many predicted positive classifications are correct. |
| Recall    | Measures how many actual positive classifications are identified. |
| F1-Score  | Harmonic mean of precision and recall.                            |

### Evaluation Workflow

1. Load labelled JSON test datasets.
2. Run the selected verification strategies.
3. Compare predicted labels with ground-truth labels.
4. Calculate Precision, Recall, and F1-Score.
5. Save per-claim predictions to CSV files.
6. Generate Markdown evaluation summaries.

The evaluation outputs are organized in the `results/` directory.

---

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

## Repository Structure

```text
RAG-Hallucination-Checker/
│
└── RAG_Hallucination_Checker/
    │
    ├── results/
    │   └── Evaluation outputs and reports
    │
    ├── test_data/
    │   └── Labelled JSON evaluation datasets
    │
    ├── tests/
    │   └── Project test cases
    │
    ├── app.py
    │   └── Streamlit application interface
    │
    ├── check_connection.py
    │   └── LLM provider connectivity checks
    │
    ├── claim_extractor.py
    │   └── Atomic factual claim extraction
    │
    ├── evaluate.py
    │   └── Offline evaluation and metric calculation
    │
    ├── llm.py
    │   └── LLM provider routing and fallback
    │
    ├── llm_judge.py
    │   └── Evidence-only LLM verification
    │
    ├── pipeline.py
    │   └── Verification orchestration and decision logic
    │
    ├── retriever.py
    │   └── Embeddings and FAISS-based retrieval
    │
    ├── utils.py
    │   └── Shared utility functions
    │
    ├── verifier.py
    │   └── NLI-based verification
    │
    ├── requirements.txt
    │   └── Python dependencies
    │
    ├── .env
    │   └── Local API configuration
    │
    ├── .gitignore
    │
    └── Readme.md
```

The architecture diagram also identifies `risk.py` as the risk detection module. Add it to the repository tree if that file is present in your current working version.

---

## Installation and Setup

### Prerequisites

- Python environment compatible with the dependencies in `requirements.txt`.
- Groq API key.
- Google Gemini API key.
- Internet connectivity for API requests and model downloads.

### 1. Clone the Repository

```bash
git clone https://github.com/vsairam1305/RAG-Hallucination-Checker.git
```

Navigate to the project directory:

```bash
cd RAG-Hallucination-Checker/RAG_Hallucination_Checker
```

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure API Keys

Create a `.env` file in the project directory.

Add the API credentials using the variable names expected by your `llm.py` implementation.

For example:

```env
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
```

**API Key Sources:**

- Google AI Studio: [https://aistudio.google.com/](https://aistudio.google.com/)
- Groq Console: [https://console.groq.com/](https://console.groq.com/)

Never expose real API keys in a public repository.

### 5. Check API Connectivity

Run the connection-checking script:

```bash
python check_connection.py
```

### 6. Launch the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the application.

---

## How to Use

1. Open the Streamlit application.
2. Paste the AI-generated answer you want to verify.
3. Upload PDF/TXT reference documents or paste source text.
4. Select a verification mode:
   - NLI
   - LLM
   - Hybrid
   - Hybrid-Safe
5. Configure the Top-K retrieval value (default: 3).
6. Click **Check Answer**.
7. Review the overall verification summary.
8. Expand individual claim cards to inspect the verdict, confidence, retrieved evidence, decision method, reasoning, and retrieval score.

---

## Project Limitations

- Verification depends on the quality and completeness of the supplied reference documents.
- Semantic similarity does not necessarily indicate factual support.
- NLI models may produce incorrect classifications for complex factual relationships.
- LLM judges can still make incorrect decisions or misinterpret evidence.
- API rate limits and provider availability can affect verification.
- Confidence scores should not automatically be interpreted as calibrated probabilities.
- The framework evaluates claims against supplied evidence; it does not independently establish the truth of the source documents.

---

## Future Enhancements

- Expand evaluation using larger and more diverse benchmark datasets.
- Improve semantic retrieval and evidence ranking.
- Introduce confidence calibration and threshold optimization.
- Add more detailed evidence-level explanations.
- Improve support for large document collections.
- Expand automated testing across extraction, retrieval, and verification components.
- Introduce additional NLI models and verification strategies.
- Improve evaluation visualizations and comparative reporting.

---

## Security Considerations

- Store API keys in environment variables or a secure secrets manager.
- Never publish API credentials.
- Do not commit private documents or sensitive test data.
- Review `.gitignore` before pushing changes.
- Rotate any API credentials that may have been exposed in a public commit.
- Avoid sending confidential documents to external LLM providers unless authorized.

---

## Author

**Sairam V**

GitHub: [@vsairam1305](https://github.com/vsairam1305)

Repository: [RAG-Hallucination-Checker](https://github.com/vsairam1305/RAG-Hallucination-Checker)

---

## License

No license information was provided in the repository listing. Add an appropriate `LICENSE` file if you intend to distribute or permit reuse of this project.

---

\<p align="center">   \<b>RAG Hallucination Checker\</b>\<br>   Making AI-generated answers more evidence-aware and reliable. \</p>
