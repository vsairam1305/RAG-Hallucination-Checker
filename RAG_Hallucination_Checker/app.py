import streamlit as st

from claim_extractor import extract_claims
from llm import usage_summary
from pipeline import build_retriever, check_claims
from utils import (ICON, SRC_PRIORITY, TEXT_COLOR, align_claims, answer_html, context_html,
                          locate, normalize, results_to_csv, sentence_numbers, source_html, split_answer)
from retriever import _get_model, split_sentences

st.set_page_config(page_title="RAG Hallucination Checker", page_icon="🔍", layout="wide")

SAMPLE_SOURCE = (
    "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. "
    "It was designed by the engineering firm of Gustave Eiffel. "
    "Construction finished on 31 March 1889. "
    "The tower is 330 metres tall including antennas. "
    "It was the tallest man-made structure in the world until 1930. "
    "The Statue of Liberty was dedicated in New York in 1886."
)
SAMPLE_ANSWER = (
    "The Eiffel Tower is in Paris and was completed in 1925. "
    "It is made of stone and stands about 330 metres tall. "
    "It receives around 7 million visitors every year."
)

# Only modes that were evaluated on our test sets are offered here.
MODES = {
    "hybrid_safe": "Hybrid-safe (recommended)",
    "hybrid": "Hybrid (fewest API calls)",
    "nli": "NLI only (offline, no API calls)",
    "llm": "LLM only",
}


def read_upload(f) -> str:
    if f.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join((page.extract_text() or "") for page in PdfReader(f).pages)
    return f.read().decode("utf-8", errors="ignore")


def build_report(answer, sources, results, mode, models_used):
    """Everything the page needs to show traceability; stored in session_state."""
    norm_sources = {n: normalize(t) for n, t in sources.items()}
    items = split_answer(answer, split_sentences)
    try:
        align = align_claims([it["text"] for it in items], [r.claim for r in results], _get_model().encode)
    except Exception:
        align = None
    locs = [locate(r.evidence, norm_sources) for r in results]
    return {"answer": answer, "results": results, "mode": mode, "models": models_used,
            "norm_sources": norm_sources, "items": items, "align": align, "locs": locs}


def where_text(loc, norm_sources) -> str:
    name, a, b = loc
    first, last = sentence_numbers(norm_sources[name], a, b, split_sentences)
    return f"{name}, sentence {first}" if first == last else f"{name}, sentences {first}–{last}"


def show_report(rep):
    results, items, align, locs, norm_sources = (rep["results"], rep["items"], rep["align"],
                                                 rep["locs"], rep["norm_sources"])
    total = len(results)
    counts = {lab: sum(r.label == lab for r in results) for lab in ICON}
    bad = counts["Unsupported"] + counts["Contradicted"]

    st.subheader("Summary")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Claims", total)
    c2.metric("🟢 Supported", counts["Supported"])
    c3.metric("🟠 Unsupported", counts["Unsupported"])
    c4.metric("🔴 Contradicted", counts["Contradicted"])
    c5.metric("Hallucination rate", f"{100 * bad / total:.0f}%",
              help="Share of claims that are Unsupported or Contradicted.")
    llm_used = sum(r.method == "llm" for r in results)
    caption = f"Mode: {MODES.get(rep['mode'], rep['mode'])} · LLM judge used for {llm_used} of {total} claims"
    if rep["models"]:
        caption += " · answered by " + ", ".join(f"{m} ×{n}" for m, n in rep["models"].items())
    st.caption(caption)

    # ---- 1. the original answer, highlighted
    st.subheader("Your answer, checked")
    if align and items:
        st.markdown(answer_html(items, align, results), unsafe_allow_html=True)
        st.caption("Each sentence takes the colour of its worst claim (🔴 contradicted, then 🟠 unsupported, then 🟢 supported). "
                   "C1, C2… are the claims taken from that sentence; hover over a sentence to see them. "
                   "Grey text contained no checkable claim. Claims are matched to sentences by similarity, so check "
                   "the claim list below for the exact wording that was verified.")
    else:
        st.write(rep["answer"])
        st.caption("Sentence highlighting was not available for this answer.")

    # ---- 2. claim by claim, with traceability to the source
    st.subheader("Claim-by-claim verdicts")
    for i, r in enumerate(results):
        loc = locs[i]
        with st.expander(f"C{i + 1} {ICON[r.label]} {r.claim}", expanded=(r.label != "Supported")):
            if align and items:
                st.markdown(f"**From your answer:** “{items[align[i]]['text']}”")
            st.markdown(f"**Verdict:** :{TEXT_COLOR[r.label]}[{r.label}]  ·  decided by **{r.method.upper()}**"
                        + (f"  ·  confidence {r.confidence:.2f}" if r.method == "nli" else ""))
            if r.label == "Unsupported":
                st.markdown("**No supporting evidence found in the sources.**")
                st.caption("Closest passage (does not support the claim)"
                           + (f" · {where_text(loc, norm_sources)}" if loc else "") + f": {r.evidence}")
            else:
                kind = ({"Supported": "Supporting", "Contradicted": "Conflicting"}[r.label]
                        if r.method == "nli" else "Most relevant")
                st.markdown(f"**{kind} evidence**" + (f" · {where_text(loc, norm_sources)}" if loc else "") + ":")
                if loc:
                    name, a, b = loc
                    st.markdown(context_html(norm_sources[name], a, b, r.label, r.method == "llm",
                                             f"C{i + 1} {r.label}: {r.claim}"), unsafe_allow_html=True)
                else:
                    st.write(r.evidence)
            if r.reason:
                st.markdown(f"**Reason:** {r.reason}")

    # ---- 3. the sources, with all evidence highlighted
    with st.expander("Source documents with evidence highlighted"):
        st.caption("🟢 supporting and 🔴 conflicting evidence. A solid underline is the sentence the NLI model used; "
                   "a dashed underline is the closest passage that was shown to the LLM judge. "
                   "Unsupported claims have no evidence to highlight.")
        marks = {}
        for i, (r, loc) in enumerate(zip(results, locs)):
            if loc and r.label in SRC_PRIORITY:
                name, a, b = loc
                marks.setdefault(name, []).append({"start": a, "end": b, "label": r.label, "cid": i,
                                                   "dashed": r.method == "llm", "claim": r.claim})
        for name, text in norm_sources.items():
            st.markdown(f"**{name}**")
            st.markdown(source_html(text, marks.get(name, [])), unsafe_allow_html=True)

    st.download_button("Download results (CSV)", results_to_csv(results, items, align, locs),
                       file_name="hallucination_check_results.csv", mime="text/csv")


st.title("🔍 RAG Hallucination Checker")
st.caption("Paste an AI answer and its source documents. Every claim is checked against the sources.")

if "answer" not in st.session_state:
    st.session_state.answer = ""
    st.session_state.source = ""

with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Verification mode",
        list(MODES),
        format_func=MODES.get,
        help="Hybrid-safe: NLI only confirms high-confidence Supported claims (with no numbers); the LLM judges the rest. "
             "Hybrid: the LLM is used only when NLI is unsure. NLI only: runs offline. LLM only: the LLM judges every claim.",
    )
    k = st.slider("Evidence passages per claim", 1, 5, 3)
    if st.button("Load example"):
        st.session_state.answer = SAMPLE_ANSWER
        st.session_state.source = SAMPLE_SOURCE

    with st.expander("About the modes"):
        st.markdown(
            "Accuracy on our 40-claim held-out test set:\n"
            "- NLI only: 82%, no API calls\n"
            "- Hybrid: 87%, fewer LLM calls than LLM only\n"
            "- Hybrid-safe: 97%\n"
            "- LLM only: 99%\n\n"
            "The test set is small, written by the team, and labeled by one reviewer, so treat these as indicative."
        )

left, right = st.columns(2)
with left:
    answer = st.text_area("AI answer to check", key="answer", height=220)
with right:
    uploads = st.file_uploader("Source documents (PDF or TXT)", type=["pdf", "txt"], accept_multiple_files=True)
    source_text = st.text_area("...or paste source text", key="source", height=140)

if st.button("Check answer", type="primary"):
    sources = {f.name: read_upload(f) for f in uploads}
    if source_text.strip():
        sources["pasted_text"] = source_text
    sources = {n: t for n, t in sources.items() if t.strip()}

    if not answer.strip() or not sources:
        st.warning("Please provide an answer and at least one source.")
        st.stop()

    st.session_state.report = None
    try:
        before = usage_summary()
        with st.spinner("Extracting claims (the first run also loads the models, so it can take a minute)..."):
            claims = extract_claims(answer)
        if not claims:
            st.error("No claims could be extracted. Try a longer, more factual answer.")
            st.stop()

        retriever = build_retriever(sources)
        results = []
        bar = st.progress(0.0, text="Verifying claims...")
        for i, claim in enumerate(claims, 1):
            results.extend(check_claims([claim], retriever, mode=mode, k=k))
            bar.progress(i / len(claims), text=f"Verified {i} of {len(claims)} claims")
        bar.empty()
    except Exception as e:
        msg = str(e)
        if "rate-limited" in msg or "rate limit" in msg.lower():
            st.error(f"The LLM is rate-limited right now. {msg}")
            st.info("Try again in a minute, or switch the mode to 'NLI only', which needs no API calls.")
        else:
            st.error(f"Something went wrong: {msg}")
        st.stop()

    after = usage_summary()
    models_used = {m: n - before.get(m, 0) for m, n in after.items() if n - before.get(m, 0) > 0}
    st.session_state.report = build_report(answer, sources, results, mode, models_used)

# The report lives in session_state, so expanding cards or downloading does not erase it.
if st.session_state.get("report"):
    show_report(st.session_state.report)


"""
import csv
import io

import streamlit as st

from claim_extractor import extract_claims
from llm import usage_summary
from pipeline import build_retriever, check_claims

st.set_page_config(page_title="RAG Hallucination Checker", page_icon="🔍", layout="wide")

SAMPLE_SOURCE = (
    "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. "
    "It was designed by the engineering firm of Gustave Eiffel. "
    "Construction finished on 31 March 1889. "
    "The tower is 330 metres tall including antennas. "
    "It was the tallest man-made structure in the world until 1930. "
    "The Statue of Liberty was dedicated in New York in 1886."
)
SAMPLE_ANSWER = (
    "The Eiffel Tower is in Paris and was completed in 1925. "
    "It is made of stone and stands about 330 metres tall. "
    "It receives around 7 million visitors every year."
)

ICON = {"Supported": "🟢", "Contradicted": "🔴", "Unsupported": "🟠"}
TEXT_COLOR = {"Supported": "green", "Contradicted": "red", "Unsupported": "orange"}

# Only modes that were evaluated on our test sets are offered here.
MODES = {
    "hybrid_safe": "Hybrid-safe (recommended)",
    "hybrid": "Hybrid (fewest API calls)",
    "nli": "NLI only (offline, no API calls)",
    "llm": "LLM only",
}


def read_upload(f) -> str:
    if f.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join((page.extract_text() or "") for page in PdfReader(f).pages)
    return f.read().decode("utf-8", errors="ignore")


def results_to_csv(results) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["claim", "verdict", "decided_by", "nli_confidence", "evidence", "reason"])
    for r in results:
        writer.writerow([r.claim, r.label, r.method,
                         f"{r.confidence:.2f}" if r.method == "nli" else "", r.evidence, r.reason])
    return buf.getvalue().encode("utf-8-sig")  # utf-8-sig so Excel opens it correctly


def show_results(results, mode_used, models_used):
    total = len(results)
    counts = {lab: sum(r.label == lab for r in results) for lab in ICON}
    bad = counts["Unsupported"] + counts["Contradicted"]

    st.subheader("Summary")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Claims", total)
    c2.metric("🟢 Supported", counts["Supported"])
    c3.metric("🟠 Unsupported", counts["Unsupported"])
    c4.metric("🔴 Contradicted", counts["Contradicted"])
    c5.metric("Hallucination rate", f"{100 * bad / total:.0f}%",
              help="Share of claims that are Unsupported or Contradicted.")

    llm_used = sum(r.method == "llm" for r in results)
    caption = f"Mode: {MODES.get(mode_used, mode_used)} · LLM judge used for {llm_used} of {total} claims"
    if models_used:
        caption += " · answered by " + ", ".join(f"{m} ×{n}" for m, n in models_used.items())
    st.caption(caption)

    st.subheader("Claim-by-claim verdicts")
    for r in results:
        with st.expander(f"{ICON[r.label]} {r.claim}", expanded=(r.label != "Supported")):
            st.markdown(f"**Verdict:** :{TEXT_COLOR[r.label]}[{r.label}]  ·  decided by **{r.method.upper()}**"
                        + (f"  ·  confidence {r.confidence:.2f}" if r.method == "nli" else ""))
            if r.label == "Unsupported":
                st.markdown("**No supporting evidence found in the sources.**")
                st.caption(f"Closest passage (does not support the claim): {r.evidence}")
            else:
                kind = ({"Supported": "Supporting", "Contradicted": "Conflicting"}[r.label]
                        if r.method == "nli" else "Most relevant")
                st.markdown(f"**{kind} evidence:** {r.evidence}")
            if r.reason:
                st.markdown(f"**Reason:** {r.reason}")

    st.download_button("Download results (CSV)", results_to_csv(results),
                       file_name="hallucination_check_results.csv", mime="text/csv")


st.title("🔍 RAG Hallucination Checker")
st.caption("Paste an AI answer and its source documents. Every claim is checked against the sources.")

if "answer" not in st.session_state:
    st.session_state.answer = ""
    st.session_state.source = ""

with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Verification mode",
        list(MODES),
        format_func=MODES.get,
        help="Hybrid-safe: NLI only confirms high-confidence Supported claims (with no numbers); the LLM judges the rest. "
             "Hybrid: the LLM is used only when NLI is unsure. NLI only: runs offline. LLM only: the LLM judges every claim.",
    )
    k = st.slider("Evidence passages per claim", 1, 5, 3)
    if st.button("Load example"):
        st.session_state.answer = SAMPLE_ANSWER
        st.session_state.source = SAMPLE_SOURCE

    with st.expander("About the modes"):
        st.markdown(
            "Accuracy on our 40-claim held-out test set:\n"
            "- NLI only: 82%, no API calls\n"
            "- Hybrid: 88%, 85% fewer LLM calls than LLM only\n"
            "- Hybrid-safe: 95%\n"
            "- LLM only: 97%\n\n"
            "The test set is small, written by the team, and labeled by one reviewer, so treat these as indicative."
        )

left, right = st.columns(2)
with left:
    answer = st.text_area("AI answer to check", key="answer", height=220)
with right:
    uploads = st.file_uploader("Source documents (PDF or TXT)", type=["pdf", "txt"], accept_multiple_files=True)
    source_text = st.text_area("...or paste source text", key="source", height=140)

if st.button("Check answer", type="primary"):
    sources = {f.name: read_upload(f) for f in uploads}
    if source_text.strip():
        sources["pasted_text"] = source_text
    sources = {n: t for n, t in sources.items() if t.strip()}

    if not answer.strip() or not sources:
        st.warning("Please provide an answer and at least one source.")
        st.stop()

    st.session_state.results = None
    try:
        before = usage_summary()
        with st.spinner("Extracting claims (the first run also loads the models, so it can take a minute)..."):
            claims = extract_claims(answer)
        if not claims:
            st.error("No claims could be extracted. Try a longer, more factual answer.")
            st.stop()

        retriever = build_retriever(sources)
        results = []
        bar = st.progress(0.0, text="Verifying claims...")
        for i, claim in enumerate(claims, 1):
            results.extend(check_claims([claim], retriever, mode=mode, k=k))
            bar.progress(i / len(claims), text=f"Verified {i} of {len(claims)} claims")
        bar.empty()
    except Exception as e:
        msg = str(e)
        if "rate-limited" in msg or "rate limit" in msg.lower():
            st.error(f"The LLM is rate-limited right now. {msg}")
            st.info("Try again in a minute, or switch the mode to 'NLI only', which needs no API calls.")
        else:
            st.error(f"Something went wrong: {msg}")
        st.stop()

    after = usage_summary()
    st.session_state.results = results
    st.session_state.mode_used = mode
    st.session_state.models_used = {m: n - before.get(m, 0) for m, n in after.items() if n - before.get(m, 0) > 0}

# Results live in session_state, so expanding cards or downloading does not erase them.
if st.session_state.get("results"):
    show_results(st.session_state.results, st.session_state.get("mode_used", ""),
                 st.session_state.get("models_used", {}))

"""