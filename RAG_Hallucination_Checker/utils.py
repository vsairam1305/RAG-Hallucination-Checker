"""Pure helpers for the Streamlit report: highlighting, evidence location, CSV export.
No Streamlit import here, so everything can be tested on its own."""
import csv
import html
import io
import re

ICON = {"Supported": "🟢", "Contradicted": "🔴", "Unsupported": "🟠"}
TEXT_COLOR = {"Supported": "green", "Contradicted": "red", "Unsupported": "orange"}
BG = {"Supported": "rgba(46,160,67,0.28)", "Unsupported": "rgba(240,136,62,0.32)",
      "Contradicted": "rgba(248,81,73,0.30)"}
LINE = {"Supported": "#2ea043", "Unsupported": "#f0883e", "Contradicted": "#f85149"}
WORST = {"Supported": 1, "Unsupported": 2, "Contradicted": 3}   # colours a whole answer sentence
SRC_PRIORITY = {"Supported": 1, "Contradicted": 2}              # source text shows only these two


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- answer side
def split_answer(answer: str, splitter) -> list[dict]:
    """Sentences of the answer, remembering line breaks: [{"text": ..., "br": n_line_breaks_after}]."""
    items = []
    for line in answer.splitlines():
        line = line.strip()
        if not line:
            if items:
                items[-1]["br"] += 1
            continue
        for s in (splitter(line) or [line]):
            items.append({"text": s, "br": 0})
        items[-1]["br"] += 1
    return items


def align_claims(sentences: list[str], claims: list[str], encode):
    """Index of the answer sentence each claim most likely came from.
    `encode` turns a list of texts into unit-length vectors (the embedding model's encode)."""
    if not sentences or not claims:
        return None
    vecs = encode(list(claims) + list(sentences))
    n = len(claims)
    out = []
    for i in range(n):
        best, best_sim = 0, -2.0
        for j in range(len(sentences)):
            sim = sum(float(a) * float(b) for a, b in zip(vecs[i], vecs[n + j]))
            if sim > best_sim:
                best, best_sim = j, sim
        out.append(best)
    return out


def chip(cid: int, label: str) -> str:
    return f'<sup style="font-size:0.7em;margin-left:2px;white-space:nowrap">C{cid + 1}{ICON[label]}</sup>'


def mark(label: str, inner_html: str, title: str = "", dashed: bool = False) -> str:
    tip = html.escape(title, quote=True).replace("\n", "&#10;")
    style = "dashed" if dashed else "solid"
    return (f'<mark style="background:{BG[label]};color:inherit;padding:1px 3px;border-radius:4px;'
            f'border-bottom:2px {style} {LINE[label]}" title="{tip}">{inner_html}</mark>')


def answer_html(items: list[dict], align: list[int], results) -> str:
    per_sentence = {}
    for ci, si in enumerate(align):
        per_sentence.setdefault(si, []).append(ci)
    out = []
    for si, it in enumerate(items):
        text = html.escape(it["text"])
        cis = per_sentence.get(si, [])
        if cis:
            worst = max((results[c].label for c in cis), key=WORST.get)
            tip = "\n".join(f"C{c + 1} {results[c].label}: {results[c].claim}" for c in cis)
            text = mark(worst, text, tip) + "".join(chip(c, results[c].label) for c in cis)
        else:  # no checkable claim in this sentence (opinion, filler): show it dimmed
            text = f'<span style="opacity:0.6">{text}</span>'
        out.append(text + ("<br>" * it["br"] if it["br"] else " "))
    return '<div style="line-height:2">' + "".join(out) + "</div>"


# ---------------------------------------------------------------- source side
def locate(evidence: str, norm_sources: dict):
    """(document name, start, end) of the evidence text inside the normalized sources, or None."""
    ev = normalize(evidence)
    if not ev:
        return None
    for name, text in norm_sources.items():
        i = text.find(ev)
        if i != -1:
            return name, i, i + len(ev)
    return None


def sentence_numbers(text: str, start: int, end: int, splitter) -> tuple[int, int]:
    """1-based first and last sentence number of text[start:end] within the document."""
    before = len(splitter(text[:start])) if text[:start].strip() else 0
    inside = max(1, len(splitter(text[start:end])))
    return before + 1, before + inside


def context_html(text: str, start: int, end: int, label: str, dashed: bool, title: str = "", pad: int = 160) -> str:
    a, b = max(0, start - pad), min(len(text), end + pad)
    while a > 0 and text[a] != " ":
        a -= 1
    while b < len(text) and text[b] != " ":
        b += 1
    pre = ("… " if a > 0 else "") + html.escape(text[a:start])
    post = html.escape(text[end:b]) + (" …" if b < len(text) else "")
    return f"<div>{pre}{mark(label, html.escape(text[start:end]), title, dashed)}{post}</div>"


def source_html(text: str, marks: list[dict]) -> str:
    """Whole source text with every evidence span highlighted. marks: start, end, label, cid, dashed, claim."""
    merged = []
    for m in sorted(marks, key=lambda m: (m["start"], m["end"])):
        if merged and m["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], m["end"])
            merged[-1]["items"].append(m)
        else:
            merged.append({"start": m["start"], "end": m["end"], "items": [m]})
    out, pos = [], 0
    for g in merged:
        out.append(html.escape(text[pos:g["start"]]))
        label = max((i["label"] for i in g["items"]), key=SRC_PRIORITY.get)
        dashed = all(i["dashed"] for i in g["items"])
        tip = "\n".join(f"C{i['cid'] + 1} {i['label']}: {i['claim']}" for i in g["items"])
        chips = "".join(chip(cid, lab) for cid, lab in sorted({i["cid"]: i["label"] for i in g["items"]}.items()))
        out.append(mark(label, html.escape(text[g["start"]:g["end"]]), tip, dashed) + chips)
        pos = g["end"]
    out.append(html.escape(text[pos:]))
    return ('<div style="max-height:320px;overflow-y:auto;padding:8px 10px;line-height:1.9;'
            'border:1px solid rgba(128,128,128,0.35);border-radius:6px">' + "".join(out) + "</div>")


# ---------------------------------------------------------------- export
def results_to_csv(results, items=None, align=None, locs=None) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["claim_id", "claim", "answer_sentence", "verdict", "decided_by", "nli_confidence",
                "retrieval_similarity", "source_document", "evidence", "reason"])
    for i, r in enumerate(results):
        sentence = items[align[i]]["text"] if items and align else ""
        doc = locs[i][0] if locs and locs[i] else ""
        w.writerow([f"C{i + 1}", r.claim, sentence, r.label, r.method,
                    f"{r.confidence:.2f}" if r.method == "nli" else "",
                    f"{getattr(r, 'retrieval_score', 0.0):.2f}", doc, r.evidence, r.reason])
    return buf.getvalue().encode("utf-8-sig")  # utf-8-sig so Excel opens it correctly