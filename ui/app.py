import csv
import html
import json
import os
import re
from pathlib import Path

import requests
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

API = os.getenv(
    "NEXGEN_API",
    "http://127.0.0.1:8000"
).rstrip("/")

HEADERS = {"X-App-Password": os.getenv("APP_PASSWORD", "")}   # only checked when the API sets one


st.set_page_config(
    page_title="NexGen | Paper reader",
    layout="centered"
)


st.markdown("""
<style>
.block-container {
    max-width: 920px;
    padding-top: 4rem;
}

.eyebrow {
    color: #13766b;
    letter-spacing: .14em;
    font-size: 13px;
    font-weight: 700;
}

.answer {
    font: 23px/1.45 Georgia, serif;
    padding: 18px 22px;
    background: #e7f5f1;
    color: #123b37;
    border-left: 4px solid #178475;
    border-radius: 4px;
}

.passage {
    font: 18px/1.65 Georgia, serif;
    margin-bottom: 18px;
}

mark {
    background: #ffe39b;
    color: #32260b;
    border-radius: 3px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def examples():
    def read(name):
        path = ROOT / "results" / name

        with path.open(encoding="utf-8") as f:
            return {
                row["question_id"]: row
                for row in map(json.loads, f)
            }

    questions = read("ga1_dev_mini_evidence.jsonl")
    predictions = read("ga1_dev_mini.jsonl")

    score_file = ROOT / "results" / "ga2_dev_scores.csv"

    with score_file.open(encoding="utf-8") as f:
        scores = {
            row["question_id"]: float(row["cited_score"])
            for row in csv.DictReader(f)
        }

    rows = []

    for key, prediction in predictions.items():
        question = questions[key]

        ids = {
            p["text"]: p["para_id"]
            for p in question["passages"]
        }

        evidence = [
            {
                "text": text,
                "para_id": ids.get(text)
            }
            for text in prediction["predicted_evidence"]
        ]

        rows.append({
            "question": question["question"],
            "answer": prediction["predicted_answer"],
            "evidence": evidence,
            "score": scores.get(key),
            "question_id": key
        })

    return rows


def highlight(text, answer):
    words = set(
        re.findall(
            r"\b\w{4,}\b|\b\d+\b",
            answer.casefold()
        )
    )

    words -= set(
        "with from they that this were have been "
        "their into also used using".split()
    )

    parts = re.split(r"(\b\w+\b)", text)

    return "".join(
        f"<mark>{html.escape(part)}</mark>"
        if part.casefold() in words
        else html.escape(part)
        for part in parts
    )


def request(path, payload=None):
    try:
        if payload is None:
            response = requests.get(
                API + path,
                timeout=10,
                headers=HEADERS
            )
        else:
            response = requests.post(
                API + path,
                json=payload,
                timeout=120,
                headers=HEADERS
            )

        response.raise_for_status()
        return response.json()

    except (requests.RequestException, ValueError) as exc:
        status = getattr(
            getattr(exc, "response", None),
            "status_code",
            None
        )

        if status == 503:
            st.error("The agent is unavailable.")
        else:
            st.error(
                "Cannot load the API result. "
                "Check the server and paper data."
            )

        st.stop()


st.markdown(
    '<div class="eyebrow">NEXGEN &nbsp; / &nbsp; QASPER</div>',
    unsafe_allow_html=True
)

st.title("Paper reader")

mode = st.radio(
    "Source",
    ["Saved answers", "Ask a paper"],
    horizontal=True,
    label_visibility="collapsed"
)


if mode == "Saved answers":
    rows = examples()

    st.caption(
        f"{len(rows)} development questions · "
        "Saved predictions with oracle evidence"
    )

    idx = st.selectbox(
        "Question",
        range(len(rows)),
        format_func=lambda i: (
            f"{i + 1}. {rows[i]['question']}"
        )
    )

    result = rows[idx]

else:
    papers = request("/papers")

    if not papers:
        st.info("No development papers found.")
        st.stop()

    with st.form("ask"):
        paper = st.selectbox(
            "Paper",
            papers,
            format_func=lambda p: p["title"]
        )

        question = st.text_area(
            "Question",
            max_chars=500
        ).strip()

        submitted = st.form_submit_button(
            "Ask",
            type="primary"
        )

        if not submitted:
            st.stop()

    if len(question) < 3:
        st.warning("Enter a question of at least three characters.")
        st.stop()

    with st.spinner("Reading the paper…"):
        result = request(
            "/ask",
            {
                "paper_id": paper["paper_id"],
                "question": question
            }
        )


answer = result["answer"]

st.subheader("Answer")

if (
    result.get("abstained")
    or answer.casefold().strip(". ") == "unanswerable"
):
    st.info(
        "Unanswerable · The system abstained on this question."
    )
else:
    st.markdown(
        f'<div class="answer">{html.escape(answer)}</div>',
        unsafe_allow_html=True
    )


if mode == "Saved answers":
    score = result.get("score")
else:
    score = (result.get("verification") or {}).get("score")


if score is not None:
    st.caption(
        f"NLI entailment: {score:.4f} · "
        "Highest score across cited paragraphs"
    )


evidence = result.get("evidence", [])

st.subheader(f"Cited paragraphs ({len(evidence)})")

if not evidence:
    st.caption("No paragraphs cited.")
else:
    st.caption(
        "Yellow marks words shared with the answer. "
        "A match alone does not establish support."
    )


for i, passage in enumerate(evidence, 1):
    if isinstance(passage, dict):
        p = passage
    else:
        p = {"text": passage}

    label = " · ".join(
        str(x)
        for x in (
            f"[{i}]",
            p.get("section"),
            p.get("para_id")
        )
        if x
    )

    st.text(label)

    st.markdown(
        f'<div class="passage">{highlight(p["text"], answer)}</div>',
        unsafe_allow_html=True
    )


if result.get("trace"):
    with st.expander("Agent trace"):
        st.json(result["trace"])
