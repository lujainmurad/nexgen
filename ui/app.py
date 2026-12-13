"""RT4: the interface.
    streamlit run ui/app.py                     # talks to the API at http://localhost:8000
    NEXGEN_DIRECT=1 streamlit run ui/app.py     # calls the agent in-process (no API needed)"""
import html
import json
import os
import re
import sys

import streamlit as st

API = os.environ.get("NEXGEN_API", "http://localhost:8000")
DIRECT = os.environ.get("NEXGEN_DIRECT") == "1"

st.set_page_config(page_title="NexGen: ask a research paper", layout="wide")
st.title("Ask a research paper")
st.caption("Answers come only from the paper, with the paragraphs they rest on. "
           "When the paper does not say, the system says so.")


@st.cache_data
def load_papers(split: str = "dev") -> list[dict]:
    if DIRECT:
        data = json.load(open(f"data/raw/qasper-{split}-v0.3.json", encoding="utf-8"))
        return [{"paper_id": pid, "title": p["title"]} for pid, p in data.items()]
    import requests
    return requests.get(f"{API}/papers", params={"split": split}, timeout=30).json()


def ask(paper_id: str, question: str) -> dict:
    if DIRECT:
        sys.path.insert(0, "src")
        from agent import run_agent
        return run_agent(paper_id, question)
    import requests
    r = requests.post(f"{API}/ask", json={"paper_id": paper_id, "question": question}, timeout=300)
    r.raise_for_status()
    return r.json()


def highlight(text: str, answer: str) -> str:
    """Escape the paragraph and mark where the answer appears in it, if it does."""
    safe = html.escape(text)
    for part in {a.strip() for a in answer.split(",") if len(a.strip()) > 2}:
        safe = re.sub(re.escape(html.escape(part)), lambda m: f"<mark>{m.group(0)}</mark>", safe, flags=re.I)
    return safe


papers = load_papers()
paper = st.selectbox("Paper", papers, format_func=lambda p: f"{p['title']} ({p['paper_id']})")
question = st.text_input("Question", placeholder="Which datasets do the authors use?")

if st.button("Ask", type="primary", disabled=not question.strip()):
    with st.spinner("Reading the paper..."):
        r = ask(paper["paper_id"], question.strip())
    if r["abstained"]:
        st.warning("Not stated in this paper: no paragraph answers this question.")
    else:
        st.success(r["answer"])
        if r.get("supported") is False:
            st.info("The checker could not confirm this answer from the cited paragraphs. Read them before relying on it.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Question type", r.get("question_type") or "-")
    c2.metric("Evidence paragraphs", len(r["evidence"]))
    c3.metric("Seconds", r.get("seconds", "-"))
    if r["evidence"]:
        st.subheader("Evidence")
        for i, p in enumerate(r["evidence"], start=1):
            st.markdown(f"**[P{i}] {html.escape(p.get('section', ''))}**")
            st.markdown(highlight(p["text"], r["answer"]), unsafe_allow_html=True)
    with st.expander("How the agent got here"):
        for step in r["trace"]:
            st.text(step)
