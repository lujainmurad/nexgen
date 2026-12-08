"""GA1: write the answer from the reranked paragraphs, one prompt per answer type, with citations.
answer() keeps the stub's inputs and outputs."""
from __future__ import annotations

from typing import TYPE_CHECKING

import config

if TYPE_CHECKING:
    from llm import LLM

RULES = {
    "extractive": "Copy the shortest phrase or phrases from the paragraphs that answer the question. "
                  "If there are several, separate them with commas. Do not add words of your own.",
    "abstractive": "Answer in one short sentence, in your own words, using only the paragraphs.",
    "boolean": "Answer exactly Yes or No.",
    None: "If the question is yes/no, answer exactly Yes or No. Otherwise give the shortest answer, "
          "copied from the paragraphs where possible.",
}
# A "none" prediction from the classifier only means "may be unanswerable": use the general rule.
PROMPT = """You answer questions about one research paper, using ONLY the numbered paragraphs below.
{rule}
If the paragraphs do not contain the answer, answer exactly: Unanswerable.
Cite every paragraph you used, as P1, P2, ...
If you answer Unanswerable, return an empty citations list.

Question: {question}
Paragraphs:
{paragraphs}

Return JSON: {{"answer": "<answer>", "citations": ["P1"]}}"""

_LLM = None


def llm() -> LLM:
    from llm import LLM

    global _LLM
    if _LLM is None:
        _LLM = LLM(config.LLM_PROVIDER, config.LLM_MODEL, max_tokens=200)
    return _LLM


def numbered(passages: list[dict]) -> str:
    return "\n".join(f"[P{i}] ({p.get('section', '')}) {p['text']}" for i, p in enumerate(passages, start=1))


def clean(text: str, answer_type: str | None) -> str:
    text = str(text).strip().strip('"').strip()
    first = text.split()[0].strip(".,!").lower() if text else ""
    if answer_type == "boolean" or (answer_type is None and first in ("yes", "no") and len(text.split()) <= 3):
        return "Yes" if first == "yes" else "No" if first == "no" else text
    return text


def answer(question: str, passages: list[dict], answer_type: str | None = None, client=None) -> dict:
    """client: any object with .json(prompt) -> dict (the LLM class); default is config's model."""
    abstain = {"answer": "Unanswerable", "cited_ids": []}
    if not passages:
        return abstain
    rule = RULES.get(answer_type, RULES[None])
    out = (client or llm()).json(PROMPT.format(rule=rule, question=question, paragraphs=numbered(passages)))
    if not isinstance(out, dict) or not isinstance(out.get("answer"), str):
        return abstain
    answer_text = clean(out["answer"], answer_type)
    if not answer_text or answer_text.lower().rstrip(".") == "unanswerable":
        return abstain
    citations = out.get("citations")
    if not isinstance(citations, list):
        return abstain
    labels = {c.strip().upper() for c in citations if isinstance(c, str)}
    nums = [i for i in range(1, len(passages) + 1) if f"P{i}" in labels]
    cited = [passages[n - 1]["para_id"] for n in nums]
    return {"answer": answer_text, "cited_ids": cited} if cited else abstain
