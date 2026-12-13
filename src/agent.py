"""LangGraph workflow (LH4):
classify -> retrieve -> rerank -> judge -> generate -> verify
                          ^            |
                          +- rewrite <-+ (up to MAX_RETRIES), then abstain

Every model call is passed in, so each piece can be the real module or its stub."""
from __future__ import annotations

import importlib
import re
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph


class AgentState(TypedDict, total=False):
    paper_id: str
    question: str
    query: str
    retries: int
    question_type: str | None
    candidates: list[dict]
    evidence: list[dict]
    top_score: float
    sufficient: bool
    judge_reason: str
    answer: str
    cited_ids: list[str]
    abstained: bool
    supported: bool
    support_score: float
    trace: list[str]


JUDGE_PROMPT = """You check whether paragraphs from a research paper are enough to answer a question about it.
Say true if a careful reader could answer from them: the answer is stated, follows from what they say, or is
partly there. For a yes/no question, say true if they describe what the question asks about, even if the answer is No.
Say false only if the paragraphs are about other things.
Question: {question}
Paragraphs:
{paragraphs}
Return JSON: {{"sufficient": true or false, "reason": "<one sentence>"}}"""

REWRITE_PROMPT = """The search for this question found no useful paragraphs in the paper.
Rewrite it as a search query: spell out abbreviations and add likely synonyms.
Question: {question}
Previous query: {query}
Return JSON: {{"query": "<new query>"}}"""


ANSWER_PROMPT = """Answer the question using only the numbered paragraphs from the paper.
If they do not contain the answer, answer exactly: Unanswerable.
For a yes/no question answer exactly Yes or No. Otherwise give the shortest answer, copied from the paper where possible.
Question: {question}
Paragraphs:
{paragraphs}
Return JSON: {{"answer": "...", "citations": ["P1"]}}"""


def numbered(evidence: list[dict]) -> str:
    return "\n".join(f"[P{i}] ({p.get('section', '')}) {p['text']}" for i, p in enumerate(evidence, start=1))


def claim(question: str, answer: str) -> str:
    """The statement the verifier checks (same rule as verify.claim)."""
    return answer if len(answer.split()) >= 6 else f"{question.strip().rstrip('?')}? {answer.strip()}."


def simple_answer(llm_json: Callable) -> Callable:
    """The plain prompt from B8, used until Ghalib's generate.answer() lands (GA1)."""
    def answer(question: str, passages: list[dict], answer_type: str | None = None) -> dict:
        out = llm_json(ANSWER_PROMPT.format(question=question, paragraphs=numbered(passages)))
        nums = {int(n) for c in out.get("citations", []) for n in re.findall(r"\d+", str(c))}
        return {"answer": str(out.get("answer", "")).strip(),
                "cited_ids": [passages[n - 1]["para_id"] for n in sorted(nums) if 1 <= n <= len(passages)]}
    return answer


def build_agent(retrieve: Callable, rerank: Callable, classify: Callable, answer: Callable, verify: Callable,
                llm_json: Callable, confident: Callable, top_n: int = 5, max_retries: int = 2,
                llm_judge: bool = True, give_up: str = "abstain"):
    """Sufficiency check from the action plan: rule 1, confident(state), is the top reranker score
    against ABSTAIN_THRESHOLD; rule 2 is the LLM's confirmation. llm_judge=False skips rule 2
    (for LH5's comparison of the two rules). A retry adds the new search's best paragraphs that
    were not shown yet, so the judge and the writer see new evidence (5, then 10, then 15).
    give_up is where the agent goes when the judge still says no after max_retries rewrites:
    "abstain", or "generate" to let the writer try with all the evidence (it can still decline)."""

    def classify_node(s: AgentState) -> AgentState:
        c = classify(s["question"])           # type None when the optional classifier isn't built
        return {"question_type": c["type"], "retries": 0, "trace": [f"classify: {c['type'] or 'no classifier'}"]}

    def retrieve_node(s: AgentState) -> AgentState:
        query = s.get("query") or s["question"]
        return {"query": query, "candidates": retrieve(s["paper_id"], query),
                "trace": s["trace"] + [f"retrieve: {query}"]}

    def rerank_node(s: AgentState) -> AgentState:
        seen = {p["para_id"] for p in s.get("evidence", [])}     # empty on the first search
        new = rerank(s["question"], [p for p in s["candidates"] if p["para_id"] not in seen], top_n)
        evidence = sorted(s.get("evidence", []) + new, key=lambda p: p["rerank_score"], reverse=True)
        top = evidence[0]["rerank_score"] if evidence else float("-inf")
        return {"evidence": evidence, "top_score": top,
                "trace": s["trace"] + [f"rerank: top score {top:.3f}, {len(evidence)} paragraphs ({len(new)} new)"]}

    def judge_node(s: AgentState) -> AgentState:
        if not s["evidence"] or not confident(s):          # rule 1: the reranker must be confident
            return {"sufficient": False, "judge_reason": "reranker not confident",
                    "trace": s["trace"] + ["judge: rule 1 failed"]}
        if not llm_judge:
            return {"sufficient": True, "judge_reason": "rule 2 off", "trace": s["trace"] + ["judge: rule 1 only"]}
        verdict = llm_json(JUDGE_PROMPT.format(question=s["question"], paragraphs=numbered(s["evidence"])))
        ok, reason = bool(verdict.get("sufficient")), str(verdict.get("reason", ""))   # rule 2: the LLM must confirm
        return {"sufficient": ok, "judge_reason": reason, "trace": s["trace"] + [f"judge: LLM says {ok}: {reason}"]}

    def route(s: AgentState) -> str:
        if s["sufficient"]:
            return "generate"
        return "rewrite" if s["retries"] < max_retries else give_up

    def rewrite_node(s: AgentState) -> AgentState:
        out = llm_json(REWRITE_PROMPT.format(question=s["question"], query=s["query"]))
        return {"query": str(out.get("query") or s["question"]), "retries": s["retries"] + 1,
                "trace": s["trace"] + ["rewrite"]}

    def generate_node(s: AgentState) -> AgentState:
        out = answer(s["question"], s["evidence"], s.get("question_type"))
        if out["answer"].strip().lower().rstrip(".") == "unanswerable":   # the writer itself declined
            return {"answer": "Unanswerable", "cited_ids": [], "abstained": True,
                    "trace": s["trace"] + ["generate: declined"]}
        cited = [pid for pid in out["cited_ids"] if pid in {p["para_id"] for p in s["evidence"]}]
        return {"answer": out["answer"], "cited_ids": cited or [s["evidence"][0]["para_id"]], "abstained": False,
                "trace": s["trace"] + ["generate"]}

    def verify_node(s: AgentState) -> AgentState:
        cited = [p for p in s["evidence"] if p["para_id"] in s["cited_ids"]]
        v = verify(claim(s["question"], s["answer"]), cited)
        return {"supported": bool(v["supported"]), "support_score": float(v["score"]),
                "trace": s["trace"] + [f"verify: supported={v['supported']}"]}

    def abstain_node(s: AgentState) -> AgentState:
        return {"answer": "Unanswerable", "cited_ids": [], "abstained": True, "trace": s["trace"] + ["abstain"]}

    g = StateGraph(AgentState)
    for name, fn in [("classify", classify_node), ("retrieve", retrieve_node), ("rerank", rerank_node),
                     ("judge", judge_node), ("rewrite", rewrite_node), ("generate", generate_node),
                     ("verify", verify_node), ("abstain", abstain_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_edge("classify", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "judge")
    g.add_conditional_edges("judge", route, {"generate": "generate", "rewrite": "rewrite", "abstain": "abstain"})
    g.add_edge("rewrite", "retrieve")
    g.add_conditional_edges("generate", lambda s: "end" if s["abstained"] else "verify",
                            {"end": END, "verify": "verify"})
    g.add_edge("verify", END)
    g.add_edge("abstain", END)
    return g.compile()


# ---------------------------------------------------------------- wiring used by the API, UI and test run
MODULES = {"retrieve": "retrieval", "rerank": "rerank", "classify": "classify", "answer": "generate",
           "verify": "verify"}
_AGENT = None


def load_modules(use_stubs=()) -> dict:
    """Real modules, except the names listed in use_stubs (config.USE_STUBS), which come from stubs.py."""
    import stubs
    return {fn: getattr(stubs, fn) if fn in use_stubs else getattr(importlib.import_module(mod), fn)
            for fn, mod in MODULES.items()}


def get_agent():
    global _AGENT
    if _AGENT is None:
        import config
        from llm import LLM
        llm = LLM(config.LLM_PROVIDER, config.LLM_MODEL)
        m = load_modules(config.USE_STUBS)
        if "answer" in config.USE_STUBS:          # until GA1 lands, answer with the plain prompt
            m["answer"] = simple_answer(llm.json)
        if "classify" in config.USE_STUBS:        # no classifier (optional extension): general answer prompt
            m["classify"] = lambda question: {"type": None, "probs": {}}
        threshold = config.ABSTAIN_THRESHOLD if config.ABSTAIN_THRESHOLD is not None else float("-inf")
        _AGENT = build_agent(**m, llm_json=llm.json, confident=lambda s: s["top_score"] >= threshold,
                             top_n=config.TOP_N, max_retries=config.MAX_RETRIES, llm_judge=config.LLM_JUDGE,
                             give_up=config.GIVE_UP)
    return _AGENT


def run_agent(paper_id: str, question: str) -> dict:
    """The one function the API, the interface and the test run call (same keys as the stub, plus extras)."""
    s = get_agent().invoke({"paper_id": paper_id, "question": question})
    cited = [p for p in s.get("evidence", []) if p["para_id"] in s.get("cited_ids", [])]
    return {"answer": s["answer"], "evidence": cited, "abstained": s["abstained"],
            "question_type": s.get("question_type") or "", "trace": s["trace"],
            "supported": s.get("supported"), "top_score": s.get("top_score"), "retries": s.get("retries", 0)}
