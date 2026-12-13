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
    next_query: str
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


RESCUE_PROMPT = """You answer questions about one research paper, using ONLY the numbered paragraphs below.
If the question is yes/no, answer exactly Yes or No. Otherwise give the shortest answer, copied from the paragraphs where possible.
A first reader checked these paragraphs and says they answer the question: "{reason}"
Read them again and give that answer. Answer exactly Unanswerable only if the paragraphs truly say nothing about it.
Cite every paragraph you used, as P1, P2, ...

Question: {question}
Paragraphs:
{paragraphs}

Return JSON: {{"answer": "<answer>", "citations": ["P1"]}}"""

# v2: one call reads the evidence and either answers or asks for a better search. In v1 the judge and the
# writer were two calls that disagreed: on test, the writer refused 234 questions the judge had accepted,
# and 208 of them do have an answer (LH10). One reader means one decision.
READ_PROMPT = """You answer a question about one research paper, using ONLY the numbered paragraphs below.

First look for the sentences that answer the question. The answer may be stated directly, follow from what the
paragraphs say, or be only partly there: answer in all of these cases. For a yes/no question, answer Yes or No
whenever the paragraphs describe what the question asks about.

Give the answer in the form the question needs:
- a yes/no question: exactly Yes or No;
- a name, number, dataset, metric, method or list: the shortest phrase copied from the paragraphs, items separated by commas;
- a question that needs explaining (how, why, what does it do or show): one sentence in the paper's own words.
Cite every paragraph you used, as P1, P2, ...

Only if no paragraph is about what the question asks, set "found" to false and write a better search query
for this paper instead: spell out abbreviations and add likely synonyms.

Question: {question}
Paragraphs:
{paragraphs}

Return JSON, either {{"found": true, "answer": "<answer>", "citations": ["P1"]}}
or {{"found": false, "query": "<new search query>"}}"""


# The last round has no further search to offer. Without this prompt the reader's "not found" meant "search
# again", and after the last search the agent took it as "the paper does not say": on dev, 112 of the 138
# answerable questions v2 refused had their gold paragraph among the paragraphs the reader had been shown.
FINAL_READ_PROMPT = """You answer a question about one research paper, using ONLY the numbered paragraphs below.
They are the paragraphs of the paper most related to the question, gathered over several searches; there is no
further search. Most questions about a paper are answered somewhere in it.

Look for the sentences that answer the question. The answer may be stated directly, follow from what the
paragraphs say, or be only partly there: answer in all of these cases. For a yes/no question, answer Yes or No
whenever the paragraphs describe what the question asks about.

Give the answer in the form the question needs:
- a yes/no question: exactly Yes or No;
- a name, number, dataset, metric, method or list: the shortest phrase copied from the paragraphs, items separated by commas;
- a question that needs explaining (how, why, what does it do or show): one sentence in the paper's own words.
Cite every paragraph you used, as P1, P2, ...
Answer exactly Unanswerable only if none of the paragraphs is about what the question asks.

Question: {question}
Paragraphs:
{paragraphs}

Return JSON: {{"answer": "<answer, or Unanswerable>", "citations": ["P1"]}}"""


# Before saying "the paper does not answer this", read the whole paper once. On dev, the reader had been shown
# the gold paragraph in 112 of the 138 answerable questions v2 refused, and retrieval had missed it in 14 more:
# the full text, in order, gives the model each paragraph with its context (definitions, the setup, the tables).
PAPER_READ_PROMPT = """Below is the full text of one research paper, paragraph by paragraph, numbered P1, P2, ...
Answer the question using ONLY this paper. Most questions about a paper are answered somewhere in it: the answer
may be stated directly, follow from what the paper says, or be only partly there; answer in all of these cases.
For a yes/no question, answer Yes or No whenever the paper describes what the question asks about.

Give the answer in the form the question needs:
- a yes/no question: exactly Yes or No;
- a name, number, dataset, metric, method or list: the shortest phrase copied from the paper, items separated by commas;
- a question that needs explaining (how, why, what does it do or show): one sentence in the paper's own words.
Cite the paragraphs you used (at most 3), as P1, P2, ...
Answer exactly Unanswerable only if the paper does not contain the information the question asks for.

Question: {question}
Paper:
{paragraphs}

Return JSON: {{"answer": "<answer, or Unanswerable>", "citations": ["P1"]}}"""
MAX_PAPER_CHARS = 300_000        # about 75k tokens; longer uploads are cut at this length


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


def grounding(answer: str, cited: list[dict]) -> float:
    """The share of the answer's words that appear in the cited paragraphs (QASPER's normalisation)."""
    from qasper_evaluator import normalize_answer
    words = set(normalize_answer(answer).split())
    text = set(normalize_answer(" ".join(p["text"] for p in cited)).split())
    return len(words & text) / len(words) if words else 0.0


def declined(out: dict) -> bool:
    return out["answer"].strip().lower().rstrip(".") in ("unanswerable", "")


def parse_answer(out: dict, passages: list[dict]) -> dict:
    """An LLM reply {"answer", "citations"} -> {"answer", "cited_ids"}; any citation with a number in it counts."""
    text = str(out.get("answer", "") if isinstance(out, dict) else "").strip().strip('"').strip()
    first = text.split()[0].strip(".,!").lower() if text else ""
    if first in ("yes", "no") and len(text.split()) <= 3:
        text = first.capitalize()
    nums = {int(n) for c in (out.get("citations") or [] if isinstance(out, dict) else []) for n in re.findall(r"\d+", str(c))}
    return {"answer": text, "cited_ids": [passages[n - 1]["para_id"] for n in sorted(nums) if 1 <= n <= len(passages)]}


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
                llm_judge: bool = True, give_up: str = "abstain", rescue: bool = False):
    """Sufficiency check from the action plan: rule 1, confident(state), is the top reranker score
    against ABSTAIN_THRESHOLD; rule 2 is the LLM's confirmation. llm_judge=False skips rule 2
    (for LH5's comparison of the two rules). A retry adds the new search's best paragraphs that
    were not shown yet, so the judge and the writer see new evidence (5, then 10, then 15).
    give_up is where the agent goes when the judge still says no after max_retries rewrites:
    "abstain", or "generate" to let the writer try with all the evidence (it can still decline).
    rescue=True: when the judge accepted the evidence but the writer still declines, ask the writer once more,
    with the judge's reason (on full dev: Answer F1 45.6 -> 47.3, abstention precision 0.16 -> 0.22)."""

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
        steps = []
        if declined(out) and rescue and llm_judge and s.get("sufficient"):   # the judge said yes, the writer no
            steps = ["generate: declined", "rescue"]
            out = parse_answer(llm_json(RESCUE_PROMPT.format(reason=s.get("judge_reason", ""), question=s["question"],
                                                             paragraphs=numbered(s["evidence"]))), s["evidence"])
        if declined(out):                                  # the writer itself declined
            return {"answer": "Unanswerable", "cited_ids": [], "abstained": True,
                    "trace": s["trace"] + (steps + ["rescue: still declined"] if steps else ["generate: declined"])}
        cited = [pid for pid in out["cited_ids"] if pid in {p["para_id"] for p in s["evidence"]}]
        return {"answer": out["answer"], "cited_ids": cited or [s["evidence"][0]["para_id"]], "abstained": False,
                "trace": s["trace"] + (steps + ["rescue: answered"] if steps else ["generate"])}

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


def build_agent_v2(retrieve: Callable, rerank: Callable, classify: Callable, verify: Callable, llm_json: Callable,
                   top_n: int = 5, max_retries: int = 2, paper: Callable | None = None, **_unused):
    """v2 workflow: classify -> retrieve -> rerank -> read -> verify, or -> requery -> retrieve (up to max_retries),
    then read_paper (the whole paper, when `paper` is given) -> verify or abstain. One LLM call per round ("read")
    decides between answering and searching again, so the sufficiency check and the answer can no longer
    disagree. Same state, same outputs as v1."""

    def classify_node(s: AgentState) -> AgentState:
        c = classify(s["question"])
        return {"question_type": c["type"], "retries": 0, "trace": [f"classify: {c['type'] or 'no classifier'}"]}

    def retrieve_node(s: AgentState) -> AgentState:
        query = s.get("query") or s["question"]
        return {"query": query, "candidates": retrieve(s["paper_id"], query), "trace": s["trace"] + [f"retrieve: {query}"]}

    def rerank_node(s: AgentState) -> AgentState:
        seen = {p["para_id"] for p in s.get("evidence", [])}
        new = rerank(s["question"], [p for p in s["candidates"] if p["para_id"] not in seen], top_n)
        evidence = sorted(s.get("evidence", []) + new, key=lambda p: p["rerank_score"], reverse=True)
        top = evidence[0]["rerank_score"] if evidence else float("-inf")
        return {"evidence": evidence, "top_score": top,
                "trace": s["trace"] + [f"rerank: top score {top:.3f}, {len(evidence)} paragraphs ({len(new)} new)"]}

    def read_node(s: AgentState) -> AgentState:
        if not s["evidence"]:
            return {"sufficient": False, "trace": s["trace"] + ["read: no paragraphs"]}
        final = s["retries"] >= max_retries
        out = llm_json((FINAL_READ_PROMPT if final else READ_PROMPT).format(question=s["question"],
                                                                            paragraphs=numbered(s["evidence"])))
        if final and isinstance(out, dict):
            out = {**out, "found": not declined(parse_answer(out, s["evidence"]))}
        parsed = parse_answer(out, s["evidence"])
        if out.get("found") is not False and not declined(parsed):
            cited = parsed["cited_ids"] or [s["evidence"][0]["para_id"]]
            return {"sufficient": True, "answer": parsed["answer"], "cited_ids": cited, "abstained": False,
                    "trace": s["trace"] + [f"read: answer {parsed['answer'][:120]!r}"]}
        query = str(out.get("query") or "").strip() or s["question"]
        return {"sufficient": False, "next_query": query, "trace": s["trace"] + ["read: not found"]}

    def route(s: AgentState) -> str:
        if s["sufficient"]:
            return "verify"
        if s["retries"] < max_retries:
            return "requery"
        return "read_paper" if paper is not None else "abstain"

    def read_paper_node(s: AgentState) -> AgentState:
        paras, size = [], 0
        for p in paper(s["paper_id"]):
            size += len(p["text"])
            if size > MAX_PAPER_CHARS:
                break
            paras.append(p)
        parsed = parse_answer(llm_json(PAPER_READ_PROMPT.format(question=s["question"], paragraphs=numbered(paras))), paras)
        if declined(parsed):
            return {"sufficient": False, "trace": s["trace"] + [f"read paper: not found in {len(paras)} paragraphs"]}
        cited = parsed["cited_ids"] or [p["para_id"] for p in s["evidence"][:1]]
        have = {p["para_id"] for p in s["evidence"]}
        evidence = s["evidence"] + [p for p in paras if p["para_id"] in cited and p["para_id"] not in have]
        return {"sufficient": True, "answer": parsed["answer"], "cited_ids": cited, "evidence": evidence,
                "abstained": False, "trace": s["trace"] + [f"read paper: answer {parsed['answer'][:120]!r}"]}

    def requery_node(s: AgentState) -> AgentState:
        return {"query": s.get("next_query") or s["question"], "retries": s["retries"] + 1, "trace": s["trace"] + ["rewrite"]}

    def verify_node(s: AgentState) -> AgentState:
        cited = [p for p in s["evidence"] if p["para_id"] in s["cited_ids"]]
        v = verify(claim(s["question"], s["answer"]), cited)
        # The NLI model alone cannot tell right answers from wrong ones on dev (AUC 0.46) and rejects 69% of
        # answers, most of them copied word for word from the cited text. An answer counts as supported when
        # at least 80% of its words are in the cited paragraphs, or when the NLI model says the text entails it.
        ok = bool(v["supported"]) or grounding(s["answer"], cited) >= 0.8
        return {"supported": ok, "support_score": float(v["score"]),
                "trace": s["trace"] + [f"verify: supported={ok}"]}

    def abstain_node(s: AgentState) -> AgentState:
        return {"answer": "Unanswerable", "cited_ids": [], "abstained": True, "trace": s["trace"] + ["abstain"]}

    g = StateGraph(AgentState)
    for name, fn in [("classify", classify_node), ("retrieve", retrieve_node), ("rerank", rerank_node),
                     ("read", read_node), ("requery", requery_node), ("read_paper", read_paper_node),
                     ("verify", verify_node), ("abstain", abstain_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_edge("classify", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "read")
    g.add_conditional_edges("read", route, {"verify": "verify", "requery": "requery", "read_paper": "read_paper",
                                            "abstain": "abstain"})
    g.add_conditional_edges("read_paper", lambda s: "verify" if s["sufficient"] else "abstain",
                            {"verify": "verify", "abstain": "abstain"})
    g.add_edge("requery", "retrieve")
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
        if getattr(config, "AGENT_VERSION", 1) == 2:
            paper = (importlib.import_module("retrieval").paper_paragraphs
                     if getattr(config, "READ_PAPER", False) and "retrieve" not in config.USE_STUBS else None)
            _AGENT = build_agent_v2(**m, llm_json=llm.json, top_n=config.TOP_N, max_retries=config.MAX_RETRIES,
                                    paper=paper)
        else:
            _AGENT = build_agent(**m, llm_json=llm.json, confident=lambda s: s["top_score"] >= threshold,
                                 top_n=config.TOP_N, max_retries=config.MAX_RETRIES, llm_judge=config.LLM_JUDGE,
                                 give_up=config.GIVE_UP, rescue=getattr(config, "RESCUE", False))
    return _AGENT


def run_agent(paper_id: str, question: str) -> dict:
    """The one function the API, the interface and the test run call (same keys as the stub, plus extras)."""
    s = get_agent().invoke({"paper_id": paper_id, "question": question})
    cited = [p for p in s.get("evidence", []) if p["para_id"] in s.get("cited_ids", [])]
    return {"answer": s["answer"], "evidence": cited, "abstained": s["abstained"],
            "question_type": s.get("question_type") or "", "trace": s["trace"],
            "supported": s.get("supported"), "top_score": s.get("top_score"), "retries": s.get("retries", 0)}
