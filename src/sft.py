"""LH6/LH7: QLoRA fine-tuning of an open LLM to write cited answers, and the same model at
inference behind the .json(prompt) interface generate.answer() expects."""
from __future__ import annotations

import json
import random
import re

import pandas as pd

from eval_retrieval import gold_sets
from generate import PROMPT, RULES, numbered

MAX_WORDS = 220          # long paragraphs are cut, in training and at inference alike


def short(p: dict) -> dict:
    words = p["text"].split()
    return {**p, "text": " ".join(words[:MAX_WORDS]) + (" ..." if len(words) > MAX_WORDS else "")}


def build_sft(paras: pd.DataFrame, qs: pd.DataFrame, rank, n: int = 2000, top_n: int = 5, seed: int = 42) -> list[dict]:
    """One example per TRAIN question: the gold paragraphs mixed among retrieved ones, and the
    target answer as JSON with the gold paragraphs cited. Unanswerable questions get retrieved
    paragraphs only and the target Unanswerable, so the model learns to decline."""
    rng = random.Random(seed)
    text_of, section_of = dict(zip(paras.para_id, paras.text)), dict(zip(paras.para_id, paras.section))
    gold, _ = gold_sets(qs, paras)
    lookup = {(r.paper_id, r.text): r.para_id for r in paras.itertuples()}
    out = []
    for q in qs.sample(frac=1, random_state=seed).itertuples():
        refs = [r for r in q.references if r["type"] != "none"]
        if q.unanswerable:
            target, gold_ids = {"answer": "Unanswerable", "citations": []}, []
        elif refs and q.question_id in gold:
            ref = refs[0]
            gold_ids = [lookup[(q.paper_id, e)] for e in ref["evidence"] if (q.paper_id, e) in lookup][:3]
            if not gold_ids:
                continue
            target = {"answer": ref["answer"], "citations": []}
        else:
            continue
        others = [pid for pid, _ in rank(q.paper_id, q.question) if pid not in gold_ids][:top_n - len(gold_ids)]
        ids = gold_ids + others
        rng.shuffle(ids)
        passages = [short({"para_id": i, "text": text_of[i], "section": section_of[i]}) for i in ids]
        target["citations"] = [f"P{ids.index(g) + 1}" for g in gold_ids]
        # the general rule, as at inference (no question type is given there); a type-specific rule here would mark
        # every answerable example, and the model would learn to decline whenever it sees the general rule
        prompt = PROMPT.format(rule=RULES[None], question=q.question, paragraphs=numbered(passages))
        out.append({"prompt": [{"role": "user", "content": prompt}],
                    "completion": [{"role": "assistant", "content": json.dumps(target)}],
                    "question_id": q.question_id})
        if len(out) >= n:
            break
    return out


class HFJson:
    """A local Hugging Face model with the same .json(prompt) method as llm.LLM."""

    def __init__(self, model, tokenizer, max_new_tokens: int = 128):
        self.model, self.tok, self.max_new_tokens = model, tokenizer, max_new_tokens

    def json(self, prompt: str) -> dict:
        import torch
        inputs = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        text = self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\{.*\}", text, re.S)
        try:
            return json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            return {}
