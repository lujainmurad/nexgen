from __future__ import annotations
import json
import pandas as pd

def gold_sets(questions, paragraphs, text_only=False):
    """Per question, one set of gold para_ids per annotator who gave evidence."""
    uniq = paragraphs.drop_duplicates(["paper_id", "text"])
    lookup = {(r.paper_id, r.text): r.para_id for r in uniq.itertuples()}
    by_paper = {}
    for r in uniq.itertuples():
        by_paper.setdefault(r.paper_id, []).append((r.para_id, r.text))

    def find(pid, e):
        hit = lookup.get((pid, e))
        if hit is not None:
            return hit
        if len(e) >= 40:   # gold string is a fragment of exactly one paragraph
            hits = [p for p, t in by_paper.get(pid, []) if e in t]
            if len(hits) == 1:
                return hits[0]
        return None

    out, n_ev, n_hit = {}, 0, 0
    for q in questions.itertuples():
        sets = []
        for ref in q.references:
            if ref["type"] == "none":
                continue
            ids = set()
            for e in ref["evidence"]:
                if text_only and "FLOAT SELECTED" in e:
                    continue
                n_ev += 1
                pid = find(q.paper_id, e)
                if pid is not None:
                    ids.add(pid); n_hit += 1
            if ids:
                sets.append(ids)
        if sets:
            out[q.question_id] = sets
    return out, {"evidence_strings": n_ev, "matched": n_hit, "match_rate": n_hit / max(n_ev, 1)}

def retrieval_metrics(rankings, gold, ks=(1, 3, 5, 10, 20)):
    """Recall@k: share of one annotator's evidence in the top k (best annotator counts).
    Hit@k: at least one gold paragraph in the top k. MRR: 1 / rank of the first gold paragraph."""
    rows = []
    for qid, sets in gold.items():
        ranked = rankings.get(qid, [])
        row = {}
        for k in ks:
            top = set(ranked[:k])
            row[f"R@{k}"] = max(len(top & s) / len(s) for s in sets)
            row[f"Hit@{k}"] = float(any(top & s for s in sets))
        union = set().union(*sets)
        first = next((i for i, p in enumerate(ranked, start=1) if p in union), None)
        row["MRR"] = 1.0 / first if first else 0.0
        rows.append(row)
    summary = pd.DataFrame(rows).mean().round(4).to_dict()
    summary["n_questions"] = len(rows)
    return summary

def write_predictions(path, rankings, paragraphs, questions, top_n=1, answer=""):
    """Retrieval-only predictions for the official evaluator (read only its Evidence F1)."""
    text_of = dict(zip(paragraphs["para_id"], paragraphs["text"]))
    with open(path, "w", encoding="utf-8") as f:
        for qid in questions["question_id"]:
            ev = [text_of[p] for p in rankings.get(qid, [])[:top_n]]
            f.write(json.dumps({"question_id": qid, "predicted_answer": answer, "predicted_evidence": ev}) + "\n")

def write_gold_subset(gold_json, question_ids, out_path):
    """Gold file with only some questions: the evaluator scores missing predictions as 0."""
    keep, data = set(question_ids), json.load(open(gold_json, encoding="utf-8"))
    subset = {pid: {**p, "qas": [qa for qa in p["qas"] if qa["question_id"] in keep]} for pid, p in data.items()}
    json.dump({pid: p for pid, p in subset.items() if p["qas"]}, open(out_path, "w", encoding="utf-8"))
