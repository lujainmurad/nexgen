from __future__ import annotations
import json, pathlib, tarfile, urllib.request
from collections import Counter
import pandas as pd

URLS = {
    "train_dev": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
    "test": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz",
}
FILES = {"train": "qasper-train-v0.3.json", "dev": "qasper-dev-v0.3.json", "test": "qasper-test-v0.3.json"}
EVALUATOR_URL = "https://raw.githubusercontent.com/allenai/qasper-led-baseline/main/scripts/evaluator.py"

def download(raw_dir="data/raw"):
    """Official QASPER files from AllenAI plus the official evaluator script."""
    raw = pathlib.Path(raw_dir); raw.mkdir(parents=True, exist_ok=True)
    for url in URLS.values():
        tgz = raw / url.rsplit("/", 1)[-1]
        if not tgz.exists():
            urllib.request.urlretrieve(url, tgz)
        with tarfile.open(tgz) as t:
            try:
                t.extractall(raw, filter="data")
            except TypeError:  # Python older than 3.12
                t.extractall(raw)
    if not (raw / "qasper_evaluator.py").exists():
        urllib.request.urlretrieve(EVALUATOR_URL, raw / "qasper_evaluator.py")
    return raw

def download_from_hf(raw_dir="data/raw"):
    """Fallback: Hugging Face's parquet copy, rebuilt into the official JSON files."""
    from datasets import load_dataset
    raw = pathlib.Path(raw_dir); raw.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("allenai/qasper", revision="refs/convert/parquet")
    for hf_split, ours in (("train", "train"), ("validation", "dev"), ("test", "test")):
        with open(raw / FILES[ours], "w", encoding="utf-8") as f:
            json.dump(dict(hf_example_to_paper(ex) for ex in ds[hf_split]), f)
    if not (raw / "qasper_evaluator.py").exists():
        urllib.request.urlretrieve(EVALUATOR_URL, raw / "qasper_evaluator.py")
    return raw

def hf_example_to_paper(ex):
    """Hugging Face stores lists of records as records of lists; turn them back."""
    ft, q = ex["full_text"], ex["qas"]
    ff = ex.get("figures_and_tables") or {"caption": [], "file": []}
    full_text = [{"section_name": s, "paragraphs": list(p)} for s, p in zip(ft["section_name"], ft["paragraphs"])]
    qas = []
    for i in range(len(q["question"])):
        a = q["answers"][i]
        answers = [{"answer": x, "annotation_id": aid, "worker_id": wid}
                   for x, aid, wid in zip(a["answer"], a["annotation_id"], a["worker_id"])]
        qas.append({"question": q["question"][i], "question_id": q["question_id"][i], "answers": answers})
    figs = [{"caption": c, "file": f} for c, f in zip(ff["caption"], ff["file"])]
    return ex["id"], {"title": ex["title"], "abstract": ex["abstract"], "full_text": full_text,
                      "qas": qas, "figures_and_tables": figs}

def load_split(split, raw_dir="data/raw"):
    with open(pathlib.Path(raw_dir) / FILES[split], encoding="utf-8") as f:
        return json.load(f)

def reference_from_annotation(answer):
    """Same rules as the official evaluator."""
    if answer["unanswerable"]:
        return {"answer": "Unanswerable", "type": "none", "evidence": []}
    if answer["extractive_spans"]:
        text, kind = ", ".join(answer["extractive_spans"]), "extractive"
    elif answer["free_form_answer"]:
        text, kind = answer["free_form_answer"], "abstractive"
    elif answer["yes_no"]:
        text, kind = "Yes", "boolean"
    elif answer["yes_no"] is not None:
        text, kind = "No", "boolean"
    else:
        raise ValueError("annotation without an answer")
    return {"answer": text, "type": kind, "evidence": list(answer["evidence"])}

def build_tables(papers, split):
    para_rows, q_rows = [], []
    for pid, paper in papers.items():
        idx = 0
        for sec in paper["full_text"]:
            for text in sec["paragraphs"]:
                if text and text.strip():
                    para_rows.append(dict(split=split, paper_id=pid, para_id=f"{pid}::{idx}", idx=idx,
                                          section=sec["section_name"] or "", text=text, is_float=False))
                    idx += 1
        for j, fig in enumerate(paper.get("figures_and_tables", [])):
            caption = (fig.get("caption") or "").strip()
            if caption:
                para_rows.append(dict(split=split, paper_id=pid, para_id=f"{pid}::F{j}", idx=idx + j,
                                      section="FLOAT", text="FLOAT SELECTED: " + caption, is_float=True))
        for qa in paper["qas"]:
            refs = [reference_from_annotation(a["answer"]) for a in qa["answers"]]
            types = Counter(r["type"] for r in refs)
            q_rows.append(dict(split=split, paper_id=pid, question_id=qa["question_id"], question=qa["question"],
                               answer_type=types.most_common(1)[0][0], unanswerable=types["none"] > len(refs) / 2,
                               n_annotations=len(refs), references=refs))
    return pd.DataFrame(para_rows), pd.DataFrame(q_rows)

def make_dev_mini(questions_dev, n=300, seed=42):
    """Fixed sample of dev questions, stratified by majority answer type."""
    parts = []
    for kind, share in questions_dev["answer_type"].value_counts(normalize=True).items():
        pool = questions_dev[questions_dev["answer_type"] == kind]
        parts.append(pool.sample(n=min(len(pool), max(1, round(share * n))), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)

def save_all(raw_dir="data/raw", out_dir="data/processed"):
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        paras, qs = build_tables(load_split(split, raw_dir), split)
        paras.to_parquet(out / f"paragraphs_{split}.parquet", index=False)
        qs.to_json(out / f"questions_{split}.jsonl", orient="records", lines=True)
        if split == "dev":
            make_dev_mini(qs).to_json(out / "questions_dev_mini.jsonl", orient="records", lines=True)

def load_tables(split, out_dir="data/processed"):
    out = pathlib.Path(out_dir)
    paras = pd.read_parquet(out / f"paragraphs_{split}.parquet")
    qs = pd.read_json(out / f"questions_{split}.jsonl", lines=True, dtype=False, convert_dates=False)
    return paras, qs
