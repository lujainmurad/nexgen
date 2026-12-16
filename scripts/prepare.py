"""Everything the server needs before it starts, in one run (the Docker build calls this):
the QASPER dev and test papers, the saved dense index, the fine-tuned reranker if a link to it is given
(NEXGEN_RERANKER_URL, a zip of checkpoints/reranker-final), and the model files, so the first question is fast.

    python scripts/prepare.py"""
import io, os, sys, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: F401  (before faiss)

url = os.environ.get("NEXGEN_RERANKER_URL", "")
if url and not Path("checkpoints/reranker-final").is_dir():
    print("fine-tuned reranker:", url)
    with urllib.request.urlopen(url) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall("checkpoints")

import data
if not Path("data/processed/paragraphs_test.parquet").exists():
    try:
        data.download()                                  # the official AllenAI files
    except Exception as e:
        print("official download failed, using the Hugging Face copy:", e)
        data.download_from_hf()
    out = Path("data/processed"); out.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "test"):
        paras, qs = data.build_tables(data.load_split(split), split)
        paras.to_parquet(out / f"paragraphs_{split}.parquet", index=False)
        qs.to_json(out / f"questions_{split}.jsonl", orient="records", lines=True)
    for tgz in Path("data/raw").glob("*.tgz"):            # keep the image small
        tgz.unlink()
    (Path("data/raw") / data.FILES["train"]).unlink(missing_ok=True)

import config, retrieval, rerank, verify
print("reranker:", config.RERANKER)
retrieval.hybrid()                                       # builds and saves the dense index
rerank.load()
verify._load_model()
print("ready")
