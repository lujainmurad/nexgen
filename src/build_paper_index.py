"""Build the AA3 title-and-abstract index for MCP search_papers."""

from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss

import config
from mcp_server import DATA, papers


def main():
    records = sorted(papers().items())
    if not records:
        raise ValueError("No dev or test papers found in data/raw.")

    metadata = pd.DataFrame(
        [(paper_id, paper["title"]) for paper_id, paper in records],
        columns=["paper_id", "title"],
    )
    texts = [
        f"{config.PASSAGE_PREFIX}{paper['title']}. {paper.get('abstract') or ''}"
        for _, paper in records
    ]
    model = SentenceTransformer(config.DENSE_MODEL)
    embeddings = model.encode(
        texts, batch_size=64, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=True,
    )
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    output = DATA / "processed"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        directory = Path(temporary)
        index_file = directory / "paper_index.faiss"
        metadata_file = directory / "paper_index_ids.parquet"
        faiss.write_index(index, str(index_file))
        metadata.to_parquet(metadata_file, index=False)
        index_file.replace(output / index_file.name)
        metadata_file.replace(output / metadata_file.name)
    print(f"Indexed {index.ntotal} papers with {index.d}-dimensional embeddings in {output}.")


if __name__ == "__main__":
    main()
