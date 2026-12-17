"""AA2 (optional extension): fine-tune the bi-encoder on the LH3 pairs with MultipleNegativesRankingLoss
(the other questions' positives in a batch are extra negatives, plus one BM25 hard negative per row), then
compare dense and hybrid retrieval on the full dev set before and after.

    python src/finetune_dense.py         # all-MiniLM-L6-v2 on a T4: a few minutes

Writes results/aa2_dense_finetuning.csv and checkpoints/bi-encoder-final. Kept only if it beats the base model."""
from __future__ import annotations

import time

import pandas as pd

import config
from embed_compare import dense_and_hybrid, setup
from retrieval import DenseRetriever


def main(epochs: int = 1, batch_size: int = 32) -> pd.DataFrame:
    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    from sentence_transformers.training_args import BatchSamplers

    paras, qs, gold, bm_runs = setup("dev")

    def row(model, name, **extra):
        dense = DenseRetriever(paras, model=model, query_prefix=config.QUERY_PREFIX, passage_prefix=config.PASSAGE_PREFIX)
        return {"model": name, **dense_and_hybrid(dense, qs, gold, bm_runs), **extra}

    rows = [row(SentenceTransformer(config.DENSE_MODEL), f"{config.DENSE_MODEL.split('/')[-1]} (base)")]
    pairs = pd.read_parquet("data/processed/train_pairs.parquet")
    train = Dataset.from_pandas(pairs[["query", "positive", "negative"]].rename(columns={"query": "anchor"}),
                                preserve_index=False)
    model = SentenceTransformer(config.DENSE_MODEL)
    args = SentenceTransformerTrainingArguments(
        output_dir="checkpoints/bi-encoder", num_train_epochs=epochs, per_device_train_batch_size=batch_size,
        learning_rate=2e-5, warmup_steps=50, fp16=True, batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=50, save_strategy="no", seed=config.SEED, report_to="none")
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train,
                                         loss=losses.MultipleNegativesRankingLoss(model))
    started = time.time()
    out = trainer.train()
    model.save_pretrained("checkpoints/bi-encoder-final")
    rows.append(row(model, f"fine-tuned, {epochs} epoch", train_pairs=len(pairs),
                    train_minutes=round((time.time() - started) / 60, 1), train_loss=round(out.training_loss, 4)))
    df = pd.DataFrame(rows)
    df.to_csv("results/aa2_dense_finetuning.csv", index=False)
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    main()
