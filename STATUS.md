# NexGen status (13 Dec 2026, branch `v2-full-system`)

## Results on the QASPER test set (1,451 questions, each system run once)

| | Answer F1 | Evidence F1 | Yes/no F1 | Refusals | Abstention precision | Abstention recall |
|---|---|---|---|---|---|---|
| plain RAG (baseline) | 51.56 | 54.91 | 56.72 | 454 | 0.196 | 0.908 |
| frozen v1 agent | 53.13 | 56.57 | 57.43 | 424 | 0.208 | 0.898 |
| **v2.2 agent** (served by the web app) | **57.87** | **58.17** | **79.05** | **188** | **0.367** | 0.704 |

Source: `results/final_scores_v2.csv`; predictions in `results/test_v22_agent.jsonl`. Every v2 change was chosen on dev
(`results/v22_dev.csv`) with a rule written down before the results were seen; test was run once at the end.

**Why v1 refused answerable questions.** More than half of v1's refusals came from its two LLM calls disagreeing: the
judge said the paragraphs were enough, then the writer said "Unanswerable" (precision 0.07 on dev). v2 makes one
"read" call that either answers or asks for a new search. In 112 of the 138 answerable questions v2 still refused, the
model had been shown the gold paragraph, so v2.1 forces an answer-or-refuse decision in the last round, and v2.2 reads
the whole paper once before refusing.

**The checker.** On dev the NLI checker cannot tell right answers from wrong ones (AUC 0.46,
`results/checker_study_dev.csv`). An answer now counts as supported when 80% of its words are in the cited text, or when
NLI agrees.

## Running the app from anywhere (no laptop)

Open `notebooks/13_web_app_demo.ipynb` in Colab (also in Drive under Colab Notebooks), with a GPU runtime, and run all
cells (about 5 minutes the first time). The last cell prints "Open the app: https://...colab.dev"; the link works in a
browser signed in to the same Google account, while the runtime is running. It needs the `GEMINI_API_KEY` secret and
Drive access (for the fine-tuned reranker in `NexGen_Group9/07_Models/reranker-final`).

## Demo script (about 5 minutes)

1. **Library.** Search "table retrieval", open *Content-Based Table Retrieval for Web Queries*.
2. **A fact:** "What loss function is used?" → *negative log-likelihood*. Click the citation chip: the reader opens on
   the paragraph, with the answer highlighted. Open "steps" to show search, rank, read, verify.
3. **Yes/no:** "Do they use the unstructured text on the webpage that was the source of the table?" → *No*, citing
   the paragraph that says they focus on table content instead of surrounding text. (Skip "Does their method rely on
   the column headings?": the answer, Yes, is right, but it cites loosely related paragraphs and shows as unverified.)
4. **Refusal:** "How are the tables extracted from the HTML?" → the paper does not say (all annotators agree). Steps
   show two rewritten searches, then the whole-paper read, then the refusal: it refuses only after reading everything.
5. **A list:** paper *Evaluating the Cross-Lingual Effectiveness of Massively Multilingual Neural Machine Translation*,
   "What are the five downstream tasks?" → NLI, document classification, intent classification, POS tagging, NER.
6. **Upload.** Drop any research-paper PDF (not from QASPER), ask one question it answers and one it does not.
7. **Numbers.** Show the table above: +4.7 Answer F1 over the frozen agent, abstention precision 0.21 → 0.37.

Backup questions that were also exactly right on test: paper *One Single Deep Bidirectional LSTM Network for Word Sense
Disambiguation*: "How many layers does their model have?" (6 layers), "What metrics do they use?" (F-measure),
"How long is their dataset?" (refuses; correct). All eight questions above were run live on 13 Dec and checked by hand against the paper text: all correct.
Answers come from Gemini live, so try each once before recording.

## What is left (for the final submission)

Plain-language version for the supervisor: `docs/SUPERVISOR_UPDATE.md`. Slide prompt: `docs/SLIDES_PROMPT.md`.
Full explanation for the team: `docs/TEAM_SUMMARY.md`.


- **A permanent public site.** The Dockerfile and `deploy/huggingface/` are ready, but on 13 Dec Hugging Face refused
  to create the Space: Docker Spaces on the free CPU now need a PRO subscription ($9/month). Options: pay for one
  month of PRO, or Google Cloud Run (needs about 4 GB of memory; within the free tier for demo traffic, on the billing
  account we already have). Until then the demo runs from Colab (`notebooks/13_web_app_demo.ipynb`).
- **The fine-tuned reranker for the public site** (90 MB, on Drive): publish it as a release zip and set
  `NEXGEN_RERANKER_URL`; without it the site uses the pretrained reranker (MRR 0.50 instead of 0.53).
- **Teammates' parts not yet merged into this branch:** RAGAS evaluation, manual review, the question classifier (v2 now
  picks the answer form itself), the AA3 paper index (the MCP server falls back to the library search), and any
  commits made since this branch was cut. Merge after the demo, then rerun the test set once.
- **Notebooks:** 08–11 need to be run so they carry outputs; notebook 12 (the refusal fix: root cause, v2, v2.1,
  v2.2) is to be written from `scripts/colab/gpu_v2*.py` and the result files above.
- **Known weaknesses:** abstention recall fell from 0.90 to 0.70 (v2.2 now answers some truly unanswerable
  questions); abstractive answers stay weak (F1 25.7); the checker is still a weak signal.
- **Paperwork:** LH11 report sections, tag `v1.0-frozen`, review and merge PR #9.
- **Cost so far:** $4.26 of Gemini credit by Google's billing page, before today's last runs (about $1).
