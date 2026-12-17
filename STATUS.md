# NexGen status (final submission, Thu 17 Dec 2026)

Every task of the action plan is done except the open items below. `README.md` has the results, the code map and
the command behind every number; the final report (Word) and the WBS (Excel) are on the team Drive (`02_Report`,
`01_Admin`).

## Results on the QASPER test set (1,451 questions)

| | Answer F1 | Evidence F1 | Yes/no F1 | Refusals | Abstention precision | Abstention recall |
|---|---|---|---|---|---|---|
| plain RAG (baseline) | 51.56 | 54.91 | 56.72 | 454 | 0.196 | 0.908 |
| frozen v1 agent | 53.13 | 56.57 | 57.43 | 424 | 0.208 | 0.898 |
| **v2.2 agent** (final system, served by the web app) | **57.87** | **58.17** | **79.05** | **188** | **0.367** | 0.704 |

Action-plan targets: Answer F1 above 33.63 and Evidence F1 above 39.37 (stretch: 45). Every v2 change was chosen on
dev (`results/v22_dev.csv`); plain RAG and v1 were run on test on 13 Dec, v2.2 once after its design was settled.

## Since the 13 Dec status

- **Live site** on Google Cloud Run (<https://nexgen-s7uadw52za-uc.a.run.app>, password shared by the team, daily
  question cap): the v2.2 agent with the fine-tuned reranker, the 697-paper library and PDF upload.
- **Everyone's work on one branch**, rerun on the shared code: RAGAS faithfulness (0.77 on 300 test answers), the
  question-type classifiers (RT2, RT3), the AA3 paper index, the evaluation package (MW1), the ablation (MW4), the
  review sheet (MW5), Docker and the integration tests (MW6: 7 of 7 pass), the final tables (MW7) and MLflow (MW11).
- **One notebook per task** (`notebooks/01`–`26`), run in Colab on 17 Dec and saved with their outputs; each ends
  with a "Reading the results" cell.

## Open

- **X1, manual review:** `results/review_sheet.csv` has 50 test answers, each assigned to two of the five members
  (20 each). Once both ratings are filled in, notebook 25 computes Cohen's kappa.
- **LH6 (optional), QLoRA on Qwen3-4B:** trained on 17 Dec (notebook 16), but the adapter declined 298 of the 300
  dev_mini questions (12.78 Answer F1): its training prompts gave only answerable questions a type-specific rule, so
  it learned to decline whenever it saw the general rule that every question gets at inference. Fixed in
  `src/sft.py`; the training run has to be repeated.

## Questions to try on the live site

All checked by hand against the paper text.

1. *Content-Based Table Retrieval for Web Queries*: "What loss function is used?" → negative log-likelihood. Click
   the citation: the reader opens on the paragraph, with the answer highlighted; "steps" shows search, rank, read,
   verify.
2. Same paper: "Do they use the unstructured text on the webpage that was the source of the table?" → No, citing
   the paragraph that says they focus on the table content.
3. Same paper: "How are the tables extracted from the HTML?" → refused (the paper does not say): two rewritten
   searches, then the whole-paper read, then the refusal.
4. *Evaluating the Cross-Lingual Effectiveness of Massively Multilingual Neural Machine Translation*: "What are the
   five downstream tasks?" → NLI, document classification, intent classification, POS tagging, NER.
5. Upload any research-paper PDF and ask one question it answers and one it does not.

The mid-project documents of 13 Dec (supervisor status, team summary, slide prompts) are kept in `docs/`.
