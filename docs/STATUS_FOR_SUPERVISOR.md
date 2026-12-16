# NexGen (Group 9): status against the action plan, 13 December

Project: *Explainable Evidence-Grounded Question Answering over Full Research Papers*. This note lists, section by
section of the approved action plan, what is complete and what remains before the final submission on 17 December.

## Summary

- The core system described in the action plan is built and evaluated end to end:
  - data pipeline;
  - hybrid retrieval;
  - fine-tuned reranker;
  - LangGraph agent with retry, cited answers and abstention;
  - verification step;
  - MCP server;
  - FastAPI back end;
  - web interface with highlighted evidence.
- The held-out test set has been run once, as planned (1,451 questions, official QASPER evaluator):
  - **Answer F1 57.87:** the target was above 33.63 (LED-base);
  - **Evidence F1 58.17:** the target was above 39.37 (LED-large), with a stretch goal of 45.
- What remains is mainly on the evaluation side:
  - the RAGAS faithfulness metric;
  - the 50-answer manual review;
  - the full ablation table.
- Three components are still to be merged and deployed: the optional question-type classifier, the paper-level
  search index for the MCP tool, and public hosting.

## Status by section of the action plan

| Action-plan item | Status | What remains |
|---|---|---|
| **Data preprocessing and EDA**: official splits, paragraph segmentation with sections, EDA | Complete | None |
| **Retrieval baselines and hybrid retrieval**: BM25, dense retrieval, RRF, Recall@K | Complete (dev: hybrid R@5 0.519, ahead of BM25 0.489 and dense 0.464) | Comparing a small selection of embedding models (only MiniLM so far), and merging the BM25 parameter tuning done on a separate branch |
| **Evidence reranking**: pretrained cross-encoder; fine-tuning with BM25 hard negatives if time permits | Complete, including the fine-tuning (MRR 0.50 → 0.53 on dev) | None |
| **Agentic workflow (LangGraph)**: evidence sufficiency, up to two retries, cited answers, abstention, verification | Complete | Document the final sufficiency rule in the report (see the note below) |
| **MCP integration**: MCP server with paper search and evidence retrieval; agent connected through MCP | Complete: three tools (`search_papers`, `get_paper`, `get_evidence`), with the agent's retrieval demonstrated through MCP | The paper-level embedding index behind `search_papers` (it currently falls back to title and abstract search) |
| **Model training and tracking**: reranker fine-tuning; optional dense-retriever fine-tuning, question-type classification, QLoRA, MLflow | Reranker fine-tuning complete | Question-type classifier: in progress, to be merged (the agent currently selects the answer form in its prompt). Dense-retriever fine-tuning, QLoRA and MLflow were optional extensions and are not planned. |
| **System implementation**: FastAPI, web interface with highlighted evidence, FAISS, Docker where feasible | FastAPI back end, web interface (paper library, PDF upload, streaming steps, highlighted citations), FAISS index and Docker image all complete | Public deployment: the Docker image is built on Google Cloud; it remains to deploy it to Cloud Run with its secrets and test it. For now the demo runs on Google Colab. |
| **LLM comparison**: two LLMs on the same evidence; quality, faithfulness, response time and cost | Gemini 3.5 Flash-Lite and Qwen3-4B (4-bit) compared on 300 dev questions: Answer F1 44.9 vs 38.4; time and cost recorded | Add the faithfulness measure (RAGAS) to the comparison |
| **Evaluation**: answer F1, evidence F1, Recall@K, abstention; RAGAS faithfulness; manual review of 50 test answers; abstention threshold tuned on dev; ablation; test set run once | Answer F1, evidence F1, Recall@K, abstention precision and recall, threshold tuning on dev, error analysis, and the single test run all complete | RAGAS faithfulness on the test answers (the script is written, still to be merged and run); manual review of 50 random test answers; complete the ablation table at the answer level (BM25, dense, hybrid, hybrid + reranker, full agent), since the retrieval-level ablation and plain RAG vs. agent are done |

**Note on the sufficiency rule.** The plan proposed two conditions: a reranker-score threshold, and LLM
confirmation. We tuned the threshold on dev as planned. It separated answerable from unanswerable questions poorly:
at 3% refusals it caught only 8% of unanswerable questions. The final agent therefore relies on the LLM's evidence
decision, with up to two retries and a full-paper check before abstaining. The tuning results and this decision will
be reported.

## Remaining schedule

| Dates (action plan) | Planned | Remaining work in that slot |
|---|---|---|
| Dec 14 | Integration testing, bug fixing, final tables and figures, code freeze | Merge the team's remaining components (classifier, paper index, BM25 tuning, faithfulness scripts); re-run the test set once on the frozen system; RAGAS, manual review and ablation tables; deploy the public site |
| Dec 15–16 | Final report and presentation slides | Report: methodology, results against the LED baselines, ablation, faithfulness, error analysis, limitations |
| Dec 17 | Final check, rehearsal, submission | As planned |

## Known limitations, to be reported

- **Abstention trade-off.** Abstention precision is 0.37 at a recall of 0.70. The system is tuned to answer whenever
  the paper discusses the question, so a share of unanswerable questions still receive an answer.
- **Abstractive answers** score lower (F1 25.7) than extractive answers (61.1). The official metric is token
  overlap, which penalises correct answers worded differently from the annotator's; RAGAS and the manual review
  will measure these answers more fairly.
- **The NLI verifier** is a weak signal on short extractive answers. The verification step therefore also accepts
  answers whose words appear in the cited text.
