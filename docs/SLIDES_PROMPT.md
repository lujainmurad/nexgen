# Prompt for the slide deck (paste everything below the line into Claude)

---

Make a 10-slide presentation deck for a university capstone demo and pitch. Audience: our supervisor and other
teams; 8–10 minutes including a live demo. Style: clean, academic but modern, light background, one accent colour
(deep green), large readable numbers, little text per slide, no stock photos. Use simple diagrams and charts drawn
from the numbers below. Every number must appear exactly as given; do not invent any figure, name or claim.

**Project:** NexGen, Group 9. An agent that answers questions about scientific papers using only the paper's own
text, cites the paragraphs it used, and says "the paper does not say" when it cannot answer. Dataset: QASPER
(questions written by NLP researchers about NLP papers; answers and evidence marked by other researchers).

**Slide 1, title.** "NexGen: answers from the paper, with proof." Subtitle: evidence-grounded question answering over
research papers. Group 9.

**Slide 2, the problem.** Language models answer questions about papers confidently, even when the paper does not
contain the answer, and give no way to check. We want: answers taken only from the paper, a citation for each, and an
honest "not in the paper" when that is the truth.

**Slide 3, the data.** QASPER: 887 training papers (2,593 questions), 281 development papers (1,005 questions), 416
test papers (1,451 questions). Four answer types: extracted phrase, written (abstractive) answer, yes/no, and
unanswerable. Only about 1 question in 10 is unanswerable, which makes refusing correctly hard.

**Slide 4, how it works (pipeline diagram, left to right).**
1. Search: keyword search (BM25) plus meaning search (MiniLM embeddings with FAISS), combined with Reciprocal Rank
   Fusion; 20 candidate paragraphs.
2. Rank: a cross-encoder reranker that we fine-tuned on QASPER training questions with hard negatives; keeps the top 5.
3. Read: Gemini 3.5 Flash-Lite answers from those 5 paragraphs only, with citations, or asks for a new search with a
   rewritten question (up to 2 rewrites).
4. Before refusing: read the whole paper once.
5. Check: the answer counts as supported if most of its words are in the cited text, or an NLI model agrees.
   Built as a LangGraph agent; served through a FastAPI web app and an MCP tool server.

**Slide 5, the reranker we trained.** Fine-tuning the reranker on QASPER raised how often the right paragraph is
ranked first from 0.34 to 0.38 (Recall@1), and MRR from 0.50 to 0.53 (no reranker: Recall@1 0.25, MRR 0.42). Bar chart.

**Slide 6, the problem we found: too many refusals.** Our first agent refused 424 of 1,451 test questions, and only
21% of those refusals were right. Root cause, found by tracing every wrong refusal on the development set:
(a) two model calls disagreed: one judged the evidence enough, the other then refused; (b) in 112 of 138 remaining
wrong refusals, the model had been shown the correct paragraph. Show as a simple cause breakdown.

**Slide 7, the fix (three steps, each measured on the development set).** v2: one "read" step that answers or searches
again. v2.1: the last attempt must answer or say "not in the paper". v2.2: read the whole paper before refusing.
Development-set Answer F1: 45.6 → 48.1 → 49.6 → 50.9; refusals 299 → 178 → 159 → 112. Line or step chart.

**Slide 8, final results on the test set (run once).** Table and bar chart:
| | Answer F1 | Evidence F1 | Yes/no F1 | Refusal precision | Refusals |
| plain pipeline | 51.56 | 54.91 | 56.72 | 0.196 | 454 |
| first agent | 53.13 | 56.57 | 57.43 | 0.208 | 424 |
| final agent | 57.87 | 58.17 | 79.05 | 0.367 | 188 |
Headline: +4.7 Answer F1 over our first agent; yes/no answers +21.6; refusals right 37% of the time instead of 21%.

**Slide 9, live demo.** Placeholder slide with the words "Live demo": pick a paper, ask, click a citation, a correct
refusal, upload a new PDF.

**Slide 10, honest limits and next steps.** Limits: it now catches 70% of truly unanswerable questions (was 90%);
written (abstractive) answers remain weak (F1 25.7); the NLI checker barely separates right from wrong answers
(AUC 0.46), so we added a word-overlap check. Next: permanent public hosting, RAGAS and human evaluation, a question
classifier, whole-paper search index.
