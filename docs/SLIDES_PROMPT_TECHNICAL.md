# Prompt for the technical slide deck (paste everything below the line into Claude Design)

Nothing needs to be attached: every diagram and chart is drawn from the numbers in the prompt.

---

## The talk

Make a 9-slide deck for a Samsung Innovation Campus (SIC) AI course capstone presentation.

- **Audience:** SIC instructors and other student teams, all familiar with RAG, NLP and agentic AI.
- **Length:** 5 minutes of talk. On slide 9 I stop and play a recorded demo video and talk over it; the demo is
  not part of the 5 minutes.
- **Purpose:** to explain the system's design and methodology in technical depth, as the engineers who built it.
  It is a technical walk-through, not a product pitch: no marketing language, no "problem/solution" story, no
  slide about team members or future work.

## Style

- Clean, technical and modern: light background, one accent colour (deep green), a monospace font for module and
  model names.
- Mostly diagrams, small tables and labelled numbers; at most about 25 words of body text per slide.
- No stock photos, no screenshots, no icons that carry no information.
- Use every number, model name and setting exactly as given. Do not invent any figure, method, model or claim,
  and do not add slides.

## Speaker notes

- Put the script in each slide's speaker notes **word for word**. It is exactly what I will say; do not rewrite,
  shorten or extend it.
- Slides 1–8 total about 570 words: about 4.5 minutes of speech, which with slide changes and pauses fills 5 minutes. Slide 9 has a one-line transition, then untimed narration for the
  video.

---

## Slide 1: Title and architecture (about 15 seconds)

On the slide:
- Title: "NexGen: an agentic RAG system for evidence-grounded QA over full research papers"
- Subtitle: "Group 9 · Samsung Innovation Campus AI Course"
- Below it, a one-line architecture strip:
  `PDF / QASPER paper → paragraph index → hybrid retrieval → fine-tuned reranker → LangGraph agent (Gemini) → grounding check → cited answer or abstain`
- A footer line: "Served via FastAPI + web UI and an MCP server"

Speaker notes:
> "This is NexGen, an agentic RAG system that answers questions about a full research paper, cites its evidence
> paragraphs, and abstains when the paper doesn't contain the answer. Here is the pipeline; I'll walk through each
> stage."


## Slide 2: Data and preprocessing (about 40 seconds)

On the slide, left: a table "QASPER v0.3, official paper-level splits".

| split | papers | questions | text paragraphs | captions |
|---|---|---|---|---|
| train | 887 | 2,593 | 46,882 | 6,557 |
| dev | 281 | 1,005 | 13,266 | 1,929 |
| test | 416 | 1,451 | 19,817 | 2,878 |

On the right, four EDA findings, each with its design decision as "→":
- "~47 paragraphs per paper (max 289) → retrieve, don't read everything"
- "~4% of paragraphs exceed MiniLM's 256 word pieces → paragraph = retrieval unit"
- "34.5% of answers need 2+ evidence paragraphs → pass the top 5, measure Recall@K"
- "10.2% of evidence is in figure/table captions → index captions as paragraphs"

A footer: "Answer types: extractive 51.8%, abstractive 24.2%, yes/no 13.9%, unanswerable 10.2%"

Speaker notes:
> "We use QASPER: about five thousand questions by NLP researchers over full papers, with evidence paragraphs marked
> by annotators. We kept the official paper-level splits and verified there's no leakage. Papers are flattened into
> section-aware paragraphs, and captions become paragraphs too, since ten percent of evidence sits in them. The EDA
> drove the design: a paper has about forty-seven paragraphs, so we retrieve, and a third of answers need several
> paragraphs, so the reader gets the top five."


## Slide 3: Hybrid retrieval (about 35 seconds)

On the slide:
- A diagram: question → [BM25 (k1 = 1.5, b = 0.75, per-paper index)] and [all-MiniLM-L6-v2 → FAISS IndexFlatIP,
  cosine, filtered to one paper] → Reciprocal Rank Fusion, score = Σ 1/(60 + rank) → top 20 paragraphs.
- A small results table, "dev set, 923 questions with locatable evidence":

| | R@1 | R@5 | R@20 | MRR |
|---|---|---|---|---|
| BM25 | 0.161 | 0.489 | 0.804 | 0.383 |
| Dense (MiniLM) | 0.147 | 0.464 | 0.848 | 0.372 |
| Hybrid (RRF) | 0.194 | 0.519 | 0.855 | 0.422 |

Speaker notes:
> "Retrieval is hybrid. BM25 catches exact terms like dataset names and metrics; MiniLM embeddings in a FAISS inner-
> product index catch paraphrases, with an ID selector restricting search to the asked paper. Reciprocal Rank Fusion
> combines them using ranks only, so no score calibration is needed. BM25 wins at the top, dense deeper down, and
> fusion beats both at every cutoff. The top twenty go to the reranker."


## Slide 4: Cross-encoder reranker, fine-tuned (about 40 seconds)

On the slide:
- Left, a small diagram: bi-encoder (separate embeddings) vs cross-encoder ([CLS] question [SEP] paragraph → one
  relevance score).
- Middle, a training box:
  - base model `cross-encoder/ms-marco-MiniLM-L6-v2`;
  - training split only;
  - 3,945 positives, 10,253 BM25 hard negatives (same paper, top-ranked, not gold; the top-1 skipped);
  - BinaryCrossEntropy with pos_weight = neg/pos;
  - 1 epoch, batch 32, lr 2e-5, fp16, T4, 2.2 minutes.
- Right, a bar chart "Reranking the hybrid top 20, dev":

| | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| no reranker | 0.252 | 0.624 | 0.420 |
| pretrained | 0.339 | 0.702 | 0.502 |
| fine-tuned | 0.380 | 0.731 | 0.535 |

Speaker notes:
> "A cross-encoder reads question and paragraph jointly, which is more accurate than a bi-encoder but too slow for a
> whole paper, so it only reranks the candidates. We fine-tuned it on the training split with BM25 hard negatives:
> same-paper paragraphs that rank high but aren't gold, skipping the top one, which is often unmarked evidence. A
> class-weighted binary cross-entropy, one epoch on a T4, raised Recall@1 from 0.34 to 0.38 and MRR from 0.50 to
> 0.53."


## Slide 5: The LangGraph agent (about 45 seconds)

On the slide, a state-graph diagram with these nodes and edges:
- `retrieve → rerank → read`
- `read` → `verify` (answer found)
- `read` → `requery` → `retrieve` (not found; at most 2 rewrites)
- after the last round → `read_paper` (whole paper, up to 300k characters) → `verify` or `abstain`
- `verify` → END

A side box: "Typed AgentState: question, query, retries, evidence (accumulated, de-duplicated), answer, cited_ids,
supported, trace". A small note: "Every LLM call returns JSON; citations P1…Pn are mapped back to paragraph IDs".

Speaker notes:
> "The control logic is a LangGraph state graph over a typed state. A single read node gives Gemini five numbered
> paragraphs and asks for JSON: an answer with citations, or 'not found' with a rewritten query. A conditional edge
> routes to verify, or back to retrieval at most twice, each round adding only unseen paragraphs. The last round must
> decide. Before abstaining, a fallback node reads the whole paper, and abstains only if the answer isn't there.
> Citation numbers map back to paragraph IDs, which the interface highlights."


## Slide 6: Grounding check and the reader LLM (about 35 seconds)

On the slide, left, "Verification":
- an NLI cross-encoder `nli-deberta-v3-base`: P(entailment | cited paragraph, claim) ≥ 0.5;
- a short answer becomes the claim "question? answer.";
- OR lexical grounding: ≥ 80% of the answer's normalised tokens appear in the cited text.

On the right, "Reader model: same 300 dev questions, same evidence":

| | Answer F1 | Evidence F1 | s / answer |
|---|---|---|---|
| Gemini 3.5 Flash-Lite (API) | 44.9 | 49.0 | 3.51 |
| Qwen3-4B-Instruct, 4-bit NF4 (T4) | 38.4 | 42.7 | 2.57 |

A footer: "One OpenAI-compatible client for Gemini, Groq, Ollama, vLLM · temperature 0 · JSON parsing · retry
only on 429/5xx"

Speaker notes:
> "Every answer is checked against its citations. A DeBERTa-v3 NLI cross-encoder tests entailment; short answers are
> turned into a claim with the question. Since extractive answers are copied spans, we also accept eighty percent
> token overlap with the cited text. For the reader, Gemini Flash-Lite beat a 4-bit Qwen3-4B on identical evidence,
> 44.9 to 38.4 answer F1, and one OpenAI-compatible client lets us switch providers by config."


## Slide 7: Serving: FastAPI, PDF ingestion and MCP (about 35 seconds)

On the slide, a three-part diagram:
- **FastAPI:**
  - `/api/papers` (library search);
  - `/api/upload` (PDF);
  - `/api/ask/stream` (Server-Sent Events: each graph step, then the answer and evidence);
  - rate limit per visitor, daily cap, optional password.
- **PDF ingestion:**
  - PyMuPDF text blocks;
  - headings detected from font size, boldness and numbering;
  - section-aware paragraphs;
  - its own BM25 + FAISS index, built at upload.
- **MCP server (FastMCP):**
  - tools `search_papers`, `get_paper`, `get_evidence`;
  - the agent can retrieve through an MCP client session.

Speaker notes:
> "FastAPI serves the system. The ask endpoint streams each graph step with server-sent events, and citations open
> the paper at that paragraph. Uploaded PDFs are parsed with PyMuPDF, headings detected from font size, weight and
> numbering, and given their own hybrid index, so they go through the same agent. Retrieval is also exposed as an MCP
> server with three tools that the agent and any MCP client can call."


## Slide 8: Evaluation on the held-out test set (about 40 seconds)

On the slide:
- A main table, "QASPER test, 1,451 questions, official evaluator, run once":

| | Answer F1 | Evidence F1 | Extractive | Abstractive | Yes/no | Unanswerable |
|---|---|---|---|---|---|---|
| LED-base (published) | 33.63 | — | | | | |
| LED-large evidence (published) | — | 39.37 | | | | |
| Plain RAG (hybrid + Gemini, no agent) | 51.56 | 54.91 | 53.69 | 21.39 | 56.72 | 90.96 |
| NexGen agent | 57.87 | 58.17 | 61.12 | 25.68 | 79.05 | 76.47 |

- A small line: "Abstention on unanswerable questions: precision 0.367, recall 0.704"
- A badge: "Action-plan targets: Answer F1 > 33.63 ✓ · Evidence F1 > 39.37 ✓ · stretch > 45 ✓"

Speaker notes:
> "We use QASPER's official evaluator: answer F1 against the best-matching annotator, and evidence F1 over cited
> paragraphs. Everything was tuned on dev; test was run once. On 1,451 test questions the agent reaches 57.9 answer
> F1 and 58.2 evidence F1, against 33.6 and 39.4 for the published LED baselines, so we exceed our action-plan
> targets, including the stretch goal. Over plain RAG with the same retriever and model, the agent adds 6.3 F1, most
> visibly on yes/no questions."


## Slide 9: Demo (a transition, then a video; the narration is not timed)

On the slide: just "Demo", large and centred.

Speaker notes, first the transition, which is timed:
> "Let me show you the system running."

Then a note to myself: [Start the demo video. Say each line below as that part plays.]

- **Choosing the paper:**
  > "I'm selecting a paper from the library, Content-Based Table Retrieval for Web Queries, and asking what loss
  > function they use."
- **The steps stream in:**
  > "These are the graph's steps streaming live: retrieve, rerank, read and verify."
- **The answer:**
  > "The answer is negative log-likelihood, marked as verified, because it appears word for word in the cited
  > paragraph."
- **Clicking the citation:**
  > "Clicking the citation opens the paper at that exact sentence."
- **The yes/no question:**
  > "A yes/no question: do they use the unstructured text on the webpage the table came from? It answers No, citing
  > the paragraph where the authors say they focus on the table's own content."
- **The unanswerable question:**
  > "Now a question the paper doesn't answer: how are the tables extracted from the HTML? You can see it rewrite the
  > query, search again, read the whole paper, and then abstain, which is the correct output."
- **The list question:**
  > "A list question on another paper: what are the five downstream tasks? It returns all five, copied from one
  > paragraph."
- **Uploading a PDF:**
  > "Finally, an uploaded PDF: it's parsed into sections, indexed in a few seconds, and answered by the same agent."
