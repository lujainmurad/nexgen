# Prompt for the technical slide deck (paste everything below the line into Claude Design)

Nothing needs to be attached: every diagram and chart is drawn from the numbers in the prompt.

---

Make an 11-slide deck for a Samsung Innovation Campus (SIC) AI course capstone presentation.

**Audience.** SIC instructors and student teams who know RAG, NLP and agentic AI.

**Timing.**
- Slides 1–10 are a 5-minute talk at a normal speaking pace (about 650 words).
- On slide 11 I play a recorded demo video and talk over it. The demo is not part of the 5 minutes.

**Purpose.** A technical walk-through of the system's design and methodology, given by the engineers who built it.
Most of the time goes to how the system works: retrieval, reranking, the agent, verification and serving. No
marketing language, no problem/solution story, no slides about the team or future work.

**Style.**
- Clean, technical and modern: light background, one accent colour (deep green), monospace for module and model
  names.
- Mostly diagrams, small tables and labelled numbers; at most about 25 words of body text per slide.
- No stock photos, no screenshots.

**Accuracy.** Use every number, name and setting exactly as given. Do not invent any figure, method or claim, and do
not add slides.

**Speaker notes.** Put the script in each slide's speaker notes word for word: it is exactly what I will say. Do not
rewrite, shorten or extend it.

---

## Slide 1: System overview (about 20 seconds)

On the slide:
- Title: "NexGen: agentic RAG for evidence-grounded QA over full research papers"
- Subtitle: "Group 9 · SIC AI Course"
- An architecture strip:
  `paper (QASPER or uploaded PDF) → paragraphs → BM25 + dense (FAISS) → RRF → fine-tuned cross-encoder → LangGraph agent (Gemini) → grounding check → cited answer or abstain`
- A footer: "FastAPI + streaming web UI · MCP server · Docker on Google Cloud Run"

Speaker notes:
> "NexGen is an agentic RAG system that answers questions about a full research paper, cites the paragraphs it
> used, and abstains when the paper doesn't contain the answer. This is the pipeline; I'll go through each stage and
> the design decisions behind it."

## Slide 2: Data, and how the EDA shaped the design (about 30 seconds)

On the slide:
- **Left, a small table "QASPER v0.3, official paper-level splits, no leakage":**

  | split | papers | questions |
  |---|---|---|
  | train | 887 | 2,593 |
  | dev | 281 | 1,005 |
  | test | 416 | 1,451 |

- **Right, three "finding → decision" rows:**
  - "~47 paragraphs per paper → retrieve within the paper"
  - "~4% of paragraphs over MiniLM's 256 tokens → paragraph = retrieval unit"
  - "34.5% of answers need 2+ paragraphs; 10.2% of evidence is in captions → top 5 to the reader; index captions"

Speaker notes:
> "We use QASPER, with the official paper-level splits and no paper in two splits. Each paper becomes
> section-aware paragraphs, captions included, and gold evidence is mapped back to paragraph IDs for evaluation. The
> EDA set the design: about forty-seven paragraphs per paper, so we retrieve within the paper; paragraphs fit the
> encoder, so a paragraph is the retrieval unit; and a third of answers need several paragraphs, so the reader sees
> the top five."

## Slide 3: Hybrid retrieval (about 35 seconds)

On the slide:
- A diagram: question → BM25 (k1 = 1.5, b = 0.75, per paper) and → `all-MiniLM-L6-v2` → FAISS `IndexFlatIP`
  (cosine, filtered to the paper) → RRF: Σ 1 / (60 + rank) → top 20.
- A small table, dev:

  | | R@5 | R@20 | MRR |
  |---|---|---|---|
  | BM25 | 0.489 | 0.804 | 0.383 |
  | Dense | 0.464 | 0.848 | 0.372 |
  | Hybrid | 0.519 | 0.855 | 0.422 |

Speaker notes:
> "Retrieval is hybrid. BM25 catches exact terms, like dataset and metric names, that questions reuse from the
> paper. MiniLM embeddings in a FAISS inner-product index catch paraphrases; all papers share one index, and an ID
> selector restricts each search to the asked paper. Reciprocal rank fusion combines the two using ranks only, so no
> score calibration is needed. Fusion beats both methods at every cutoff, and the top twenty go to the reranker."

## Slide 4: Fine-tuned cross-encoder reranker (about 40 seconds)

On the slide:
- **Left:** bi-encoder vs cross-encoder (`[CLS] question [SEP] paragraph` → one score).
- **Middle, training:**
  - `ms-marco-MiniLM-L6-v2`, train split;
  - 3,945 positives, 10,253 BM25 hard negatives;
  - BCE with pos_weight;
  - 1 epoch, lr 2e-5, fp16, T4, 2.2 minutes.
- **Right, a bar chart (dev):**
  - Recall@1: 0.25 → 0.34 → 0.38;
  - MRR: 0.42 → 0.50 → 0.53;
  - bars for: no reranker, pretrained, fine-tuned.

Speaker notes:
> "A cross-encoder reads the question and paragraph together, so attention runs across both. It's more accurate
> than a bi-encoder but too slow for a whole paper, so it only reranks the twenty candidates. We fine-tuned it on the
> train split with BM25 hard negatives: same-paper paragraphs that rank high but aren't gold, skipping the top one,
> which is often unmarked evidence. A class-weighted binary cross-entropy, one epoch on a T4, raised Recall@1 from
> 0.34 to 0.38 and MRR from 0.50 to 0.53. The top five go to the agent."

## Slide 5: The LangGraph agent (about 50 seconds)

On the slide, a state-graph diagram:
- `retrieve → rerank → read`
- `read --found--> verify → END`
- `read --not found--> requery → retrieve` (at most 2)
- `final round → read_paper (whole paper, ≤ 300k chars) → verify | abstain`

A side box: "Typed AgentState: question, query, retries, evidence (accumulated), answer, cited_ids, supported, trace"

Speaker notes:
> "The control flow is a LangGraph state graph over a typed state: the query, the retry count, the accumulated
> evidence, the answer with cited IDs, the verification result and a trace. The read node sends the five numbered
> paragraphs to Gemini, which returns JSON: an answer with citations, or 'not found' with a rewritten query that
> expands abbreviations and adds synonyms. A conditional edge routes to verification, or back to retrieval, at most
> twice, and each round adds only unseen paragraphs, growing the evidence from five to fifteen. On the final round
> the model must commit. If it still finds nothing, a read-paper node gives it the whole paper in order, and it
> abstains only if the answer truly isn't there. Every step is appended to the trace, which the interface streams."

## Slide 6: Prompting and the output contract (about 30 seconds)

On the slide, two boxes:
- **"Answer form":**
  - yes/no → exactly Yes or No;
  - names, numbers, lists → the shortest phrase copied from the paper;
  - how/why → one sentence in the paper's words.
- **"Contract":**
  - JSON `{answer, citations: [P1…]}` or `{found: false, query}`;
  - temperature 0;
  - P-numbers mapped to paragraph IDs.

Speaker notes:
> "The prompts encode QASPER's answer types: exactly yes or no; the shortest copied phrase for names, numbers and
> lists, which matches how extractive answers are scored; and one sentence for how and why questions. Paragraphs are
> numbered with their section names, the model cites by number at temperature zero, and we map the numbers back to
> paragraph IDs, which become the evidence we score and highlight."

## Slide 7: Abstention and verification (about 40 seconds)

On the slide, two halves:
- **Left, "Threshold tuned on dev":**
  - overlapping histograms of reranker top scores, answerable vs unanswerable;
  - "≤ 5% answerable lost → only 8% of unanswerable caught";
  - "→ abstain on the reader's decision after retries and the whole-paper read".
- **Right, "Grounding check":**
  - `nli-deberta-v3-base` entailment ≥ 0.5, with short answers rewritten as "question? answer.";
  - OR ≥ 80% of the answer's tokens appear in the cited text.

Speaker notes:
> "For abstention, we swept a reranker-score threshold on dev, as the action plan specified. At five percent of
> answerable questions lost, it caught only eight percent of unanswerable ones, because the reranker scores topic,
> not whether the fact is present. So the reader decides, after retries and the whole-paper read. Each answer is then
> verified: a DeBERTa-v3 NLI cross-encoder checks that a cited paragraph entails it, and since extractive answers are
> copied spans, we also accept eighty percent token overlap with the cited text."

## Slide 8: Choosing the reader LLM (about 30 seconds)

On the slide, a table "300 dev questions, identical frozen evidence":

| | Answer F1 | Evidence F1 | s / answer |
|---|---|---|---|
| Gemini 3.5 Flash-Lite (API) | 44.9 | 49.0 | 3.51 |
| Qwen3-4B-Instruct, 4-bit NF4 (T4) | 38.4 | 42.7 | 2.57 |

A footer: "One OpenAI-compatible client: Gemini, Groq, Ollama, vLLM"

Speaker notes:
> "To choose the reader, we froze the retrieved evidence for three hundred dev questions and compared Gemini Flash-
> Lite with Qwen3-4B quantised to 4-bit on a T4. Gemini won, 44.9 to 38.4 answer F1, at about thirty cents per
> thousand answers. Our client speaks the OpenAI protocol, so changing provider is one line of config."

## Slide 9: Serving and integration (about 40 seconds)

On the slide, a three-part diagram:
- **FastAPI:** `/api/papers`, `/api/upload`, `/api/ask/stream` (Server-Sent Events); rate limit, daily cap,
  password.
- **PDF ingestion:** PyMuPDF; headings from font size, bold and numbering; a per-paper BM25 + FAISS index.
- **MCP (FastMCP):** `search_papers`, `get_paper`, `get_evidence`, called by the agent through an MCP client.

A footer: "Docker → Google Cloud Run"

Speaker notes:
> "FastAPI serves the system. The streaming endpoint sends every graph step to the browser as server-sent events, so
> users watch the agent work, and each citation opens the paper at that paragraph. Uploaded PDFs are parsed with
> PyMuPDF, headings are detected from font size, weight and numbering, and each paper gets its own hybrid index, so
> it runs through the same agent. Retrieval is also exposed as an MCP server with three tools that the agent calls
> through an MCP client. Everything is in Docker, deployed on Google Cloud Run."

## Slide 10: Results on the held-out test set (about 35 seconds)

On the slide, a table "QASPER test, 1,451 questions, official evaluator, run once":

| | Answer F1 | Evidence F1 | Yes/no F1 |
|---|---|---|---|
| LED baselines (published) | 33.63 | 39.37 | — |
| Plain RAG (hybrid + Gemini) | 51.56 | 54.91 | 56.72 |
| NexGen agent | 57.87 | 58.17 | 79.05 |

A badge: "Action-plan targets: Answer F1 > 33.63 ✓ · Evidence F1 > 39.37 ✓ · stretch > 45 ✓"

Speaker notes:
> "We tuned everything on dev and ran the test set once, with QASPER's official evaluator. The agent reaches 57.9
> answer F1 and 58.2 evidence F1, above the published LED baselines of 33.6 and 39.4 and above our action-plan
> targets, including the stretch goal. Against plain RAG with the same retriever and model, the agent adds 6.3 answer
> F1, with yes/no rising from 57 to 79. Let me show you the system running."

## Slide 11: Demo (narration over the video; not timed)

On the slide: just "Demo", large and centred.

Speaker notes: [Start the demo video. Say each line below as that part plays.]

- **Choosing the paper:**
  > "I'm opening Content-Based Table Retrieval for Web Queries and asking what loss function they use."
- **The steps stream in:**
  > "These are the graph's steps streaming live: retrieve, rerank, read, verify."
- **The answer and its citation:**
  > "The answer is negative log-likelihood, verified, and the citation opens the paper at that exact sentence."
- **The yes/no question:**
  > "Do they use the unstructured text on the source web page? No, citing where the authors say they focus on the
  > table's content."
- **The unanswerable question:**
  > "How are the tables extracted from the HTML? It rewrites the query, searches again, reads the whole paper, then
  > correctly abstains."
- **The list question:**
  > "On another paper, the five downstream tasks: all five, copied from one paragraph."
- **Uploading a PDF:**
  > "Finally, an uploaded PDF, parsed, indexed in seconds, and answered by the same agent."
