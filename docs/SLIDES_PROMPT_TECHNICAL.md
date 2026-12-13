# Prompt for the technical slide deck (paste everything below the line into Claude Design)

Nothing needs to be attached: every diagram and chart is drawn from the numbers in the prompt.

---

Make a 14-slide deck for a Samsung Innovation Campus (SIC) AI course capstone presentation.

**Audience.** SIC instructors and student teams who know RAG, NLP and agentic AI.

**Timing.**
- Slides 1–13 are a 5-minute talk, delivered fast.
- On slide 14 I play a recorded demo video and talk over it. The demo is not part of the 5 minutes.

**Purpose.** A technical walk-through of the system's design and methodology, given by the engineers who built it.
No marketing language, no problem/solution story, no slides about the team or future work.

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

## Slide 1: System overview

On the slide:
- Title: "NexGen: agentic RAG for evidence-grounded QA over full research papers"
- Subtitle: "Group 9 · SIC AI Course"
- An architecture strip:
  `paper (QASPER or uploaded PDF) → section-aware paragraphs → BM25 + dense (FAISS) → RRF → fine-tuned cross-encoder → LangGraph agent (Gemini) → grounding check → cited answer or abstain`
- A footer: "FastAPI + streaming web UI · MCP server · Docker on Google Cloud Run"

Speaker notes:
> "NexGen is an agentic RAG system that answers questions about a full research paper, cites the exact paragraphs
> it used, and abstains when the paper doesn't contain the answer. This is the full pipeline. The paper is split
> into section-aware paragraphs. We retrieve with BM25 and dense embeddings, fused by reciprocal rank fusion, and
> rerank with a cross-encoder we fine-tuned. A LangGraph agent driven by Gemini then reads, re-searches or answers,
> and every answer goes through a grounding check. It's served through FastAPI with a streaming web interface and an
> MCP server. I'll go through each stage."

## Slide 2: Data and preprocessing

On the slide, a table "QASPER v0.3, official paper-level splits":

| split | papers | questions | text paragraphs | captions |
|---|---|---|---|---|
| train | 887 | 2,593 | 46,882 | 6,557 |
| dev | 281 | 1,005 | 13,266 | 1,929 |
| test | 416 | 1,451 | 19,817 | 2,878 |

Beside it, a "Quality checks" box:
- no paper appears in two splits;
- empty paragraphs dropped (328 in dev);
- duplicate paragraphs removed (72 in dev);
- 95% of dev evidence strings mapped to a paragraph (exact match, then fragment match);
- dev_mini: 300 dev questions, stratified by answer type, for fast LLM experiments.

Speaker notes:
> "The data is QASPER: about five thousand questions written by NLP researchers who saw only the title and
> abstract, answered by other researchers who read the full paper and marked the evidence paragraphs. We used the
> official paper-level splits and verified that no paper appears in two of them. Each paper is flattened into one row
> per paragraph with its section name, and figure and table captions become paragraphs too. We drop empty and
> duplicate paragraphs, and map every gold evidence string back to a paragraph ID, by exact match and then by
> fragment match for strings over forty characters. That locates ninety-five percent of the dev evidence. For quick
> LLM experiments we built dev-mini: three hundred dev questions, stratified to keep the answer-type mix."

## Slide 3: EDA → design decisions

On the slide, a four-row table "finding → decision":

| Finding (dev) | Design decision |
|---|---|
| ~47 paragraphs per paper, max 289 | Retrieve within the paper; don't send every paper whole |
| Median paragraph 91 word pieces; ~4% over MiniLM's 256 limit | The paragraph is the retrieval unit; no chunking |
| 34.5% of answers need 2+ evidence paragraphs | The reader gets the top 5; report Recall@K at several K |
| 10.2% of evidence in figure/table captions; 30.5% in results sections | Index captions; search the whole paper |

A footer: "Answer types: extractive 51.8% · abstractive 24.2% · yes/no 13.9% · unanswerable 10.2%"

Speaker notes:
> "The EDA set the design. A paper has about forty-seven paragraphs and up to almost three hundred, so we retrieve
> within the paper instead of sending the whole thing every time. Paragraphs have a median of ninety-one word
> pieces, and only four percent exceed MiniLM's two-hundred-fifty-six-token limit, so the paragraph is our retrieval
> unit with no extra chunking. A third of answers need two or more evidence paragraphs, so the reader sees the top
> five, and we report recall at several cutoffs. Ten percent of evidence sits in captions and thirty percent in
> results sections, spread across the paper, so captions are indexed and we search the entire paper. Half the
> answers are extractive and ten percent unanswerable, which is why we report per-type F1 and abstention metrics."

## Slide 4: Evaluation protocol

On the slide, three columns:
- **Retrieval:** Recall@K, Hit@K and MRR against the mapped gold paragraphs (923 dev questions with locatable
  evidence).
- **End to end, with the official QASPER evaluator:**
  - Answer F1: token F1 after normalisation, against the best-matching annotator.
  - Evidence F1 over the cited paragraphs.
  - F1 per answer type.
- **Abstention:** precision and recall on unanswerable questions.

A bottom bar: "train → fine-tuning only · dev / dev_mini → every design choice · test → run once"

Speaker notes:
> "We evaluate at two levels. Retrieval uses recall at K, hit at K and mean reciprocal rank against the mapped gold
> paragraphs. End to end, we use QASPER's official evaluator unchanged. Answer F1 is token-level F1 after
> normalisation, against the best-matching annotator; yes/no and unanswerable answers must match exactly. Evidence
> F1 compares the cited paragraphs with the annotated ones. We also report F1 per answer type, and abstention
> precision and recall. Train is used only for fine-tuning, every design choice was made on dev or dev-mini, and the
> test set was run once at the end."

## Slide 5: Hybrid retrieval

On the slide, a diagram:
- question → **BM25**: `rank_bm25`, k1 = 1.5, b = 0.75, stop words removed, one index per paper;
- question → **dense**: `all-MiniLM-L6-v2`, 384-d normalised vectors → FAISS `IndexFlatIP` (cosine), one index for
  all papers, filtered with `IDSelectorBatch` to the asked paper;
- both → **RRF**: score(p) = Σ 1 / (60 + rank) → **top 20**.

Speaker notes:
> "Retrieval is hybrid because the two methods fail differently. BM25, with k1 of one point five and b of zero
> point seven five, catches exact terms: the dataset names, metric names and abbreviations that questions reuse from
> the paper. It's built per paper, since every question is about one known paper. Dense retrieval embeds each
> paragraph with MiniLM into three-hundred-eighty-four-dimensional normalised vectors in a FAISS inner-product
> index, which is cosine similarity. All papers share one index, and a FAISS ID selector restricts each search to the
> paper's own rows, so we embed once and search per paper. We fuse the two rankings with reciprocal rank fusion, k
> equals sixty. It uses only ranks, so BM25 scores and cosine similarities never need calibrating. The top twenty
> paragraphs go on."

## Slide 6: Retrieval results (dev)

On the slide, a grouped bar chart and this table:

| | R@1 | R@5 | R@20 | Hit@20 | MRR |
|---|---|---|---|---|---|
| BM25 | 0.161 | 0.489 | 0.804 | 0.872 | 0.383 |
| Dense (MiniLM) | 0.147 | 0.464 | 0.848 | 0.910 | 0.372 |
| Hybrid (RRF) | 0.194 | 0.519 | 0.855 | 0.922 | 0.422 |

A small note: "Retrieval-only Evidence F1, top 2: hybrid 21.6 vs TF-IDF 10.7 (published)"

Speaker notes:
> "On dev, BM25 beats dense at the top of the ranking, which shows how lexical QASPER questions are, while dense is
> stronger deeper down, where it finds paraphrased evidence. Fusion beats both at every cutoff. MRR goes from 0.38
> to 0.42, and a gold paragraph is in the top twenty for ninety-two percent of questions, which is the pool the
> reranker works with. Even with no language model at all, citing the hybrid top two gives an evidence F1 of 21.6,
> double the published TF-IDF baseline."

## Slide 7: Cross-encoder reranker, fine-tuned

On the slide:
- **Left:** a bi-encoder (separate vectors) vs a cross-encoder (`[CLS] question [SEP] paragraph` → one score).
- **Middle, training:**
  - base model `cross-encoder/ms-marco-MiniLM-L6-v2`;
  - train split only;
  - 3,945 positives and 10,253 BM25 hard negatives (same paper, top 20, not gold; the top 1 skipped);
  - BinaryCrossEntropyLoss with pos_weight = neg/pos;
  - 1 epoch, batch 32, lr 2e-5, 50 warm-up steps, fp16, T4, 2.2 minutes.
- **Right:** "Reranking the hybrid top 20 (dev)":

| | R@1 | R@5 | MRR | NDCG@10 |
|---|---|---|---|---|
| no reranker | 0.252 | 0.624 | 0.420 | — |
| pretrained | 0.339 | 0.702 | 0.502 | 0.533 |
| fine-tuned | 0.380 | 0.731 | 0.535 | 0.571 |

Speaker notes:
> "The top twenty go to a cross-encoder reranker. A bi-encoder embeds the question and the paragraph separately; a
> cross-encoder passes them through the transformer together, so attention runs across both. That's far more
> accurate but too expensive for a whole paper, so it only reranks the candidates. We started from the MS MARCO
> MiniLM cross-encoder and fine-tuned it on QASPER's train split. Positives are the gold evidence paragraphs.
> Negatives are hard negatives mined with BM25: paragraphs from the same paper that rank high but aren't gold. We
> skip the single top-ranked one, because annotators mark minimal evidence and it's often an unmarked answer. With
> about two and a half negatives per positive, we used binary cross-entropy with a positive class weight: one epoch,
> learning rate two times ten to the minus five, fp16 on a T4, two minutes. It raised Recall@1 from 0.34 to 0.38, MRR
> from 0.50 to 0.53, and NDCG from 0.53 to 0.57. The reader gets the top five."

## Slide 8: The LangGraph agent

On the slide, a state-graph diagram:
- `retrieve → rerank → read`
- `read --found--> verify → END`
- `read --not found--> requery → retrieve` (at most 2)
- `final round → read_paper (whole paper, ≤ 300k characters) → verify | abstain`

A side box: "Typed AgentState: question, query, retries, evidence (accumulated, de-duplicated), answer, cited_ids,
supported, trace". A note: "Every step is appended to `trace` and streamed to the UI".

Speaker notes:
> "The control flow is a LangGraph state graph over a typed state: the question, the current query, the retry
> count, the accumulated evidence, the answer with its cited IDs, the verification result and a trace. After
> reranking, the read node sends the top five numbered paragraphs to Gemini. The model returns JSON: either an
> answer with citations, or 'not found' plus a rewritten search query that spells out abbreviations and adds
> synonyms. A conditional edge routes to verification, or back to retrieval with the new query, at most twice. Each
> round adds only paragraphs not seen yet, so the evidence grows from five to ten to fifteen. On the final round the
> prompt removes the search option and the model must commit. If it still finds nothing, a read-paper node gives it
> the whole paper in reading order, up to three hundred thousand characters, and it abstains only if the paper truly
> doesn't contain the answer."

## Slide 9: Prompting and output contract

On the slide, two boxes:
- **"Answer form, decided by the reader":**
  - yes/no → exactly "Yes" or "No";
  - name, number, dataset, metric, list → the shortest phrase copied from the paper;
  - how/why → one sentence in the paper's words;
  - otherwise "Unanswerable".
- **"Output contract":**
  - JSON `{answer, citations: [P1…]}` or `{found: false, query}`;
  - temperature 0;
  - the first `{…}` block is parsed;
  - P-numbers are mapped to paragraph IDs.

Speaker notes:
> "The prompts encode QASPER's answer types. Yes/no questions must return exactly yes or no. Factual questions,
> like names, numbers, datasets, metrics or lists, return the shortest phrase copied from the paper, which matches
> how extractive answers are scored. How and why questions get one sentence in the paper's own wording. Paragraphs
> are numbered P1 to P5 with their section names, and the model cites by number. We run at temperature zero, parse
> the first JSON object in the reply, and map the cited numbers back to paragraph IDs. Those IDs are the evidence we
> score and the passages the interface highlights."

## Slide 10: Abstention and verification

On the slide, two halves.
- **Left, "Abstention threshold tuned on dev":**
  - a reranker top-score sweep, shown as two overlapping histograms (answerable vs unanswerable);
  - "At ≤ 5% of answerable questions lost, the best threshold catches 8% of unanswerable questions (precision
    0.16)";
  - → "Abstain on the reader's evidence decision, after retries and the whole-paper read".
- **Right, "Grounding check":**
  - `nli-deberta-v3-base`: P(entail | cited paragraph, claim) ≥ 0.5;
  - a short answer becomes "question? answer.";
  - OR ≥ 80% of the answer's normalised tokens appear in the cited text.

Speaker notes:
> "For abstention, the action plan called for a reranker-score threshold tuned on dev, so we swept it. Allowing at
> most five percent of answerable questions to be lost, the best threshold catches only eight percent of
> unanswerable ones. An unanswerable question still retrieves paragraphs on its topic, and the reranker scores
> topical relevance, not whether the specific fact is there. So abstention is decided by the reader, after the
> retries and the whole-paper read. Every answer is then verified against what it cites. A DeBERTa-v3 NLI
> cross-encoder scores entailment between each cited paragraph and the claim, and short answers are turned into a
> claim together with the question. Because extractive answers are copied spans, which NLI handles poorly, we also
> accept an answer when eighty percent of its normalised tokens appear in the cited text."

## Slide 11: The reader LLM comparison

On the slide, a table "300 dev_mini questions, identical frozen evidence":

| | Answer F1 | Evidence F1 | Extractive | Abstractive | Yes/no | Unanswerable | s / answer |
|---|---|---|---|---|---|---|---|
| Gemini 3.5 Flash-Lite (API) | 44.9 | 49.0 | 47.0 | 16.8 | 51.6 | 84.4 | 3.51 |
| Qwen3-4B-Instruct, 4-bit NF4, T4 | 38.4 | 42.7 | 41.4 | 23.9 | 34.4 | 58.6 | 2.57 |

A footer: "One OpenAI-compatible client: Gemini, Groq, Ollama, vLLM · retry only on 429/5xx · 60 s timeout"

Speaker notes:
> "To choose the reader, we froze the retrieved evidence for the three hundred dev-mini questions, so both models saw
> exactly the same paragraphs. We compared Gemini 3.5 Flash-Lite through the API with Qwen3-4B-Instruct running
> locally, quantised to 4-bit NF4 on a T4. Gemini won on answer F1, 44.9 to 38.4, and on every type except
> abstractive, with the biggest gaps on yes/no and unanswerable questions. Qwen was faster per answer, but Gemini
> costs about thirty cents per thousand answers. Our LLM client speaks the OpenAI chat protocol, so switching between
> Gemini, Groq, Ollama and vLLM is a one-line config change. It retries only on rate limits and server errors, with
> a sixty-second timeout."

## Slide 12: Serving and integration

On the slide, a three-part diagram:
- **FastAPI:**
  - `/api/papers`, `/api/papers/{id}`;
  - `/api/upload`;
  - `/api/ask`, `/api/ask/stream` (Server-Sent Events);
  - per-visitor rate limit, daily cap, password.
- **PDF ingestion:**
  - PyMuPDF blocks;
  - headings from font size, boldness and numbering;
  - section-aware paragraphs;
  - a per-paper BM25 + FAISS index at upload.
- **MCP (FastMCP):**
  - tools `search_papers`, `get_paper`, `get_evidence`;
  - the agent retrieves through an MCP client session.

A footer: "Docker image → Google Cloud Run"

Speaker notes:
> "The system is served by FastAPI. The streaming endpoint sends every graph step to the browser as server-sent
> events, so the user watches the search, rerank, read and verify steps live, and each citation opens the paper
> scrolled to that paragraph. Users can also upload any PDF. We parse it with PyMuPDF, detect headings from font
> size, weight and numbering, rebuild section-aware paragraphs, and build a dedicated BM25 and FAISS index for it,
> so it goes through exactly the same agent. Retrieval is also exposed as an MCP server with three tools: search
> papers, get paper and get evidence. The agent can call them through an MCP client session, so any MCP-compatible
> assistant can use the same evidence tools. Everything is packaged in Docker and deployed on Google Cloud Run."

## Slide 13: Results on the held-out test set

On the slide, a table "QASPER test, 1,451 questions, official evaluator, run once":

| | Answer F1 | Evidence F1 | Extractive | Abstractive | Yes/no | Unanswerable |
|---|---|---|---|---|---|---|
| LED-base (published) | 33.63 | — | | | | |
| LED-large evidence (published) | — | 39.37 | | | | |
| Plain RAG (hybrid + Gemini) | 51.56 | 54.91 | 53.69 | 21.39 | 56.72 | 90.96 |
| NexGen agent | 57.87 | 58.17 | 61.12 | 25.68 | 79.05 | 76.47 |

- A line: "Abstention: precision 0.367, recall 0.704"
- A badge: "Action-plan targets: Answer F1 > 33.63 ✓ · Evidence F1 > 39.37 ✓ · stretch > 45 ✓"

Speaker notes:
> "On the held-out test set, run once, the agent reaches 57.9 answer F1 and 58.2 evidence F1. The published LED
> baselines are 33.6 answer F1 and 39.4 evidence F1, so we exceed both targets in our action plan, including the
> evidence F1 stretch goal of 45. Against plain RAG with the same retriever and the same model, the agentic workflow
> adds 6.3 answer F1 and 3.3 evidence F1. Extractive answers improve from 53.7 to 61.1, and yes/no from 56.7 to 79.1,
> because the reader now commits whenever the paper discusses the point. Abstention precision is 0.37 at a recall of
> 0.70. Let me show you the system running."

## Slide 14: Demo (narration over the video; not timed)

On the slide: just "Demo", large and centred.

Speaker notes: [Start the demo video. Say each line below as that part plays.]

- **Choosing the paper:**
  > "I'm opening a paper from the library, Content-Based Table Retrieval for Web Queries, and asking what loss
  > function they use."
- **The steps stream in:**
  > "These are the graph's steps streaming live: retrieve, rerank, read, verify."
- **The answer:**
  > "The answer is negative log-likelihood, marked verified because it appears word for word in the cited
  > paragraph."
- **Clicking the citation:**
  > "Clicking the citation opens the paper at that exact sentence."
- **The yes/no question:**
  > "A yes/no question: do they use the unstructured text on the webpage the table came from? It answers No, citing
  > the paragraph where the authors say they focus on the table's own content."
- **The unanswerable question:**
  > "Now a question the paper doesn't answer: how are the tables extracted from the HTML? It rewrites the query,
  > searches again, reads the whole paper, then abstains, which is the correct output."
- **The list question:**
  > "A list question on another paper: what are the five downstream tasks? It returns all five, copied from one
  > paragraph."
- **Uploading a PDF:**
  > "Finally, an uploaded PDF: it's parsed into sections, indexed in seconds, and answered by the same agent."
