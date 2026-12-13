# Prompt for the slide deck (paste everything below the line into Claude Design)

Nothing needs to be attached: every chart is drawn from the numbers in the prompt.

---

Make a 9-slide presentation deck for a capstone project presentation.

**Audience and timing**
- The audience is our supervisor and other student teams.
- The talk lasts 5 minutes. Partway through, I stop and play a recorded demo video, and talk over it; the demo is
  not part of the 5 minutes.

**Style**
- Clean and modern, light background, one accent colour (deep green), large readable numbers.
- At most about 20 words of text on each slide. No stock photos, no screenshots.
- Simple diagrams and charts, drawn only from the numbers given here.
- Use every number exactly as given. Do not invent any figure, name, method or claim, and do not add slides.

**Speaker notes**
- Put the script in each slide's speaker notes word for word: it is exactly what I will say. Do not rewrite, shorten
  or add to it.
- Slides 1–7 and 9 total about 650 words, which is 5 minutes at a normal pace. Slide 8's demo narration is extra and
  is not timed.

---

## Slide 1: Title (about 20 seconds)

On the slide:
- Title: "NexGen: answers from the paper, with proof"
- Subtitle: "Evidence-grounded question answering over research papers"
- "Group 9"

Speaker notes:
> "Hi everyone, we're Group 9, and this is NexGen. It answers questions about a research paper using only that paper,
> shows the exact paragraph behind every answer, and says so honestly when the paper doesn't contain the answer."

## Slide 2: The problem and the data (about 45 seconds)

On the slide, left side, three short lines:
- "Confident answers, even when the paper is silent"
- "No way to check them"
- "Goal: answer + citation, or an honest 'not in the paper'"

On the right, a small data card with four answer types:

| | |
|---|---|
| Dataset | QASPER: questions by NLP researchers, answers and evidence marked by others |
| Train | 887 papers, 2,593 questions |
| Dev | 281 papers, 1,005 questions |
| Test | 416 papers, 1,451 questions |
| Answer types | extracted phrase, written answer, yes/no, unanswerable (about 1 in 10) |

Speaker notes:
> "Ask a chatbot about a paper and it answers confidently, even when the paper never says it, and you can't easily
> check. We set three rules: answers come only from the paper, every answer cites its paragraph, and when the answer
> isn't there, the system says so. We used QASPER: real questions written by NLP researchers, with answers and
> evidence marked by other researchers. We trained on 887 papers, made every design decision on the development set,
> and tested once on 1,451 questions. About one question in ten has no answer in the paper, which makes refusing
> correctly hard."

## Slide 3: How it works (about 45 seconds)

On the slide, a left-to-right pipeline diagram with five boxes:
1. Search: keywords (BM25) + meaning (MiniLM embeddings), top 20
2. Rerank: fine-tuned cross-encoder, top 5
3. Read: Gemini answers with citations, or searches again
4. Before refusing: read the whole paper
5. Check: is the answer in the cited text?

Under the diagram, in small text: "LangGraph agent · FastAPI web app with PDF upload · MCP tool server"

Speaker notes:
> "Here's the pipeline. First, we search the paper two ways, by keywords and by meaning, and keep the top twenty
> paragraphs. Second, a reranker we fine-tuned picks the best five. Third, Gemini reads those five and either answers
> with citations, or rewrites the question and searches again. Fourth, before it ever says 'not in the paper', it
> reads the whole paper once. Finally, we check that the answer really appears in the text it cites. It's built as a
> LangGraph agent, with a web app where you can upload any PDF, and an MCP server so other AI tools can use it."

## Slide 4: Two models we chose by measuring (about 35 seconds)

On the slide, two small bar charts side by side.
- **Left, "Reranker: right paragraph ranked first" (development set):**
  - no reranker 25%;
  - pretrained 34%;
  - our fine-tuned 38%.
  - A caption under it: "MRR 0.42 → 0.50 → 0.53".
- **Right, "Reader model: Answer F1 on the same evidence" (300 dev questions):**
  - Gemini 3.5 Flash-Lite 44.9;
  - Qwen3-4B open model 38.4.

Speaker notes:
> "We chose both models by measuring. We fine-tuned the reranker on QASPER's training questions, using hard
> negatives: paragraphs from the same paper that look relevant but aren't the answer. That raised how often the right
> paragraph comes first from 34 to 38 percent. For the reader, we gave Gemini Flash-Lite and the open model Qwen 3
> exactly the same evidence. Gemini scored 44.9 against 38.4, and it is cheap: all our runs together cost about five
> dollars."

## Slide 5: The problem we found, too many refusals (about 40 seconds)

On the slide:
- A big number: "424 refusals, only 21% correct" (first agent, test set).
- Below it, two short causes:
  - "Two model calls disagreed: one accepted the evidence, the next refused it"
  - "112 of 138 remaining wrong refusals: the right paragraph had been shown"

Speaker notes:
> "Our first agent worked, but it refused far too often. On the test set it refused 424 questions, and only 21 percent
> of those refusals were right. So instead of tuning a threshold, we traced every wrong refusal to its cause. The
> biggest cause was two model calls disagreeing: one judged the evidence enough, and the next refused to answer from
> it. And in 112 of the remaining 138 wrong refusals, the model had actually been shown the right paragraph. So this
> was a reading problem, not a search problem."

## Slide 6: The fix, three steps (about 35 seconds)

On the slide:
- Three numbered steps:
  1. One reader instead of two calls
  2. The last attempt must decide
  3. Read the whole paper before refusing
- A step chart of the development set: refusals 299 → 178 → 159 → 112, with Answer F1 45.6 → 48.1 → 49.6 → 50.9.

Speaker notes:
> "We fixed it in three steps. One: a single reader that either answers or asks for a new search, so the two calls
> can't disagree any more. Two: on its last attempt it must decide, answer or say the paper doesn't say. Three: before
> refusing, it reads the whole paper. We kept each step only if it improved the development set. Refusals fell from
> 299 to 112, and answer F1 rose every step."

## Slide 7: Final results on the test set (about 40 seconds)

On the slide:
- A grouped bar chart of Answer F1, yes/no F1 and the percentage of refusals that are right, for the three systems.
- This table:

| | Answer F1 | Evidence F1 | Yes/no F1 | Refusals right | Refusals |
|---|---|---|---|---|---|
| plain pipeline | 51.56 | 54.91 | 56.72 | 19.6% | 454 |
| first agent | 53.13 | 56.57 | 57.43 | 20.8% | 424 |
| final agent | 57.87 | 58.17 | 79.05 | 36.7% | 188 |

- Headline: "+4.7 Answer F1 · yes/no 57 → 79 · refusals right 21% → 37%"

Speaker notes:
> "Here are the final results, on 1,451 test questions we ran only once. Answer F1 went from 53.1 for our first agent
> to 57.9, and evidence F1 rose to 58.2, so it also cites the right paragraphs more often. The biggest jump is yes/no
> questions, from 57 to 79, because the agent now commits to an answer when the paper discusses the point. And
> refusals fell from 424 to 188, while the share that are right went from 21 to 37 percent."

## Slide 8: Demo (transition, then a video; the narration is not timed)

On the slide: just "Demo", large and centred.

Speaker notes, first the transition, which is timed:
> "Let me show you how it works in practice."

Then a note to myself: [Start the demo video. Say the lines below as each part plays.]

- **Opening the paper:**
  > "I'm choosing a paper from the library, on table retrieval, and asking what loss function they use."
- **The answer appears:**
  > "You can see each step live: search, rerank, read, check. The answer is negative log-likelihood, marked as
  > verified."
- **Clicking the citation:**
  > "When I click the citation, the paper opens at the exact sentence: 'We use negative log-likelihood as the loss
  > function.'"
- **The yes/no question:**
  > "A yes/no question: do they use the text around the table on the web page? It says no, and cites the paragraph
  > where the authors say they focus on the table's own content."
- **The unanswerable question:**
  > "Now something the paper never says: how are the tables extracted from the HTML? Watch the steps: it searches again
  > with rewritten questions, then reads the whole paper, and only then says the paper doesn't answer this. That's the correct
  > answer."
- **Uploading a PDF:**
  > "And it isn't limited to the dataset. I'm uploading a new PDF; it's split into sections and indexed in a few
  > seconds, and I can ask it questions the same way."

## Slide 9: Limits and next steps (about 35 seconds)

On the slide, two columns.
- Honest limits:
  - "Catches 70% of unanswerable questions (was 90%)"
  - "Written answers still weak (F1 25.7)"
  - "The NLI checker barely separates right from wrong"
- Next, by 17 December:
  - "Permanent public site"
  - "RAGAS + human evaluation"
  - "Merge the question classifier and paper search"
- At the bottom: "Thank you. Questions?"

Speaker notes:
> "Three honest limits. Because it refuses less, it now catches 70 percent of truly unanswerable questions, down from
> 90. Answers that must be written in its own words still score low. And the standard NLI checker barely tells right
> answers from wrong ones, which is why we added the word-overlap check. Next, before the final submission: a
> permanent public site, a RAGAS and human evaluation, and merging our teammates' question classifier and paper
> search. Thank you, we're happy to take questions."
