# Prompt for the slide deck (paste everything below the line into Claude)

Attach with the prompt, if you have them: 2 or 3 screenshots of the web app (an answer with its citation chips, the
steps list, and the paper reader with a highlighted paragraph), plus `figures/abstention_threshold.png`. Everything
else is drawn from the numbers in the prompt.

---

Make a 7-slide deck for a 5-minute capstone presentation that includes a 1-minute live demo. The audience is our
supervisor and other teams.

**Style**
- Clean and modern, light background, one accent colour (deep green).
- Large numbers, at most 15 words of text on a slide, no stock photos, simple charts drawn from the numbers below.
- Use every number exactly as given. Do not invent any figure, name or claim.

**Speaker notes**
- Put the script below in each slide's speaker notes word for word. It is what I will say. Do not rewrite or shorten it.
- The script is timed at about 130 words a minute.
- If I attach screenshots, put them on slide 6 and slide 3.

---

**Slide 1 — Title (15 s)**

On the slide:
- "NexGen: answers from the paper, with proof"
- Evidence-grounded question answering over research papers
- Group 9

Speaker notes:
> "Hi everyone, we're Group 9, and this is NexGen. NexGen answers questions about a research paper using only that
> paper, shows you the exact paragraph behind every answer, and tells you honestly when the paper doesn't say."

**Slide 2 — The problem (30 s)**

On the slide:
- Three short points: "Confident answers, even when the paper is silent"; "No way to check"; "We want: answer +
  citation, or an honest 'not in the paper'".
- A small note: "QASPER: 1,451 test questions on 416 NLP papers; about 1 in 10 is unanswerable".

Speaker notes:
> "If you ask a chatbot about a paper, it answers confidently, even when the paper never says it, and you can't easily
> check. So we set three rules: every answer comes only from the paper, every answer cites its paragraph, and when the
> paper doesn't contain the answer, the system says so. We test on QASPER, real questions written by NLP researchers:
> 1,451 test questions, and about one in ten has no answer in the paper."

**Slide 3 — How it works (50 s)**

On the slide, a left-to-right pipeline diagram with five boxes:
1. Search: keyword + meaning search
2. Rank: our fine-tuned reranker
3. Read: Gemini answers with citations, or searches again
4. Read the whole paper before refusing
5. Check: is the answer in the cited text?

Under the diagram, a small bar: the right paragraph ranked first 25% → 34% → 38% (no reranker → pretrained →
fine-tuned).

Speaker notes:
> "Here's how it works. First, we search the paper two ways, by keywords and by meaning, and take the top twenty
> paragraphs. Second, a reranker that we fine-tuned on QASPER's training questions picks the best five. Fine-tuning
> raised how often the right paragraph comes first from 34 to 38 percent. Third, Gemini reads those five paragraphs
> and either answers with citations or rewrites the question and searches again. If it's about to give up, it reads
> the whole paper once. Finally, we check that the answer is actually in the text it cites."

**Slide 4 — What we found and fixed (55 s)**

On the slide:
- Big number "424 refusals, only 21% correct" (our first agent, test set).
- Below it, three short fixes:
  - one reader instead of two disagreeing calls;
  - the last try must decide;
  - read the whole paper before refusing.
- A small step chart of dev-set refusals: 299 → 178 → 159 → 112.

Speaker notes:
> "Our first agent had one big problem: it refused too much. On the test set it refused 424 questions, and only 21
> percent of those refusals were right. Instead of tuning a threshold, we traced every wrong refusal to its cause.
> The biggest cause was two model calls disagreeing: one said the evidence was enough, and the next refused to use it.
> And in most of the rest, the model had actually been shown the right paragraph. So we made three changes: one reader
> instead of two calls, the last attempt must decide, and the agent reads the whole paper before refusing. We chose
> each change on the development set, and ran the test set only once at the end."

**Slide 5 — Results on the test set (45 s)**

On the slide, a table and a grouped bar chart of Answer F1, yes/no F1 and refusal precision:

| | Answer F1 | Evidence F1 | Yes/no F1 | Refusals right | Refusals |
|---|---|---|---|---|---|
| plain pipeline | 51.56 | 54.91 | 56.72 | 19.6% | 454 |
| first agent | 53.13 | 56.57 | 57.43 | 20.8% | 424 |
| final agent | 57.87 | 58.17 | 79.05 | 36.7% | 188 |

Headline: "+4.7 Answer F1, yes/no 57 → 79, refusals right 21% → 37%".

Speaker notes:
> "Here are the final results on the 1,451 test questions. Answer F1 went from 53.1 for our first agent to 57.9, and
> evidence F1 also went up, to 58.2. The biggest jump is yes/no questions, from 57 to 79, because the agent now commits
> to an answer when the paper discusses the point. Refusals fell from 424 to 188, and when it refuses now, it's right
> 37 percent of the time instead of 21."

**Slide 6 — Live demo (60 s)**

On the slide: "Live demo", plus the app screenshots if attached.

Speaker notes (what I say while clicking):
> "Let me show you. I'll open a paper on table retrieval and ask: what loss function is used? It answers 'negative
> log-likelihood', and when I click the citation, it opens the paper right at that sentence. You can also see each step
> it took. Now a question the paper doesn't answer: how are the tables extracted from the HTML? It searches, rewrites
> the question, reads the whole paper, and then says the paper doesn't answer this, which is correct. And it works on
> any paper: I'll upload a new PDF and ask it a question."

**Slide 7 — Limits and next steps (25 s)**

On the slide, two columns.
- Limits:
  - catches 70% of unanswerable questions (was 90%);
  - written answers still weak (F1 25.7).
- Next:
  - public hosting;
  - RAGAS + human evaluation;
  - question classifier;
  - paper search index.

Speaker notes:
> "Two honest limits. Because it refuses less, it now catches 70 percent of truly unanswerable questions, down from 90.
> And answers that need to be written in its own words still score low. Next, we're putting it online permanently,
> adding a human evaluation and RAGAS, and merging our teammates' classifier and paper search. Thank you, we're happy to
> take questions."
