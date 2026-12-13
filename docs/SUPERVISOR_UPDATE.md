# NexGen (Group 9): progress update, 13 December

## What works today

- **The system answers questions about research papers from the paper's own text, and cites the paragraphs it used.**
  When the paper does not contain the answer, it says so instead of guessing.
- **A working web app.** You can pick one of the 697 papers from the dataset's development and test sets, or upload any PDF, and ask questions. The
  answer streams in with its steps (search, rank, read, check), and each citation opens the paper at the paragraph.
  Tonight it runs on a Google Colab GPU machine, opened through a web link.
- **Final test-set results** (1,451 questions the system never saw during development, run once):

| | Answer score (F1) | Evidence score (F1) | Yes/no questions | When it says "not in the paper", how often it is right |
|---|---|---|---|---|
| Simple pipeline (search, then answer) | 51.6 | 54.9 | 56.7 | 20% |
| Our first agent | 53.1 | 56.6 | 57.4 | 21% |
| **Our improved agent** | **57.9** | **58.2** | **79.1** | **37%** |

## What we improved this week, and how we found it

Our first agent refused far too often: about 3 in 10 questions, and 4 in 5 of those refusals were wrong (the paper did
contain the answer). We traced every wrong refusal on the development set to its cause rather than tuning a threshold:

1. **Two model calls disagreed.** One call decided "the evidence is enough", then a second call refused to answer
   from it. We replaced the pair with a single "read" step that either answers or asks for a new search.
2. **The model was shown the right paragraph but still refused** (112 of the 138 remaining wrong refusals). The last
   attempt now must choose: answer, or state that the paper does not say.
3. **Before refusing, the agent now reads the whole paper once.** This recovers answers the search step missed.

Each change was chosen on the development set; the test set was run once at the end. Refusals fell from 424 to 188.

## What is left before the final submission (17 December)

1. **A permanent public website.** The app is packaged and ready to host on Hugging Face (a free hosting service).
   We still have to create the hosting account, add the API key as a private setting, and test the build there.
   Until then the link works only while our Colab session is running.
2. **Merge the remaining team members' parts into the final version**, then re-run the test set once:
   - an independent evaluation of answer quality with RAGAS (an automatic scoring tool for this kind of system);
   - a manual review of a sample of answers, by people;
   - a question classifier that picks the answer form (yes/no, short phrase, longer answer);
   - a search index over whole papers, for finding the right paper from a question.
3. **Two known weaknesses we will report, not hide:**
   - Because it refuses less, it now sometimes answers questions the paper truly cannot answer: it catches 70% of
     those questions, down from 90%.
   - Answers that need a written explanation, rather than a phrase copied from the paper, still score low (F1 26).
4. **The written report (LH11)** with the results, the error analysis and these limitations, and cleaning up the code
   repository so each notebook shows its results.

Cost so far: about $5 of Gemini usage for all development and test runs.
