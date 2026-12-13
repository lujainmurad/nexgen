# NexGen — Reproduction and release instructions (MW8)

Merge this section into the existing README.md; preserve teammates’ documentation.

## Overview
Evidence-grounded question answering over QASPER research papers: BM25 and dense retrieval, hybrid fusion, reranking, generation, verification and abstention. FastAPI serves the system and Streamlit provides the interface.

## Setup
```bash
git clone https://github.com/lujainmurad/nexgen.git
cd nexgen
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python -c 'from data import download, save_all; download(); save_all()'
```
Use the agreed frozen model IDs and indexes in `src/config.py`. Obtain the exact checkpoints and indexes from their owners; add their verified shared download links and setup paths to the main README before release. Set GEMINI_API_KEY privately in the environment or Colab secrets; never commit credentials, raw data or checkpoints. Record the tested dependency versions.

## Reproduction
- MW1: `python src/evaluate.py results/test_agent.jsonl --split test` and repeat for test_no_agent.jsonl and both with `--text_evidence_only`.
- MW4: `python src/ablation.py --split dev --mini` using the agreed configuration; preserve existing results and avoid mixing configurations.
- MW5: run the manual review notebook; preserve completed ratings.
- MW10: use the existing predictions from v1.0-frozen. Do not regenerate the held-out test answers during release validation.
- MW7: run the scoring notebook with the saved predictions, completed review sheet, agreed RT7 judge and team retrieval/error results. Preserve the final tables and figures.
- MW8: run the integration notebook in a clean session; record the candidate commit and obtain fresh-session execution evidence for every notebook from its owner.

## API and interface
Create a local .env with the required API credentials and restore data/indexes/checkpoints at configured paths. On a Docker-enabled machine:
```bash
docker compose config --quiet
docker compose up --build -d
docker compose ps
python -m pip install pytest requests
python -m pytest tests/test_api_integration.py -v
```
Generate the known development questions using tests/generate_known_questions.py if the fixture is missing. API: http://localhost:8000/docs; UI: http://localhost:8501. Expect seven passing API tests. If Docker is unavailable, document direct uvicorn testing as a limitation, not a Docker pass.

## Release checklist
Verify five agent smoke tests, seven API tests, notebook execution evidence, 1451 unique predictions per mode, final results, approved PRs and no secrets. Review `git diff v1.0-frozen HEAD`; document bug fixes and any impact on the reported results. No test-driven tuning. Only after team approval, on the merged main branch:
```bash
git checkout main
git pull --ff-only origin main
git tag -a v1.0 -m "NexGen final validated release"
git push origin v1.0
```
Do not move an existing release tag. After release, only documented bug fixes are allowed.

## Limitations and release record
The system reads text and captions rather than full table/figure contents. Verification may truncate long inputs. Record actual test outcomes, artifact links, tested commit, dependency versions and any bug fixes before tagging; this document does not certify that tests have passed.
