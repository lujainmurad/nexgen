import json
import os
from pathlib import Path
import pytest
import requests

API = os.environ.get('NEXGEN_API', 'http://localhost:8000').rstrip('/')
HEADERS = {'X-App-Password': os.environ.get('APP_PASSWORD', '')}   # only checked when the API sets one
with Path(__file__).with_name('known_questions.jsonl').open(encoding='utf-8') as f:
    QUESTIONS = [json.loads(line) for line in f if line.strip()]
assert len(QUESTIONS) == len({q['question_id'] for q in QUESTIONS}) == 5

def test_health():
    r = requests.get(f'{API}/health', timeout=10, headers=HEADERS)
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'

@pytest.mark.parametrize('q', QUESTIONS, ids=[q['question_id'] for q in QUESTIONS])
def test_ask(q):
    r = requests.post(f'{API}/ask', json={'paper_id': q['paper_id'], 'question': q['question']}, timeout=300, headers=HEADERS)
    assert r.status_code == 200
    out = r.json()
    assert {'answer','evidence','abstained','question_type','trace'} <= set(out)
    assert isinstance(out['abstained'], bool)
    assert isinstance(out['answer'], str)
    assert isinstance(out['evidence'], list)
    if out['abstained']:
        assert out['answer'] == 'Unanswerable' and out['evidence'] == []
    else:
        assert out['answer'].strip() and out['evidence']

def test_unknown_paper():
    r = requests.post(f'{API}/ask', json={'paper_id':'no-such-paper','question':'What data?'}, timeout=30, headers=HEADERS)
    assert r.status_code == 404
