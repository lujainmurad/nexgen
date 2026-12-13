from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from data import load_tables

def main():
    _, qs = load_tables('dev')
    pick = pd.concat([qs[qs.answer_type == t].sample(1, random_state=42) for t in ['extractive', 'abstractive', 'boolean', 'none']])
    extra = qs[(qs.answer_type == 'extractive') & (~qs.question_id.isin(pick.question_id))].sample(1, random_state=7)
    pick = pd.concat([pick, extra])
    assert len(pick) == pick.question_id.nunique() == 5
    pick[['question_id','paper_id','question','answer_type']].to_json(Path(__file__).with_name('known_questions.jsonl'), orient='records', lines=True)
    print(pick.answer_type.value_counts())

if __name__ == '__main__':
    main()
