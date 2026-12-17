"""MW5: reproducible independent manual review of QASPER answers."""
import argparse
from pathlib import Path
import pandas as pd

RATERS = ['Ghalib', 'Lojain', 'Randa', 'Marian', 'Tasneem']
RUBRIC = '''Faithfulness: Supported = all claims stated in cited evidence; Partly = some claims supported; Not supported = claims unsupported or contradicted.
Correctness: Yes / No / Unsure, based on the original paper. Review independently; add notes for uncertain judgments.'''

def create_review_sheet(predictions_path, split='test', n=50, output='results/review_sheet.csv'):
    answers = pd.read_json(predictions_path, lines=True, dtype=False)
    questions = pd.read_json(f'data/processed/questions_{split}.jsonl', lines=True, dtype=False)
    required = {'question_id', 'predicted_answer', 'predicted_evidence'}
    if not required <= set(answers.columns):
        raise ValueError(f'Missing prediction columns: {required - set(answers.columns)}')
    if not answers.question_id.is_unique or not questions.question_id.is_unique:
        raise ValueError('Duplicate question IDs')
    if not set(answers.question_id) <= set(questions.question_id):
        raise ValueError('Prediction IDs do not match the selected split')
    if split == 'test' and (len(questions) != 1451 or set(answers.question_id) != set(questions.question_id)):
        raise ValueError('Final review requires all 1451 frozen test predictions')
    if not answers.predicted_answer.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError('Invalid predicted answers')
    if not answers.predicted_evidence.map(lambda x: isinstance(x, list) and all(isinstance(p, str) for p in x)).all():
        raise ValueError('Evidence must be lists of paragraph strings')
    mask = answers.predicted_answer.str.strip().str.lower().str.rstrip('.') != 'unanswerable'
    if 'abstained' in answers:
        if not answers.abstained.map(lambda x: isinstance(x, bool)).all():
            raise ValueError('abstained must contain boolean values')
        mask &= ~answers.abstained
    eligible = answers[mask].sort_values('question_id').reset_index(drop=True)
    if len(eligible) < n:
        raise ValueError(f'Only {len(eligible)} answered questions; need {n}')
    sample = eligible.sample(n=n, random_state=42).reset_index(drop=True)
    qtext = questions.set_index('question_id').question
    sheet = pd.DataFrame({'item': sample.index+1, 'question_id': sample.question_id,
        'question': sample.question_id.map(qtext), 'answer': sample.predicted_answer,
        'evidence': sample.predicted_evidence.map('\n\n'.join),
        'rater_1': [RATERS[i % len(RATERS)] for i in range(n)],             # two independent raters per answer (X1),
        'rater_2': [RATERS[(i + 2) % len(RATERS)] for i in range(n)],       # never the same person, for Cohen's kappa
        'faithful_1': '', 'correct_1': '', 'faithful_2': '', 'correct_2': '', 'note': ''})
    if sheet.question.isna().any():
        raise ValueError('Missing question text')
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f'{path} already exists; preserve existing ratings or choose another output')
    sheet.to_csv(path, index=False)
    print(RUBRIC)
    print(f'Saved {len(sheet)} items to {path}')
    print(pd.concat([sheet.rater_1, sheet.rater_2]).value_counts().to_string())
    return sheet

def agreement(path='results/review_sheet.csv'):
    """MW7: Cohen's kappa between the two raters of each answer, and the share rated Supported / Yes, once filled in."""
    from sklearn.metrics import cohen_kappa_score
    sheet = pd.read_csv(path, dtype=str).fillna('')
    rows = []
    for col, good in (('faithful', 'Supported'), ('correct', 'Yes')):
        both = sheet[(sheet[f'{col}_1'] != '') & (sheet[f'{col}_2'] != '')]
        rows.append({'judgement': col, 'rated by both': len(both),
                     'Cohen kappa': round(cohen_kappa_score(both[f'{col}_1'], both[f'{col}_2']), 3) if len(both) else None,
                     f'share {good} (rater 1)': round((both[f'{col}_1'] == good).mean(), 3) if len(both) else None})
    return pd.DataFrame(rows)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions')
    parser.add_argument('--split', choices=['dev','test'], default='test')
    parser.add_argument('--n', type=int)
    parser.add_argument('--output')
    args = parser.parse_args()
    n = args.n if args.n is not None else (50 if args.split == 'test' else 10)
    if n <= 0 or (args.split == 'test' and n != 50):
        parser.error('Use 50 items for final test review and a positive sample size for dev')
    create_review_sheet(args.predictions, args.split, n, args.output or ('results/review_sheet.csv' if args.split == 'test' else 'results/review_trial_dev.csv'))
