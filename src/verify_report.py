import csv
from pathlib import Path

from config import VERIFY_THRESHOLD


def threshold_rows(scores):
    thresholds = sorted({
        0.1, 0.2, 0.3, 0.4, VERIFY_THRESHOLD,
        0.6, 0.7, 0.8, 0.9
    })

    for threshold in thresholds:
        cited = sum(
            float(row["cited_score"]) >= threshold
            for row in scores
        )

        shuffled = sum(
            float(row["shuffled_score"]) >= threshold
            for row in scores
        )

        gap = (cited - shuffled) / len(scores)

        yield (
            threshold,
            len(scores),
            cited,
            shuffled,
            round(gap, 4)
        )


if __name__ == "__main__":
    results = Path(__file__).resolve().parents[1] / "results"

    input_file = results / "ga2_dev_scores.csv"
    output_file = results / "rt8_thresholds.csv"

    with input_file.open(encoding="utf-8") as f:
        scores = list(csv.DictReader(f))

    if not scores:
        raise SystemExit("No verification scores found.")

    with output_file.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "threshold",
            "answers",
            "cited_pass",
            "shuffled_pass",
            "pass_rate_gap"
        ])

        writer.writerows(threshold_rows(scores))

    print(f"Evaluated {len(scores)} answers.")
    print(f"Results saved to {output_file}")
