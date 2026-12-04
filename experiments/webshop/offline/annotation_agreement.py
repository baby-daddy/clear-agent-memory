"""Recompute the §4.6 inter-rater agreement and references from the two returned ratings."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

LABELS = ("implicit_stall", "productive", "explicit_failure", "uncertain")
DEFAULT_RATINGS = Path(__file__).resolve().parent / "data" / "rater_labels.csv"


def score(ratings):
    references = {}
    pairs = Counter()
    with ratings.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = {"session", "rater_a", "rater_b", "adjudicated_label"}
        if not fields.issubset(reader.fieldnames or ()):
            raise ValueError("Expected columns: " + ", ".join(sorted(fields)))
        for line, row in enumerate(reader, 2):
            session = row["session"]
            a, b, review = row["rater_a"], row["rater_b"], row["adjudicated_label"]
            if not session or session in references or a not in LABELS or b not in LABELS:
                raise ValueError(f"Invalid ID, duplicate ID or unknown label on line {line}")
            if (a == b and review != "") or (a != b and review not in LABELS):
                raise ValueError(f"Only disagreements require an adjudicated label (line {line})")
            references[session] = a if a == b else review
            pairs[a, b] += 1

    n = len(references)
    if n == 0:
        raise ValueError("Expected at least one paired rating")
    agree = sum(pairs[label, label] for label in LABELS)
    # For nominal kappa, expected agreement uses the two raters' own marginals.
    counts_a = {a: sum(pairs[a, b] for b in LABELS) for a in LABELS}
    counts_b = {b: sum(pairs[a, b] for a in LABELS) for b in LABELS}
    expected = sum(counts_a[label] * counts_b[label] for label in LABELS)
    denominator = n * n - expected
    kappa = (agree * n - expected) / denominator if denominator else None
    counts = Counter(references.values())
    return {
        "sessions": n,
        "agreements": agree,
        "adjudicated_disagreements": n - agree,
        "agreement_percent": 100 * agree / n,
        "cohen_kappa": kappa,
        "final_reference_counts": {label: counts[label] for label in LABELS},
    }, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, default=DEFAULT_RATINGS)
    parser.add_argument("--write-references", type=Path, help="New CSV for the tables command")
    args = parser.parse_args()
    summary, references = score(args.ratings)
    if args.write_references:
        args.write_references.parent.mkdir(parents=True, exist_ok=True)
        with args.write_references.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("session", "label"))
            writer.writerows(references.items())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
