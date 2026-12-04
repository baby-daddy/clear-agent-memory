"""Regenerate WebShop stall diagnoses or tabulate the two paper tables."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory

from evidence_protection import diagnose
from history_controls import detect
from prepare_prefixes import VISIBLE
from semantic_progress import TaskSpec
from verification_progress import VerificationEvidenceTracker

DATA = Path(__file__).resolve().parent / "data"
LABELS = ("implicit_stall", "productive", "explicit_failure", "uncertain")
CONTROLS = ("execution_error", "action_repeat", "observation_repeat",
            "history_action_repeat", "history_state_repeat")
FIELDS = ("session", "end_step", "prediction", *CONTROLS)


def local_rules(prefix):
    observed, last = [], ""
    for step in prefix:
        if step["state"].get("observation"):
            last = step["state"]["observation"]
        elif not step["action"].startswith("think["):
            last = step["observation"]
        observed.append(" ".join(last.split()))
    tail = prefix[-3:]
    actions = [step["action"].strip() for step in tail]
    return {
        "execution_error": any(step["invalid"] for step in tail),
        "action_repeat": len(set(actions)) < 3,
        "observation_repeat": len(set(observed[-3:])) < 3,
    }


def predict(case):
    task = TaskSpec.from_dict(case["task_spec"], case["instruction"])
    tracker = VerificationEvidenceTracker(task)
    history = []
    for step in case["steps"]:
        state = {k: step["state"][k] for k in VISIBLE if k in step["state"]}
        invalid = step.get("invalid", False)
        progress = tracker.observe(state, step["step"], invalid, action=step["action"])
        history.append({
            "step": step["step"], "action": step["action"], "invalid": invalid,
            "state": state, "observation": step.get("observation", ""),
            "progress": progress.to_dict(),
        })
    if not history or history[-1]["step"] != case["end_step"]:
        raise ValueError("Prefix must end at the declared checkpoint")
    if len(history) < 3 or any(row["step"] == 0 or row["action"].startswith("reset") for row in history[-3:]):
        raise ValueError("The target window requires three interactions")
    result, _ = diagnose(history, case["task_spec"], case["instruction"], window=3)
    alarms = local_rules(history) | detect(history, windows=(3,))["windows"]["3"]
    return {"session": case["session"], "end_step": case["end_step"], "prediction": result.label,
            **{key: int(alarms[key]) for key in CONTROLS}}


def predict_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with TemporaryDirectory(dir=destination.parent) as tmp:
        working = Path(tmp) / "decisions.csv"
        with source.open(encoding="utf-8") as inp, working.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            for i, line in enumerate(inp, 1):
                try:
                    row = predict(json.loads(line))
                    if not row["session"] or row["session"] in seen:
                        raise ValueError("Missing or duplicate session ID")
                    seen.add(row["session"])
                    writer.writerow(row)
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError(f"Invalid case on line {i}: {exc}") from exc
        if not seen:
            raise ValueError("Expected at least one prefix")
        # Publish the complete file without replacing an existing result.
        destination.hardlink_to(working)


def keyed_csv(path, fields):
    rows = {}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError(f"Required columns missing from {path.name}")
        for row in reader:
            if not row["session"] or row["session"] in rows:
                raise ValueError(f"Missing or duplicate session in {path.name}")
            rows[row["session"]] = row
    return rows


def proportion(k, n):
    if not n:
        return [k, n, "", "", ""]
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [k, n, *(f"{100 * value:.2f}" for value in (p, max(0, center - half), min(1, center + half)))]


def write_implicit_metrics(path, counts, totals):
    # The paper excludes human-uncertain references. An uncertain prediction
    # on a human-confirmed stall still counts among the missed stalls.
    positive = "implicit_stall"
    tp = counts[positive, positive]
    fp = counts["productive", positive] + counts["explicit_failure", positive]
    fn = totals[positive] - tp
    confirmed = sum(totals.values()) - totals["uncertain"]

    def pct(numerator, denominator):
        return f"{100 * numerator / denominator:.2f}" if denominator else ""

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("confirmed_references", "excluded_uncertain_references", "tp", "fp", "fn",
                         "precision_pct", "recall_pct", "f1_pct"))
        writer.writerow((confirmed, totals["uncertain"], tp, fp, fn, pct(tp, tp + fp),
                         pct(tp, tp + fn), pct(2 * tp, 2 * tp + fp + fn)))


def tables(decisions, labels, destination):
    predictions = keyed_csv(decisions, FIELDS)
    references = keyed_csv(labels, ("session", "label"))
    if not predictions or predictions.keys() != references.keys():
        raise ValueError("Decisions and references must cover the same nonempty set of sessions")
    counts = Counter()
    alarms = Counter()
    totals = Counter()
    for session, row in predictions.items():
        gold, label = references[session]["label"], row["prediction"]
        if gold not in LABELS or label not in LABELS or any(row[m] not in {"0", "1"} for m in CONTROLS):
            raise ValueError(f"Invalid class or alarm in {session}")
        counts[gold, label] += 1
        totals[gold] += 1
        for method in CONTROLS:
            alarms[gold, method] += int(row[method])
        alarms[gold, "CLEAR"] += label == "implicit_stall"
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "table14.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["method", "detected", "implicit_n", "recall_pct", "recall_low", "recall_high",
                      "false_alarms", "productive_n", "false_alarm_pct", "false_alarm_low", "false_alarm_high"])
        for method in (*CONTROLS, "CLEAR"):
            out.writerow([method, *proportion(alarms["implicit_stall", method], totals["implicit_stall"]),
                          *proportion(alarms["productive", method], totals["productive"])])
    with (destination / "table15.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["reference", *LABELS, "total"])
        for gold in LABELS:
            out.writerow([gold, *(counts[gold, label] for label in LABELS), totals[gold]])
        out.writerow(["total", *(sum(counts[gold, label] for gold in LABELS) for label in LABELS), sum(totals.values())])
    write_implicit_metrics(destination / "clear_metrics.csv", counts, totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    tab = subs.add_parser("tables", help="Write Tables 14, 15 and the implicit-stall metrics from decisions and labels")
    tab.add_argument("--decisions", type=Path, default=DATA / "decisions.csv")
    tab.add_argument("--labels", type=Path, default=DATA / "reference_labels.csv")
    tab.add_argument("--out", type=Path, required=True, help="A new output directory")
    pred = subs.add_parser("predict", help="Classify each supplied visible prefix without reference labels")
    pred.add_argument("--prefixes", type=Path, required=True)
    pred.add_argument("--out", type=Path, required=True, help="A new CSV file")
    args = parser.parse_args()
    if args.command == "tables":
        tables(args.decisions, args.labels, args.out)
    else:
        predict_file(args.prefixes, args.out)


if __name__ == "__main__":
    main()
