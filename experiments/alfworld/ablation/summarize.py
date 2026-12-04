"""Aggregate completed episodes from a new single-run directory into Tables 11–13."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from run import GROUPS, inventory, require
from runtime import CONFIGS, read_jsonl, write_csv


def candidate_counts(path, row):
    events_file = path.parent / f"attempt_{row['attempt']}.events.jsonl"
    require(events_file.is_file() or row["physical_steps"] == row["recovery_attempts"] == 0,
            f"Missing selected events: {events_file}")
    attempts = {}
    physical = 0
    for e in read_jsonl(events_file):
        require(all(e[k] == row[k] for k in ("config_id", "run_id", "task_id")), f"Mixed events: {events_file}")
        kind = e["type"]
        if kind == "state":
            physical += 1
        elif kind == "attempt":
            number = e["attempt_number"]
            require(number not in attempts, f"Duplicate candidate attempt: {events_file}")
            attempts[number] = "no_candidate"
        elif kind in ("activation", "rejection"):
            number = e["attempt_number"]
            require(attempts.get(number) == "no_candidate", f"Orphan or duplicate decision: {events_file}")
            attempts[number] = kind
    require(physical == row["physical_steps"] and len(attempts) == row["recovery_attempts"],
            f"Incomplete selected events: {events_file}")
    return Counter(attempts.values())


def aggregate(source):
    tasks, _ = inventory()
    require((source / "run_manifest.json").is_file(), "Expected an ablation output with run_manifest.json")
    by_group = {g: {} for g in GROUPS}
    events = {g: Counter() for g in CONFIGS}
    for path in sorted((source / "formal").glob("*/run_*/tasks/*/result.json")):
        row = json.loads(path.read_text())
        i, g = row["index"], row["config_id"]
        require(g in GROUPS and i in tasks and path.parent == source / "formal" / g / "run_1" / "tasks" / f"{i:03d}",
                f"Unexpected result path or group: {path}")
        require(row["run_id"] == 1 and row["task_id"] == tasks[i]["task_id"] and not row["infra_error"]
                and i not in by_group[g] and type(row["success"]) is bool, f"Invalid selected result: {path}")
        by_group[g][i] = row
        if g in events:
            counts = candidate_counts(path, row)
            events[g].update(counts)
            events[g]["tasks_intervened"] += bool(sum(counts.values()))
    require(any(by_group.values()), "No completed results found")
    overall, per_kind, candidates = [], [], []
    for group, indexed in by_group.items():
        rows = list(indexed.values())
        complete = len(rows) == len(tasks)
        wins = [r for r in rows if r["success"]]
        costs = [r["all_attempt_tokens"] for r in rows]
        overall.append(dict(config_id=group, expected=len(tasks), observed=len(rows), successes_observed=len(wins),
                            success_rate_percent=100 * len(wins) / len(tasks) if complete else None,
                            mean_steps_successful=statistics.mean(r["physical_steps"] for r in wins) if complete and wins else None,
                            mean_interactions_all=statistics.mean(r["total_interactions"] for r in rows) if complete else None,
                            mean_selected_tokens=statistics.mean(r["total_tokens"] for r in rows) if complete else None,
                            mean_all_attempt_tokens=statistics.mean(costs) if complete and None not in costs else None,
                            observed_tasks_with_unknown_all_attempt_tokens=costs.count(None)))
        for kind in sorted({t["kind"] for t in tasks.values()}):
            indices = {i for i, t in tasks.items() if t["kind"] == kind}
            observed = indices & indexed.keys()
            successes = sum(indexed[i]["success"] for i in observed)
            per_kind.append(dict(config_id=group, kind=kind, expected=len(indices), observed=len(observed),
                                 successes_observed=successes,
                                 success_rate_percent=100 * successes / len(indices) if observed == indices else None))
        if group in events:
            counts = events[group]
            attempts = sum(counts[k] for k in ("activation", "rejection", "no_candidate"))
            candidates.append(dict(config_id=group, expected=len(tasks), observed=len(rows), complete=complete,
                                   tasks_intervened=counts["tasks_intervened"], generation_attempts=attempts,
                                   activations=counts["activation"], rejections=counts["rejection"],
                                   attempts_without_disposition=counts["no_candidate"]))
    return overall, per_kind, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for the three CSV files")
    args = parser.parse_args()
    overall, per_kind, candidates = aggregate(args.run.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    for filename, rows in (("table11_cost_and_success.csv", overall),
                           ("table12_task_types.csv", per_kind),
                           ("table13_candidate_events.csv", candidates)):
        write_csv(args.output / filename, rows)
    print(f"Wrote three summaries to {args.output}")


if __name__ == "__main__":
    main()
