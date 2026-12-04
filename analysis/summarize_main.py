"""Calculate Tables 3–9 from complete, normalized per-task results."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from paper_tables import ENVIRONMENTS, MEAN_FIELDS, METHODS, MODELS, TASK_COUNTS, TASK_TYPES, write_table


def number(value, column, *, integer=False, maximum=None):
    x = int(value) if integer else float(value)
    if not isfinite(x) or x < 0 or (maximum is not None and x > maximum):
        raise ValueError(f"{column} is outside its allowed range")
    return x


def read_results(path):
    cells = defaultdict(lambda: defaultdict(dict))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"environment", "model", "method", "shots", "run", "task_id", "task_type",
                    "success", "reward", "api_calls", "tokens", "elapsed_seconds", "steps_or_turns"}
        if missing := required - set(reader.fieldnames or []):
            raise ValueError(f"Missing columns: {sorted(missing)}")
        for line, row in enumerate(reader, 2):
            env, model, method = (row[k] for k in ("environment", "model", "method"))
            shots, run, task = row["shots"], row["run"].strip(), row["task_id"].strip()
            try:
                if env not in ENVIRONMENTS or model not in MODELS or method not in METHODS:
                    raise ValueError("unknown environment, model or method")
                if shots not in (("0", "3") if env == "ALFWorld" else ("3",)):
                    raise ValueError("shots must match the environment's paper setting")
                if not run or not task:
                    raise ValueError("missing run or task ID")
                group = cells[env, model, method, shots][run]
                if task in group:
                    raise ValueError(f"duplicate task {task!r} within this run")
                item = {"success": number(row["success"], "success", integer=True, maximum=1)}
                if shots == "3":
                    item["reward"] = number(row["reward"], "reward", maximum=1)
                    if env == "WebShop" and item["success"] != (item["reward"] == 1):
                        raise ValueError("WebShop success requires a reward of 1")
                    for k in ("api_calls", "tokens", "elapsed_seconds"):
                        item[k] = number(row[k], k, integer=k != "elapsed_seconds")
                    if item["success"] or env == "InterCodeSQL":
                        item["steps_or_turns"] = number(row["steps_or_turns"], "steps_or_turns", integer=True)
                    if env == "ALFWorld" and model == "Qwen3-max":
                        if row["task_type"] not in TASK_TYPES:
                            raise ValueError(f"unknown ALFWorld category {row['task_type']!r}")
                        item["task_type"] = row["task_type"]
                group[task] = item
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"Input row {line}: {exc}") from exc
    return cells


def summarize(cells):
    tables = defaultdict(list)
    reference_tasks = {}
    reference_types = {}
    for env, model, method in product(ENVIRONMENTS, MODELS, METHODS):
        for shots in (("0", "3") if env == "ALFWorld" else ("3",)):
            key = env, model, method, shots
            runs = cells.get(key, {})
            if len(runs) != 5:
                raise ValueError(f"Expected five independent runs for {key}, got {len(runs)}")
            metrics = defaultdict(list)
            for run, tasks in runs.items():
                ids = frozenset(tasks)
                if len(ids) != TASK_COUNTS[env] or ids != reference_tasks.setdefault(env, ids):
                    raise ValueError(f"Task IDs or count differ from the fixed sample in {key}, run {run}")
                outcomes = list(tasks.values())
                metrics["success"].append(100 * mean(r["success"] for r in outcomes))
                if shots == "0":
                    continue
                for k in ("reward", "api_calls", "tokens", "elapsed_seconds"):
                    metrics[k].append(mean(r[k] for r in outcomes))
                counts = [r["steps_or_turns"] for r in outcomes if "steps_or_turns" in r]
                if not counts:
                    raise ValueError(f"Successful-task step average is undefined in {key}, run {run}")
                metrics["steps_or_turns"].append(mean(counts))
                if (env, model) == ("ALFWorld", "Qwen3-max"):
                    labels = {task: row["task_type"] for task, row in tasks.items()}
                    if reference_types and labels != reference_types:
                        raise ValueError(f"Task categories differ across runs in {key}, run {run}")
                    reference_types = labels
                    for kind in TASK_TYPES:
                        successes = [r["success"] for r in outcomes if r["task_type"] == kind]
                        if not successes:
                            raise ValueError(f"Missing task category {kind} in {key}, run {run}")
                        metrics[kind].append(100 * mean(successes))
            rates = metrics["success"]
            tables[4 if shots == "0" else 3].append((env, model, method, mean(rates), stdev(rates)))
            if shots == "0":
                continue
            scores = metrics["reward"]
            tables[5].append((env, model, method, mean(scores), stdev(scores)))
            costs = [mean(metrics[k]) for k in ("api_calls", "tokens", "elapsed_seconds", "steps_or_turns")]
            tables[7 + ENVIRONMENTS.index(env)].append((env, model, method, *costs))
            if (env, model) == ("ALFWorld", "Qwen3-max"):
                for kind in (*TASK_TYPES, "Overall"):
                    values = rates if kind == "Overall" else metrics[kind]
                    tables[6].append((kind, method, mean(values), stdev(values)))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.resolve() == Path(__file__).resolve().parent / "reported":
        parser.error("Choose another output directory to preserve the manuscript transcription.")
    tables = summarize(read_results(args.tasks))
    args.out.mkdir(parents=True, exist_ok=True)
    for n, rows in sorted(tables.items()):
        if n in (3, 4, 5):
            fields = MEAN_FIELDS
        elif n == 6:
            fields = ("task_type", "method", "mean", "sd")
        else:
            length = "turns_all_tasks" if n == 9 else "steps_successful_tasks"
            fields = ("environment", "model", "method", "api_calls", "tokens", "elapsed_seconds", length)
        write_table(args.out / f"table{n}.csv", fields, rows)


if __name__ == "__main__":
    main()
