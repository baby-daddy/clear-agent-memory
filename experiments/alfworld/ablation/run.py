"""Run the manuscript's ALFWorld single-run schedule, or check its inputs offline."""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

from runtime import CONFIGS, HERE, INPUTS, PAPER, PROTOCOL, episode, write_json


GROUPS = tuple(CONFIGS) + tuple(PAPER)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    tasks = json.loads((INPUTS / "tasks.json").read_text())
    by_index = {t["index"]: t for t in tasks}
    with (INPUTS / "schedule.csv").open(encoding="utf-8-sig", newline="") as f:
        schedule = list(csv.DictReader(f))
    require(len(by_index) == len(tasks) == len({t["task_id"] for t in tasks}) == 134,
            "Expected 134 distinct ALFWorld tasks")
    require(set(by_index) == set(range(1, 135)), "Unexpected task numbering")
    require(CONFIGS == PROTOCOL["configurations"], "P settings differ from the stored protocol")
    expected = {(i, g) for i in by_index for g in GROUPS}
    actual = set()
    for ordinal, row in enumerate(schedule, 1):
        index = int(row["index"])
        require(row["task_id"] == by_index[index]["task_id"] and int(row["ordinal"]) == ordinal,
                "Schedule task identity or ordering changed")
        require(row["run_id"] == "1" and row["environment_seed"] == "1401", "Run/seed mismatch")
        actual.add((index, row["config_id"]))
    require(len(schedule) == len(expected) and actual == expected, "Incomplete or duplicated schedule")
    shots = json.loads((INPUTS / "fewshot.json").read_text())["examples"]
    memory = [json.loads(line) for line in (INPUTS / "train_memory.jsonl").read_text().splitlines()]
    require(len(shots) == 6 and all(len(v) == 3 for v in shots.values()), "Expected six sets of three examples")
    require(len(memory) == 95 and all(x["source_split"] == "train" and x["success"] for x in memory),
            "Training memory provenance mismatch")
    require(all(x in memory for examples in shots.values() for x in examples), "Unknown few-shot example")
    return by_index, schedule


def game_paths(data_root, tasks):
    root = Path(data_root).expanduser().resolve()
    for suffix in ("logic/alfred.pddl", "logic/alfred.twl2"):
        require((root / suffix).is_file(), f"Missing {suffix} under ALFWORLD_DATA")
    for task in tasks:
        path = root / task["gamefile"]
        require(path.is_file(), f"Missing game file: {path}")
        require(sha256(path) == task["game_sha256"], f"Game differs from the frozen task: {task['task_id']}")
        task["gamefile"] = str(path)
    return root


def fingerprint():
    base = HERE.parent
    files = [p for folder in (INPUTS, HERE / "agents", base / "assets")
             for p in folder.iterdir() if p.is_file()]
    files.extend((HERE / "runtime.py", HERE / "clear_ablation_core.py", HERE / "run.py", base / "lcr_recovery.py"))
    return {str(p.relative_to(base)): sha256(p) for p in sorted(files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="check the shipped task list, configurations and schedule")
    run = sub.add_parser("run", help="run selected schedule entries using an external model and ALFWorld")
    for command in (check, run):
        command.add_argument("--data-root", type=Path, help="ALFWorld data directory containing json_2.1.1/ and logic/")
    run.add_argument("--output", required=True, type=Path, help="new or matching run directory")
    run.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    run.add_argument("--task-index", nargs="+", type=int, help="subset of fixed 1-based task indices")
    args = parser.parse_args()
    tasks, schedule = inventory()
    if args.command == "check":
        if args.data_root:
            game_paths(args.data_root, tasks.values())
        counts = dict(Counter(task["kind"] for task in tasks.values()))
        print(json.dumps({"tasks": len(tasks), "task_types": counts, "groups": GROUPS,
                          "scheduled_episodes": len(schedule), "training_examples": 18, "training_memories": 95,
                          "game_files_checked": bool(args.data_root)}, indent=2))
        return
    selected = set(args.task_index or tasks)
    require(selected <= tasks.keys(), "--task-index must be between 1 and 134")
    root = args.data_root or os.environ.get("ALFWORLD_DATA")
    require(root, "Set ALFWORLD_DATA or pass --data-root")
    root = game_paths(root, (tasks[index] for index in selected))
    require(os.environ.get("OPENAI_API_KEY"), "Set OPENAI_API_KEY to run an online episode")
    os.environ["ALFWORLD_DATA"] = str(root)
    os.environ["ALFWORLD_CONFIG"] = str(HERE.parent / "assets/base_config.yaml")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # A single writer owns results, including request ledgers, throughout this invocation.
    import fcntl
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another process is using this output directory") from None
        record = {"protocol": PROTOCOL, "files": fingerprint(),
                  "endpoint_hash": hashlib.sha256((os.environ.get("OPENAI_BASE_URL") or
                      "https://api.openai.com/v1").encode()).hexdigest()}
        manifest = output / "run_manifest.json"
        if manifest.exists():
            require(json.loads(manifest.read_text()) == record, "Use a new output directory for changed settings or files")
        else:
            require(all(p.name == ".run.lock" for p in output.iterdir()), "Choose an empty output directory")
            write_json(manifest, record)
        for row in schedule:
            index, group = int(row["index"]), row["config_id"]
            if index in selected and group in args.groups:
                result = episode(output, tasks[index], group, PROTOCOL["run_id"],
                                 budget=PROTOCOL["budget_tokens"], calls=PROTOCOL["request_limit"],
                                 framing=PROTOCOL["tokenizer_framing"])
                print(f"{group} task {index}/134: {result['termination']}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, ImportError) as exc:
        sys.exit(str(exc))
