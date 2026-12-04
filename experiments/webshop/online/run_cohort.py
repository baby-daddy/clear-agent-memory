"""Run the released online adapter over the fixed 300-session sample once."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
from statistics import mean

from experience_recovery import MemoryStore
from react_webshop_api_run import load_env
from react_webshop_eval_runner import read_demonstrations, run_episode

ROOT = Path(__file__).resolve().parent


def write_task_csv(path, rows, protocol, run_id):
    model = protocol["model"]
    for name in ("Qwen3-max", "GPT-5-mini"):
        if re.fullmatch(re.escape(name) + r"(?:-\d{4}-\d{2}-\d{2})?", model, flags=re.I):
            model = name
            break
    method = {"full": "CLEAR", "baseline": "ReAct"}[protocol["mode"]]
    fields = ("environment", "model", "method", "shots", "run", "task_id", "task_type",
              "success", "reward", "api_calls", "tokens", "elapsed_seconds", "steps_or_turns")
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            budget = row["budget"]
            writer.writerow({
                "environment": "WebShop", "model": model, "method": method, "shots": 3,
                "run": run_id, "task_id": row["task_id"], "task_type": "",
                "success": int(row["full_success"]), "reward": row["reward"],
                "api_calls": budget["calls"],
                "tokens": "" if budget["estimated_calls"] else budget["reported_tokens"],
                "elapsed_seconds": row["elapsed_seconds"],
                "steps_or_turns": row["num_actions"] if row["full_success"] else "",
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "baseline"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory for this independent run")
    parser.add_argument("--demonstrations", type=Path, required=True)
    parser.add_argument("--train-memory", type=Path, help="Train-only initial bank for full mode")
    parser.add_argument("--max-calls", type=int, required=True)
    parser.add_argument("--token-budget", type=int, required=True)
    parser.add_argument("--max-completion-tokens", type=int, required=True)
    parser.add_argument("--recovery-cap", type=int, default=3, help="Recovery HTTP attempts including retries")
    args = parser.parse_args()
    if (args.mode == "full") != bool(args.train_memory):
        parser.error("Supply --train-memory only with --mode full")
    if min(args.max_calls, args.token_budget, args.max_completion_tokens) < 1 or args.recovery_cap < 0:
        parser.error("Positive model budgets and nonnegative recovery cap required")
    load_env()
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY for live runs")
    demo = read_demonstrations(args.demonstrations)
    if args.train_memory:
        records = MemoryStore.load(args.train_memory).records
        if not records or any(r["split"] != "train" for r in records):
            parser.error("Full mode requires a nonempty train-only initial bank")
    sessions_file = ROOT / "sessions.json"
    sessions = json.loads(sessions_file.read_text(encoding="utf-8"))
    if len(sessions) != len(set(sessions)) or len(sessions) != 300:
        parser.error("Expected the fixed 300 unique session IDs")
    args.out.mkdir(parents=True, exist_ok=False)
    memory_path = args.out / "memory.json"
    if args.train_memory:
        shutil.copyfile(args.train_memory, memory_path)
    protocol = {
        "model": os.environ.get("OPENAI_MODEL", "gpt-5-mini"), "mode": args.mode,
        "max_steps": 50, "progress_window": 4, "max_calls": args.max_calls,
        "token_budget": args.token_budget, "max_completion_tokens": args.max_completion_tokens,
        "recovery_http_cap": args.recovery_cap,
        "sessions_sha256": sha256(sessions_file.read_bytes()).hexdigest(),
        "demonstrations_sha256": sha256(demo.encode()).hexdigest(),
        "initial_memory_sha256": sha256(memory_path.read_bytes()).hexdigest() if args.train_memory else None,
    }
    (args.out / "config.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    rows = []
    for session in sessions:
        row = run_episode(session, args.out / "episodes", mode=args.mode, max_steps=50,
                          max_calls=args.max_calls, token_budget=args.token_budget,
                          max_completion_tokens=args.max_completion_tokens, progress_window=4,
                          recovery_cap=args.recovery_cap, demonstration=demo,
                          auto_memory=args.mode == "full", memory_output=memory_path, quiet=True)
        if row["termination"] == "error" or row["memory_write"]["status"] == "error":
            raise RuntimeError(f"Episode {session} failed; see the partial run in {args.out}")
        task = {key: row[key] for key in ("full_success", "reward", "budget", "elapsed_seconds", "num_actions")}
        rows.append({"task_id": session, **task})
        print(f"{len(rows)}/{len(sessions)} {session}", flush=True)
    successful = [row for row in rows if row["full_success"]]
    estimates = sum(row["budget"]["estimated_calls"] for row in rows)
    result = {
        "tasks": len(rows), "success_rate": len(successful) / len(rows), "mean_reward": mean(r["reward"] for r in rows),
        "mean_api_calls": mean(r["budget"]["calls"] for r in rows), "estimated_usage_calls": estimates,
        "mean_reported_tokens": None if estimates else mean(r["budget"]["reported_tokens"] for r in rows),
        "mean_charged_tokens_including_estimates": mean(r["budget"]["charged_tokens"] for r in rows),
        "mean_seconds": mean(r["elapsed_seconds"] for r in rows),
        "mean_successful_steps": mean(r["num_actions"] for r in successful) if successful else None,
    }
    write_task_csv(args.out / "tasks.csv", rows, protocol, args.out.resolve().name)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
