"""Collect one new WebShop episode and its eligible visible prefix for Section 4.6."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from prepare_prefixes import IneligiblePrefix, visible_case

ONLINE = Path(__file__).resolve().parent.parent / "online"
TRAIN_BANK_SHA256 = "ebe09901c67aab62248ef69cd4dceada3d60844c96d6841749913ed69b326d9f"


def write_prefix(result, window, limit, output):
    if result["termination"] == "error" or not result.get("task_spec"):
        raise RuntimeError(f"Episode ineligible after a technical failure ({result['error_kind']})")
    try:
        case = visible_case(result, {"session": result["session"], "window": window, "limit": limit})
    except IneligiblePrefix as exc:
        return {"eligible": False, "reason": str(exc)}
    with output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(case, ensure_ascii=False) + "\n")
    return {"eligible": True, "end_step": case["end_step"], "prefix_file": output.name}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, choices=("late", "checkpoint"),
                        help="late: Qwen3-max, 50 steps; checkpoint: GPT-5-mini, specified step limit")
    parser.add_argument("--checkpoint", type=int, choices=(12, 24, 36, 48),
                        help="Interaction budget for the checkpoint protocol")
    parser.add_argument("--session", required=True, help="WebShop fixed task ID, e.g. fixed_6511")
    parser.add_argument("--out", type=Path, required=True, help="New directory for one collection")
    parser.add_argument("--train-memory", type=Path,
                        help="Verify the original frozen 32-segment bank if available")
    args = parser.parse_args(argv)
    if (args.protocol == "checkpoint") != (args.checkpoint is not None):
        parser.error("Supply --checkpoint only for the checkpoint protocol, where it is required")
    if not re.fullmatch(r"fixed_\d+", args.session):
        parser.error("Expected a session of the form fixed_<nonnegative integer>")

    # Import the online actor and its own tracker. The offline predictor uses a
    # separately frozen tracker in a different Python process.
    sys.path.insert(0, str(ONLINE))
    from experience_recovery import MemoryStore
    from llm_client import Budget, ChatClient, RetryPolicy
    from react_webshop_api_run import load_env
    from react_webshop_eval_runner import run_episode

    load_env()
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY for this live model run")
    limit = 50 if args.protocol == "late" else args.checkpoint
    model = "qwen3-max-2026-01-23" if args.protocol == "late" else "gpt-5-mini"
    os.environ["OPENAI_MODEL"] = model
    if args.protocol == "late":
        os.environ["OPENAI_TEMPERATURE"] = "0"
    else:
        os.environ.pop("OPENAI_TEMPERATURE", None)
    memory = MemoryStore.load(args.train_memory) if args.train_memory else None
    if memory is not None and (memory.digest != TRAIN_BANK_SHA256 or len(memory.records) != 32):
        parser.error("The supplied bank differs from the original frozen 32-segment training bank")

    args.out.mkdir(parents=True, exist_ok=False)
    client = ChatClient(Budget(100, 250000), retry_policy=RetryPolicy(max_attempts=2))
    result = run_episode(args.session, args.out / "episodes", collection_mode=True, mode="full",
                         memory=memory, client=client, max_steps=limit, max_calls=100,
                         token_budget=250000, max_completion_tokens=4096, progress_window=3,
                         deadline_token_fraction=0, deadline_stall_steps=0,
                         recovery_cap=2, replan_cap=2, auto_memory=False, quiet=True)
    status = write_prefix(result, args.protocol, limit, args.out / "prefix.jsonl")
    details = {"session": args.session, "protocol": args.protocol, "requested_model": model,
               "temperature": 0 if args.protocol == "late" else None,
               "interaction_limit": limit, "original_memory_verified": memory is not None,
               "termination": result["termination"], **status}
    (args.out / "collection.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(details))


if __name__ == "__main__":
    main()
