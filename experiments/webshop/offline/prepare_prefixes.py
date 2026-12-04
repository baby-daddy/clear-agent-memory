"""Rebuild the fixed WebShop detector inputs from the original episode JSONs."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

PAPER_COHORT = Path(__file__).resolve().parent / "data" / "cohort.csv"
VISIBLE = ("page_type", "query_string", "page_num", "asin", "subpage", "options",
           "instruction", "asins", "products", "option_types", "clickables",
           "content_text", "observation", "total_results", "search_page_size")
TERMINAL = re.compile(r"Your\s+score\s*\(\s*min\s+0(?:\.0)?\s*,\s*max\s+1(?:\.0)?\s*\)", re.I)
CONSTRAINT_FIELDS = ("id", "kind", "value", "source_quote", "group", "polarity", "operator", "ambiguous")


class IneligiblePrefix(ValueError):
    """An episode lacks the eligible window required for the analysis."""


def select_end(steps, window, limit):
    if window == "late":
        # The archived collection retained the last eligible environment action
        # from step 8 onward, within a 50-interaction episode.
        eligible = [i for i, s in enumerate(steps) if 8 <= s["step"] <= limit and not s["done"]
                    and not s["action"].startswith("think[") and s["action"] != "reset"]
    elif window == "checkpoint":
        eligible = []
        for i, s in enumerate(steps):
            if s["step"] > limit or s.get("done") is True or s["state"].get("page_type") == "end":
                break
            action = s["action"].strip()
            if s["step"] > 0 and action != "reset" and not action.startswith("reset["):
                eligible.append(i)
    else:
        raise ValueError(f"Unknown window type: {window}")
    if not eligible:
        raise IneligiblePrefix("No eligible endpoint")
    return eligible[-1]


def visible_case(episode, row):
    session = row["session"]
    if episode.get("session") != session:
        raise ValueError(f"Wrong session in episode for {session}")
    if "model" in row and episode.get("model") != row["model"]:
        raise ValueError(f"{session}: recorded model differs from the paper cohort")
    steps = episode["steps"]
    end = select_end(steps, row["window"], int(row["limit"]))
    end_step = steps[end]["step"]
    if "end_step" in row and end_step != int(row["end_step"]):
        raise ValueError(f"{session}: selected endpoint differs from the published cohort")
    prefix = []
    instruction = ""
    previous = -1
    for step in steps[:end + 1]:
        index, state = step["step"], step["state"]
        if type(index) is not int or index <= previous:
            raise ValueError(f"{session}: non-increasing interaction numbers")
        previous = index
        if step.get("done") or state.get("page_type") in ("end", "done") or any(
            TERMINAL.search(str(text or "")) for text in (step.get("observation"), state.get("observation"))
        ):
            raise ValueError(f"{session}: terminal feedback before the annotation endpoint")
        visible_instruction = state.get("instruction")
        if visible_instruction:
            if instruction and visible_instruction != instruction:
                raise ValueError(f"{session}: instruction changed within the visible prefix")
            instruction = visible_instruction
        observation = step.get("observation", "")
        error = step.get("error") or ""
        if error and (not step.get("invalid") or error not in observation):
            raise ValueError(f"{session}: error text is outside the visible environment feedback")
        prefix.append({"step": index, "action": step["action"], "observation": observation, "error": error,
                       "invalid": step.get("invalid", False),
                       "state": {k: state[k] for k in VISIBLE if k in state}})
    if not instruction or len(prefix) < 3 or any(
            p["step"] == 0 or p["action"].strip().lower().startswith("reset") for p in prefix[-3:]):
        raise IneligiblePrefix(f"{session}: instruction or three-interaction target window missing")
    # Retain reset for tracker initialization. It is outside the annotation window.
    source = episode["task_spec"]
    if source.get("instruction", instruction) != instruction:
        raise ValueError(f"{session}: extracted task specification belongs to another instruction")
    task_spec = {"instruction": instruction, "constraints": [
        {k: c[k] for k in CONSTRAINT_FIELDS if k in c} for c in source["constraints"]]}
    return {"session": session, "end_step": end_step, "instruction": instruction,
            "task_spec": task_spec, "steps": prefix}


def fingerprint(case):
    canonical = json.dumps(case, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def export(episode_dirs, destination):
    with PAPER_COHORT.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    sessions = [r["session"] for r in rows]
    if len(sessions) != 678 or len(set(sessions)) != len(sessions):
        raise ValueError("Expected 678 distinct sessions in the paper cohort")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        working = Path(temp) / "prefixes.jsonl"
        working.touch(mode=0o600, exist_ok=False)
        with working.open("w", encoding="utf-8") as output:
            for row in rows:
                session = row["session"]
                paths = [d / f"{session}.json" for d in episode_dirs if (d / f"{session}.json").is_file()]
                if len(paths) != 1:
                    raise ValueError(f"Expected exactly one episode for {session}; found {len(paths)}")
                case = visible_case(json.loads(paths[0].read_text(encoding="utf-8")), row)
                if fingerprint(case) != row["prefix_sha256"]:
                    raise ValueError(f"{session}: the visible prefix or task specification differs from the paper input")
                output.write(json.dumps(case, ensure_ascii=False, separators=(",", ":")) + "\n")
        destination.hardlink_to(working)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, nargs="+", required=True,
                        help="Directories containing the paper's original fixed_<id>.json episodes")
    parser.add_argument("--out", type=Path, required=True, help="New local JSONL file containing visible prefixes")
    args = parser.parse_args()
    try:
        export(args.episodes, args.out)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Wrote 678 verified visible prefixes to {args.out}")


if __name__ == "__main__":
    main()
