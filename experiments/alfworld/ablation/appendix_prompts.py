"""Render the Appendix A.1.6 local B1/B2 prompt for an observed ALFWorld state."""
import argparse
import json
from pathlib import Path

from clear_ablation_core import ObservableState, digest, generation_prompt
from runtime import INPUTS, load_agent


def render(attempt, step, variant):
    agent = load_agent("P0")
    goal, kind = attempt["instruction"], attempt["kind"]
    state = ObservableState(goal, agent.parse_target_object_type(goal), agent.parse_target_receptacle(goal), kind)
    history = attempt["state_history"]
    positions = [i for i, row in enumerate(history) if row["step"] == step]
    if len(positions) != 1:
        raise ValueError(f"Expected one observed state at physical step {step}")
    for row in history[:positions[0] + 1]:
        state.update(row["action"], row["observation"], row["admissible"], row["step"])
    memory = agent.MemoryDB(str(INPUTS / "train_memory.jsonl"))
    entries = memory.retrieve(state.goal + " " + state.observation, state.kind, top_k=2)
    memories = [{"id": digest(entry), "entry": entry} for entry in entries]
    return generation_prompt(state, memories, {"observed_blocked": None}, state.independent_target(),
                             state.guards(), comparative=variant == "B2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, required=True, help="a full attempt_N.json containing state_history")
    parser.add_argument("--step", required=True, type=int, help="physical step in the attempt")
    parser.add_argument("--variant", choices=("B1", "B2"), required=True)
    args = parser.parse_args()
    print(render(json.loads(args.attempt.read_text()), args.step, args.variant))


if __name__ == "__main__":
    main()
