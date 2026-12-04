"""The stall cohort keeps the actor's guards while disabling interventions."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experience_recovery import MemoryStore
from offline_demo import ScriptedClient, demo_components
from react_webshop_eval_runner import run_episode


class StallCollectionTests(unittest.TestCase):
    def test_stalled_and_invalid_actions_do_not_start_recovery(self):
        actions = ["search[cotton shirt]", "click[DEMO01]", "click[NOT_AVAILABLE]",
                   "click[blue]", "click[blue]", "click[blue]", "click[blue]",
                   "click[red]", "click[small]", "click[Buy Now]"]
        parts = demo_components()
        parts["client"] = ScriptedClient(actions)
        del parts["task_spec"]
        with tempfile.TemporaryDirectory() as directory, patch.object(
            MemoryStore, "retrieve", side_effect=AssertionError("retrieval during collection")
        ):
            res = run_episode("fixed_0", directory, collection_mode=True, mode="full",
                              max_steps=12, deadline_token_fraction=0, deadline_stall_steps=0,
                              memory_output=Path(directory) / "absent-memory.json", quiet=True, **parts)
            events = [json.loads(line) for line in Path(res["steps_path"]).read_text().splitlines()]
        self.assertTrue(res["full_success"])
        self.assertGreaterEqual(res["metrics"]["invalid_actions"], 1)
        self.assertEqual(res["collection_policy"], "continue")
        self.assertEqual(res["memory_write"]["status"], "disabled")
        self.assertEqual(res["metrics"]["recovery_calls"], 0)
        self.assertEqual(res["metrics"]["self_replan_calls"], 0)
        self.assertTrue(any(e["event"] == "task_spec" for e in events))
        self.assertTrue(any(e["event"] == "purchase_decision" for e in events))
        self.assertFalse(any(e["event"] in {"recovery_schedule", "memory_retrieval", "repair_generated"}
                             for e in events))
        self.assertTrue(all("progress" in s for s in res["steps"]))


if __name__ == "__main__":
    unittest.main()
