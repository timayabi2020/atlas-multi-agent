import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import workflow_branching_demo as demo


class ForkWorkflowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        database = patch.object(demo, "DB_PATH", str(Path(directory.name) / "branching.db"))
        database.start()
        self.addCleanup(database.stop)
        demo.execute_workflow("thread-a", 5)
        self.history = demo.retrieve_history("thread-a")
        self.original = next(
            snapshot for snapshot in self.history if snapshot.next == ("multiply",)
        )
        self.checkpoint_id = self.original.config["configurable"]["checkpoint_id"]

    def test_creates_modified_checkpoint_without_running_nodes_or_changing_original(self):
        with patch("builtins.print") as print_message:
            config = demo.fork_workflow("thread-a", self.checkpoint_id, 100)
        print_message.assert_not_called()
        self.assertEqual(config["configurable"]["thread_id"], "thread-a")
        fork_id = config["configurable"]["checkpoint_id"]
        self.assertNotEqual(fork_id, self.checkpoint_id)

        fork = demo.retrieve_checkpoint("thread-a", fork_id)
        self.assertEqual(fork.values, {"number": 100})
        self.assertEqual(fork.next, ("multiply",))
        self.assertEqual(
            fork.parent_config["configurable"]["checkpoint_id"],
            self.checkpoint_id,
        )
        original = demo.retrieve_checkpoint("thread-a", self.checkpoint_id)
        self.assertEqual(original.values, {"number": 15})

        with patch("builtins.print") as print_message:
            result = demo.replay_workflow("thread-a", fork_id)
        self.assertEqual(result, {"number": 200})
        print_message.assert_called_once_with("Multiplying node executing")
        original_final_id = self.history[0].config["configurable"]["checkpoint_id"]
        self.assertEqual(
            demo.retrieve_checkpoint("thread-a", original_final_id).values,
            {"number": 30},
        )

    def test_missing_checkpoint_raises_without_creating_a_fork(self):
        with self.assertRaisesRegex(ValueError, "was not found"):
            demo.fork_workflow("thread-a", "missing-checkpoint", 100)
        self.assertEqual(
            len(demo.retrieve_history("thread-a")),
            len(self.history),
        )

    def test_checkpoint_from_another_thread_cannot_be_forked(self):
        with self.assertRaisesRegex(ValueError, "was not found"):
            demo.fork_workflow("thread-b", self.checkpoint_id, 100)
        self.assertEqual(demo.retrieve_history("thread-b"), [])


if __name__ == "__main__":
    unittest.main()
