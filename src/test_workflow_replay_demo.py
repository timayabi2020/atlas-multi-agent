import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import workflow_replay_demo as demo


class ReplayWorkflowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        database = patch.object(demo, "DB_PATH", str(Path(directory.name) / "replay.db"))
        database.start()
        self.addCleanup(database.stop)
        demo.execute_workflow("thread-a", 5)
        self.history = demo.retrieve_history("thread-a")

    def test_replays_pending_nodes_from_requested_checkpoint(self):
        for node_name, expected_messages in (
            ("increment", [
                "Incrementing node executing", "Multiplying node executing"
            ]),
            ("multiply", ["Multiplying node executing"]),
            (None, []),
        ):
            with self.subTest(node_name=node_name):
                snapshot = next(
                    item for item in self.history
                    if item.next == (() if node_name is None else (node_name,))
                )
                checkpoint_id = snapshot.config["configurable"]["checkpoint_id"]
                with patch("builtins.print") as print_message:
                    result = demo.replay_workflow("thread-a", checkpoint_id)
                self.assertEqual(result, {"number": 30})
                self.assertEqual(
                    [call.args[0] for call in print_message.call_args_list],
                    expected_messages,
                )

    def test_missing_checkpoint_raises_explicit_error(self):
        with self.assertRaisesRegex(ValueError, "was not found"):
            demo.replay_workflow("thread-a", "missing-checkpoint")

    def test_checkpoint_from_another_thread_is_not_replayed(self):
        checkpoint_id = self.history[0].config["configurable"]["checkpoint_id"]
        with self.assertRaisesRegex(ValueError, "was not found"):
            demo.replay_workflow("thread-b", checkpoint_id)

    def test_requested_checkpoint_is_used_even_when_newer_ones_exist(self):
        snapshot = next(item for item in self.history if item.next == ("multiply",))
        checkpoint_id = snapshot.config["configurable"]["checkpoint_id"]
        demo.execute_workflow("thread-a", 20)
        result = demo.replay_workflow("thread-a", checkpoint_id)
        self.assertEqual(result, {"number": 30})


if __name__ == "__main__":
    unittest.main()
