import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sqlite_checkpoint_demo import SqliteSaver, execute_workflow, retrieve_history


class RetrieveHistoryTests(unittest.TestCase):
    def test_history_remains_readable_after_connection_closes(self):
        connect = SqliteSaver.from_conn_string
        with tempfile.TemporaryDirectory() as directory:
            database = str(Path(directory) / "checkpoint.db")
            with patch.object(
                SqliteSaver,
                "from_conn_string",
                side_effect=lambda _: connect(database),
            ):
                execute_workflow("thread-a", 50)
                execute_workflow("thread-b", 5)
                history = retrieve_history("thread-a")
                missing_history = retrieve_history("missing-thread")

            snapshots = list(history)
            self.assertEqual(snapshots[0].values, {"number": 120})
            self.assertIn({"number": 60}, [snapshot.values for snapshot in snapshots])
            self.assertTrue(all(
                snapshot.config["configurable"]["thread_id"] == "thread-a"
                for snapshot in snapshots
            ))
            self.assertEqual(list(missing_history), [])


if __name__ == "__main__":
    unittest.main()
