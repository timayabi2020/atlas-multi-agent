import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import workflow_idempotency_demo as demo


class InitializePaymentsDbTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = str(Path(directory.name) / "payments.db")
        database = patch.object(demo, "PAYMENTS_DB", self.database)
        database.start()
        self.addCleanup(database.stop)

    def test_initialization_creates_table_and_preserves_existing_transactions(self):
        demo.initialize_payments_db()
        with closing(sqlite3.connect(self.database)) as connection:
            with connection:
                connection.execute(
                    "INSERT INTO transactions "
                    "(transaction_id, idempotency_key, account_id, amount) "
                    "VALUES (?, ?, ?, ?)",
                    ("transaction-1", "key-1", "account-1", 100),
                )
        demo.initialize_payments_db()
        with closing(sqlite3.connect(self.database)) as connection:
            row = connection.execute(
                "SELECT transaction_id, idempotency_key, account_id, amount, created_at "
                "FROM transactions"
            ).fetchone()
        self.assertEqual(row[:4], ("transaction-1", "key-1", "account-1", 100))
        self.assertIsNotNone(row[4])

    def test_transaction_constraints_are_enforced(self):
        demo.initialize_payments_db()
        with closing(sqlite3.connect(self.database)) as connection:
            connection.execute(
                "INSERT INTO transactions VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)",
                ("transaction-1", "key-1", "account-1", 100),
            )
            for values in (
                ("transaction-1", "key-2", "account-1", 100),
                ("transaction-2", "key-1", "account-1", 100),
                ("transaction-2", None, "account-1", 100),
                ("transaction-2", "key-2", None, 100),
                ("transaction-2", "key-2", "account-1", None),
                ("transaction-2", "key-2", "account-1", 0),
                ("transaction-2", "key-2", "account-1", -1),
            ):
                with self.subTest(values=values):
                    with self.assertRaises(sqlite3.IntegrityError):
                        connection.execute(
                            "INSERT INTO transactions VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)",
                            values,
                        )


if __name__ == "__main__":
    unittest.main()
