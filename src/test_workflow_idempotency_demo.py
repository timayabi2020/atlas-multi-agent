import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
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
        workflow_database = patch.object(
            demo, "PAYMENT_WORKFLOW_DB", str(Path(directory.name) / "workflow.db")
        )
        workflow_database.start()
        self.addCleanup(workflow_database.stop)
        demo.initialize_payments_db()

    def test_initialization_creates_table_and_preserves_existing_transactions(self):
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

    def test_payment_commits_before_returning(self):
        transaction_id = demo.process_payment("account-1", 100, "key-1")
        with closing(sqlite3.connect(self.database)) as connection:
            row = connection.execute(
                "SELECT transaction_id, account_id, amount FROM transactions"
            ).fetchone()
        self.assertEqual(row, (transaction_id, "account-1", 100))

    def test_duplicate_payment_returns_original_id_without_another_transaction(self):
        first = demo.process_payment("account-1", 100, "key-1")
        second = demo.process_payment("account-1", 100, "key-1")
        self.assertEqual(first, second)
        with closing(sqlite3.connect(self.database)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM transactions").fetchone()[0], 1)

    def test_key_reuse_with_different_details_is_rejected(self):
        transaction_id = demo.process_payment("account-1", 100, "key-1")
        for account_id, amount in (("account-2", 100), ("account-1", 200)):
            with self.subTest(account_id=account_id, amount=amount):
                with self.assertRaisesRegex(ValueError, "different payment details"):
                    demo.process_payment(account_id, amount, "key-1")
        with closing(sqlite3.connect(self.database)) as connection:
            rows = connection.execute(
                "SELECT transaction_id, account_id, amount FROM transactions"
            ).fetchall()
        self.assertEqual(rows, [(transaction_id, "account-1", 100)])

    def test_different_keys_create_distinct_transactions(self):
        first = demo.process_payment("account-1", 100, "key-1")
        second = demo.process_payment("account-1", 100, "key-2")
        self.assertNotEqual(first, second)

    def test_invalid_amount_is_not_saved(self):
        for amount in (0, -1):
            with self.subTest(amount=amount):
                with self.assertRaises(sqlite3.IntegrityError):
                    demo.process_payment("account-1", amount, "key-1")
        with closing(sqlite3.connect(self.database)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM transactions").fetchone()[0], 0)

    def test_concurrent_duplicate_requests_create_one_transaction(self):
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(demo.process_payment, "account-1", 100, "key-1")
                for _ in range(4)
            ]
            transaction_ids = [future.result() for future in futures]
        self.assertEqual(len(set(transaction_ids)), 1)
        with closing(sqlite3.connect(self.database)) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM transactions").fetchone()[0], 1)

    def test_resume_after_committed_payment_does_not_duplicate_transaction(self):
        initialization = patch.object(demo, "initialize_payments_db")
        initialize_payments_db = initialization.start()
        self.addCleanup(initialization.stop)
        payment: demo.PaymentState = {
            "payment_id": "payment-1",
            "account_id": "account-1",
            "amount": 100,
        }
        with patch.object(demo, "SIMULATE_FAILURE", True):
            with self.assertRaisesRegex(RuntimeError, "Simulated failure"):
                demo.execute_workflow("thread-1", payment)
        transactions = demo.get_transactions()
        self.assertEqual(len(transactions), 1)
        snapshot = demo.inspect_workflow("thread-1")
        self.assertEqual(snapshot.next, ("process_payment",))
        self.assertEqual(snapshot.values["idempotency_key"], "payment:payment-1")
        self.assertNotIn("transaction_id", snapshot.values)

        with patch.object(demo, "SIMULATE_FAILURE", False):
            result = demo.resume_workflow("thread-1")
        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(result["transaction_id"], transactions[0]["transaction_id"])
        self.assertEqual(demo.get_transactions(), transactions)
        self.assertEqual(demo.inspect_workflow("thread-1").next, ())
        initialize_payments_db.assert_not_called()

    def test_workflow_completes_without_simulated_failure(self):
        payment: demo.PaymentState = {
            "payment_id": "payment-1",
            "account_id": "account-1",
            "amount": 100,
        }
        with patch.object(demo, "SIMULATE_FAILURE", False):
            result = demo.execute_workflow("thread-1", payment)
        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(len(demo.get_transactions()), 1)

    def test_resume_missing_thread_fails_without_creating_payment(self):
        with self.assertRaisesRegex(ValueError, "No saved workflow"):
            demo.resume_workflow("missing-thread")
        self.assertEqual(demo.get_transactions(), [])


if __name__ == "__main__":
    unittest.main()
