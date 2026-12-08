import sqlite3
import uuid
from contextlib import closing
from typing import TypedDict, NotRequired

class PaymentState(TypedDict):
    payment_id: str
    account_id: str
    amount: int
    idempotency_key: NotRequired[str]
    transaction_id: NotRequired[str]
    status: NotRequired[str]

PAYMENTS_DB = "payments.db"
PAYMENT_WORKFLOW_DB = "payment_workflow.db"


def initialize_payments_db() -> None:
    """Create the transactions table if it does not already exist."""
    with closing(sqlite3.connect(PAYMENTS_DB)) as connection:
        with connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS transactions (
                    transaction_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    account_id TEXT NOT NULL,
                    amount INTEGER NOT NULL CHECK (amount > 0),
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

def process_payment(
        account_id: str,
        amount: int,
        idempotency_key: str
) -> str:
    """Commit a payment once per key, rejecting reuse with different details."""
    initialize_payments_db()
    with closing(sqlite3.connect(PAYMENTS_DB)) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO transactions
                    (transaction_id, idempotency_key, account_id, amount)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(idempotency_key) DO NOTHING
                """,
                (str(uuid.uuid4()), idempotency_key, account_id, amount),
            )
            transaction = connection.execute(
                """
                SELECT transaction_id, account_id, amount
                FROM transactions
                WHERE idempotency_key = ?
                """,
                (idempotency_key,),
            ).fetchone()
            if transaction is None:
                raise RuntimeError("Payment transaction was not found after insertion.")
            transaction_id, existing_account_id, existing_amount = transaction
            if existing_account_id != account_id or existing_amount != amount:
                raise ValueError(
                    "The idempotency key is already associated with different payment details."
                )
    return transaction_id


if __name__ == "__main__":
    initialize_payments_db()
