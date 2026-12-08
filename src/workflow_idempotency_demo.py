import sqlite3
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


if __name__ == "__main__":
    initialize_payments_db()
