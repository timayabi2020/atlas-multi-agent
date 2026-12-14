import sqlite3
import uuid
from contextlib import closing
from typing import TypedDict, NotRequired
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from database_paths import database_path

class PaymentState(TypedDict):
    payment_id: str
    account_id: str
    amount: int
    idempotency_key: NotRequired[str]
    transaction_id: NotRequired[str]
    status: NotRequired[str]

PAYMENTS_DB = database_path("payments.db")
PAYMENT_WORKFLOW_DB = database_path("payment_workflow.db")
SIMULATE_FAILURE = True


def initialize_payments_db() -> None:
    """Create the transactions table once at startup, before payment operations."""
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

def prepare_payment(state: PaymentState):
    return {
        "idempotency_key": f"payment:{state['payment_id']}"
    }

def payment_node(state: PaymentState):

    transaction_id = process_payment(
        account_id=state["account_id"],
        amount=state["amount"],
        idempotency_key=state["idempotency_key"]
    )

    if SIMULATE_FAILURE:
        raise RuntimeError("Simulated failure after payment processing.")
    
    return {
        "transaction_id": transaction_id,
        "status": "processed"
    }

def confirm_payment(state: PaymentState):
    return {"status": "confirmed"}

def execute_workflow(thread_id: str, payment: PaymentState):
    """Start a payment workflow and persist its progress."""
    with SqliteSaver.from_conn_string(PAYMENT_WORKFLOW_DB) as memory:
        app = workflow.compile(checkpointer=memory)
        config = {"configurable": {"thread_id": thread_id}}
        return app.invoke(payment, config=config, durability="sync")


def inspect_workflow(thread_id: str):
    """Read the saved state and pending nodes without executing them."""
    with SqliteSaver.from_conn_string(PAYMENT_WORKFLOW_DB) as memory:
        app = workflow.compile(checkpointer=memory)
        config = {"configurable": {"thread_id": thread_id}}
        return app.get_state(config)

def resume_workflow(thread_id: str):
    """Resume saved work without submitting a new payment."""
    with SqliteSaver.from_conn_string(PAYMENT_WORKFLOW_DB) as memory:
        app = workflow.compile(checkpointer=memory)
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = app.get_state(config)
        if snapshot.created_at is None:
            raise ValueError(f"No saved workflow was found for thread {thread_id!r}.")
        return app.invoke(None, config=config, durability="sync")

def get_transactions():
    """Read committed payment records through a separate connection."""
    with closing(sqlite3.connect(PAYMENTS_DB)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT transaction_id, idempotency_key, account_id, amount, created_at "
            "FROM transactions ORDER BY created_at, transaction_id"
        ).fetchall()
        return [dict(row) for row in rows]


workflow = StateGraph(PaymentState)

workflow.add_node("prepare_payment", prepare_payment)
workflow.add_node("process_payment", payment_node)
workflow.add_node("confirm_payment", confirm_payment)

workflow.add_edge("prepare_payment", "process_payment")
workflow.add_edge("process_payment", "confirm_payment")
workflow.add_edge(START, "prepare_payment")
workflow.add_edge("confirm_payment", END)



if __name__ == "__main__":
    initialize_payments_db()
    payment_id = str(uuid.uuid4())
    thread_id = f"payment-demo:{payment_id}"
    payment: PaymentState = {
        "payment_id": payment_id,
        "account_id": "demo-account",
        "amount": 10000,
    }

    SIMULATE_FAILURE = True
    try:
        execute_workflow(thread_id, payment)
    except RuntimeError as exc:
        if str(exc) != "Simulated failure after payment processing.":
            raise
        print("Expected demo failure:", exc)

    snapshot = inspect_workflow(thread_id)
    print("Saved workflow state:", snapshot.values)
    print("Pending nodes:", snapshot.next)
    key = f"payment:{payment_id}"
    before_resume = [
        row for row in get_transactions() if row["idempotency_key"] == key
    ]
    assert len(before_resume) == 1
    print("Transaction committed before failure:", before_resume[0])

    SIMULATE_FAILURE = False
    result = resume_workflow(thread_id)
    print("Resumed workflow result:", result)
    after_resume = [
        row for row in get_transactions() if row["idempotency_key"] == key
    ]
    assert result["status"] == "confirmed"
    assert after_resume == before_resume
    assert result["transaction_id"] == before_resume[0]["transaction_id"]
    print("Recovery completed with exactly one transaction for this payment.")
