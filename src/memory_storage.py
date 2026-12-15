"""Open application memory and checkpoint databases with managed lifetimes.

ATLAS_DATA_DIR is resolved at import; its default is repository-root data/.
Directories and tables are initialized on demand, not merely by importing.
"""

import os

from pathlib import Path
from contextlib import contextmanager

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore


DATA_DIR = Path(
    os.getenv(
        "ATLAS_DATA_DIR",
        str(
            Path(__file__).resolve().parent.parent
            / "data"
        )
    )
)


@contextmanager
def open_memory_store():
    """Yield an initialized SQLite memory store and close it on context exit."""

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    database_path = DATA_DIR / "memories.db"

    with SqliteStore.from_conn_string(
        str(database_path)
    ) as store:

        store.setup()

        yield store


@contextmanager
def open_checkpointer():
    """Yield an initialized SQLite checkpointer and close it on context exit."""

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    database_path = DATA_DIR / "checkpoints.db"

    with SqliteSaver.from_conn_string(
        str(database_path)
    ) as checkpointer:

        checkpointer.setup()

        yield checkpointer
