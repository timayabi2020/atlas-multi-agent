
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
