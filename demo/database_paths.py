from pathlib import Path


DATABASE_DIR = Path(__file__).resolve().parent.parent / "db"


def database_path(filename: str) -> str:
    """Resolve demo databases independently of the current working directory."""
    DATABASE_DIR.mkdir(exist_ok=True)
    return str(DATABASE_DIR / filename)
