"""DuckDB schema bootstrap for caller-owned connections."""

from importlib.resources import files
from pathlib import Path

import duckdb


def open_database(path: Path, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the file under a stable catalog name independent of its filename."""
    connection = duckdb.connect(":memory:")
    options = " (READ_ONLY)" if read_only else ""
    try:
        connection.execute(f"ATTACH ? AS ledgerflow_storage{options}", [str(path.resolve())])
        connection.execute("USE ledgerflow_storage")
    except duckdb.Error:
        connection.close()
        raise
    return connection


def initialize_schema(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the schema atomically on a connection with no active transaction."""
    ddl = files(__package__).joinpath("schema.sql").read_text(encoding="utf-8")
    connection.execute("BEGIN TRANSACTION")
    try:
        connection.execute(ddl)
        connection.execute("COMMIT")
    except duckdb.Error:
        connection.execute("ROLLBACK")
        raise
