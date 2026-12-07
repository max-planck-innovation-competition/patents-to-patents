"""Read-only PATSTAT queries and filtered-ID joins."""
import json
import re
from contextlib import suppress
from time import perf_counter, sleep

import pandas as pd
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError


def _retry_select(connection, operation, label):
    """Retry a complete read after discarding its broken connection/transaction."""
    for attempt in range(4):
        try:
            return operation()
        except DBAPIError as error:
            code = error.orig.args[0] if error.orig.args else None
            if not error.connection_invalidated and code not in {2002, 2003}:
                raise
            connection.invalidate()  # Clear SQLAlchemy's transaction bookkeeping (even
            connection.rollback()    # under AUTOCOMMIT) so the next read reconnects.
            if attempt == 3:
                raise
            print(f"{label}: MySQL connection lost ({code}); retry {attempt + 1}/3", flush=True)
            sleep(2 ** (attempt + 1))


def read_sql(query, connection, *, params=None, label="Reading matches", stream=False):
    """Read a SELECT completely; a failed attempt never contributes partial rows."""
    if not re.match(r"\s*SELECT\b", str(query), re.IGNORECASE):
        raise ValueError("PATSTAT reads must be SELECT statements")
    statement = text(query) if isinstance(query, str) else query
    statement = statement.execution_options(stream_results=stream, max_row_buffer=50000)

    def fetch():
        if not stream:
            # Buffer small indexed requests before pandas converts their rows.
            return pd.read_sql(statement, connection, params=params)
        chunks = pd.read_sql(statement, connection, params=params, chunksize=50000)
        try:
            return pd.concat(list(chunks), ignore_index=True)
        finally:
            with suppress(Exception):
                chunks.close()

    return _retry_select(connection, fetch, label)


def read_for_ids(connection, query, ids, label="Reading matches", *, batch_size=None):
    """Bound indexed queries by ID count; keep unindexed joins in bulk by default."""
    ids = sorted({int(value) for value in ids if pd.notna(value)})
    return _read_for_values(connection, query, ids, "id BIGINT PATH '$'",
                            "CAST(NULL AS UNSIGNED) AS id", 24, label, batch_size)


def read_for_publications(connection, query, publications, label="Reading publications", *, batch_size=None):
    """Like read_for_ids, but {ids} becomes a relation r(auth, nr, kind) of publication keys."""
    publications = sorted({tuple(map(str, key)) for key in publications})
    columns = ", ".join(f"{name} VARCHAR({size}) PATH '$[{i}]'"
                        for i, (name, size) in enumerate([("auth", 2), ("nr", 32), ("kind", 2)]))
    empty = ", ".join(f"CAST(NULL AS CHAR) AS {name}" for name in ("auth", "nr", "kind"))
    return _read_for_values(connection, query, publications, columns, empty, 96, label, batch_size)


def _read_for_values(connection, query, ids, columns, empty_columns, value_bytes, label, batch_size):
    """Send sorted, distinct IDs as JSON batches bounded by the server's packet limit."""
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not ids:
        empty = f"(SELECT {empty_columns} WHERE 1=0)"
        return read_sql(query.replace("{ids}", empty), connection, label=label)
    print(f"{label}: {len(ids):,} distinct IDs", flush=True)
    started = perf_counter()
    # JSON_TABLE is part of this SELECT, not a CREATE TABLE operation.
    relation = f"JSON_TABLE(:requested_ids, '$[*]' COLUMNS({columns}))"
    statement = text(query.replace("{ids}", relation))
    packet_size = int(_retry_select(connection, lambda: connection.execute(text(
        "SELECT @@max_allowed_packet")).scalar(), "Reading MySQL packet limit"))
    # Do not multiply full scans of the unindexed family/abstract tables.
    stream = batch_size is None
    batch_size = min(batch_size or len(ids), max(1, packet_size // value_bytes))
    batch_count = (len(ids) + batch_size - 1) // batch_size
    print(f"  {batch_count:,} batches, at most {batch_size:,} IDs each", flush=True)
    frames = []
    row_count = 0
    for batch, start in enumerate(range(0, len(ids), batch_size), 1):
        batch_started = perf_counter()
        end = min(start + batch_size, len(ids))
        payload = json.dumps(ids[start:end], separators=(",", ":"))
        frame = read_sql(statement, connection, params={"requested_ids": payload},
                         label=f"{label}, batch {batch}/{batch_count}", stream=stream)
        frames.append(frame)
        row_count += len(frame)
        print(f"  batch {batch:,}/{batch_count:,}: {end:,}/{len(ids):,} IDs; "
              f"{row_count:,} rows total; {perf_counter() - batch_started:.1f}s", flush=True)
    result = pd.concat(frames, ignore_index=True)
    print(f"  {len(result):,} rows in {perf_counter() - started:.1f}s", flush=True)
    return result
