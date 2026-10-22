"""Read-only PATSTAT connections and filtered-ID joins."""
import json
import os
import re
from contextlib import suppress
from time import perf_counter, sleep

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import URL, create_engine, text
from sqlalchemy.exc import DBAPIError

from config import BASE_PATH


def get_connection():
    load_dotenv(BASE_PATH / ".env")
    url = URL.create("mysql+pymysql", username=os.environ["MYSQL_USER"],
                     password=os.getenv("MYSQL_PASSWORD", ""), host=os.environ["MYSQL_HOST"],
                     port=int(os.getenv("MYSQL_PORT", "3306")))
    return create_engine(url, connect_args={"connect_timeout": 15},
                         isolation_level="AUTOCOMMIT", pool_pre_ping=True).connect()


def _retry_select(connection, operation, label):
    """Retry a complete read after discarding its broken connection/transaction."""
    for attempt in range(4):
        try:
            return operation()
        except DBAPIError as error:
            code = error.orig.args[0] if error.orig.args else None
            if not error.connection_invalidated and code not in {2002, 2003, 2006, 2013, 2055}:
                raise
            # Even AUTOCOMMIT connections have SQLAlchemy transaction bookkeeping.
            # Clear it before the next operation opens a fresh DBAPI connection.
            connection.invalidate()
            connection.rollback()
            if attempt == 3:
                print(f"{label}: connection failed after four attempts", flush=True)
                raise
            delay = 2 ** (attempt + 1)
            print(f"{label}: MySQL connection lost ({code}); reconnecting and retrying "
                  f"this read in {delay}s (retry {attempt + 1}/3)", flush=True)
            sleep(delay)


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


def get_schema(connection):
    schema = os.getenv("PATSTAT_SCHEMA")
    if not schema:
        editions = []
        names = _retry_select(connection, lambda: connection.execute(text(
            "SELECT schema_name FROM information_schema.schemata")).all(), "Reading PATSTAT editions")
        for name, in names:
            match = re.fullmatch(r"patstat_([sa])(\d{2}|\d{4})", name, re.IGNORECASE)
            if match:
                year = int(match[2])
                editions.append((year + 2000 if year < 100 else year, match[1].lower() == "a", name))
        if not editions:
            raise ValueError("Set PATSTAT_SCHEMA in .env")
        schema = max(editions)[2]
    if not re.fullmatch(r"[A-Za-z0-9_]+", schema):
        raise ValueError("PATSTAT_SCHEMA must be a plain database name")
    print(f"Using PATSTAT database: {schema}", flush=True)
    return schema


def read_for_ids(connection, query, ids, label="Reading matches", *, batch_size=None):
    """Bound indexed queries by ID count; keep unindexed joins in bulk by default."""
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size must be positive")
    ids = sorted({int(value) for value in ids if pd.notna(value)})
    if not ids:
        empty = "(SELECT CAST(NULL AS UNSIGNED) AS id WHERE 1=0)"
        return read_sql(query.replace("{ids}", empty), connection, label=label)
    print(f"{label}: {len(ids):,} distinct IDs", flush=True)
    started = perf_counter()
    # JSON_TABLE is part of this SELECT, not a CREATE TABLE operation.
    relation = "JSON_TABLE(:requested_ids, '$[*]' COLUMNS(id BIGINT PATH '$'))"
    statement = text(query.replace("{ids}", relation))
    packet_size = int(_retry_select(connection, lambda: connection.execute(text(
        "SELECT @@max_allowed_packet")).scalar(), "Reading MySQL packet limit"))
    # Do not multiply full scans of the unindexed family/abstract tables.
    stream = batch_size is None
    batch_size = min(batch_size or len(ids), max(1, packet_size // 24))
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
