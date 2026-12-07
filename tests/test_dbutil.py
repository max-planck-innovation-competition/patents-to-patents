"""Exercise bounded reads and failures during both execution and streaming."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pandas as pd
import pymysql
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dbutil


def disconnected():
    return OperationalError("SELECT", {}, pymysql.err.OperationalError(
        2013, "Lost connection to MySQL server during query"), connection_invalidated=True)


class DatabaseReadTests(unittest.TestCase):
    def connection(self, packet_size=1_000_000):
        connection = Mock()
        connection.execute.return_value = SimpleNamespace(scalar=lambda: packet_size)
        return connection

    def test_indexed_requests_are_buffered_and_bounded_with_progress(self):
        batches = []

        def fetch(statement, connection, params=None, **kwargs):
            self.assertNotIn("chunksize", kwargs)
            self.assertFalse(statement.get_execution_options()["stream_results"])
            self.assertTrue(str(statement).startswith("SELECT "))
            ids = json.loads(params["requested_ids"])
            batches.append(ids)
            return pd.DataFrame({"id": ids})

        output = io.StringIO()
        with patch("dbutil.pd.read_sql", side_effect=fetch), contextlib.redirect_stdout(output):
            result = dbutil.read_for_ids(self.connection(), "SELECT r.id FROM {ids} r",
                                        [*range(7), 2, 1, None], batch_size=3)
        self.assertEqual(batches, [[0, 1, 2], [3, 4, 5], [6]])
        self.assertEqual(result["id"].tolist(), list(range(7)))
        self.assertIn("batch 3/3: 7/7 IDs", output.getvalue())

    def test_publication_keys_are_sent_as_bounded_json_triples(self):
        batches = []

        def fetch(statement, connection, params=None, **kwargs):
            sql = str(statement)
            self.assertIn("auth VARCHAR(2) PATH '$[0]'", sql)
            self.assertIn("kind VARCHAR(2) PATH '$[2]'", sql)
            keys = json.loads(params["requested_ids"])
            batches.append(keys)
            return pd.DataFrame(keys, columns=["auth", "nr", "kind"])

        keys = [("US", "5016490", "A"), ("EP", "1512883", "A1"), ("EP", "1512883", "A1"), ("GB", "986327", "A")]
        # 192 bytes at 96 per key allow two keys per batch.
        with patch("dbutil.pd.read_sql", side_effect=fetch), contextlib.redirect_stdout(io.StringIO()):
            result = dbutil.read_for_publications(self.connection(packet_size=192),
                                                  "SELECT r.auth, r.nr, r.kind FROM {ids} r", keys,
                                                  batch_size=10)
        self.assertEqual(batches, [[["EP", "1512883", "A1"], ["GB", "986327", "A"]], [["US", "5016490", "A"]]])
        self.assertEqual(len(result), 3)

    def test_retry_preserves_completed_batches(self):
        connection = self.connection()
        batches = []

        def fetch(statement, connection, params=None):
            ids = json.loads(params["requested_ids"])
            batches.append(ids)
            if len(batches) == 2:
                raise disconnected()
            return pd.DataFrame({"id": ids})

        with patch("dbutil.pd.read_sql", side_effect=fetch), patch("dbutil.sleep") as sleep:
            with contextlib.redirect_stdout(io.StringIO()):
                result = dbutil.read_for_ids(connection, "SELECT r.id FROM {ids} r",
                                            range(6), batch_size=2)
        self.assertEqual(batches, [[0, 1], [2, 3], [2, 3], [4, 5]])
        self.assertEqual(result["id"].tolist(), list(range(6)))
        connection.invalidate.assert_called_once()
        connection.rollback.assert_called_once()
        sleep.assert_called_once_with(2)

    def test_stream_failure_discards_partial_rows_from_failed_attempt(self):
        connection = self.connection(packet_size=240)
        batches = []

        def fetch(statement, connection, params=None, chunksize=None):
            self.assertEqual(chunksize, 50000)
            self.assertTrue(statement.get_execution_options()["stream_results"])
            ids = json.loads(params["requested_ids"])
            batches.append(ids)
            if len(batches) == 1:
                def interrupted():
                    yield pd.DataFrame({"id": ids[:2]})
                    raise disconnected()
                return interrupted()
            return iter([pd.DataFrame({"id": ids})])

        with patch("dbutil.pd.read_sql", side_effect=fetch), patch("dbutil.sleep"):
            with contextlib.redirect_stdout(io.StringIO()):
                result = dbutil.read_for_ids(connection, "SELECT r.id FROM {ids} r", range(12))
        self.assertEqual(batches, [list(range(10)), list(range(10)), [10, 11]])
        self.assertEqual(result["id"].tolist(), list(range(12)))
        connection.rollback.assert_called_once()

    def test_reconnect_clears_real_sqlalchemy_invalid_transaction(self):
        # An in-memory SELECT is enough to reproduce SQLAlchemy's transaction
        # bookkeeping; no tables or files are created.
        engine = create_engine("sqlite://", isolation_level="AUTOCOMMIT")
        real_read_sql = pd.read_sql
        attempts = []

        def fetch(statement, connection, params=None):
            attempts.append(1)
            if len(attempts) == 1:
                connection.execute(text("SELECT 1"))
                connection.invalidate()
                self.assertTrue(connection.in_transaction())
                raise disconnected()
            self.assertFalse(connection.in_transaction())
            return real_read_sql(statement, connection, params=params)

        try:
            with engine.connect() as connection:
                with patch("dbutil.pd.read_sql", side_effect=fetch), patch("dbutil.sleep"):
                    with contextlib.redirect_stdout(io.StringIO()):
                        result = dbutil.read_sql("SELECT 7 AS id", connection)
                self.assertEqual(result["id"].tolist(), [7])
                self.assertEqual(len(attempts), 2)
        finally:
            engine.dispose()

    def test_persistent_disconnect_stops_after_three_retries(self):
        connection = self.connection()
        with patch("dbutil.pd.read_sql", side_effect=disconnected()) as fetch:
            with patch("dbutil.sleep") as sleep, contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(OperationalError):
                    dbutil.read_sql("SELECT 1", connection)
        self.assertEqual(fetch.call_count, 4)
        self.assertEqual(sleep.call_args_list, [call(2), call(4), call(8)])
        self.assertEqual(connection.rollback.call_count, 4)

    def test_sql_errors_and_keyboard_interrupt_are_not_retried(self):
        syntax_error = OperationalError("SELECT", {}, pymysql.err.OperationalError(
            1064, "Invalid SQL"), connection_invalidated=False)
        for error in (syntax_error, KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                connection = self.connection()
                with patch("dbutil.pd.read_sql", side_effect=error) as fetch:
                    with patch("dbutil.sleep") as sleep:
                        with self.assertRaises(type(error)):
                            dbutil.read_sql("SELECT 1", connection)
                fetch.assert_called_once()
                connection.invalidate.assert_not_called()
                sleep.assert_not_called()

    def test_write_statements_are_rejected_before_execution(self):
        connection = self.connection()
        with self.assertRaisesRegex(ValueError, "SELECT"):
            dbutil.read_sql("CREATE TABLE unwanted (id BIGINT)", connection)
        connection.execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
