"""
ClickHouse plumbing shared by the ML and evaluation services.

ClickHouse wants few, large inserts (every INSERT creates a new data part on
disk), so both services buffer rows in a BatchWriter and write them when the
buffer is full or its oldest row reaches a maximum age.
"""

import os
import time
from datetime import datetime, timezone

import clickhouse_connect

CLICKHOUSE_HOST = os.environ.get("CLICKHOUSE_HOST", "clickhouse")
CLICKHOUSE_PORT = int(os.environ.get("CLICKHOUSE_PORT", "8123"))
INSERT_ATTEMPTS = 5


def utc_now():
    return datetime.now(timezone.utc)


def connect_clickhouse(instance_id, attempts=30, delay=2.0):
    for _ in range(attempts):
        try:
            client = clickhouse_connect.get_client(host=CLICKHOUSE_HOST, port=CLICKHOUSE_PORT)
            client.ping()
            return client
        except Exception:
            print(f"[{instance_id}] ClickHouse not ready, retrying...", flush=True)
            time.sleep(delay)
    raise RuntimeError("ClickHouse not available")


class BatchWriter:
    """
    Buffers rows for one table and inserts them as one batch.

    Each row can carry a `tag` (the Kafka message it came from); flush()
    returns the tags of the rows it wrote, so the caller knows exactly which
    messages are now durable and safe to commit.

    If `stamp_flush_time` is set, the flush time is appended to every row as
    the last column (used for `stored_at`).
    """

    def __init__(self, client, table, columns, instance_id, max_rows, max_age_seconds, stamp_flush_time=False):
        self.client = client
        self.table = table
        self.columns = columns
        self.instance_id = instance_id
        self.max_rows = max_rows
        self.max_age = max_age_seconds
        self.stamp_flush_time = stamp_flush_time
        self.rows, self.tags = [], []
        self.oldest = None  # time.time() when the oldest buffered row was added

    def __len__(self):
        return len(self.rows)

    def add(self, row, tag=None):
        if self.oldest is None:
            self.oldest = time.time()
        self.rows.append(row)
        self.tags.append(tag)

    def due(self):
        return bool(self.rows) and (len(self.rows) >= self.max_rows or time.time() - self.oldest >= self.max_age)

    def flush(self):
        """
        Insert everything buffered, retrying with backoff. After the last
        failed attempt the exception propagates: the process exits, Docker
        restarts it, and because nothing in the buffer was committed to Kafka
        it is all redelivered.
        """
        if not self.rows:
            return []
        rows = self.rows
        if self.stamp_flush_time:
            now = utc_now()
            rows = [row + [now] for row in rows]
        for attempt in range(1, INSERT_ATTEMPTS + 1):
            try:
                self.client.insert(self.table, rows, column_names=self.columns)
                break
            except Exception as e:
                if attempt == INSERT_ATTEMPTS:
                    raise
                wait = min(2**attempt, 10)
                print(
                    f"[{self.instance_id}] Insert into {self.table} failed ({e}); retry {attempt} in {wait}s",
                    flush=True,
                )
                time.sleep(wait)
        print(f"[{self.instance_id}] Inserted {len(rows)} rows into {self.table}", flush=True)
        tags = self.tags
        self.rows, self.tags, self.oldest = [], [], None
        return tags
