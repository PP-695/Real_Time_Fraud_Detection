"""
transactions.features -> XGBoost (in-process, batched) -> fraud.predictions

Each poll() batch is scored with one model call. Rows are written to
ClickHouse in micro-batches, and Kafka offsets are committed only after the
rows they came from have been inserted (at-least-once; replays are
deduplicated by the ReplacingMergeTree table).
"""

import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import xgboost as xgb
from kafka.errors import CommitFailedError

from common.clickhouse_utils import BatchWriter, connect_clickhouse
from common.kafka_utils import POISON_ERRORS, DeadLetterQueue, connect_consumer, connect_producer, decode
from common.model import iteration_range, load_booster, predict_proba

TOPIC_FEATURES = os.environ.get("TOPIC_FEATURES", "transactions.features")
GROUP_ID = "ml-service-group"
INSTANCE_ID = os.environ.get("INSTANCE_ID", "ml-service")

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "5000"))
BATCH_INTERVAL = float(os.environ.get("BATCH_INTERVAL", "1.0"))  # seconds
# poll() returns after this long even with no messages, so the batch timer
# is checked regularly and a quiet stream still flushes on time.
POLL_TIMEOUT_MS = int(os.environ.get("POLL_TIMEOUT_MS", "200"))

MODEL_PATH = os.environ.get("MODEL_PATH", "fraud_model.json")
METADATA_PATH = os.environ.get("METADATA_PATH", "model_metadata.json")

COLUMNS = [
    "transaction_id",
    "user_id",
    "event_time",
    "merchant",
    "amount",
    "fraud_probability",
    "predicted_label",
    "threshold",
    "produced_at",
    "scored_at",
    "stored_at",  # stored_at is stamped by BatchWriter
]


def utc(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc)


class Scorer:
    def __init__(self, model_path, metadata_path):
        self.booster = load_booster(model_path)
        with open(metadata_path) as f:
            metadata = json.load(f)
        self.feature_columns = metadata["feature_columns"]
        self.threshold = float(metadata.get("optimal_threshold", 0.5))

    def describe(self):
        return (
            f"{self.booster.num_boosted_rounds()} trees, iteration_range={iteration_range(self.booster)}, "
            f"{len(self.feature_columns)} features, threshold={self.threshold:.4f}"
        )

    def score(self, messages, dlq):
        """Decode + validate a batch, score it with ONE model call. Returns [(row, msg)]."""
        parsed, vectors = [], []
        for msg in messages:
            try:
                tx = decode(msg)
                vectors.append([float(tx[c]) for c in self.feature_columns])
                parsed.append((msg, tx, datetime.fromisoformat(tx["timestamp"]), float(tx["produced_at"])))
            except POISON_ERRORS as e:
                dlq.send(msg, e)
        if not parsed:
            return []

        dmatrix = xgb.DMatrix(np.asarray(vectors, dtype=np.float32), feature_names=self.feature_columns)
        probabilities = predict_proba(self.booster, dmatrix)
        scored_at = utc(time.time())

        out = []
        for (msg, tx, event_time, produced_at), p in zip(parsed, probabilities, strict=True):
            p = float(p)
            row = [
                tx["transaction_id"],
                int(tx["user_id"]),
                event_time,
                tx["merchant"],
                float(tx["amount"]),
                p,
                int(p >= self.threshold),
                self.threshold,
                utc(produced_at),
                scored_at,
            ]
            out.append((row, msg))
        return out


def main():
    scorer = Scorer(MODEL_PATH, METADATA_PATH)
    print(f"[{INSTANCE_ID}] Model loaded: {scorer.describe()}", flush=True)

    consumer = connect_consumer(TOPIC_FEATURES, GROUP_ID, INSTANCE_ID)
    producer = connect_producer(INSTANCE_ID)
    dlq = DeadLetterQueue(producer, "ml_service", INSTANCE_ID)
    writer = BatchWriter(
        connect_clickhouse(INSTANCE_ID),
        "fraud.predictions",
        COLUMNS,
        INSTANCE_ID,
        max_rows=BATCH_SIZE,
        max_age_seconds=BATCH_INTERVAL,
        stamp_flush_time=True,
    )

    print(f"[{INSTANCE_ID}] ML inference service started, waiting for enriched transactions...", flush=True)

    uncommitted = False
    while True:
        batch = consumer.poll(timeout_ms=POLL_TIMEOUT_MS)
        for messages in batch.values():
            uncommitted = True
            for row, msg in scorer.score(messages, dlq):
                writer.add(row, msg)

        if writer.due():
            writer.flush()

        # Commit only what is durable: everything polled so far is in
        # ClickHouse or on the DLQ topic. While rows are still buffered we are
        # mid-batch, so the commit waits.
        if uncommitted and not len(writer):
            producer.flush()
            try:
                consumer.commit()
            except CommitFailedError as e:
                print(f"[{INSTANCE_ID}] Commit skipped after rebalance: {e}", flush=True)
            uncommitted = False


if __name__ == "__main__":
    main()
