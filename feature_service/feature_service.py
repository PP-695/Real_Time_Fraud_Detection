"""
transactions.raw -> per-user features (Redis) -> transactions.features
"""

import os
import time

import redis
from kafka.errors import CommitFailedError

from common.features import compute_features, compute_features_batch, validate_transaction
from common.kafka_utils import POISON_ERRORS, DeadLetterQueue, connect_consumer, connect_producer, decode

TOPIC_RAW = os.environ.get("TOPIC_RAW", "transactions.raw")
TOPIC_FEATURES = os.environ.get("TOPIC_FEATURES", "transactions.features")
GROUP_ID = "feature-service-group"

REDIS_HOST = os.environ.get("REDIS_HOST", "redis")
REDIS_PORT = int(os.environ.get("REDIS_PORT", "6379"))

INSTANCE_ID = os.environ.get("INSTANCE_ID", "feature-service")
POLL_TIMEOUT_MS = int(os.environ.get("POLL_TIMEOUT_MS", "500"))


def connect_redis():
    for _ in range(30):
        try:
            r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
            r.ping()
            return r
        except redis.exceptions.ConnectionError:
            print(f"[{INSTANCE_ID}] Redis not ready, retrying...", flush=True)
            time.sleep(2)
    raise RuntimeError("Redis not available")


def main():
    r = connect_redis()
    consumer = connect_consumer(TOPIC_RAW, GROUP_ID, INSTANCE_ID)
    producer = connect_producer(INSTANCE_ID)
    dlq = DeadLetterQueue(producer, "feature_service", INSTANCE_ID)

    print(f"[{INSTANCE_ID}] Feature service started, waiting for transactions...", flush=True)

    while True:
        batch = consumer.poll(timeout_ms=POLL_TIMEOUT_MS)
        if not batch:
            continue

        good = []  # (msg, tx), in partition order
        for messages in batch.values():
            for msg in messages:
                try:
                    tx = decode(msg)
                    validate_transaction(tx)
                except POISON_ERRORS as e:
                    dlq.send(msg, e)
                    continue
                good.append((msg, tx))

        # One Redis transaction for the whole batch (3 round trips total).
        try:
            results = list(zip(good, compute_features_batch(r, [tx for _, tx in good]), strict=True))
        except POISON_ERRORS:
            # Something slipped past validation; redo one at a time so only
            # the offending message is dead-lettered.
            results = []
            for msg, tx in good:
                try:
                    results.append(((msg, tx), compute_features(r, tx)))
                except POISON_ERRORS as e:
                    dlq.send(msg, e)

        for (_msg, tx), features in results:
            enriched = {**tx, **{k: v for k, v in features.items() if k != "amount"}}
            producer.send(TOPIC_FEATURES, key=tx["user_id"], value=enriched)

        # Only once everything from this batch is acknowledged by Kafka is it
        # safe to move the committed offset past it. If we crash before this
        # point, the batch is redelivered and compute_features() returns the
        # cached features for anything it already processed.
        producer.flush()
        try:
            consumer.commit()
        except CommitFailedError as e:
            # Partitions were reassigned mid-batch; the new owner will
            # reprocess from the last commit, and that replay is idempotent.
            print(f"[{INSTANCE_ID}] Commit skipped after rebalance: {e}", flush=True)


if __name__ == "__main__":
    main()
