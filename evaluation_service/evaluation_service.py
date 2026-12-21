"""
ground_truth -> look up the prediction in ClickHouse -> TP/FP/TN/FN -> fraud.evaluation

A label can arrive before its prediction is queryable, so unmatched labels
are retried (without blocking the consume loop) and dead-lettered if their
prediction never shows up. Because messages therefore finish out of order,
offsets are committed through an OffsetTracker.
"""

import heapq
import itertools
import os
import time

from kafka.errors import CommitFailedError
from kafka.structs import TopicPartition

from common.clickhouse_utils import BatchWriter, connect_clickhouse, utc_now
from common.kafka_utils import POISON_ERRORS, DeadLetterQueue, OffsetTracker, connect_consumer, connect_producer, decode

TOPIC_GROUND_TRUTH = os.environ.get("TOPIC_GROUND_TRUTH", "ground_truth")
GROUP_ID = "evaluation-service-group"
INSTANCE_ID = os.environ.get("INSTANCE_ID", "evaluation-service")

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "5000"))
BATCH_INTERVAL = float(os.environ.get("BATCH_INTERVAL", "1.0"))  # seconds
POLL_TIMEOUT_MS = int(os.environ.get("POLL_TIMEOUT_MS", "200"))

# A label waits up to RETRY_DELAY_SECONDS * MAX_ATTEMPTS for its prediction
# (the ML service buffers up to BATCH_INTERVAL before inserting, plus any
# pipeline lag) before going to the dead-letter topic.
RETRY_DELAY_SECONDS = float(os.environ.get("RETRY_DELAY_SECONDS", "1.0"))
MAX_ATTEMPTS = int(os.environ.get("MAX_ATTEMPTS", "30"))

PREDICTION_QUERY = """
SELECT transaction_id, event_time, produced_at, merchant, amount, fraud_probability, predicted_label
FROM fraud.predictions
WHERE transaction_id IN {ids:Array(String)}
"""

COLUMNS = [
    "transaction_id",
    "event_time",
    "produced_at",
    "merchant",
    "amount",
    "predicted_label",
    "actual_label",
    "fraud_probability",
    "correct_prediction",
    "classification",
    "evaluated_at",
]


def classify(predicted_label, actual_label):
    if predicted_label == 1 and actual_label == 1:
        return "TP"
    if predicted_label == 0 and actual_label == 0:
        return "TN"
    if predicted_label == 1 and actual_label == 0:
        return "FP"
    return "FN"


def topic_partition(msg):
    return TopicPartition(msg.topic, msg.partition)


def parse_label(msg):
    label = decode(msg)
    return {"transaction_id": str(label["transaction_id"]), "actual_label": int(label["actual_label"])}


class Evaluator:
    def __init__(self, ch_client, writer, dlq, offsets):
        self.ch = ch_client
        self.writer = writer
        self.dlq = dlq
        self.offsets = offsets
        # Heap of (retry_at, seq, attempts_so_far, msg, label); `seq` is a
        # tie-breaker so heapq never compares two Kafka messages.
        self.retry_queue = []
        self._seq = itertools.count()

    def due_retries(self):
        now, due = time.time(), []
        while self.retry_queue and self.retry_queue[0][0] <= now:
            _, _, attempts, msg, label = heapq.heappop(self.retry_queue)
            due.append((attempts, msg, label))
        return due

    def evaluate(self, items):
        """items: [(attempts, msg, label)]. Looks all of them up with ONE query."""
        if not items:
            return
        ids = list({label["transaction_id"] for _, _, label in items})
        found = {}
        for row in self.ch.query(PREDICTION_QUERY, parameters={"ids": ids}).result_rows:
            found.setdefault(row[0], row)  # replays may leave duplicate rows; they are identical

        retry_at = time.time() + RETRY_DELAY_SECONDS
        for attempts, msg, label in items:
            prediction = found.get(label["transaction_id"])
            if prediction is None:
                if attempts < MAX_ATTEMPTS:
                    heapq.heappush(self.retry_queue, (retry_at, next(self._seq), attempts + 1, msg, label))
                else:
                    self.dlq.send(msg, LookupError(f"no prediction after {MAX_ATTEMPTS} lookups"))
                    self.offsets.done(topic_partition(msg), msg.offset)
                continue

            tx_id, event_time, produced_at, merchant, amount, probability, predicted = prediction
            predicted, actual = int(predicted), label["actual_label"]
            self.writer.add(
                [
                    tx_id,
                    event_time,
                    produced_at,
                    merchant,
                    amount,
                    predicted,
                    actual,
                    probability,
                    int(predicted == actual),
                    classify(predicted, actual),
                    utc_now(),
                ],
                msg,
            )


def main():
    consumer = connect_consumer(TOPIC_GROUND_TRUTH, GROUP_ID, INSTANCE_ID)
    producer = connect_producer(INSTANCE_ID)
    dlq = DeadLetterQueue(producer, "evaluation_service", INSTANCE_ID)
    ch_client = connect_clickhouse(INSTANCE_ID)
    writer = BatchWriter(
        ch_client, "fraud.evaluation", COLUMNS, INSTANCE_ID, max_rows=BATCH_SIZE, max_age_seconds=BATCH_INTERVAL
    )
    offsets = OffsetTracker()
    evaluator = Evaluator(ch_client, writer, dlq, offsets)

    print(f"[{INSTANCE_ID}] Evaluation service started, waiting for ground truth...", flush=True)

    while True:
        batch = consumer.poll(timeout_ms=POLL_TIMEOUT_MS)

        fresh = []
        for messages in batch.values():
            for msg in messages:
                offsets.track(topic_partition(msg), msg.offset)
                try:
                    fresh.append((1, msg, parse_label(msg)))
                except POISON_ERRORS as e:
                    dlq.send(msg, e)
                    offsets.done(topic_partition(msg), msg.offset)

        evaluator.evaluate(fresh + evaluator.due_retries())

        if writer.due():
            for msg in writer.flush():
                offsets.done(topic_partition(msg), msg.offset)

        producer.flush()  # dead-lettered messages count as done only once Kafka has them
        offsets.forget_unassigned(consumer.assignment())
        to_commit = offsets.commit_offsets()
        if to_commit:
            try:
                consumer.commit(to_commit)
                offsets.mark_committed(to_commit)
            except CommitFailedError as e:
                print(f"[{INSTANCE_ID}] Commit skipped after rebalance: {e}", flush=True)


if __name__ == "__main__":
    main()
