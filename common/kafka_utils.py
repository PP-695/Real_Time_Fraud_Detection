"""
Kafka plumbing shared by every service.

Delivery semantics used across the pipeline: AT-LEAST-ONCE.
  * Consumers never auto-commit. A service commits an offset only after the
    work for that message is durable downstream (sent + flushed to the next
    topic, or inserted into ClickHouse). A crash therefore replays messages
    instead of silently dropping them.
  * Replays are made harmless downstream: the feature service caches the
    features it emitted per transaction_id in Redis (see common/features.py)
    and both ClickHouse tables are ReplacingMergeTree keyed on
    transaction_id (see clickhouse/init.sql).
"""

import json
import os
import time
from datetime import datetime, timezone

from kafka import KafkaConsumer, KafkaProducer
from kafka.errors import KafkaError
from kafka.structs import OffsetAndMetadata

KAFKA_BROKER = os.environ.get("KAFKA_BROKER", "kafka:9092")
TOPIC_DLQ = os.environ.get("TOPIC_DLQ", "dead_letter")

# Errors that mean "this message is bad": send it to the DLQ and move on.
# Anything else (Redis/ClickHouse/Kafka unreachable) is an infrastructure
# failure: let it propagate so the process exits, Docker restarts it, and the
# uncommitted messages are redelivered -- rather than dead-lettering good data.
POISON_ERRORS = (ValueError, KeyError, TypeError, AttributeError)


def _retry(what, instance_id, fn, attempts=30, delay=2.0):
    for _ in range(attempts):
        try:
            return fn()
        except KafkaError:
            print(f"[{instance_id}] {what} not ready, retrying...", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"{what} not available")


def connect_consumer(topic, group_id, instance_id, **overrides):
    """
    Raw-bytes consumer (no value_deserializer): decoding happens inside each
    service's try/except so one malformed message goes to the DLQ instead of
    raising out of poll() on every attempt and wedging the partition.
    """
    config = dict(
        bootstrap_servers=KAFKA_BROKER,
        group_id=group_id,
        client_id=instance_id,
        enable_auto_commit=False,
        # A brand-new consumer group starts from the beginning of the topic,
        # so messages produced before the consumer first joined are not lost.
        auto_offset_reset="earliest",
        max_poll_records=1000,
    )
    config.update(overrides)
    return _retry("Kafka", instance_id, lambda: KafkaConsumer(topic, **config))


def connect_producer(instance_id, **overrides):
    config = dict(
        bootstrap_servers=KAFKA_BROKER,
        client_id=instance_id,
        key_serializer=lambda k: None if k is None else str(k).encode("utf-8"),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        # Every topic has replication_factor=2: wait for the in-sync replicas
        # so a single broker dying right after an ack can't lose the write.
        acks="all",
        linger_ms=5,
        retries=5,
    )
    config.update(overrides)
    return _retry("Kafka", instance_id, lambda: KafkaProducer(**config))


def decode(msg):
    return json.loads(msg.value.decode("utf-8"))


class DeadLetterQueue:
    """
    Messages that can never succeed (malformed JSON, missing fields, a
    ground-truth label whose prediction never shows up) are parked on one
    shared topic with enough context to debug or replay them, instead of
    being logged and dropped.
    """

    def __init__(self, producer, stage, instance_id):
        self.producer = producer
        self.stage = stage
        self.instance_id = instance_id
        self.count = 0

    def send(self, msg, error):
        try:
            payload = msg.value.decode("utf-8")
        except Exception:
            payload = repr(msg.value)
        self.producer.send(
            TOPIC_DLQ,
            key=msg.key.decode("utf-8") if msg.key else None,
            value={
                "stage": self.stage,
                "instance_id": self.instance_id,
                "error": f"{type(error).__name__}: {error}",
                "source_topic": msg.topic,
                "partition": msg.partition,
                "offset": msg.offset,
                "payload": payload,
                "failed_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        self.count += 1
        print(
            f"[{self.instance_id}] -> DLQ ({self.count} total): {msg.topic}[{msg.partition}]@{msg.offset}: "
            f"{type(error).__name__}: {error}",
            flush=True,
        )


class OffsetTracker:
    """
    Computes safe commit offsets when messages finish OUT of order.

    The evaluation service defers ground-truth messages whose prediction has
    not landed yet, and buffers results until the next ClickHouse insert. A
    partition's committed offset may only advance past messages that are
    fully done, so per partition we commit min(unfinished offset), or
    (highest seen + 1) when nothing is outstanding.
    """

    def __init__(self):
        self.unfinished = {}  # TopicPartition -> set(offsets)
        self.next_offset = {}  # TopicPartition -> highest seen + 1
        self.committed = {}

    def track(self, tp, offset):
        self.unfinished.setdefault(tp, set()).add(offset)
        self.next_offset[tp] = max(self.next_offset.get(tp, 0), offset + 1)

    def done(self, tp, offset):
        self.unfinished.get(tp, set()).discard(offset)

    def forget_unassigned(self, assigned):
        for tp in list(self.next_offset):
            if tp not in assigned:
                self.unfinished.pop(tp, None)
                self.next_offset.pop(tp, None)
                self.committed.pop(tp, None)

    def commit_offsets(self):
        out = {}
        for tp, nxt in self.next_offset.items():
            pending = self.unfinished.get(tp)
            safe = min(pending) if pending else nxt
            if self.committed.get(tp) != safe:
                out[tp] = OffsetAndMetadata(safe, "", -1)
        return out

    def mark_committed(self, offsets):
        for tp, om in offsets.items():
            self.committed[tp] = om.offset
