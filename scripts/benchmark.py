"""
Measures the running pipeline over a fixed window and prints a markdown
report (also saved as JSON under benchmarks/).

    TX_PER_SECOND=250 docker compose up -d --build     # ~500 tx/s total
    docker compose run --rm benchmark --duration 120 --label 500tps

What is measured (all over transactions PRODUCED inside the window):
  * ingest rate      messages appended to transactions.raw / second (Kafka offsets)
  * scored rate      predictions written to ClickHouse / second
  * latency          produced_at -> scored_at   (Kafka + features + model)
                     produced_at -> stored_at   (+ ClickHouse micro-batching)
                     p50 / p95 / p99 / max, in milliseconds
  * consumer lag     end offset - committed offset, per consumer group,
                     sampled at the end of the window
  * model quality    precision / recall / F1 against delayed ground truth
  * dead letters     records on the dead_letter topic

All containers share the host clock, so cross-service timestamps compare
directly.
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone

import clickhouse_connect
from kafka import KafkaConsumer
from kafka.admin import KafkaAdminClient
from kafka.structs import TopicPartition

KAFKA_BROKER = os.environ.get("KAFKA_BROKER", "kafka:9092")
CLICKHOUSE_HOST = os.environ.get("CLICKHOUSE_HOST", "clickhouse")
CLICKHOUSE_PORT = int(os.environ.get("CLICKHOUSE_PORT", "8123"))

GROUPS = {
    "feature-service-group": "transactions.raw",
    "ml-service-group": "transactions.features",
    "evaluation-service-group": "ground_truth",
}


def end_offsets(consumer, topic):
    tps = [TopicPartition(topic, p) for p in consumer.partitions_for_topic(topic) or []]
    return consumer.end_offsets(tps)


def total_end_offset(consumer, topic):
    return sum(end_offsets(consumer, topic).values())


def consumer_lag(admin, consumer):
    lag = {}
    for group, topic in GROUPS.items():
        committed = admin.list_consumer_group_offsets(group)
        ends = end_offsets(consumer, topic)
        lag[group] = int(sum(end - (committed[tp].offset if tp in committed else 0) for tp, end in ends.items()))
    return lag


def ms_expr(col):
    return f"(toUnixTimestamp64Milli({col}) - toUnixTimestamp64Milli(produced_at))"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=int, default=120, help="measurement window, seconds")
    ap.add_argument(
        "--settle", type=int, default=45, help="seconds to wait after the window so stragglers and delayed labels land"
    )
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    consumer = KafkaConsumer(bootstrap_servers=KAFKA_BROKER)
    admin = KafkaAdminClient(bootstrap_servers=KAFKA_BROKER)
    ch = clickhouse_connect.get_client(host=CLICKHOUSE_HOST, port=CLICKHOUSE_PORT)

    print(f"Measuring for {args.duration}s ...", flush=True)
    raw_start = total_end_offset(consumer, "transactions.raw")
    dlq_start = total_end_offset(consumer, "dead_letter")
    t0 = time.time()
    lag_samples = []
    while time.time() - t0 < args.duration:
        time.sleep(min(10, args.duration - (time.time() - t0)) if args.duration > 0 else 0)
        lag_samples.append(consumer_lag(admin, consumer))
    t1 = time.time()
    raw_end = total_end_offset(consumer, "transactions.raw")
    lag_end = consumer_lag(admin, consumer)

    print(f"Window closed; waiting {args.settle}s for in-flight records and delayed labels ...", flush=True)
    time.sleep(args.settle)
    dlq_end = total_end_offset(consumer, "dead_letter")

    window = {"start": t0, "end": t1}
    where = (
        "produced_at >= fromUnixTimestamp64Milli(toInt64({start:Float64} * 1000)) "
        "AND produced_at < fromUnixTimestamp64Milli(toInt64({end:Float64} * 1000))"
    )

    q = ch.query(
        f"""
        SELECT count(),
               quantiles(0.5, 0.95, 0.99)({ms_expr("scored_at")}),
               max({ms_expr("scored_at")}),
               quantiles(0.5, 0.95, 0.99)({ms_expr("stored_at")}),
               max({ms_expr("stored_at")})
        FROM fraud.predictions FINAL WHERE {where}""",
        parameters=window,
    ).first_row
    n_scored, scored_q, scored_max, stored_q, stored_max = q

    e = ch.query(
        f"""
        SELECT count(), countIf(classification='TP'), countIf(classification='FP'),
               countIf(classification='TN'), countIf(classification='FN')
        FROM fraud.evaluation FINAL WHERE {where}""",
        parameters=window,
    ).first_row
    n_eval, tp, fp, tn, fn = e

    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None

    duration = t1 - t0
    result = {
        "label": args.label,
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host_cpus": os.cpu_count(),
        "window_seconds": round(duration, 1),
        "ingest_tps": round((raw_end - raw_start) / duration, 1),
        "scored_tps": round(n_scored / duration, 1),
        "scored_transactions": int(n_scored),
        "latency_ms_produce_to_score": {"p50": scored_q[0], "p95": scored_q[1], "p99": scored_q[2], "max": scored_max},
        "latency_ms_produce_to_clickhouse": {
            "p50": stored_q[0],
            "p95": stored_q[1],
            "p99": stored_q[2],
            "max": stored_max,
        },
        "consumer_lag_end": lag_end,
        "consumer_lag_max_during_window": {g: max(s[g] for s in lag_samples) for g in GROUPS}
        if lag_samples
        else lag_end,
        "evaluated_transactions": int(n_eval),
        "live_fraud_rate": round((tp + fn) / n_eval, 4) if n_eval else None,
        "live_precision": None if precision is None else round(precision, 4),
        "live_recall": None if recall is None else round(recall, 4),
        "live_f1": None if f1 is None else round(f1, 4),
        "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "dead_letters_during_run": int(dlq_end - dlq_start),
    }

    def fmt(d):
        return " / ".join(f"{d[k]:.0f}" for k in ("p50", "p95", "p99", "max"))

    print()
    print(f"| Metric | {args.label or 'value'} |")
    print("|---|---|")
    print(f"| Window | {result['window_seconds']} s on {result['host_cpus']} vCPU |")
    print(f"| Ingest rate | {result['ingest_tps']} tx/s |")
    print(f"| Scored rate | {result['scored_tps']} tx/s ({n_scored:,} transactions) |")
    print(f"| Latency produce→score p50/p95/p99/max | {fmt(result['latency_ms_produce_to_score'])} ms |")
    print(f"| Latency produce→ClickHouse p50/p95/p99/max | {fmt(result['latency_ms_produce_to_clickhouse'])} ms |")
    print(f"| Max consumer lag during window | {result['consumer_lag_max_during_window']} |")
    print(f"| Consumer lag at end | {lag_end} |")
    quality = f"{result['live_precision']} / {result['live_recall']} / {result['live_f1']}"
    print(f"| Live precision / recall / F1 | {quality} (n={n_eval:,}, fraud rate {result['live_fraud_rate']}) |")
    print(f"| Dead letters | {result['dead_letters_during_run']} |")

    os.makedirs("benchmarks", exist_ok=True)
    name = args.label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = os.path.join("benchmarks", f"{name}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
