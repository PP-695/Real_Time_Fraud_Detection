# Benchmarks

Measured with `scripts/benchmark.py` (`docker compose run --rm benchmark`). Raw results: `benchmarks/*.json`.

**Setup:** the full stack (15 containers: ZooKeeper, 2 Kafka brokers, Redis, ClickHouse, Grafana, 2× producer, 2× feature service, 2× ML service, 2× evaluation service) **plus the load generator** on one **2-vCPU / 7.8 GB** GitHub Codespace. Every topic has 2 partitions and replication factor 2; producers use `acks=all`. Each run: 30 s warm-up, 90 s measurement window, 45 s settle time so late records and delayed labels land.

**Latency** is wall-clock from the producer sending a transaction (`produced_at`) to the ML service scoring it (`scored_at`): Kafka → feature service → Redis → Kafka → XGBoost. "→ ClickHouse" adds the up-to-1-second micro-batch before the insert. All containers share one clock.

## Results

| Target load | Ingested | Scored | Latency p50 / p95 / p99 (ms) | → ClickHouse p50 / p99 (ms) | Max consumer lag | Verdict |
|---|---|---|---|---|---|---|
| 24 tx/s (default) | 24.0 tx/s | 24.0 tx/s | **23 / 114 / 259** | 578 / 1,204 | 26 | Idle |
| 200 tx/s | 199.7 tx/s | 199.7 tx/s | **373 / 929 / 1,888** | 994 / 2,548 | 307 | Keeps up |
| 500 tx/s | 468.0 tx/s | 468.0 tx/s | 3,091 / 6,160 / 6,845 | 3,577 / 7,733 | 1,761 (stable) | At capacity: keeps up, with a standing queue |
| 1,000 tx/s | 707.2 tx/s | 566.0 tx/s | 39,642 / 75,243 / 77,825 | — | 32,530 (growing) | Overloaded |

- **Sustained capacity on this host is about 470 tx/s**, with the ceiling somewhere between 470 and 570 tx/s. At the 1,000 tx/s target even the producers only reached 707 tx/s: all 15 containers and the load generator compete for 2 vCPUs (load average ~16). More cores plus more partitions and instances is the scaling path; nothing in the design is single-threaded per topic.
- **Overload degrades gracefully.** At 1,000 tx/s, lag built up in Kafka instead of anything crashing. When the load dropped, a ~110,000-message backlog drained in about 5 minutes with no restarts.
- **Dead letters:** 0 during every measured window. During overload, though, labels wait longer than the evaluation service's 30-second retry budget for their prediction and go to `dead_letter` (6,435 across all the overload runs). They can be replayed from there; a longer budget or pausing the label consumer under lag would avoid it.

## Before vs. after batching Redis access

The first version of the feature service did 3 sequential Redis round trips **per message**. The first sweep showed it was the bottleneck, so the feature service now does 3 round trips **per poll batch** (see `common/features.py`; a test proves the output and final Redis state are identical).

| At 200 tx/s | Before (per-message) | After (per-batch) |
|---|---|---|
| Scored rate | 176.5 tx/s (falling behind) | 199.7 tx/s |
| Latency p50 / p99 | 22,718 / 59,757 ms | **373 / 1,888 ms** |
| Feature-service lag | 7,278 and growing | 285 peak |
| Labels dead-lettered | 595 | 0 |

Sustained capacity went from under 180 tx/s to about 470 tx/s (**~2.6×**) on the same hardware.

## Correctness checks (run by hand, not in CI)

- **No loss, no duplicates:** after everything in this file plus SIGKILL-ing feature, ML and evaluation instances mid-stream and a ClickHouse outage, with producers stopped and the pipeline drained: **539,067** messages in `transactions.raw` − 2 deliberately malformed ones (on the DLQ) = **539,065** distinct scored transactions. Raw prediction rows = distinct IDs, so no transaction was scored twice.
- **Replays are absorbed:** after the crash test, `fraud.evaluation` held 18,149 rows for 18,060 transactions; `FINAL` (ReplacingMergeTree) returned 18,060.
- **Per-user ordering:** scanning `transactions.raw`, 0 of 51 users appear on more than one partition.
- **DLQ:** an invalid-JSON message, a message missing fields, and a label for a never-scored transaction each landed on `dead_letter` with the stage, error and original payload; the pipeline kept running.

## Live model quality (from the same runs)

| Load | Precision | Recall | F1 | Evaluated | Fraud rate |
|---|---|---|---|---|---|
| 24 tx/s | 21.7% | 51.3% | 0.305 | 2,160 | 1.8% |
| 200 tx/s | 24.7% | 53.0% | 0.337 | 17,985 | 1.8% |
| 500 tx/s | 27.2% | 58.7% | 0.372 | 42,200 | 2.1% |

These are higher than the model's held-out test-set numbers at the same 2% fraud rate (precision 13.9%, recall 27.5%) because the live producer is a simpler generator than the one behind the training data. **The test-set numbers are the honest measure of the model**; these show the evaluation loop working.

## Reproduce

```bash
docker compose up -d --build
TX_PER_SECOND=100 docker compose up -d producer-1 producer-2    # per producer -> 200 tx/s total
sleep 30
docker compose run --rm benchmark --duration 90 --settle 45 --label my-run
```
