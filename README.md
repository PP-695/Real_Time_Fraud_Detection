# Real-Time Fraud Detection Pipeline

A streaming fraud-detection system: synthetic card transactions flow through **Kafka**, a feature service builds 29 per-user behavioural features from state held in **Redis**, an **XGBoost** model scores them, results land in **ClickHouse**, a separate service checks every prediction against delayed ground truth, and **Grafana** shows precision, recall and latency live.

15 containers, one `docker compose up`.

```mermaid
flowchart LR
    P[2 producers] -->|key = user_id| RAW[[transactions.raw]]
    P -.->|label, 5-30 s later| GT[[ground_truth]]
    RAW --> FS[2 feature services] <--> R[(Redis<br/>per-user state)]
    FS --> FEAT[[transactions.features]] --> ML[2 ML services<br/>XGBoost, batched]
    ML --> CH[(ClickHouse)]
    GT --> EV[2 evaluation services] --> CH
    CH -.->|lookup by transaction_id| EV
    CH --> G[Grafana]
    FS & ML & EV -.->|bad messages| DLQ[[dead_letter]]
```

## Quick start

```bash
docker compose up -d --build          # ~1-2 min until data flows
open http://localhost:3000            # Grafana, admin / admin -> "Fraud Detection Overview"
```

Load test and measure (see [BENCHMARKS.md](BENCHMARKS.md)):

```bash
TX_PER_SECOND=250 docker compose up -d producer-1 producer-2   # ~500 tx/s total
docker compose run --rm benchmark --duration 90
```

Day-to-day tasks (everything runs in Docker):

```bash
make test      # 16 unit tests
make lint      # ruff lint + format check (also run by CI on every push)
make bench TPS=100   # benchmark at 100 tx/s per producer
make retrain   # re-run training + threshold recalibration (needs the Kaggle CSV in Syn_dataset/)
make reset     # wipe all data
```

> Upgrading from an older checkout? Run `docker compose down -v` once: the ClickHouse schema changed and `init.sql` only runs on an empty volume.

## Results

Measured on a **2-vCPU** Codespace running all 15 containers plus the load generator ([BENCHMARKS.md](BENCHMARKS.md)):

| Load | Latency p50 / p95 / p99 (produce → score) | Consumer lag |
|---|---|---|
| 24 tx/s | 23 / 114 / 259 ms | ≤ 26 |
| 200 tx/s | 373 / 929 / 1,888 ms | ≤ 307 |
| ~470 tx/s (capacity) | 3.1 / 6.2 / 6.8 s | stable ~1.7k |

- Batching Redis access per poll batch instead of per message raised sustained throughput **~2.6×** (from under 180 to ~470 tx/s) and cut p99 latency at 200 tx/s from 59.8 s to 1.9 s.
- **0 lost / 0 double-counted** out of 539,065 transactions across SIGKILL crash tests, a ClickHouse outage and overload runs.

**Model** (time-based 60/20/20 split, metrics on the held-out last 20%): ROC-AUC **0.842**. At the live threshold, re-projected to the live 2% fraud rate: precision 13.9%, recall 27.5%, false-alarm rate 3.5%. Details and the trade-off behind that threshold: [THRESHOLD_RECALIBRATION_REPORT.md](THRESHOLD_RECALIBRATION_REPORT.md).

![Model evaluation](docs/model_evaluation.png)

## How it stays correct

| Concern | How it's handled |
|---|---|
| Per-user ordering | Messages are keyed by `user_id`, so each user's transactions stay on one partition, in order, owned by one consumer. |
| Concurrent state updates | Each batch's Redis reads and writes are one optimistic transaction (`WATCH` + `MULTI/EXEC`); a conflicting writer forces a recompute. |
| Crashes | At-least-once delivery: offsets are committed only after results are flushed to Kafka or inserted into ClickHouse. Tested by SIGKILL-ing services mid-stream: every message was scored, none twice. |
| Duplicates from replays | Feature computation is idempotent per `transaction_id` (cached in Redis); both ClickHouse tables are `ReplacingMergeTree` and dashboards read with `FINAL`. |
| Bad input | Invalid messages, and labels whose prediction never appears, go to a `dead_letter` topic with the error and original payload. |
| Train/serve gap | The threshold is recalibrated from the training fraud rate (13%) to the live rate (2%); the served model is exactly the evaluated model (best early-stopping iteration only). |

## Repository map

| Path | What it is |
|---|---|
| `producer/` | Synthetic transaction + delayed-label generator |
| `feature_service/`, `common/features.py` | Batched, atomic, idempotent feature computation on Redis |
| `ml_service/`, `common/model.py` | Batched XGBoost scoring |
| `evaluation_service/` | Joins labels to predictions → TP/FP/TN/FN |
| `common/kafka_utils.py` | Manual-commit consumers, DLQ publisher, out-of-order offset tracking |
| `common/clickhouse_utils.py` | `BatchWriter`: micro-batched inserts with retry, shared by ML and evaluation |
| `Dockerfile`, `docker-compose.yml` | One image definition for all services; compose picks the service via build args |
| `clickhouse/`, `grafana/` | Schema, memory cap, provisioned dashboard |
| `fraud-detection-xgboost.ipynb` | Model training ([Kaggle dataset](https://www.kaggle.com/datasets/praneeth1265/synthetic-credit-card-transactions-fraud-detection), not committed) |
| `scripts/` | Threshold recalibration, benchmark, training image |
| `tests/` | pytest suite (fakeredis) |

Full design write-up, trade-offs and known limitations: [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md).

## Limitations

- At-least-once, not exactly-once: duplicates are absorbed downstream rather than prevented.
- Single ZooKeeper, Redis and ClickHouse instance; no authentication anywhere (local demo only).
- Live traffic comes from a simpler generator than the training data, so live precision/recall are higher than the model's real test-set quality. Quote the test-set numbers.
