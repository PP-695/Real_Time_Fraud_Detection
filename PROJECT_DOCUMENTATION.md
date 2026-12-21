# Real-Time Fraud Detection System — Complete Project Documentation

> This document is written so you can walk into an interview, explain this project end-to-end, and answer follow-up questions confidently. Every non-trivial technical term has a plain-English explanation in brackets the first time it shows up.

---

## 1. Project Overview

### 1.1 What is this project?

A **real-time fraud detection pipeline** — a system that simulates financial transactions happening live, computes behavioral features about each transaction as it arrives, scores it for fraud probability using a trained machine learning model, stores every scored transaction, and visualizes fraud activity on a live dashboard.

Think of it like this: every time someone swipes a card, a fraud engine somewhere has milliseconds to decide "is this normal, or should we block it?" This project is a scaled-down, self-contained version of that kind of system — the same architecture pattern real payment companies (Visa, Stripe, banks) use, built with open-source tools.

### 1.2 Why does this project exist? (the elevator pitch)

Fraud detection has two hard requirements that pull in opposite directions:

1. **It has to be fast** — a decision has to be made in real time, transaction by transaction, not in a nightly batch job.
2. **It has to be smart** — it needs to know a user's *history* (their usual spending amount, usual location, usual merchants) to tell whether *this* transaction looks abnormal for *that specific person*.

This project demonstrates how to solve both: a **streaming pipeline** (data flows continuously through a pipe, processed as it arrives, instead of being collected and processed later in bulk) does the "fast" part, and a **stateful feature engineering layer backed by Redis** (an in-memory database used here to remember per-user history between transactions) does the "smart" part, feeding a pre-trained **XGBoost model** (a fast, tree-based machine learning algorithm, very popular for structured/tabular data like this) that outputs a fraud probability.

### 1.3 The end-to-end flow in one sentence

> A **producer** generates fake but realistic transactions → pushes them onto **Kafka** (a message broker: a system that reliably passes messages from producers to consumers, decoupling the two) → a **feature service** reads each transaction, computes 29 fraud-relevant features using per-user state stored in **Redis**, and publishes them to a second Kafka topic → an **ML service** scores them with an XGBoost model loaded in the same process (no web API) and writes the scored transaction to **ClickHouse** (a columnar database built for fast analytics on large volumes of data) → an **evaluation service** later matches each prediction against the delayed true label → **Grafana** (a dashboarding/visualization web app) queries ClickHouse continuously to show live charts.

### 1.4 Why this looks good in an interview

This single project touches almost every buzzword a data/backend/ML-adjacent interviewer wants to hear about: event streaming, stateful stream processing, feature engineering, ML model serving, columnar analytics storage, containerized microservices, and observability/dashboarding. It's a genuine **microservices architecture** (an application split into small, independently deployable services that each do one job and talk to each other over the network) — not a single monolithic script.

---

## 2. Tech Stack (and why each piece was chosen)

| Component | Technology | One-liner: what it is | Why it's here |
|---|---|---|---|
| Message broker | **Apache Kafka** | A distributed log that producers write to and consumers read from, decoupling the two sides | Lets the producer and consumer run at different speeds/independently; buffers bursts of transactions |
| Coordination service | **ZooKeeper** | A coordination service Kafka (this version) relies on to manage broker metadata | Required by this version of Kafka (Kafka 7.5 here still uses the older ZooKeeper-based mode, not the newer KRaft mode) |
| In-memory state store | **Redis** | An in-memory key-value database, extremely fast, often used for caching or transient state | Stores each user's running history (average spend, last location, transaction counts) between messages — this is what makes feature engineering "stateful" |
| Data generator | Custom Python script (`producer/producer.py`) | Generates synthetic users, merchants, locations and amounts with `random` (the Faker library was listed but never used, and has been removed) | Simulates a live stream of transactions without needing real financial data |
| ML model | **XGBoost** | "Extreme Gradient Boosting" — an ensemble of decision trees trained sequentially, each correcting the previous one's errors; excellent for structured/tabular data | Industry-standard choice for fraud detection on tabular features; fast to train and to run inference with |
| Model serving | **XGBoost, in-process** (no web framework) | The Kafka consumer loop calls `model.predict()` directly in the same process | An earlier version served the model behind FastAPI over HTTP; that hop was removed to cut a network call per transaction — the model loads once at startup and scores in-process |
| Analytics database | **ClickHouse** | An open-source **columnar database** (stores data column-by-column instead of row-by-row, which makes aggregate queries like `AVG()`/`COUNT()` over millions of rows very fast) | Purpose-built for the kind of "how many frauds in the last hour" aggregate queries a dashboard needs |
| Dashboard | **Grafana** | A web application for building live, auto-refreshing charts/dashboards from a database | Turns raw ClickHouse rows into a website you can watch fraud happen on |
| Containerization | **Docker** + **Docker Compose** | Docker: packages an app and everything it needs to run into a portable "container"; Docker Compose: a tool to define and run multiple containers together as one system | 15 containers total (plus an on-demand `benchmark` container) (producer, feature service, ML service, evaluation service, kafka-init all in 2 instances where applicable; ZooKeeper, 2 Kafka brokers, Redis, ClickHouse, Grafana), each in its own isolated container, wired together with one config file |

---

## 3. High-Level Design (HLD)

### 3.1 Architecture Diagram

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion — 2 instances<br/>(disjoint user_id ranges)"]
        P[Producer<br/>producer.py]
    end

    subgraph Kafka["Kafka Cluster — 2 brokers (kafka, kafka-2)<br/>every topic: 2 partitions, replication_factor=2"]
        RAW[["transactions.raw"]]
        FEAT[["transactions.features"]]
        GT[["ground_truth"]]
        DLQ[["dead_letter"]]
    end

    subgraph FeatureLayer["Feature Service — 2 instances<br/>(consumer group)"]
        FS[compute_features<br/>common/features.py]
    end
    R[(Redis<br/>per-user state)]

    subgraph MLLayer["ML Inference Service — 2 instances<br/>(consumer group)"]
        ML[XGBoost scorer<br/>in-process, no REST hop]
    end

    subgraph EvalLayer["Evaluation Service — 2 instances<br/>(consumer group)"]
        EV[Ground-truth reconciliation<br/>TP / FP / FN / TN]
    end

    CH[(ClickHouse<br/>fraud.predictions<br/>fraud.evaluation)]
    G[Grafana Dashboard]

    P -->|transaction JSON| RAW
    P -.->|delayed confirmation| GT
    RAW --> FS
    FS <-->|read/write per-user history| R
    FS --> FEAT
    FEAT --> ML
    ML -->|batch INSERT| CH
    GT --> EV
    CH -.->|lookup prediction by tx_id| EV
    EV -->|batch INSERT| CH
    CH -->|SQL queries| G
    FS -.->|bad messages| DLQ
    ML -.->|bad messages| DLQ
    EV -.->|label with no prediction| DLQ
```
*(ZooKeeper coordinates the 2 Kafka brokers — metadata/leader-election only, not part of the data path, so omitted above to keep the flow readable. It remains a single instance and a separate point of failure from the brokers themselves; see §6.)*

### 3.2 Component responsibilities (the "who does what")

| Service | Container name(s) | Responsibility |
|---|---|---|
| `producer` | `producer-1`, `producer-2` | Each invents realistic transactions (user, amount, merchant, location, GPS coordinates, simulated event time, real `produced_at` time) at `TX_PER_SECOND` (12 by default) for a disjoint slice of simulated user IDs, publishes them to `transactions.raw` **keyed by `user_id`**, and publishes a delayed ground-truth confirmation to `ground_truth`. Injects fraud at a 2% rate. |
| `zookeeper` | `zookeeper` | Coordinates Kafka broker metadata (leader election, topic configs). Single instance — a separate point of failure from the brokers themselves. |
| `kafka` | `kafka`, `kafka-2` | Two-broker Kafka cluster; every topic has `replication_factor=2`, so losing either broker doesn't lose data or availability (verified — see §6) |
| `redis` | `redis` | Stores per-user rolling state: running mean/variance of spend, last known location/time, transaction counts, location/merchant frequency counts |
| `feature_service` | `feature-service-1`, `feature-service-2` | Consumer group reading `transactions.raw`: computes 29 ML features per transaction using Redis state (`common/features.py`, which mirrors the offline dataset generator's formulas), atomically and idempotently, and publishes the enriched record to `transactions.features` |
| `ml_service` | `ml-service-1`, `ml-service-2` | Consumer group reading `transactions.features`: scores each polled batch with one XGBoost call **in-process** (no HTTP hop), writes `(probability, predicted_label, timestamps)` to ClickHouse's `fraud.predictions` |
| `evaluation_service` | `evaluation-service-1`, `evaluation-service-2` | Consumer group reading `ground_truth`: looks up the matching prediction in ClickHouse by `transaction_id`, classifies it TP/FP/FN/TN, writes the result to `fraud.evaluation` — this is what makes live precision/recall measurable |
| `clickhouse` | `clickhouse` | Stores every scored + evaluated transaction permanently, in a schema optimized for fast aggregate queries |
| `grafana` | `grafana` | Auto-provisioned dashboard querying ClickHouse every 5 seconds to show live stats, charts and end-to-end latency |
| `benchmark` | (on demand) | `docker compose run --rm benchmark` measures throughput, latency percentiles, consumer lag and live precision/recall over a fixed window (`scripts/benchmark.py`, results in `BENCHMARKS.md`) |

### 3.3 Why a pipeline instead of "one script that does everything"?

This is a classic **separation of concerns** interview talking point:

- **Every stage is decoupled by Kafka.** If the feature service, ML service, or evaluation service crashes or falls behind, messages queue up in their topic instead of being lost — this is called **backpressure handling**. Restart any one of them and it resumes from its last committed offset. This only holds because offsets are committed **after** a message's result is durable (flushed to the next topic or inserted into ClickHouse), never automatically on a timer — see §4.2. Verified by SIGKILL-ing services mid-stream: every transaction written to Kafka was scored, none twice.
- **The ML model is served independently** (`ml_service`), not imported directly into the feature service's code. This means the model can be updated, scaled, or replaced without touching the streaming/feature-engineering logic — a real-world team would have a separate ML team owning that service.
- **ClickHouse is separate from the operational database (Redis).** Redis holds only the small amount of *live* state needed to score the *next* transaction; ClickHouse holds the full historical record for analytics. Using one database for both would be slow for one of the two use cases.

### 3.4 Data flow — concrete walkthrough of a single transaction

1. A producer creates: `{"user_id": 104, "amount": 414.39, "merchant": "BestBuy", "location": "NY", "lat": 40.7128, "lon": -74.006, "timestamp": "2026-07-19T17:23:34", "produced_at": 1797843370.123, "transaction_id": "..."}` and publishes it to `transactions.raw` with key `104`, so all of user 104's transactions go to the same partition, in order. (`timestamp` is the *simulated* event time that drives the time features; `produced_at` is the real wall-clock send time used for dashboards and latency — see §4.1.) It also schedules a delayed ground-truth confirmation (5-30s later) to the `ground_truth` topic, simulating how real fraud confirmations lag behind the transaction itself.
2. A `feature-service` instance (one of 2, in `feature-service-group`) picks it up.
3. It fetches user 104's stored history from Redis (e.g., "average spend $320, last seen in NY 3 hours ago, home location NY") and computes 29 features — is this amount unusually high for this user? (**z-score**: a statistics measure of how many standard deviations a value is from the mean) Is the travel speed since the last transaction physically impossible? Is this a new merchant? Is it night time? Etc.
4. It updates Redis with this transaction's info (new running average, new last-seen location, etc.) so the *next* transaction from user 104 sees fresh history, then publishes the enriched record to `transactions.features`.
5. An `ml-service` instance (one of 2, in `ml-service-group`) picks it up as part of a polled batch, scores the whole batch in one XGBoost call **in-process** (no HTTP hop — the model is loaded once at startup), and gets `{"probability": 0.18, "predicted_label": 0}` using the metadata-configured threshold.
6. It buffers scored rows and bulk-inserts them into ClickHouse's `fraud.predictions` table once the oldest buffered row is 1 second old (or 5,000 rows are waiting), then commits its Kafka offsets.
7. Separately, once the delayed ground-truth message for this transaction arrives on `ground_truth`, an `evaluation-service` instance looks up the matching row in `fraud.predictions` by `transaction_id`, classifies it TP/FP/FN/TN against the actual label, and inserts the result into `fraud.evaluation` — this closed loop is what makes live precision/recall measurable at all (see `THRESHOLD_RECALIBRATION_REPORT.md`).
8. Grafana, refreshing every 5 seconds, re-runs its SQL queries against ClickHouse and the charts update.

---

## 4. Low-Level Design (LLD)

### 4.1 Producer — `producer/producer.py`

**Purpose:** simulate a realistic, continuous stream of card transactions, including a small percentage of clearly fraudulent ones, without any real user data.

Runs as **2 independent instances** (`producer-1`, `producer-2`), each owning a disjoint slice of the simulated `user_id` space (100–124 and 125–150 respectively, via `USER_ID_MIN`/`USER_ID_MAX`). Each producer keeps its own simulated clock per user, so two producers generating for the same user would interleave two unrelated timelines.

**Ordering inside the pipeline** is a separate problem, solved by the message key: every transaction is sent with `key=user_id`. Kafka hashes the key to choose the partition, so all of a user's transactions land on one partition, in order, and are processed by exactly one feature-service instance. (An earlier version sent without a key, which spreads a user's transactions over both partitions; the two feature-service instances could then update the same user's Redis state at the same time and out of order. Verified fixed: scanning `transactions.raw`, 0 of 51 users appear on more than one partition.)

**Two clocks.** `timestamp` is *simulated* event time: each user's clock advances 2 s–30 min per transaction so the gaps look like the training data (whose timestamps run into the 2050s for the same reason). Because a user gets a transaction about every 2 real seconds, this clock runs roughly 7 minutes ahead per real second — after an hour it is ~16 days in the future. It is used **only** for the time/velocity features. Everything about when the pipeline handled a transaction — dashboard time filters and latency — uses `produced_at`, the real wall-clock send time. (An earlier version filtered the dashboard on the simulated clock, which made it go blank after about 25 minutes.)

Key logic:
- Maintains an in-process dictionary `user_profiles` per instance (home location, preferred merchants, last transaction time) — this is *separate* from the feature service's Redis state; the producer just uses it to generate believable behavior, not to do any fraud detection itself.
- Generates `TX_PER_SECOND` transactions/second per instance (12 by default; override with `TX_PER_SECOND=250 docker compose up -d` for load tests), spread over 20 small sends per second rather than one burst, so measured latency isn't inflated by self-made queueing.
- **2% of transactions** are deliberately fraudulent. Rather than always stacking every fraud signal at once — which would make every fraud case trivially obvious to the model and inflate live precision/recall far above what the model actually achieves on real, more varied fraud (see `model_metadata.json`'s test-set numbers) — each fraudulent transaction is randomly assigned one of **4 profiles**, each tripping a different, narrower subset of signals:
  - `obvious` — impossible travel + high-risk merchant (`Casino`/`Foreign_Site`/`Luxury_Store`) + very high amount ($1,000–$8,000)
  - `travel_only` — only the location/travel signal is anomalous
  - `merchant_only` — stays home, ordinary amount, only merchant risk is anomalous
  - `amount_only` — familiar merchant/location, only a moderately elevated amount ($600–$1,500)
- For normal (non-fraud) transactions, uses the **Haversine formula** (great-circle distance between two GPS coordinates) to sanity-check that the generated travel doesn't imply a physically impossible speed (>1,200 km/h) — if it would, the location snaps back to the user's home instead.
- Publishes each transaction as JSON to the `transactions.raw` topic via `kafka-python`'s `KafkaProducer` with `acks="all"` (wait for both replicas), bootstrapped against **both** brokers (`kafka:9092,kafka-2:9092`).
- Separately, schedules a **delayed ground-truth confirmation** for every transaction (5–30s later, tracked in a min-heap keyed by ready time) published to the `ground_truth` topic — simulating how real fraud confirmations lag behind the transaction itself. Each producer only ever confirms transactions it created itself, so the two instances can never race on the same `transaction_id`.
- Retries the Kafka connection up to 30 times with a 2-second backoff on startup (`common/kafka_utils.py`).
- Known limitation: pending ground-truth labels live in memory, so labels not yet sent when a producer stops are lost; and after a producer restart its simulated clock starts *behind* the one stored in Redis, which the feature service floors to a 0-hour gap.

### 4.2 Kafka topic design

Topics are provisioned once, up front, by the one-shot `kafka-init` service (`kafka_init/create_topics.py`) — every downstream service gates on it via `depends_on: condition: service_completed_successfully`, avoiding Kafka's default auto-create (which would give 1 partition and defeat the point of the multi-instance consumer groups below).

| Topic | Partitions | Replication factor | Written by | Read by (consumer group) |
|---|---|---|---|---|
| `transactions.raw` | 2 | 2 | producer | feature service (`feature-service-group`) |
| `transactions.features` | 2 | 2 | feature service | ML service (`ml-service-group`) |
| `ground_truth` | 2 | 2 | producer (delayed) | evaluation service (`evaluation-service-group`) |
| `dead_letter` | 1 | 2 | all three consumer services | nobody automatically — for inspection/replay |

- **2 partitions per topic** matches the 2 running instances of each downstream service — each partition is only ever consumed by one instance within a group, so this is the parallelism ceiling today.
- **Message keys:** `transactions.raw` and `transactions.features` are keyed by `user_id` (per-user ordering, single writer per user); `ground_truth` is keyed by `transaction_id`.
- **`replication_factor=2`** across the 2-broker Kafka cluster (`kafka`, `kafka-2`) means losing either broker doesn't lose data or availability — verified by actually killing `kafka-2` mid-run (§6).
- **Delivery is at-least-once.** Every consumer uses `enable_auto_commit=False` and commits only after the work for a batch is durable: the feature service after `producer.flush()`; the ML and evaluation services after a successful ClickHouse insert. (An earlier version auto-committed while rows were still sitting in an in-memory buffer, so a crash lost them; worse, a failed ClickHouse insert crashed the service *after* its offsets were committed, so those messages were never reprocessed.) The evaluation service finishes messages out of order (some wait for their prediction), so `OffsetTracker` commits, per partition, the oldest offset that isn't finished yet.
- `auto_offset_reset="earliest"`: a brand-new consumer group starts from the beginning of the topic, so messages produced before the consumer first joined aren't skipped.
- **Dead-letter queue:** a message that can never succeed — invalid JSON, missing fields, or a label whose prediction never appears within 30 s — is published to `dead_letter` with the stage, error, source topic/partition/offset and original payload, then skipped. Infrastructure errors (Redis or ClickHouse unreachable) are deliberately *not* dead-lettered: the service retries, then crashes and is restarted by Docker, and the uncommitted messages are redelivered. Messages are consumed as raw bytes and decoded inside the error handler, so one malformed message can't wedge `poll()`.
- All producers/consumers bootstrap against **both** brokers (`KAFKA_BROKER: kafka:9092,kafka-2:9092`), so they keep working if either one is unreachable.

### 4.3 Feature Service — `feature_service/feature_service.py`

Reads `transactions.raw` (consumer group `feature-service-group`, 2 instances: `feature-service-1`, `feature-service-2`), computes features via the **shared** `common/features.py` module, and publishes the enriched record to `transactions.features`. This file itself is a thin Kafka-in/Kafka-out wrapper — it polls a batch, validates each message (bad ones go to the dead-letter topic, §4.2), calls `compute_features_batch(redis_client, txs)` once for the whole batch, merges each result back onto its transaction, `producer.send()`s it onward, then flushes and commits. The actual feature logic — the interesting part — lives in `common/features.py`:

**Batched, atomic and idempotent Redis updates.** A whole poll batch costs three Redis round trips: `WATCH` the state key of every user in the batch; one pipelined read of each user's state, counts, recent transaction times and the batch's idempotency records; then one `MULTI/EXEC` with all the writes. In between, each user's transactions are processed **in order** against an in-memory copy of that user's history (`build_features()` is a pure function), which is only safe because keying by `user_id` guarantees that one instance owns each user. The first version did those three round trips *per message* and topped out around 180 tx/s on a 2-vCPU host; batching removed that ceiling (see `BENCHMARKS.md`).
- *Atomic:* if anything modified one of those users between the `WATCH` and the `EXEC` (possible for a moment during a consumer-group rebalance), `EXEC` aborts and the batch is recomputed from fresh state instead of overwriting the other update.
- *Idempotent:* the emitted features are stored as `tx:{transaction_id}:features` in the same `MULTI/EXEC`. A message redelivered after a crash finds that record and gets the *same* features back without counting the transaction a second time.
- *Tested* (`tests/test_features.py`): a mixed stream (interleaved users, a replay, an in-batch duplicate, an out-of-order event) processed in uneven batches produces exactly the same features **and** the same final Redis state as one-at-a-time processing; the concurrent-writer test was confirmed to fail when `WATCH` is removed.

**Time-based features** (no state needed): `hour`, `day_of_week`, `is_weekend`, `is_night` (11pm–5am).

**Velocity features using a Redis Sorted Set** (a Redis data structure that stores members ordered by a numeric score — here, the score is the transaction's Unix timestamp):
- Key: `user:{id}:tx_times`.
- `ZCOUNT` (count members whose score falls in a range) counts how many of that user's *past* transactions (strictly before this one) fall in the last 1 hour / 24 hours → `tx_count_1h`, `tx_count_24h`.
- Only *after* counting is the current transaction added (`ZADD`, member = `transaction_id`) — this matters, because the offline training data generator counts velocity the same "before this transaction" way — and anything older than 24h (simulated time) is trimmed (`ZREMRANGEBYSCORE`) so the set doesn't grow forever.

**Per-user running state, stored in a Redis Hash** (key `user:{id}:state`):
- `tx_count` (count of *prior* transactions, not including this one), running sum and sum-of-squares of amount (`total_amount`, `total_amount_sq` — see the z-score formula below), last latitude/longitude/timestamp/location/merchant, and `home_location` (recomputed each time as the user's *most frequent* location so far, not just the first one seen).
- There's no separate "first transaction" branch — a brand-new user simply has an empty Redis hash, and every `.get(field, default)` naturally falls back to the same defaults the training generator's fresh in-memory dict would have. This mirrors `Syn_dataset/dataset_generator.py`'s `build_features()` exactly, which also has one unified formula path rather than a special-cased cold start.

**Amount anomaly (z-score) features**, computed only once a user has more than 5 prior transactions (matching the training data's own rule — too little history makes a z-score meaningless):
```
avg = total_amount / tx_count
variance = (total_amount_sq / tx_count) - avg**2
std = max(variance, 0) ** 0.5
amount_zscore = (amount - avg) / max(std, 1.0)   # std floored at 1.0 to avoid blow-ups
```
Important subtlety: **`total_amount`/`total_amount_sq`/`tx_count` reflect history strictly *before* this transaction** — otherwise every transaction would be compared against a baseline that already includes itself, which would understate how anomalous it really is. Redis state is updated *after* all features for the current transaction are computed. A defensive `max(..., 0.0)` floor on `hours_since_last_tx` handles the one remaining source of a negative delta — a producer restart, whose simulated clock restarts behind the stored one — since `log1p()` can't take a negative.

**Location & travel features:**
- `distance_from_last_tx` via the Haversine formula (capped at 20,000 km).
- `travel_speed = distance / hours_since_last_tx` (capped at 10,000 km/h).
- `is_impossible_travel = 1` if that implied speed exceeds **800 km/h** (faster than a commercial jet) — a classic, intuitive fraud signal: "this person can't physically be in two far-apart places within that time gap."
- `location_mismatch_home` / `location_mismatch_last`, `location_frequency` (what fraction of this user's past transactions were at this same location), `is_new_location`.
- `home_location` isn't fixed at the user's first-ever location — it's **recomputed after every transaction** as whichever location has the highest running count for that user (an evolving "mode", not a frozen first-seen value).

**Merchant features:** `merchant_risk` is a **3-level scale** (3 = high-risk: `Casino`, `Foreign_Site`; 2 = medium-risk: `Luxury_Store`, `Electronics_Hub`; 1 = everything else), `merchant_frequency`, `is_new_merchant` — same frequency-counting pattern as location, using a second Redis hash (`user:{id}:merch_counts`).

### 4.4 ML Inference Service — `ml_service/ml_inference_service.py`

Reads `transactions.features` (consumer group `ml-service-group`, 2 instances: `ml-service-1`, `ml-service-2`) and scores each message **in-process** — there is no HTTP API here at all. (An earlier version of this project routed scoring through a FastAPI `/predict` endpoint; that hop was removed since the model runs fine in the same process as the Kafka consumer and it cuts one network call per transaction.)

- Loads the XGBoost model (`fraud_model.json`) and `model_metadata.json` **once at process startup**, not per-message — model loading is the expensive part, so it's done exactly once per instance and reused for every prediction.
- For each polled batch, builds a matrix in the exact `feature_columns` order from the metadata, wraps it in an XGBoost **DMatrix**, scores the whole batch in **one** `predict()` call, and compares each probability against the **optimal threshold** (`0.703`, recalibrated for live fraud prevalence — see §4.6) to produce a binary `predicted_label`.
- Scoring goes through `common/model.py`, shared with the recalibration script, which passes `iteration_range=(0, best_iteration + 1)` if a model file still contains trees grown past the best early-stopping iteration. (The original model file had 39 trees but `best_iteration=8`: the notebook evaluated 9 trees while the service scored with 39. The notebook now saves only the best trees, so this is a guard.)
- Records three wall-clock timestamps per row — `produced_at` (from the producer), `scored_at`, `stored_at` — so end-to-end latency is measured, not estimated.
- The model file and metadata are mounted into the container as **read-only volumes** rather than baked into the image — you can swap in a retrained model by replacing the file on the host, without rebuilding the image.
- **Batch inserts into ClickHouse's `fraud.predictions`** rather than one `INSERT` per transaction: buffers scored rows and flushes when the oldest buffered row is `BATCH_INTERVAL` (1 s) old or `BATCH_SIZE` (5,000) rows are waiting — a standard **micro-batching** trade-off between latency and write throughput (every ClickHouse INSERT creates a new data part on disk). The time check runs on every `poll()` wake-up, and `poll()` returns after 200 ms even when no messages arrive, so a quiet stream still flushes on time. (An earlier version only checked the timer when a new message arrived, so the last rows sat in memory indefinitely when traffic stopped.) Failed inserts are retried with backoff; after 5 failures the service exits and is restarted, and nothing in the buffer was committed, so it is all redelivered.

### 4.5 Evaluation Service — `evaluation_service/evaluation_service.py`

Reads `ground_truth` (consumer group `evaluation-service-group`, 2 instances) and closes the loop: for each ground-truth confirmation, it looks up the matching row in `fraud.predictions` by `transaction_id`, classifies it against the real `actual_label`, and writes the result to `fraud.evaluation`. This is what makes live precision/recall on the Grafana dashboard a real, measurable number instead of just the model's offline test-set claim.

- **Classification:** `TP`/`TN`/`FP`/`FN` from comparing `predicted_label` vs `actual_label`.
- **Batched lookups:** all labels from one `poll()` (plus any retries that are due) are looked up with a single `WHERE transaction_id IN (...)` query instead of one query per label.
- **Retry queue for late-arriving predictions:** a ground-truth message can arrive before the ML service has inserted the corresponding row. Rather than blocking the consume loop with `sleep()`, an unresolved lookup is pushed onto a min-heap of `(retry_at, seq, attempts, message, label)` and retried every second for up to 30 attempts. `seq` (from `itertools.count()`) is a tie-breaker so `heapq` never compares two messages.
- After 30 failed attempts the label goes to the `dead_letter` topic.
- **Safe offset commits:** because deferred labels finish out of order, `OffsetTracker` (`common/kafka_utils.py`) commits, per partition, the oldest offset that is still pending (waiting for a retry, or buffered but not yet inserted). A crash therefore replays some already-evaluated labels, which `ReplacingMergeTree` deduplicates (§4.8).
- **Batch inserts** into `fraud.evaluation` using the same 1-second / 5,000-row rule as the ML service.

### 4.6 The Model — training, features, and metrics

The model is trained by `fraud-detection-xgboost.ipynb` on the public Kaggle dataset [`praneeth1265/synthetic-credit-card-transactions-fraud-detection`](https://www.kaggle.com/datasets/praneeth1265/synthetic-credit-card-transactions-fraud-detection) (`fraud_dataset_5l.csv`, 500,000 rows — "5L" is Indian numbering shorthand for 5 *lakh* = 500,000). The CSV is not committed (it's 120 MB; `Syn_dataset/` is in `.gitignore`); download it into `Syn_dataset/` to retrain. The generator script that built it (`dataset_generator.py`) is not in this repository. To retrain headlessly (re-runs the notebook, installs the model, recalibrates the threshold): `make retrain`. Training is deterministic (`random_state=42`): re-running it reproduces the same model file byte for byte.

**Algorithm:** XGBoost (gradient-boosted decision trees). Key training hyperparameters from `model_metadata.json`:
- `n_estimators=300` (300 trees), `max_depth=6`, `learning_rate=0.05`
- `scale_pos_weight≈6.66` — a technique to compensate for **class imbalance** (fraud is much rarer than legitimate transactions in the training data — roughly 1-in-7 weighting tells the model "treat missing a fraud case as ~6.66x worse than a false alarm")
- `eval_metric="auc"` with `early_stopping_rounds=30` (stop training once **validation** AUC stops improving for 30 rounds, to avoid **overfitting** — memorizing the training data instead of learning generalizable patterns). Training stops at the best iteration, 16 → **17 trees**, and only those trees are saved.
- **Time-based 60/20/20 split** (train / validation / test, sorted by timestamp): the threshold is chosen on validation, metrics are reported on test, and the test set is used for nothing else. (An earlier version early-stopped on the *test* set, which leaked it into training; fixed and retrained.)

**The 29 features** (grouped, matching `model_metadata.json`'s `feature_columns`):
- *Amount:* `amount`, `amount_log` (log-transformed, since raw dollar amounts are heavily right-skewed), `amount_zscore`, `amount_ratio_to_avg`, `is_round_amount`, `is_very_high`
- *Time:* `hour`, `day_of_week`, `is_weekend`, `is_night`
- *Recency/velocity:* `hours_since_last_tx`, `hours_since_last_tx_log`, `is_rapid_tx`, `tx_count_1h`, `tx_count_24h`, `total_tx_count`, `is_first_tx`
- *Location:* `location_mismatch_home`, `location_mismatch_last`, `distance_from_last_tx`, `distance_from_last_tx_log`, `travel_speed`, `travel_speed_log`, `is_impossible_travel`, `location_frequency`, `is_new_location`
- *Merchant:* `merchant_risk`, `merchant_frequency`, `is_new_merchant`

**Reported performance** (from `model_metadata.json`, on the held-out test split — the last 20% of rows by time — which has a **13% fraud rate**; see the calibration note below for why that number matters):

| Metric | Value | Plain meaning |
|---|---|---|
| **AUC** (Area Under the ROC Curve) | 0.842 | Probability the model ranks a random fraud case as riskier than a random legit case; 0.5 = coin flip, 1.0 = perfect |
| **AP** (Average Precision) | 0.462 | Similar to AUC but more informative on imbalanced data — summarizes the precision/recall curve |
| **F1** at the notebook threshold (0.50) | 0.432 | Harmonic mean of precision and recall — balances "catching fraud" vs "not crying wolf" |
| **Precision** | 0.294 | Of everything flagged as fraud, ~29% actually was fraud — **on the 13%-fraud test set only, see below** |
| **Recall** | 0.815 | Of all actual fraud, the model catches ~81% of it |
| **False alarm rate** | 0.296 | ~30% of legitimate transactions get incorrectly flagged |

Train AUC is 0.845 vs. test 0.842, so the model is not overfitting; the ceiling comes from the dataset itself (its labels are generated probabilistically with injected noise).

**Why this precision/recall trade-off is a deliberate, defensible choice (great interview talking point):** in fraud detection, missing real fraud (a **false negative**) is usually far more costly than a false alarm (a **false positive**) — a false alarm might mean a small manual review, while a missed fraud means real money lost. The `scale_pos_weight` and the chosen decision threshold were tuned to **favor recall over precision** — catch a high fraction of fraud even if it means a decent chunk of false alarms. This is the standard trade-off framing to bring up if asked "why not just get 99% accuracy?" — with fraud this rare, a model that predicts "never fraud" would already be >95% accurate and completely useless; **accuracy is the wrong metric** for imbalanced problems like this, which is why AUC/precision/recall/F1 are used instead.

**⚠️ Threshold recalibration — training prevalence vs. live prevalence (important, and a great "what did you debug" interview story):** `dataset_generator.py` injects synthetic fraud at a 5% base rate, which (after probabilistic labeling/noise) yields the ~13% `fraud_label` rate seen above. `producer/producer.py`, which simulates *live* traffic, injects fraud at only **2%**. Recall is prevalence-invariant (it's computed only over the positive class), so it transfers from the 13%-fraud test set to the 2%-fraud live stream basically unchanged. **Precision is not** — it depends on how many legitimate transactions surround each fraud case, so the same model, at the same threshold, looks dramatically worse on precision once deployed against rarer real-world fraud. Concretely, the original threshold (0.51) reprojects via Bayes' theorem (`precision(π) = π·TPR / (π·TPR + (1-π)·FPR)`) from 29.5% precision at 13% prevalence down to **~5.4% precision at 2% prevalence** — matching what was actually observed live. Retraining doesn't fix this — only `optimal_threshold` in `model_metadata.json` is recalibrated (via `scripts/recalibrate_threshold.py`) to **0.703**, chosen **on the validation split** as the threshold maximizing F1 subject to a 10% precision floor *at the real 2% live prevalence*, and **reported on the test split**: precision ~14%, recall ~28%, false alarm rate 3.5% (under `model_metadata.json` → `performance_live_2pct`). Full derivation: `THRESHOLD_RECALIBRATION_REPORT.md`.

**Train/serve parity:** the live feature service's feature engineering (`common/features.py`) was rewritten to mirror `dataset_generator.py`'s formulas exactly — `merchant_risk`'s 3-level scale, the `is_night`/`is_round_amount`/`is_very_high` thresholds, the 720-hour and 20,000 km cold-start/cap constants, the 800 km/h impossible-travel threshold, the "history excludes the current transaction" convention for counts/frequencies, and the evolving (mode-based) `home_location` — are now identical on both sides. This was verified by rebuilding the feature service and inspecting live ClickHouse rows (e.g. `merchant_risk` now cleanly maps `Casino`/`Foreign_Site` → 3, `Luxury_Store`/`Electronics_Hub` → 2, everything else → 1, with no stray 0/1 values). Caveat: `dataset_generator.py` is not in this repository, so parity can't be re-checked from the repo alone.

**Live vs. offline quality.** The live producer is a different, simpler generator than the one behind the training CSV, so live precision/recall on the dashboard are *higher* than the test-split numbers (see `BENCHMARKS.md`). The test-split numbers are the honest measure of the model; the live numbers measure the pipeline's evaluation loop on this simulator.

### 4.7 Redis — data model summary

| Key pattern | Type | Purpose |
|---|---|---|
| `user:{id}:state` | Hash | Running stats: prior tx count, amount sum/sum-of-squares, last lat/lon/timestamp/location/merchant, home location (recomputed each write) |
| `user:{id}:loc_counts` | Hash | `{location: count}` — for location frequency / new-location detection |
| `user:{id}:merch_counts` | Hash | `{merchant: count}` — for merchant frequency / new-merchant detection |
| `user:{id}:tx_times` | Sorted Set | Recent transaction IDs, scored by (simulated) Unix time, trimmed to a rolling 24h window — for velocity features |
| `tx:{transaction_id}:features` | String (JSON), 1h TTL | Idempotency record: the features already emitted for this transaction, returned as-is on redelivery |

Redis runs with `appendonly yes` on a named volume, so per-user history survives restarts instead of every user silently resetting to "first transaction".

Redis was chosen over just querying ClickHouse for this because **this state needs sub-millisecond read/write for every single transaction**, and it's small, transient, "hot" data — a textbook use case for an in-memory key-value store rather than a disk-backed analytical database.

### 4.8 ClickHouse — schema design

The schema is split into **two purpose-built tables** rather than one wide table — each one's `ORDER BY` is chosen for the specific access pattern that hits it (`clickhouse/init.sql`):

```sql
-- Point-lookup-optimized: the evaluation service looks predictions up by
-- transaction_id, so transaction_id must lead ORDER BY.
CREATE TABLE fraud.predictions (
    transaction_id String, user_id UInt32, event_time DateTime,
    merchant LowCardinality(String), amount Float64,
    fraud_probability Float64, predicted_label UInt8, threshold Float64,
    produced_at DateTime64(3, 'UTC'),   -- producer send time (real clock)
    scored_at   DateTime64(3, 'UTC'),   -- model returned a score
    stored_at   DateTime64(3, 'UTC')    -- batch written to ClickHouse
)
ENGINE = ReplacingMergeTree
ORDER BY (transaction_id);

-- Time-range-optimized: Grafana filters on produced_at.
CREATE TABLE fraud.evaluation (
    transaction_id String, event_time DateTime, produced_at DateTime64(3, 'UTC'),
    merchant LowCardinality(String), amount Float64,
    predicted_label UInt8, actual_label UInt8, fraud_probability Float64,
    correct_prediction UInt8, classification LowCardinality(String),  -- 'TP'/'TN'/'FP'/'FN'
    evaluated_at DateTime64(3, 'UTC')
)
ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMMDD(produced_at)
ORDER BY (produced_at, transaction_id);
```

- **`ReplacingMergeTree`** is a MergeTree variant that collapses rows with the same `ORDER BY` key during background merges. Because delivery is at-least-once, a crash can insert the same transaction twice; this makes that harmless. Merges are eventual, so queries that must not double-count use `FINAL` (all dashboard queries do). `evaluation` is keyed on `produced_at` copied from the prediction row — not `now()` — so a replayed evaluation has exactly the same key as the original. In the crash test, `fraud.evaluation` held 18,149 rows of which 89 were replays; `FINAL` returned 18,060.
- **Two clocks:** `event_time` is the producer's simulated clock (feature input only); `produced_at` is real time. Dashboards and latency use `produced_at`.
- **`fraud.predictions`** is deliberately narrow (no engineered features persisted — only the prediction output) and ordered by `transaction_id` because its only query pattern is a point lookup by ID, done once per ground-truth confirmation by the evaluation service. Sorting it by time instead would mean every one of those lookups scans the whole table.
- **`fraud.evaluation`** is the table most Grafana panels query, so it's ordered `(produced_at, transaction_id)` and partitioned by day — the standard shape for a table whose queries are almost all "aggregate over a time range," letting ClickHouse skip whole blocks/partitions outside the queried window.
- **Memory:** ClickHouse sizes its memory budget from the *host's* RAM (90% by default), not the container's `mem_limit`. With the original 768 MB limit on a 7.8 GB host it was OOM-killed under load (`OOMKilled=true`). `clickhouse/low_memory.xml` caps it at 768 MiB inside a 1 GB container (it idles at ~450–520 MiB) and disables unused internal log tables, so an oversized query now fails with `MEMORY_LIMIT_EXCEEDED` instead of killing the server.
- Choosing the sort key per table for its actual query pattern — rather than one shared schema for everything — is a deliberate ClickHouse-specific trade-off: the 29 raw engineered features never get persisted at all, since nothing here needs to query by them after the fact.

### 4.9 Grafana — dashboard design

- **Datasource:** the official `grafana-clickhouse-datasource` plugin, auto-installed via the `GF_INSTALL_PLUGINS` environment variable, connecting over ClickHouse's **native protocol** on port 9000 (faster, binary protocol, vs. the HTTP interface on port 8123).
- **Provisioning:** both the datasource and the dashboard itself are defined as YAML/JSON files under `grafana/provisioning/` and mounted into the container. This means the whole dashboard is **"infrastructure as code"** — nobody has to manually click through the Grafana UI to set it up; `docker compose up` reproduces the exact same dashboard every time.
- **Panels** (querying `fraud.predictions` and `fraud.evaluation`, all with `FINAL`): Prediction Count (all-time), Evaluation Count (time range), Fraud Rate (%), Accuracy (%), Precision (%), Recall (%), True Positives, True Negatives, False Positives, False Negatives, Transactions/sec (Scored), Predicted Frauds/sec, Confirmed Frauds/sec, a Fraud Probability Distribution histogram, **End-to-end latency p50/p95/p99** and a **p95 latency** stat — i.e. the dashboard is built around the **confusion matrix** the evaluation service produces and measured latency, not just raw transaction counts.
- Every time filter is on `produced_at` (real time); the default range is the last 15 minutes. Auto-refreshes every 5 seconds.

### 4.10 Docker Compose — how it all gets wired together

- One `docker-compose.yml` at the repo root defines **15 containers** — ZooKeeper, 2 Kafka brokers, the one-shot `kafka-init`, Redis, ClickHouse, Grafana, 2 producer instances, 2 feature-service instances, 2 ML-service instances, and 2 evaluation-service instances — all on a single custom bridge network (`fraud-net`). Containers reach each other by service name (e.g. `kafka:9092`, `redis:6379`, `clickhouse:8123` — Docker's built-in DNS resolves these to the right container).
- **Explicit `mem_limit`s and shrunk JVM heaps** on ZooKeeper/Kafka/ClickHouse (see the comment block at the top of `docker-compose.yml`) — with 15 containers on one host, Confluent's default heap sizes were enough to get Kafka OOM-killed during validation; the demo's actual throughput needs nowhere near the defaults.
- **One `Dockerfile` for every Python service.** Compose passes two build args (`SERVICE`, `SCRIPT`), and the image copies that service's pinned `requirements.txt`, the shared `common/` package and its entry script. Images build from the repo root, with a `.dockerignore` that keeps the 120 MB dataset and `.git` out of the build context.
- **Shared settings are YAML anchors** (`x-app`, `x-kafka-env`, …), so each of the 8 application instances only states what is unique to it (its `INSTANCE_ID`, and the producers' user ranges). The resolved config (`docker compose config`) was confirmed identical before and after this refactor.
- **No `HEALTHCHECK`s are defined** currently — readiness is handled entirely by each service's own retry/backoff loop on startup (waiting for Kafka/Redis/ClickHouse to accept connections), not by Docker-level health status.
- **`depends_on`** controls *start order* only — it does **not** guarantee the dependency is actually *ready* to accept connections yet. `kafka-init` is the one exception, gated on `condition: service_completed_successfully` so topics definitely exist before any producer/consumer starts; every other service relies on its own retry/backoff loop instead of `depends_on` alone.
- **Named volumes** (`clickhouse_data`, `grafana_data`, `redis_data`) persist data across container restarts — without them, restarting a container would wipe its data since containers are otherwise ephemeral.
- **`restart: unless-stopped`** on every long-running service — including ZooKeeper, both Kafka brokers, Redis and ClickHouse — means Docker restarts a crashed container automatically and brings the whole stack back after a host reboot. (Previously only the Python services had it; after a reboot they came back to find Kafka, Redis and ClickHouse still down.)

---

## 5. Design Decisions & Trade-offs (common interview follow-ups)

**Q: Why Kafka instead of just writing directly from the producer to the consumer, or to the database?**
A: Kafka decouples producer and consumer rates and gives durability — if the consumer is down for maintenance or crashes, transactions aren't lost, they queue up in Kafka and get processed once it's back. It also would let you add more consumers later (e.g., one for fraud scoring, another for a separate audit log) without touching the producer at all.

**Q: Why Redis for state instead of just querying ClickHouse for "this user's last transaction"?**
A: Every single transaction needs a read + write of user state, hundreds of times per second (see `BENCHMARKS.md`). ClickHouse is a columnar analytics store optimized for scanning millions of rows in bulk, not for single-row point lookups/updates at that frequency — Redis, an in-memory key-value store, is built exactly for this access pattern (O(1)-ish reads/writes).

**Q: Why ClickHouse instead of Postgres/MySQL for storage?**
A: The dashboard's queries are almost all aggregates over large time ranges (`COUNT()`, `AVG()`, `GROUP BY minute`). Columnar databases like ClickHouse read only the columns a query touches, compress well, and are dramatically faster for this workload than row-oriented databases, at the cost of being worse for single-row transactional updates — which is fine here, since this table is insert-only.

**Q: Why batch inserts instead of one insert per transaction?**
A: ClickHouse documentation explicitly recommends batching — issuing thousands of tiny single-row inserts per second creates excessive background merge work and hurts performance. Buffering for up to 1 second (or 5,000 rows) is a simple, standard micro-batching trade-off between latency and throughput — and it's why produce→ClickHouse latency is about a second higher than produce→score latency in the benchmarks.

**Q: Why XGBoost instead of a neural network / logistic regression?**
A: The data here is tabular (rows and columns, not images/text/sequences) — gradient-boosted trees like XGBoost are consistently state-of-the-art for tabular data, train fast, need less data than deep learning, and are more interpretable (feature importances) than a neural net, which matters in fraud (regulators/analysts want to know *why* a transaction was flagged).

**Q: How would you scale this to handle 1000x the transaction volume?**
A: Increase partition counts on `transactions.raw` / `transactions.features` / `ground_truth`, and add more instances to whichever consumer group is the bottleneck (`feature-service-group`, `ml-service-group`, `evaluation-service-group`) — each partition is only ever read by one consumer within a group, so more partitions + more replicas = parallel processing, and today's 2/2 split is nowhere near that ceiling. None of these services expose an HTTP API to scale behind a load balancer anymore — scaling is purely "add container replicas." ClickHouse can be **sharded** (data split across multiple servers) and **replicated**. Redis can be clustered.

**Q: What happens if the ML service (or feature service, or evaluation service) is down or throws on a message?**
A: It depends on *what* failed. **Bad data** (invalid JSON, missing fields, a label whose prediction never appears) goes to the `dead_letter` topic with the error and original payload, and processing continues. **Broken infrastructure** (Redis/ClickHouse down) is retried; if it stays down the service exits, Docker restarts it, and because offsets are only committed after durable writes, every uncommitted message is redelivered. Redelivery is safe because the feature service is idempotent per `transaction_id` and both ClickHouse tables deduplicate. Tested by injecting malformed messages (they landed on the DLQ with a clear error) and by SIGKILL-ing feature/ML/evaluation instances mid-stream (18,477 messages in Kafka → 18,475 scored + 2 dead-lettered, none counted twice).

---

## 6. Known Limitations & What You'd Improve (great material for "what would you do differently?")

Being able to critique your own project's rough edges is one of the strongest signals in an interview — it shows real understanding, not memorized talking points. This project's honest limitations:

1. **At-least-once, not exactly-once.** Duplicates are made harmless (idempotent features, `ReplacingMergeTree`), not prevented. True exactly-once would need Kafka transactions spanning consume → produce, which `kafka-python` doesn't support. `ReplacingMergeTree` deduplicates eventually, so ad-hoc queries without `FINAL` can briefly double-count.
2. **The dead-letter topic has no consumer** — records are kept for inspection, but there is no replay tool yet. This matters under overload: a label waits at most 30 s for its prediction, so when the feature service falls further behind than that (above ~500 tx/s on the 2-vCPU test host), labels go to the DLQ — 6,435 of them across the overload benchmark runs. A replay tool, a longer retry budget, or pausing the `ground_truth` consumer while upstream lag is high would fix it.
3. **Capacity is about 470 tx/s on a 2-vCPU host** with all 15 containers and the load generator co-located (`BENCHMARKS.md`). Beyond that, lag builds up in Kafka (safely, and it drains afterwards) rather than anything failing.
4. **No authentication/security** — Grafana uses default `admin/admin`, Kafka/Redis/ClickHouse have no auth enabled. Fine for a local demo, not for anything internet-facing.
5. **Tests are unit-level only** — `tests/` (16 tests) covers feature computation, batch-vs-sequential equivalence, idempotent replay, the concurrent-update path, input validation, offset tracking, TP/FP/TN/FN classification and the model's iteration range (`make test`; CI runs them plus `ruff` on every push). There is no automated end-to-end test; the crash/DLQ checks in this document were run by hand.
6. **No model retraining/versioning pipeline** — the model is a static file; a production system would have a scheduled retraining job and a model registry (e.g., MLflow) to track versions and roll back if a new model underperforms.
7. **Single point of failure — partially addressed for Kafka, still open elsewhere.** Kafka now runs 2 brokers (`kafka`, `kafka-2`) with every topic (including the internal `__consumer_offsets`) at `replication_factor=2`, and all producers/consumers bootstrap against both brokers (`KAFKA_BROKER: kafka:9092,kafka-2:9092`). Verified by actually killing `kafka-2` mid-run: produce/consume (including via a real consumer group) kept working against the surviving broker with zero message loss. ZooKeeper (the coordination layer Kafka depends on), Redis, and ClickHouse remain single instances with no replication — any one of *those* dying still takes that service down until it restarts. The whole stack uses about 2 GB of RAM; benchmarks ran on a 2-vCPU / 7.8 GB host, where CPU, not memory, is the limit.
8. **Feature engineering is still duplicated** — `common/features.py` (imported live by `feature_service`) intentionally mirrors `Syn_dataset/dataset_generator.py`'s formulas (used offline to build the training dataset) by hand rather than both importing one shared module; `dataset_generator.py` doesn't import from `common/` at all. The two were carefully aligned once (§4.6's train/serve parity note), but nothing enforces they stay aligned if either changes. The more maintainable fix would have the offline generator import `common/features.py` directly, so there is exactly one implementation to change when a feature definition evolves.

---

## 7. Quick Reference: File-by-File Map

```
Real_Time_Fraud_Detection/
├── docker-compose.yml               # Wires all 15 containers together (shared settings via x-* anchors)
├── Dockerfile                       # ONE image definition for every Python service (build args pick the service)
├── Makefile                         # make up / down / reset / test / lint / format / bench / retrain
├── pyproject.toml                   # ruff (lint + format) and pytest config
├── .github/workflows/ci.yml         # CI: lint, format check, tests, compose validation
├── .dockerignore                    # Keeps the dataset and .git out of image builds
├── README.md                        # Quick start, architecture, benchmark results
├── BENCHMARKS.md                    # Measured throughput / latency / lag at 4 load levels
├── benchmarks/                      # Raw JSON from each benchmark run
├── common/                          # Shared by all services (copied into every image)
│   ├── features.py                  # compute_features_batch(): batched, atomic, idempotent Redis feature state
│   ├── kafka_utils.py               # Consumer/producer config, DLQ publisher, OffsetTracker, POISON_ERRORS
│   ├── clickhouse_utils.py          # ClickHouse connection + BatchWriter (micro-batching, insert retry)
│   └── model.py                     # Model loading + scoring shared by ml_service and scripts/
├── kafka_init/create_topics.py      # One-shot: creates the 4 topics (incl. dead_letter) before anything else starts
├── producer/producer.py             # Synthetic transactions + delayed ground truth -> Kafka (2 instances)
├── feature_service/feature_service.py        # transactions.raw -> features -> transactions.features (2 instances)
├── ml_service/
│   ├── ml_inference_service.py      # transactions.features -> XGBoost (in-process) -> fraud.predictions (2 instances)
│   ├── fraud_detection_model.json   # The trained model (best early-stopping iteration only)
│   └── model_metadata.json          # Feature list, threshold, training params, test metrics
├── evaluation_service/evaluation_service.py  # ground_truth -> lookup + TP/FP/FN/TN -> fraud.evaluation (2 instances)
│   (each service folder also has its own pinned requirements.txt)
├── clickhouse/
│   ├── init.sql                     # Creates fraud.predictions and fraud.evaluation on first boot
│   └── low_memory.xml               # Caps ClickHouse memory below its container limit
├── grafana/provisioning/            # ClickHouse datasource + dashboard JSON
├── scripts/
│   ├── recalibrate_threshold.py     # Picks optimal_threshold for live (2%) prevalence: select on val, report on test
│   ├── benchmark.py                 # Throughput / latency / lag / live-metrics measurement
│   ├── Dockerfile.training          # Image for re-running the notebook + recalibration
│   └── Dockerfile.benchmark
├── tests/                           # pytest unit tests (fakeredis, no Docker needed)
├── docs/model_evaluation.png        # PR curve, threshold sweep, score distribution, training curve
├── Syn_dataset/                     # (gitignored) put fraud_dataset_5l.csv here to retrain
├── fraud-detection-xgboost.ipynb    # Trains the model (time-based split, validation early stopping)
└── THRESHOLD_RECALIBRATION_REPORT.md
```

---

## 8. How to Run It (for a live demo in an interview)

```bash
docker compose up -d --build
# 15 containers total -- ZooKeeper, 2 Kafka brokers, kafka-init, Redis, ClickHouse,
# Grafana, and 2 instances each of producer/feature-service/ml-service/evaluation-service.
# kafka-init gates every downstream service until topics exist, so give it 30-60 seconds.
```

- Grafana dashboard: **http://localhost:3000** (login `admin` / `admin` — change this if you ever expose it beyond localhost, see §6)
- ClickHouse HTTP interface: **http://localhost:8123** (for ad-hoc `SELECT`s against `fraud.predictions` / `fraud.evaluation`)

None of the services expose an HTTP API of their own anymore — the ML service scores in-process now rather than behind FastAPI — so Grafana and ClickHouse's own interfaces are the only two ports worth opening in a browser.

To tear down: `docker compose down` (add `-v` to also wipe stored data/volumes). **If you ran an older version of this project, run `docker compose down -v` once** — the ClickHouse schema changed and `init.sql` only runs on an empty volume.

To load-test: `TX_PER_SECOND=250 docker compose up -d` (≈500 tx/s across both producers), then `docker compose run --rm benchmark --duration 120`.

---

## 9. One-Paragraph Summary (memorize this for "walk me through your project")

> "I built a real-time fraud detection pipeline using an event-driven microservices architecture on Kafka. Two producer instances generate realistic synthetic transactions across disjoint user ranges and stream them through a 2-broker, replicated Kafka cluster. A feature-service consumer group reads each transaction, uses Redis to maintain rolling per-user behavioral statistics — spending patterns, location history, transaction velocity — and computes 29 engineered features, shared with the offline training pipeline to avoid train/serve skew. Messages are keyed by user so each user's events stay in order on one partition, and the Redis updates are atomic and idempotent. Those features flow through Kafka again to an ML inference service that scores them in batches with an XGBoost model and writes predictions to ClickHouse. A separate evaluation service closes the loop: it reconciles each prediction against a delayed ground-truth confirmation, classifies it TP/FP/FN/TN, and writes that too — which is what makes live precision and recall on the Grafana dashboard a real, measurable number rather than just a claim from training. Delivery is at-least-once: offsets are committed only after writes are durable, bad messages go to a dead-letter topic, and duplicates are absorbed by idempotent writes. I tested that by SIGKILL-ing services mid-stream and checking that every transaction was scored exactly once, and I benchmarked throughput and p50/p95/p99 latency at five load levels. The model gets 0.84 ROC-AUC on a time-based held-out test set; I also found and fixed a test-set leak in early stopping, and recalibrated the decision threshold for the live 2% fraud rate versus the 13% training rate — a train/serve gap that's easy to miss."

---

## 10. Deployment Reality Check — Why This Runs Locally, Not Always-On in the Cloud

A fair question in an interview: *"so where's this deployed?"* The honest answer is: it isn't, permanently — and that's a considered trade-off, not a gap in the project.

**Why not just put it on a free-tier cloud instance?** The memory-tuning comments in `docker-compose.yml` make the real constraint concrete: 15 containers, deliberately shrunk JVM heaps, and it still swaps under load on a memory-constrained host. That's a sustained ~3-5GB RAM footprint. Every "free" compute tier that actually exists falls short of that for something meant to stay running:
- AWS/GCP/Azure's free tiers cap out around a 1GB-RAM instance class — not enough to boot ZooKeeper + 2 Kafka brokers + ClickHouse alone, let alone the rest of the stack.
- Heroku's free dyno tier was discontinued in 2022; Render/Railway's free tiers exist but sleep on inactivity and cap monthly runtime well under what a persistently-running multi-container Kafka stack needs.
- Oracle Cloud's "Always Free" ARM shape (4 OCPU/24GB) is actually big enough on paper — but it's ARM64, and every image this stack depends on (Confluent's Kafka/ZooKeeper, ClickHouse, Grafana) is published for amd64. Getting Confluent's Kafka image running well on ARM is its own side project, not a free lunch.

So "free and always-on" and "big enough for this stack" don't overlap anywhere real — the moment this needs to be reachable 24/7, it's paying for a `t3.large`-class instance (or equivalent) from hour one, free tier or not.

**So why not just pay the few dollars a month?** That would be solving a problem this project doesn't have. This is a portfolio/interview artifact — the actual requirement is "I can show this working when someone wants to see it," not "a stranger can hit an endpoint at 3am." Paying for always-on infrastructure to satisfy a requirement nobody has repeats the exact mistake this project's own design deliberately avoids elsewhere (over-provisioning for load that doesn't exist) — except here it's real money funding idle compute between interviews.

**Why running it manually — locally, or spun up for a few hours the night before — is the better call, not just the cheaper one:**
- **Zero cost by construction.** No idle compute, no lingering Elastic IP charge, no forgotten-running-instance bill.
- **No cold-start risk right before it matters.** A cloud boot depends on your internet, the cloud provider's, DNS, security groups, and 15 containers' startup ordering all cooperating in a narrow window before a live interview. `docker compose up -d` on your own machine removes every one of those extra failure points.
- **Faster to debug if something's wrong.** Full local terminal access to logs and containers beats SSH-ing into a remote box and hoping `docker compose logs` surfaces the issue in time.
- **It matches this project's own documented limitation.** §6 already flags that Grafana, Kafka, Redis, and ClickHouse run with no authentication (`admin/admin`, no TLS, no broker auth) — fine on `localhost`, genuinely risky the moment it's reachable on the open internet. Not exposing it by default is the correct engineering call here, not a workaround for a missing feature.

**The interview-ready framing:** "I designed it to run as a fully reproducible Docker Compose stack rather than deploying it to always-on cloud infrastructure, because for a project meant to be demoed on demand rather than serve real traffic, paying for 24/7 uptime doesn't buy anything — and given the stack has no auth on Kafka/Redis/ClickHouse, keeping it off the public internet by default is the safer choice anyway. If this needed real uptime, the natural next step would be a right-sized paid instance on a schedule, or trimming to a single-broker/single-replica topology to cut the cost and memory footprint — both of which I've already scoped out, not just hand-waved."
