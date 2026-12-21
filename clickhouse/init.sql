CREATE DATABASE IF NOT EXISTS fraud;

USE fraud;

-- Two clocks appear in both tables:
--   event_time   simulated transaction time from the producer. It runs far
--                ahead of real time on purpose (see producer/producer.py)
--                and only exists to drive the time/velocity features.
--   produced_at  real wall-clock time the producer sent the transaction.
--                Dashboards filter on this, and latency is measured from it.
--
-- Both tables are ReplacingMergeTree: the pipeline is at-least-once, so a
-- crash/rebalance can redeliver a message and insert the same transaction
-- twice. ReplacingMergeTree collapses rows with the same ORDER BY key during
-- background merges; queries that must not double-count read with FINAL.

-- Point-lookup-optimized: the evaluation service looks predictions up by
-- transaction_id, so it must be the leading ORDER BY column.
CREATE TABLE IF NOT EXISTS predictions
(
    transaction_id    String,
    user_id           UInt32,
    event_time        DateTime,
    merchant          LowCardinality(String),
    amount            Float64,
    fraud_probability Float64,
    predicted_label   UInt8,
    threshold         Float64,
    produced_at       DateTime64(3, 'UTC'),  -- producer send time
    scored_at         DateTime64(3, 'UTC'),  -- model returned a score
    stored_at         DateTime64(3, 'UTC')   -- batch written to ClickHouse
)
ENGINE = ReplacingMergeTree
ORDER BY (transaction_id);

-- Time-range-optimized: Grafana filters on produced_at. produced_at comes
-- from the prediction row (not now()), so a replayed evaluation has the
-- same ORDER BY key as the original and is deduplicated.
CREATE TABLE IF NOT EXISTS evaluation
(
    transaction_id     String,
    event_time         DateTime,
    produced_at        DateTime64(3, 'UTC'),
    merchant           LowCardinality(String),
    amount             Float64,
    predicted_label    UInt8,
    actual_label       UInt8,
    fraud_probability  Float64,
    correct_prediction UInt8,
    classification     LowCardinality(String),   -- 'TP' / 'TN' / 'FP' / 'FN'
    evaluated_at       DateTime64(3, 'UTC')
)
ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMMDD(produced_at)
ORDER BY (produced_at, transaction_id);
