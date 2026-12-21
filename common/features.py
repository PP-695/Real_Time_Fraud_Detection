import json
import math
import os
from datetime import datetime

import redis

# These constants and the feature formulas below intentionally mirror
# Syn_dataset/dataset_generator.py exactly, so live features match what the
# model was trained on (avoids train/serve skew).
EPS = 1e-8
MAX_HOURS_CAP = 720.0
MAX_DISTANCE_CAP = 20000.0
RAPID_TX_HOURS = 0.083
IMPOSSIBLE_TRAVEL_KMH = 800
HIGH_RISK_MERCHANTS = {"Casino", "Foreign_Site", "Crypto", "Wire_Transfer"}
MEDIUM_RISK_MERCHANTS = {"Luxury_Store", "Electronics_Hub", "Jewelry"}

# How long the per-transaction feature cache (the idempotency record) lives.
# It only has to outlast the window in which Kafka might redeliver a message
# (a crash/rebalance replays from the last committed offset, i.e. seconds to
# minutes back), so an hour is generous while keeping Redis memory bounded.
DEDUP_TTL_SECONDS = int(os.environ.get("FEATURE_DEDUP_TTL_SECONDS", "3600"))
MAX_WATCH_RETRIES = 20

FEATURE_COLUMNS = [
    "amount",
    "amount_log",
    "amount_zscore",
    "amount_ratio_to_avg",
    "is_round_amount",
    "is_very_high",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_night",
    "hours_since_last_tx",
    "hours_since_last_tx_log",
    "is_rapid_tx",
    "tx_count_1h",
    "tx_count_24h",
    "total_tx_count",
    "is_first_tx",
    "location_mismatch_home",
    "location_mismatch_last",
    "distance_from_last_tx",
    "distance_from_last_tx_log",
    "travel_speed",
    "travel_speed_log",
    "is_impossible_travel",
    "location_frequency",
    "is_new_location",
    "merchant_risk",
    "merchant_frequency",
    "is_new_merchant",
]


def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def merchant_risk_level(merchant):
    if merchant in HIGH_RISK_MERCHANTS:
        return 3
    if merchant in MEDIUM_RISK_MERCHANTS:
        return 2
    return 1


def user_keys(user_id):
    return {
        "state": f"user:{user_id}:state",
        "loc": f"user:{user_id}:loc_counts",
        "merch": f"user:{user_id}:merch_counts",
        "times": f"user:{user_id}:tx_times",
    }


def build_features(tx, state, loc_counts, merch_counts, tx_count_1h, tx_count_24h):
    """
    Pure function: the same 29 features as Syn_dataset/dataset_generator.py's
    build_features(), computed from a snapshot of the user's history strictly
    BEFORE this transaction (no data leakage). Returns (features, new_state).
    """
    amount = tx["amount"]
    merchant = tx["merchant"]
    location = tx["location"]
    lat, lon = tx["lat"], tx["lon"]
    curr_time = datetime.fromisoformat(tx["timestamp"])
    epoch = curr_time.timestamp()

    tx_count = int(state.get("tx_count", 0))
    total_amount = float(state.get("total_amount", 0.0))
    total_amount_sq = float(state.get("total_amount_sq", 0.0))
    last_lat = state.get("last_lat")
    last_lon = state.get("last_lon")
    last_ts = state.get("last_ts")
    last_location = state.get("last_location")
    home_location = state.get("home_location") or location

    # ---------- Amount features ----------
    amount_log = math.log1p(amount)
    if tx_count > 5:
        avg = total_amount / tx_count
        variance = (total_amount_sq / tx_count) - avg**2
        std = max(variance, 0) ** 0.5
        amount_zscore = (amount - avg) / max(std, 1.0)
        amount_ratio_to_avg = amount / (avg + EPS)
    else:
        amount_zscore = 0.0
        amount_ratio_to_avg = 1.0

    is_round_amount = int(amount % 100 == 0 and amount >= 100)
    is_very_high = int(amount > 5000)

    # ---------- Time features ----------
    hour = curr_time.hour
    day_of_week = curr_time.weekday()
    is_weekend = int(day_of_week >= 5)
    is_night = int(hour >= 23 or hour <= 5)

    if last_ts is not None:
        # Messages are keyed by user_id, so one user's transactions arrive in
        # order on a single partition. A negative delta can still happen if a
        # producer restarts (its simulated clock restarts behind the one
        # stored here) -- floor at 0 so log1p() never sees a negative.
        hours_since_raw = max((epoch - float(last_ts)) / 3600, 0.0)
        hours_since_last_tx = min(hours_since_raw, MAX_HOURS_CAP)
        hours_since_last_tx_log = math.log1p(hours_since_raw)
        is_rapid_tx = int(hours_since_raw < RAPID_TX_HOURS)
    else:
        hours_since_last_tx = MAX_HOURS_CAP
        hours_since_last_tx_log = math.log1p(MAX_HOURS_CAP)
        is_rapid_tx = 0

    # ---------- Velocity features ----------
    total_tx_count = tx_count
    is_first_tx = int(tx_count == 0)

    # ---------- Location / travel features ----------
    location_mismatch_home = int(location != home_location)
    location_mismatch_last = int(location != last_location)

    if last_lat is not None:
        distance_km = haversine(float(last_lat), float(last_lon), lat, lon)
        distance_from_last_tx = min(distance_km, MAX_DISTANCE_CAP)
        distance_from_last_tx_log = math.log1p(distance_km)

        if hours_since_last_tx > 0:
            speed_kmh = distance_km / hours_since_last_tx
            travel_speed = min(speed_kmh, 10000)
            travel_speed_log = math.log1p(speed_kmh)
            is_impossible_travel = int(speed_kmh > IMPOSSIBLE_TRAVEL_KMH)
        else:
            travel_speed = 0.0
            travel_speed_log = 0.0
            is_impossible_travel = 0
    else:
        distance_from_last_tx = 0.0
        distance_from_last_tx_log = 0.0
        travel_speed = 0.0
        travel_speed_log = 0.0
        is_impossible_travel = 0

    total_txs = max(tx_count, 1)
    loc_count = int(loc_counts.get(location, 0))
    location_frequency = loc_count / total_txs
    is_new_location = int(loc_count == 0)

    # ---------- Merchant features ----------
    merchant_risk = merchant_risk_level(merchant)
    merch_count = int(merch_counts.get(merchant, 0))
    merchant_frequency = merch_count / total_txs
    is_new_merchant = int(merch_count == 0)

    features = {
        "amount": amount,
        "amount_log": amount_log,
        "amount_zscore": amount_zscore,
        "amount_ratio_to_avg": amount_ratio_to_avg,
        "is_round_amount": is_round_amount,
        "is_very_high": is_very_high,
        "hour": hour,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "is_night": is_night,
        "hours_since_last_tx": hours_since_last_tx,
        "hours_since_last_tx_log": hours_since_last_tx_log,
        "is_rapid_tx": is_rapid_tx,
        "tx_count_1h": int(tx_count_1h),
        "tx_count_24h": int(tx_count_24h),
        "total_tx_count": total_tx_count,
        "is_first_tx": is_first_tx,
        "location_mismatch_home": location_mismatch_home,
        "location_mismatch_last": location_mismatch_last,
        "distance_from_last_tx": distance_from_last_tx,
        "distance_from_last_tx_log": distance_from_last_tx_log,
        "travel_speed": travel_speed,
        "travel_speed_log": travel_speed_log,
        "is_impossible_travel": is_impossible_travel,
        "location_frequency": location_frequency,
        "is_new_location": is_new_location,
        "merchant_risk": merchant_risk,
        "merchant_frequency": merchant_frequency,
        "is_new_merchant": is_new_merchant,
    }

    # Home = most frequent location INCLUDING this transaction.
    updated_locs = {k: int(v) for k, v in loc_counts.items()}
    updated_locs[location] = updated_locs.get(location, 0) + 1
    new_home_location = max(updated_locs, key=updated_locs.get)

    new_state = {
        "tx_count": tx_count + 1,
        "total_amount": total_amount + amount,
        "total_amount_sq": total_amount_sq + amount**2,
        "last_lat": lat,
        "last_lon": lon,
        "last_ts": epoch,
        "last_location": location,
        "last_merchant": merchant,
        "home_location": new_home_location,
    }
    return features, new_state


def validate_transaction(tx):
    """Raise ValueError/KeyError/TypeError if `tx` can't be featurized."""
    if not isinstance(tx, dict):
        raise TypeError(f"transaction must be an object, got {type(tx).__name__}")
    for field in ("transaction_id", "merchant", "location", "timestamp"):
        if not isinstance(tx[field], str):
            raise TypeError(f"{field} must be a string")
    for field in ("amount", "lat", "lon"):
        if isinstance(tx[field], bool) or not isinstance(tx[field], (int, float)):
            raise TypeError(f"{field} must be a number")
    int(tx["user_id"])
    datetime.fromisoformat(tx["timestamp"])


def compute_features(r, tx, dedup_ttl=DEDUP_TTL_SECONDS):
    """Single-transaction convenience wrapper around compute_features_batch()."""
    return compute_features_batch(r, [tx], dedup_ttl)[0]


def compute_features_batch(r, txs, dedup_ttl=DEDUP_TTL_SECONDS):
    """
    Computes features for a batch of transactions (in arrival order) and
    writes every user's updated history back -- atomically and idempotently,
    in THREE Redis round trips for the whole batch:

      1. WATCH the state key of every user in the batch;
      2. one pipelined read of each user's state, location/merchant counts
         and recent transaction times, plus the idempotency records;
      3. one MULTI/EXEC with every write.

    In between, each user's transactions are processed in order against an
    in-memory copy of that user's history, so a user with three transactions
    in the batch sees the first two exactly as if they had been written to
    Redis one at a time. (The original one-transaction-at-a-time version made
    three round trips PER MESSAGE and capped the feature service at ~180 tx/s
    on a 2-vCPU host.) The writes are the same command sequence the
    one-at-a-time version issued, so the resulting Redis state is identical.

    * Atomic: if anything else touches one of these users between the WATCH
      and the EXEC (e.g. two consumers briefly owning the same partition
      during a rebalance), EXEC aborts and the batch is recomputed from
      fresh state instead of overwriting the other update.
    * Idempotent: the emitted features are stored under tx:<id>:features in
      the same transaction. A redelivered message (crash before the offset
      commit) finds that record and gets the SAME features back without its
      user's history being updated a second time.
    """
    if not txs:
        return []
    epochs = [datetime.fromisoformat(tx["timestamp"]).timestamp() for tx in txs]
    by_user = {}
    for i, tx in enumerate(txs):
        by_user.setdefault(tx["user_id"], []).append(i)
    users = list(by_user)
    keys = {u: user_keys(u) for u in users}

    with r.pipeline() as txn:
        for _ in range(MAX_WATCH_RETRIES):
            try:
                txn.watch(*[keys[u]["state"] for u in users])

                reads = r.pipeline(transaction=False)
                reads.mget([f"tx:{tx['transaction_id']}:features" for tx in txs])
                for u in users:
                    oldest = min(epochs[i] for i in by_user[u])
                    reads.hgetall(keys[u]["state"])
                    reads.hgetall(keys[u]["loc"])
                    reads.hgetall(keys[u]["merch"])
                    # Only times inside the oldest transaction's 24h window can be counted.
                    reads.zrangebyscore(keys[u]["times"], oldest - 86400, "+inf", withscores=True)
                snapshot = reads.execute()
                cached = snapshot[0]

                # Queue every write in one MULTI. If anything below raises, the
                # `with` block resets the pipeline and nothing is sent.
                txn.multi()
                results = [None] * len(txs)
                emitted = {}  # transaction_id -> features, for duplicates within one batch
                for j, u in enumerate(users):
                    state, locs, merchs, times = snapshot[1 + 4 * j : 5 + 4 * j]
                    locs, merchs = dict(locs), dict(merchs)
                    scores = [score for _, score in times]
                    k = keys[u]
                    for i in by_user[u]:
                        tx, epoch = txs[i], epochs[i]
                        tx_id = tx["transaction_id"]
                        if cached[i] is not None:
                            results[i] = json.loads(cached[i])
                            continue
                        if tx_id in emitted:
                            results[i] = emitted[tx_id]
                            continue

                        c1h = sum(1 for sc in scores if epoch - 3600 <= sc <= epoch)
                        c24h = sum(1 for sc in scores if epoch - 86400 <= sc <= epoch)
                        features, state = build_features(tx, state, locs, merchs, c1h, c24h)
                        results[i] = emitted[tx_id] = features

                        # Queue the writes for Redis, and mirror them in memory for
                        # this user's next transaction in the batch.
                        txn.zadd(k["times"], {tx_id: epoch})
                        txn.zremrangebyscore(k["times"], "-inf", epoch - 86400)
                        txn.hincrby(k["loc"], tx["location"], 1)
                        txn.hincrby(k["merch"], tx["merchant"], 1)
                        txn.hset(k["state"], mapping=state)
                        txn.set(f"tx:{tx_id}:features", json.dumps(features), ex=dedup_ttl)
                        scores = [sc for sc in scores if sc > epoch - 86400] + [epoch]
                        locs[tx["location"]] = int(locs.get(tx["location"], 0)) + 1
                        merchs[tx["merchant"]] = int(merchs.get(tx["merchant"], 0)) + 1

                txn.execute()  # an all-replay batch sends an empty MULTI/EXEC: harmless
                return results
            except redis.WatchError:
                continue
    raise RuntimeError(f"Gave up on a batch of {len(txs)} after {MAX_WATCH_RETRIES} concurrent-update retries")
