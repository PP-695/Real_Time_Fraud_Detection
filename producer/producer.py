import heapq
import math
import os
import random
import time
import uuid
from datetime import datetime, timedelta

from common.kafka_utils import connect_producer

TOPIC_RAW = os.environ.get("TOPIC_RAW", "transactions.raw")
TOPIC_GROUND_TRUTH = os.environ.get("TOPIC_GROUND_TRUTH", "ground_truth")

INSTANCE_ID = os.environ.get("INSTANCE_ID", "producer")
TX_PER_SECOND = float(os.environ.get("TX_PER_SECOND", "12"))
# Sends are spread over TICKS_PER_SECOND small bursts rather than one burst
# per second, so per-message latency isn't dominated by self-inflicted
# queueing behind the rest of the second's batch.
TICKS_PER_SECOND = int(os.environ.get("TICKS_PER_SECOND", "20"))
GT_DELAY_MIN_SECONDS = float(os.environ.get("GT_DELAY_MIN_SECONDS", "5"))
GT_DELAY_MAX_SECONDS = float(os.environ.get("GT_DELAY_MAX_SECONDS", "30"))

# Each producer instance owns a disjoint slice of the simulated user_id
# space, because each producer keeps its own per-user simulated clock: two
# producers generating for the same user would interleave two unrelated
# timelines for that user. (Ordering *within* the pipeline is a separate
# concern, solved by keying every message by user_id -- see main().)
USER_ID_MIN = int(os.environ.get("USER_ID_MIN", "100"))
USER_ID_MAX = int(os.environ.get("USER_ID_MAX", "150"))

LOCATIONS = ["NY", "LON", "DEL", "BLR", "SFO", "MIA", "CHI", "LA"]
LOCATION_COORDS = {
    "NY": (40.7128, -74.0060),
    "LON": (51.5074, -0.1278),
    "DEL": (28.6139, 77.2090),
    "BLR": (12.9716, 77.5946),
    "SFO": (37.7749, -122.4194),
    "MIA": (25.7617, -80.1918),
    "CHI": (41.8781, -87.6298),
    "LA": (34.0522, -118.2437),
}

MERCHANTS = [
    "Amazon",
    "Walmart",
    "Shell",
    "Starbucks",
    "BestBuy",
    "Luxury_Store",
    "Casino",
    "Foreign_Site",
    "Electronics_Hub",
    "Grocery",
]


def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dl / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def main():
    producer = connect_producer(INSTANCE_ID)

    # User state (per-producer-instance; purely to make generated data look
    # realistic, not the same thing as the feature-service's Redis state).
    user_profiles = {}

    # Ground-truth confirmations pending publication, scheduled for a
    # configurable delay after the transaction was produced (simulates
    # real-world delayed fraud confirmation). Each producer only ever
    # confirms the transactions it itself created, so two producer
    # instances can never publish a duplicate ground-truth record for the
    # same transaction_id -- no cross-process coordination needed.
    pending_confirmations = []  # heap of (ready_at, transaction_id, actual_label)

    print(f"[{INSTANCE_ID}] Producing ~{TX_PER_SECOND:g} transactions/sec...", flush=True)

    tick = 1.0 / TICKS_PER_SECOND
    per_tick = TX_PER_SECOND / TICKS_PER_SECOND
    carry = 0.0  # fractional transactions owed, so non-integer per_tick averages out
    next_tick = time.monotonic()

    while True:
        now = datetime.utcnow()
        carry += per_tick
        n_this_tick = int(carry)
        carry -= n_this_tick

        for _ in range(n_this_tick):
            user_id = random.randint(USER_ID_MIN, USER_ID_MAX)

            if user_id not in user_profiles:
                home = random.choice(LOCATIONS)
                user_profiles[user_id] = {
                    "home": home,
                    "lat": LOCATION_COORDS[home][0],
                    "lon": LOCATION_COORDS[home][1],
                    "last_ts": now - timedelta(hours=random.uniform(1, 72)),
                    "preferred_merchants": random.sample(MERCHANTS, 4),
                }

            user = user_profiles[user_id]

            # Simulated EVENT time: each user's clock advances 2s-30min per
            # transaction, so gaps between a user's transactions look like the
            # training data (dataset_generator.py does the same thing). This
            # clock deliberately runs far ahead of real time -- it only feeds
            # the time/velocity features. Anything about *when the pipeline
            # processed* a transaction (dashboards, latency) uses produced_at,
            # the real wall-clock send time, instead.
            delta_seconds = random.uniform(2, 1800)
            timestamp = user["last_ts"] + timedelta(seconds=delta_seconds)

            # Decide fraud (ground truth -- never published into transactions.raw)
            is_fraud = random.random() < 0.02

            if is_fraud:
                # Fraud severity is deliberately varied -- always stacking all
                # three strong signals (impossible travel + high-risk
                # merchant + inflated amount) makes every fraud case trivially
                # obvious to the model, which inflates live precision/recall
                # far above what the model actually achieves on real, more
                # varied fraud (see model_metadata.json's test-set numbers).
                # Each profile below trips a different, narrower subset of
                # signals so the live traffic mix is a fairer approximation.
                fraud_profile = random.choice(["obvious", "travel_only", "merchant_only", "amount_only"])

                if fraud_profile == "obvious":
                    # Blatant: impossible travel + high-risk merchant + very high amount
                    location = random.choice([loc for loc in LOCATIONS if loc != user["home"]])
                    merchant = random.choice(["Casino", "Foreign_Site", "Luxury_Store"])
                    amount = round(random.uniform(1000, 8000), 2)
                elif fraud_profile == "travel_only":
                    # Only the location/travel signal is anomalous
                    location = random.choice([loc for loc in LOCATIONS if loc != user["home"]])
                    merchant = random.choice(user["preferred_merchants"])
                    amount = round(random.uniform(20, 400), 2)
                elif fraud_profile == "merchant_only":
                    # Only merchant risk is anomalous; stays home, ordinary amount
                    location = user["home"]
                    merchant = random.choice(["Casino", "Foreign_Site", "Luxury_Store"])
                    amount = round(random.uniform(50, 600), 2)
                else:  # amount_only
                    # Only a moderately elevated amount; familiar merchant/location
                    location = user["home"]
                    merchant = random.choice(user["preferred_merchants"])
                    amount = round(random.uniform(600, 1500), 2)

                lat, lon = LOCATION_COORDS[location]
            else:
                # Normal behavior
                merchant = (
                    random.choice(user["preferred_merchants"]) if random.random() < 0.7 else random.choice(MERCHANTS)
                )

                if merchant == "Luxury_Store":
                    amount = round(random.uniform(500, 5000), 2)
                elif merchant in ["Starbucks", "Shell"]:
                    amount = round(random.uniform(5, 50), 2)
                else:
                    amount = round(random.uniform(10, 800), 2)

                # Travel only if enough time passed
                if random.random() < 0.05:
                    location = random.choice(LOCATIONS)
                else:
                    location = user["home"]

                lat, lon = LOCATION_COORDS[location]

                # Reject unrealistic normal travel
                dist = haversine(user["lat"], user["lon"], lat, lon)
                hours = delta_seconds / 3600
                if hours > 0 and dist / hours > 1200:
                    lat, lon = user["lat"], user["lon"]
                    location = user["home"]

            transaction_id = str(uuid.uuid4())

            transaction = {
                "transaction_id": transaction_id,
                "user_id": user_id,
                "amount": amount,
                "merchant": merchant,
                "location": location,
                "lat": lat,
                "lon": lon,
                "timestamp": timestamp.isoformat(),
                "produced_at": time.time(),
            }

            # Keyed by user_id: Kafka hashes the key to pick the partition, so
            # every transaction for a user lands on the same partition, in
            # order, and is handled by exactly one feature-service instance.
            # Unkeyed sends are spread across partitions, which lets two
            # instances update the same user's Redis state concurrently.
            producer.send(TOPIC_RAW, key=user_id, value=transaction)

            ready_at = time.time() + random.uniform(GT_DELAY_MIN_SECONDS, GT_DELAY_MAX_SECONDS)
            heapq.heappush(pending_confirmations, (ready_at, transaction_id, 1 if is_fraud else 0))

            # Update state
            user["lat"] = lat
            user["lon"] = lon
            user["last_ts"] = timestamp

            if random.random() < min(0.01, 1.0 / max(TX_PER_SECOND, 1)):
                tag = "FRAUD" if is_fraud else "NORMAL"
                print(f"[{INSTANCE_ID}] {tag} | User {user_id} | ${amount:.2f} | {merchant} | {location}", flush=True)

        # Drain any ground-truth confirmations that have become ready.
        drain_now = time.time()
        while pending_confirmations and pending_confirmations[0][0] <= drain_now:
            _, tx_id, label = heapq.heappop(pending_confirmations)
            producer.send(TOPIC_GROUND_TRUTH, key=tx_id, value={"transaction_id": tx_id, "actual_label": label})

        next_tick += tick
        sleep_for = next_tick - time.monotonic()
        if sleep_for > 0:
            time.sleep(sleep_for)
        else:
            next_tick = time.monotonic()  # fell behind; don't try to "catch up" in a burst


if __name__ == "__main__":
    main()
