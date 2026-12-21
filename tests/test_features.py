import json
import threading

import fakeredis
import pytest

from common import features as F


@pytest.fixture
def r():
    return fakeredis.FakeRedis(decode_responses=True)


def tx(tx_id, ts, amount=50.0, merchant="Amazon", location="NY", lat=40.7128, lon=-74.0060, user_id=101):
    return {
        "transaction_id": tx_id,
        "user_id": user_id,
        "amount": amount,
        "merchant": merchant,
        "location": location,
        "lat": lat,
        "lon": lon,
        "timestamp": ts,
    }


def test_first_transaction_defaults(r):
    f = F.compute_features(r, tx("a", "2026-01-01T10:00:00"))
    assert set(f) == set(F.FEATURE_COLUMNS)
    assert f["is_first_tx"] == 1
    assert f["total_tx_count"] == 0
    assert f["hours_since_last_tx"] == F.MAX_HOURS_CAP
    assert f["tx_count_1h"] == 0 and f["tx_count_24h"] == 0
    assert f["is_new_location"] == 1 and f["is_new_merchant"] == 1
    assert f["location_mismatch_home"] == 0  # home defaults to the first location


def test_history_drives_velocity_time_and_travel(r):
    F.compute_features(r, tx("a", "2026-01-01T10:00:00"))
    F.compute_features(r, tx("b", "2026-01-01T10:30:00"))
    # 1h later, in London: ~5570 km in 1h -> impossible travel
    f = F.compute_features(
        r, tx("c", "2026-01-01T11:30:00", merchant="Casino", location="LON", lat=51.5074, lon=-0.1278)
    )
    assert f["total_tx_count"] == 2
    assert f["tx_count_1h"] == 1  # only "b" is within the last hour
    assert f["tx_count_24h"] == 2
    assert f["hours_since_last_tx"] == pytest.approx(1.0)
    assert f["is_rapid_tx"] == 0
    assert f["location_mismatch_home"] == 1 and f["location_mismatch_last"] == 1
    assert 5500 < f["distance_from_last_tx"] < 5650
    assert f["is_impossible_travel"] == 1
    assert f["merchant_risk"] == 3 and f["is_new_merchant"] == 1


def test_amount_zscore_needs_more_than_five_prior_tx(r):
    for i in range(6):
        F.compute_features(r, tx(f"t{i}", f"2026-01-01T{10 + i:02d}:00:00", amount=100.0))
    f = F.compute_features(r, tx("big", "2026-01-01T17:00:00", amount=1100.0))
    assert f["amount_ratio_to_avg"] == pytest.approx(11.0)
    assert f["amount_zscore"] == pytest.approx(1000.0)  # std of identical amounts is 0 -> floored at 1


def test_out_of_order_delta_is_floored_not_negative(r):
    F.compute_features(r, tx("a", "2026-01-01T10:00:00"))
    f = F.compute_features(r, tx("b", "2026-01-01T09:00:00"))  # e.g. producer restarted
    assert f["hours_since_last_tx"] == 0.0
    assert f["hours_since_last_tx_log"] == 0.0


def test_replay_is_idempotent(r):
    """A redelivered message must return identical features and not count twice."""
    first = F.compute_features(r, tx("a", "2026-01-01T10:00:00"))
    F.compute_features(r, tx("b", "2026-01-01T10:10:00"))
    replay = F.compute_features(r, tx("a", "2026-01-01T10:00:00"))

    assert replay == first
    state = r.hgetall("user:101:state")
    assert int(state["tx_count"]) == 2
    assert r.zcard("user:101:tx_times") == 2
    assert json.loads(r.get("tx:a:features")) == first


def test_concurrent_write_forces_recompute(r, monkeypatch):
    """
    If another writer updates the user between our read and our write, the
    WATCH must abort our transaction and we must recompute from fresh state
    (instead of silently overwriting the other writer's update).
    """
    F.compute_features(r, tx("a", "2026-01-01T10:00:00"))

    original = F.build_features
    interfered = threading.Event()

    def racing_build(*args, **kwargs):
        if not interfered.is_set():
            interfered.set()
            # Simulate a second consumer committing transaction "x" right now
            # (compute_features takes a fresh pooled connection, i.e. it is a
            # different Redis client from the one holding our WATCH).
            monkeypatch.setattr(F, "build_features", original)
            F.compute_features(r, tx("x", "2026-01-01T10:05:00"))
            monkeypatch.setattr(F, "build_features", racing_build)
        return original(*args, **kwargs)

    monkeypatch.setattr(F, "build_features", racing_build)
    f = F.compute_features(r, tx("b", "2026-01-01T10:10:00"))

    assert f["total_tx_count"] == 2  # saw both "a" and the interfering "x"
    assert int(r.hget("user:101:state", "tx_count")) == 3


def _stream():
    """Interleaved users, a replay, an in-batch duplicate and an out-of-order event."""
    out = []
    for i in range(40):
        user = 100 + (i % 3)
        loc, lat, lon = ("LON", 51.5074, -0.1278) if i % 7 == 0 else ("NY", 40.7128, -74.0060)
        out.append(
            tx(
                f"t{i}",
                f"2026-01-01T{(i // 3) % 24:02d}:{(i * 7) % 60:02d}:00",
                amount=10.0 + i * 37 % 900,
                merchant=["Amazon", "Casino", "Shell"][i % 3],
                location=loc,
                lat=lat,
                lon=lon,
                user_id=user,
            )
        )
    out.insert(20, dict(out[5]))  # redelivery of an earlier message
    out.insert(21, dict(out[21]))  # same message twice in one batch
    out.append(tx("late", "2025-12-31T23:00:00", user_id=100))  # out of order
    return out


def _dump(r):
    return {
        k: (
            r.type(k),
            r.hgetall(k)
            if r.type(k) == "hash"
            else r.zrange(k, 0, -1, withscores=True)
            if r.type(k) == "zset"
            else r.get(k),
        )
        for k in sorted(r.keys("*"))
    }


def test_batch_matches_one_at_a_time():
    stream = _stream()
    one = fakeredis.FakeRedis(decode_responses=True)
    batched = fakeredis.FakeRedis(decode_responses=True)

    expected = [F.compute_features(one, t) for t in stream]
    got = []
    for start in range(0, len(stream), 9):  # uneven batch boundaries
        got += F.compute_features_batch(batched, stream[start : start + 9])

    assert got == expected
    assert _dump(batched) == _dump(one)


@pytest.mark.parametrize(
    "bad, field",
    [
        ({"amount": "12"}, "amount"),
        ({"timestamp": "yesterday"}, None),
        ({"user_id": "abc"}, None),
    ],
)
def test_validate_transaction_rejects_bad_input(bad, field):
    t = {**tx("v", "2026-01-01T10:00:00"), **bad}
    with pytest.raises((ValueError, TypeError, KeyError)):
        F.validate_transaction(t)


def test_validate_transaction_rejects_missing_field():
    t = tx("v", "2026-01-01T10:00:00")
    del t["merchant"]
    with pytest.raises(KeyError):
        F.validate_transaction(t)
